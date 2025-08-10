# Add the class of your model only
# Here is where you define the architecture of your model using pytorch

import torch
import torch.nn as nn
from collections import OrderedDict
from torch.utils.tensorboard import SummaryWriter
import torchvision
from PIL import Image
from torch.nn import functional as F
from skimage import io
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm
from enum import Enum

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final # Layer di normalizzazione finale
        self.text_projection = clip_model.text_projection # Matrice che serve a mappare gli embedding restituiti dall'encoder in uno spazio di dimensione confrontabile a quello delle immagini

    def forward(self, prompts, tokenized_prompts):
        if self.training:
            prompts = prompts[:, :52, :, :]
            tokenized_prompts = tokenized_prompts[:, :52, :]
        # else:
        #     prompts = prompts[:, 52:, :, :]
        #     tokenized_prompts = tokenized_prompts[:, 52:, :]
        # prompts: [n_prm, n_cls, seq_len, embed_dim]
        n_prm, n_cls, seq_len, embed_dim = prompts.shape
        batch_size = n_prm * n_cls

        # Flatten per batchare: [batch_size, seq_len, embed_dim]
        x = prompts.reshape(batch_size, seq_len, embed_dim)
        tokenized_prompts = tokenized_prompts.reshape(batch_size, -1)  # [batch_size, seq_len]

        # Positional embedding
        x = x + self.positional_embedding  # [batch_size, seq_len, embed_dim]

        # Permute per il transformer standard: [seq_len, batch_size, embed_dim]
        x = x.permute(1, 0, 2)

        # Transformer
        x = self.transformer(x)

        # Back to [batch_size, seq_len, embed_dim]
        x = x.permute(1, 0, 2)

        # Layer norm finale
        x = self.ln_final(x)

        # Prendiamo l'embedding corrispondente al token di fine sequenza (EOT)
        eot_indices = tokenized_prompts.argmax(dim=-1)  # [batch_size]
        x = x[torch.arange(batch_size), eot_indices] @ self.text_projection  # [batch_size, embed_dim]

        # Reshape finale: [n_prm, n_cls, embed_dim]
        x = x.view(n_prm, n_cls, -1)

        return x  # embeddings di tutti i prompt

        
class PromptLearner(nn.Module):
    def __init__(self, clip_model, classnames, n_prm, n_ctx, ctx_init, prec="fp16"):
        super().__init__()
        n_cls = len(classnames)  # Ottengo il numero di classi
        self.ctx_dim = clip_model.ln_final.weight.shape[0]  # Dimensione dell’embedding dei token testuali
        self.n_prm = n_prm
        vis_dim = clip_model.visual.output_dim  # Output del visual encoder (necessario per meta_net)
        _tokenizer = _Tokenizer()

        dtype = torch.float16 if prec == "fp16" else torch.float32

        if ctx_init:
            assert n_prm == len(ctx_init), f"Mismatch: n_prm ({n_prm}) must equal len(ctx_init) ({len(ctx_init)})"

            ctx_init = [s.replace("_", " ") for s in ctx_init]
            n_ctx = len(ctx_init[0].split(" "))
            prompt = clip.tokenize(ctx_init).to(clip_model.token_embedding.weight.device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[:, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            print("Initializing a generic context")
            ctx_vectors = torch.empty(n_prm, n_ctx, ctx_dim, dtype=dtype)
            torch.nn.init.normal_(ctx_vectors, std=0.02)  # Inizializzazione random
            prompt_prefix = [("X " * n_ctx).strip() for _ in range(n_prm)]

        print(f"Initial context: '{prompt_prefix}'")
        print(f"Number of context words (tokens): {n_ctx}")

        # Questi sono i context da ottimizzare (adesso condivisi da tutte le classi)
        self.ctx = nn.Parameter(ctx_vectors)  # [n_ctx, ctx_dim]

        # meta_net genera uno shift condizionato all’immagine
        self.meta_net = nn.Sequential(
            nn.Linear(vis_dim, vis_dim // 16),
            nn.LayerNorm(vis_dim // 16),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(vis_dim // 16, self.ctx_dim * self.n_prm)
        )

        if prec == "fp16":
            self.meta_net.half()

        classnames = [name.replace("_", " ") for name in classnames]  # Lista che contiene i nomi di tutte le classi
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]  # Lista che contiene il numero di token generati per ogni nome di classe.
        prompts = [[prefix + " " + name + "." for name in classnames] for prefix in prompt_prefix]  # Lista che contiene i prompt per ogni classe. Es: ["a photo of a dog", "a photo of a dick", ...]

        tokenized_prompts = torch.stack([clip.tokenize(p) for p in prompts])  # shape: [num_prm, num_class, 77]
        tokenized_prompts = tokenized_prompts.to(clip_model.token_embedding.weight.device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :, :1, :])  # [num_prm, num_class, 1, 512]
        self.register_buffer("token_suffix", embedding[:, :, 1 + n_ctx:, :])  # [num_prm, num_class, rest, 512]

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.n_prm = n_prm
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # Costruisce i prompt concatenando i token [SOS], i context shiftati e il nome della classe
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat([
            prefix,   # [dim0, 1, ctx_dim]
            ctx,      # [dim0, n_ctx, ctx_dim]
            suffix    # [dim0, *, ctx_dim]
        ], dim=2)

        return prompts

    def forward(self, im_features):
        prefix = self.token_prefix  # [n_prm, n_cls, 1, ctx_dim]
        suffix = self.token_suffix  # [n_prm, n_cls, *, ctx_dim]
        ctx = self.ctx              # [n_prm, n_ctx, ctx_dim]
        ctx = ctx.unsqueeze(0)      # [1, n_prm, n_ctx, ctx_dim]

        # Adattiamo il contesto in base alla feature dell'immagine
        bias = self.meta_net(im_features)  # [batch_size, ctx_dim * n_prm]
        bias = bias.view(-1, self.n_prm, self.ctx_dim) # [batch_size, n_prm, ctx_dim]
        bias = bias.unsqueeze(2) # [batch_size, n_prm, 1, ctx_dim]

        ctx_shifted = ctx + bias # [batch_size, n_prm, n_ctx, ctx_dim]

        prompts = []
        for ctx_shifted_i in ctx_shifted:
            ctx_i = ctx_shifted_i.unsqueeze(1).expand(-1, self.n_cls, -1, -1)  # Copia il contesto per tutte le classi
            pts_i = self.construct_prompts(ctx_i, prefix, suffix)  # [n_cls, n_tkn, ctx_dim]
            prompts.append(pts_i)
        prompts = torch.stack(prompts) # [batch_size, n_cls, n_tkn, ctx_dim]

        return prompts

class CoCoOpClip(nn.Module):
    def __init__(self, classnames, n_prm, n_ctx, ctx_init, prec="fp32"):
        super().__init__()
        # available models = ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
        clip_model, preprocess = clip.load("ViT-B/16")
        clip_model.float()

        if prec == "fp16":
            clip_model.half()  # Impostiamo il modello in fp32 inizialmente

        self.prompt_learner = PromptLearner(clip_model, classnames, n_prm, n_ctx, ctx_init, prec)  # Adattata per ricevere cfg
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.preprocess = preprocess
        self.dtype = clip_model.dtype  # Per supporto a FP16

    def forward(self, image):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        # Converto le immagini al tipo di dato corretto
        image_features = self.image_encoder(image.to(self.dtype))  # Casting al dtype corretto (es. fp16)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Chiamo il prompt_learner, passando l'immagine
        prompts = self.prompt_learner(image_features)  # Prompt condizionati su ciascuna immagine

        logits = []
        for pts_i, imf_i in zip(prompts, image_features):
            # Genero le caratteristiche del testo
            text_features = self.text_encoder(pts_i, tokenized_prompts)
            text_features = text_features.mean(dim=0)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            # Calcolo il prodotto scalare tra immagine e testo
            l_i = logit_scale * imf_i @ text_features.t()
            logits.append(l_i)
        logits = torch.stack(logits)

        return logits
