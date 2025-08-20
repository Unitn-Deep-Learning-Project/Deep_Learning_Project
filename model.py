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
        n_cls = len(classnames)
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.n_prm = n_prm
        vis_dim = clip_model.visual.output_dim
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
            ctx_vectors = torch.empty(n_prm, n_ctx, self.ctx_dim, dtype=dtype)
            torch.nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = [("X " * n_ctx).strip() for _ in range(n_prm)]

        print(f"Initial context: '{prompt_prefix}'")
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)

        # Meta net con due heads separate
        hidden_dim = vis_dim // 16
        dropout_rate = 0.2
        self.shared_fc = nn.Sequential(
            nn.Linear(vis_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )
        
        self.ctx_shift_head = nn.Sequential(
            nn.Linear(hidden_dim, n_prm * self.ctx_dim),
            nn.Dropout(dropout_rate)     # Dropout layer for this head
        )
        
        self.weight_mask_head = nn.Sequential(
            nn.Linear(hidden_dim, n_prm),
        )

        if prec == "fp16":
            self.shared_fc.half()
            self.ctx_shift_head.half()
            self.weight_mask_head.half()

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [[prefix + " " + name + "." for name in classnames] for prefix in prompt_prefix]

        tokenized_prompts = torch.stack([clip.tokenize(p) for p in prompts]).to(clip_model.token_embedding.weight.device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :, :1, :])
        self.register_buffer("token_suffix", embedding[:, :, 1 + n_ctx:, :])

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.n_prm = n_prm
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat([prefix, ctx, suffix], dim=2)
        return prompts

    def forward(self, im_features):
        batch_size = im_features.shape[0]
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx.unsqueeze(0)  # [1, n_prm, n_ctx, ctx_dim]

        # Passaggio condiviso
        hidden = self.shared_fc(im_features)  # [batch_size, hidden_dim]

        # Head separate
        ctx_shift = self.ctx_shift_head(hidden).view(batch_size, self.n_prm, 1, self.ctx_dim)  # [batch_size, n_prm, 1, ctx_dim]
        ctx_shifted = ctx + ctx_shift  # [batch_size, n_prm, n_ctx, ctx_dim]

        prompts = []
        for i in range(batch_size):
            ctx_i = ctx_shifted[i].unsqueeze(1).expand(-1, self.n_cls, -1, -1)  # [n_prm, n_cls, n_ctx, ctx_dim]
            pts_i = self.construct_prompts(ctx_i, prefix, suffix)  # [n_prm, n_cls, n_tkn, ctx_dim]
            prompts.append(pts_i)
        prompts = torch.stack(prompts)  # [batch_size, n_cls, n_tkn, ctx_dim]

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

        hidden = self.prompt_learner.shared_fc(image_features)
        weight_mask = self.prompt_learner.weight_mask_head(hidden)
        weight_mask = torch.softmax(weight_mask, dim=-1)  # softmax per avere pesi positivi e somma 1
        weight_mask = weight_mask.unsqueeze(2).unsqueeze(2)   # [n_prm, 1, 1] per broadcasting

        # Chiamo il prompt_learner, passando l'immagine
        prompts = self.prompt_learner(image_features)  # Prompt condizionati su ciascuna immagine

        logits = []

        for idx, (pts_i, imf_i) in enumerate(zip(prompts, image_features)):
            # Genero le caratteristiche del testo
            text_features = self.text_encoder(pts_i, tokenized_prompts)
            text_features = (text_features * weight_mask[idx]).sum(dim=0)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            # Calcolo il prodotto scalare tra immagine e testo
            l_i = logit_scale * imf_i @ text_features.t()
            logits.append(l_i)
        logits = torch.stack(logits)

        return logits
