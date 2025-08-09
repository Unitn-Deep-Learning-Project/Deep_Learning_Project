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
import os
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final # Layer di normalizzazione finale
        self.text_projection = clip_model.text_projection # Matrice che serve a mappare gli embedding restituiti dall'encoder in uno spazio di dimensione confrontabile a quello delle immagini
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding
        x = x.permute(1, 0, 2)  # [batch_size, n_ctx, transformer.width] -> [n_ctx, batch_size, transformer.width]
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # [n_ctx, batch_size, transformer.width] -> [batch_size, n_ctx, transformer.width]
        x = self.ln_final(x).type(self.dtype)
        # Take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection # [num_classes, embeddings]

        return x
        
class PromptLearner(nn.Module):
    def __init__(self, clip_model, classnames, n_ctx, ctx_init, prec="fp16"):
        super().__init__()
        n_cls = len(classnames)  # Ottengo il numero di classi
        ctx_dim = clip_model.ln_final.weight.shape[0]  # Dimensione dell’embedding dei token testuali
        vis_dim = clip_model.visual.output_dim  # Output del visual encoder (necessario per meta_net)
        _tokenizer = _Tokenizer()

        dtype = torch.float16 if prec == "fp16" else torch.float32

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init).to(clip_model.token_embedding.weight.device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]  # Escludo [SOS] e [EOS]
            prompt_prefix = ctx_init
        else:
            print("Initializing a generic context")
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            torch.nn.init.normal_(ctx_vectors, std=0.02)  # Inizializzazione random
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f"Initial context: '{prompt_prefix}'")
        print(f"Number of context words (tokens): {n_ctx}")

        # Questi sono i context da ottimizzare (adesso condivisi da tutte le classi)
        self.ctx = nn.Parameter(ctx_vectors)  # [n_ctx, ctx_dim]

        # meta_net genera uno shift condizionato all’immagine
        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, vis_dim // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(vis_dim // 16, ctx_dim)),
        ]))

        if prec == "fp16":
            self.meta_net.half()

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(clip_model.token_embedding.weight.device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # Token [SOS]
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # Token CLS, [EOS]

        self.n_cls = n_cls
        self.n_ctx = n_ctx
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
        ], dim=1)

        return prompts

    def forward(self, im_features, target, name):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx

        # Calcola bias
        bias = self.meta_net(im_features)  # [batch_size, ctx_dim]

        # ===== Salvataggio bias e target =====
        save_path = "bias_target_" + name + ".pt"
        data_to_save = {"bias": bias.detach().cpu(), "target": target.detach().cpu()}

        if os.path.exists(save_path):
            old_data = torch.load(save_path)
            old_data["bias"] = torch.cat([old_data["bias"], data_to_save["bias"]], dim=0)
            old_data["target"] = torch.cat([old_data["target"], data_to_save["target"]], dim=0)
            torch.save(old_data, save_path)
        else:
            torch.save(data_to_save, save_path)
        # =====================================

        bias = bias.unsqueeze(1)  # [batch_size, 1, ctx_dim]
        ctx = ctx.unsqueeze(0)  # [1, n_ctx, ctx_dim]
        ctx_shifted = ctx + bias  # [batch_size, n_ctx, ctx_dim]

        prompts = []
        for ctx_shifted_i in ctx_shifted:
            ctx_i = ctx_shifted_i.unsqueeze(0).expand(self.n_cls, -1, -1)
            pts_i = self.construct_prompts(ctx_i, prefix, suffix)
            prompts.append(pts_i)
        prompts = torch.stack(prompts)  # [batch_size, n_cls, n_tkn, ctx_dim]

        return prompts

    def forward_coop(self):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx

        # If CoOp, expand the ctx for all classes
        if ctx.dim() == 2:  # Se ctx è formato così: [n_ctx, ctx_dim] (tutte le classi condividono lo stesso contesto)
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)  # [1, n_ctx, ctx_dim] -> [n_cls, n_ctx, ctx_dim] Abbiamo sostanzialmente espanso il tensore lungo la prima dimensione (1), ottenendo quindi un tensore

        prompts = torch.cat(
            # I tensori sono uniti lungo la dimensione 1 e quindi il tensore finale avrà dimensione [n_cls, 1 + n_ctx + *, dim]
            [
                prefix,  # (n_cls, 1, dim)
                ctx,  # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )

        return prompts

class CoCoOpClip(nn.Module):
    def __init__(self, classnames, n_ctx, ctx_init, prec="fp32"):
        super().__init__()
        # available models = ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
        clip_model, preprocess = clip.load("ViT-B/16")
        clip_model.float()

        if prec == "fp16":
            clip_model.half()  # Impostiamo il modello in fp32 inizialmente

        self.prompt_learner = PromptLearner(clip_model, classnames, n_ctx, ctx_init, prec)  # Adattata per ricevere cfg
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.preprocess = preprocess
        self.dtype = clip_model.dtype  # Per supporto a FP16

    def forward(self, image, target, name):
        # tokenized_prompts = self.tokenized_prompts
        # logit_scale = self.logit_scale.exp()
        #
        # # Converto le immagini al tipo di dato corretto
        # image_features = self.image_encoder(image.to(self.dtype))  # Casting al dtype corretto (es. fp16)
        # image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        #
        # # Chiamo il prompt_learner, passando l'immagine
        # prompts = self.prompt_learner(image_features, target, name)  # Prompt condizionati su ciascuna immagine
        #
        # logits = []
        # for pts_i, imf_i in zip(prompts, image_features):
        #     # Genero le caratteristiche del testo
        #     text_features = self.text_encoder(pts_i, tokenized_prompts)
        #     text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        #     # Calcolo il prodotto scalare tra immagine e testo
        #     l_i = logit_scale * imf_i @ text_features.t()
        #     logits.append(l_i)
        # logits = torch.stack(logits)
        #
        # return logits

        image_features = self.image_encoder(image)

        prompts = self.prompt_learner.forward_coop()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        return logits
