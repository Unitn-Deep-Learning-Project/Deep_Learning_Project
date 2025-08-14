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

class FeatureSelector(nn.Module):
    def __init__(self, dim=512, l1_lambda=1e-3): # 512 è la dimensione del joint embedding space
        super().__init__()
        self.weights = nn.Parameter(torch.ones(dim)) # [512], all'inizio sono tutti inizializzati a 1
        self.l1_lambda = l1_lambda

    def forward(self, image_feat, text_feat):
        w = self.weights
        w = torch.nn.functional.softplus(w)
        # print(w)

        # Applichiamo il peso alle feature di immagine e testo
        image_feat = image_feat * w  # [512]
        text_feat = text_feat * w.unsqueeze(0)  # [num_classes, 512]
        return image_feat, text_feat

    def regularization_loss(self):
        return self.l1_lambda * torch.norm(self.weights, p=1)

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

    def forward(self, im_features):
        prefix = self.token_prefix  # [n_cls, 1, ctx_dim]
        suffix = self.token_suffix  # [n_cls, *, ctx_dim]
        ctx = self.ctx              # [n_ctx, ctx_dim]

        # Adattiamo il contesto in base alla feature dell'immagine
        bias = self.meta_net(im_features)  # [batch_size, ctx_dim]
        bias = bias.unsqueeze(1)           # [batch_size, 1, ctx_dim]
        ctx = ctx.unsqueeze(0)             # [1, n_ctx, ctx_dim]
        ctx_shifted = ctx + bias           # [batch_size, n_ctx, ctx_dim]

        prompts = []
        for ctx_shifted_i in ctx_shifted:
            ctx_i = ctx_shifted_i.unsqueeze(0).expand(self.n_cls, -1, -1)  # Copia il contesto per tutte le classi
            pts_i = self.construct_prompts(ctx_i, prefix, suffix)  # [n_cls, n_tkn, ctx_dim]
            prompts.append(pts_i)
        prompts = torch.stack(prompts)  # [batch_size, n_cls, n_tkn, ctx_dim]

        return prompts

class CoCoOpClip(nn.Module):
    def __init__(self, classnames, n_ctx, ctx_init, lambda_feature_selector=1e-4, prec="fp32"):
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
        self.feature_selector = FeatureSelector(512, lambda_feature_selector)

    def forward(self, image):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        # Estrai le image features dal vision encoder
        image_features = self.image_encoder(image.to(self.dtype))

        # Ottieni i prompt condizionati
        prompts = self.prompt_learner(image_features)

        logits = []
        for pts_i, imf_i in zip(prompts, image_features):
            text_features = self.text_encoder(pts_i, tokenized_prompts)

            imf_i, text_features = self.feature_selector(imf_i, text_features)

            imf_i = imf_i / imf_i.norm()
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            l_i = logit_scale * imf_i @ text_features.t()
            logits.append(l_i)

        logits = torch.stack(logits)
        return logits

