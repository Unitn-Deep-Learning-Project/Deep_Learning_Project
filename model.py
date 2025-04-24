# Add the class of your model only
# Here is where you define the architecture of your model using pytorch

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import torchvision
from PIL import Image
from skimage import io
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final # Layer di normalizzazione finale
        self.text_projection = clip_model.text_projection # Matrice che serve a mappare gli embedding restituiti dall'encoder in uno spazio di dimensione confrontabile a quello delle immagini

    def forward(self, prompts, tokenized_prompts):
        # prompts: [n_prm, n_cls, seq_len, embed_dim]
        n_prm, n_cls, seq_len, embed_dim = prompts.shape
        batch_size = n_prm * n_cls

        # Flatten per batchare: [batch_size, seq_len, embed_dim]
        x = prompts.view(batch_size, seq_len, embed_dim)
        tokenized_prompts = tokenized_prompts.view(batch_size, -1)  # [batch_size, seq_len]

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

# [SOS] + [context] + [class name] + [EOS] è la struttura del prompt, dove [SOS] è il token d'inizio della sequenza, mentre [EOS] è il token di fine della sequenza. [class name] decidiamo un po' noi dove metterlo.
class PromptLearner(nn.Module):
    def __init__(self, clip_model, classnames, n_prm, n_ctx, ctx_init, class_token_position, csc=False):
        super().__init__()
        n_cls = len(classnames) # Ottengo il numero di classi
        ctx_dim = clip_model.ln_final.weight.shape[0] # Dimensione dell’embedding dei token testuali
        _tokenizer = _Tokenizer()

        if ctx_init: # ctx_init è il contesto d'inizializzazione se l'abbiamo inserito. Es: "a_photo_of"
            assert n_prm == len(ctx_init), f"Mismatch: n_prm ({n_prm}) must equal len(ctx_init) ({len(ctx_init)})"

            ctx_init = [s.replace("_", " ") for s in ctx_init] # Sostituisce gli underscore con spazi -> "a photo of"
            n_ctx = len(ctx_init[0].split(" ")) # Si ottengono il numero di parole del contesto
            prompt = clip.tokenize(ctx_init).to(clip_model.token_embedding.weight.device) # Tokenizza la stringa ctx_init usando il tokenizer di CLIP. Ogni parola è convertita in un id
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt) # Dalla rappresentazione numerica del contesto otteniamo gli embedding (catturano il significato semantico dei token). Si ha un vettore numerico, per ogni token
            ctx_vectors = embedding[:, 1 : 1 + n_ctx, :] # Escludo gli embedding che riguardano il token [SOS] e [EOS] -> [n_prm, sequence_length, embedding_size]
            prompt_prefix = ctx_init
        else: # non abbiamo inserito alcun contesto d'inizializzazione
            if csc: # Se abbiamo scelto di usare il class specific context (ogni classe ha il suo contesto)
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_prm, n_cls, n_ctx, ctx_dim) # [n_cls, n_ctx, ctx_dim]
            else: # Tutte le classi condividono lo stesso contesto
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_prm, n_ctx, ctx_dim) # [n_prm, n_ctx, ctx_dim]
            # Nota: in ogni caso ogni token avrà un embedding di dimensione ctx_dim (512)
            torch.nn.init.normal_(ctx_vectors, std=0.02) # Si inizializza casualmente ctx_vectors con una distribuzione gaussian con deviazione standard 0.02
            prompt_prefix = [("X " * n_ctx).strip() for _ in range(n_prm)] # Otteniamo la stringa "X X X X X", con tante X quante sono il numero di parole nel contesto

        print(f"Initial context: '{prompt_prefix}'")
        print(f"Number of context words (tokens): {n_ctx}")

        # These are the `prompts` we want to optimize
        self.ctx = nn.Parameter(ctx_vectors) # Contassegniamo il tensore come un parametro di un modello, in quanto deve essere imparato e ottimizzato

        classnames = [name.replace("_", " ") for name in classnames] # Lista che contiene i nomi di tutte le classi
        name_lens = [len(_tokenizer.encode(name)) for name in classnames] # Lista che contiene il numero di token generati per ogni nome di classe.
        prompts = [[prefix + " " + name + "." for name in classnames] for prefix in prompt_prefix] # Lista che contiene i prompt per ogni classe. Es: ["a photo of a dog", "a photo of a dick", ...]

        #print("+++")
        #print("Prompts:")
        #for p in prompts:
        #    print(p)
        #print("+++")

        tokenized_prompts = torch.stack([clip.tokenize(p) for p in prompts])  # shape: [num_prm, num_class, 77]
        tokenized_prompts = tokenized_prompts.to(clip_model.token_embedding.weight.device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts) # Otteniamo gli embedding dei token dei prompt tokenizzati

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        # register_buffer registra un tensore all'interno del modulo (nn.Module) senza trattarlo come un parametro addestrabile.
        # utile per valori che vuoi salvare nello stato del modello, ma che non devono essere aggiornati durante il training.
        self.register_buffer("token_prefix", embedding[:, :, :1, :])  # [num_prm, num_class, 1, 512]
        self.register_buffer("token_suffix", embedding[:, :, 1 + n_ctx:, :])  # [num_prm, num_class, rest, 512]

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.n_prm = n_prm
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = class_token_position

    def forward(self):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx

        # If CoOp, expand the ctx for all classes
        if ctx.dim() == 3: # Se ctx è formato così: [n_prm, n_ctx, ctx_dim] (tutte le classi condividono lo stesso contesto)
            ctx = ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1) # [n_prm, 1, n_ctx, dim] -> [n_prm, n_cls, n_ctx, dim] Abbiamo sostanzialmente espanso il tensore lungo la prima dimensione (1), ottenendo quindi un tensore

        if self.class_token_position == "end":
            prompts = torch.cat( # I tensori sono uniti lungo la dimensione 1 e quindi il tensore finale avrà dimensione [n_cls, 1 + n_ctx + *, dim]
                [
                    prefix,  # [n_prm, n_cls, 1, dim]
                    ctx,     # [n_prm, n_cls, n_ctx, dim]
                    suffix,  # [n_prm, n_cls, *, dim]
                ],
                dim=2,
            )
        else:
            raise ValueError

        return prompts

class CoOpClip(nn.Module):
    def __init__(self, classnames, n_prm, n_ctx, ctx_init, class_token_position, csc=False):
        super().__init__()
        # available models = ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
        clip_model, preprocess = clip.load("ViT-B/16")
        clip_model = clip_model.float()

        self.prompt_learner = PromptLearner(clip_model, classnames, n_prm, n_ctx, ctx_init, class_token_position, csc=csc)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.preprocess = preprocess
        self.mean_text_features = None
    
    def update_mean_text_features(self): # La invoco anche all'interno dell'evaluation
        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)
        self.mean_text_features = text_features.mean(dim=0)

    def forward(self, image):
        image_features = self.image_encoder(image)

        if self.training:
            # In allenamento: media sui prompt -> [n_cls, dim]
            self.update_mean_text_features()
            
        text_features = self.mean_text_features

        # Normalizzazione
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()  # [batch, n_cls]

        return logits