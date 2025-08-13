# This file is used to run your functions and print the results
# Please write your fuctions or classes in the functions.py

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import torchvision
from PIL import Image
from skimage import io
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm

# Import everything from functions.py file
from functions import *


# pip install git+https://github.com/openai/CLIP.git
 
if __name__ == "__main__":
    #main_cocoop(5,8, 4, 0.002, 0.0125, 0.9, 30, 3, "exp_1", 16, "", True)
    #main_cocoop(1, 8, 4, 0.002, 0.0125, 0.9, 10, 3, "exp_2", 6, "a detailed colored flower of type", True) # Nel paper consigliavano di usare context vector più corti (4) e inizializzare il contesto con qualcosa di significativo rispetto al task.
    #main_cocoop(1, 8, 4, 0.002, 0.0125, 0.9, 10, 3, "exp_3", 4, "a photo of a", True) 
    #main_cocoop(3, 8, 4, 0.002, 0.0125, 0.9, 30, 3, "exp_4", 4, "a photo of a", True) 
    main_cocoop(1, 8, 2, 1e-3, 1e-4, 0.9, 10, 2, "exp_1", 5, 4, ["a photo of a", "a flower of type", "close-up view of a", "a floral view of", "a detailed photo of"], True) # Nel paper consigliavano di usare context vector più corti (4) e inizializzare il contesto con qualcosa di significativo rispetto al task. Per questo esperimento ho salvato il modello