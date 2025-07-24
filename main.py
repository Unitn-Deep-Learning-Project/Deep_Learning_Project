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

if __name__ == "__main__":
    main_cocoop(3, 8, 4, 0.002, 0.0125, 0.9, 30, 3, 1e-6, "exp_1", 6, "a detailed colored flower of type", True)
    #main_cocoop(3, 8, 4, 0.002, 0.0125, 0.9, 30, 3, 1e-5, "exp_2", 6, "a detailed colored flower of type", True)
    #main_cocoop(3, 8, 4, 0.002, 0.0125, 0.9, 30, 3, 1e-4, "exp_3", 6, "a detailed colored flower of type", True)
    #main_cocoop(3, 8, 4, 0.002, 0.0125, 0.9, 30, 3, 5e-4, "exp_4", 6, "a detailed colored flower of type", True)
    #main_cocoop(3, 8, 4, 0.002, 0.0125, 0.9, 30, 3, 1e-3, "exp_5", 6, "a detailed colored flower of type", True)