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
    main_eco(1, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_1", 2, 6, ["a close-up photo of a vibrant", "a detailed colored flower of type"], "end", False, True) # 84.17%
    # main_eco(1, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_2", 2, 4, ["a photo of a", "a flower of type"], "end", False, True) # 83.63%
    # main_coop(1, 1, 0.002, 0.0125, 0.9, 200, 3, "exp_2", 6,4, ["a photo of a", "a flower of type", "a bloom of type", "a picture of a", "close-up picture of a", "close-up photo of a"], "end", False, True) # La GPU non ha abbastanza spazio
