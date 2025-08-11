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
    # main_coop(5, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_1", 16, "", "middle", False, True)
    # main_coop(1, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_2", 16, "", "middle", False, True)
    # main_coop(1, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_3", 4, "a photo of a", "end", False, True)
    # main_coop(1, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_4", 6, "a detailed colored flower of type", "end", False, True)
    main_coop(1, 100, 32, 0.002, 0.0125, 0.9, 200, 3, "exp_5", 6, "a close-up photo of a vibrant", "end", False, False)