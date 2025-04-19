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

# warmup trick

if __name__ == "__main__":
    main_coop(100, 32, 0.002, 0.0015, 0.9, 200, "exp_1", 16, "", "end", False)