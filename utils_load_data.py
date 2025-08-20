# Add functions or classes used for data loading and preprocessing

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torch.nn.functional as F
from PIL import Image
from skimage import io
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision
from torchvision import transforms
from PIL import Image
from skimage import io
from torch.utils.data import TensorDataset, DataLoader
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import csv
from collections import OrderedDict
from enum import Enum
import pickle
import copy
import os
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm
from torchvision import transforms

CLASS_NAMES = ["pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea", "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood", "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle", "yellow iris", "globe-flower", "purple coneflower", "peruvian lily", "balloon flower", "giant white arum lily", "fire lily", "pincushion flower", "fritillary", "red ginger", "grape hyacinth", "corn poppy", "prince of wales feathers", "stemless gentian", "artichoke", "sweet william", "carnation", "garden phlox", "love in the mist", "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort", "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily", "poinsettia", "bolero deep blue", "wallflower", "marigold", "buttercup", "oxeye daisy", "common dandelion", "petunia", "wild pansy", "primula", "sunflower", "pelargonium", "bishop of llandaff", "gaura", "geranium", "orange dahlia", "pink-yellow dahlia?", "cautleya spicata", "japanese anemone", "black-eyed susan", "silverbush", "californian poppy", "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy", "gazania", "azalea", "water lily", "rose", "thorn apple", "morning glory", "passion flower", "lotus", "toad lily", "anthurium", "frangipani", "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow", "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum", "bee balm", "ball moss", "foxglove", "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia", "blanket flower", "trumpet creeper", "blackberry lily"]


def log_values(writer, step, loss, accuracy, prefix):
    writer.add_scalar(f"{prefix}/loss", loss, step)
    writer.add_scalar(f"{prefix}/accuracy", accuracy, step)

def online_augment(image, preprocess):
    augment_transform = transforms.Compose([
        transforms.RandomAffine(degrees=(0, 3), translate=(0.02, 0.02), scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.2),
    ])
    image = augment_transform(image)
    return preprocess(image)

def get_data(transform=None, data_dir="./data"):
    """Load Flowers102 train, validation and test sets.
    Args:
        data_dir (str): Directory where the dataset will be stored.
        transform (torch.Compose)
    Returns:
        tuple: A tuple containing the train, validation, and test sets.
    """
    train = torchvision.datasets.Flowers102(root=data_dir, split="train", download=True, transform=lambda x: online_augment(x, transform))
    val = torchvision.datasets.Flowers102(root=data_dir, split="val", download=True, transform=transform)
    test = torchvision.datasets.Flowers102(root=data_dir, split="test", download=True, transform=transform)
    return train, val, test
    

def base_novel_categories(dataset):
    # set returns the unique set of all dataset classes
    all_classes = set(dataset._labels)
    # and let's count them
    num_classes = len(all_classes)

    # here list(range(num_classes)) returns a list from 0 to num_classes - 1
    # then we slice the list in half and generate base and novel category lists
    base_classes = list(range(num_classes))[:num_classes//2]
    novel_classes = list(range(num_classes))[num_classes//2:]
    return base_classes, novel_classes

def visualize_base_and_novel_classes():
    _, _, tmp_test = get_data()
    base_classes, novel_classes = base_novel_categories(tmp_test)
    print("Base Class Names:", [(i, CLASS_NAMES[i]) for i in base_classes])
    print("Novel Class Names:", [(i, CLASS_NAMES[i]) for i in novel_classes])
    
def split_data(dataset, base_classes):
    # these two lists will store the sample indexes
    base_categories_samples = []
    novel_categories_samples = []

    # we create a set of base classes to compute the test below in O(1)
    # this is optional and can be removed
    base_set = set(base_classes)

    # here we iterate over sample labels and also get the correspondent sample index
    for sample_id, label in enumerate(dataset._labels):
        if label in base_set:
            base_categories_samples.append(sample_id)
        else:
            novel_categories_samples.append(sample_id)

    # here we create the dataset subsets
    # the torch Subset is just a wrapper around the dataset
    # it simply stores the subset indexes and the original dataset (your_subset.dataset)
    # when asking for sample i in the subset, torch will look for its original position in the dataset and retrieve it
    # https://pytorch.org/docs/stable/data.html#torch.utils.data.Subset
    base_dataset = torch.utils.data.Subset(dataset, base_categories_samples)
    novel_dataset = torch.utils.data.Subset(dataset, novel_categories_samples)
    return base_dataset, novel_dataset

def generate_dataset_augmented_with_mixup(dataset, num_classes, n_aug_per_class=6, alpha=0.2, label_smoothing=0.05):
    """
    Generate offline mixup samples starting from an existing dataset.
    Also applies label smoothing to the original data.

    Args:
        dataset: list of tuples (image, label)
        num_classes: total number of classes
        n_aug_per_class: number of mixup samples to generate per class
        alpha: beta distribution parameter for mixup
        label_smoothing: smoothing value applied to labels

    Returns:
        TensorDataset containing both original and mixup-augmented samples
    """
    images, labels = zip(*dataset)
    images = list(images)
    labels = list(labels)

    mixed_images = []
    mixed_labels = []

    # Convert original labels to one-hot encoding
    onehot_labels = [F.one_hot(torch.tensor(l), num_classes=num_classes).float() for l in labels]

    # Apply label smoothing to original labels
    if label_smoothing > 0.0:
        smooth_value = label_smoothing / num_classes
        onehot_labels = [lbl * (1.0 - label_smoothing) + smooth_value for lbl in onehot_labels]

    # Add original data (with smoothed labels) to the dataset
    mixed_images.extend(images)
    mixed_labels.extend(onehot_labels)

    # Group indices by class
    class_to_indices = {c: [] for c in range(num_classes)}
    for idx, lbl in enumerate(labels):
        class_to_indices[lbl].append(idx)

    # For each class
    for c in range(num_classes):
        # Randomly select n_aug_per_class samples from class c
        chosen_indices = np.random.choice(class_to_indices[c], size=n_aug_per_class, replace=False)
        for idx1 in chosen_indices:
            # Pick a second random sample from the entire dataset (different from the first)
            idx2 = np.random.randint(0, len(images))
            while idx2 == idx1:
                idx2 = np.random.randint(0, len(images))  # ensure they are not the same

            lam = np.random.beta(alpha, alpha)

            img1 = images[idx1]
            img2 = images[idx2]

            label1 = onehot_labels[idx1]
            label2 = onehot_labels[idx2]

            # Mix images and labels
            mixed_img = lam * img1 + (1 - lam) * img2
            mixed_label = lam * label1 + (1 - lam) * label2

            mixed_images.append(mixed_img)
            mixed_labels.append(mixed_label)

    # Stack all images and labels into tensors
    mixed_images = torch.stack(mixed_images)
    mixed_labels = torch.stack(mixed_labels)

    return TensorDataset(mixed_images, mixed_labels)