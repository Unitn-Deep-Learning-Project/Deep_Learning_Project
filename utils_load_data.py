# Add functions or classes used for data loading and preprocessing
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import torchvision
import torch.nn.functional as F
from PIL import Image
from skimage import io
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from tqdm import tqdm
from torchvision import transforms

CLASS_NAMES = ["pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea", "english marigold",
               "tiger lily", "moon orchid", "bird of paradise", "monkshood", "globe thistle", "snapdragon",
               "colt's foot", "king protea", "spear thistle", "yellow iris", "globe-flower", "purple coneflower",
               "peruvian lily", "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
               "fritillary", "red ginger", "grape hyacinth", "corn poppy", "prince of wales feathers",
               "stemless gentian", "artichoke", "sweet william", "carnation", "garden phlox", "love in the mist",
               "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
               "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily", "poinsettia",
               "bolero deep blue", "wallflower", "marigold", "buttercup", "oxeye daisy", "common dandelion", "petunia",
               "wild pansy", "primula", "sunflower", "pelargonium", "bishop of llandaff", "gaura", "geranium",
               "orange dahlia", "pink-yellow dahlia?", "cautleya spicata", "japanese anemone", "black-eyed susan",
               "silverbush", "californian poppy", "osteospermum", "spring crocus", "bearded iris", "windflower",
               "tree poppy", "gazania", "azalea", "water lily", "rose", "thorn apple", "morning glory",
               "passion flower", "lotus", "toad lily", "anthurium", "frangipani", "clematis", "hibiscus", "columbine",
               "desert-rose", "tree mallow", "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum",
               "bee balm", "ball moss", "foxglove", "bougainvillea", "camellia", "mallow", "mexican petunia",
               "bromelia", "blanket flower", "trumpet creeper", "blackberry lily"]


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
    train = torchvision.datasets.Flowers102(root=data_dir, split="train", download=True,
                                            transform=lambda x: online_augment(x, transform))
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
    base_classes = list(range(num_classes))[:num_classes // 2]
    novel_classes = list(range(num_classes))[num_classes // 2:]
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


def mixup_collate(batch, alpha=0.4, label_smoothing=0.05):
    # MIXUP PART
    num_classes = len(CLASS_NAMES) // 2

    images, labels = zip(*batch)  # separate images and labels
    images = torch.stack(images)  # [B, C, H, W]
    labels = torch.tensor(labels)  # [B]

    # Sample lambda from Beta distribution
    lam = np.random.beta(alpha, alpha)

    # Create shuffled indices
    indices = torch.randperm(images.size(0))

    # Mix images
    mixed_images = lam * images + (1 - lam) * images[indices]

    # Convert to one-hot
    labels_onehot = F.one_hot(labels, num_classes=num_classes).float()
    labels_shuffled = F.one_hot(labels[indices], num_classes=num_classes).float()

    # Mix labels (soft labels)
    mixed_labels = lam * labels_onehot + (1 - lam) * labels_shuffled

    # LABEL SMOOTHING PART
    if label_smoothing > 0.0:
        smooth_value = label_smoothing / num_classes
        mixed_labels = mixed_labels * (1.0 - label_smoothing) + smooth_value

    return mixed_images, mixed_labels