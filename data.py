import torchvision
from torchvision.datasets import CIFAR10, STL10, SVHN
import torchvision.transforms as transforms
import os

# Define global transform for consistency
common_transform = transforms.Compose([
    transforms.Resize((32, 32)),  # Ensure consistent shape across datasets
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Data root
data_root = "./data"

# Download CIFAR-10
_ = CIFAR10(root=data_root, train=True, download=True)
_ = CIFAR10(root=data_root, train=False, download=True)

# Download STL-10
_ = STL10(root=data_root, split="train", download=True)
_ = STL10(root=data_root, split="test", download=True)

# Download SVHN
_ = SVHN(root=data_root, split="train", download=True)
_ = SVHN(root=data_root, split="test", download=True)

print(" All datasets downloaded and cached.")
