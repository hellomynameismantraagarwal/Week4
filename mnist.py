import torch
import torch.nn as nn
from torchvision.datasets import MNIST
from torchvision import transforms #used to convert images to tensors
from torch.utils.data import dataloader
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device", device)



print("Hell")