import torch
from torchvision.datasets import FashionMNIST


def dataset(train):
    # Use the dataset authors' HTTPS mirror. torchvision checks archive MD5s.
    FashionMNIST.mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
    return FashionMNIST("data", train=train, download=True)


def training_split():
    data = dataset(True)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))
    return data, order[:55000], order[55000:]


def pixels(data):
    return data.data.float().div_(255).flatten(1)

