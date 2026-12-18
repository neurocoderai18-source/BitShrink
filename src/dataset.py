import torch
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import check_integrity
from pathlib import Path
import subprocess


def dataset(train):
    # Use the dataset authors' HTTPS mirror. torchvision checks archive MD5s.
    FashionMNIST.mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
    try:
        return FashionMNIST("data", train=train, download=True)
    except RuntimeError as error:
        if "Error downloading" not in str(error):
            raise
        # Some networks reset Python's HTTPS connections. Retry via curl.
        for filename, checksum in FashionMNIST.resources:
            target = Path("data/FashionMNIST/raw") / filename
            if not check_integrity(str(target), checksum):
                url = FashionMNIST.mirrors[0] + filename
                subprocess.run(["curl", "-fL", "--retry", "3", url, "-o", target], check=True)
                if not check_integrity(str(target), checksum):
                    raise RuntimeError(f"Checksum mismatch for {filename}")
        return FashionMNIST("data", train=train, download=True)


def training_split():
    data = dataset(True)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))
    return data, order[:55000], order[55000:]


def pixels(data):
    return data.data.float().div_(255).flatten(1)

