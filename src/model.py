from torch import nn


def network():
    # Sequential is an nn.Module. Each row is one flattened image.
    return nn.Sequential(
        nn.Linear(784, 512), nn.ReLU(),
        nn.Linear(512, 256), nn.ReLU(),
        nn.Linear(256, 10)
    )

