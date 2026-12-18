from pathlib import Path
import hashlib
import subprocess
import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity, extract_archive
from src.dataset import dataset
from src.quantization import limit

CASES = ("fashion-mlp", "fashion-cnn", "cifar-mlp", "cifar-cnn")
SEEDS = (42, 123, 456, 789, 2026)
ROOT = Path("models/v2")
OUT = Path("results/v2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(case):
    if case not in CASES:
        raise ValueError(case)
    channels, side = (1, 28) if case.startswith("fashion") else (3, 32)
    if case.endswith("mlp"):
        return nn.Sequential(nn.Flatten(), nn.Linear(channels*side**2, 512), nn.ReLU(),
                             nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))
    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32*(side//4)**2, 128), nn.ReLU(), nn.Linear(128, 10))


def layers(model):
    return [m for m in model if isinstance(m, (nn.Linear, nn.Conv2d))]


def split(n):
    order = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    return order[:-5000], order[-5000:]


def data(case, train=True):
    if case.startswith("fashion"):
        source = dataset(train)
        images = source.data.unsqueeze(1)
    else:
        try:
            source = CIFAR10("data", train=train, download=True)
        except (OSError, RuntimeError):
            path = Path("data") / CIFAR10.filename
            subprocess.run(["curl", "-fL", "--retry", "3", CIFAR10.url, "-o", path], check=True)
            if not check_integrity(str(path), CIFAR10.tgz_md5):
                raise RuntimeError("CIFAR-10 archive checksum failed")
            extract_archive(str(path), "data")
            source = CIFAR10("data", train=train)
        images = torch.from_numpy(source.data).permute(0, 3, 1, 2).contiguous()
    return images.float()/255, torch.as_tensor(source.targets), source.classes


def grid(w, bits, channel=False):
    # Axis zero is the output unit for both dense and convolutional weights.
    bound = limit(bits)
    axes = tuple(range(1, w.ndim)) if channel else tuple(range(w.ndim))
    peak = w.abs().amax(dim=axes, keepdim=True)
    step = torch.where(peak == 0, 1., peak/bound)
    return (w/step).round().clamp(-bound, bound), step


def fake(w, bits):
    codes, step = grid(w.detach(), bits)
    # The forward value is rounded. Only the identity term carries gradients.
    return codes*step + (w - w.detach())


def forward(model, x, bits=None):
    if bits is None:
        return model(x)
    params = {name: fake(w, bits) for name, w in model.named_parameters() if name.endswith("weight")}
    return torch.func.functional_call(model, params, (x,))


@torch.inference_mode()
def predict(model, x, bits=None):
    model.eval()
    device = next(model.parameters()).device
    scores = torch.cat([forward(model, b.to(device), bits) for b in x.split(256)])
    confidence, label = scores.softmax(1).max(1)
    return label.cpu(), confidence.cpu()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(model, path):
    torch.save(model.state_dict(), path)
    path.with_suffix(".sha256").write_text(digest(path))


def restore(case, path):
    if digest(path) != path.with_suffix(".sha256").read_text():
        raise ValueError(f"Checkpoint checksum failed for {path.name}")
    model = build(case)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
