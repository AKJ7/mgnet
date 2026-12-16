"""Shared helpers: device, CIFAR-10, augmentation, the model, and environment overrides for other machines."""

import json
import math
import os
from pathlib import Path
from typing import Tuple

import torch
import torchvision.datasets as datasets
from torch import Tensor

from mgnet.model import MGNet, default_device, mgnet

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def device() -> torch.device:
    return default_device()


def synchronize(dev: torch.device) -> None:
    """Wait for the accelerator (for timing); a no-op on the CPU."""
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    elif dev.type == 'xpu':
        torch.xpu.synchronize()


def data_root(default: Path) -> Path:
    """The CIFAR-10 directory: MGNET_DATA if set (e.g. on Kaggle), else `default`."""
    return Path(os.environ.get('MGNET_DATA', str(default)))


def seed(default: int = 0) -> int:
    """The run's seed: MGNET_SEED if set, else `default`."""
    return int(os.environ.get('MGNET_SEED', default))


def load_cifar10(root: Path) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    CIFAR-10 as uint8 image tensors (N, 3, 32, 32) and labels, kept on the CPU.

    Batches move to the accelerator one at a time. On an integrated GPU, whose memory is system
    RAM, holding the data and running the augmentation's indexing kernels there costs about 1 GB
    of RAM for no speed gain at this size.
    """
    out = []
    for train in (True, False):
        ds = datasets.CIFAR10(str(root), train=train, download=False)
        images = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        labels = torch.tensor(ds.targets, dtype=torch.long)
        out += [images, labels]
        del ds
    return out[0], out[1], out[2], out[3]


def normalize(images: Tensor) -> Tensor:
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255.0 - mean) / std


def augment(images: Tensor, generator: torch.Generator) -> Tensor:
    """Random 32x32 crop of the 4-pixel zero-padded image and a random horizontal flip (on the images' device)."""
    n = images.shape[0]
    padded = torch.nn.functional.pad(images, (4, 4, 4, 4))
    # The offsets come from a CPU generator (reproducible) and move to the images' device.
    dx = torch.randint(0, 9, (n,), generator=generator).to(images.device)
    dy = torch.randint(0, 9, (n,), generator=generator).to(images.device)
    base = torch.arange(32, device=images.device)
    rows = (dy[:, None] + base[None, :])[:, :, None].expand(n, 32, 32)
    cols = (dx[:, None] + base[None, :])[:, None, :].expand(n, 32, 32)
    idx = torch.arange(n, device=images.device)[:, None, None]
    out = padded.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)
    flip = (torch.rand(n, generator=generator) < 0.5).to(images.device)
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def build_model(channels: int, steps: int, levels: int = 4, smoother: str = 'jacobi') -> MGNet:
    return mgnet(smoother, in_channels=3, n_chan_u=channels, n_chan_f=channels, n_classes=10, n_iter=[steps] * levels)


def cosine_lr(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * peak * (1 + math.cos(math.pi * progress))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)
