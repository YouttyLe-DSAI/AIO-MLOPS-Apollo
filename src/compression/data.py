"""CIFAR-10 on the GPU, with the baseline's split and preprocessing.

The whole data set fits in GPU memory, so the augmentation (RandomCrop 32 with padding 4, horizontal
flip) runs there too: the release node has 4 vCPUs and a DataLoader would be the bottleneck.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from src.baseline.common import MEAN, STD, prepare


def check_split(manifest: dict, reference: dict) -> None:
    """The variants are only comparable with the baseline on the same images."""
    for key in ("indices", "counts", "files_sha256", "class_order"):
        if manifest[key] != reference[key]:
            raise ValueError(f"Dataset differs from the baseline's manifest: {key}")


def check_no_leakage(manifest: dict) -> dict:
    """Calibration images must be training images, and never validation images."""
    train, val, calib = (set(manifest["indices"][k]) for k in ("train", "validation", "calibration"))
    if not calib or not calib <= train or calib & val or train & val:
        raise ValueError("Calibration images must come from the training subset only")
    return {"source": "training subset only", "images": len(calib), "in_train": len(calib & train),
            "in_validation": len(calib & val), "namespace": "official training set (the test set is a separate file)"}


class Cifar10:
    def __init__(self, c: dict, reference_manifest: Path, device: str = "cuda"):
        _, manifest = prepare(c)
        self.manifest = json.loads(json.dumps(manifest))
        check_split(self.manifest, json.loads(Path(reference_manifest).read_text()))
        self.device = device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        raw = datasets.CIFAR10(c["data_root"], train=True)
        test = datasets.CIFAR10(c["data_root"], train=False)
        self.images = {"official_train": self._load(raw.data), "test": self._load(test.data)}
        self.labels = {"official_train": torch.tensor(raw.targets, device=device),
                       "test": torch.tensor(test.targets, device=device)}

    def _load(self, data: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(data).permute(0, 3, 1, 2).contiguous().to(self.device)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() / 255 - self.mean) / self.std

    def split(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        if name == "test":
            return self.images["test"], self.labels["test"]
        ids = torch.tensor(self.manifest["indices"][name], device=self.device)
        return self.images["official_train"][ids], self.labels["official_train"][ids]

    def batches(self, name: str, size: int):
        x, y = self.split(name)
        for i in range(0, len(x), size):
            yield self.normalize(x[i:i + size]), y[i:i + size]

    def train_batches(self, size: int, seed: int):
        x, y = self.split("train")
        g = torch.Generator(device=self.device).manual_seed(seed)
        order = torch.randperm(len(x), generator=g, device=self.device)
        for i in range(0, len(x), size):
            ids = order[i:i + size]
            yield self.normalize(augment(x[ids], g)), y[ids]

    def arrays(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.split(name)
        return self.normalize(x).cpu().numpy(), y.cpu().numpy()


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """RandomCrop(32, padding=4) with black borders and RandomHorizontalFlip, per image."""
    n, _, h, w = x.shape
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4))
    top, left = (torch.randint(0, 9, (n,), generator=g, device=x.device) for _ in range(2))
    rows = (top[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
    cols = left[:, None] + torch.arange(w, device=x.device)
    flip = torch.rand(n, generator=g, device=x.device) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, None, :]
    batch = torch.arange(n, device=x.device)[:, None, None, None]
    channel = torch.arange(x.shape[1], device=x.device)[None, :, None, None]
    return padded[batch, channel, rows, cols]
