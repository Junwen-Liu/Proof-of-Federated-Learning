"""Models for medical-image FL. Small enough for m-variant x K-fold work on
one GPU, standard enough (ResNet-18 option) for credibility."""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn


class MedCNN(nn.Module):
    """Compact CNN for 28x28 MedMNIST-class images."""

    def __init__(self, in_channels: int = 3, num_classes: int = 9,
                 width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.BatchNorm2d(width), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.BatchNorm2d(width * 2), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(width * 4, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def make_model(name: str = "medcnn", in_channels: int = 3,
               num_classes: int = 9, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    if name == "medcnn":
        return MedCNN(in_channels, num_classes)
    if name == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(num_classes=num_classes)
        m.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
        return m
    raise ValueError(f"unknown model {name}")


def flatten_weights(model: nn.Module) -> torch.Tensor:
    """Flatten parameters AND floating-point buffers (BatchNorm running
    statistics). Aggregating parameters alone leaves the global model's BN
    buffers at initialization, which destroys evaluation accuracy — the
    classic federated-BN pitfall. Integer buffers (num_batches_tracked)
    are skipped consistently here and in load_flat_weights."""
    sd = model.state_dict()
    return torch.cat([sd[k].detach().reshape(-1).float().cpu()
                      for k in sorted(sd)
                      if sd[k].dtype.is_floating_point])


def load_flat_weights(model: nn.Module, flat: torch.Tensor) -> None:
    sd = model.state_dict()
    i = 0
    with torch.no_grad():
        for k in sorted(sd):
            t = sd[k]
            if not t.dtype.is_floating_point:
                continue
            n = t.numel()
            t.copy_(flat[i:i + n].reshape(t.shape).to(t.device, t.dtype))
            i += n


def model_hash(model: nn.Module) -> str:
    """Deterministic hash over the full state dict (weights provenance)."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for key in sorted(sd):
        h.update(key.encode())
        h.update(sd[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
