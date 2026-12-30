"""Models for medical-image FL. Small enough for m-variant x K-fold work on
one GPU, standard enough (ResNet-18 option) for credibility."""
from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen linear projection augmented with trainable low-rank adapters."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / max(r, 1)
        self.lora_A = nn.Parameter(
            torch.empty(r, base.in_features, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, r, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + delta


class LoRAAttention(nn.Module):
    """Frozen MultiheadAttention augmented with a low-rank output residual."""

    def __init__(self, base: nn.MultiheadAttention, r: int = 8,
                 alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dim = base.embed_dim
        self.scaling = alpha / max(r, 1)
        self.lora_A = nn.Parameter(
            torch.empty(r, dim, dtype=base.out_proj.weight.dtype))
        self.lora_B = nn.Parameter(
            torch.zeros(dim, r, dtype=base.out_proj.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, **kwargs):
        out, weights = self.base(query, key, value, **kwargs)
        delta = F.linear(F.linear(query, self.lora_A), self.lora_B) * self.scaling
        return out + delta, weights


def _apply_vit_lora(model: nn.Module, r: int = 8) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for block in model.encoder.layers:
        block.self_attention = LoRAAttention(
            block.self_attention, r=r, alpha=2.0 * r)
        for idx, mod in enumerate(block.mlp):
            if isinstance(mod, nn.Linear):
                block.mlp[idx] = LoRALinear(mod, r=r, alpha=2.0 * r)
    for p in model.heads.parameters():
        p.requires_grad = True


def param_counts(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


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
               num_classes: int = 9, seed: int = 0,
               lora_rank: int = 8, high_res: bool = False) -> nn.Module:
    torch.manual_seed(seed)
    if name == "medcnn":
        return MedCNN(in_channels, num_classes)
    if name == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(weights=None, num_classes=num_classes)
        if not high_res:
            m.conv1 = nn.Conv2d(in_channels, 64, 3, 1, 1, bias=False)
            m.maxpool = nn.Identity()
        elif in_channels != 3:
            m.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        return m
    if name == "resnet50":
        from torchvision.models import resnet50
        m = resnet50(weights=None, num_classes=num_classes)
        if in_channels != 3:
            m.conv1 = nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False)
        return m
    if name == "vit_b16_lora":
        from torchvision.models import vit_b_16
        m = vit_b_16(weights=None, image_size=224, num_classes=num_classes)
        if in_channels != 3:
            m.conv_proj = nn.Conv2d(in_channels, m.hidden_dim,
                                    kernel_size=16, stride=16)
        _apply_vit_lora(m, r=lora_rank)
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
