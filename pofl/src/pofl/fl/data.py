"""Medical-image data loading and federated (non-IID) partitioning.

Primary dataset family: MedMNIST v2 (real medical images, FL-literature
standard). A synthetic fallback keeps tests runnable offline.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        # images: (N, H, W, C) uint8 or (N, C, H, W) float; labels: (N,)
        if images.ndim == 3:                       # grayscale (N, H, W)
            images = images[:, None, :, :]
        elif images.ndim == 4 and images.shape[-1] in (1, 3):
            images = images.transpose(0, 3, 1, 2)
        was_uint8 = images.dtype == np.uint8
        self.images = torch.as_tensor(images, dtype=torch.float32)
        if was_uint8:
            self.images /= 255.0
        self.labels = torch.as_tensor(labels.reshape(-1), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


import os

_MEDMNIST_INFO = {
    "pathmnist": (3, 9),
    "organamnist": (1, 11),
    "bloodmnist": (3, 8),
    "dermamnist": (3, 7),
}


def load_medmnist(flag: str = "pathmnist", split: str = "train",
                  root: str = "data", size: int = 28) -> ArrayDataset:
    npz_name = f"{flag}.npz" if size == 28 else f"{flag}_{size}.npz"
    npz_path = os.path.join(root, npz_name)
    if os.path.isfile(npz_path):
        with np.load(npz_path) as z:
            return ArrayDataset(z[f"{split}_images"], z[f"{split}_labels"])
    import medmnist
    from medmnist import INFO
    if root:
        os.makedirs(root, exist_ok=True)
    info = INFO[flag]
    cls = getattr(medmnist, info["python_class"])
    kwargs = {} if size == 28 else {"size": size}
    ds = cls(split=split, root=root, download=True, **kwargs)
    return ArrayDataset(ds.imgs, ds.labels)


def load_synthetic(n: int = 2000, num_classes: int = 9, in_channels: int = 3,
                   size: int = 28, seed: int = 0) -> ArrayDataset:
    """Class-conditional Gaussian images; learnable but trivial. Test-only."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, num_classes, n)
    images = rng.normal(0, 0.3, (n, in_channels, size, size)).astype(np.float32)
    for c in range(num_classes):
        mask = labels == c
        # class-specific mean pattern
        pattern = np.zeros((in_channels, size, size), dtype=np.float32)
        pattern[:, (c * 3) % size:(c * 3) % size + 3, :] = 0.8
        images[mask] += pattern
    return ArrayDataset(images, labels)


def dataset_info(flag: str) -> tuple[int, int]:
    """(in_channels, num_classes) for a medmnist flag or 'synthetic'."""
    if flag == "synthetic":
        return 3, 9
    if flag in _MEDMNIST_INFO:
        return _MEDMNIST_INFO[flag]
    from medmnist import INFO
    info = INFO[flag]
    return info["n_channels"], len(info["label"])


def dirichlet_partition(dataset: Dataset, num_clients: int,
                        beta: float = 0.5, seed: int = 0,
                        min_size: int = 10) -> list[Subset]:
    """Standard label-skew non-IID split: p_k ~ Dir(beta) per class.
    beta -> inf approaches IID; beta = 0.1 is severely skewed."""
    labels = np.array([int(dataset[i][1]) for i in range(len(dataset))])
    num_classes = labels.max() + 1
    rng = np.random.default_rng(seed)
    while True:
        idx_per_client: list[list[int]] = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet([beta] * num_clients)
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for cid, part in enumerate(np.split(idx_c, cuts)):
                idx_per_client[cid].extend(part.tolist())
        if min(len(ix) for ix in idx_per_client) >= min_size:
            break
    return [Subset(dataset, sorted(ix)) for ix in idx_per_client]


def iid_partition(dataset: Dataset, num_clients: int,
                  seed: int = 0) -> list[Subset]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dataset))
    return [Subset(dataset, sorted(part.tolist()))
            for part in np.array_split(idx, num_clients)]
