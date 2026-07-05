from .allocation import NodeSpec, allocate_variants

__all__ = ["NodeSpec", "allocate_variants"]
# torch-dependent submodules (models, data, variants, kfold, proof,
# aggregation) are imported explicitly by callers to keep the blockchain
# core importable without torch.
