"""E8: Proof-layer scaling across model architectures & resolutions.

Measures across MedCNN@28, ResNet-18@64, ResNet-50@224, ViT-B/16+LoRA@224:
  - traced-training time & energy breakdown (CPU/GPU/DRAM + provenance)
  - checkpoint size (trainable_only for LoRA) & constant 32B on-chain root
  - single-segment spot-check verification time/energy & effective verify/train
    ratio (1/10 segs = 10% full; 1/4 segs = 25% --quick)

Usage: python experiments/e8_resnet.py [--quick] [--data-dir data]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, "experiments")
from common import save_result

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from pofl.fl.data import ArrayDataset, dataset_info, load_medmnist, load_synthetic
from pofl.fl.models import make_model, param_counts
from pofl.fl.proof import flat_state, traced_train, verify_trace
from pofl.metrics import EnergyMeter, measure_gpu_idle_power


def _load_scale_dataset(size: int, n_data: int, data_dir: str,
                        synthetic: bool):
    if synthetic:
        return (load_synthetic(n_data, num_classes=9, in_channels=3,
                               size=size, seed=size),
                3, 9, "synthetic")
    npz_224 = os.path.join(data_dir, "pathmnist_224.npz")
    if size == 224 and not os.path.exists(npz_224):
        full = load_medmnist("pathmnist", split="train", root=data_dir, size=64)
        n = min(n_data, len(full))
        chunks = []
        with torch.no_grad():
            for i in range(0, n, 512):
                x = full.images[i:min(i + 512, n)]
                chunks.append(F.interpolate(
                    x, size=(224, 224), mode="bilinear", align_corners=False))
        resized = torch.cat(chunks, dim=0)
        ds224 = ArrayDataset(resized.numpy(), full.labels[:n].numpy())
        return ds224, 3, 9, "pathmnist_64_bilinear_224"
    full = load_medmnist("pathmnist", split="train", root=data_dir, size=size)
    in_ch, n_cls = dataset_info("pathmnist")
    return (Subset(full, list(range(min(n_data, len(full))))),
            in_ch, n_cls, f"pathmnist_{size}")


def measure(model_name: str, dataset, in_ch: int, n_cls: int, steps: int,
            cp_every: int, bs: int, device: str, high_res: bool = False,
            trainable_only: bool = False) -> dict:
    factory = lambda: make_model(model_name, in_ch, n_cls, seed=0,
                                 high_res=high_res)
    model = factory()
    total_params, trainable_params = param_counts(model)
    with EnergyMeter() as m_train:
        trained, trace = traced_train(
            model, dataset, steps=steps, checkpoint_every=cp_every,
            lr=0.01, batch_size=bs, seed=7, device=device,
            trainable_only=trainable_only)
    state_bytes = sum(v.numel() * v.element_size()
                      for v in flat_state(
                          trained, trainable_only=trainable_only).values())
    n_cp = len(trace.checkpoints)
    with EnergyMeter() as m_verify:
        res = verify_trace(factory, dataset, trace, trace.root(),
                           n_challenges=1, challenge_seed=3, device=device)
    assert res.ok, res.reason
    rt, rv = m_train.report, m_verify.report
    n_seg = max(1, n_cp - 1)
    n_chk = max(1, int(0.1 * n_seg))
    eff_frac = n_chk / n_seg
    eff_ratio = (rv.wall_time_s * n_chk) / max(rt.wall_time_s, 1e-9)
    return {
        "model": model_name,
        "params_m": total_params / 1e6,
        "trainable_params_m": trainable_params / 1e6,
        "trainable_only": trainable_only,
        "high_res": high_res,
        "steps": steps,
        "batch_size": bs,
        "train_wall_s": rt.wall_time_s,
        "train_energy_j": rt.total_energy_j,
        "train_cpu_energy_j": rt.cpu_energy_j,
        "train_gpu_energy_j": rt.gpu_energy_j,
        "train_dram_energy_j": rt.dram_energy_j,
        "checkpoints": n_cp,
        "n_segments": n_seg,
        "verify_1seg_fraction": 1.0 / n_seg,
        "nominal_verify_rate": 0.1,
        "effective_verify_segments": n_chk,
        "effective_verify_fraction": eff_frac,
        "checkpoint_mb": state_bytes / 1e6,
        "trace_offchain_mb": n_cp * state_bytes / 1e6,
        "onchain_commitment_b": 32,
        "verify_1seg_wall_s": rv.wall_time_s,
        "verify_1seg_energy_j": rv.total_energy_j,
        "verify_1seg_gpu_energy_j": rv.gpu_energy_j,
        "cpu_provenance": rt.cpu_provenance,
        "gpu_provenance": rt.gpu_provenance,
        "nvml_samples": rt.samples + rv.samples,
        "verify_over_train_effective": eff_ratio,
        "verify_over_train_at_rho01": eff_ratio,
    }


def format_model_report(r: dict) -> str:
    n_seg = int(r["n_segments"])
    n_chk = int(r.get("effective_verify_segments", max(1, int(0.1 * n_seg))))
    eff_pct = 100.0 * n_chk / max(n_seg, 1)
    ratio = r.get("verify_over_train_effective", r["verify_over_train_at_rho01"])
    return (
        f"   {r['trainable_params_m']:.2f}M/{r['params_m']:.2f}M params | "
        f"train {r['train_wall_s']:.2f}s | cp {r['checkpoint_mb']:.2f}MB | "
        f"verify/seg {r['verify_1seg_wall_s']:.2f}s | "
        f"verify/train ({n_chk}/{n_seg} segs = {eff_pct:.0f}%, nominal rho=0.1) "
        f"{ratio:.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--include-224", action="store_true")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    n_data = 800 if args.quick else 6000
    steps = 20 if args.quick else 100
    cp = 5 if args.quick else 10

    ds28, in_ch, n_cls, src28 = _load_scale_dataset(
        28, n_data, args.data_dir, args.synthetic)
    ds64, _, _, src64 = _load_scale_dataset(
        64, n_data, args.data_dir, args.synthetic)
    data_sources = {"medcnn_28": src28, "resnet18_64": src64}
    specs = [
        ("medcnn_28", "medcnn", ds28, 64, False, False),
        ("resnet18_64", "resnet18", ds64, 64, False, False),
    ]
    if not args.quick or args.include_224:
        ds224, _, _, src224 = _load_scale_dataset(
            224, n_data, args.data_dir, args.synthetic)
        data_sources["resnet50_224"] = src224
        data_sources["vit_b16_lora_224"] = src224
        specs.extend([
            ("resnet50_224", "resnet50", ds224, 32, True, False),
            ("vit_b16_lora_224", "vit_b16_lora", ds224, 32, True, True),
        ])

    out = {}
    for label, name, ds, bs, hr, tr_only in specs:
        print(f"== {label} (source={data_sources[label]})")
        out[label] = measure(name, ds, in_ch, n_cls, steps, cp, bs,
                             args.device, high_res=hr, trainable_only=tr_only)
        r = out[label]
        print(format_model_report(r))
    save_result("e8_proof_scale" + ("_quick" if args.quick else ""),
                {"models": out,
                 "data_sources": data_sources,
                 "gpu_idle_w": measure_gpu_idle_power(0.5),
                 "config": {"steps": steps, "checkpoint_every": cp,
                            "n_data": n_data, "device": args.device,
                            "synthetic": args.synthetic}})


if __name__ == "__main__":
    main()