"""Generate all publication figures (vector PDF) from results/l40_sprint/*.json.

Reads locked JSONs from --results-dir (default: pofl/results/l40_sprint) and
writes vector PDFs into --out-dir (default: Proof-of-Federated-Learning-paper/figures).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(HERE, "..", "results", "l40_sprint")
if not os.path.isdir(DEFAULT_RESULTS):
    DEFAULT_RESULTS = os.path.join(HERE, "..", "results")
_PAPER_FIGS = os.path.abspath(
    os.path.join(HERE, "..", "..", "..", "Proof-of-Federated-Learning-paper", "figures"))
DEFAULT_OUTDIR = _PAPER_FIGS if os.path.isdir(os.path.dirname(_PAPER_FIGS)) else os.path.join(
    HERE, "..", "results", "figs")

PALETTE = {
    "pofl": "#2a78d6",
    "pbft_fl": "#1baf7a",
    "pbft": "#008300",
    "pos": "#eda100",
    "pow": "#eb6834",
    "pofl_canary_chain": "#2a78d6",
    "pofl_variants_chain": "#7b4ea3",
    "fedavg_plain": "#1baf7a",
    "local_only": "#eda100",
    "centralized": "#333333",
}
LABELS = {
    "pofl": "FLB (ours)",
    "pbft_fl": "PBFT+FL (unverified)",
    "pbft": "PBFT",
    "pos": "PoS",
    "pow": "PoW",
    "pofl_canary_chain": "FLB Canary-Chain",
    "pofl_variants_chain": "FLB Variants+KFold",
    "fedavg_plain": "Plain FedAvg",
    "local_only": "Local only",
    "centralized": "Centralized",
}
TEXT = "#262626"
GRID = "#dcdcdc"

plt.rcParams.update({
    "font.size": 8.5,
    "font.family": "serif",
    "axes.edgecolor": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load_json(results_dir: str, name: str) -> dict | None:
    path = os.path.join(results_dir, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_with_ts(results_dir: str, name: str) -> tuple[dict | None, float]:
    path = os.path.join(results_dir, f"{name}.json")
    if not os.path.exists(path):
        return None, -1.0
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    ts = data.get("timestamp")
    ts_val = float(ts) if isinstance(ts, (int, float)) else os.path.getmtime(path)
    return data, ts_val


def save_fig(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")
    return name


# ----------------------------- E1 -------------------------------------- #
def fig_e1(r: dict, out_dir: str) -> list[str]:
    cond_specs = [("n4_p128", "128 B"), ("n4_p4096", "4 KB"), ("n4_p65536", "64 KB")]
    conds = [(c, lbl) for c, lbl in cond_specs if c in r["conditions"]]
    if not conds:
        return []
    ref_k = "n4_p4096" if "n4_p4096" in r["conditions"] else conds[0][0]
    engines = [e for e in ["pofl", "pbft_fl", "pbft", "pos", "pow"]
               if e in r["conditions"][ref_k]]
    x = np.arange(len(conds))
    w = 0.16
    saved: list[str] = []

    # Consensus+verify overhead energy per tx (log scale)
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    offsets = (np.arange(len(engines)) - (len(engines) - 1) / 2.0) * w
    for off, e in zip(offsets, engines):
        vals = [max(r["conditions"][c][e]["energy_per_tx_j"], 1e-6) for c, _ in conds]
        ax.bar(x + off, vals, w * 0.9, color=PALETTE[e], label=LABELS[e])
    ax.set_yscale("log")
    ax.set_xticks(x, [lbl for _, lbl in conds])
    ax.set_xlabel("Transaction payload")
    ax.set_ylabel("Consensus + verify energy / tx (J)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    saved.append(save_fig(fig, out_dir, "fig_e1_energy.pdf"))

    # Block latency (ms, log scale)
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    for off, e in zip(offsets, engines):
        vals = [r["conditions"][c][e]["mean_block_latency_s"] * 1000 for c, _ in conds]
        ax.bar(x + off, vals, w * 0.9, color=PALETTE[e], label=LABELS[e])
    ax.set_yscale("log")
    ax.set_xticks(x, [lbl for _, lbl in conds])
    ax.set_xlabel("Transaction payload")
    ax.set_ylabel("Block latency (ms)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    saved.append(save_fig(fig, out_dir, "fig_e1_latency.pdf"))

    # PoW difficulty sweep vs FLB consensus-only and consensus+verify baselines
    sweep = r["conditions"].get("pow_difficulty_sweep")
    if sweep:
        fig, ax = plt.subplots(figsize=(3.6, 2.35))
        bits = sorted(int(k[4:]) for k in sweep)
        vals = [sweep[f"bits{b}"]["energy_per_tx_j"] for b in bits]
        ax.plot(bits, vals, "-o", color=PALETTE["pow"], lw=2, ms=4, label="PoW")
        flb_full = r["conditions"][ref_k]["pofl"]["energy_per_tx_j"]
        flb_bft = r["conditions"][ref_k]["pofl"].get(
            "consensus_only_energy_per_tx_j", flb_full)
        ax.axhline(flb_full, color=PALETTE["pofl"], lw=1.8, ls="--",
                   label="FLB (BFT + verify)")
        ax.axhline(flb_bft, color=PALETTE["pbft"], lw=1.5, ls=":",
                   label="FLB (BFT only)")
        ax.set_yscale("log")
        ax.set_xticks(bits)
        ax.set_xlabel("PoW difficulty (bits)")
        ax.set_ylabel("Non-useful energy / tx (J)")
        ax.legend(fontsize=7.5)
        saved.append(save_fig(fig, out_dir, "fig_e1_difficulty.pdf"))
    return saved


# ----------------------------- E1b ------------------------------------- #
def fig_e1b(r: dict, out_dir: str) -> list[str]:
    comp = r["comparison"]
    ns = sorted(int(k[1:]) for k in comp)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.35))
    for arm, color, label in [("lottery", PALETTE["pow"], "Lottery PoFL (1/N)"),
                              ("metered", PALETTE["pofl"], "FLB Metered (ours)")]:
        e = [comp[f"n{n}"][arm]["energy_per_tx_j"] for n in ns]
        u = [comp[f"n{n}"][arm]["uwr"] for n in ns]
        ax1.plot(ns, e, "-o", color=color, lw=2, ms=4.5, label=label)
        ax2.plot(ns, u, "-o", color=color, lw=2, ms=4.5, label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel("Participants $N$")
    ax1.set_ylabel("Overhead energy / tx (J)")
    ax1.set_xticks(ns)
    ax1.legend(fontsize=7.5)
    ax2.set_xlabel("Participants $N$")
    ax2.set_ylabel("Full-lifecycle UWR")
    ax2.set_ylim(0, 1.14)
    ax2.set_xticks(ns)
    ax2.legend(fontsize=7.2, loc="upper right")
    fig.tight_layout(w_pad=1.8)
    return [save_fig(fig, out_dir, "fig_e1b_lottery.pdf")]


# ----------------------------- E2 (multi-config / quick safe) ---------- #
def fig_e2_multi(results_dir: str, out_dir: str, quick: bool = False) -> list[str]:
    if quick:
        specs = [("e2_fl_quality_quick", "Quick Smoke E2 (synthetic)")]
    else:
        specs = [
            ("e2_fl_quality_pathmnist_medcnn_28_h4", "PathMNIST@28, MedCNN, H=4"),
            ("e2_fl_quality_organamnist_medcnn_28_h4", "OrganAMNIST@28, MedCNN, H=4"),
            ("e2_fl_quality_pathmnist_medcnn_28_h8", "PathMNIST@28, MedCNN, H=8"),
            ("e2_fl_quality_pathmnist_resnet18_64_h4", "PathMNIST@64, ResNet-18, H=4"),
        ]
    present = [(r, title) for fname, title in specs if (r := load_json(results_dir, fname)) is not None]
    if not present and not quick:
        r_leg = load_json(results_dir, "e2_fl_quality")
        if r_leg is not None:
            present = [(r_leg, "PathMNIST@28, MedCNN, H=4")]
    if not present:
        return []

    n_panels = len(present)
    if n_panels == 1:
        fig, axes = plt.subplots(1, 1, figsize=(4.4, 2.9), squeeze=False)
    elif n_panels == 2:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharex=True, sharey=True, squeeze=False)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True, squeeze=False)

    env_min, env_max = 1.0, 0.0
    max_rounds = 2
    flat_axes = list(axes.flat)
    for ax, (r, title) in zip(flat_axes, present):
        ax.set_title(title, fontsize=8.5, pad=4)
        arms = r["arms"]
        for arm in ["centralized", "pofl_canary_chain", "pofl_variants_chain",
                    "fedavg_plain", "local_only"]:
            runs = [run["acc_curve"] for run in arms.get(arm, []) if "acc_curve" in run]
            if not runs:
                continue
            n = min(len(c) for c in runs)
            max_rounds = max(max_rounds, n)
            curves = np.array([c[:n] for c in runs])
            mean = curves.mean(0)
            std = curves.std(0, ddof=1) if len(runs) > 1 else curves.std(0)
            env_min = min(env_min, float((mean - std).min()))
            env_max = max(env_max, float((mean + std).max()))
            xs = np.arange(1, n + 1)
            ls = ":" if arm == "local_only" else ("--" if arm == "centralized" else "-")
            ax.plot(xs, mean, ls, color=PALETTE[arm], lw=1.7, label=LABELS[arm])
            if len(runs) > 1:
                ax.fill_between(xs, mean - std, mean + std,
                                color=PALETTE[arm], alpha=0.14, lw=0)
    for extra_ax in flat_axes[n_panels:]:
        extra_ax.set_visible(False)

    y_lo = 0.0 if env_min >= 0.01 else math.floor((env_min - 0.02) * 20.0) / 20.0
    y_hi = 1.0 if env_max <= 0.98 else math.ceil((env_max + 0.02) * 20.0) / 20.0
    for ax in flat_axes[:n_panels]:
        ax.set_xlim(1, max_rounds)
        ax.set_ylim(y_lo, y_hi)
    nrows, ncols = axes.shape
    for c_i in range(ncols):
        bot = axes[nrows - 1, c_i]
        if bot.get_visible():
            bot.set_xlabel("Federated round")
        elif nrows >= 2 and axes[nrows - 2, c_i].get_visible():
            axes[nrows - 2, c_i].set_xlabel("Federated round")
    for r_i in range(nrows):
        axes[r_i, 0].set_ylabel("Test accuracy")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(5, len(handles)), fontsize=7.5,
               bbox_to_anchor=(0.5, 1.02 if n_panels >= 3 else 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.95 if n_panels >= 3 else 0.91), h_pad=1.0, w_pad=0.9)
    return [save_fig(fig, out_dir, "fig_e2_accuracy.pdf")]


# ----------------------------- E3 -------------------------------------- #
def _abl_metric(entry: dict, key_mean: str, key_single: str, default: float = 0.0) -> float:
    return float(entry.get(key_mean, entry.get(key_single, default)))


def fig_e3_all(r_acde: dict | None, r_f: dict | None, out_dir: str) -> list[str]:
    saved: list[str] = []
    if r_acde:
        abl = r_acde["ablations"]
        # E3-a/b: variants_folds (multi-seed or legacy single-seed safe)
        vf = abl.get("variants_folds")
        if vf:
            ms = sorted(int(k[1:]) for k in vf if k.startswith("m"))
            accs = [_abl_metric(vf[f"m{m}"], "final_acc_mean", "final_acc") for m in ms]
            stds = [float(vf[f"m{m}"].get("final_acc_std", 0.0)) for m in ms]
            times = [_abl_metric(vf[f"m{m}"], "wall_time_s_mean", "wall_time_s") for m in ms]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.25))
            ax1.errorbar(ms, accs, yerr=stds, fmt="-o", capsize=3,
                         color=PALETTE["pofl"], lw=1.8, ms=4)
            ax1.set_xlabel(r"Variant count $m_0$")
            ax1.set_ylabel("Final accuracy (mean $\\pm$ std)")
            ax1.set_xticks(ms)
            ax2.plot(ms, times, "-o", color=PALETTE["pbft"], lw=1.8, ms=4)
            ax2.set_xlabel(r"Variant count $m_0$")
            n_rounds = (r_acde.get("config") or {}).get("rounds")
            ax2.set_ylabel(f"{n_rounds}-round wall time (s)" if n_rounds else "Wall time (s)")
            ax2.set_xticks(ms)
            fig.tight_layout(w_pad=1.8)
            saved.append(save_fig(fig, out_dir, "fig_e3_variants.pdf"))

        # E3-c: iso-work allocation (m_total = 32)
        al = abl.get("allocation")
        if al:
            gammas = sorted(al.keys())
            fig, ax = plt.subplots(figsize=(3.3, 2.2))
            times = [al[g]["round_time_units"] for g in gammas]
            labels = [g.replace("gamma", r"$\gamma$=") for g in gammas]
            bars = ax.bar(labels, times, 0.48, color=PALETTE["pofl"])
            for b, t in zip(bars, times):
                ax.text(b.get_x() + b.get_width() / 2, t + 0.12, f"{t:.1f}",
                        ha="center", fontsize=8, color=TEXT)
            ax.set_ylabel("Straggler round time (units)")
            ax.set_xlabel(r"Allocation parameter ($m_{\mathrm{tot}}=32$)")
            ax.set_ylim(0, max(times) * 1.18)
            ax.grid(axis="x", visible=False)
            saved.append(save_fig(fig, out_dir, "fig_e3_alloc.pdf"))

        # E3-d: partial-forgery empirical vs Eq. 4 + pure verify cost
        sc = abl.get("spot_check")
        if sc and sc.get("partial_forgery_grid"):
            grid = sc["partial_forgery_grid"]
            rhos = sorted({v["rho"] for v in grid.values()})
            ks = sorted({v["k_forged"] for v in grid.values()})
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.9, 2.5))
            colors_k = {1: "#eb6834", 2: "#eda100", 5: "#2a78d6", 10: "#008300"}
            for kf in ks:
                emp = [grid[f"k{kf}_rho{rh}"]["empirical_detection"] for rh in rhos]
                theo = [grid[f"k{kf}_rho{rh}"]["analytic_detection_eq4"] for rh in rhos]
                c = colors_k.get(kf, PALETTE["pofl"])
                ax1.plot(rhos, emp, "-o", color=c, lw=1.7, ms=4,
                         label=rf"$k={kf}$ emp")
                ax1.plot(rhos, theo, "--", color=c, lw=1.1, alpha=0.8)
            cost = [grid[f"k1_rho{rh}"]["verify_cost_s"] * 1000 for rh in rhos]
            ax2.plot(rhos, cost, "-o", color=PALETTE["pbft"], lw=1.8, ms=4)
            ax1.set_xlabel(r"Spot-check rate $\rho$")
            ax1.set_ylabel("Detection vs. Eq. (4)")
            ax1.set_ylim(-0.02, 1.06)
            ax1.legend(fontsize=7, ncols=2, loc="lower right")
            ax2.set_xlabel(r"Spot-check rate $\rho$")
            ax2.set_ylabel(r"Verify replay time, $k{=}1$ (ms)")
            fig.tight_layout(pad=0.6, w_pad=1.8)
            saved.append(save_fig(fig, out_dir, "fig_e3_spotcheck.pdf"))

    if r_f:
        nn = r_f["ablations"].get("noniid")
        if nn:
            order = [k for k in ["iid", "dir5", "dir05", "dir01"] if k in nn]
            names = {"iid": "IID", "dir5": "Dir(5)", "dir05": "Dir(0.5)", "dir01": "Dir(0.1)"}
            means = [_abl_metric(nn[k], "final_acc_mean", "final_acc") for k in order]
            stds = [float(nn[k].get("final_acc_std", 0.0)) for k in order]
            fig, ax = plt.subplots(figsize=(3.5, 2.3))
            x = np.arange(len(order))
            ax.bar(x, means, 0.52, yerr=stds, capsize=3, color=PALETTE["pofl"],
                   error_kw={"ecolor": TEXT, "lw": 1})
            ax.set_xticks(x, [names[k] for k in order])
            n_seeds_lbl = int(nn[order[0]].get("n_seeds", len(nn[order[0]].get("runs", [1]))))
            ax.set_ylabel(f"Final accuracy ({n_seeds_lbl} seeds)")
            ax.set_xlabel("Partition regime")
            ax.set_ylim(0, max([m + s for m, s in zip(means, stds)] + [0.85]) * 1.15)
            ax.grid(axis="x", visible=False)
            saved.append(save_fig(fig, out_dir, "fig_e3_noniid.pdf"))
    return saved


# ----------------------------- E4 -------------------------------------- #
def fig_e4(r: dict, out_dir: str) -> list[str]:
    atk = r["attacks"]
    arms = [
        ("clean_fedavg", "Clean", "#2a78d6"),
        ("lazy_fedavg", "Lazy", "#1baf7a"),
        ("partial_forger_fedavg", "Partial", "#7b4ea3"),
        ("poison_fedavg", "Poison\nFedAvg", "#eb6834"),
        ("poison_median", "Poison\nMedian", "#eda100"),
        ("poison_trimmed_mean", "Poison\nTrim", "#a6611a"),
        ("poison_krum", "Poison\nKrum", "#d95f02"),
    ]
    labels = [lbl for k, lbl, _ in arms if k in atk]
    means = [atk[k]["final_acc_mean"] for k, _, _ in arms if k in atk]
    stds = [
        float(atk[k]["final_acc_std"])
        if "final_acc_std" in atk[k]
        else (
            float(np.std(atk[k]["per_seed_acc"], ddof=1))
            if len(atk[k].get("per_seed_acc", [])) > 1 else 0.0
        )
        for k, _, _ in arms if k in atk
    ]
    colors = [c for k, _, c in arms if k in atk]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.50),
                                   gridspec_kw={"width_ratios": [1.35, 1.15]})
    x = np.arange(len(labels))
    ax1.bar(x, means, 0.55, yerr=stds, capsize=2.5, color=colors,
            error_kw={"ecolor": TEXT, "lw": 0.9})
    ax1.set_xticks(x, labels, fontsize=7.2)
    n_h = r.get("config", {}).get("hospitals", 8)
    n_s = r.get("config", {}).get("seeds", 5)
    ax1.set_ylabel(f"Test accuracy (N={n_h}, {n_s} seeds)")
    ax1.set_ylim(0, max([m + s for m, s in zip(means, stds)] + [0.85]) * 1.12)
    ax1.grid(axis="x", visible=False)

    profiles = [
        ("clean_fedavg", "Clean"),
        ("lazy_fedavg", "Lazy"),
        ("partial_forger_fedavg", "Partial"),
        ("poison_fedavg", "Poison"),
    ]
    prof_present = [(k, lbl) for k, lbl in profiles if k in atk]
    rounds = max(1, int(r.get("config", {}).get("rounds", 15)))
    cred_pct = [
        100.0 * float(atk[k]["attacker_credits_mean"]) / rounds
        if "attacker_credits_mean" in atk[k]
        else 100.0 * (1.0 - float(atk[k].get("detection_rate", 0.0)))
        for k, _ in prof_present
    ]
    det_pct = [100.0 * float(atk[k].get("detection_rate", 0.0)) for k, _ in prof_present]
    sx = np.arange(len(prof_present))
    bw = 0.38
    b_cred = ax2.bar(sx - bw / 2, cred_pct, bw, color=PALETTE["pofl"], label="Credits earned (%)")
    b_det = ax2.bar(sx + bw / 2, det_pct, bw, color=PALETTE["pow"], label="Per-round det. (%)")
    for bar, val in list(zip(b_cred, cred_pct)) + list(zip(b_det, det_pct)):
        lbl_txt = f"{val:.0f}" if abs(val - round(val)) < 0.05 else f"{val:.1f}"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.5, lbl_txt,
                 ha="center", va="bottom", fontsize=6.4, color=TEXT)
    ax2.set_xticks(sx, [lbl for _, lbl in prof_present], fontsize=7.4)
    ax2.set_ylabel("Credit share / detection (%)")
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(axis="x", visible=False)
    ax2.legend(fontsize=7.0, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(w_pad=1.5)
    return [save_fig(fig, out_dir, "fig_e4_attacks.pdf")]


# ----------------------------- E5 -------------------------------------- #
def fig_e5(r: dict, out_dir: str) -> list[str]:
    ns = r["results"]["nodes_sweep"]
    nodes = sorted(int(k[1:]) for k in ns)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for e in ["pofl", "pbft", "pos"]:
        vals = [ns[f"n{n}"][e]["mean_block_latency_s"] * 1000 for n in nodes]
        ax.plot(nodes, vals, "-o", color=PALETTE[e], lw=1.8, ms=4, label=LABELS[e])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Validators $N$")
    ax.set_ylabel("Simulated 2-phase latency (ms)")
    ax.set_xticks(nodes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
    ax.minorticks_off()
    ax.legend(fontsize=7.5)
    return [save_fig(fig, out_dir, "fig_e5_scaling.pdf")]


# ----------------------------- E7 (aligned Spark UTC clock) ------------ #
def fig_e7(results_dir: str, out_dir: str) -> list[str]:
    ev_path = os.path.join(results_dir, "cluster_logs", "e7", "events", "events_spark-1.jsonl")
    meta_path = os.path.join(results_dir, "cluster_logs", "e7", "e7_meta.json")
    r7 = load_json(results_dir, "e7_faults_real_fl")
    tl = r7.get("analysis", {}).get("timeline_spark1") if r7 else None
    if os.path.exists(ev_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        pts = []
        with open(ev_path, encoding="utf-8") as f:
            for line in f:
                ev = json.loads(line)
                if ev.get("event") == "BLOCK_FINALIZED":
                    t_ep = datetime.fromisoformat(ev["ts_utc"]).timestamp()
                    pts.append((t_ep, int(ev["height"])))
        pts.sort(key=lambda z: z[1])
        t0 = pts[0][0]
        pts_rel = [(t - t0, h) for t, h in pts]
        kill_x = meta["kill_epoch"] - t0
        restart_x = meta["restart_epoch"] - t0
    elif tl and tl.get("finalized_points"):
        pts_rel = [(float(x), int(h)) for x, h in tl["finalized_points"]]
        kill_x = float(tl["kill_offset_s"])
        restart_x = float(tl["restart_offset_s"])
    else:
        raise FileNotFoundError(
            "fig_e7 requires either cluster_logs/e7/{events/events_spark-1.jsonl,e7_meta.json} "
            "or e7_faults_real_fl.json['analysis']['timeline_spark1']"
        )
    rec = r7["analysis"].get("recovery", {}) if r7 else {}
    target_h = rec.get("catchup_target_height")
    from_restart_s = rec.get("restart_epoch_to_caught_up_s")
    restart_lbl = (
        f"spark-3 restart\n({restart_x:.1f} s; H{target_h} +{from_restart_s:.2f} s)"
        if target_h is not None and from_restart_s is not None
        else f"spark-3 restart\n({restart_x:.1f} s)"
    )

    max_h = max((h for _, h in pts_rel), default=32)
    y_top = max(36, int(max_h * 1.12) + 2)
    fig, ax = plt.subplots(figsize=(4.6, 2.55))
    ax.step([x for x, _ in pts_rel], [h for _, h in pts_rel],
            where="post", color=PALETTE["pofl"], lw=2, label="Finalized height (spark-1 UTC)")
    ax.axvspan(kill_x, restart_x, color=PALETTE["pow"], alpha=0.10)
    ax.axvline(kill_x, color=PALETTE["pow"], ls="--", lw=1.4)
    ax.text(kill_x + 2.5, 21.0,
            f"spark-3 SIGKILL\n({kill_x:.1f} s)", rotation=90,
            fontsize=6.6, color=PALETTE["pow"], va="bottom", ha="left")
    ax.axvline(restart_x, color=PALETTE["pbft"], ls="--", lw=1.4)
    ax.text(restart_x - 2.5, 21.0,
            restart_lbl, rotation=90,
            fontsize=6.3, color=PALETTE["pbft"], va="bottom", ha="right")
    ax.set_xlabel("Elapsed time on spark-1 UTC (s; cross-host spark-3 markers)")
    ax.set_ylabel("Finalized chain height")
    ax.set_ylim(0, y_top)
    ax.legend(fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    return [save_fig(fig, out_dir, "fig_e7_fault.pdf")]


# ----------------------------- E8 (model scaling) ---------------------- #
def fig_e8(r: dict, out_dir: str) -> list[str]:
    models = r["models"]
    order = [
        ("medcnn_28", "MedCNN\n@28"),
        ("resnet18_64", "ResNet-18\n@64"),
        ("resnet50_224", "ResNet-50\n@224"),
        ("vit_b16_lora_224", "ViT-B/16\nLoRA@224"),
    ]
    present = [(k, lbl) for k, lbl in order if k in models]
    if not present:
        return []
    x = np.arange(len(present))
    cps = [models[k]["checkpoint_mb"] for k, _ in present]
    w_pct = [100.0 * models[k]["verify_1seg_wall_s"] / max(models[k]["train_wall_s"], 1e-9)
             for k, _ in present]
    e_pct = [100.0 * models[k]["verify_1seg_energy_j"] / max(models[k]["train_energy_j"], 1e-9)
             for k, _ in present]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.5))
    colors = ["#7f8c8d", "#4a3aa7", "#eb6834", "#2a78d6"][:len(present)]
    bars = ax1.bar(x, cps, 0.52, color=colors)
    ax1.set_yscale("log")
    ax1.set_xticks(x, [lbl for _, lbl in present], fontsize=7.2)
    ax1.set_ylabel("Checkpoint size (MB, log)")
    ax1.set_ylim(0.15, max(cps) * 2.5)
    ax1.grid(axis="x", visible=False)
    for b, v in zip(bars, cps):
        lbl = f"{v:.2f}" if v < 10 else f"{v:.1f}"
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, lbl,
                 ha="center", fontsize=7.2, color=TEXT)

    bw = 0.34
    ax2.bar(x - bw / 2, w_pct, bw, color=PALETTE["pofl"], label="Wall-time ratio (%)")
    ax2.bar(x + bw / 2, e_pct, bw, color=PALETTE["pbft_fl"], label="Energy ratio (%)")
    ax2.set_xticks(x, [lbl for _, lbl in present], fontsize=7.2)
    cfg = r.get("config") or {}
    if cfg.get("steps") and cfg.get("checkpoint_every"):
        n_seg = max(1, (int(cfg["steps"]) + int(cfg["checkpoint_every"]) - 1) // int(cfg["checkpoint_every"]))
    else:
        n_seg = max(1, int(models[present[0][0]].get("checkpoints", 11)) - 1)
    y_lbl = (
        "1-seg verify / train (%)\n" + r"(1/10 segs, $\rho{=}0.1$)"
        if n_seg == 10
        else f"1-seg verify / train (%)\n(1/{n_seg} segs = {100.0 / n_seg:.0f}%)"
    )
    ax2.set_ylabel(y_lbl, fontsize=8.0)
    ax2.set_ylim(0, max(w_pct + e_pct) * 1.18)
    ax2.grid(axis="x", visible=False)
    ax2.legend(fontsize=7.2, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(w_pad=1.6)
    return [save_fig(fig, out_dir, "fig_e8_scale.pdf")]


def main(argv: list[str] | None = None) -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS)
    ap.add_argument("--out-dir", default=DEFAULT_OUTDIR)
    ap.add_argument("--quick", action="store_true",
                    help="select *_quick.json smoke outputs (from make smoke)")
    args = ap.parse_args(argv)
    sfx = "_quick" if args.quick else ""

    saved: list[str] = []
    r1 = load_json(args.results_dir, f"e1_consensus{sfx}")
    if r1:
        saved.extend(fig_e1(r1, args.out_dir))
    r1b = load_json(args.results_dir, f"e1b_lottery{sfx}")
    if r1b:
        saved.extend(fig_e1b(r1b, args.out_dir))
    saved.extend(fig_e2_multi(args.results_dir, args.out_dir, quick=args.quick))

    if args.quick:
        r3 = load_json(args.results_dir, "e3_ablations_quick")
        r3f = r3
    else:
        r3_acde, t_acde = _load_with_ts(args.results_dir, "e3_ablations_acde")
        r3_f, t_f = _load_with_ts(args.results_dir, "e3_ablations_f")
        r3_comb, t_comb = _load_with_ts(args.results_dir, "e3_ablations")
        comb_abl = r3_comb.get("ablations", {}) if r3_comb else {}
        use_comb_acde = bool(
            r3_comb and any(k in comb_abl for k in ("variants_folds", "allocation", "spot_check"))
            and (r3_acde is None or t_comb > t_acde)
        )
        use_comb_f = bool(
            r3_comb and "noniid" in comb_abl
            and (r3_f is None or t_comb > t_f)
        )
        r3 = r3_comb if use_comb_acde else r3_acde
        r3f = r3_comb if use_comb_f else r3_f
    if r3 or r3f:
        saved.extend(fig_e3_all(r3, r3f, args.out_dir))

    r4 = load_json(args.results_dir, f"e4_attacks{sfx}")
    if r4:
        saved.extend(fig_e4(r4, args.out_dir))
    r5 = load_json(args.results_dir, f"e5_scalability{sfx}")
    if r5:
        saved.extend(fig_e5(r5, args.out_dir))
    if not args.quick:
        r7 = load_json(args.results_dir, "e7_faults_real_fl")
        if r7 or os.path.exists(
            os.path.join(args.results_dir, "cluster_logs", "e7", "events", "events_spark-1.jsonl")
        ):
            saved.extend(fig_e7(args.results_dir, args.out_dir))
    r8 = load_json(args.results_dir, f"e8_proof_scale{sfx}")
    if r8:
        saved.extend(fig_e8(r8, args.out_dir))
    if not saved:
        raise RuntimeError(
            f"No figures rendered from {args.results_dir} (quick={args.quick})"
        )
    print(f"done ({len(saved)} figures saved into {args.out_dir}: {', '.join(saved)})")
    return saved


if __name__ == "__main__":
    main()
