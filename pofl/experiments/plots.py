"""Generate all paper figures (PDF) from results/*.json into paper/figures/.

Design rules (dataviz skill): fixed entity->hue mapping (never cycled),
validated categorical palette, one axis per chart, thin marks, recessive
grid, selective direct labels, legend for >=2 series, log scale where the
data spans orders of magnitude. Colors follow the entity across every
figure in the paper.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
# write into the paper workspace when present (report authoring), else
# keep figures next to the results (standalone repo checkout)
_PAPER_FIGS = os.path.join(HERE, "..", "..", "paper", "figures")
FIGDIR = _PAPER_FIGS if os.path.isdir(os.path.dirname(_PAPER_FIGS)) \
    else os.path.join(RESULTS, "figs")

# validated categorical palette (light mode), fixed slot order
PALETTE = {
    "pofl": "#2a78d6",         # slot 1 blue  — ours, everywhere
    "pow": "#eb6834",          # slot 8 orange
    "pos": "#eda100",          # slot 3 yellow
    "pbft": "#008300",         # slot 4 green
    # E2 arms
    "pofl_full": "#2a78d6",
    "fedavg_plain": "#1baf7a", # slot 2 aqua
    "local_only": "#eda100",
    "centralized": "#4a3aa7",  # slot 5 violet
}
LABELS = {
    "pofl": "FLB (ours)", "pow": "PoW", "pos": "PoS", "pbft": "PBFT",
    "pofl_full": "FLB-integrated FL", "fedavg_plain": "Plain FedAvg",
    "local_only": "Local only", "centralized": "Centralized",
}
TEXT = "#333333"
GRID = "#d9d9d9"

plt.rcParams.update({
    "font.size": 9, "font.family": "serif",
    "axes.edgecolor": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load(name):
    path = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


# ----------------------------- E1 -------------------------------------- #
def fig_e1(r):
    conds = [("n4_p128", "128 B"), ("n4_p4096", "4 KB"),
             ("n4_p65536", "64 KB")]
    engines = ["pofl", "pbft", "pos", "pow"]

    # energy per tx (log)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    x = np.arange(len(conds))
    w = 0.19
    for i, e in enumerate(engines):
        vals = [r["conditions"][c][e]["energy_per_tx_j"] for c, _ in conds]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=PALETTE[e],
               label=LABELS[e])
    ax.set_yscale("log")
    ax.set_xticks(x, [lbl for _, lbl in conds])
    ax.set_xlabel("Transaction payload")
    ax.set_ylabel("Energy per tx (J)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=2, fontsize=8)
    save(fig, "fig_e1_energy.pdf")

    # latency (log)
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for i, e in enumerate(engines):
        vals = [r["conditions"][c][e]["mean_block_latency_s"] * 1000
                for c, _ in conds]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=PALETTE[e],
               label=LABELS[e])
    ax.set_yscale("log")
    ax.set_xticks(x, [lbl for _, lbl in conds])
    ax.set_xlabel("Transaction payload")
    ax.set_ylabel("Block latency (ms)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=2, fontsize=8)
    save(fig, "fig_e1_latency.pdf")

    # PoW difficulty sweep vs FLB flat line
    sweep = r["conditions"].get("pow_difficulty_sweep")
    if sweep:
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        bits = sorted(int(k[4:]) for k in sweep)
        vals = [sweep[f"bits{b}"]["energy_per_tx_j"] for b in bits]
        ax.plot(bits, vals, "-o", color=PALETTE["pow"], lw=2, ms=4,
                label=LABELS["pow"])
        flb = r["conditions"]["n4_p4096"]["pofl"]["energy_per_tx_j"]
        ax.axhline(flb, color=PALETTE["pofl"], lw=2, ls="--",
                   label=f"{LABELS['pofl']} (any payload)")
        ax.set_yscale("log")
        ax.set_xticks(bits)
        ax.set_xlabel("PoW difficulty (bits)")
        ax.set_ylabel("Consensus energy per tx (J)")
        ax.legend(fontsize=8)
        save(fig, "fig_e1_difficulty.pdf")


# ----------------------------- E2 -------------------------------------- #
def fig_e2(r):
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    rounds = None
    for arm in ["centralized", "pofl_full", "fedavg_plain"]:
        runs = [run["acc_curve"] for run in r["arms"][arm]
                if "acc_curve" in run]
        if not runs:
            continue
        n = min(len(c) for c in runs)
        curves = np.array([c[:n] for c in runs])
        mean, std = curves.mean(0), curves.std(0)
        xs = np.arange(1, n + 1)
        rounds = xs
        ls = "--" if arm == "centralized" else "-"
        ax.plot(xs, mean, ls, color=PALETTE[arm], lw=2, label=LABELS[arm])
        if len(runs) > 1:
            ax.fill_between(xs, mean - std, mean + std,
                            color=PALETTE[arm], alpha=0.15, lw=0)
    # local-only: horizontal reference (final mean over hospitals)
    lo = [run["final_acc_mean"] for run in r["arms"].get("local_only", [])
          if "final_acc_mean" in run]
    if lo and rounds is not None:
        ax.axhline(np.mean(lo), color=PALETTE["local_only"], lw=2, ls=":",
                   label=LABELS["local_only"] + " (final)")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig_e2_accuracy.pdf")


# ----------------------------- E3 -------------------------------------- #
def fig_e3_spotcheck(r):
    sc = r["ablations"].get("spot_check")
    if not sc:
        return
    rhos = sorted(float(k[3:]) for k in sc)
    det = [sc[f"rho{r_}"]["empirical_detection"] for r_ in rhos]
    cost = [sc[f"rho{r_}"]["verify_cost_s"] * 1000 for r_ in rhos]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.2))
    ax1.plot(rhos, det, "-o", color=PALETTE["pofl"], lw=2, ms=4)
    ax1.set_xlabel(r"Spot-check rate $\rho$")
    ax1.set_ylabel("Forgery detection rate")
    ax1.set_ylim(0, 1.05)
    ax2.plot(rhos, cost, "-o", color=PALETTE["pbft"], lw=2, ms=4)
    ax2.set_xlabel(r"Spot-check rate $\rho$")
    ax2.set_ylabel("Verify cost (ms)")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_e3_spotcheck.pdf")


def fig_e3_alloc(r):
    al = r["ablations"].get("allocation")
    if not al:
        return
    gammas = sorted(al.keys())
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    times = [al[g]["round_time_units"] for g in gammas]
    labels = [g.replace("gamma", r"$\gamma$=") for g in gammas]
    bars = ax.bar(labels, times, 0.5, color=PALETTE["pofl"])
    for b, t in zip(bars, times):
        ax.text(b.get_x() + b.get_width() / 2, t + 0.1, f"{t:.1f}",
                ha="center", fontsize=8, color=TEXT)
    ax.set_ylabel("Round time (work units)")
    ax.set_xlabel("Allocation formula")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_e3_alloc.pdf")


def fig_e3_noniid(r):
    nn = r["ablations"].get("noniid")
    if not nn:
        return
    order = [k for k in ["iid", "dir5", "dir05", "dir01"] if k in nn]
    names = {"iid": "IID", "dir5": r"Dir(5)", "dir05": r"Dir(0.5)",
             "dir01": r"Dir(0.1)"}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for k in order:
        curve = nn[k]["acc_curve"]
        ax.plot(range(1, len(curve) + 1), curve, "-", lw=2,
                label=names[k])
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Test accuracy")
    ax.legend(fontsize=8)
    save(fig, "fig_e3_noniid.pdf")


def fig_e3_variants(r):
    vf = r["ablations"].get("variants_folds")
    if not vf:
        return
    ms = sorted(int(k[1:]) for k in vf if k.startswith("m"))
    accs = [vf[f"m{m}"]["final_acc"] for m in ms]
    times = [vf[f"m{m}"]["wall_time_s"] for m in ms]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.2))
    ax1.plot(ms, accs, "-o", color=PALETTE["pofl"], lw=2, ms=4)
    ax1.set_xlabel(r"Variant count $m_0$")
    ax1.set_ylabel("Final accuracy")
    ax1.set_xticks(ms)
    ax2.plot(ms, times, "-o", color=PALETTE["pbft"], lw=2, ms=4)
    ax2.set_xlabel(r"Variant count $m_0$")
    ax2.set_ylabel("Total wall time (s)")
    ax2.set_xticks(ms)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_e3_variants.pdf")


# ----------------------------- E5 -------------------------------------- #
def fig_e5(r):
    ns = r["results"]["nodes_sweep"]
    nodes = sorted(int(k[1:]) for k in ns)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for e in ["pofl", "pbft", "pos"]:
        vals = [ns[f"n{n}"][e]["mean_block_latency_s"] * 1000
                for n in nodes]
        ax.plot(nodes, vals, "-o", color=PALETTE[e], lw=2, ms=4,
                label=LABELS[e])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Validators")
    ax.set_ylabel("Block latency (ms)")
    ax.set_xticks(nodes)
    ax.get_xaxis().set_major_formatter(
        matplotlib.ticker.FormatStrFormatter("%d"))
    ax.minorticks_off()
    ax.legend(fontsize=8)
    save(fig, "fig_e5_scaling.pdf")


def fig_e1b(r):
    """Lottery vs metering: consensus-attributable energy/tx and UWR vs N."""
    comp = r["comparison"]
    ns = sorted(int(k[1:]) for k in comp)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.3))
    for arm, color, label in [("lottery", PALETTE["pow"], "Lottery PoFL"),
                              ("metered", PALETTE["pofl"], "FLB (metered)")]:
        e = [comp[f"n{n}"][arm]["energy_per_tx_j"] for n in ns]
        u = [comp[f"n{n}"][arm]["uwr"] for n in ns]
        ax1.plot(ns, e, "-o", color=color, lw=2, ms=4, label=label)
        ax2.plot(ns, u, "-o", color=color, lw=2, ms=4, label=label)
    ax1.set_yscale("log")
    ax1.set_xlabel("Participants $N$")
    ax1.set_ylabel("Consensus energy per tx (J)")
    ax1.set_xticks(ns)
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Participants $N$")
    ax2.set_ylabel("Useful-work ratio")
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(ns)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_e1b_lottery.pdf")


def fig_e3_noniid_seeds(r):
    """3-seed non-IID severity with error bars."""
    nn = r["ablations"]["noniid"]
    order = [k for k in ["iid", "dir5", "dir05", "dir01"] if k in nn]
    names = {"iid": "IID", "dir5": "Dir(5)", "dir05": "Dir(0.5)",
             "dir01": "Dir(0.1)"}
    means = [nn[k]["final_acc_mean"] for k in order]
    stds = [nn[k]["final_acc_std"] for k in order]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(order))
    ax.bar(x, means, 0.55, yerr=stds, capsize=3, color=PALETTE["pofl"],
           error_kw={"ecolor": TEXT, "lw": 1})
    ax.set_xticks(x, [names[k] for k in order])
    ax.set_ylabel("Final accuracy")
    ax.set_xlabel("Partition regime")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_e3_noniid.pdf")


def fig_e7(r):
    """Fault injection: block height over time with kill/restart marks."""
    import json as _json
    a = r["analysis"]
    # timeline from the workstation chain
    blocks = []
    with open(os.path.join(HERE, "..", "chains_fault",
                           "workstation.jsonl")) as f:
        by_h = {}
        for line in f:
            b = _json.loads(line)
            by_h[b["index"]] = b["timestamp"]
        blocks = sorted(by_h.items())
    t0 = blocks[0][1]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.step([t - t0 for _, t in blocks], [h for h, _ in blocks],
            where="post", color=PALETTE["pofl"], lw=2)
    ax.axvline(a["kill_ts"] - t0, color=PALETTE["pow"], ls="--", lw=1.5)
    ax.text(a["kill_ts"] - t0 + 2, 5, "validator killed", rotation=90,
            fontsize=7, color=PALETTE["pow"])
    ax.axvline(a["restart_ts"] - t0, color=PALETTE["pbft"], ls="--", lw=1.5)
    ax.text(a["restart_ts"] - t0 + 2, 5, "restarted", rotation=90,
            fontsize=7, color=PALETTE["pbft"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Finalized height")
    save(fig, "fig_e7_fault.pdf")


def main():
    made = 0
    r1 = load("e1_consensus")
    if r1:
        fig_e1(r1); made += 1
    r2 = load("e2_fl_quality")
    if r2:
        fig_e2(r2); made += 1
    r3 = load("e3_ablations")
    if r3:
        fig_e3_spotcheck(r3); fig_e3_alloc(r3); fig_e3_noniid(r3)
        fig_e3_variants(r3); made += 1
    r5 = load("e5_scalability")
    if r5:
        fig_e5(r5); made += 1
    r1b = load("e1b_lottery")
    if r1b:
        fig_e1b(r1b); made += 1
    r3f = load("e3_ablations_f")
    if r3f:
        fig_e3_noniid_seeds(r3f); made += 1
    r7 = load("e7_faults")
    if r7:
        try:
            fig_e7(r7); made += 1
        except FileNotFoundError:
            print("[skip] chains_fault missing for fig_e7")
    missing = [n for n in ["e1_consensus", "e2_fl_quality", "e3_ablations",
                           "e5_scalability"] if load(n) is None]
    if missing:
        print(f"[skip] results not yet available: {missing}")
    print(f"done ({made} result sets plotted)")


if __name__ == "__main__":
    main()
