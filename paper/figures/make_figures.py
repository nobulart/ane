#!/usr/bin/env python3
"""Generate vector (PDF) figures for the ANE whitepaper from MEASURED benchmark data.

All numbers are taken verbatim from the project's benchmark report files:
  models/onnx_exports/BATCHED_M3MAX.md, BATCHED_STUDIO.md
  models/onnx_exports/COMPARISON_3MODEL_ANE.md, COMPARISON_3MODEL_STUDIO.md
  models/onnx_exports/REALWEIGHTS_M3MAX.md, REALWEIGHTS_STUDIO.md
  models/onnx_exports/QUANT_ANE.md, QUANT_ANE_STUDIO.md
  models/onnx_exports/INT8_VALIDATION.md

Run: python paper/figures/make_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent
plt.rcParams.update({
    "font.size": 10, "font.family": "serif", "axes.titlesize": 11,
    "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
})
C_MAX = "#1f77b4"     # M3 Max
C_ULT = "#d62728"     # M3 Ultra
C_NAT = "#2ca02c"     # native ANE
C_ORT = "#ff7f0e"     # ORT EP
C_CPU = "#9467bd"     # CPU

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", format="pdf")
    print("wrote", name)

# ---------------------------------------------------------------------------
# Fig 1: Batched ANE per-sample latency — toy archs, Max vs Ultra (log scale)
# Source: BATCHED_M3MAX.md / BATCHED_STUDIO.md  (per-sample ms)
# ---------------------------------------------------------------------------
def fig_batched():
    models = ["GCN", "CeramicCNN", "U-Net"]
    batches = [1, 8, 32]
    max_d = {  # per-sample ms
        "GCN": [0.05077, 0.03497, 0.00778],
        "CeramicCNN": [0.23100, 0.03346, 0.00840],
        "U-Net": [1.40402, 1.05945, 1.07371],
    }
    ult_d = {
        "GCN": [0.04162, 0.02805, 0.00752],
        "CeramicCNN": [0.22415, 0.03156, 0.00848],
        "U-Net": [1.37770, 1.02222, 0.99671],
    }
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    x = np.arange(len(batches)); w = 0.38
    for ax, m in zip(axes, models):
        ax.bar(x - w/2, max_d[m], w, label="M3 Max", color=C_MAX)
        ax.bar(x + w/2, ult_d[m], w, label="M3 Ultra", color=C_ULT)
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels([f"b={b}" for b in batches])
        ax.set_title(m)
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylim(0.005, 3)
    axes[0].set_ylabel("Per-sample latency (ms, log)")
    axes[0].legend(loc="upper right", framealpha=0.9)
    fig.suptitle("Batched ANE per-sample latency — toy architectures (native path, log scale)", y=1.02)
    save(fig, "fig1_batched.pdf")

# ---------------------------------------------------------------------------
# Fig 2: Native ANE vs ORT EP vs CPU — 3-model toy comparison (M3 Max)
# Source: COMPARISON_3MODEL_ANE.md
# ---------------------------------------------------------------------------
def fig_paths():
    models = ["GCN", "CeramicCNN", "U-Net"]
    native = [0.0480, 0.2164, 1.5921]
    ort = [0.2427, 0.1234, 30.1700]
    cpu = [0.4522, 0.0722, 22.7000]
    x = np.arange(len(models)); w = 0.27
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(x - w, native, w, label="coremltools native ANE", color=C_NAT)
    ax.bar(x, ort, w, label="ORT 1.18.1 CoreML EP", color=C_ORT)
    ax.bar(x + w, cpu, w, label="CPU baseline", color=C_CPU)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Latency (ms, log)")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(0.03, 50)
    ax.legend(framealpha=0.9)
    ax.set_title("ANE paths vs CPU — toy models (M3 Max, batch 1, log scale)")
    save(fig, "fig2_paths.pdf")

# ---------------------------------------------------------------------------
# Fig 3: Real-weights cross-machine — ResNet18 & LRASPP batch scaling
# Source: REALWEIGHTS_M3MAX.md / REALWEIGHTS_STUDIO.md  (total ms)
# ---------------------------------------------------------------------------
def fig_realweights():
    batches = [1, 8, 32]
    rn_max = [0.6732, 2.8722, 9.6555]
    rn_ult = [1.2097, 2.7363, 9.5534]
    la_max = [5.6300, 34.7033, 132.3602]
    la_ult = [4.4176, 31.6264, 122.2392]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(len(batches)); w = 0.38
    for ax, (mx, ult, title) in zip(axes, [
            (rn_max, rn_ult, "ResNet18 (224×224)"),
            (la_max, la_ult, "LR-ASPP (512×512)")]):
        ax.bar(x - w/2, mx, w, label="M3 Max", color=C_MAX)
        ax.bar(x + w/2, ult, w, label="M3 Ultra", color=C_ULT)
        ax.set_xticks(x); ax.set_xticklabels([f"b={b}" for b in batches])
        ax.set_title(title); ax.set_ylabel("Total call (ms)")
    axes[0].legend(framealpha=0.9)
    fig.suptitle("Real-weights ANE latency — cross-machine (native path)", y=1.02)
    save(fig, "fig3_realweights.pdf")

# ---------------------------------------------------------------------------
# Fig 4: INT8 quantization — size & latency (M3 Max)
# Source: QUANT_ANE.md
# ---------------------------------------------------------------------------
def fig_quant():
    models = ["ResNet18", "LRASPP", "CoraGCN"]
    base_mb = [23.4, 6.7, 0.1]
    int8_mb = [11.7, 3.4, 0.0]
    base_ms = [1.089, 6.456, 9.296]
    int8_ms = [0.684, 5.510, 9.577]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(len(models)); w = 0.38
    axL.bar(x - w/2, base_mb, w, label="fp16 baseline", color=C_MAX)
    axL.bar(x + w/2, int8_mb, w, label="INT8", color=C_NAT)
    axL.set_xticks(x); axL.set_xticklabels(models)
    axL.set_ylabel("Model size (MB)"); axL.set_title("Model size: fp16 vs INT8")
    axL.legend(framealpha=0.9)
    axR.bar(x - w/2, base_ms, w, label="fp16 baseline", color=C_MAX)
    axR.bar(x + w/2, int8_ms, w, label="INT8", color=C_NAT)
    axR.set_xticks(x); axR.set_xticklabels(models)
    axR.set_ylabel("Latency (ms, b=1)"); axR.set_title("ANE latency: fp16 vs INT8")
    axR.legend(framealpha=0.9)
    fig.suptitle("INT8 post-training quantization (M3 Max, native ANE)", y=1.02)
    save(fig, "fig4_quant.pdf")

# ---------------------------------------------------------------------------
# Fig 5: INT8 validation — CoraGCN accuracy + vision fidelity
# Source: INT8_VALIDATION.md  (CoraGCN true acc; vision agreement)
# ---------------------------------------------------------------------------
def fig_validation():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9, 3.4))
    # CoraGCN accuracy
    axL.bar(["fp16", "INT8"], [0.808, 0.808], color=[C_MAX, C_NAT])
    axL.set_ylim(0.78, 0.82); axL.set_ylabel("Cora test accuracy")
    axL.set_title("CoraGCN: real test accuracy (drop = 0.0%)")
    for i, v in enumerate([0.808, 0.808]):
        axL.text(i, v + 0.0008, f"{v:.3f}", ha="center", fontsize=9)
    # LRASPP VOC mIoU (labeled) + size
    models = ["LRASPP mIoU", "LRASPP size (MB)"]
    fp16 = [0.6473, 6.7]
    int8 = [0.5810, 3.4]
    x = np.arange(2); w = 0.38
    axR2 = axR  # we plot two metrics with scaled bars
    # left axis: mIoU; right axis: size
    axR.bar(x[0] - w/2, [fp16[0]], w, label="fp16", color=C_MAX)
    axR.bar(x[0] + w/2, [int8[0]], w, label="INT8", color=C_NAT)
    axR.set_xticks([x[0]]); axR.set_xticklabels(["mIoU (VOC val)"])
    axR.set_ylim(0, 0.75); axR.set_ylabel("mIoU (Pascal VOC2012 val)")
    axR.set_title("LRASPP: INT8 costs 6.7 mIoU pts, 2x smaller")
    for i, (a, b) in enumerate([(fp16[0], int8[0])]):
        axR.text(i - w/2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        axR.text(i + w/2, b + 0.01, f"{b:.3f}", ha="center", fontsize=8)
    axR.legend(framealpha=0.9, loc="upper right")
    fig.suptitle("INT8 validation — labeled sets (CoraGCN lossless; LRASPP -6.7 mIoU)", y=1.02)
    save(fig, "fig5_validation.pdf")

if __name__ == "__main__":
    fig_batched()
    fig_paths()
    fig_realweights()
    fig_quant()
    fig_validation()
    print("ALL FIGURES DONE")
