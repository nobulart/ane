#!/usr/bin/env python3
"""Complete 3-model ANE comparison: coremltools native path (CPU_AND_NE) on M3 Max.

Runs GCN, CeramicCNN, U-Net through torch.export -> run_decompositions -> ct.convert(CPU_AND_NE),
saves .mlpackage, measures latency. Emits a markdown comparison vs the ORT 1.18.1 CoreML EP numbers.

Uses Homebrew python3.10 (has torch + coremltools 9.0). Native ANE path.
"""
import os, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
import numpy as np
import coremltools as ct

BASE = Path("/Users/craig/workspace/projects/ANE/models")
NATIVE = BASE / "coreml_native"
NATIVE.mkdir(parents=True, exist_ok=True)

# ---- model defs (must match the ONNX exports for fair comparison) ----
class GCN(nn.Module):
    def __init__(s):
        super().__init__()
        s.fc = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 32))
    def forward(s, x):
        return s.fc(x)

class CeramicCNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 32, 7, stride=2, padding=3)
        s.relu1 = nn.ReLU()
        s.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        s.conv2 = nn.Conv2d(32, 64, 5, stride=1, padding=2)
        s.relu2 = nn.ReLU()
        s.adaptapool = nn.AdaptiveAvgPool2d((7, 7))
        s.flatten = nn.Flatten(start_dim=1)
        s.fc = nn.Linear(64 * 7 * 7, 5)
    def forward(s, x):
        h = s.relu1(s.conv1(x))
        h = s.maxpool(h)
        h = s.relu2(s.conv2(h))
        h = s.adaptapool(h)
        h = s.flatten(h)
        return s.fc(h)

class UNetANE(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        s.relu1 = nn.ReLU()
        s.pool1 = nn.MaxPool2d(2, 2)
        s.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        s.relu2 = nn.ReLU()
        s.up = nn.Upsample(scale_factor=2, mode="nearest")
        s.upconv = nn.Conv2d(128, 64, 3, padding=1)
        s.uprelu = nn.ReLU()
        s.out = nn.Conv2d(64, 10, 3, padding=1)
    def forward(s, x):
        c1 = s.relu1(s.conv1(x))
        p1 = s.pool1(c1)
        d1 = s.relu2(s.conv2(p1))
        u1 = s.up(d1)
        u1 = s.uprelu(s.upconv(u1))
        return s.out(u1)

MODELS = [
    ("LightweightGCN", GCN(),   (1, 768),     "input"),
    ("CeramicCNN",     CeramicCNN(), (1, 3, 28, 28), "input"),
    ("U-Net",          UNetANE(), (1, 3, 256, 256), "input"),
]

def run_one(name, model, shape, iname, batch):
    model = model.eval()
    # replace leading 1 in shape with batch
    bshape = (batch,) + shape[1:]
    ex = torch.export.export(model, (torch.randn(*bshape),))
    ex = ex.run_decompositions({})
    ml = ct.convert(
        ex,
        convert_to="mlprogram",
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.iOS16,
    )
    pkg = NATIVE / f"{name}.mlpackage"
    ml.save(str(pkg))
    # measure: input name via spec
    spec = ml.get_spec()
    actual_in = spec.description.input[0].name
    d = {actual_in: np.random.randn(*bshape).astype(np.float32)}
    for _ in range(5):
        ml.predict(d)
    t = time.perf_counter()
    N = 50
    for _ in range(N):
        ml.predict(d)
    ms = (time.perf_counter() - t) * 1000 / N
    # per-sample latency = total / batch
    per_sample = ms / batch
    sz = sum(p.stat().st_size for p in pkg.rglob("*") if p.is_file()) / 1e6
    print(f"{name:16s} batch={batch:2d} native-ANE {ms:.4f} ms total | {per_sample:.5f} ms/sample  size={sz:.3f} MB")
    return ms, per_sample, sz

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "onnx_exports" / "COMPARISON_3MODEL_ANE.md"))
    ap.add_argument("--tag", default="M3 Max")
    ap.add_argument("--batches", default="1,8,32", help="comma-separated batch sizes")
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]

    # results[name][batch] = (total_ms, per_sample_ms, sz_mb)
    results = {}
    for name, model, shape, iname in MODELS:
        results[name] = {}
        for b in batches:
            try:
                total, per, sz = run_one(name, model, shape, iname, b)
                results[name][b] = (total, per, sz)
            except Exception as e:
                print(f"{name:16s} batch={b} ERROR: {e}")

    # ORT EP reference numbers (batch=1, from M3_MAX_ANE_BENCH.md / earlier runs)
    ort_ep = {
        "LightweightGCN": 0.2427,
        "CeramicCNN": 0.1234,
        "U-Net": 30.17,
    }
    cpu_base = {
        "LightweightGCN": 0.4522,
        "CeramicCNN": 0.0722,
        "U-Net": 22.70,
    }

    md = [f"# Batched ANE Comparison — {args.tag} (measured)",
          "",
          f"Batches tested: {batches}. Native path = torch.export + run_decompositions + ct.convert(CPU_AND_NE).",
          "Per-sample latency = total_call_ms / batch. Throughput = batch / total_call_ms (samples/s).",
          ""]
    for name in ["LightweightGCN", "CeramicCNN", "U-Net"]:
        md.append(f"## {name}")
        md.append("")
        md.append("| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |")
        md.append("|---|---|---|---|")
        for b in batches:
            r = results.get(name, {}).get(b)
            if not r:
                md.append(f"| {b} | — | — | — |")
                continue
            total, per, sz = r
            tput = b / (total / 1000.0)
            md.append(f"| {b} | {total:.4f} | {per:.5f} | {tput:,.0f} |")
        # reference lines
        md.append(f"| *ORT EP (b=1)* | {ort_ep[name]:.4f} | {ort_ep[name]:.5f} | {1/(ort_ep[name]/1000):,.0f} |")
        md.append(f"| *CPU base (b=1)* | {cpu_base[name]:.4f} | {cpu_base[name]:.5f} | {1/(cpu_base[name]/1000):,.0f} |")
        md.append("")

    md.append(f"Host: {args.tag}. Reproduce: `python models/run_full_ane_comparison.py --tag \"{args.tag}\" --batches {args.batches} --out <file>`")
    Path(args.out).write_text("\n".join(md))
    print(f"\nWrote {args.out}")
