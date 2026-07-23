#!/usr/bin/env python3
"""Native coremltools ONNX->CoreML conversion with ANE (CPU_AND_NE), then measure latency on M3 Max.

This is the canonical Apple ANE path and does NOT depend on onnxruntime's CoreML EP.
"""
import os, time, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import coremltools as ct
import torch

BASE = Path("/Users/craig/workspace/projects/ANE/models")
ONNX_DIR = BASE / "onnx_exports"
MLDIR = BASE / "coreml_native"
MLDIR.mkdir(parents=True, exist_ok=True)

# (name, onnx_file, dummy_shape)
MODELS = [
    ("LightweightGCN", "LightweightGCN.onnx", (1, 768)),
    ("CeramicCNN",     "CeramicCNN.onnx",     (1, 3, 28, 28)),
    ("U-Net",          "U-Net.onnx",          (1, 3, 256, 256)),
]

def convert_one(name, onnx_file, shape):
    onnx_path = ONNX_DIR / onnx_file
    mlpkg = MLDIR / f"{name}.mlpackage"
    if mlpkg.exists():
        print(f"[reuse] {name}: {mlpkg}")
    else:
        print(f"[convert] {name} -> ANE (CPU_AND_NE) ...")
        # coremltools 9.0: source='onnx' for .onnx files; compute_units (plural)
        mlmodel = ct.convert(
            str(onnx_path),
            source="auto",
            convert_to="mlprogram",
            compute_units=ct.ComputeUnit.CPU_AND_NE,  # ANE
            minimum_deployment_target=ct.target.iOS16,  # mlprogram needs >= iOS15/16
        )
        mlmodel.save(str(mlpkg))
        print(f"  saved {mlpkg}")

    # Load + measure
    model = ct.models.MLModel.load(str(mlpkg))
    dummy = {"input": np.random.randn(*shape).astype(np.float32)}
    # warmup
    for _ in range(3):
        model.predict(dummy)
    t0 = time.perf_counter()
    N = 50
    for _ in range(N):
        model.predict(dummy)
    ms = (time.perf_counter() - t0) * 1000.0 / N
    size_mb = sum(p.stat().st_size for p in mlpkg.rglob("*") if p.is_file()) / 1e6
    print(f"  latency={ms:.4f} ms  size={size_mb:.3f} MB  pkg={mlpkg.name}")
    return ms, size_mb

if __name__ == "__main__":
    rows = []
    for name, onnx_file, shape in MODELS:
        try:
            ms, mb = convert_one(name, onnx_file, shape)
            rows.append((name, ms, mb))
        except Exception as e:
            print(f"[ERR] {name}: {e}")
    # summary
    md = ["# Native CoreML (ANE / CPU_AND_NE) — M3 Max", "",
          "| Model | Latency (ms) | Size (MB) |", "|---|---|---|"]
    for n, ms, mb in rows:
        md.append(f"| {n} | {ms:.4f} | {mb:.3f} |")
    (ONNX_DIR / "SUMMARY_COREML_NATIVE.md").write_text("\n".join(md))
    print("\nWrote", ONNX_DIR / "SUMMARY_COREML_NATIVE.md")
    for r in rows:
        print(r)
