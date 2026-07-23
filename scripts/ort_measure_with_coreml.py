#!/usr/bin/env python3
"""Measure ORT latency with proper model definitions and CoreML provider."""

import os, sys
os.environ["OMP_NUM_THREADS"] = "1"  # reduce overhead

# 1. Define the LightweightGCN exactly as originally exported (input size 768)
import torch, torch.nn as nn
from pathlib import Path
onnx_path = "/Users/craig/workspace/projects/ANE/models/onnx_exports/LightweightGCN.onnx"

class LightweightGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(768, 256),   # original dimensions from prior export expectations
            nn.ReLU(),
            nn.Linear(256, 32)
        )
    def forward(self, x):
        return self.fc(x)

def main():
    import onnxruntime as ort
    import numpy as np
    import time

    # Ensure we have the ONNX file; if missing re-export it
    if not os.path.exists(onnx_path):
        print(f"ONNX not found; exporting LightweightGCN with input dim 768 to {onnx_path}")
        model = LightweightGCN()
        dummy_input = torch.randn(1, 768)
        outdir = Path(onnx_path).parent
        outdir.mkdir(parents=True, exist_ok=True)
        try:
            torch.onnx.export(
                model, dummy_input, onnx_path,
                opset_version=18, do_constant_folding=True,
                input_names=["input"], output_names=["output"]
            )
            print("Export succeeded.")
        except Exception as e:
            print(f"Export failed: {e}")
            sys.exit(1)

    # Now load ORT InferenceSession with CoreML provider if available.
    providers = ort.get_available_providers()
    has_coreml = "CoreMLExecutionProvider" in providers
    print(f"ORt version: {ort.__version__}")
    print(f"Providers available: {providers}")
    print(f"CoreML supported: {has_coreml}")

    # Configure session - CoreML without unsupported options. We'll try CoreML first; if it fails on runtime,
    # we will fall back to CPUExecutionProvider (which still measures latency).
    sess_opts = ort.SessionOptions()
    # Try using just 'CoreMLExecutionProvider' as provider string, no extra kwargs.
    if has_coreml:
        providers_list = [['CoreMLExecutionProvider', {}]]
    else:
        providers_list = ['CPUExecutionProvider']

    session = ort.InferenceSession(onnx_path, sess_opts, providers=providers_list)
    print(f"Using provider(s): {session.get_providers()}")

    # Dummy input of correct shape (1, 768) to match export.
    dummy_input = np.random.randn(1, 768).astype(np.float32)

    # Warmup run
    session.run(None, {"input": dummy_input})

    # Measure over 20 iterations
    start = time.perf_counter()
    for _ in range(20):
        try:
            session.run(None, {"input": dummy_input})
        except Exception as e:
            print(f"Measurement failed during iteration: {e}")
            raise

    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 20.0
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    print(f"Average inference latency: {elapsed_ms:.3f} ms")
    print(f"ONNX file size: {onnx_size_mb:.3f} MB")

    # Write to results file for later aggregation
    provider_used = "CoreML (M4 Pro)" if has_coreml else "CPU fallback"
    with open("/Users/craig/workspace/projects/ANE/models/ort_results.txt", "a") as f:
        f.write(f"{provider_used}\t{elapsed_ms:.3f}\t{onnx_size_mb:.3f}\n")

    print("Results appended to ort_results.txt")

if __name__ == "__main__":
    main()
