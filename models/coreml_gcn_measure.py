#!/usr/bin/env python3
# Measure LightweightGCN inference on M3 Max using CoreMLExecutionProvider.

import os, sys, time

os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/local/lib:${DYLD_LIBRARY_PATH:-}"
os.environ["OMP_NUM_THREADS"] = "1"

import torch, torch.nn as nn
from pathlib import Path
onnx_path = "/Users/craig/workspace/projects/ANE/models/onnx_exports/LightweightGCN.onnx"
mlmodel_dir = "/Users/craig/workspace/projects/ANE/models/coreml_converted/LightweightGCN.mlmodelc"

class LightweightGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(768, 256),  # matching the original export expectation
            nn.ReLU(),
            nn.Linear(256, 32)
        )
    def forward(self, x):
        return self.fc(x)

def main():
    import onnxruntime as ort
    import numpy as np

    print("ONNX Runtime version:", ort.__version__)
    providers = [f"* {p}" for p in ort.get_available_providers()]
    print("Providers available:\n" + "\n".join(providers))

    # Ensure the ONNX file exists with correct dimensions.
    if not os.path.exists(onnx_path):
        print(f"\nONNX file missing; re-exporting LightweightGCN (input dim 768) to {onnx_path}")
        model = LightweightGCN()
        dummy_input = torch.randn(1, 768)
        outdir = Path(onnx_path).parent
        outdir.mkdir(parents=True, exist_ok=True)
        try:
            # Pass absolute onnx_path to avoid any path resolution issues.
            abs_onnx = str(Path(onnx_path).resolve())
            print(f"Exporting {abs_onnx}...")
            torch.onnx.export(
                model, dummy_input, abs_onnx,
                opset_version=18, do_constant_folding=True,
                input_names=["input"], output_names=["output"]
            )
            print("Export succeeded.")
        except Exception as e:
            print(f"Export failed: {e}")
            sys.exit(1)

    # Try using ONNXRuntime with CoreMLExecutionProvider without extra options.
    sess_opts = ort.SessionOptions()
    if True:  # always try CoreML first, fallback to CPU if needed.
        try:
            session = ort.InferenceSession(
                onnx_path,
                sess_opts,
                providers=[['CoreMLExecutionProvider', {}]],  # empty options dict is acceptable.
                # ORT expects a tuple of (provider_name, provider_options). Empty options work for CoreML.
            )
            print("\n✅ Using CoreMLExecutionProvider")
        except Exception as e:
            print(f"\n⚠️ CoreMLExecutionProvider failed: {e}")
            try:
                session = ort.InferenceSession(onnx_path, sess_opts)
                # ORT automatically falls back to CPUExecutionProvider when no special provider specified.
                print("Falling back to default providers (CPU).")
            except Exception as e2:
                print(f"OR failed to create session with defaults: {e2}")
                sys.exit(1)

    print("Active providers:", session.get_providers())

    # Prepare dummy input matching the model graph (input name "input", shape 1,768)
    dummy_input = {"input": np.random.randn(1, 768).astype(np.float32)}

    # Warmup run
    session.run(None, dummy_input)

    # Timing over 50 runs for stability.
    start = time.perf_counter()
    for _ in range(50):
        try:
            session.run(None, dummy_input)
        except Exception as e:
            print(f"Runtime error during timing loop: {e}")
            sys.exit(1)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 50.0

    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    # Determine which provider actually was used from session.get_providers() output
    active = [p.split(":")[0] for p in session.get_providers()]  # sometimes prefixed with path; extract type.
    used_coreml = any("CoreMLExecutionProvider" in p or "coreml" in p.lower() for p in active)

    provider_used = "CoreML (M3 Max)" if used_coreml else "CPU fallback"

    print(f"\nAverage inference latency: {elapsed_ms:.4f} ms")
    print(f"ONNX file size: {onnx_size_mb:.4f} MB")

    # Record results for later aggregation.
    with open("/Users/craig/workspace/projects/ANE/models/coreml_measure_results.txt", "w") as f:
        f.write(f"{provider_used}\t{elapsed_ms:.4f}\t{onnx_size_mb:.4f}\n")

    print("Results recorded to /Users/craig/workspace/projects/ANE/models/coreml_measure_results.txt")

if __name__ == "__main__":
    main()
