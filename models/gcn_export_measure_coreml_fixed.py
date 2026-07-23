#!/usr/bin/env python3
# Export LightweightGCN and measure ONNX Runtime latency on M3 Max.

import os, sys, time
os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/local/lib:${DYLD_LIBRARY_PATH:-}"
os.environ["OMP_NUM_THREADS"] = "1"

import torch, torch.nn as nn
from pathlib import Path

onnx_dir = "/Users/craig/workspace/projects/ANE/models/onnx_exports"
os.makedirs(onnx_dir, exist_ok=True)
onnx_path = os.path.join(onnx_dir, "LightweightGCN_768.onnx")

class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 32)
        )
    def forward(self, x):
        return self.fc(x)

def main():
    import onnxruntime as ort
    import numpy as np

    # Ensure ONNX file exists.
    if not os.path.exists(onnx_path):
        model = GCN()
        dummy_input = torch.randn(1, 768)
        abs_onnx = os.path.abspath(onnx_path)
        print(f"Exporting {abs_onnx}...")
        torch.onnx.export(
            model, dummy_input, abs_onnx,
            opset_version=18, do_constant_folding=True,
            input_names=["input"], output_names=["output"]
        )
        print("✅ Export succeeded.")

    # Prepare dummy input.
    dummy_input = {"input": np.random.randn(1, 768).astype(np.float32)}

    # Configure ORT session with CoreMLExecutionProvider using correct tuple format.
    sess_opts = ort.SessionOptions()
    try:
        print("\nCreating ONNX Runtime session with CoreML execution provider...")
        session = ort.InferenceSession(
            onnx_path,
            sess_opts,
            providers=[("CoreMLExecutionProvider", {})]  # tuple (string, dict) inside list.
        )
        print("✅ CoreMLExecutionProvider accepted.")
    except Exception as e:
        print(f"❌ Failed to use CoreML provider: {e}")
        # Fallback to default providers (CPU).
        session = ort.InferenceSession(onnx_path, sess_opts)
        print("✅ Fallback session created (CPU).")

    active_providers = [p.split(":")[0] for p in session.get_providers()]
    used_coreml = any("CoreMLExecutionProvider" in p or "coreml" in p.lower() for p in active_providers)
    print(f"\nActive providers: {active_providers}")
    print(f"Using CoreML provider: {used_coreml}")

    # Warmup.
    session.run(None, dummy_input)

    # Timing loop over 50 iterations.
    start = time.perf_counter()
    for _ in range(50):
        try:
            session.run(None, dummy_input)
        except Exception as e:
            print(f"Runtime error during timing: {e}")
            sys.exit(1)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 50.0

    # Record result.
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    provider_used = "CoreML (M3 Max)" if used_coreml else "CPU fallback"
    print(f"\n✅ Average inference latency: {elapsed_ms:.4f} ms")
    print(f"ONNX file size: {onnx_size_mb:.4f} MB")

    # Append to results sheet.
    with open("/Users/craig/workspace/projects/ANE/models/coreml_measure_results.txt", "w") as f:
        f.write(f"{provider_used}\t{elapsed_ms:.4f}\t{onnx_size_mb:.4f}\n")
    print("📄 Results saved to coreml_measure_results.txt")

if __name__ == "__main__":
    main()
