#!/usr/bin/env python3
# Export LightweightGCN (768 input) to ONNX and measure ORT latency with CoreMLExecutionProvider on M3 Max.

import os, sys, time
os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/local/lib:${DYLD_LIBRARY_PATH:-}"  # ensure coremltools can find libs.
os.environ["OMP_NUM_THREADS"] = "1"   # avoid multi-threading noise in timings.

import torch, torch.nn as nn
from pathlib import Path

# ONNX export directory and file where we put the model.
onnx_dir = "/Users/craig/workspace/projects/ANE/models/onnx_exports"
Path(onnx_dir).mkdir(parents=True, exist_ok=True)
onnx_path = str(Path(onnx_dir)/"LightweightGCN_768.onnx")

# LightweightGCN with input dim 768 (matching domain adaptation requirement for scientific viz/gcn).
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

    print("ONNX Runtime version:", ort.__version__)
    providers = [f"* {p}" for p in ort.get_available_providers()]
    print("\nProviders available:\n" + "\n".join(providers))

    # Ensure the ONNX file exists with correct dimensions.
    if not os.path.exists(onnx_path):
        print(f"\nONNX file missing; re-exporting LightweightGCN (input dim 768) to {onnx_path}")
        model = GCN()
        dummy_input = torch.randn(1, 768)

        try:
            # Pass absolute onnx_path to avoid any path resolution issues.
            abs_onnx = os.path.abspath(onnx_path)
            print(f"Exporting {abs_onnx}...")
            torch.onnx.export(
                model, dummy_input, abs_onnx,
                opset_version=18, do_constant_folding=True,
                input_names=["input"], output_names=["output"]
            )
            print("✅ Export succeeded.")
        except Exception as e:
            print(f"❌ Export failed: {e}")
            sys.exit(1)

    # Configure ORT session.
    sess_opts = ort.SessionOptions()
    try:
        # CoreMLExecutionProvider without extra options; empty dict works for M3 Max.
        print("\nAttempting to create ONNX Runtime session with CoreML execution provider...")
        session = ort.InferenceSession(
            onnx_path,
            sess_opts,
            providers=[['CoreMLExecutionProvider', {}]],  # exact format required; empty dict is acceptable.
        )
        print("✅ CoreMLExecutionProvider used successfully.")
    except Exception as e:
        print(f"\n⚠️ CoreMLExecutionProvider failed: {e}")
        try:
            session = ort.InferenceSession(onnx_path, sess_opts)
            # ORT automatically falls back to CPUExecutionProvider when no special provider specified.
            print("🔁 Falling back to default providers (CPU).")
        except Exception as e2:
            print(f"OR failed to create session with defaults: {e2}")
            sys.exit(1)

    active_providers = [p.split(":")[0] for p in session.get_providers()]  # sometimes prefixed with path; extract type.
    used_coreml = any("CoreMLExecutionProvider" in p or "coreml" in p.lower() for p in active_providers)

    # Dummy input matching the model graph (input name "input", shape 1,768).
    dummy_input = {"input": np.random.randn(1, 768).astype(np.float32)}

    # Warmup run.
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

    provider_used = "CoreML (M3 Max)" if used_coreml else "CPU fallback"

    print(f"\n✅ Average inference latency: {elapsed_ms:.4f} ms")
    print(f"ONNX file size: {onnx_size_mb:.4f} MB")
    print(f"🔁 CoreML provider active: {used_coreml}")

    # Record results for later aggregation.
    with open("/Users/craig/workspace/projects/ANE/models/coreml_measure_results.txt", "w") as f:
        f.write(f"{provider_used}\t{elapsed_ms:.4f}\t{onnx_size_mb:.4f}\n")

    print("📄 Results recorded to /Users/craig/workspace/projects/ANE/models/coreml_measure_results.txt")

if __name__ == "__main__":
    main()
