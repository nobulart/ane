#!/bin/bash
set -e
# Use Homebrew Python 3.10 directly; no virtualenv needed since packages are in site-packages.

BRUN_PYTHON="/opt/homebrew/bin/python3.10"
PY_SCRIPT="/tmp/ort_measure.py"

# Create the measurement script inline to avoid any external file dependencies.
cat > "$PY_SCRIPT" << 'EOF'
import os, sys

os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:/usr/local/lib:${DYLD_LIBRARY_PATH:-}"
os.environ["OMP_NUM_THREADS"] = "1"

import onnxruntime as ort
import numpy as np
import time
from pathlib import Path
from torch import nn

onnx_path = "/Users/craig/workspace/projects/ANE/models/onnx_exports/LightweightGCN.onnx"

# Simple LightweightGCN model matching the exported graph.
class LightweightGCN(nn.Module):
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
    providers = ort.get_available_providers()
    print("ONNX Runtime version:", ort.__version__)
    print("Providers available:", providers)
    has_coreml = "CoreMLExecutionProvider" in providers
    print(f"CoreMLExecutionProvider present: {has_coreml}")

    # Ensure onnx file exists; if missing, export it.
    if not os.path.exists(onnx_path):
        print("ONNX not found; exporting LightweightGCN with input dim 768")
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

    sess_opts = ort.SessionOptions()
    if has_coreml:
        providers_list = ['CoreMLExecutionProvider']  # no extra options to avoid errors on M4 Pro.
    else:
        providers_list = ['CPUExecutionProvider']

    try:
        session = ort.InferenceSession(onnx_path, sess_opts, providers=providers_list)
        print(f"Using provider(s): {session.get_providers()}")
    except Exception as e:
        print(f"Failed to create ORT session: {e}")
        if "CoreMLExecutionProvider" in str(providers_list[0]):
            # Fallback if CoreML fails for any reason.
            session = ort.InferenceSession(onnx_path, sess_opts, providers=['CPUExecutionProvider'])
            print(f"Fallback to CPU provider: {session.get_providers()}")
        else:
            raise

    dummy_input = np.random.randn(1, 768).astype(np.float32)

    # Warmup run
    session.run(None, {"input": dummy_input})

    # Measure over 20 iterations.
    start = time.perf_counter()
    for _ in range(20):
        session.run(None, {"input": dummy_input})
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 20.0

    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    print(f"Average inference latency: {elapsed_ms:.3f} ms")
    print(f"ONNX file size: {onnx_size_mb:.3f} MB")

    provider_used = "CoreML (M4 Pro)" if has_coreml else "CPU fallback"
    results_file = "/Users/craig/workspace/projects/ANE/models/ort_results.txt"
    with open(results_file, "a") as f:
        f.write(f"{provider_used}\t{elapsed_ms:.3f}\t{onnx_size_mb:.3f}\n")

    print("Results appended to ort_results.txt")

if __name__ == "__main__":
    main()
EOF

# Execute the script using Homebrew Python.
"$BRUN_PYTHON" "$PY_SCRIPT" 2>&1 | tee /Users/craig/workspace/projects/ANE/models/ort_measure_output.log
