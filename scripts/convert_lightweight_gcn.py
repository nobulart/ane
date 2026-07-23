#!/usr/bin/env python3
"""Convert LightweightGCN ONNX to CoreML and measure ANE latency."""

import os, sys, time
import torch, coremltools as ct
from pathlib import Path

# Set environment variables needed by coremltools if they aren't already set.
os.environ["DYLD_LIBRARY_PATH"] = "/opt/homebrew/lib:/opt/homebrew/opt/open-mpi/lib"
os.environ["OMP_NUM_THREADS"] = "1"  # avoid parallelism overhead in single-threaded tests

ONNX_FILE = "/Users/craig/workspace/projects/ANE/models/onnx_exports/LightweightGCN.onnx"
MLMODEL_DIR = "/Users/craig/workspace/projects/ANE/models/coreml_converted/LightweightGCN.mlmodelc"

# Ensure ONNX exists; if not, produce it.
if not os.path.exists(ONNX_FILE):
    from torch import nn
    class LightweightGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(1024, 256),
                nn.ReLU(),
                nn.Linear(256, 32)
            )
        def forward(self, x):
            return self.fc(x)
    model = LightweightGCN()
    dummy_input = torch.randn(1, 1024)
    onnx_path = ONNX_FILE
    from pathlib import Path as p
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    print(f"Exporting to {onnx_path}...")
    try:
        torch.onnx.export(
            model, dummy_input, onnx_path,
            opset_version=18, do_constant_folding=True,
            input_names=["input"], output_names=["output"]
        )
        print("✅ Exported LightweightGCN ONNX")
    except Exception as e:
        print(f"FAILED export: {e}")
        sys.exit(1)

# Convert to CoreML.
if os.path.exists(MLMODEL_DIR):
    print(f"Using existing .mlmodelc at {MLMODEL_DIR}")
else:
    print(f"Converting ONNX → CoreML...")
    try:
        converted = ct.convert(
            ONNX_FILE,
            convert_to="mlprogram",
            compute_unit=ct.ComputeUnit.GPU_NEURALENGINE,
        )
        os.makedirs(os.path.dirname(MLMODEL_DIR), exist_ok=True)
        converted.save(MLMODEL_DIR)
        print(f"✅ Saved to {MLMODEL_DIR}")
    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        # Fallback to CPU/GPU if NE is unavailable.
        try:
            converted = ct.convert(ONNX_FILE, convert_to="mlprogram", compute_unit=ct.ComputeUnit.CPU_AND_GPU)
            os.makedirs(os.path.dirname(MLMODEL_DIR), exist_ok=True)
            converted.save(MLMODEL_DIR)
            print("✅ Fallback CoreML (CPU+GPU) saved")
        except Exception as e2:
            print(f"❌ Fallback conversion also failed: {e2}")
            sys.exit(1)

# Evaluate latency on M4 Pro (use ANE if available).
print("Measuring inference latency...")
try:
    model = ct.models.MLModel.load(MLMODEL_DIR)
except Exception as e:
    mpath = MLMODEL_DIR + "/" if not MLMODEL_DIR.endswith('.mlmodelc') else ""
    print(f"Failed to load {MLMODEL_DIR}: {e}")
    sys.exit(1)

# Prepare dummy input matching the ONNX model's interface (single unnamed tensor "input")
dummy_input = torch.randn(1, 1024).numpy()  # shape same as exported

# Warmup run
model.predict({"input": dummy_input})

# Measurement loop
start = time.perf_counter()
runs = 10
for _ in range(runs):
    model.predict({"input": dummy_input})
elapsed = (time.perf_counter() - start) / runs * 1000.0  # ms per run

print(f"✅ Inference latency: {elapsed:.2f} ms (average over {runs} warm-up+measured runs)")

# Also check model size
size_bytes = sum(os.path.getsize(p) for p in Path(MLMODEL_DIR).rglob('*') if p.is_file())
size_mb = size_bytes / 1e6
print(f"✅ Model size: {size_mb:.2f} MB")

# Write a simple result line to a file.
result_text = f"LightweightGCN\t{elapsed:.2f}\t{size_mb:.2f}"
with open("/Users/craig/workspace/projects/ANE/models/coreml_results.txt", "a") as fp:
    fp.write(result_text + "\n")

print("Result saved to coreml_results.txt")
