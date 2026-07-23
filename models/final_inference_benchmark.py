#!/usr/bin/env python3
"""Measure ONNX inference latency on M3 Max using ONNX Runtime CoreML provider."""
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # reduce multi-thread noise

import torch
import numpy as np
import onnxruntime as ort

# ONNX export directory.
ONNX_DIR = "/Users/craig/workspace/projects/ANE/models/onnx_exports"

def get_coreml_available():
    """Check if CoreMLExecutionProvider is available in current ORT."""
    return "CoreMLExecutionProvider" in ort.get_available_providers()

def load_ort_session(onnx_path):
    """Return an InferenceSession trying CoreML first, falling back to default."""
    try:
        # Try CoreML with explicit (string, dict) tuple format.
        session = ort.InferenceSession(
            onnx_path,
            providers=[("CoreMLExecutionProvider", {})]  # must be (str, dict) inside list.
        )
        print(f"✅ CoreML provider active: yes")
    except Exception as e:
        # Automatic fallback to default (CPU). ORT will use all available execution providers in order.
        session = ort.InferenceSession(onnx_path)
        print(f"⚠️ CoreML not used; falling back to CPUExecutionProvider: {e}")

    # Get active providers for logging.
    active_providers = [p.split(":")[0] for p in session.get_providers()]
    return session, active_providers

def warmup_predict(model, dummy_input):
    """Run a few warm-up predictions."""
    for _ in range(3):
        model.run(None, dummy_input)

def measure_latency_steps():
    # Model configurations: name (matches ONNX file basename), shape.
    configs = [
        ("LightweightGCN", (1, 768)),
        ("CeramicCNN",   (1, 3, 28, 28)),
        ("U-Net",       (1, 3, 256, 256)),
    ]

    results = []
    for name, shape in configs:
        onnx_path = os.path.join(ONNX_DIR, f"{name}.onnx")
        if not os.path.exists(onnx_path):
            print(f"❌ Missing ONNX file: {onnx_path}")
            continue

        try:
            session, active_providers = load_ort_session(onnx_path)
        except Exception as e:
            print(f"⚠️ Failed to create ORT session for {name}: {e}")
            continue

        # Create dummy input tensor matching the model's expected shape.
        dummy = {"input": np.random.randn(*shape).astype(np.float32)}

        # Warmup
        warmup_predict(session, dummy)

        # Measurement loop - 50 iterations for stability.
        start = time.perf_counter()
        try:
            for _ in range(50):
                session.run(None, dummy)
        except Exception as e:
            print(f"❌ Runtime error during timing loop for {name}: {e}")
            continue

        elapsed_ms = (time.perf_counter() - start) * 1000.0 / 50.0
        onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

        # Determine if CoreML was primary or fallback based on active providers list.
        coreml_active = any("CoreMLExecutionProvider" in p for p in active_providers)
        provider_label = "CoreML (M3 Max)" if coreml_active else "CPU fallback"

        print(f"\n{name}:")
        print(f"   🔢 Active providers: {active_providers}")
        print(f"   ⚡ Using CoreML execution provider: {coreml_active}")
        print(f"   🚦 Average inference latency: {elapsed_ms:.4f} ms")
        print(f"   📁 ONNX file size: {onnx_size_mb:.4f} MB")
        print(f"   🔹 Provider used: {provider_label}")

        # Record a structured line for later summarization.
        results.append((name, onnx_path, elapsed_ms, onnx_size_mb, provider_label))

    return results

def main():
    # First check CoreML availability.
    if get_coreml_available():
        print("✅ CoreMLExecutionProvider is available in ORT.")
    else:
        print("⚠️ CoreMLExecutionProvider NOT found in this ORT build, will fall back to CPU.")

    # Run measurements for each model.
    results = measure_latency_steps()

    # Write a summary CSV-like output to be parsed later.
    md_lines = [
        "# M3 Max Inference Benchmarks – ONNX Runtime (CoreML Execution Provider)\n",
        f"## Summary\n| Model | Latency (ms) | Size (MB) | Provider Used |\n",
        "|-------|--------------|-----------|---------------|"
    ]

    for name, path, lat, size, provider_label in results:
        md_lines.append(f"| {name} | {lat:.4f} | {size:.3f} | {provider_label} |")

    summary_text = "\n".join(md_lines)
    summary_path = os.path.join(ONNX_DIR, "M3_MAX_INFER_BENCH.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\n✅ Summary written to {summary_path}")

if __name__ == "__main__":
    main()
