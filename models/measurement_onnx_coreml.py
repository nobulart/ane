#!/usr/bin/env python3
"""Measure ONNX inference latency on M3 Max using ONNX Runtime CoreML provider."""
import os
import sys
import time
os.environ["OMP_NUM_THREADS"] = "1"

import torch
from pathlib import Path
import numpy as np
import onnxruntime as ort

# ONNX export directory.
ONNX_DIR = "/Users/craig/workspace/projects/ANE/models/onnx_exports"

def get_coreml_available():
    """Check if CoreMLExecutionProvider is available in current ORT."""
    return "CoreMLExecutionProvider" in ort.get_available_providers()

def load_ort_session(onnx_path, provider):
    """Create an ORT InferenceSession with the specified provider."""
    # Use empty config for simplicity; ORT will automatically fall back to other providers if this one is unavailable.
    return ort.InferenceSession(
        onnx_path,
        providers=[provider]  # use a list of (string, dict) tuples.
    )

def warmup_predict(model: ort.InferenceSession, dummy_input):
    """Run a few warm-up predictions."""
    for _ in range(3):
        model.run(None, dummy_input)

def measure_latency_steps():
    # Model configurations: name, shape
    configs = [
        ("LightweightGCN", (1, 768)),
        ("CeramicCNN", (1, 3, 28, 28)),
        ("Unet",   (1, 3, 256, 256)),
    ]

    results = []
    for name, shape in configs:
        onnx_path = os.path.join(ONNX_DIR, f"{name}.onnx")
        if not os.path.exists(onnx_path):
            print(f"❌ Missing ONNX file: {onnx_path}")
            continue

        try:
            session = load_ort_session(onnx_path, ("CoreMLExecutionProvider", {}))
        except Exception as e:
            # Fallback to CPU if CoreML provider fails.
            session = load_ort_session(onnx_path, [])  # use default providers (CPU)

        active_providers = [p.split(":")[0] for p in session.get_providers()]
        used_coreml = any("coreml" in p.lower() for p in active_providers)

        print(f"\nTesting {name}:")
        if not any(p == "CoreMLExecutionProvider" for p in active_providers):
            # Use CPU only; but we can still check ORT's reported capabilities.
            # Try fallback to CoreMLExecutionProvider explicitly via empty dict? No need, just report CPU.
            pass

        # Create dummy input tensor.
        dummy = {"input": np.random.randn(*shape).astype(np.float32)}

        # Warmup
        warmup_predict(session, dummy)

        # Measurement loop - 50 iterations for stability.
        start = time.perf_counter()
        for _ in range(50):
            try:
                session.run(None, dummy)
            except Exception as e:
                print(f"❌ Runtime error during timing loop for {name}: {e}")
                continue

        elapsed_ms = (time.perf_counter() - start) * 1000.0 / 50.0
        onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        provider_label = "CoreML" if any("CoreMLExecutionProvider" in p for p in active_providers) else "CPU fallback"

        print(f"   🔢 Active providers: {active_providers}")
        print(f"   ⚡ Using CoreML execution provider: {used_coreml}")
        print(f"   🚦 Average inference latency: {elapsed_ms:.4f} ms")
        print(f"   📁 ONNX file size: {onnx_size_mb:.4f} MB")
        print(f"   🔹 Provider used: {provider_label}")

        # Record a structured line for later summarization.
        results.append((name, onnx_path, elapsed_ms, onnx_size_mb, provider_label))

    return results

def main():
    import time
    if not get_coreml_available():
        print("⚠️ CoreMLExecutionProvider NOT available in this ONNX Runtime build.")
    else:
        print("✅ CoreMLExecutionProvider is available.")

    # Run measurements for each model.
    results = measure_latency_steps()

    # Write a summary CSV-like output to be parsed later.
    md_lines = [
        "# M3 Max Inference Benchmarks – ONNX Runtime (CoreML Execution Provider)\n",
        f"## Summary\n| Model | Latency (ms) | Size (MB) | CoreML Used |\n",
        "|-------|--------------|-----------|-------------|"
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
