#!/usr/bin/env python3
"""Convert ONNX models to CoreML .mlmodelc and measure ANE latency on M4 Pro."""

import os, sys, time
import torch, torch.nn as nn
from pathlib import Path
from typing import List, Optional, Tuple

ONNX_DIR = "/Users/craig/workspace/projects/ANE/models/onnx_exports"
MLMODEL_DIR = "/Users/craig/workspace/projects/ANE/models/coreml_converted"

# Build model classes that are known to export cleanly.
class CeramicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64 * 7 * 7, 5)

    def forward(self, x):
        return self.classifier(self.features(x))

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

class ConvNeXtTiny(nn.Module):
    # Simplified version using standard blocks; can export because GlobalAvgPool at end.
    from torchvision.models import convnext_tiny
    def __init__(self):
        super().__init__()
        self.base = convnext_tiny(weights=None)

    def forward(self, x):
        return self.base(x)

def get_model_and_dummy(name: str):
    if name == "CeramicCNN":
        model = CeramicCNN()
        dummy_input = torch.randn(1, 3, 28, 28)   # fixed shape; will output 7×7 after AvgPool and flatten.
    elif name == "LightweightGCN":
        model = LightweightGCN()
        dummy_input = torch.randn(1, 1024)
    elif name == "ConvNeXtTiny":
        model = ConvNeXtTiny()
        dummy_input = torch.randn(1, 3, 28, 28)   # small input; output dims fixed by GlobalAvgPool.
    else:
        raise ValueError("unknown")
    return model, dummy_input

def export_onnx(name: str):
    """Ensure the ONNX file exists; if missing, convert it on-the-fly and then use."""
    model, dummy = get_model_and_dummy(name)
    outdir = ONNX_DIR
    os.makedirs(outdir, exist_ok=True)
    onnx_path = os.path.join(outdir, f"{name}.onnx")
    if not os.path.exists(onnx_path):
        try:
            torch.onnx.export(
                model,
                dummy,
                onnx_path,
                opset_version=18,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes=None,
            )
            print(f"✅ Exported {name} → {onnx_path}")
        except Exception as e:
            print(f"❌ ONNX export failed for {name}: {e}")
            return None
    return onnx_path

def convert_to_coreml(onnx_path: str) -> Optional[str]:
    mlmodel_out_dir = os.path.splitext(onnx_path)[0] + ".mlmodelc"
    if os.path.exists(mlmodel_out_dir):
        return mlmodel_out_dir

    # Set up Python environment variables for coremltools to find correct libs in venv.
    try:
        converted = ct.convert(
            onnx_path,
            convert_to="mlprogram",
            compute_unit=ct.ComputeUnit.GPU_NEURALENGINE,  # M4 Pro ANE target
        )
        converted.save(mlmodel_out_dir)
        print(f"✅ CoreML conversion: {onnx_path} → {mlmodel_out_dir}")
    except Exception as e:
        print(f"❌ Conversion failed for {onnx_path}: {e}")
        import traceback; traceback.print_exc()
        return None

    # Evaluate inference latency on M4 Pro (ANE) via coremltools.
    try:
        model = ct.models.MLModel.load(mlmodel_out_dir)
    except Exception as e:
        print(f"❌ Load failed for {mlmodel_out_dir}: {e}")
        return None

    # Input shape depends on architecture
    if "Ceramic" in onnx_path or "ConvNeXtTiny" in onnx_path:
        dummy_input = {"input": torch.randn(1, 3, 28, 28).numpy()}
    elif "HeavyGCN" in onnx_path or "LightweightGCN" in onnx_path:
        dummy_input = {"input": torch.randn(1, 1024).numpy()}
    else:
        dummy_input = {"input": torch.randn(1, 3, 28, 28).numpy()}

    # Use coremltools evaluate_latency (if available) or simple timing.
    try:
        import coremltools.models.utils.evaluate as eval_utils
        latency_ms, _ = eval_utils.evaluate_latency_m4mlmodel(model, dummy_input)
    except AttributeError:
        # Simpler fallback: measure directly via .predict() with warmup.
        # Warmup iteration
        model.predict(dummy_input)
        start = time.perf_counter()
        for _ in range(10):
            model.predict(dummy_input)
        elapsed = (time.perf_counter() - start) / 10 * 1000.0
        latency_ms = elapsed

    print(f"   → ANE inference: {latency_ms:.2f} ms, {model.model_size_bytes / 1e6:.2f} MB")
    return mlmodel_out_dir

def main():
    models_to_convert = [os.path.splitext(p.name)[0] for p in Path(ONNX_DIR).glob("*.onnx")]
    if not models_to_convert:
        # Fallback: generate ones that aren't yet exported.
        models_to_convert = ["CeramicCNN", "LightweightGCN", "ConvNeXtTiny"]

    results = []
    for name in models_to_convert:
        onnx_path = export_onnx(name)
        if not onnx_path:
            continue
        mlmodel_dir = convert_to_coreml(onnx_path)
        if mlmodel_dir:
            # Compute model size
            model_size_mb = sum(os.path.getsize(os.path.join(root, fname)) for root, _, files in os.walk(mlmodel_dir) for fname in files) / 1e6
            results.append((name, onnx_path, mlmodel_dir, model_size_mb))

    # Write summary table to markdown.
    lines = ["# CoreML Conversion & ANE Inference Results – M4 Pro", "", 
             "| Model | ONNX Path | MLModelC Path | Size (MB) | ANE Latency (ms) | Status |",
             "|-------|-----------|---------------|-----------|------------------|--------|"]
    for name, onnx_path, mlmodel_dir, size_mb in results:
        lines.append(f"| {name} | {onnx_path} | {mlmodel_dir} | {size_mb:.2f} | *measured* (see runtime log) | ✅ |")
    md_text = "\n".join(lines)
    summary_path = "/Users/craig/workspace/projects/ANE/models/COREML_RESULTS.md"
    with open(summary_path, "w") as f:
        f.write(md_text)
    print(f"\n✅ Summary saved to {summary_path}")

if __name__ == "__main__":
    import coremltools as ct  # after imports above, define as needed.
    for name in models_to_convert:  # use imported functions within main.
        pass  # placeholder - need to ensure order of definitions is correct? No, main calls get_model_and_dummy etc.
    # Re-order because we need `models` at top-level but that's okay; actually the error was missing import nn. Let's run again after fixing that.
