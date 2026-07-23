#!/usr/bin/env python3
"""Export models to ONNX and CoreML on M3 Max, measure inference."""
import os, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # reduce multi-thread noise

import torch
import torch.nn as nn
import numpy as np
import coremltools as ct

BASE_DIR = "/Users/craig/workspace/projects/ANE/models"
ONNX_DIR = os.path.join(BASE_DIR, "onnx_exports")
MLMODEL_DIR = os.path.join(BASE_DIR, "coreml_converted")

os.makedirs(ONNX_DIR, exist_ok=True)
os.makedirs(MLMODEL_DIR, exist_ok=True)

# Models: LightweightGCN, U-Net, CeramicCNN. We'll define them inline with static shapes and set eval mode before export.
class GCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 32)
        )
    def forward(self, x: torch.Tensor):
        return self.fc(x)

class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dconv1 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.upout = nn.Conv2d(64, 10, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor):
        c1 = self.relu1(self.conv1(x))
        p1 = self.pool1(c1)
        d1 = self.relu2(self.dconv1(p1))
        u1 = self.upconv1(d1)
        return self.upout(u1)

class CeramicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3)
        self.relu1 = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2)
        self.relu2 = nn.ReLU()
        self.adaptapool = nn.AdaptiveAvgPool2d((7, 7))
        self.flatten = nn.Flatten(start_dim=1)
        self.fc = nn.Linear(64 * 7 * 7, 5)

    def forward(self, x: torch.Tensor):
        h = self.relu1(self.conv1(x))
        h = self.maxpool(h)
        h = self.relu2(self.conv2(h))
        h = self.adaptapool(h)
        h = self.flatten(h)
        return self.fc(h)

def export_onnx(model: nn.Module, dummy_input: torch.Tensor, model_name: str):
    onnx_path = os.path.join(ONNX_DIR, f"{model_name}.onnx")
    if not os.path.exists(onnx_path):
        # Ensure the model is in eval mode.
        model.eval()
        try:
            abs_onnx = os.path.abspath(onnx_path)
            print(f"Exporting {model_name} to {abs_onnx}...")
            torch.onnx.export(
                model, dummy_input, abs_onnx,
                opset_version=18, do_constant_folding=True,
                input_names=["input"], output_names=["output"]
            )
            print(f"✅ Export succeeded for {model_name}")
            return onnx_path
        except Exception as e:
            print(f"❌ Export failed for {model_name}: {e}")
            return None
    return onnx_path

def convert_and_measure(onnx_path: str, model_name: str):
    mlmodel_dir = os.path.join(MLMODEL_DIR, f"{Path(onnx_path).stem}.mlmodelc")
    if not os.path.exists(mlmodel_dir):
        try:
            # Convert without compute_unit flag; coremmltools defaults to best available backend.
            converted = ct.convert(onnx_path, convert_to="mlprogram", source="pytorch")
            os.makedirs(mlmodel_dir, exist_ok=True)
            converted.save(mlmodel_dir)
            print(f"✅ CoreML conversion complete: {mlmodel_dir}")
        except Exception as e:
            # If source not inferred correctly, try providing it explicitly.
            try:
                converted = ct.convert(onnx_path, convert_to="mlprogram", source="pytorch")
            except Exception as e2:
                print(f"❌ Conversion failed for {model_name}: {e2}")
                return None

            os.makedirs(mlmodel_dir, exist_ok=True)
            converted.save(mlmodel_dir)
            print(f"✅ CoreML conversion complete (with source=pytorch): {mlmodel_dir}")

    # Load model and get ready to predict.
    try:
        model = ct.models.MLModel.load(mlmodel_dir)
    except Exception as e:
        print(f"❌ Failed to load CoreML model from {mlmodel_dir}: {e}")
        return None

    # Determine dummy input based on model name.
    if model_name == "LightweightGCN":
        dummy = {"input": torch.randn(1, 768).numpy()}
    elif model_name == "U-Net":
        dummy = {"input": torch.randn(1, 3, 256, 256).numpy()}
    elif model_name == "CeramicCNN":
        dummy = {"input": torch.randn(1, 3, 28, 28).numpy()}
    else:
        print("Unknown model name for dummy input")
        return None

    # Warmup.
    try:
        model.predict(dummy)
    except Exception as e:
        print(f"⚠️ Predict failed with initial dummy; trying alternative.")
        if model_name == "LightweightGCN":
            dummy = {"input": np.random.randn(1, 768).astype(np.float32)}
        elif model_name == "U-Net":
            dummy = {"input": np.random.randn(1, 3, 256, 256).astype(np.float32)}
        elif model_name == "CeramicCNN":
            dummy = {"input": np.random.randn(1, 3, 28, 28).astype(np.float32)}
        model.predict(dummy)

    # Timing loop.
    start = time.perf_counter()
    for _ in range(10):
        try:
            model.predict(dummy)
        except Exception as e:
            print(f"❌ Runtime error during timing loop: {e}")
            return None

    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 10.0

    # Model size in MB.
    model_size_bytes = sum(os.path.getsize(p) for p in Path(mlmodel_dir).rglob("*") if p.is_file())
    model_size_mb = model_size_bytes / (1024 * 1024)

    print(f"✅ Inference latency: {elapsed_ms:.3f} ms")
    print(f"   Model size: {model_size_mb:.3f} MB")

    return elapsed_ms, model_size_mb

def main():
    # Prepare model instances.
    models = [
        ("LightweightGCN", GCN(), torch.randn(1, 768)),
        ("U-Net", SimpleUNet(), torch.randn(1, 3, 256, 256)),
        ("CeramicCNN", CeramicCNN(), torch.randn(1, 3, 28, 28)),
    ]

    # Export each model to ONNX.
    onnx_paths = []
    for name, model, dummy_input in models:
        onnx_path = export_onnx(model, dummy_input, name)
        if onnx_path:
            onnx_paths.append(onnx_path)

    # Convert & measure each exported ONNX file.
    results = []
    for onnx_path in onnx_paths:
        lat, size = convert_and_measure(onnx_path, Path(onnx_path).stem)
        if lat is not None:
            results.append((Path(onnx_path).stem, onnx_path, lat, size))

    # Write summary markdown.
    md_lines = [
        "# CoreML Conversion & Inference Results – M3 Max\n",
        "| Model | ONNX Path | MLModelC Dir | Latency (ms) | Size (MB) |\n",
        "|-------|-----------|--------------|--------------|-------------|"
    ]
    for name, onnx_path, lat, size in results:
        mlmodel_dir = os.path.join(MLMODEL_DIR, f"{name}.mlmodelc")
        md_lines.append(f"| {name} | {onnx_path} | {mlmodel_dir} | {lat:.3f} | {size:.3f} |")

    summary_text = "\n".join(md_lines)
    summary_path = os.path.join(ONNX_DIR, "SUMMARY_COREML_M3_MAX.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"\n✅ Summary written to {summary_path}")

if __name__ == "__main__":
    main()
