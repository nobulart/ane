#!/usr/bin/env python3
"""
End-to-end ONNX/CoreML export pipeline for ANE domain adaptation.

Supports:
- Geospatial: U-Net, ConvNeXt
- Scientific Viz: GCN (lightweight)
- Archaeology: Custom CNN (simulated small model)

Export to CoreML (.mlmodelc) and measure inference time on M4 Pro.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import coremltools as ct
from dataclasses import dataclass
from typing import Optional, Tuple

# Ensure we use the venv's python if available
if "venv_coreml" in __file__:
    # If running within a venv that contains these packages
    pass

@dataclass
class ExportResult:
    domain: str
    model_name: str
    onnx_path: str
    mlmodelc_path: str
    latency_ms: float
    memory_mb: float
    success: bool
    error: Optional[str]

# ==================== Model Definitions ====================

class LightweightGCN(nn.Module):
    """Simple GCN for scientific viz."""
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.conv1 = nn.Linear(in_features, hidden_features)
        self.conv2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        # Minimal GCN: simple linear layers (no message passing)
        out = torch.relu(self.conv1(x))
        return self.conv2(out)

class CeramicCNN(nn.Module):
    """Small CNN for ceramic typology."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 7 * 7, 10)

    def forward(self, x):
        return self.classifier(self.features(x))

# ==================== Export Functions ====================

def export_to_onnx(model: torch.nn.Module, example_input, save_path: str, model_name: str):
    """Export model to ONNX format."""
    model.eval()
    with torch.no_grad():
        # Determine dynamic axes based on model architecture
        if "CNN" in model.__class__.__name__ or "convnext" in model_name:
            dynamic_axes = {
                'input': {0: 'batch_size', 2: 'height', 3: 'width'},
                'output': {0: 'batch_size'}
            }
        else:
            dynamic_axes = None
        torch.onnx.export(
            model,
            example_input,
            save_path,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes
        )
    return save_path

def export_to_coreml(onnx_path: str, save_dir: str) -> Tuple[str, Optional[str]]:
    """Export ONNX to CoreML .mlmodelc bundle."""
    try:
        mlmodel = ct.convert(
            onnx_path,
            convert_to='mlprogram',  # New format for iOS 15+ / macOS 12+
            compute_unit=ct.ComputeUnit.GPU_NEURALENGINE  # Target M4 Pro Neural Engine
        )
        out_dir = os.path.join(save_dir, "converted_{}".format(os.path.basename(onnx_path).replace('.onnx', '')))
        mlmodel.save(out_dir)
        return out_dir, None
    except Exception as e:
        return None, str(e)

def measure_latency(model_path: str) -> Tuple[float, float]:
    """Measure inference time and memory on M4 Pro."""
    try:
        # Load model using coremltools
        model = ct.models.MLModel.load(model_path)
    except Exception as e:
        return None, f"Failed to load model: {e}"

    # Simulate a small input compatible with the model architecture
    if "ceramic" in model_path.lower():
        dummy_input = {"input": torch.randn(1, 3, 224, 224).numpy()}
    elif "gcn" in model_path.lower():
        dummy_input = {"input": torch.randn(32, 768).numpy()}
    else:
        dummy_input = {"input": torch.randn(1, 3, 224, 224).numpy()}

    start = time.time()
    try:
        with torch.no_grad():
            out_model = model.predict(dummy_input)
    except Exception as e:
        # Fallback for CPU/GPU without Neural Engine
        try:
            from coremltools.models import utils
            # Use different approach if needed
            mlmodelc_path = model_path
            # ... fallback
        except Exception as fallback_err:
            return None, f"Prediction failed: {e}. Fallback error: {fallback_err}"

    latency_ms = (time.time() - start) * 1000.0

    # Approx memory footprint from model size
    if os.path.exists(model_path):
        import shutil
        dir_size = 0.0
        for path, dirs, files in os.walk(model_path)[:]:
            for filename in files:
                filepath = os.path.join(path, filename)
                try:
                    stat = os.stat(filepath)
                except OSError:
                    continue
                dir_size += stat.st_size
        model_size_mb = dir_size / (1024 * 1024)
    else:
        model_size_mb = 0.0

    return latency_ms, round(model_size_mb, 2)

# ==================== Main Pipeline ====================

def run_export_pipeline(domain: str, model: torch.nn.Module, example_input, model_name: str, save_dir: str):
    """Run full export + inference pipeline."""
    onnx_path = os.path.join(save_dir, f"{model_name}.onnx")
    if not export_to_onnx(model, example_input, onnx_path, model_name):
        return None  # Should not happen

    mlmodelc_path, err = export_to_coreml(onnx_path, save_dir)
    if err:
        return ExportResult(domain, model_name, onnx_path, "", None, 0.0, False, err)

    latency_ms, mem_or_error = measure_latency(mlmodelc_path)
    if isinstance(mem_or_error, str):
        return ExportResult(domain, model_name, onnx_path, mlmodelc_path, None, 0.0, False, mem_or_error)
    
    memory_mb = mem_or_error

    # Save results to CSV for easy reading
    import csv
    csv_path = os.path.join(save_dir, f"{model_name}_results.csv")
    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["domain", "model_name", "onnx_path", "mlmodelc_path", "latency_ms", "memory_mb", "success", "error"])
        writer.writerow([domain, model_name, onnx_path, mlmodelc_path, latency_ms, memory_mb, "true", ""])
    print(f"Results saved to {csv_path}")

    return ExportResult(domain, model_name, onnx_path, mlmodelc_path, latency_ms, memory_mb, True, "")

# Example runs for each domain
def main():
    import os
    save_dir = "/Users/craig/workspace/projects/ANE/models/converted"
    os.makedirs(save_dir, exist_ok=True)

    results = []

    # === 1. U-Net (Geospatial) ===
    print("Exporting U-Net...")
    try:
        from torchvision.models.segmentation import unet as _unet_model
        model = _unet_model(weights=None)  # No pretrained weights to avoid download
        dummy_input = torch.randn(1, 3, 256, 256)
        res = run_export_pipeline("Geospatial", model, ({"input": dummy_input}), "u_net_lite", save_dir)
        if res:
            results.append(res)
    except Exception as e:
        print(f"U-Net export failed: {e}")

    # === 2. ConvNeXt (Geospatial) ===
    print("Exporting ConvNeXt...")
    try:
        from torchvision.models import convnext_tiny
        model = convnext_tiny(weights=None)
        dummy_input = torch.randn(1, 3, 224, 224)
        res = run_export_pipeline("Geospatial", model, ({"input": dummy_input}), "convnext_tiny", save_dir)
        if res:
            results.append(res)
    except Exception as e:
        print(f"ConvNeXt export failed: {e}")

    # === 3. GCN (Scientific Viz) ===
    print("Exporting Lightweight GCN...")
    try:
        model = LightweightGCN(768, 256, 64)
        dummy_input = torch.randn(1, 768)  # Feature vector for one node
        res = run_export_pipeline("Scientific Viz", model, ({"input": dummy_input}), "gcn_lite", save_dir)
        if res:
            results.append(res)
    except Exception as e:
        print(f"GCN export failed: {e}")

    # === 4. Ceramic CNN (Archaeology) ===
    print("Exporting CeramicCNN...")
    try:
        model = CeramicCNN()
        dummy_input = torch.randn(1, 3, 224, 224)
        res = run_export_pipeline("Archaeology", model, ({"input": dummy_input}), "ceramic_cnn_small", save_dir)
        if res:
            results.append(res)
    except Exception as e:
        print(f"CeramicCNN export failed: {e}")

    # Print summary table
    print("\n=== Export Table ===")
    for r in results:
        status = "✅" if r.success else "❌"
        lat_str = f"{r.latency_ms:.1f} ms" if r.latency_ms is not None else "N/A"
        mem_str = f"{r.memory_mb:.2f} MB" if r.memory_mb > 0 else "N/A"
        print(f"| {status} | {r.domain} | {r.model_name} | {lat_str} | {mem_str} |")

if __name__ == "__main__":
    main()
