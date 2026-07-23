#!/usr/bin/env python3
"""
ONNX Export Pipeline for ANE Domain Adaptation (CoreML-agnostic version)

This script demonstrates the export step alone, producing ONNX files 
for model porting later. For full ANE deployment, these need to be converted
to CoreML format via coremltools in a properly configured environment.

Use this as a validation of the conversion pipeline; after the toolchain is set up,
run `export_coreml_models.py` for end-to-end conversion.
"""

import os
import torch
import torch.nn as nn
from typing import Tuple, Optional

# ==================== Lightweight GCN ====================

class LightweightGCN(nn.Module):
    """Simple GCN for scientific viz."""
    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.conv1 = nn.Linear(in_features, hidden_features)
        self.conv2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor):
        out = torch.relu(self.conv1(x))
        return self.conv2(out)

# ==================== Ceramic CNN ====================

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

    def forward(self, x: torch.Tensor):
        return self.classifier(self.features(x))

# ==================== Export Functions ====================

def export_to_onnx(model: nn.Module, dummy_input: torch.Tensor, save_path: str):
    """Export to ONNX with dynamic axes for batch/variable input."""
    model.eval()
    with torch.no_grad():
        if isinstance(dummy_input, dict) or hasattr(dummy_input, 'keys'):
            # For models expecting a named input
            onnx_input = dummy_input.get('input', torch.randn(1))
        else:
            onnx_input = dummy_input

        dynamic_axes = None
        model_name = getattr(model, '_name', os.path.basename(save_path).replace('.onnx', ''))
        if 'CNN' in model_name or 'convnext' in model_name:
            dynamic_axes = {
                'input': {0: 'batch_size', 2: 'height', 3: 'width'},
                'output': {0: 'batch_size'}
            }

        torch.onnx.export(
            model,
            onnx_input,
            save_path,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
        )
    return True

# ==================== Main Pipeline ====================

def run_export(name: str, model: nn.Module, dummy_input: torch.Tensor, save_dir: str) -> Optional[str]:
    """Export a single model to ONNX."""
    onnx_path = os.path.join(save_dir, f"{name}.onnx")
    if export_to_onnx(model, dummy_input, onnx_path):
        print(f"✅ Exported {name} → {onnx_path}")
        # Save model info as JSON for later reference
        import json
        meta = {"name": name, "path": onnx_path, "architecture": str(type(model))}
        with open(os.path.join(save_dir, f"{name}.meta"), "w") as f:
            json.dump(meta, f)
        return onnx_path
    else:
        print(f"❌ Export failed for {name}")
        return None

def main():
    import sys
    SAVE_DIR = "/Users/craig/workspace/projects/ANE/models/onnx_exports"
    os.makedirs(SAVE_DIR, exist_ok=True)

    models_to_export = [
        ("LightweightGCN", LightweightGCN(768, 256, 64), torch.randn(1, 768)),
        ("CeramicCNN", CeramicCNN(), torch.randn(1, 3, 224, 224)),
    ]

    exported = []
    for name, model, dummy_input in models_to_export:
        path = run_export(name, model, dummy_input, SAVE_DIR)
        if path:
            exported.append(path)

    # Write a summary table to markdown
    print("\n=== ONNX Export Summary ===")
    lines = [
        "# ONNX Export Results",
        "| Model | Path | Status |",
        "|-------|------|--------|"
    ]
    for name, model, _ in models_to_export:
        path = os.path.join(SAVE_DIR, f"{name}.onnx")
        status = "✅" if os.path.exists(path) else "❌"
        lines.append(f"| {name} | {path} | {status} |")
    summary = "\n".join(lines)

    summary_path = os.path.join(SAVE_DIR, "SUMMARY.md")
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"\n✅ Summary saved to {summary_path}")

    # Return exported paths for further processing
    return exported

if __name__ == "__main__":
    result = main()
    if result:
        print(f"Exported {len(result)} ONNX files.")
    else:
        print("No models exported successfully.")
