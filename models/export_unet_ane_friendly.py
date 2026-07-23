#!/usr/bin/env python3
"""Re-export U-Net with ANE-friendly upsampling (Upsample+Conv instead of ConvTranspose)
and benchmark on M3 Max ANE via ORT 1.18.1 CoreML EP.

Root-cause fix: ORT CoreML EP does not run ConvTranspose on ANE, forcing a CPU partition
boundary and slowing the model. Upsample(scale=2)+Conv2d is ANE-supported and functionally
equivalent for a 2x upsample.
"""
import os, sys, time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import torch
import torch.nn as nn
import numpy as np

BASE = Path("/Users/craig/workspace/projects/ANE/models")
ONNX_DIR = BASE / "onnx_exports"

class UNetANE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.relu2 = nn.ReLU()
        # ANE-friendly upsampling: nearest 2x + conv (replaces ConvTranspose2d)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.upconv = nn.Conv2d(128, 64, 3, padding=1)
        self.uprelu = nn.ReLU()
        self.out = nn.Conv2d(64, 10, 3, padding=1)

    def forward(self, x):
        c1 = self.relu1(self.conv1(x))
        p1 = self.pool1(c1)
        d1 = self.relu2(self.conv2(p1))
        u1 = self.up(d1)            # 2x nearest upsample (ANE ok)
        u1 = self.uprelu(self.upconv(u1))
        return self.out(u1)

def export():
    model = UNetANE().eval()
    dummy = torch.randn(1, 3, 256, 256)
    out = ONNX_DIR / "U-Net-ANE.onnx"
    torch.onnx.export(
        model, dummy, str(out),
        opset_version=18, do_constant_folding=True,
        input_names=["input"], output_names=["output"],
    )
    print(f"[export] {out}")
    # report op histogram
    import onnx
    m = onnx.load(str(out))
    from collections import Counter
    print("  ops:", dict(Counter(n.op_type for n in m.graph.node)))
    return str(out)

def bench(onnx_path):
    import onnxruntime as ort
    s = ort.InferenceSession(onnx_path, providers=[("CoreMLExecutionProvider", {})])
    used = s.get_providers()
    d = {"input": np.random.randn(1, 3, 256, 256).astype(np.float32)}
    for _ in range(5):
        s.run(None, d)
    t = time.perf_counter()
    for _ in range(100):
        s.run(None, d)
    ms = (time.perf_counter() - t) * 1000 / 100
    # CPU baseline for same model
    s2 = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for _ in range(5):
        s2.run(None, d)
    t2 = time.perf_counter()
    for _ in range(100):
        s2.run(None, d)
    ms_cpu = (time.perf_counter() - t2) * 1000 / 100
    sz = os.path.getsize(onnx_path) / 1e6
    print(f"[bench] {Path(onnx_path).name}")
    print(f"  ANE (CoreML EP): {ms:.4f} ms   providers={used}")
    print(f"  CPU baseline:    {ms_cpu:.4f} ms")
    print(f"  ONNX size:       {sz:.3f} MB")
    return ms, ms_cpu, sz

if __name__ == "__main__":
    p = export()
    bench(p)
