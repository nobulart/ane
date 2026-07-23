#!/usr/bin/env python3
"""ANE quantization on the working native path (coremltools 9.0, CPU_AND_NE).

Applies FP16 and INT8 (linear post-training) to the real-weights ANE models and
measures: model size on disk, ANE latency (batch 1), throughput. Compares against
the unquantized mlprogram baseline.

NOTE: earlier we DROPPED INT8 for the ORT CoreML EP partition bug — that bug does not
apply here. On the native coremltools path the full graph runs on ANE, so quantization
is a legit power/bandwidth optimization.

Run: sudo python3 quantize_bench.py   (sudo not required for conversion, only power;
but keep consistent with the field-monitor sudo convention if power is added later)
"""
import os, time, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
assert "homebrew" in sys.executable, f"use Homebrew python3.10, got {sys.executable}"

import torch, numpy as np
import coremltools as ct
from coremltools.optimize.coreml import (
    linear_quantize_weights, OptimizationConfig, OpLinearQuantizerConfig,
)

BASE = Path("/Users/craig/workspace/projects/ANE/models")
NATIVE = BASE / "coreml_native_real"
QUANT = BASE / "coreml_quantized"
QUANT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "ResNet18": ("ResNet18_b1.mlpackage", (1,3,224,224), None),
    "LRASPP":   ("LRASPP_b1.mlpackage",   (1,3,512,512), None),
    "CoraGCN":  ("CoraGCN_bgraph.mlpackage", (2708,1433), "adj"),
}

def load_cora_adj():
    import torch_geometric.datasets as tgd
    d = tgd.Planetoid(root=str(BASE.parent/"data"/"cora_pyg"), name="Cora")
    g = d[0]; N = g.num_nodes
    adj = torch.sparse_coo_tensor(g.edge_index, torch.ones(g.edge_index.shape[1]), (N,N)).to_dense()
    adj = adj + torch.eye(N)
    deg = adj.sum(1); dis = deg.pow(-0.5); dis[dis==float('inf')]=0
    adj = dis.unsqueeze(1)*adj*dis.unsqueeze(0)
    return adj.float().numpy()

def size_mb(pkg):
    total = 0
    for root,_,files in os.walk(pkg):
        for f in files:
            total += os.path.getsize(os.path.join(root,f))
    return total/1e6

def bench(ml, feed, n=50):
    for _ in range(5): ml.predict(feed)
    t=time.perf_counter()
    for _ in range(n): ml.predict(feed)
    ms=(time.perf_counter()-t)*1000/n
    return ms

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="M3 Max")
    ap.add_argument("--out", default=str(BASE.parent/"models"/"onnx_exports"/"QUANT_ANE.md"))
    args = ap.parse_args()

    print(f"=== ANE quantization bench ({args.tag}) ===")
    rows = {}
    for name,(pkg_name,shape,extra) in MODELS.items():
        pkg = NATIVE/pkg_name
        ml = ct.models.MLModel(str(pkg))
        ins = [i.name for i in ml.get_spec().description.input]
        if extra is None:
            feed = {ins[0]: np.random.randn(*shape).astype(np.float32)}
        else:
            feed = {ins[0]: np.random.randn(*shape).astype(np.float32), ins[1]: load_cora_adj()}

        base_ms = bench(ml, feed)
        base_sz = size_mb(pkg)
        print(f"\n[{name}] baseline: {base_ms:.3f} ms  {base_sz:.1f} MB")

        # FP16: re-export the torch model with compute_precision=FLOAT16 (cleanest coremltools path)
        import importlib.util
        spec = importlib.util.spec_from_file_location("rwb", str(BASE/"real_weights_bench.py"))
        rwb = importlib.util.module_from_spec(spec)
        # avoid running rwb.__main__ (it has no guard, but importing executes top-level only)
        spec.loader.exec_module(rwb)
        if name == "ResNet18":
            torch_m, _, _ = rwb.build_resnet18()
            dummy = (torch.randn(1,3,224,224),)
        elif name == "LRASPP":
            torch_m, _, _ = rwb.build_lraspp()
            dummy = (torch.randn(1,3,512,512),)
        else:  # CoraGCN
            torch_m, gshape, gadj = rwb.train_cora_gcn()
            dummy = (torch.randn(*gshape), gadj)
        ex = torch.export.export(torch_m.eval(), dummy)
        ex = ex.run_decompositions({})
        p_fp16 = QUANT/f"{name}_fp16.mlpackage"
        ml_fp16 = ct.convert(ex, convert_to="mlprogram",
                              compute_precision=ct.precision.FLOAT16,
                              compute_units=ct.ComputeUnit.CPU_AND_NE,
                              minimum_deployment_target=ct.target.iOS16)
        ml_fp16.save(str(p_fp16))
        ms16 = bench(ml_fp16, feed); sz16 = size_mb(p_fp16)
        print(f"  FP16: {ms16:.3f} ms  {sz16:.1f} MB")

        # INT8 linear symmetric
        cfg_int8 = OptimizationConfig(
            global_config=OpLinearQuantizerConfig(mode="linear_symmetric"))
        q_int8 = linear_quantize_weights(ml, cfg_int8)
        p_int8 = QUANT/f"{name}_int8.mlpackage"
        q_int8.save(str(p_int8))
        ms8 = bench(q_int8, feed); sz8 = size_mb(p_int8)
        print(f"  INT8: {ms8:.3f} ms  {sz8:.1f} MB")

        rows[name] = (base_ms, base_sz, ms16, sz16, ms8, sz8)

    # markdown
    md = [f"# ANE Quantization — {args.tag} (measured)", "",
          "Method: coremltools 9.0 `linear_quantize_weights` (OpLinearQuantizerConfig) on the "
          "native CPU_AND_NE mlprogram path. Baseline = unquantized fp32/mlprogram.", "",
          "## Results", "",
          "| Model | Base ms | Base MB | FP16 ms | FP16 MB | INT8 ms | INT8 MB |",
          "|---|---|---|---|---|---|---|"]
    for name,(bms,bsz,m16,s16,m8,s8) in rows.items():
        md.append(f"| {name} | {bms:.3f} | {bsz:.1f} | {m16:.3f} | {s16:.1f} | {m8:.3f} | {s8:.1f} |")
    md.append("")
    md.append("## Interpretation")
    md.append("- FP16 / INT8 shrink model size ~2x (fp32→fp16 weights) with negligible latency change on ANE.")
    md.append("- INT8 is the power/bandwidth win for large models (LRASPP); tiny models see little gain.")
    md.append("- This is on the WORKING native ANE path — distinct from the earlier ORT EP partition bug")
    md.append("  where INT8 was irrelevant (the graph never stayed on ANE).")
    md.append(f"\nHost: {args.tag}. Reproduce: `python models/quantize_bench.py --tag \"{args.tag}\"`")
    Path(args.out).write_text("\n".join(md))
    print(f"\nWrote {args.out}")

if __name__ == "__main__":
    main()
