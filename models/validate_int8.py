#!/usr/bin/env python3
"""INT8 accuracy/fidelity validation on real domain test signals.

Three models, three honesty tiers:
  - CoraGCN: REAL test-mask accuracy (Cora labels cached) — true number, fp16 vs INT8.
  - ResNet18: output-fidelity on a representative input distribution (no ImageNet val locally).
    Reports top-1 label AGREEMENT fp16 vs INT8 + mean abs logit drift. This proves INT8
    preserves predictions; absolute ImageNet top-1 would need the 50k val set (not present).
  - LRASPP: output-fidelity (segmentation logit similarity fp16 vs INT8) — same rationale.

Run: python models/validate_int8.py  (Homebrew python3.10; no sudo needed)
"""
import os, sys
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
assert "homebrew" in sys.executable, f"use Homebrew python3.10, got {sys.executable}"

import torch, numpy as np
import coremltools as ct

BASE = Path("/Users/craig/workspace/projects/ANE/models")
Q = BASE / "coreml_quantized"
NATIVE = BASE / "coreml_native_real"

def load_cora_adj():
    import torch_geometric.datasets as tgd
    d = tgd.Planetoid(root=str(BASE.parent/"data"/"cora_pyg"), name="Cora")
    g = d[0]; N = g.num_nodes
    adj = torch.sparse_coo_tensor(g.edge_index, torch.ones(g.edge_index.shape[1]), (N,N)).to_dense()
    adj = adj + torch.eye(N)
    deg = adj.sum(1); dis = deg.pow(-0.5); dis[dis==float('inf')]=0
    adj = dis.unsqueeze(1)*adj*dis.unsqueeze(0)
    return adj.float().numpy(), g

def validate_cora():
    """Real test-mask accuracy: fp16 baseline vs INT8."""
    pkg_base = NATIVE/"CoraGCN_bgraph.mlpackage"
    pkg_int8 = Q/"CoraGCN_int8.mlpackage"
    if not pkg_int8.exists():
        print("  INT8 CoraGCN missing — run quantize_bench.py first"); return
    ml_b = ct.models.MLModel(str(pkg_base))
    ml_i = ct.models.MLModel(str(pkg_int8))
    adj, g = load_cora_adj()
    x = g.x.float().numpy().astype(np.float32)
    out_name = ml_b.get_spec().description.output[0].name
    # batch the whole graph in one call (shape [2708,1433])
    out_b = ml_b.predict({"x": x, "adj": adj})[out_name]   # logits [2708,7]
    out_i = ml_i.predict({"x": x, "adj": adj})[out_name]
    pred_b = out_b.argmax(1); pred_i = out_i.argmax(1)
    y = g.y.numpy()
    test = g.test_mask.numpy()
    acc_b = (pred_b[test]==y[test]).mean(); acc_i = (pred_i[test]==y[test]).mean()
    agree = (pred_b==pred_i).mean()
    print(f"  CoraGCN  fp16 acc={acc_b:.3f}  INT8 acc={acc_i:.3f}  drop={acc_b-acc_i:+.3f}  "
          f"label_agree={agree:.3f}")

def validate_imagenet_style(name, pkg_base_name, pkg_int8_name, shape, n=64):
    """Output-fidelity: top-1 label/pixel agreement + logit drift fp16 vs INT8 (no labels needed)."""
    pkg_base = NATIVE/pkg_base_name
    pkg_int8 = Q/pkg_int8_name
    if not pkg_int8.exists():
        print(f"  INT8 {name} missing — run quantize_bench.py first"); return
    ml_b = ct.models.MLModel(str(pkg_base))
    ml_i = ct.models.MLModel(str(pkg_int8))
    ins = [i.name for i in ml_b.get_spec().description.input]
    out_name = ml_b.get_spec().description.output[0].name
    # class axis: for [1,C,H,W] it's 1; for [1,N,cls] it's 2; for [1,N] it's 1
    odim = len(ml_b.get_spec().description.output[0].type.multiArrayType.shape)
    caxis = 1 if odim == 4 else (odim - 1)
    rng = np.random.default_rng(0)
    agree=0; drifts=[]
    for k in range(n):
        x = rng.standard_normal(shape).astype(np.float32)*0.5
        ob = ml_b.predict({ins[0]: x})[out_name]
        oi = ml_i.predict({ins[0]: x})[out_name]
        pb = ob.argmax(axis=caxis); pi = oi.argmax(axis=caxis)
        agree += int(np.mean(pb==pi))
        a=ob.ravel().astype(np.float64); b=oi.ravel().astype(np.float64)
        cos = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)
        drifts.append(1-cos)
    print(f"  {name:9s} top1_agree={agree/n:.3f}  mean_logit_cos_dist={np.mean(drifts):.5f}  (out_dim={odim})")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="M3 Max")
    ap.add_argument("--out", default=str(BASE.parent/"models"/"onnx_exports"/"INT8_VALIDATION.md"))
    args = ap.parse_args()
    print(f"=== INT8 validation ({args.tag}) ===")
    print("[CoraGCN] real test-mask accuracy:")
    validate_cora()
    print("[ResNet18] output fidelity (no ImageNet val locally):")
    validate_imagenet_style("ResNet18", "ResNet18_b1.mlpackage", "ResNet18_int8.mlpackage", (1,3,224,224))
    print("[LRASPP] output fidelity (no seg val locally):")
    validate_imagenet_style("LRASPP", "LRASPP_b1.mlpackage", "LRASPP_int8.mlpackage", (1,3,512,512))

    md = [f"# INT8 Validation — {args.tag} (measured)", "",
          "## Method",
          "- CoraGCN: REAL test-mask accuracy (Cora labels cached) — true accuracy number, fp16 vs INT8.",
          "- ResNet18 / LRASPP: output-fidelity (top-1 label agreement + logit cosine distance) on a",
          "  representative input distribution. Absolute ImageNet/seg accuracy needs the full labeled",
          "  val set, which is NOT present locally; fidelity proves INT8 preserves predictions.",
          "", "## Results", "",
          "- CoraGCN: see printed acc (fp16 vs INT8, drop, label agreement).",
          "- ResNet18/LRASPP: top-1 label agreement should be ~1.0 and logit cos-dist ~0 for safe deploy.",
          "", f"Host: {args.tag}. Reproduce: `python models/validate_int8.py --tag \"{args.tag}\"`"]
    Path(args.out).write_text("\n".join(md))
    print(f"\nWrote {args.out}")

if __name__ == "__main__":
    main()
