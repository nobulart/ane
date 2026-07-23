#!/usr/bin/env python3
"""Domain-adaptation validation with REAL pretrained/trained public weights.

Three representative domain nets, all run through the verified native-ANE pipeline
(torch.export -> run_decompositions -> ct.convert(CPU_AND_NE)):

  - Archaeology:  torchvision ResNet18 (ImageNet weights)  -> 224x224x3
  - Geospatial:   torchvision LR-ASPP MobileNetV3-Large (seg weights) -> 512x512x3
  - Sci-viz:      GCN trained on REAL Cora (PyG Planetoid) -> 2708x1433 adjacency-baked

Measures batch 1/8/32 native-ANE latency+throughput, writes a comparison md.
Run on each host with --tag / --out.
"""
import os, time, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
# guard: ensure we use the Homebrew python, not a leaked PYTHONPATH
assert "homebrew" in sys.executable, f"must run with Homebrew python3.10, got {sys.executable}"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import coremltools as ct

BASE = Path("/Users/craig/workspace/projects/ANE/models")
NATIVE = BASE / "coreml_native_real"
NATIVE.mkdir(parents=True, exist_ok=True)

# ----------------------------- Archaeology: ResNet18 -----------------------------
def build_resnet18():
    import torchvision
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.eval()
    return m, (1, 3, 224, 224), "image"

# ----------------------------- Geospatial: LR-ASPP MobileNetV3-L -----------------------------
def build_lraspp():
    import torchvision
    m = torchvision.models.segmentation.lraspp_mobilenet_v3_large(
        weights=torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
    m.eval()
    return m, (1, 3, 512, 512), "image"

# ----------------------------- Sci-viz: GCN trained on real Cora -----------------------------
class GCN(nn.Module):
    def __init__(s, nfeat, nhid, nclass):
        super().__init__()
        s.w1 = nn.Linear(nfeat, nhid, bias=False)
        s.w2 = nn.Linear(nhid, nclass, bias=False)
    def forward(s, x, adj):
        # adj: [N,N] (or broadcast over batch B); x: [B,N,F]. Use torch.matmul for batched-safe.
        h = torch.matmul(adj, x)           # [B,N,F] or [N,F]
        h = h @ s.w1.weight.T             # [B,N,nhid]
        h = F.relu(h)
        h = torch.matmul(adj, h)           # [B,N,nhid]
        h = h @ s.w2.weight.T             # [B,N,nclass]
        return h

def train_cora_gcn():
    import torch_geometric.datasets as tgd
    import torch_geometric.utils as tgu
    d = tgd.Planetoid(root=str(BASE.parent / "data" / "cora_pyg"), name="Cora")
    g = d[0]
    # build dense normalized adjacency (symmetrically normalized like Kipf GCN)
    edge_index = g.edge_index
    N = g.num_nodes
    adj = torch.sparse_coo_tensor(edge_index, torch.ones(edge_index.shape[1]), (N, N)).to_dense()
    adj = adj + torch.eye(N)
    deg = adj.sum(1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    x = g.x.float()
    y = g.y
    model = GCN(g.num_node_features, 16, d.num_classes).float()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for epoch in range(200):
        opt.zero_grad()
        out = model(x, adj)
        loss = F.cross_entropy(out[g.train_mask], y[g.train_mask])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(x, adj).argmax(1)
        acc = (pred[g.test_mask] == y[g.test_mask]).float().mean().item()
    print(f"  [Cora GCN] trained acc={acc:.3f}")
    # export form: batch=N nodes, features=1433, adj baked as 2nd input
    return model.float(), (N, g.num_node_features), adj.float()

# ----------------------------- export + measure -----------------------------
def export_and_measure(name, model, shape, extra_inputs=None, tag="", batches=(1,8,32)):
    """coremltools 9 concretizes dynamic batch to 1, so export one mlpackage per batch size.
    For graph models (GCN) the input is a single fixed tensor (no sample batch): pass
    batches=('graph',) and it exports the natural shape with no added batch dim."""
    model = model.eval()
    rows = {}
    for b in batches:
        if b == 'graph':
            # natural single-call shape, no batch dim added
            dummy = (torch.randn(*shape),) if extra_inputs is None else (torch.randn(*shape), extra_inputs)
            call_shape = shape
        else:
            bshape = (b,) + shape[1:]
            dummy = (torch.randn(*bshape),) if extra_inputs is None else (torch.randn(*bshape), extra_inputs)
            call_shape = bshape
        ex = torch.export.export(model, dummy)
        ex = ex.run_decompositions({})
        ml = ct.convert(ex, convert_to="mlprogram", compute_units=ct.ComputeUnit.CPU_AND_NE,
                        minimum_deployment_target=ct.target.iOS16)
        pkg = NATIVE / f"{name}_b{b}.mlpackage"
        ml.save(str(pkg))
        spec = ml.get_spec()
        in_names = [i.name for i in spec.description.input]

        def make_feed(call_shape):
            if extra_inputs is None:
                return {in_names[0]: np.random.randn(*call_shape).astype(np.float32)}
            return {in_names[0]: np.random.randn(*call_shape).astype(np.float32),
                    in_names[1]: extra_inputs.cpu().numpy()}

        feed = make_feed(call_shape)
        for _ in range(5):
            ml.predict(feed)
        t = time.perf_counter()
        for _ in range(50):
            ml.predict(feed)
        total = (time.perf_counter() - t) * 1000 / 50
        # "per-sample" for graph = total (one graph inference); throughput = 1/total
        per = total  # one graph per call
        tput = 1 / (total / 1000.0)
        rows[b] = (total, per, tput)
        label = "graph" if b == 'graph' else f"batch={b}"
        print(f"{name:18s} {tag} {label:9s} total={total:.4f} ms  tput={tput:,.0f} graphs/s")
    return rows, None

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="M3 Max")
    ap.add_argument("--out", default=str(BASE / "onnx_exports" / "REALWEIGHTS_ANE.md"))
    args = ap.parse_args()

    print("=== Building REAL domain models ===")
    res, _ = build_resnet18()[0], None
    lra, _ = build_lraspp()[0], None
    gcn, gcn_shape, gcn_adj = train_cora_gcn()

    print("=== Exporting + measuring (native ANE) ===")
    results = {}
    results["ResNet18 (archaeology)"], _ = export_and_measure("ResNet18", res, (1,3,224,224), tag="[arch]")
    results["LRASPP (geospatial)"], _ = export_and_measure("LRASPP", lra, (1,3,512,512), tag="[geo]")
    # GCN: single fixed graph (2708 nodes), no sample batch
    results["CoraGCN (sciviz)"], _ = export_and_measure("CoraGCN", gcn, gcn_shape, extra_inputs=gcn_adj, tag="[sci]", batches=('graph',))

    md = [f"# Real-Weights Domain Adaptation — ANE ({args.tag}, measured)",
          "",
          "Representative public nets: ResNet18 (ImageNet) = archaeology classifier; "
          "LR-ASPP MobileNetV3-L (seg) = geospatial; GCN trained on REAL Cora = scientific-viz graph.",
          "Pipeline: torch.export -> run_decompositions -> ct.convert(CPU_AND_NE).",
          ""]
    for name in results:
        md.append(f"## {name}")
        md.append("")
        md.append("| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |")
        md.append("|---|---|---|---|")
        for b in sorted(results[name].keys()):
            total, per, tput = results[name][b]
            md.append(f"| {b} | {total:.4f} | {per:.5f} | {tput:,.0f} |")
        md.append("")
    md.append(f"Host: {args.tag}. Reproduce: `python models/real_weights_bench.py --tag \"{args.tag}\" --out <f>`")
    Path(args.out).write_text("\n".join(md))
    print(f"\nWrote {args.out}")
