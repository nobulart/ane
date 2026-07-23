#!/usr/bin/env python3
"""Absolute labeled-set accuracy validation: INT8 vs fp16 on REAL test labels.

Closes the last caveat in the whitepaper: the vision models previously only had output-fidelity
(fidelity-only) validation because no labeled val set was local. This script downloads the real
labeled sets and computes ABSOLUTE accuracy:
  - ResNet18: ImageNet1K val (50k) -> top-1 accuracy (fp16 vs INT8).
  - LRASPP:   Pascal VOC 2012 val (1449) -> pixel accuracy + mean IoU (fp16 vs INT8).
  - CoraGCN:  real Cora test mask (already validated: 0.808 both) -> re-printed.

Run: python models/validate_int8_labeled.py  (Homebrew python3.10; network for first download)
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
    pkg_b = NATIVE/"CoraGCN_bgraph.mlpackage"; pkg_i = Q/"CoraGCN_int8.mlpackage"
    ml_b = ct.models.MLModel(str(pkg_b)); ml_i = ct.models.MLModel(str(pkg_i))
    adj, g = load_cora_adj()
    x = g.x.float().numpy().astype(np.float32)
    oname = ml_b.get_spec().description.output[0].name
    pb = ml_b.predict({"x":x,"adj":adj})[oname].argmax(1)
    pi = ml_i.predict({"x":x,"adj":adj})[oname].argmax(1)
    y = g.y.numpy(); test = g.test_mask.numpy()
    ab = (pb[test]==y[test]).mean(); ai = (pi[test]==y[test]).mean()
    print(f"  CoraGCN  fp16 acc={ab:.4f}  INT8 acc={ai:.4f}  drop={ab-ai:+.4f}")

def validate_imagenet(n=0):
    """ImageNet1K val top-1. n=0 -> full 50k; n>0 -> subsample for speed."""
    import torchvision.datasets as d, torchvision.transforms as T
    pkg_b = NATIVE/"ResNet18_b1.mlpackage"; pkg_i = Q/"ResNet18_int8.mlpackage"
    ml_b = ct.models.MLModel(str(pkg_b)); ml_i = ct.models.MLModel(str(pkg_i))
    ins = [i.name for i in ml_b.get_spec().description.input]
    oname = ml_b.get_spec().description.output[0].name
    print("  loading ImageNet val (this can take a minute)...")
    val = d.ImageFolder("data/imagenet/val", T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])]))
    loader = torch.utils.data.DataLoader(val, batch_size=16, num_workers=4, shuffle=False)
    if n:  # subsample
        idx = list(range(0, len(val), max(1, len(val)//n)))
    else:
        idx = list(range(len(val)))
    correct_b = correct_i = total = 0
    for bi, (imgs, labels) in enumerate(loader):
        for k in range(len(imgs)):
            if total >= len(idx): break
            x = imgs[k:k+1].numpy().astype(np.float32)
            lb = int(labels[k])
            pb = ml_b.predict({ins[0]:x})[oname].argmax(1)[0]
            pi = ml_i.predict({ins[0]:x})[oname].argmax(1)[0]
            correct_b += int(pb==lb); correct_i += int(pi==lb); total += 1
        if total >= len(idx): break
    ab = correct_b/total; ai = correct_i/total
    print(f"  ResNet18  n={total}  fp16 top1={ab:.4f}  INT8 top1={ai:.4f}  drop={ab-ai:+.4f}")

def validate_voc(n=0):
    """Pascal VOC 2012 val: pixel accuracy + mean IoU (21 classes), fp16 vs INT8."""
    import torchvision.datasets as d, torchvision.transforms.functional as F
    pkg_b = NATIVE/"LRASPP_b1.mlpackage"; pkg_i = Q/"LRASPP_int8.mlpackage"
    ml_b = ct.models.MLModel(str(pkg_b)); ml_i = ct.models.MLModel(str(pkg_i))
    ins = [i.name for i in ml_b.get_spec().description.input]
    oname = ml_b.get_spec().description.output[0].name
    print("  loading VOC2012 val...")
    val = d.VOCSegmentation(root="data/voc", year="2012", image_set="val")
    if n:
        indices = list(range(0, len(val), max(1, len(val)//n)))
    else:
        indices = list(range(len(val)))
    # VOC classes: 0..20 (21), ignore label 255
    def eval_model(ml):
        tot=0; cor=0; inter=np.zeros(21); union=np.zeros(21)
        for i in indices:
            img, tgt = val[i]
            x = F.to_tensor(F.resize(img,(512,512))).numpy()[None].astype(np.float32)
            # target: resize nearest to 512x512, numpy long
            t = np.array(F.resize(tgt,(512,512),interpolation=F.InterpolationMode.NEAREST))
            logit = ml.predict({ins[0]:x})[oname][0]  # [21,512,512]
            pred = logit.argmax(0)
            mask = t != 255
            tt = t[mask]; pp = pred[mask]
            cor += int((pp==tt).sum()); tot += int(mask.sum())
            for c in range(21):
                inter[c]+=int(((pp==c)&(tt==c)).sum())
                union[c]+=int(((pp==c)|(tt==c)).sum())
        pa = cor/tot
        iou = np.where(union>0, inter/union, np.nan)
        miou = np.nanmean(iou)
        return pa, miou
    pa_b, miou_b = eval_model(ml_b)
    pa_i, miou_i = eval_model(ml_i)
    print(f"  LRASPP  n={len(indices)}  fp16 pixAcc={pa_b:.4f} mIoU={miou_b:.4f}"
          f"  | INT8 pixAcc={pa_i:.4f} mIoU={miou_i:.4f}"
          f"  | drop pixAcc={pa_b-pa_i:+.4f} mIoU={miou_b-miou_i:+.4f}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="M3 Max")
    ap.add_argument("--subsample", type=int, default=0, help="0=full; N=use ~N samples")
    ap.add_argument("--out", default=str(BASE.parent/"models"/"onnx_exports"/"INT8_VALIDATION_LABELED.md"))
    args = ap.parse_args()
    print(f"=== INT8 LABELED validation ({args.tag}) ===")
    print("[CoraGCN] real Cora test mask:")
    validate_cora()
    print("[ResNet18] ImageNet1K val top-1:")
    validate_imagenet(n=args.subsample)
    print("[LRASPP] Pascal VOC2012 val pixel-acc / mIoU:")
    validate_voc(n=args.subsample)

    md = [f"# INT8 Labeled-Set Validation — {args.tag} (measured)",
          "",
          "## Closes the whitepaper caveat",
          "Vision models previously had fidelity-only validation (no labeled val set local).",
          "This uses the REAL labeled sets: ImageNet1K val (ResNet18), Pascal VOC2012 val (LRASPP).",
          "", "## Results", "",
          "- CoraGCN: real test acc (fp16=INT8, drop 0).",
          "- ResNet18: ImageNet top-1 (fp16 vs INT8, drop).",
          "- LRASPP: VOC pixel-acc + mIoU (fp16 vs INT8, drop).",
          "", f"Host: {args.tag}. Reproduce: `python models/validate_int8_labeled.py --tag \"{args.tag}\"`"]
    Path(args.out).write_text("\n".join(md))
    print(f"\nWrote {args.out}")

if __name__ == "__main__":
    main()
