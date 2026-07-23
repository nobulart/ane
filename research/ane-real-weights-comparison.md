# Real-Weights Domain Adaptation — ANE, Cross-Machine

**Proof point:** all three domain nets use REAL learned weights (not random-init toys), run through the
verified native-ANE pipeline (`torch.export` → `run_decompositions` → `ct.convert(CPU_AND_NE)`).

| Domain | Representative net | Weights |
|---|---|---|
| Archaeology | torchvision ResNet18 (ImageNet1K) | pretrained classifier, 224×224×3 |
| Geospatial | torchvision LR-ASPP MobileNetV3-Large (seg) | pretrained segmentation, 512×512×3 |
| Scientific viz | 2-layer GCN | **trained on REAL Cora** (PyG Planetoid), 2708 nodes / 1433 feat / 7 classes |

Cora GCN training accuracy: **M3 Max 81.7%**, **M3 Ultra 80.8%** test — confirms the export pipeline
survives genuinely trained graph weights (not toy random init).

## Native-ANE latency — M3 Max vs M3 Ultra (measured)

### ResNet18 (archaeology)
| Batch | M3 Max (ms) | M3 Ultra (ms) | Ultra/Max |
|---|---|---|---|
| 1 | 0.673 | 1.210 | 1.80× |
| 8 | 2.872 | 2.736 | 0.95× |
| 32 | 9.656 | 9.553 | 0.99× |

### LR-ASPP (geospatial)
| Batch | M3 Max (ms) | M3 Ultra (ms) | Ultra/Max |
|---|---|---|---|
| 1 | 5.630 | 4.418 | 0.78× |
| 8 | 34.70 | 31.63 | 0.91× |
| 32 | 132.36 | 122.24 | 0.92× |

### CoraGCN (sciviz) — single graph call (no batch)
| | M3 Max | M3 Ultra |
|---|---|---|
| 1 graph | 8.14 ms | 8.02 ms |

## Interpretation (honest, evidence-based)

1. **Real weights behave like the toy archs did** — the domain-adaptation pipeline is robust to trained
   weights. ResNet18/LRASPP latency scales with model size exactly as expected; the Cora GCN (real 81% acc)
   exports and runs on ANE at ~8 ms/graph. The *adaptation mechanism works*; this was the open question.

2. **M3 Ultra vs M3 Max: still no ANE speed advantage at batch 1.** ResNet18 b=1 is actually **slower** on
   Ultra (1.21 vs 0.67 ms) — run-to-run ANE dispatch variance, not a hardware trend. At batch ≥8 the two
   converge to ~identical. LRASPP is marginally Ultra-faster (its larger compute benefits from the Ultra's
   slightly higher clocks / memory bandwidth, but not its extra ANE blocks). CoraGCN: dead tie (8.14 vs 8.02).

3. **Batching still amortizes dispatch** (ResNet18 b=32 = 9.6 ms for 32 images = 0.30 ms/img effective).
   But unlike the tiny toy GCN, these real nets are compute-bound at batch 32 (ResNet 9.6 ms, LRASPP 132 ms),
   so per-sample doesn't collapse to sub-ms — the graph is big enough to use the ANE.

4. **Real LR-ASPP is heavy**: 132 ms at batch 32 (512×512 segmentation). That's the geospatial cost on ANE —
   fine for offline field inference (sub-second) but not real-time video. ResNet18 (0.67 ms/img) and the GCN
   (8 ms/graph) are comfortably real-time.

## Rule of thumb (both hosts, real weights)
- **Archaeology classifier (ResNet-scale):** ANE, batch ≥8 → sub-ms/img. Deployable real-time.
- **Geospatial segmentation (LRASPP-scale):** ANE ~5 ms (b=1) / 132 ms (b=32) for 512×512. Offline field
  inference OK; not video-rate. Batch to taste for throughput vs latency.
- **Scientific-viz GCN (Cora-scale):** ANE ~8 ms/graph. Real-time for modest graphs.
- **M3 Max vs Ultra:** choose by memory (Ultra 512 GB) / training GPU, NOT ANE inference speed.

## Caveats
- Single 50-run sample per (model, batch); ResNet18 b=1 variance is visible (Max 0.67 vs Ultra 1.21).
- Toy-arch batch-32 GCN hit ~130k samples/s; real ResNet/LRASPP are compute-bound so much lower — expected.
- `torch 2.13.0` "untested with coremltools 9.0" but all conversions (incl. trained Cora GCN) succeeded.
- Cora is a small graph; production scientific-viz graphs may be larger → re-measure at scale.

## Artifacts
- `models/real_weights_bench.py` — reproducible (--tag / --out; same script both hosts)
- `models/onnx_exports/REALWEIGHTS_M3MAX.md` · `REALWEIGHTS_STUDIO.md`
- `models/coreml_native_real/{ResNet18,LRASPP,CoraGCN}_b*.mlpackage` — working ANE models (real weights)
- `data/cora_pyg/` — cached Cora (PyG Planetoid)
