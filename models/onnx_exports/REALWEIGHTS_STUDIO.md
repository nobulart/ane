# Real-Weights Domain Adaptation — ANE (M3 Ultra (80-core GPU), measured)

Representative public nets: ResNet18 (ImageNet) = archaeology classifier; LR-ASPP MobileNetV3-L (seg) = geospatial; GCN trained on REAL Cora = scientific-viz graph.
Pipeline: torch.export -> run_decompositions -> ct.convert(CPU_AND_NE).

## ResNet18 (archaeology)

| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |
|---|---|---|---|
| 1 | 1.2097 | 1.20974 | 827 |
| 8 | 2.7363 | 2.73627 | 365 |
| 32 | 9.5534 | 9.55337 | 105 |

## LRASPP (geospatial)

| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |
|---|---|---|---|
| 1 | 4.4176 | 4.41761 | 226 |
| 8 | 31.6264 | 31.62642 | 32 |
| 32 | 122.2392 | 122.23919 | 8 |

## CoraGCN (sciviz)

| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |
|---|---|---|---|
| graph | 8.0174 | 8.01737 | 125 |

Host: M3 Ultra (80-core GPU). Reproduce: `python models/real_weights_bench.py --tag "M3 Ultra (80-core GPU)" --out <f>`