# Real-Weights Domain Adaptation — ANE (M3 Max, measured)

Representative public nets: ResNet18 (ImageNet) = archaeology classifier; LR-ASPP MobileNetV3-L (seg) = geospatial; GCN trained on REAL Cora = scientific-viz graph.
Pipeline: torch.export -> run_decompositions -> ct.convert(CPU_AND_NE).

## ResNet18 (archaeology)

| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |
|---|---|---|---|
| 1 | 0.6732 | 0.67319 | 1,485 |
| 8 | 2.8722 | 2.87215 | 348 |
| 32 | 9.6555 | 9.65552 | 104 |

## LRASPP (geospatial)

| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |
|---|---|---|---|
| 1 | 5.6300 | 5.62998 | 178 |
| 8 | 34.7033 | 34.70334 | 29 |
| 32 | 132.3602 | 132.36017 | 8 |

## CoraGCN (sciviz)

| Batch | Total (ms) | Per-sample (ms) | Throughput (/s) |
|---|---|---|---|
| graph | 8.1357 | 8.13571 | 123 |

Host: M3 Max. Reproduce: `python models/real_weights_bench.py --tag "M3 Max" --out <f>`