# Batched ANE Comparison — M3 Ultra (80-core GPU) (measured)

Batches tested: [1, 8, 32]. Native path = torch.export + run_decompositions + ct.convert(CPU_AND_NE).
Per-sample latency = total_call_ms / batch. Throughput = batch / total_call_ms (samples/s).

## LightweightGCN

| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |
|---|---|---|---|
| 1 | 0.0416 | 0.04162 | 24,025 |
| 8 | 0.2244 | 0.02805 | 35,655 |
| 32 | 0.2406 | 0.00752 | 132,974 |
| *ORT EP (b=1)* | 0.2427 | 0.24270 | 4,120 |
| *CPU base (b=1)* | 0.4522 | 0.45220 | 2,211 |

## CeramicCNN

| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |
|---|---|---|---|
| 1 | 0.2241 | 0.22415 | 4,461 |
| 8 | 0.2525 | 0.03156 | 31,686 |
| 32 | 0.2715 | 0.00848 | 117,870 |
| *ORT EP (b=1)* | 0.1234 | 0.12340 | 8,104 |
| *CPU base (b=1)* | 0.0722 | 0.07220 | 13,850 |

## U-Net

| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |
|---|---|---|---|
| 1 | 1.3777 | 1.37770 | 726 |
| 8 | 8.1778 | 1.02222 | 978 |
| 32 | 31.8947 | 0.99671 | 1,003 |
| *ORT EP (b=1)* | 30.1700 | 30.17000 | 33 |
| *CPU base (b=1)* | 22.7000 | 22.70000 | 44 |

Host: M3 Ultra (80-core GPU). Reproduce: `python models/run_full_ane_comparison.py --tag "M3 Ultra (80-core GPU)" --batches 1,8,32 --out <file>`