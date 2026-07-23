# Batched ANE Comparison — M3 Max (measured)

Batches tested: [1, 8, 32]. Native path = torch.export + run_decompositions + ct.convert(CPU_AND_NE).
Per-sample latency = total_call_ms / batch. Throughput = batch / total_call_ms (samples/s).

## LightweightGCN

| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |
|---|---|---|---|
| 1 | 0.0508 | 0.05077 | 19,695 |
| 8 | 0.2798 | 0.03497 | 28,594 |
| 32 | 0.2490 | 0.00778 | 128,525 |
| *ORT EP (b=1)* | 0.2427 | 0.24270 | 4,120 |
| *CPU base (b=1)* | 0.4522 | 0.45220 | 2,211 |

## CeramicCNN

| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |
|---|---|---|---|
| 1 | 0.2310 | 0.23100 | 4,329 |
| 8 | 0.2677 | 0.03346 | 29,887 |
| 32 | 0.2687 | 0.00840 | 119,093 |
| *ORT EP (b=1)* | 0.1234 | 0.12340 | 8,104 |
| *CPU base (b=1)* | 0.0722 | 0.07220 | 13,850 |

## U-Net

| Batch | Total call (ms) | Per-sample (ms) | Throughput (samples/s) |
|---|---|---|---|
| 1 | 1.4040 | 1.40402 | 712 |
| 8 | 8.4756 | 1.05945 | 944 |
| 32 | 34.3588 | 1.07371 | 931 |
| *ORT EP (b=1)* | 30.1700 | 30.17000 | 33 |
| *CPU base (b=1)* | 22.7000 | 22.70000 | 44 |

Host: M3 Max. Reproduce: `python models/run_full_ane_comparison.py --tag "M3 Max" --batches 1,8,32 --out <file>`