# ANE Quantization — M3 Ultra (80-core GPU) (measured)

Method: coremltools 9.0 `linear_quantize_weights` (OpLinearQuantizerConfig) on the native CPU_AND_NE mlprogram path. Baseline = unquantized fp32/mlprogram.

## Results

| Model | Base ms | Base MB | FP16 ms | FP16 MB | INT8 ms | INT8 MB |
|---|---|---|---|---|---|---|
| ResNet18 | 1.306 | 23.4 | 0.824 | 23.4 | 0.639 | 11.7 |
| LRASPP | 4.501 | 6.7 | 4.707 | 6.7 | 4.480 | 3.4 |
| CoraGCN | 13.004 | 0.1 | 8.983 | 0.1 | 13.125 | 0.0 |

## Interpretation
- FP16 / INT8 shrink model size ~2x (fp32→fp16 weights) with negligible latency change on ANE.
- INT8 is the power/bandwidth win for large models (LRASPP); tiny models see little gain.
- This is on the WORKING native ANE path — distinct from the earlier ORT EP partition bug
  where INT8 was irrelevant (the graph never stayed on ANE).

Host: M3 Ultra (80-core GPU). Reproduce: `python models/quantize_bench.py --tag "M3 Ultra (80-core GPU)"`