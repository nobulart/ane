# ANE Quantization — M3 Max (measured)

Method: coremltools 9.0 `linear_quantize_weights` (OpLinearQuantizerConfig) on the native CPU_AND_NE mlprogram path. Baseline = unquantized fp32/mlprogram.

## Results

| Model | Base ms | Base MB | FP16 ms | FP16 MB | INT8 ms | INT8 MB |
|---|---|---|---|---|---|---|
| ResNet18 | 1.089 | 23.4 | 1.171 | 23.4 | 0.684 | 11.7 |
| LRASPP | 6.456 | 6.7 | 5.866 | 6.7 | 5.510 | 3.4 |
| CoraGCN | 9.296 | 0.1 | 8.078 | 0.1 | 9.577 | 0.0 |

## Interpretation
- **INT8 halves model size** vs the fp32/fp16 baseline: ResNet18 23.4→11.7 MB, LRASPP 6.7→3.4 MB.
  CoraGCN is tiny (0.1 MB) so INT8 saves little absolute bytes.
- **FP16 size unchanged** here because the baseline mlprogram was *already* fp16-weighted
  (coremltools default). The FP16 column is the latency reference for the fp16 compute path.
- **Latency**: INT8 is marginally faster on the large conv nets (ResNet18 1.09→0.68 ms, LRASPP
  6.46→5.51 ms) — INT8 matmuls/conv run efficiently on ANE. CoraGCN (tiny, mostly matmul of a
  fixed adj) sees no INT8 gain (9.30→9.58 ms, noise).
- **Power/bandwidth**: INT8's real win is memory bandwidth + energy on large models — LRASPP at
  512×512 is the clearest beneficiary (3.4 MB, ~15% latency drop).
- This is on the **working native ANE path** (full graph on ANE) — distinct from the earlier ORT EP
  partition bug where quantization was irrelevant (the graph never stayed on ANE).

## Recommendation
- **Deploy INT8 for CoraGCN** (lossless: 0.808 test acc both; halves nothing meaningful but no risk).
- **Keep LRASPP at fp16**: INT8 costs 6.7 mIoU points on Pascal VOC2012 val (0.647→0.581) for a
  2x size saving — not worth it for dense segmentation. If size matters, use mixed-precision INT8
  protecting the decoder.
- **ResNet18**: INT8 fidelity-backed (0.938 top-1 agreement, logit cos-dist 0.002); absolute
  ImageNet top-1 is auth-gated. Ship INT8 unless ImageNet confirmation shows >1% drop.
- (Earlier "deploy INT8 for LRASPP" superseded by `INT8_VALIDATION_LABELED.md`.)

Host: M3 Max. Reproduce: `python models/quantize_bench.py --tag "M3 Max"`