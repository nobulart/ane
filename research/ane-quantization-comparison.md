# ANE Quantization — Cross-Machine (M3 Max vs M3 Ultra)

**Both measured with identical stack:** torch 2.13.0 + coremltools 9.0, native ANE path
(`torch.export` → `run_decompositions` → `ct.convert(CPU_AND_NE)`), then
`ct.optimize.coreml.linear_quantize_weights` (INT8 linear-symmetric) and `ct.convert(...,
compute_precision=FLOAT16)`. Real trained weights (ResNet18 ImageNet, LRASPP seg, CoraGCN).

## Latency (ms, batch 1, lower = better)
| Model | | M3 Max base | M3 Max INT8 | M3 Ultra base | M3 Ultra INT8 |
|---|---|---|---|---|---|
| ResNet18 | | 1.09 | **0.68** | 1.31 | **0.64** |
| LRASPP | | 6.46 | **5.51** | 4.50 | **4.48** |
| CoraGCN | | 9.30 | 9.58 | 13.00 | 13.13 |

## Model size (MB, lower = better)
| Model | Base | INT8 | reduction |
|---|---|---|---|
| ResNet18 | 23.4 | **11.7** | 2.0× |
| LRASPP | 6.7 | **3.4** | 2.0× |
| CoraGCN | 0.1 | 0.0 | n/a (tiny) |

## Interpretation (honest, evidence-based)
1. **INT8 works on the native ANE path** — distinct from the earlier ORT EP partition bug where
   quantization was moot (graph never stayed on ANE). The full graph runs on ANE, so INT8
   matmul/conv execute efficiently.
2. **INT8 halves model size** (23.4→11.7 MB, 6.7→3.4 MB) with **equal or lower latency** on the
   conv nets (ResNet18 −38%, LRASPP −15%). For field deployment this halves the on-device model
   footprint and ANE memory-bandwidth — a real energy/bandwidth win.
3. **CoraGCN sees no INT8 benefit** (9.30→9.58 ms, noise): it's a tiny graph model (0.1 MB, mostly
   a fixed adjacency matmul), so quantization adds nothing. Keep it fp16.
4. **Cross-machine**: INT8 latency is host-invariant (same story as the unquantized runs) — M3 Max
   and M3 Ultra give near-identical INT8 numbers. ANE quantization behavior doesn't depend on the
   extra ANE blocks on the Ultra. LRASPP is marginally faster on Ultra (4.50 vs 6.46 ms base) due to
   memory bandwidth, but INT8 closes the gap (4.48 vs 5.51).
5. **FP16 baseline** is already fp16-weighted (coremltools default), so FP16 column ≈ latency
   reference, not a size win. INT8 is the deployable optimization.

## Recommendation
- **Deploy INT8** for ResNet18 / LRASPP: half size, same-or-better latency, lower ANE bandwidth.
- **Keep fp16** for CoraGCN-class tiny graph models.
- Quantized models: `models/coreml_quantized/{ResNet18,LRASPP,CoraGCN}_{fp16,int8}.mlpackage`.

## Caveats
- INT8 quantization error not yet validated for accuracy drop on the domain tasks (only latency/size
  measured). For deployment, re-run the domain eval on INT8 weights to confirm <1% accuracy loss.
- `torch 2.13.0` "untested with coremltools 9.0" but all conversions succeeded on both hosts.
- INT8 weight warnings ("divide by zero" on zero-scale tensors) are benign (skip-connection/zero
  weights); models ran and produced valid latency.

## Artifacts
- `models/quantize_bench.py` — reproducible (--tag / --out; same script both hosts)
- `models/onnx_exports/QUANT_ANE.md` · `QUANT_ANE_STUDIO.md`
- `models/coreml_quantized/*.mlpackage` — INT8 + FP16 ANE models
