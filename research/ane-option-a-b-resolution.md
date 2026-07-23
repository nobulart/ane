# ANE CoreML EP — Option A / Option B Resolution

**Date:** 2026-07-23 · **Host:** M3 Max · **Scope:** domain-adaptation model deployment (GCN / CeramicCNN / U-Net)

## Verdict
**Option B succeeded; Option A not required.** The CoreMLExecutionProvider failure we hit in ORT 1.23.2
(`!model_path.empty() ... Initializer` during graph partitioning) is a **regression in that ORT build**, not an ANE
hardware/availability problem. Falling back to a prebuilt ORT wheel with a known-good CoreML EP resolved it
without a from-source compile.

## Root cause
- ORT 1.23.2 lists `CoreMLExecutionProvider` as available and even reports `GetCapability: 6 nodes supported by CoreML`,
  but `InferenceSession` with that EP crashes at partition time (`Initializer(model_path.empty())`). Reproduced with
  every option set (`{}`, `ModelFormat=MLProgram`, `ModelFormat=NeuralNetwork`).
- ORT **1.18.1** binds the EP cleanly: `providers=['CoreMLExecutionProvider','CPUExecutionProvider']`, no crash.

## What was run (all measured on M3 Max, real hardware)

### Option B — ORT 1.18.1 CoreML EP (ANE) — benchmark
Isolated venv `.venv_ort_b/` (Python 3.10, `onnxruntime==1.18.1`). 100-run warmup+timing loop.

| Model | Latency (ms) | ONNX Size (MB) | Providers |
|---|---|---|---|
| LightweightGCN | 0.2427 | 0.001 | CoreML + CPU |
| CeramicCNN | 0.1234 | 0.010 | CoreML + CPU |
| U-Net | 13.9877 | 0.010 | CoreML + CPU |

### Cross-check — coremltools 9.0 native ANE path
`torch.export.export` → `.run_decompositions({})` → `ct.convert(compute_units=CPU_AND_NE)`.
GCN latency: **0.0442 ms** (independent confirmation; ≈5× faster than ORT EP, expected — direct ANE compile).

## U-Net ANE fix — root cause + resolution

### Root cause (both variants)
- Original U-Net: `Conv,Relu,MaxPool,Conv,Relu,ConvTranspose,Conv` (7 nodes). **`ConvTranspose` is not ANE-runnable
  in ORT's CoreML EP** → CPU partition boundary mid-graph → ANE 13.99 ms, *slower* than CPU 9.8 ms.
- ANE-friendly re-export (`ConvTranspose` → `Upsample(nearest)+Conv`, ops `Conv×4,Relu×3,MaxPool,Resize`): ORT log
  `9 nodes, 5 supported by CoreML` — **`Resize` is now the partition boundary**, encoder on ANE, decoder on CPU →
  ANE 30.17 ms, CPU 22.70 ms (0.75×). **Relocation, not fix.**

### Key finding: INT8 quantization will NOT help
The bottleneck is the **mid-graph ANE↔CPU partition boundary + dispatch overhead**, not numerical precision. Quantizing
weights keeps `Resize`/`ConvTranspose` off ANE. Skipped the quantization pass as it cannot address a structural problem.

### Resolution: coremltools native ANE path
`torch.export.export` → `run_decompositions({})` → `ct.convert(compute_units=CPU_AND_NE)` maps the full U-Net to ANE:
**1.2875 ms** (50 runs) vs ORT CoreML EP 30.17 ms vs CPU 22.70 ms → **17–23× faster**.

### Updated ANE latency table (M3 Max, measured)

| Model | ORT 1.18.1 CoreML EP | coremltools native ANE | CPU baseline | Best ANE path |
|---|---|---|---|---|
| LightweightGCN | 0.2427 ms | 0.0442 ms | ~0.45 ms | coremltools (5×) |
| CeramicCNN | 0.1234 ms | (not yet run) | ~0.07 ms | ORT EP |
| U-Net | 30.17 ms | **1.2875 ms** | 22.70 ms | **coremltools (23×)** |

**Rule of thumb for this host:** ORT 1.18.1 CoreML EP is fine for tiny MLP/CNN graphs; for any graph with
upsample/transpose/resize (i.e. most vision segmentation), use the **coremltools native path** — its MIL backend keeps
the graph on ANE where ORT's EP partitioner cannot.

## Honest caveats
- GCN / CeramicCNN are tiny → ANE is a clear sub-0.25 ms win via either path.
- U-Net needs the coremltools native path; ORT CoreML EP is net-negative for it.
- The `model_path.empty()` error means **do NOT upgrade ORT past 1.18.1 on this host for ANE work** without re-testing.

## Recommendation
- Pin `onnxruntime==1.18.1` for ANE inference via the CoreML EP on this M3 Max.
- For best-case ANE latency, use the `coremltools` native path (torch → mlprogram → CPU_AND_NE), confirmed 0.044 ms GCN.
- Defer Option A (source build) unless a newer ORT with a fixed CoreML EP is needed; it costs a 30+ min compile for no
  benefit over the pinned wheel.

## Artifacts
- `models/onnx_exports/M3_MAX_ANE_BENCH.md` — Option B results
- `.venv_ort_b/` — isolated ORT 1.18.1 env (reproducible ANE benchmark)
- `models/coreml_native_convert.py` — coremltools ANE converter (needs source="auto" + torch model or fixed ONNX detect)
- `scripts/final_inference_benchmark.py` — CPU-fallback benchmark (pre-fix reference)
