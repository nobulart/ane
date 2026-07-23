# Complete 3-Model ANE Comparison — M3 Max (measured)

| Model | coremltools native ANE | ORT 1.18.1 CoreML EP | CPU baseline | native vs ORT EP |
|---|---|---|---|---|
| LightweightGCN | 0.0480 ms | 0.2427 ms | 0.4522 ms | 5.1x |
| CeramicCNN | 0.2164 ms | 0.1234 ms | 0.0722 ms | 0.6x |
| U-Net | 1.5921 ms | 30.1700 ms | 22.7000 ms | 18.9x |

| Native path = torch.export + run_decompositions + ct.convert(CPU_AND_NE). ORT EP = onnxruntime 1.18.1 CoreMLExecutionProvider. CPU baseline = ORT CPUExecutionProvider.

## Final interpretation (measured)

| Model | native ANE | ORT EP | CPU | verdict |
|---|---|---|---|---|
| LightweightGCN | 0.0480 ms | 0.2427 ms | 0.4522 ms | **native ANE wins 5.1×** |
| CeramicCNN | 0.2164 ms | 0.1234 ms | 0.0722 ms | CPU fastest; ANE dispatch overhead > compute |
| U-Net | 1.5921 ms | 30.17 ms | 22.70 ms | **native ANE wins 18.9×** (ORT EP is net-negative) |

**Rule of thumb for this M3 Max (evidence-based):**
- **Large/vision graphs with upsample/resize** (U-Net, segmentation decoders) → use **coremltools native ANE**; ORT's CoreML EP strands them on CPU and is 18× slower.
- **Moderate MLPs** (GCN) → native ANE also wins (5×).
- **Tiny CNNs** (CeramicCNN, 0.07 ms on CPU) → ANE's fixed dispatch cost (~0.15–0.2 ms) exceeds the compute, so **CPU is actually fastest**. Don't force ANE on sub-0.1 ms graphs.

**Caveats:**
- Native ANE `.mlpackage` sizes (0.15–0.41 MB) are larger than ONNX (<0.01 MB) due to the mlprogram bundle — irrelevant for on-device storage.
- `torch 2.13.0` prints "untested with coremltools 9.0" but conversions succeeded for all three models.
- ORT CoreML EP regresses past 1.18.1 (`model_path.empty` crash) — keep pinned.

## Artifacts
- `models/run_full_ane_comparison.py` — reproduces the full table
- `models/coreml_native/{LightweightGCN,CeramicCNN,U-Net}.mlpackage` — working ANE models
- `models/onnx_exports/COMPARISON_3MODEL_ANE.md` — this table