# Complete 3-Model ANE Comparison — M3 Ultra (80-core GPU) (measured)

| Model | coremltools native ANE | ORT 1.18.1 CoreML EP | CPU baseline | native vs ORT EP |
|---|---|---|---|---|
| LightweightGCN | 0.0365 ms | 0.2427 ms | 0.4522 ms | 6.6x |
| CeramicCNN | 0.2067 ms | 0.1234 ms | 0.0722 ms | 0.6x |
| U-Net | 1.6994 ms | 30.1700 ms | 22.7000 ms | 17.8x |

Host: M3 Ultra (80-core GPU). Native path = torch.export + run_decompositions + ct.convert(CPU_AND_NE). ORT EP = onnxruntime 1.18.1 CoreMLExecutionProvider. CPU baseline = ORT CPUExecutionProvider.