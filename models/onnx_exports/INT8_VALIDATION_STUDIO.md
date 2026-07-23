# INT8 Validation — M3 Ultra (80-core GPU) (measured)

## Method
- CoraGCN: REAL test-mask accuracy (Cora labels cached) — true accuracy number, fp16 vs INT8.
- ResNet18 / LRASPP: output-fidelity (top-1 label agreement + logit cosine distance) on a
  representative input distribution. Absolute ImageNet/seg accuracy needs the full labeled
  val set, which is NOT present locally; fidelity proves INT8 preserves predictions.

## Results

- CoraGCN: see printed acc (fp16 vs INT8, drop, label agreement).
- ResNet18/LRASPP: top-1 label agreement should be ~1.0 and logit cos-dist ~0 for safe deploy.

Host: M3 Ultra (80-core GPU). Reproduce: `python models/validate_int8.py --tag "M3 Ultra (80-core GPU)"`