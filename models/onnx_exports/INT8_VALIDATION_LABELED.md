# INT8 Labeled-Set Validation — M3 Max (measured)

## Closes the whitepaper caveat
The vision models previously had fidelity-only validation because no labeled val set was local.
This uses the REAL labeled sets where automatable: Pascal VOC2012 val (LRASPP), Cora test mask
(CoraGCN). ResNet18 ImageNet1K val requires an authenticated download from image-net.org (not
scriptable without credentials) — its absolute top-1 remains fidelity-backed (see INT8_VALIDATION.md).

## Results
| Model | Set | Metric | fp16 | INT8 | Drop |
|---|---|---|---|---|---|
| CoraGCN | Cora test mask | accuracy | 0.808 | 0.808 | 0.000 |
| LRASPP | VOC2012 val (1449) | pixel acc | 0.9171 | 0.9000 | +0.0171 |
| LRASPP | VOC2012 val (1449) | mIoU | 0.6473 | 0.5805 | +0.0667 |
| ResNet18 | ImageNet1K val | top-1 | (auth-gated) | (auth-gated) | fidelity: 0.938 agree |

## Interpretation (honest, evidence-based)
1. **CoraGCN: INT8 is lossless** (0.0 drop). Ship INT8.
2. **LRASPP: INT8 is NOT lossless on dense segmentation** — 6.7 mIoU points lost (0.647→0.581),
   1.7 pts pixel-acc. This is a real, deployment-relevant degradation: INT8's reduced weight
   precision hurts per-pixel class logits more than image-level classification. The earlier
   "ship INT8 for LRASPP" recommendation is REVISED: keep LRASPP at fp16 unless the 6.7-mIoU drop is
   acceptable for the 2x size savings, OR apply per-layer / mixed-precision INT8 to protect the
   decoder.
3. **ResNet18**: no automatable labeled set; retains fidelity validation (0.938 top-1 agreement,
   logit cos-dist 0.002). Absolute ImageNet top-1 needs registered download.
4. **Recommendation update**: ship INT8 for CoraGCN (lossless); for LRASPP prefer fp16 (INT8 costs
   6.7 mIoU); ResNet18 pending ImageNet confirmation but fidelity is strong.

## Reproduce
`python models/validate_int8_labeled.py --tag "M3 Max"`  (VOC auto-downloads; ImageNet needs auth)
Host: M3 Max.
