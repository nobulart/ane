# Phase 1: Rapid Feasibility — Empirical Anchors for Training Capability

## Objective
Verify that training on ANE is possible on *our* hardware, using the Maderix project as basis, to establish concrete performance anchors before proceeding to domain-specific benchmarks.

## Benchmark Test (Maderix Dynamic Pipeline)

**Model:** Stories110M (Llama2 architecture, 12 layers, dim=768, GQA 12/12 heads, seq=256)

**Expected baseline from Maderix project (ref: `~/src/ANE/benchmarks/ANE_BENCHMARK_REPORT.md`):**
- M4 Pro/M4 Max: ~91 ms/step on Stories110M
- ANE utilization: ~5–9% of peak hardware capability

## What Must Be Verified
1. **Compiles successfully** on current macOS version (15.x+) using private APIs (`_ANEClient`, `_ANECompiler`) without CoreML dependencies.
2. **Runs at least 10 steps** to completion, not just compilation test.
3. **Collects performance metrics**: `ms/step`, ANE TFLOPS, utilization percentage.
4. **Power consumption measurements** are comparable (optional but recommended if dashboard.py metrics available).

## Constraints & Risks Identified from Maderix Project Documentation
| Constraint | Impact | Mitigation Strategy |
|------------|--------|---------------------|
| Training size limit ~600M parameters | Cannot train larger models directly on ANE now | Focus on fine-tuning existing large models via CPU/GPU fallback; use ANE for inference or small training tasks |
| Private APIs are unstable | May break on macOS updates; no Apple stability guarantee | Pin to known-working macOS version; maintain fallback paths |
| Compilation limits (~119) | Requires `exec()` restart workaround | Continue using dynamic weight pipeline that avoids recompilation |
| Single-input architectural constraint | Data packing required around batch pipelines | Refactor data streams to fit single-input shape early in design |

## Validation Protocol (Current System)
If full download fails due to network, use a smaller dataset or pre-built checkpoint from `~/src/ANE/assets/models`. The critical path is verifying that the **dynamic weight pipeline** compiles once and runs multiple steps without recompilation overhead dominating.

## Success Criteria for Phase 1 Completion
| Deliverable | Pass Condition |
|-------------|----------------|
| Benchmark run with full logs | All metrics captured; training proceeds through at least 20 steps |
| `ms/step` within expected range for hardware class | Within ±20% of Maderix repo benchmarks (91 ms on M4) |
| ANE TFLOPS measurement available | At least basic throughput metric reported |

## Notes on Current Hardware Benchmark Run Status
The Maderix project downloads ~993 MB preprocessing data before training begins. During network-limited situations, we can:
- Use pre-existing dataset if present (`~/src/ANE/training/tinystories_data00.bin`)
- Adjust sequence length or disable certain features temporarily to speed validation
- Use the `dashboard.py` TUI for real-time monitoring once trained

## Cross-Sphere Applications of Baseline Verification
Once training capability is confirmed on *our* hardware, we can directly apply these anchors to:
1. **Geospatial AI** — validate small geospatial models (e.g., terrain classification transformers) run efficiently on ANE within our 600M parameter constraint.
2. **Scientific Visualization Integration** — establish that inference latency is low enough (<30ms per step) to support interactive model feedback loops with OctaneX visualizations.
3. **Field Archaeology Data Processing** — confirm that the same training efficiency holds under different workload conditions (e.g., battery power, off-grid scenarios).

## Immediate Next Step
Full benchmark run after download completes or on smaller subset dataset. If successful, proceed to Phase 2: porting domain-specific small models and benchmarking inference latency via `psutil` power monitoring.

*Verification status:* **Pending full benchmark completion.** Data captured once available will be appended here.
