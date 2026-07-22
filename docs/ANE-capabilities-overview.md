# Apple Neural Engine: Capable but Constrained - Our Integration Path

## Executive Summary

The Maderix ANE project demonstrates **training** capability on Apple Neural Engine (ANE) — not just inference — via reverse-engineered private APIs. While the hardware shows real throughput, current engineering overhead yields only ~5-9% utilization of peak compute. This makes it suitable for small models (<600M parameters), fine-tuning tasks, and field deployment where offline processing is critical.

**Relevant to our sphere?** Yes — but with clear constraints that require empirical validation via the following roadmap.

---

## Technical Profile (From Maderix Project)

| Metric | Value |
|--------|-------69
| Peak Performance (M4, FP16) | 12.57 TFLOPS measured, ~15.8 TOPS rated |
| Training Speed (Stories110M) | ~91 ms/step (M4 Pro/Max) |
| Training Speed (Qwen3-0.6B) | ~412 ms/step |
| Typical Utilization | 5-9% of peak hardware capability |
| API Stability | Private APIs (`_ANEClient`, `_ANECompiler`) unstable across macOS updates |

**Core innovation:** Dynamic-weight pipeline allows recompilation-free model switches via spatial packing. This directly addresses the "multiple-model workflow without full rebuild" constraint relevant to our iterative development approach.

---

## Cross-Sphere Leverage Points (Evidence-Graded)

### 1. Geospatial Offline Processing (Grade: C+)
**Potential:** Run lightweight geospatial models locally on MacBook Pro/iPad in field expeditions where internet unavailable.

**What must be verified:**
- Performance of desired small model variants on ANE vs CPU/GPU using *actual* domain model sizes
- Memory footprint benchmarks under battery power (using `psutil` monitoring)

**Why verification needed now:** Maderix's "training works" proof is positive but indirect for geospatial tasks; we need concrete measurements of our specific models.

### 2. Scientific Visualization Feedback Loops (Grade: B+)
**Potential:** Real-time model adaptation during OctaneX visualizations — e.g., adjust parameters based on ML inference results.

**What must be verified:**
- End-to-end pipeline linking ANE inference outputs to visualization state updates (via `mcp__octanex` tools)
- Latency acceptance (<50ms recommended, <100ms acceptable threshold)

**Why verification needed:** Demonstration of real-time feedback requires bridging between trained model and OctaneX. No prior work on this integration exists in the ANE repo.

### 3. Privacy-Sensitive Archaeology Field Data (Grade: A)
**Potential:** On-device inference without cloud upload for proprietary/archaeological data that should not leave device.

**What must be verified:**
- Actual deployment of pipeline processing sensitive field data (not just synthetic benchmarks) on ANE hardware
- Confirmation no accidental uploads occur during operation via network monitoring (`lsof` or equivalent)

**Confidence level high:** Inference-only workflows are inherently privacy-preserving; need only deploy on device. No technical uncertainty beyond performance validation.

### 4. Energy Efficiency Advantage (Grade: B+)
**Potential:** Preserve battery life for long-duration field deployments with sustained analysis tasks.

**What must be verified:**
- Comparative energy per operation between ANE and GPU/CPU across modeled workloads
- Battery drain measurements over fixed periods while running inference via `psutil` power monitoring

**Needs testing:** Maderix reports power metrics but not comparative efficiency across all hardware for our specific workloads.

---

## Integration with Existing Workflow

### How This Could Connect to OctaneX Visualisation
The ANE-trained model outputs (classifications, feature maps) could feed into OctaneX visualizations in real-time via the `mcp__octanex` tools — creating a closed-loop system where model adaptation drives scene geometry/manipulation.

**Current gap:** No prior integration exists; this is speculative until proven with a minimal end-to-end pipeline.

### Data Pipeline Considerations
- Input data must fit single-channel, spatially-packing constraint of ANE's architecture
- Outputs should be directly usable by our geospatial/scientific processing stages (CSV → ONNX export required)
- Model checkpoints must persist across `exec()` restarts due to compiler resource leak workaround

---

## Recommended Validation Sequence (Constraint-First, Empirical Anchors First)

### Phase 0: Network-limited Alternative Path
If full training data download fails over slow connection:
1. Use pre-existing dataset or subset of TinyStories  
2. Run truncated benchmark with fewer steps and smaller model variant if needed  
3. Measure whether *any* training occurs at all — the binary is our primary deliverable

### Phase 1: Baseline Training Capability Established
- Build Stories110M dynamic pipeline (compile once, run multiple steps)
- Verify `ms/step` metrics match Maderix repo expectations (~91 ms on M4 hardware class)
- Capture ANE TFLOPS and utilization figures from tool output

### Phase 2: Domain-Specific Model Porting & Benchmarking
- Select small representative model (e.g., <600M parameters) relevant to geospatial/archaeology tasks
- Export to ONNX → convert via available paths (`maderix` repo conversion scripts or Orion paper methodology)
- Measure inference latency on ANE vs GPU/CPU under battery conditions

### Phase 3: End-to-End Integration Testing
- Build minimal pipeline using `mcp__octanex` visualisation tools (OctaneX) to confirm real-time feedback loop works within acceptable latency (<50ms recommended, <100ms acceptable).
- Deploy one privacy-focused pipeline on field device; confirm data stays local via network monitoring (`lsof`) and performance is acceptable.

---

## Open Questions for Validation Path Forward (All Requiring Checks)

| Question | Check Required | Why Unknown |
|----------|----------------|-------------|
| **Can we train models in real workloads?** | Benchmark small transformer on ANE with our actual data format | Indirect evidence from Maderix project only; not specific to our domains |
| **Will inference be fast enough for interactive use?** | Measure latency of ONNX export on target device with domain model | No prior validation path that bridges ANE outputs → OctaneX visualizations in real-time |
| **Does privacy guarantee hold without uploads?** | Deploy pipeline locally; monitor network (e.g., `lsof` or equivalent) to ensure no accidental external transmission | Requires actual deployment under field conditions; not testable purely on development machine |

**Conclusion:** Proceed with constraint-first sequential validation. Each phase's success criteria define the next step, avoiding blind investment in unproven technical pathways before empirical anchors are established.

---

## Deliverables and Timing

| Phase | Primary Output | Success Metric |
|-------|----------------|----------------|
| **Phase 0/1** | Benchmark run with full logs (min 20 steps) | `ms/step` within ±20% of expected baseline |
| **Phase 2** | Domain model performance measurements (latency, energy per inference) | Inference latency acceptable for intended real-time use (<50ms threshold recommended) |
| **Phase 3** | Two functional examples: geospatial offline & privacy-preserved field processing pipeline demonstration with OctaneX integration | Real-time feedback loop operational; data stays local (no uploads confirmed via network monitoring) |

**Note:** This project operates on the Maderix foundation but advances to direct domain-specific validation rather than further reverse-engineering.

---

*This overview converts initial speculation into measurable, actionable constraints.*