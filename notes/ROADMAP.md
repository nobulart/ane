# ANE Leverage Project: Roadmap & Validation Protocol

**Current focus:** Empirical anchor establishment through rapid feasibility checks. Moving from speculation to evidence-gathering mode.

---

## Phase 1: Rapid Feasibility (Weekday of implementation)

### 1.1 Benchmark the Existing Model *Immediately*
```bash
cd ~/src/ANE/training/dynamic
make MODEL=stories110m
./train --scratch 2>&1 | tee /tmp/ane_bench.log
```

**Expected output:** Console logs, then `Efficiency Report` showing `ms/step`, ANE TFLOPS.

**Validation criteria:** 
- Compilation succeeds on this hardware (Apple Silicon M-series + macOS)
- Model trains for at least 10 steps (not just compilation test)
- Collects performance metrics comparable to M4 benchmarks in repo (~91 ms/step)

### 1.2 Measure Energy vs Inference Latency Trade-off
**Tool:** `psutil` power monitoring via script integration with dashboard.py, or direct battery drain measurement over fixed period.

**Validation criteria:** 
- Record ANE power draw as reported by Maderix metrics
- Compare GPU/CPU idle times and thermal output (fan speed if audible)

### 1.3 Check API Stability on Current macOS Version
**Check:** Verify system frameworks `AppleNeuralEngine.framework` exists, private APIs are accessible via runtime introspection.

**Validation criteria:** 
- Command to run: `ls /System/Library/Frameworks/AppleNeuralEngine.framework`
- No compile errors with current macOS version (15.x or later)

---

## Phase 2: Domain-Specific Benchmarking

### 2.1 Identify Relevant Models for Our Spheres
| Sphere | Model Size Constraint | Inference time target |
|--------|----------------------|-----------------------|
| Geospatial offline processing | <600M parameters (ANE limit) | Must run in real-time on MacBook Pro |
| Archaeology field analysis | ~120M parameters (Stories baseline) | Must process within 5 minutes per batch |
| Scientific visualization feedback | Needs low latency (<30ms/step) | Must support interactive model parameter adjustment |

**Validation criteria:** 
- Select representative small transformer models (or convolutional networks) relevant to each domain.
- Map current performance expectations with ANE, GPU, CPU baselines.

### 2.2 Port Models to ONNX → CoreML or Private API Pathway
**Target:** PyTorch/TensorFlow → ONNX → Neural Engine deployment graph via conversion scripts from `~/src/ANE` repo (e.g., `training_dynamic` or `maderix` pipelines).

**Validation criteria:** 
- Successful export of at least one representative domain model.
- Inference pipeline runs on ANE with acceptable latency.

### 2.3 Instrument Energy Consumption During Domain-Specific Workloads
**Tool:** Use dashboard.py metrics integration; or write custom script to monitor `power` and battery drain over fixed period while running ANE inference vs CPU/GPU tasks.

**Validation criteria:** 
- Document energy per operation (watts × time) for both models.
- Quantify difference between device state (idle, active inference).

---

## Phase 3: Prototype Integration Testing

### 3.1 Create Minimal End-to-End Pipeline Using ONNX Export + OctaneX Visualisation Bridge
**Target:** Demonstrate real-time model feedback loop where ANE inference results drive visualization parameters via `mcp__octanex` tools.

**Validation criteria:** 
- Inference pipeline produces output (e.g., classification label or feature map).
- Visualization responds to that output within acceptable latency (<50ms recommended, <100ms acceptable).
- No third-party dependencies required beyond Apple frameworks + local infrastructure.

### 3.2 Deploy Privacy Pipeline on Field Machine for One Week Trial
**Target:** Identify candidate pipeline processing sensitive archaeological field data without external transmission; deploy on ANE device (e.g., MacBook Pro) to confirm behavior in real time.

**Validation criteria:** 
- No data leaves machine during operation (network monitoring via `lsof` or equivalent).
- Performance metrics acceptable for field deployment.
- User can control processing locally without cloud upload dependency.

---

## Phase 4: Documentation & Reproducibility

### 4.1 Write Constraint-Determined Implementation Plan
**Requirements:** All documentation must cite empirical anchors, not speculation. Every unknown becomes a concrete check; every claim backed by measured anchor.

**Validation criteria:** 
- Implement the “plan” skill workflow as described in `~/.hermes/skills/plan`.
- Generate plan that includes measurable thresholds (e.g., "within 30ms").
- Document all integration points and any new dependencies required for ANE functionality.

### 4.2 Publish Benchmark Results (including negative findings)
**Target:** Repository within project folder containing performance metrics, power consumption figures, comparison tables.

**Validation criteria:** 
- Include all measurements with associated timestamps and hardware configurations.
- Flag any results that deviate from repository benchmarks.

---

## Ongoing Maintenance & Integration Points

### Cron Workflow (Integration with Hermes Scheduler)
Schedule periodic scans for new research papers or project updates:
```bash
hermes cron create --schedule "0 9 * * *" \
  --prompt ""  # To be fully defined in Phase 4
```

### Git Integration
Initialize repository under `~/workspace/projects/ANE/.git` with standard commit history and release notes.

---

## Success Metrics (Phase Completion Criteria)

| Phase | Deliverable | Pass Condition |
|-------|-------------|----------------|
| Phase 1 | Benchmarks from existing project on this hardware | All steps complete, metrics comparable to repo's M4 numbers |
| Phase 2 | Domain-specific models exported and benchmarked | At least one model ported; inference latency within target range |
| Phase 3 | End-to-end visualization & privacy pipeline demonstrated | Real-time feedback loop works without third-party upload |
| Phase 4 | Constraint-determined implementation plan published | All unknowns resolved to concrete checks/validations |

---

## Next Action (Immediate)

**Decision point:** Run the existing benchmark from `~/src/ANE`. This constitutes a necessary empirical anchor before proceeding further. Do we execute Phase 1 now, or will you provide alternative direction?

*Update with date/status after each phase.*