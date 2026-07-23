# Domain Adaptation Plan: ONNX/Metal Port to ANE
## Goal
Adapter target-domain models (geospatial, scientific viz, archaeology) from their native frameworks to optimized ONNX/Metal implementations suitable for on-device inference/fine-tuning.

## Approach
1. **Candidate Scan & Feasibility** → identify 3–4 priority architectures per sphere; validate ONNX export + Metal dispatch feasibility
2. **Prototype Porting** → create minimal working versions (CPU fallback, ONNX→CoreML, quantization) by 7/29–8/9
3. **Benchmark & Refine** → measure latency, throughput, energy impact; refine model choices or implementation details

---

## Task List

### T1: Candidate Architecture Scan (4h)
- **Objective:** Identify top candidates in each sphere that can be ported to ONNX/CoreML without major structural changes.
- **Actions:**
  - Load and review candidate lists for geospatial, scientific viz, archaeology domains (see attached notes).
  - Flag architectures needing major modifications vs ready-to-port models.

- **Sub-tasks:**
  a) `scripts/candidate_scan.sh` – parse architecture registry into YAML/JSON table of candidates, ONNX compatibility scores, expected latency baselines on M4 Pro.
  b) Produce candidate summary with feasibility flags (critical path: model type ∈ ["CNN", "Transformer_encoder-only", "GraphNN"] → high confidence; others → lower).

### T2: Environment Setup for CoreML Toolchain (3h)
- **Objective:** Have ONNX→CoreML pipeline ready on MacBook Pro.
- **Actions:**
  - Install/verify tools: `pip install coremltools transformers accelerate`
  - Test export flow with a small sample model.

### T3: Prototype Ports & Performance Baselines (20–25h total)
#### Geospatial Models (18h)
- **Candidate:** Swin Transformer v2 / ConvNeXt – pretrained on satellite imagery fine-tuning for land-cover classification; also CNN U-Net style architectures (`torchvision.models.segmentation.unet`).
- **Actions:**
  - Export to ONNX: `python scripts/export_to_onnx.py --model swin_v2_small_patch4_window7_224` → output ONNX file.
  - Quantize (INT8 or FP16): `coremltools.optimize_model.qparams.quantize` for M4 Pro targets.
  - Measure latency and memory via `coremltools.models.utils.evaluate`.

#### Scientific Visualization Models (22h)
- **Candidate:** Graph Neural Networks (GraphSAGE, GCN) – apply to knowledge graphs, network topologies.
- **Actions:**
  - Export from PyTorch Geometric to ONNX (using the `torch.onnx` API).
  - Verify M4 dispatch via Metal backend in CoreML Runtime; test with sample edge-index tensors.

#### Archaeology Data Processing Models (28h)
- **Candidate:** 
  - CNN for ceramic typology classification (image recognition).
  - BERT-style transformer for text mining on excavation logs.
- **Actions:**
  - Port the image-based CNN; optimize via CoreML quantization.
  - Prepare text-based model: convert a distilled version of a pre-trained transformer to CoreML using `transformers.export`.

### T4: Benchmarking on Sample Datasets (12h)
- **Geospatial:** use `torchvision` datasets and sample satellite images for classification latency.
- **SciViz:** generate synthetic graph data; measure end-to-end inference time from edge-list to embedding output.
- **Archaeology:** run image model on a small test set of pottery photos (sample size N=50–100).

### T5: Refinement & Documentation (8h)
- Analyze results; revise model selections or adapt quantization strategies as needed.
- Document final performance numbers, trade-offs, and deployment recommendations in `research/domain-adaptation-results.md`.

## Timeline & Dependencies
- **T1–T2:** Week of 7/22
- **T3 (Geospatial):** Complete by end of week 1 (8/4)
- **T3 (SciViz + Archaeology):** Complete by mid-week 2 (8/9)
- **T4 → T5:** End of week 3 (8/16)

## Files to Create/Edit
- `scripts/candidate_scan.py` or `scripts/candidate_scan.sh` – scans and outputs candidate table.
- `configs/model_export.yaml` – configuration for target models, quantization settings.
- `models/geospatial/` folder – temporary store for onnx files; also quantized `.mlmodelc` bundles.
- `benchmarking/benchmark_cli.py` – script to run latency measurements across domains.

## Acceptance Criteria
1. **ONNX exportable** models exist in `models/` folder for at least one candidate per domain with no runtime errors on M4.
2. **Quantized versions** exported (INT8 or FP16) and validated via CoreML Runtime.
3. **Benchmark table** published showing latency, memory usage, and accuracy (if available).
4. **Final doc** recommending deployment path: which architectures to adopt for each sphere based on measured constraints.

## Immediate Next Step
Execute **T1 Candidate Scan** – generate a ranked list of candidates with ONNX compatibility scores. This is prerequisite to all subsequent porting work.

--- END OF PLAN ---
