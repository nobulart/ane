# Reference Corpus: Apple Neural Engine Research and Projects

This file catalogs sources, tools, and materials gathered for the ANE project. Each entry is tagged with relevance grade (A/F) and notes on validation status.

---

## Primary Sources

### 1. Maderix ANE - Reverse Engineering Project
- **URL:** https://github.com/maderix/ANE  
- **Type:** Open-source repository + Substack articles  
- **Relevance:** A (essential reading)  
- **Validation status:** Confirmed training capability, dynamic weight pipeline demonstrated  
- **Key insights:** 
  - Demonstrated training on ANE using private APIs
  - Dynamic weight pipeline achieves recompilation-free model switches
  - Benchmarks: M4 (~12.57 TFLOPS), Stories110M (91ms/step)

### 2. Orion System for LLMs on NE
- **URL:** https://arxiv.org/abs/2603.06728v1  
- **Type:** Academic paper (arXiv)  
- **Relevance:** A+ (directly addresses large model constraints)  
- **Validation status:** Needs full reading; claims first open end-to-end system for LLM inference on ANN  
- **Key insights:** Overcomes CoreML opaque abstractions for LLM workloads

### 3. Rust-native ANE Training Engine - rustane
- **URL:** https://github.com/ncdrone/rustane  
- **Type:** Open-source Rust implementation  
- **Relevance:** A+ (performance-safety perspective)  
- **Validation status:** Potentially lower power draw, safe Tensors export
- **Key insights:** 3-5W power draw vs GPU; training-capable engine

### 4. The Apple Neural Engine Inference Book
- **URL:** https://alvaro-videla.com/ane-book/  
- **Type:** Technical publication + code path for ONNX->ANE conversion  
- **Relevance:** A+ (production inference pathway)  
- **Validation status:** Not yet fully assessed; offers concrete conversion patterns

### 5. CoreML Documentation
- **URL:** https://developer.apple.com/documentation/coreml  
- **Type:** Official Apple documentation  
- **Relevance:** B (public API baseline)  
- **Validation status:** Essential for public-api contrast with private APIs used in reverse-engineering work

---

## Secondary Sources & Commentary

### 6. Medium Article - "Training Neural Networks on ANE"
- **URL:** https://medium.com/@emejay123/training-neural-networks-on-apples-neural-engine-inside-the-ane-project-9155a4a933e3  
- **Type:** Popular technical article  
- **Relevance:** B (supplementary explanation)  
- **Validation status:** Confirms core claims of Maderix project

### 7. NYU Research Article
- **URL:** https://rits.shanghai.nyu.edu/ai/reverse-engineering-apples-neural-engine-to-train-transformers-on-m4/  
- **Type:** University feature story  
- **Relevance:** B (context on research environment)  
- **Validation status:** Supports Maderix project claims with external perspective

### 8. CoreML Deployment Guide
- **URL:** https://myremotemac.com/guides/coreml-deployment-guide  
- **Type:** Technical guide  
- **Relevance:** B+ (production inference on Mac Mini M4)  
- **Validation status:** Provides practical deployment path for production models

### 9. AIBars / AI Libraries Catalog
- **URL:** https://www.aibars.net/en/library/open-source-ai/details/817124948312199168  
- **Type:** Project listing  
- **Relevance:** C (contextual only)  
- **Validation status:** Minimal new information

### 10. AI Bit Article
- **URL:** https://aibit.im/en/article/train-transformers-on-apple-neural-engine-ane-github  
- **Type:** Project highlighting  
- **Relevance:** C (repetition of core points)  
- **Validation status:** Confirms core metrics and benchmarks

---

## Knowledge Gaps & Future Sources to Monitor

- ONNX Runtime support on Apple hardware beyond inference-only (Orion paper may address this)
- Practical ONNX export from PyTorch/TensorFlow with CoreML or private APIs
- Power consumption comparisons across ANE/GPU/CPU for specific workloads
- API stability forecasts post-M4 release dates

---

## Integration Strategy

**Step 1:** Read primary sources in order: Maderix repo → Orion paper → rustane  
**Step 2:** Map key findings to our spheres (geospatial, scientific viz, archaeology)  
**Step 3:** Document relevant constraints and opportunities using constraint-first logic approach

---

## Notes on Source Evaluation

- **Primary vs Secondary:** Always prefer primary research repositories and official documentation as sources of truth.
- **Empirical vs Speculative:** Mark each source's validation status. If unverified, include explicit next checks.
- **Relevance to our domains:** For each source, note concrete applicability (e.g., offline inference for archaeology).

---

*Last updated: 2026-07-22*
