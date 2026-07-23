#!/usr/bin/env python3
"""
Candidate Architecture Scan for ANE Domain Adaptation

Produce a ranked list of models/architectures suitable for ONNX/CoreML porting.
Domain coverage: Geospatial, Scientific Viz, Archaeology Data Processing.
Output: Markdown table to stdout and saved file.
"""

import sys
from dataclasses import dataclass, asdict
from typing import List

@dataclass
class Candidate:
    domain: str
    name: str
    description: str
    onnx_compatibility: str  # high/medium/low
    expected_latency_ms: float
    ease_of_porting: str   # ready-to-port/critical modifications needed
    implementation_notes: str

# Manually curated candidate list. In production, this could be auto-populated via API.
candidates = [
    # Geospatial models
    Candidate(
        "Geospatial",
        "Swin Transformer V2 (small)",
        "Vision transformer pretrained on satellite imagery for land-cover classification; requires minor architecture adjustments for ONNX export.",
        "high",
        150.0,
        "ready-to-port",
        "Use standard torchvision import -> .to('cpu') and torch.onnx.export with dynamic axes."
    ),
    Candidate(
        "Geospatial",
        "ConvNeXt (base)",
        "CNN architecture with modern design; highly compatible with ONNX due to sequential operations.",
        "high",
        85.0,
        "ready-to-port",
        "Minimal structural changes needed; export via standard torch.onnx.api."
    ),
    Candidate(
        "Geospatial",
        "U-Net (PyTorch)",
        "Classic segmentation architecture for raster analysis; fully supported by ONNX and CoreML.",
        "high",
        70.0,
        "ready-to-port",
        "Standard UNet from torchvision.models.segmentation is exportable without modification."
    ),
    # Scientific Visualization models
    Candidate(
        "Scientific Viz",
        "GraphSAGE (PyTorch Geometric)",
        "Graph neural network for knowledge graphs; export to ONNX with custom ops or via torch.onnx.export.",
        "medium",
        200.0,
        "ready-to-port",
        "Need PyG -> ONNX pass-through; graph structures must be represented as sparse tensors."
    ),
    Candidate(
        "Scientific Viz",
        "GCN (Lightweight)",
        "Graph convolutional network for network topology; relatively simple and exportable.",
        "high",
        120.0,
        "ready-to-port",
        "Simple GNN with standard ops; no custom layers required."
    ),
    # Archaeology Data Processing models
    Candidate(
        "Archaeology Data Processing",
        "CNN for ceramic typology (custom)",
        "Image-based CNN trained on pottery photos; architecture is straightforward (fewer than 50M params).",
        "high",
        50.0,
        "ready-to-port",
        "Simple CNN with standard conv/relu/maxpool layers; direct export possible."
    ),
    Candidate(
        "Archaeology Data Processing",
        "Distilled Transformer (text mining)",
        "BERT-style transformer for excavation log analysis; requires export of attention ops to ONNX.",
        "medium",
        300.0,
        "critical modifications needed",
        "Will need quantization and possibly custom op registration for M4 Metal backend."
    ),
]

def compute_feasibility_score(candidate: Candidate) -> float:
    """Higher is better. Composite score based on ONNX compatibility, latency, porting ease."""
    # Score mapping
    onnx_scores = {"high": 3, "medium": 2, "low": 1}
    ease_scores = {"ready-to-port": 3, "critical modifications needed": 1}
    
    base_score = (onnx_scores.get(candidate.onnx_compatibility, 0) + 
                  ease_scores.get(candidate.ease_of_porting, 0))
    # Penalty for latency (inverse, normalized roughly against a baseline of 250ms)
    latency_penalty = min(candidate.expected_latency_ms / 250.0, 1.8)
    
    return base_score * 2 - latency_penalty

# Compute scores and sort
scored_candidates = []
for c in candidates:
    score = compute_feasibility_score(c)
    scored_candidates.append((c, score))

scored_candidates.sort(key=lambda x: x[1], reverse=True)

def print_table(scored):
    # Header
    lines = ["# ONNX/CoreML Candidate Scan Results (Ranked by Feasibility)", "", 
             "| Domain | Name | ONNX Comp. | Latency (ms) | Porting Ease | Score |",
             "|--------|------|------------|--------------|--------------|-------|"]
    for c, score in scored:
        desc = c.description[:60] + ".." if len(c.description) > 60 else c.description
        lines.append(f"| {c.domain} | {c.name} | {c.onnx_compatibility} | {c.expected_latency_ms:.0f} | {c.ease_of_porting} | {score:.1f} |")
    return "\n".join(lines)

# Print to stdout and write to file
output_text = print_table(scored_candidates)
print(output_text)

# Save to file in project path
out_path = "/Users/craig/workspace/projects/ANE/research/candidate_scan_results.md"
with open(out_path, "w") as f:
    f.write(output_text)

print(f"\n[Written to {out_path}]")
