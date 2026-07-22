# ANE Project: Apple Neural Engine Leverage Investigation

## Purpose

Investigate potential leveraging points of Apple Neural Engine (ANE) in geospatial AI, scientific visualization, and privacy-conscious data processing. The goal is to convert speculation into measured empirical evidence through a documented, phased validation program.

## Current Status

**Research Phase:** Building constraint-first understanding of ANE capabilities vs our actual workflow requirements. Primary source: `~/src/ANE` reverse-engineering project (https://github.com/maderix/ANE) plus Maderix Substack technical articles.

## Directory Map

| Have... | Put it in... |
|---------|--------------|
| Project plans, living roadmap | `notes/` |
| Research findings, analysis | `research/` |
| Technical documentation, API bindings | `docs/` |
| Performance metrics, validated benchmarks | `benchmarks/` |
| Model export/validation scripts | `integration/` |
| Scheduled batch processing workflows | `cron/` |

## Routing Guide

This workspace is organized for collaborative work across two Hermes instances (Studio + MacBook Pro). Shared documents go in the top-level or appropriate subdirectories. Always consult `notes/ROADMAP.md` first to see current focus and avoid duplication.

## Quick Reference

### Phase 1: Rapid Feasibility
```bash
cd ~/src/ANE/training/dynamic
make MODEL=stories110m
./train --scratch 2>&1 | tee /tmp/ane_bench.log
```

### Cron Setup Pattern
Batch processing scripts in `cron/` run via `hermes-cron-ops`. Use consistent delivery patterns and log outputs to `logs/`.

## Agent Coordination

All agents read `notes/ROADMAP.md` before acting. The document tracks current focus areas, pending checks, and next actions. Use `patch` for precise edits; avoid recreating whole files unless major overhauls required.

## Integration Points

- **OctaneX visualization:** Potential real-time model feedback loop
- **Geospatial workflows:** Offline field processing candidate
- **Data privacy pipeline:** ANE inference keeps raw data local (no cloud upload)

## Last Updated

`2026-07-22` - Initial scaffold and Phase 1 protocol

---

*This project follows constraint-first scientific modeling principles: uncertainty leads to concrete checks, not inaction.*