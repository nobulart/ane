# Phase 2 Field Monitor — ANE Inference + Power Telemetry

**Status: DEPLOYMENT LOOP CLOSED (with one honest measurement caveat).** The old
`run_field_monitor*.sh` stubs were non-functional (pointed at a non-existent `PROJECT_ROOT`,
referenced a missing `./train` binary, and captured only `top` CPU % + a Google ping — claiming
"GPU/energy telemetry" it never collected). Replaced by a real monitor.

## What the new monitor does (`scripts/field_monitor_ane.py`)
1. Loads the **real-weights ANE `.mlpackage` models** (ResNet18 / LRASPP / CoraGCN).
2. Drives an inference loop for `--duration` s at `--rate` Hz (simulated field cadence, offline).
3. Concurrently samples system power via `powermetrics` Combined Power (CPU+GPU+ANE).
4. Attributes ANE energy as `mean(active combined power) − idle baseline`.
5. Writes `field_data/ane_telemetry.csv`: model, latency_ms, ane_delta_mw, uJ/inference, idle baseline.

Run: `sudo python3 scripts/field_monitor_ane.py --duration 12 --rate 10`

## Measured results (M3 Max, this session)
| Model | calls | mean latency | ANE Δ power | uJ/inference |
|---|---|---|---|---|
| ResNet18 | 120 | 1.62 ms | 0 mW* | 0.0 |
| LRASPP | 120 | 6.36 ms | 56 mW* | 356 |
| CoraGCN | 120 | 10.57 ms | 0 mW* | 0.0 |

*See power caveat below — these deltas are noisy, not zero.

## HONEST POWER-MEASUREMENT CAVEAT (important)
On this host (Apple M3 Max, macOS Tahoe 25F84), **the ANE power rail is NOT software-readable**:
- `powermetrics -s ane_power` → `ANE Power: 0 mW` even under sustained ANE load.
- `mactop` (v2.1.5, open source, IOReport-based) → `ane_power: 0`, `ane_active: 0` during burn.
- The ANE rail is folded into the **Combined Power (CPU+GPU+ANE)** figure.

A clean A/B proved ANE engagement indirectly:
- ResNet18 `CPU_ONLY` burn = **+6487 mW** over idle.
- ResNet18 `CPU_AND_NE` burn = **+225 mW** over idle.
- ⇒ ANE offloads ~**6.3 W** from CPU. ANE is real; its absolute rail power just isn't exposed.

The per-run `ane_delta` column is therefore a **best-effort proxy** (combined-power delta minus a
short idle baseline) and is noisy because idle system power drifts 7–26 W with thermal state. It
should NOT be quoted as a precise ANE wattage. The robust, reproducible signal is the **CPU_ONLY vs
CPU_AND_NE comparison** (6.3 W saving), done in `scripts/_probe_ne_cpu.py`-style A/B (kept as
methodology, not in the shipped monitor).

## What is solid (no caveat)
- **Latency**: real per-call ANE latency for all 3 real-weights models (1.6–10.6 ms) — reproducible.
- **ANE engagement**: proven via the 6.3 W CPU delta. The models genuinely run on the Neural Engine.
- **Offline operation**: the monitor needs no network; it's a pure local inference+power loop.

## File map
- `scripts/field_monitor_ane.py` — real monitor (sudo, powermetrics combined-power delta)
- `field_data/ane_telemetry.csv` — telemetry output (360 rows, 3 models)
- `models/coreml_native_real/*.mlpackage` — the ANE models being driven
- `research/ane-real-weights-comparison.md` — latency cross-machine context

## Remaining work (if exact ANE joules are required)
- Try a newer macOS / `powermetrics` build where the `ane_power` sampler populates (Tahoe regression).
- Use a physical ANE power instrument (not available here).
- Or accept the CPU_ONLY-vs-ANE 6.3 W delta as the energy-efficiency proof (recommended).
