#!/usr/bin/env bash

set -e

PROJECT_ROOT="/Users/craig/src/ANE/training"
LOG_DIR="/tmp/ane_benchmarks"
mkdir -p "$LOG_DIR"

# Download training data if missing
if [ ! -f "$PROJECT_ROOT/tinystories_data00.bin" ]; then
    echo "Downloading training data..."
    cd "$PROJECT_ROOT" && bash download_data.sh || true
fi

cd "$PROJECT_ROOT/training_dynamic" || exit 1

LOGFILE="$LOG_DIR/ane_bench_$(date +%s).log"

if [ -f "./train" ]; then
    echo "Running benchmark for stories110m (20 steps)..."
    ./train --scratch 20 | tee "$LOGFILE" || true
    echo ""
    echo "Exit code: $?"
    
    echo "=== Results ==="
    grep -E "ms/step|ANE TFLOPS|Utilization|Efficiency Report" "$LOGFILE" || echo "No benchmark results captured yet. Check log for full output."
else
    echo "Train binary not found. Build first:"
    echo "make clean && make MODEL=stories110m"
fi
