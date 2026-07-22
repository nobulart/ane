#!/usr/bin/env bash
set -e
PROJECT_ROOT="/Users/craig/src/ANE/training"
LOG_DIR="/tmp/ane_benchmarks"
mkdir -p "$LOG_DIR"

# Ensure data exists
cd "$PROJECT_ROOT" || exit 1
if [ ! -f "tinystories_data00.bin" ]; then
    echo "Downloading training data (can take minutes on slow connection)..."
    bash download_data.sh 2>&1 | head -80
fi

# Build in dynamic mode if needed
cd "$PROJECT_ROOT/training_dynamic" || exit 1
if [ ! -f "./train" ]; then
    echo "Building for stories110m..."
    make MODEL=stories110m || (echo "BUILD FAILED"; cat Makefile)
fi

# Run benchmark with proper logging to file
LOGNAME="ane_bench_$(date +%Y%m%d_%H%M%S).log"
cd "$PROJECT_ROOT/training_dynamic" || exit 1
./train --scratch 20 2>&1 | tee "$LOG_DIR/$LOGNAME"
echo "=== Benchmark completed ==="
echo ""

# Extract key metrics immediately
grep -E "ms/step|ANE TFLOPS|Utilization|% of peak" "$LOG_DIR/$LOGNAME" || echo "No benchmark markers found. Full log in $LOG_DIR/$LOGNAME"
