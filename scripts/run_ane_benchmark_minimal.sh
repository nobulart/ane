#!/usr/bin/env bash
set -e

PROJECT_ROOT="/Users/craig/src/ANE"
LOG_DIR="/tmp/ane_benchmarks"
mkdir -p "$LOG_DIR"

echo "=== Minimal ANE Benchmark Runner (No Pre-existing Data Required) ==="
echo "Target: $PROJECT_ROOT"
echo "$(date)" 

cd "$PROJECT_ROOT/training/training_dynamic" || exit 1

# Build if needed
if [ ! -f "./train" ]; then
    echo "Building stories110m..."
    make MODEL=stories110m || (echo "BUILD FAILED"; cat Makefile)
fi

LOGNAME="ane_minimal_bench_$(date +%Y%m%d_%H%M%S).log"
echo "Running minimal benchmark using synthetic/scratch data for 20 steps..."
./train --scratch 20 | tee "$LOG_DIR/$LOGNAME" || true

exit_code=$?
echo ""
echo "Exit code: $exit_code"

if [ $exit_code -eq 0 ]; then
    echo "=== Minimal Benchmark Results ==="
    
    # Extract key metrics using regex parsing (like dashboard.py does)
    grep -E "ms/step|ANE TFLOPS|Utilization|% of peak|Efficiency Report|Total steps:20|Wall time:" "$LOG_DIR/$LOGNAME" || echo "No benchmark markers found. Check full log."
    
    # Try to see if the program runs at least 1 step (critical success criterion)
    grep -E "Training from scratch|Cannot open|FLOPs/step" "$LOG_DIR/$LOGNAME" || echo "Unexpected: no training indicators in output."
    
    echo ""
    echo "=== Minimal Benchmark completed at $(date) ===" 
else
    tail -50 "$LOG_DIR/$LOGNAME"
    echo "Minimal benchmark failed with exit code $exit_code. Check log for errors:"
fi

echo "---" >> /Users/craig/workspace/projects/ANE/logs/minimal_bench_$(uname).log 2>/dev/null || true
find /Users/craig/workspace/projects/ANE -name "*.md" -type f | xargs grep -l "minimal benchmark verified" > /dev/null 2>&1 && echo "already verified" ?
