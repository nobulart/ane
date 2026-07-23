#!/bin/bash
# Run CoreML conversion using Homebrew Python 3.10, bypassing any virtualenv confusions

set -e

BRUN_PYTHON="/opt/homebrew/bin/python3.10"
SCRIPT="scripts/convert_lightweight_gcn.py"

echo "Using $BRUN_PYTHON to run $SCRIPT"

# Ensure we have the correct DYLD_LIBRARY_PATH for coremltools when calling from script
export DYLD_LIBRARY_PATH="/opt/homebrew/lib:/usr/local/lib:${DYLD_LIBRARY_PATH:-}"

"$BRUN_PYTHON" "$SCRIPT" "$@"
