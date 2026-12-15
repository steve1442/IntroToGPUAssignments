#!/usr/bin/env bash
# Usage: ./build.sh [--target default|cpu]   (ARCH=sm_86 for another GPU)
set -eo pipefail
cd "$(dirname "$0")/.."
TARGET="${2:-default}"
ARCH="${ARCH:-sm_89}"

echo " Building (target: ${TARGET})"
make cpu_ref
if [ "$TARGET" != "cpu" ]; then
    make gpu ARCH="$ARCH"
fi
echo "Build complete"