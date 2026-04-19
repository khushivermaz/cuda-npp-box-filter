#!/usr/bin/env bash
# run.sh — Generate test images and run the CUDA NPP box filter processor

set -e

echo "=== Generating test images ==="
python3 generate_images.py

echo ""
echo "=== Running CUDA NPP Box Filter ==="
./box_filter.exe -i input -o output -w 5 -H 5 -n 20

echo ""
echo "=== Done. Check the output/ directory for results ==="
