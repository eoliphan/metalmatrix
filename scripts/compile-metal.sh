#!/bin/bash
# Compile Metal shaders for metalmatrix
#
# This script compiles .metal shader files to .metallib format
# for use with the Metal framework at runtime.
#
# Usage: ./scripts/compile-metal.sh
#
# Requirements:
# - macOS with Xcode Command Line Tools installed
# - xcrun with Metal compiler available

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

METAL_SRC="$PROJECT_ROOT/src/metal"
METAL_OUT="$PROJECT_ROOT/resources/metal"

echo "Metal Shader Compilation"
echo "========================"
echo "Source directory: $METAL_SRC"
echo "Output directory: $METAL_OUT"
echo ""

# Check if source directory exists
if [ ! -d "$METAL_SRC" ]; then
    echo "Error: Metal source directory not found: $METAL_SRC"
    exit 1
fi

# Create output directory
mkdir -p "$METAL_OUT"

# Check if xcrun is available
if ! command -v xcrun &> /dev/null; then
    echo "Error: xcrun not found. Please install Xcode Command Line Tools."
    echo "Run: xcode-select --install"
    exit 1
fi

# Check if Metal compiler is available
if ! xcrun -sdk macosx metal --version &> /dev/null; then
    echo "Error: Metal compiler not found."
    echo "Please ensure Xcode Command Line Tools are properly installed."
    exit 1
fi

# Count shader files
SHADER_COUNT=$(find "$METAL_SRC" -name "*.metal" -type f | wc -l | tr -d ' ')
if [ "$SHADER_COUNT" -eq 0 ]; then
    echo "Warning: No .metal files found in $METAL_SRC"
    exit 0
fi

echo "Found $SHADER_COUNT shader file(s) to compile"
echo ""

# Compile each .metal file
COMPILED=0
for metal_file in "$METAL_SRC"/*.metal; do
    if [ -f "$metal_file" ]; then
        name=$(basename "$metal_file" .metal)
        echo "Compiling $name.metal..."

        # Compile to AIR (Apple Intermediate Representation)
        xcrun -sdk macosx metal -c "$metal_file" -o "$METAL_OUT/$name.air"

        # Create Metal library
        xcrun -sdk macosx metallib "$METAL_OUT/$name.air" -o "$METAL_OUT/$name.metallib"

        # Clean up intermediate file
        rm "$METAL_OUT/$name.air"

        echo "  -> $METAL_OUT/$name.metallib"
        COMPILED=$((COMPILED + 1))
    fi
done

echo ""
echo "Done! Compiled $COMPILED shader(s) successfully."
echo ""
echo "Compiled libraries:"
ls -la "$METAL_OUT"/*.metallib 2>/dev/null || echo "  (none found)"
