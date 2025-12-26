#!/bin/bash
#
# generate-bindings.sh
#
# Generates Java FFM bindings from C header files using jextract.
#
# ==============================================================================
# WHAT IS JEXTRACT?
# ==============================================================================
# jextract is a tool that mechanically generates Java bindings from C headers.
# It uses the Java Foreign Function & Memory (FFM) API to create type-safe
# Java interfaces for calling native code.
#
# ==============================================================================
# INSTALLING JEXTRACT
# ==============================================================================
# 1. Download jextract from: https://jdk.java.net/jextract/
#    - Select the build matching your JDK version and OS
#    - For macOS ARM64 (Apple Silicon): jextract-22-jdk22-macos-aarch64.tar.gz
#    - For macOS x64 (Intel): jextract-22-jdk22-macos-x64.tar.gz
#
# 2. Extract the archive:
#    tar -xzf jextract-22-*.tar.gz
#
# 3. Add to your PATH (add to ~/.zshrc or ~/.bashrc):
#    export PATH="/path/to/jextract-22/bin:$PATH"
#
# 4. Verify installation:
#    jextract --version
#
# ==============================================================================
# WHAT THE GENERATED BINDINGS PROVIDE
# ==============================================================================
# The generated Java classes include:
#
# For accelbridge.h:
#   - org.accelbridge.accelbridge_h - Main class with static methods:
#       - helloworld() - Prints hello world
#       - vectorvector_product(MemorySegment a, MemorySegment b, int dim) - Dot product
#
# For CBLAS (optional):
#   - org.accelbridge.cblas_h - BLAS function bindings
#   - cblas_ddot, cblas_dgemm, etc. for high-performance linear algebra
#
# ==============================================================================
# USING THE GENERATED BINDINGS
# ==============================================================================
# 1. Add the generated sources to your classpath
# 2. Import the generated classes:
#    import org.accelbridge.accelbridge_h;
# 3. Use with Arena for memory management:
#
#    try (Arena arena = Arena.ofConfined()) {
#        MemorySegment a = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, 1.0, 2.0, 3.0);
#        MemorySegment b = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, 4.0, 5.0, 6.0);
#        double result = accelbridge_h.vectorvector_product(a, b, 3);
#        System.out.println("Dot product: " + result);  // 32.0
#    }
#
# ==============================================================================

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
HEADER_FILE="${PROJECT_ROOT}/src/c/accelbridge.h"
OUTPUT_DIR="${PROJECT_ROOT}/src/java"
PACKAGE_NAME="org.accelbridge"
LIBRARY_NAME="accelbridge"

# CBLAS header location on macOS
CBLAS_HEADER="/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Headers/cblas.h"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

usage() {
    cat << EOF
Usage: $(basename "$0") [OPTIONS]

Generate Java FFM bindings from C header files using jextract.

OPTIONS:
    -h, --help          Show this help message
    -o, --output DIR    Output directory (default: ${OUTPUT_DIR})
    -p, --package NAME  Package name (default: ${PACKAGE_NAME})
    --cblas             Also generate CBLAS bindings from Accelerate framework
    --dry-run           Show what would be done without executing

EXAMPLES:
    $(basename "$0")                    # Generate accelbridge bindings
    $(basename "$0") --cblas            # Also generate CBLAS bindings
    $(basename "$0") -o ./gen-src       # Custom output directory

EOF
}

check_jextract() {
    if ! command -v jextract &> /dev/null; then
        print_error "jextract is not installed or not in PATH"
        echo ""
        echo "To install jextract:"
        echo ""
        echo "1. Download from: https://jdk.java.net/jextract/"
        echo "   - For macOS ARM64: jextract-22-jdk22-macos-aarch64.tar.gz"
        echo "   - For macOS x64:   jextract-22-jdk22-macos-x64.tar.gz"
        echo ""
        echo "2. Extract and add to PATH:"
        echo "   tar -xzf jextract-22-*.tar.gz"
        echo "   export PATH=\"\$HOME/jextract-22/bin:\$PATH\""
        echo ""
        echo "3. Add the export to your ~/.zshrc or ~/.bashrc for persistence"
        echo ""
        exit 1
    fi

    print_success "jextract found: $(command -v jextract)"
    jextract --version
}

check_header_file() {
    if [[ ! -f "$HEADER_FILE" ]]; then
        print_error "Header file not found: $HEADER_FILE"
        echo "Please ensure accelbridge.h exists in src/c/"
        exit 1
    fi
    print_success "Header file found: $HEADER_FILE"
}

check_library() {
    local lib_path="${PROJECT_ROOT}/src/c/lib${LIBRARY_NAME}.dylib"
    if [[ ! -f "$lib_path" ]]; then
        print_warning "Native library not found: $lib_path"
        echo "To compile the library, run from src/c/:"
        echo "  clang -shared -o libaccelbridge.dylib accelbridge.c -framework Accelerate -DACCELERATE_NEW_LAPACK"
        echo ""
    else
        print_success "Native library found: $lib_path"
    fi
}

generate_accelbridge_bindings() {
    local dry_run=$1

    print_info "Generating bindings for accelbridge.h..."

    local cmd=(
        jextract
        --target-package "${PACKAGE_NAME}"
        --output "${OUTPUT_DIR}"
        --library "${LIBRARY_NAME}"
        --header-class-name "accelbridge_h"
        "${HEADER_FILE}"
    )

    echo "Command: ${cmd[*]}"

    if [[ "$dry_run" != "true" ]]; then
        mkdir -p "${OUTPUT_DIR}"
        "${cmd[@]}"
        print_success "Generated bindings in: ${OUTPUT_DIR}/$(echo $PACKAGE_NAME | tr '.' '/')/"
    else
        print_info "(dry-run) Would generate bindings"
    fi
}

generate_cblas_bindings() {
    local dry_run=$1

    if [[ ! -f "$CBLAS_HEADER" ]]; then
        print_error "CBLAS header not found: $CBLAS_HEADER"
        echo "Ensure Xcode Command Line Tools are installed:"
        echo "  xcode-select --install"
        return 1
    fi

    print_info "Generating bindings for CBLAS..."

    # Get the SDK path for include directories
    local sdk_path
    sdk_path=$(xcrun --show-sdk-path 2>/dev/null || echo "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")

    local cmd=(
        jextract
        --target-package "${PACKAGE_NAME}.cblas"
        --output "${OUTPUT_DIR}"
        --library "Accelerate"
        --header-class-name "cblas_h"
        -I "${sdk_path}/usr/include"
        "${CBLAS_HEADER}"
    )

    echo "Command: ${cmd[*]}"

    if [[ "$dry_run" != "true" ]]; then
        mkdir -p "${OUTPUT_DIR}"
        "${cmd[@]}"
        print_success "Generated CBLAS bindings in: ${OUTPUT_DIR}/$(echo $PACKAGE_NAME | tr '.' '/')/cblas/"
    else
        print_info "(dry-run) Would generate CBLAS bindings"
    fi
}

# Parse arguments
GENERATE_CBLAS=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage
            exit 0
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -p|--package)
            PACKAGE_NAME="$2"
            shift 2
            ;;
        --cblas)
            GENERATE_CBLAS=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Main execution
echo "=============================================="
echo "  Metal Matrix - Java Binding Generator"
echo "=============================================="
echo ""

check_jextract
echo ""

check_header_file
check_library
echo ""

print_info "Output directory: ${OUTPUT_DIR}"
print_info "Package name: ${PACKAGE_NAME}"
echo ""

generate_accelbridge_bindings "$DRY_RUN"

if [[ "$GENERATE_CBLAS" == "true" ]]; then
    echo ""
    generate_cblas_bindings "$DRY_RUN"
fi

echo ""
echo "=============================================="
print_success "Binding generation complete!"
echo ""
echo "Next steps:"
echo "1. Compile the generated Java sources"
echo "2. Ensure libaccelbridge.dylib is in your library path"
echo "3. Run with: java --enable-preview --enable-native-access=ALL-UNNAMED ..."
echo "=============================================="
