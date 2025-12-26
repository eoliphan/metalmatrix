# Metal Matrix Project Overview

## Purpose
Metal Matrix is a high-performance core.matrix backend using Apple Accelerate framework (BLAS/LAPACK) via Java 21+ Foreign Function & Memory (FFM) API. The goal is building an OSX/Metal implementation of core.matrix for fast linear algebra operations.

## Tech Stack
- **Language:** Clojure 1.12.0 + Java 21+
- **Build System:** Clojure CLI with deps.edn + tools.build
- **Native Interop:** Java 21 FFM API (preview in 21, final in 22+)
- **Native Libraries:** Apple Accelerate framework (BLAS, LAPACK, vDSP, vForce)
- **Testing:** Kaocha with test.check for property-based testing
- **Dependencies:** core.matrix, vectorz-clj, insn (bytecode gen), byte-buddy

## Architecture Layers
1. Clojure API (core.matrix protocols)
2. Protocol implementations (metalmatrix.impl.*)
3. Native bridge (metalmatrix.native.*)
4. Java FFM utilities (mm.ffi.*)
5. C bridge (libaccelbridge.dylib)
6. Apple Accelerate framework

## Key Design Decisions
- Column-major memory layout (BLAS/LAPACK native format)
- Shared arenas for thread safety
- Views for slicing operations
- LP64 (32-bit) LAPACK integers initially
