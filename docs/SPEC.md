# Metal Matrix Specification

A high-performance core.matrix backend using Apple Accelerate framework and Java 21+ FFM API.

## Overview

Metal Matrix provides a native macOS implementation of the [core.matrix](https://github.com/mikera/core.matrix) API, leveraging:
- **Apple Accelerate Framework** - BLAS, LAPACK, vDSP, vForce
- **Java 21+ FFM API** - Foreign Function & Memory API for native interop
- **Future: Metal GPU** - GPU acceleration via Metal Performance Shaders

## Implementation Status

| Phase | Status | Description |
|-------|--------|-------------|
| [Phase 0](phases/phase-0-foundation.md) | **Complete** | Foundation & Test Infrastructure |
| [Phase 1](phases/phase-1-mvp.md) | Not Started | MVP - Core Protocols |
| [Phase 2](phases/phase-2-standard-ops.md) | Not Started | Standard Operations |
| [Phase 3](phases/phase-3-linear-algebra.md) | Not Started | Full Linear Algebra |
| [Phase 4](phases/phase-4-data-types.md) | Not Started | Data Type Extensions |
| [Phase 5](phases/phase-5-metal-gpu.md) | Not Started | Metal GPU Integration |

## Architecture

```
┌──────────────────────────────────────────────────────┐
│              Clojure API Layer                        │
│  (clojure.core.matrix API, operators namespace)       │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────┴──────────────────────────────┐
│           Protocol Implementation Layer               │
│  (metalmatrix.impl.* - deftype + extend-protocol)     │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────┴──────────────────────────────┐
│              Native Bridge Layer                      │
│  (metalmatrix.native.* - FFM downcall handles)        │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────┴──────────────────────────────┐
│          Java FFM Utility Layer                       │
│  (mm.ffi.* - Arena management, type helpers)          │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────┴──────────────────────────────┐
│           C Bridge Layer (libaccelbridge)             │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────┴──────────────────────────────┐
│        Apple Accelerate Framework                     │
│  (BLAS, LAPACK, vDSP, vForce)                        │
└──────────────────────────────────────────────────────┘
```

## Requirements

- **Java 21+** (FFM API - preview in 21, final in 22+)
- **macOS** (Accelerate framework)
- **Clojure 1.12.0+**

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Memory Layout | Column-major | BLAS/LAPACK native format |
| Arena Type | Shared | Multi-threaded safety |
| Slicing | Views | Memory efficient |
| Error Handling | Exceptions | Fail-fast with ex-info |
| LAPACK Integers | LP64 (32-bit) | Standard, add ILP64 later |

## Quick Reference

### Build Commands

```bash
# Compile Java sources
clj -T:build compile-java

# Run tests
clj -M:test

# Start REPL with dev sources
clj -A:dev
```

### Usage

```clojure
(require '[clojure.core.matrix :as m])
(require '[metalmatrix.core])

(m/set-current-implementation :accelerate)

(def A (m/matrix [[1 2] [3 4]]))
(def B (m/matrix [[5 6] [7 8]]))

(m/mmul A B)  ; Matrix multiplication via cblas_dgemm
```
