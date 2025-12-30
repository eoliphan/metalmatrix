# MetalMatrix

Fast matrix library for Clojure on macOS, leveraging Apple's Accelerate framework (CPU BLAS/LAPACK) and Metal Performance Shaders (GPU) for high-performance numerical computing.

Designed as a drop-in [core.matrix](https://github.com/mikera/core.matrix) implementation, providing:

- **Accelerate backend** (`:accelerate`) - CPU-based BLAS/LAPACK via Apple's Accelerate framework
- **Metal backend** (`:metal`) - GPU-accelerated matrix operations via Metal Performance Shaders

## Performance

MetalMatrix provides significant performance improvements over pure-Java implementations:

| Matrix Size | Vectorz | Accelerate | Metal GPU | Accel vs Vectorz | Metal vs Accel |
|-------------|---------|------------|-----------|------------------|----------------|
| 64x64       | 0.13ms  | 0.02ms     | -         | **7x**           | -              |
| 256x256     | 6.7ms   | 0.13ms     | 0.20ms    | **51x**          | 0.65x          |
| 512x512     | 67ms    | 0.53ms     | 0.33ms    | **126x**         | **1.6x**       |
| 1024x1024   | 590ms   | 3.5ms      | 0.57ms    | **169x**         | **6x**         |
| 2048x2048   | -       | 25ms       | 2.1ms     | -                | **12x**        |
| 4096x4096   | -       | 190ms      | 16ms      | -                | **12x**        |

*GPU times are compute-only; transfer overhead adds ~20-100ms per operation.*

## Requirements

- **macOS** 10.14 (Mojave) or later
- **Java 21+** (uses Foreign Function & Memory API)
- Any Mac with Metal support (2012 or later)

## Installation

Add to your `deps.edn`:

```clojure
{:deps {io.github.yourorg/metalmatrix {:git/sha "..."}}}
```

Or for local development:

```clojure
{:deps {metalmatrix {:local/root "/path/to/metalmatrix"}}}
```

## Quick Start

### Using Accelerate (CPU)

```clojure
(require '[metalmatrix.core])
(require '[clojure.core.matrix :as m])
(require '[clojure.core.matrix.operators :as ops])

;; Set Accelerate as the default implementation
(m/set-current-implementation :accelerate)

;; Create matrices using core.matrix API
(def A (m/matrix [[1 2] [3 4]]))
(def B (m/matrix [[5 6] [7 8]]))

;; Matrix multiplication (uses Accelerate BLAS)
(m/mmul A B)
;; => #AccelerateMatrix[2x2 :column-major]
;;    [[19.0 22.0]
;;     [43.0 50.0]]

;; Element-wise operations
(ops/+ A B)    ; Addition
(ops/* A 2)    ; Scalar multiply
(m/transpose A) ; Transpose
```

### Using Metal (GPU)

```clojure
(require '[metalmatrix.core-metal])
(require '[clojure.core.matrix :as m])

;; Check if Metal is available
(metalmatrix.core-metal/metal-available?)
;; => true

;; Set Metal as the default implementation
(m/set-current-implementation :metal)

;; Create GPU-resident matrices
(def A (m/matrix [[1 2 3] [4 5 6]]))
(def B (m/matrix [[7 8] [9 10] [11 12]]))

;; Matrix multiply uses MPS on GPU
(m/mmul A B)
;; => #MetalMatrix[2x2 :gpu]
;;    [[58.0 64.0]
;;     [139.0 154.0]]
```

### Automatic Backend Selection

```clojure
(require '[metalmatrix.dispatch :as dispatch])

;; Use automatic dispatch based on matrix size
(dispatch/auto-mmul A B)  ; Chooses GPU or CPU based on size

;; Configure threshold (default: 10000 elements)
(dispatch/set-gpu-threshold! 50000)

;; Force a specific backend
(dispatch/with-backend :gpu
  (m/mmul large-A large-B))
```

## Implementations

### `:accelerate` - CPU Backend

Double-precision (float64) implementation using Apple's Accelerate framework:

- **BLAS Level 1-3**: Vector and matrix operations (ddot, dgemv, dgemm)
- **LAPACK**: Linear algebra (LU, QR, SVD, Cholesky, Eigendecomposition)
- Full core.matrix protocol support
- Column-major storage (BLAS convention)

```clojure
(require '[metalmatrix.core])
(m/set-current-implementation :accelerate)

;; Linear algebra operations
(m/inverse A)
(m/det A)
(m/solve A b)
```

### `:accelerate-float` - Single Precision CPU

Float32 version for memory-constrained applications:

```clojure
(m/set-current-implementation :accelerate-float)
```

### `:accelerate-complex` - Complex Numbers

Complex double-precision matrices:

```clojure
(require '[metalmatrix.core])
(m/set-current-implementation :accelerate-complex)

;; Complex numbers as [real imag] pairs
(def C (m/matrix [[[1 2] [3 4]]    ; (1+2i) (3+4i)
                  [[5 6] [7 8]]])) ; (5+6i) (7+8i)
```

### `:metal` - GPU Backend

Float32 GPU implementation using Metal Performance Shaders (MPS):

- GPU-accelerated GEMM, GEMV, SoftMax, TopK
- Automatic data transfer management
- Buffer pooling for efficiency
- Row-major storage (MPS convention)

```clojure
(require '[metalmatrix.core-metal])
(m/set-current-implementation :metal)

;; Large matrices benefit most from GPU
(def large-A (m/identity-matrix :metal 2048))
(def large-B (m/matrix (vec (repeat 2048 (vec (repeat 2048 1.0))))))
(time (m/mmul large-A large-B))
;; "Elapsed time: 2.1 msec" (vs 25ms on CPU)
```

## CPU/GPU Transfer

```clojure
(require '[metalmatrix.transfer :as transfer])

;; Transfer CPU matrix to GPU
(def cpu-matrix (m/matrix :accelerate [[1 2] [3 4]]))
(def gpu-matrix (transfer/to-metal cpu-matrix))

;; Transfer GPU result back to CPU
(def result (m/mmul gpu-matrix gpu-matrix))
(def cpu-result (transfer/to-cpu result))
```

## JVM Configuration

MetalMatrix requires Java 21+ with Foreign Function Memory access enabled:

```clojure
;; deps.edn
{:aliases
 {:dev {:jvm-opts ["--enable-preview"
                   "--enable-native-access=ALL-UNNAMED"]}}}
```

Run with:

```bash
clj -J--enable-preview -J--enable-native-access=ALL-UNNAMED -M:dev
```

## API Reference

### Matrix Construction

| Function | Description |
|----------|-------------|
| `(m/matrix data)` | Create matrix from nested vectors |
| `(m/new-matrix impl rows cols)` | Create zero-filled matrix |
| `(m/identity-matrix impl n)` | Create identity matrix |
| `(m/new-vector impl n)` | Create zero-filled vector |

### Basic Operations

| Function | Description |
|----------|-------------|
| `(m/mmul A B)` | Matrix multiplication |
| `(m/add A B)` | Element-wise addition |
| `(m/sub A B)` | Element-wise subtraction |
| `(m/scale A k)` | Scalar multiplication |
| `(m/transpose A)` | Matrix transpose |

### Linear Algebra (Accelerate only)

| Function | Description |
|----------|-------------|
| `(m/inverse A)` | Matrix inverse |
| `(m/det A)` | Determinant |
| `(m/solve A b)` | Solve Ax = b |
| `(la/lu A)` | LU decomposition |
| `(la/qr A)` | QR decomposition |
| `(la/svd A)` | Singular value decomposition |
| `(la/cholesky A)` | Cholesky decomposition |
| `(la/eigen A)` | Eigendecomposition |

### Element Access

| Function | Description |
|----------|-------------|
| `(m/mget A i j)` | Get element |
| `(m/mset A i j v)` | Set element (immutable) |
| `(m/mset! A i j v)` | Set element (mutable) |
| `(m/eseq A)` | Sequence of elements |

## Precision Notes

- **Accelerate**: Uses float64 (double precision)
- **Metal**: Uses float32 (single precision - Metal hardware limitation)

When transferring from Accelerate to Metal, precision is reduced from ~15 decimal digits to ~7 decimal digits.

## Building

```bash
# Compile Java sources (required before REPL use)
clj -T:build compile-java

# Compile Metal shaders (optional, for custom kernels)
./scripts/compile-metal.sh

# Run tests
clj -M:test
```

## Documentation

- [Metal Usage Guide](docs/guides/metal-usage.md)
- [Metal Troubleshooting](docs/guides/metal-troubleshooting.md)
- [Phase Documentation](docs/phases/)

## Benchmarking

```bash
# Run benchmark suite
clj -M:benchmark

# Three-way comparison (Vectorz vs Accelerate vs Metal)
clj -M:benchmark --three-way --ops mmul

# Metal-specific benchmarks
clj -M:metal-benchmark --suite gemm
```

## License

Copyright (c) 2024-2025. Distributed under the Eclipse Public License 1.0.

## Acknowledgments

- [core.matrix](https://github.com/mikera/core.matrix) - The matrix API this library implements
- [vectorz-clj](https://github.com/mikera/vectorz-clj) - Inspiration for the implementation pattern
- Apple's [Accelerate](https://developer.apple.com/documentation/accelerate) and [Metal Performance Shaders](https://developer.apple.com/documentation/metalperformanceshaders) frameworks
