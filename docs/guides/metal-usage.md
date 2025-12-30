# Metal GPU Usage Guide

This guide covers GPU-accelerated matrix operations in MetalMatrix using Apple Metal.

## Table of Contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Quick Start](#quick-start)
4. [Configuration Options](#configuration-options)
5. [Creating GPU Matrices](#creating-gpu-matrices)
6. [CPU/GPU Transfer](#cpugpu-transfer)
7. [Automatic Dispatch](#automatic-dispatch)
8. [Async Operations](#async-operations)
9. [Pipeline Optimization](#pipeline-optimization)
10. [Buffer Pooling](#buffer-pooling)
11. [Performance Characteristics](#performance-characteristics)
12. [Examples](#examples)
13. [Integration with core.matrix](#integration-with-corematrix)
14. [Troubleshooting](#troubleshooting)

---

## Overview

MetalMatrix provides GPU-accelerated matrix operations using Apple Metal and Metal Performance Shaders (MPS). This enables significant performance improvements for large matrix computations by offloading work to the GPU.

### What Metal GPU Acceleration Provides

- **Matrix Multiplication (GEMM)**: High-performance matrix multiply via MPSMatrixMultiplication
- **Matrix-Vector Multiplication (GEMV)**: Efficient matrix-vector products
- **Element-wise Operations**: add, sub, mul, div, scale, negate, abs, sqrt, exp, log
- **ML Operations**: softmax, top-k selection
- **Decompositions**: LU, Cholesky (with triangular solvers)

### When to Use GPU vs CPU

| Matrix Size | Recommended Backend | Reason |
|-------------|---------------------|--------|
| < 5,000 elements | CPU | GPU overhead exceeds computation time |
| 5,000 - 10,000 | Context-dependent | GEMM benefits from GPU; simpler ops use CPU |
| > 10,000 elements | GPU | Computation time dominates transfer overhead |
| Batch operations | GPU | Amortized transfer cost across many ops |

### Compatibility Requirements

- macOS with Metal support (macOS 10.14 Mojave or later)
- Any Mac with Metal-capable GPU:
  - Apple Silicon (M1, M2, M3, M4 series)
  - Intel Macs with discrete or integrated Metal GPUs
  - Metal 2.0+ recommended for best performance

---

## Requirements

### System Requirements

- **Operating System**: macOS 10.14 (Mojave) or later
- **Hardware**: Any Mac with Metal support
- **Java**: Java 21 or later (uses Foreign Function & Memory API)

### JVM Flags

MetalMatrix uses Java 21's Foreign Function & Memory (FFM) API. Add these flags to your JVM startup:

```bash
--enable-native-access=ALL-UNNAMED
--enable-preview
```

For Clojure CLI (deps.edn):

```clojure
{:aliases
 {:dev {:jvm-opts ["--enable-native-access=ALL-UNNAMED"
                   "--enable-preview"]}}}
```

For leiningen (project.clj):

```clojure
:jvm-opts ["--enable-native-access=ALL-UNNAMED"
           "--enable-preview"]
```

### Checking Metal Availability

```clojure
(require '[metalmatrix.dispatch :as dispatch])

;; Check if Metal is available
(dispatch/metal-available?)
;; => true

;; Get device information
(dispatch/get-device-info)
;; => {:name "Apple M1 Pro"
;;     :max-buffer-length 17179869184
;;     :recommended-max-working-set 22906675200}
```

---

## Quick Start

### Basic Matrix Multiplication

```clojure
(require '[metalmatrix.impl.metal :as metal]
         '[metalmatrix.metal.mps :as mps]
         '[metalmatrix.dispatch :as dispatch])

;; Create GPU matrices
(def a (metal/->metal-matrix [[1.0 2.0]
                               [3.0 4.0]]))
(def b (metal/->metal-matrix [[5.0 6.0]
                               [7.0 8.0]]))

;; Using MPS for matrix multiply
(def device (dispatch/get-device))
(def queue (dispatch/get-queue))

(mps/matrix-multiply device queue
                     [[1.0 2.0] [3.0 4.0]]
                     [[5.0 6.0] [7.0 8.0]])
;; => [[19.0 22.0] [43.0 50.0]]
```

### Automatic Backend Selection

```clojure
(require '[metalmatrix.dispatch :as dispatch])

;; Let the system choose GPU or CPU based on matrix size
(dispatch/auto-mmul [[1 2] [3 4]]
                    [[5 6] [7 8]])
;; Uses CPU for small matrices

;; Large matrices automatically use GPU
(let [large-a (vec (for [_ (range 200)]
                     (vec (for [_ (range 200)]
                            (rand)))))
      large-b (vec (for [_ (range 200)]
                     (vec (for [_ (range 200)]
                            (rand)))))]
  (dispatch/auto-mmul large-a large-b))
;; Uses GPU (40000 elements > threshold)
```

---

## Configuration Options

### GPU Threshold

The `*gpu-threshold*` dynamic var controls when operations use GPU vs CPU:

```clojure
(require '[metalmatrix.dispatch :as dispatch])

;; Get current threshold (default: 10000 elements)
(dispatch/get-gpu-threshold)
;; => 10000

;; Set threshold globally
(dispatch/set-gpu-threshold! 50000)

;; Or use scoped threshold
(dispatch/with-threshold 5000
  (dispatch/auto-mmul a b))  ; Uses GPU for 5000+ elements
```

### Operation-Specific Thresholds

Different operations have multipliers applied to the base threshold:

| Operation | Multiplier | Effective Threshold (default) |
|-----------|------------|-------------------------------|
| GEMM      | 0.5        | 5,000 elements |
| Add/Sub   | 1.0        | 10,000 elements |
| Scale     | 1.2        | 12,000 elements |

GEMM benefits from GPU at smaller sizes because it's compute-intensive.

### Buffer Pool Configuration

```clojure
(require '[metalmatrix.metal.pool :as pool])

;; Dynamic vars for pool configuration
*max-pool-size-bytes*    ; Default: 256MB
*max-buffers-per-size*   ; Default: 8
*buffer-ttl-ms*          ; Default: 30000 (30 seconds)

;; Configure pool
(pool/configure-pool!
  :max-pool-size-bytes (* 512 1024 1024)  ; 512MB
  :max-buffers-per-size 16
  :buffer-ttl-ms 60000)

;; Get pool statistics
(pool/pool-stats)
;; => {:total-bytes 123456
;;     :bucket-count 4
;;     :buffer-count 12
;;     :hit-rate 0.95
;;     :hits 190
;;     :misses 10
;;     ...}
```

### Alignment Settings

Matrix alignment can improve GPU performance:

```clojure
(require '[metalmatrix.metal.alignment :as align])

;; Constants
align/simd-width      ; => 8 (elements per SIMD group)
align/row-alignment   ; => 256 (bytes per row alignment)
align/cache-line-size ; => 64 (CPU cache line size)

;; Auto-pad threshold (minimum size where padding helps)
(binding [align/*auto-pad-threshold* [32 32]]
  (metal/->metal-matrix data :align? true))

;; Check optimal dimensions for a matrix
(align/dimensions-info 100 100)
;; => {:original {:rows 100 :cols 100}
;;     :optimal {:rows 104 :cols 104 :row-bytes 512}
;;     :needs-padding? true
;;     :would-pad? true
;;     :penalty 0.03
;;     :padding-overhead {:extra-rows 4 :extra-cols 4 ...}}
```

---

## Creating GPU Matrices

### From Nested Vectors

```clojure
(require '[metalmatrix.impl.metal :as metal])

;; Basic creation
(def m (metal/->metal-matrix [[1.0 2.0 3.0]
                               [4.0 5.0 6.0]]))

;; With alignment for better performance
(def m (metal/->metal-matrix data :align? true))  ; default

;; Without alignment (use original dimensions)
(def m (metal/->metal-matrix data :align? false))

;; With buffer pooling for reuse
(def m (metal/->metal-matrix data :use-pool? true))
```

### Factory Functions

```clojure
;; Create zero-filled matrix
(metal/zeros 100 100)
(metal/zeros 100 100 :use-pool? true)

;; Create matrix filled with ones
(metal/ones 100 100)

;; Create identity matrix
(metal/identity-matrix 100)
(metal/identity-matrix 100 :align? true :use-pool? true)
```

### From Float Arrays

For performance-critical code, create directly from float arrays:

```clojure
(def arr (float-array [1.0 2.0 3.0 4.0 5.0 6.0]))
(def m (metal/from-float-array arr 2 3 12  ; 3 cols * 4 bytes
                               :original-rows 2
                               :original-cols 3))
```

### MetalMatrix Properties

```clojure
(def m (metal/->metal-matrix [[1.0 2.0] [3.0 4.0]]))

;; Access properties via keyword lookup
(:rows m)          ; => 2 (logical rows)
(:cols m)          ; => 2 (logical cols)
(:shape m)         ; => [2 2]
(:padded-rows m)   ; => 8 (actual GPU buffer rows)
(:padded-cols m)   ; => 8 (actual GPU buffer cols)
(:padded-shape m)  ; => [8 8]
(:size m)          ; => 4 (logical element count)
(:padded-size m)   ; => 64 (buffer element count)
(:is-padded? m)    ; => true
(:dtype m)         ; => :float32
(:row-major? m)    ; => true
(:buffer m)        ; => MemorySegment (GPU buffer)
(:device m)        ; => MemorySegment (Metal device)
```

---

## CPU/GPU Transfer

### Transfer Functions

```clojure
(require '[metalmatrix.transfer :as transfer])

;; Transfer any matrix to GPU
(def gpu-m (transfer/to-metal cpu-matrix))

;; Transfer GPU matrix to CPU (AccelerateMatrix)
(def cpu-m (transfer/to-cpu gpu-matrix))

;; Ensure matrix is on target device (no-op if already there)
(transfer/ensure-metal m)  ; Returns m if already MetalMatrix
(transfer/ensure-cpu m)    ; Returns m if already AccelerateMatrix

;; Always create a new copy
(transfer/copy-to-metal m)
(transfer/copy-to-cpu m)
```

### Type Detection

```clojure
;; Check matrix types
(transfer/metal-matrix? m)      ; Is it on GPU?
(transfer/accelerate-matrix? m) ; Is it on CPU (AccelerateMatrix)?
(transfer/gpu-matrix? m)        ; Alias for metal-matrix?
(transfer/cpu-matrix? m)        ; CPU-based matrix?

;; Get location and data type
(transfer/matrix-location m)    ; => :gpu, :cpu, or :host
(transfer/matrix-dtype m)       ; => :float32 or :float64
```

### Transfer Information

```clojure
;; Get transfer details
(transfer/transfer-info source-matrix :metal)
;; => {:source-location :cpu
;;     :destination :metal
;;     :source-dtype :float64
;;     :destination-dtype :float32
;;     :shape [100 100]
;;     :elements 10000
;;     :needs-transfer true
;;     :precision-change true
;;     :bytes-to-transfer 40000}
```

### Precision Considerations

Metal operates in float32, while AccelerateMatrix uses float64. Be aware of precision loss:

```clojure
;; Enable warnings for precision loss
(binding [transfer/*warn-on-precision-loss* true]
  (transfer/to-metal [[1e308 2e-308]]))
;; Prints warning about values outside float32 range

;; Throw on precision loss (for strict applications)
(binding [transfer/*error-on-precision-loss* true]
  (transfer/to-metal [[1e308]]))
;; Throws exception
```

---

## Automatic Dispatch

The dispatch system automatically chooses GPU or CPU based on matrix size.

### Transparent Operations

```clojure
(require '[metalmatrix.dispatch :as dispatch])

;; Matrix multiplication
(dispatch/auto-mmul a b)

;; Element-wise operations
(dispatch/auto-add a b)
(dispatch/auto-scale m 2.0)
(dispatch/auto-sub a b)
(dispatch/auto-transpose m)
```

### Force Backend Selection

```clojure
;; Force GPU usage (even for small matrices)
(dispatch/with-backend :gpu
  (dispatch/auto-mmul a b))

;; Force CPU usage (even for large matrices)
(dispatch/with-backend :cpu
  (dispatch/auto-mmul a b))
```

### Custom Thresholds

```clojure
;; Temporarily change threshold
(dispatch/with-threshold 50000
  (dispatch/auto-mmul a b))  ; Only uses GPU if >= 50000 elements
```

### Dispatch Diagnostics

```clojure
;; Get dispatch decision info
(dispatch/dispatch-info 100 100 :gemm)
;; => {:elements 10000
;;     :operation :gemm
;;     :effective-threshold 5000
;;     :selected-backend :gpu
;;     :forced-backend nil
;;     :metal-available true
;;     :has-device true
;;     :has-queue true}

;; For specific matrices
(dispatch/auto-mmul-info a b)
;; => {:operation :mmul
;;     :a-shape [100 200]
;;     :b-shape [200 50]
;;     :result-shape [100 50]
;;     :selected-backend :gpu
;;     :metal-available true
;;     :threshold 5000
;;     :elements 20000}

;; Overall backend stats
(dispatch/backend-stats)
```

---

## Async Operations

GPU operations can run asynchronously, allowing concurrent work.

### Basic Async Operations

```clojure
(require '[metalmatrix.dispatch :as dispatch])

;; Async matrix multiply - returns future
(def result-future (dispatch/async-mmul a b))

;; Do other work while GPU computes...
(process-other-data)

;; Get result (blocks if not complete)
@result-future
;; => [[19.0 22.0] [43.0 50.0]]

;; Other async operations
(def add-future (dispatch/async-add a b))
(def scale-future (dispatch/async-scale a 2.0))
```

### Batch Async Operations

```clojure
;; Execute multiple operations in parallel
(let [[r1 r2 r3] (dispatch/async-batch
                   [:mmul a b]
                   [:add c d]
                   [:scale e 2.0])]
  {:mmul @r1
   :add @r2
   :scale @r3})
```

### Wait Helpers

```clojure
;; Wait for all futures
(dispatch/await-all [f1 f2 f3])
;; => [result1 result2 result3]

;; Wait for any future (returns first completed)
(let [[idx result] (dispatch/await-any [f1 f2 f3])]
  (println "First completed at index:" idx)
  result)

;; Wait for first result only
(dispatch/await-first [f1 f2 f3])
```

### GPU Synchronization

```clojure
;; Check if GPU has pending operations
(dispatch/gpu-busy?)
;; => true/false

;; Force synchronization of all GPU work
(dispatch/sync!)
;; => number of operations that were pending
```

---

## Pipeline Optimization

For best performance with multiple operations, use the pipeline API.

### Batching Operations

```clojure
(require '[metalmatrix.metal.pipeline :as pipe]
         '[metalmatrix.dispatch :as dispatch])

(let [device (dispatch/get-device)
      queue (dispatch/get-queue)]

  ;; Execute multiple operations in single command buffer
  (pipe/with-batch ctx device queue
    (pipe/batch-mmul ctx mps-A mps-B mps-C)
    (pipe/batch-softmax ctx mps-C mps-result)))
```

### Async Batching

```clojure
;; Non-blocking batch execution
(pipe/with-batch-async ctx device queue
  (pipe/batch-mmul ctx A B C)
  (pipe/batch-gemv ctx matrix vector result))
;; Returns immediately; use await on result
```

### Operation Fusion

```clojure
;; Fused multiply-add: C = alpha * A * B + beta * C
(pipe/fused-mmul-add ctx A B C result
  :alpha 1.0
  :beta 0.0)

;; ML forward pass fusion: mmul + bias + activation
(pipe/fused-mmul-bias-activation ctx A B bias result :softmax)
```

### Pipeline Stages

```clojure
;; Create multi-stage pipeline
(let [p (pipe/pipeline device queue)]
  (-> p
      (pipe/stage :transfer load-data-fn)
      (pipe/stage :compute compute-fn)
      (pipe/stage :transfer-back save-result-fn))
  (pipe/execute-pipeline p))
```

### Double/Triple Buffering

For streaming computations:

```clojure
;; Create rotating buffer set
(def buffers (pipe/rotating-buffers device 3 buffer-size))

;; Get next buffer for writing
(def next (pipe/next-buffer buffers))

;; Access current buffer
(def current (pipe/current-buffer buffers))

;; Multi-buffer pipeline for streaming
(def mbp (pipe/multi-buffer-pipeline device queue 3 input-size output-size))

;; Frame-based processing
(let [frame (pipe/begin-frame mbp)]
  ;; ... encode operations using frame resources ...
  (pipe/submit-frame frame)
  ;; ... continue with next frame ...
  (pipe/complete-frame frame :floats n))
```

---

## Buffer Pooling

Buffer pooling reduces allocation overhead for repeated operations.

### Enabling Pooling

```clojure
(require '[metalmatrix.metal.pool :as pool])

;; Create matrices with pooling
(metal/zeros 100 100 :use-pool? true)
(metal/->metal-matrix data :use-pool? true)

;; Initialize pool (optional - happens automatically)
(pool/init-pool!)

;; Clear pool (frees all buffers)
(pool/clear-pool!)
```

### Pool Statistics

```clojure
(pool/pool-stats)
;; => {:total-bytes 1234567
;;     :bucket-count 8
;;     :buffer-count 24
;;     :buffers-by-size {4096 3, 8192 5, ...}
;;     :memory-by-size {4096 12288, ...}
;;     :hit-rate 0.956
;;     :hits 478
;;     :misses 22
;;     :evictions 5
;;     :releases 456}
```

### Cleanup Thread

```clojure
;; Start automatic cleanup of expired buffers
(pool/start-cleanup-thread! 30000)  ; Run every 30 seconds

;; Check if running
(pool/cleanup-thread-running?)

;; Stop cleanup
(pool/stop-cleanup-thread!)
```

### Manual Buffer Management

```clojure
;; Acquire buffer from pool
(def buf (pool/acquire-buffer device size :shared))

;; Release back to pool
(pool/release-buffer buf :shared)

;; Scoped usage (auto-release)
(pool/with-pooled-buffer [buf device size]
  ;; use buf ...
  )
```

---

## Performance Characteristics

### When GPU is Faster

| Scenario | GPU Advantage |
|----------|---------------|
| Large matrix multiply (500x500+) | 10-100x faster |
| Batched small matrices | 2-10x faster (amortized overhead) |
| ML inference (many matrices) | Significant, especially with pipelining |
| Element-wise on large arrays | 2-5x faster |

### Transfer Overhead

- CPU to GPU: ~1-2ms base + ~1GB/s throughput
- GPU to CPU: ~1-2ms base + ~1GB/s throughput
- Round-trip: ~2-4ms + data transfer

For matrices smaller than ~5000 elements, transfer overhead often exceeds computation savings.

### Memory Bandwidth vs Compute

- **Compute-bound** (GEMM, decompositions): GPU excels
- **Memory-bound** (element-wise, transpose): GPU helps less
- **Transfer-bound** (small matrices): CPU may be faster

### Float32 vs Float64

Metal GPU operates in float32 only:

- AccelerateMatrix: float64 (double precision)
- MetalMatrix: float32 (single precision)

For scientific computing requiring double precision, use CPU. For ML and graphics, float32 is typically sufficient and faster.

---

## Examples

### Basic Matrix Multiply

```clojure
(require '[metalmatrix.impl.metal :as metal]
         '[metalmatrix.metal.mps :as mps]
         '[metalmatrix.dispatch :as dispatch])

(let [device (dispatch/get-device)
      queue (dispatch/get-queue)
      a [[1.0 2.0 3.0]
         [4.0 5.0 6.0]]
      b [[7.0 8.0]
         [9.0 10.0]
         [11.0 12.0]]]
  (mps/matrix-multiply device queue a b))
;; => [[58.0 64.0] [139.0 154.0]]
```

### Machine Learning Inference Pattern

```clojure
(require '[metalmatrix.impl.metal :as metal]
         '[metalmatrix.metal.mps :as mps]
         '[metalmatrix.metal.pipeline :as pipe]
         '[metalmatrix.dispatch :as dispatch])

(defn ml-forward-pass [device queue input weights-1 weights-2]
  (let [;; Layer 1: input * weights + softmax
        hidden (mps/matrix-multiply device queue input weights-1)
        activated (mps/gpu-softmax! device queue
                    (mps/buffer->mps-matrix device hidden-buffer ...)
                    output-buffer)
        ;; Layer 2: hidden * weights
        output (mps/matrix-multiply device queue hidden weights-2)]
    output))
```

### Batch Processing Pattern

```clojure
(require '[metalmatrix.dispatch :as dispatch])

(defn process-batch [matrices]
  ;; Start all computations in parallel
  (let [futures (mapv #(dispatch/async-mmul (first %) (second %))
                      (partition 2 matrices))]
    ;; Collect results
    (dispatch/await-all futures)))

;; Usage
(process-batch [a1 b1 a2 b2 a3 b3])
;; Returns [result1 result2 result3]
```

### Streaming Computation Pattern

```clojure
(require '[metalmatrix.metal.pipeline :as pipe]
         '[metalmatrix.dispatch :as dispatch])

(defn streaming-compute [data-stream process-fn]
  (let [device (dispatch/get-device)
        queue (dispatch/get-queue)
        mbp (pipe/multi-buffer-pipeline device queue 3
               input-size output-size)]
    (doseq [chunk data-stream]
      (let [frame (pipe/begin-frame mbp)]
        ;; Upload input
        (mem/copy-floats-to-gpu (:input-buffer frame) chunk)
        ;; Encode computation
        (process-fn (:command-buffer frame)
                    (:input-buffer frame)
                    (:output-buffer frame))
        ;; Submit (non-blocking)
        (pipe/submit-frame frame)))
    ;; Collect final results
    ...))
```

---

## Integration with core.matrix

MetalMatrix implements core.matrix protocols for seamless integration.

### Protocol Implementations

MetalMatrix supports these core.matrix protocols:

- `PImplementation` (implementation-key: `:metal`)
- `PDimensionInfo` - dimension queries
- `PIndexedAccess` / `PIndexedSetting` - element access
- `PIndexedSettingMutable` - mutable element setting
- `PMatrixCloning` - matrix copying
- `PTypeInfo` - type information
- `PConversion` - type conversion
- `PMatrixMultiply` - matrix multiplication (uses MPS GEMM)
- `PMatrixAdd` - element-wise addition
- `PMatrixScaling` - scalar multiplication
- `PSummable` - sum of elements
- `PTranspose` - matrix transpose
- `PNegation` - element negation
- `PMatrixDivide` - element-wise division
- `PMatrixProducts` - inner/outer products
- `PMatrixEquality` - matrix comparison
- `PDoubleArrayOutput` - conversion to double arrays

### Using Standard core.matrix Functions

```clojure
(require '[clojure.core.matrix :as m]
         '[metalmatrix.impl.metal :as metal])

;; Create MetalMatrix
(def gpu-m (metal/->metal-matrix [[1 2] [3 4]]))

;; Use standard core.matrix functions
(m/shape gpu-m)      ; => [2 2]
(m/ecount gpu-m)     ; => 4
(m/mget gpu-m 0 1)   ; => 2.0

;; Operations
(m/mmul gpu-m gpu-m)           ; Matrix multiply (uses MPS)
(m/add gpu-m gpu-m)            ; Element-wise add
(m/scale gpu-m 2.0)            ; Scalar multiply
(m/transpose gpu-m)            ; Transpose
(m/element-sum gpu-m)          ; Sum all elements

;; Type coercion
(m/to-double-array gpu-m)      ; => double[]
```

### Implementation Registration

```clojure
;; The :metal implementation is registered automatically
;; You can set it as default:
(m/set-current-implementation :metal)

;; Or use explicitly:
(m/matrix :metal [[1 2] [3 4]])
```

---

## Troubleshooting

### Metal Not Available

```clojure
(dispatch/metal-available?)
;; => false
```

**Causes:**
- Running on non-macOS system
- macOS version too old (requires 10.14+)
- Metal framework not loaded
- VM lacks native access permissions

**Solutions:**
1. Ensure you're on macOS 10.14+
2. Add JVM flags: `--enable-native-access=ALL-UNNAMED --enable-preview`
3. Check system has Metal GPU: "About This Mac" > "System Report" > Graphics

### Device or Queue is nil

```clojure
(dispatch/get-device)
;; => nil
```

**Causes:**
- Metal available but device initialization failed
- GPU driver issues

**Solutions:**
1. Check `(dispatch/metal-available?)` returns true
2. Try `(dispatch/reset-metal-cache!)` and retry
3. Check Console.app for Metal errors

### Out of GPU Memory

**Symptoms:**
- Buffer allocation returns nil
- Matrix creation fails

**Solutions:**
1. Reduce matrix sizes
2. Enable buffer pooling: `:use-pool? true`
3. Clear pool periodically: `(pool/clear-pool!)`
4. Start cleanup thread: `(pool/start-cleanup-thread!)`

### Precision Issues

**Symptoms:**
- Results differ from CPU by more than expected
- NaN or Inf values in results

**Causes:**
- float64 to float32 conversion
- Values outside float32 range (~1e38)

**Solutions:**
1. Enable warnings: `(binding [transfer/*warn-on-precision-loss* true] ...)`
2. Scale data to reasonable range before GPU operations
3. Use CPU for operations requiring double precision

### Performance Slower Than Expected

**Diagnosis:**
```clojure
(dispatch/dispatch-info rows cols :gemm)
;; Check if :selected-backend is :gpu
```

**Common causes:**
1. Matrices too small (transfer overhead dominates)
2. Not using batching for many small operations
3. Excessive CPU-GPU-CPU round trips

**Solutions:**
1. Increase matrix size or batch operations
2. Keep data on GPU between operations
3. Use pipeline API for multi-step computations
4. Enable buffer pooling

### Fallback to CPU

```clojure
(binding [dispatch/*log-fallback* true]
  (dispatch/auto-mmul a b))
;; Prints: "Warning: :mmul falling back to CPU: ..."
```

Enable fallback logging to see why GPU operations fall back to CPU.
