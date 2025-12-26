# Phase 5: Metal GPU Integration

**Status:** Not Started
**Estimated Effort:** 6-8 weeks
**Dependencies:** Phase 3 complete (Phase 4 optional)

## Overview

Add GPU acceleration using Apple Metal and Metal Performance Shaders (MPS) for large matrix operations.

---

## 5.1 Metal Foundation

### 5.1.1 Metal Device Setup

- [ ] Create `src/java/mm/metal/MetalDevice.java`
- [ ] FFM bindings for Metal framework:
  - [ ] `MTLCreateSystemDefaultDevice`
  - [ ] `MTLDevice` interface
  - [ ] `MTLCommandQueue`
  - [ ] `MTLBuffer`
- [ ] Device capability detection:
  - [ ] Check for Metal support
  - [ ] Get device name and memory size
- [ ] **TEST:** Metal device initialization

### 5.1.2 Memory Management

- [ ] Create `src/clojure/metalmatrix/metal/memory.clj`
- [ ] Implement GPU buffer allocation:
  - [ ] `MTLResourceStorageModeShared` - CPU/GPU shared memory
  - [ ] `MTLResourceStorageModePrivate` - GPU-only memory
  - [ ] `MTLResourceStorageModeManaged` - automatic sync
- [ ] Implement data transfer:
  - [ ] CPU -> GPU copy
  - [ ] GPU -> CPU copy
  - [ ] Zero-copy for shared buffers
- [ ] **TEST:** Memory allocation and transfer

### 5.1.3 Command Submission

- [ ] Implement command buffer management:
  - [ ] Create command buffer
  - [ ] Encode operations
  - [ ] Commit and wait
- [ ] Async execution with completion handlers
- [ ] **TEST:** Basic command execution

---

## 5.2 Metal Performance Shaders (MPS)

### 5.2.1 MPS Matrix Types

- [ ] FFM bindings for MPS matrix types:
  - [ ] `MPSMatrix`
  - [ ] `MPSMatrixDescriptor`
  - [ ] `MPSVector`
- [ ] Create MPS matrix from Metal buffer
- [ ] **TEST:** MPS matrix creation

### 5.2.2 MPSMatrixMultiplication

- [ ] FFM bindings for `MPSMatrixMultiplication`
- [ ] Implement GPU gemm:
  ```clojure
  (defn gpu-gemm [A B C alpha beta]
    ;; C = alpha * A * B + beta * C
    )
  ```
- [ ] **TEST:** GPU matrix multiply correctness
- [ ] **TEST:** Compare results with CPU implementation

### 5.2.3 Other MPS Operations

- [ ] `MPSMatrixVectorMultiplication` - gemv
- [ ] `MPSMatrixSoftMax` - for ML applications
- [ ] `MPSMatrixFindTopK` - top-k elements
- [ ] **TEST:** Each MPS operation

### 5.2.4 MPS Decompositions (if available)

- [ ] Check MPS availability for:
  - [ ] LU decomposition
  - [ ] Cholesky decomposition
  - [ ] Matrix solve
- [ ] Implement GPU decompositions where available

---

## 5.3 Custom Metal Shaders

### 5.3.1 Shader Library

- [ ] Create `src/metal/matrix_ops.metal`
- [ ] Implement custom kernels:
  - [ ] Element-wise add
  - [ ] Element-wise multiply
  - [ ] Element-wise divide
  - [ ] Scalar operations
- [ ] Compile shader library

### 5.3.2 Shader Compilation

- [ ] Create `scripts/compile-metal.sh`
- [ ] Compile .metal to .metallib at build time
- [ ] Load compiled library at runtime
- [ ] **TEST:** Shader compilation

### 5.3.3 Kernel Dispatch

- [ ] Implement kernel dispatch:
  - [ ] Calculate optimal thread group size
  - [ ] Handle non-aligned dimensions
- [ ] **TEST:** Custom shader execution

---

## 5.4 Hybrid CPU/GPU Dispatch

### 5.4.1 Dispatch Strategy

- [ ] Create `src/clojure/metalmatrix/dispatch.clj`
- [ ] Define threshold for GPU usage:
  ```clojure
  (def gpu-threshold 512)  ; matrix dimension threshold

  (defn choose-backend [m]
    (if (and (metal-available?)
             (> (reduce * (shape m)) (* gpu-threshold gpu-threshold)))
      :metal
      :accelerate))
  ```
- [ ] Make threshold configurable
- [ ] **TEST:** Correct backend selection

### 5.4.2 Transparent Dispatch

- [ ] Update protocol implementations to check backend
- [ ] Automatic fallback if Metal unavailable
- [ ] **TEST:** Automatic dispatch works correctly

### 5.4.3 Async Operations

- [ ] Implement async matrix operations:
  ```clojure
  (defn async-matmul [a b]
    (if (= :metal (choose-backend a))
      (metal/async-gemm a b)  ; returns future
      (future (cpu-gemm a b))))
  ```
- [ ] Result synchronization
- [ ] **TEST:** Async operations complete correctly

---

## 5.5 GPU Matrix Type

### 5.5.1 MetalMatrix Type

- [ ] Create `src/clojure/metalmatrix/impl/metal.clj`
- [ ] Define `MetalMatrix` type:
  - [ ] `buffer` - MTLBuffer
  - [ ] `rows`, `cols`, `stride`
  - [ ] `device` - reference to Metal device
- [ ] Lazy CPU sync for element access

### 5.5.2 Protocol Implementations

- [ ] Implement all protocols for `MetalMatrix`:
  - [ ] PImplementation (implementation-key: `:metal`)
  - [ ] Use MPS for matrix operations
  - [ ] Fallback to CPU for unsupported operations

### 5.5.3 CPU/GPU Transfer

- [ ] `to-metal` - move matrix to GPU
- [ ] `to-cpu` - move matrix to CPU
- [ ] Automatic transfer in mixed operations
- [ ] **TEST:** Transfer correctness

---

## 5.6 Performance Optimization

### 5.6.1 Memory Pooling

- [ ] Implement GPU buffer pool
- [ ] Reuse buffers for temporary operations
- [ ] Automatic pool cleanup

### 5.6.2 Pipeline Optimization

- [ ] Batch multiple operations in single command buffer
- [ ] Overlap data transfer with computation
- [ ] Profile and optimize hot paths

### 5.6.3 Matrix Size Optimization

- [ ] Pad matrices to multiples of 8 (MPS optimal)
- [ ] Handle non-aligned sizes gracefully
- [ ] **TEST:** Various matrix sizes work correctly

---

## 5.7 GPU-Specific Tests

### 5.7.1 Correctness Tests

- [ ] Compare GPU results with CPU for all operations
- [ ] Test with various matrix sizes
- [ ] Test edge cases (1x1, 1xN, Nx1)

### 5.7.2 Benchmark Tests

- [ ] Memory transfer benchmarks
- [ ] GEMM benchmarks at various sizes
- [ ] Find crossover point CPU vs GPU
- [ ] Document optimal use cases

### 5.7.3 Stress Tests

- [ ] Large matrix tests (10000x10000)
- [ ] Memory pressure tests
- [ ] Concurrent operation tests

---

## 5.8 Documentation

### 5.8.1 Usage Guide

- [ ] Document Metal requirements
- [ ] Document configuration options
- [ ] Document performance characteristics
- [ ] Example code for GPU acceleration

### 5.8.2 Troubleshooting

- [ ] Common issues and solutions
- [ ] How to check Metal availability
- [ ] Fallback behavior documentation

---

## Completion Criteria

- [ ] Metal device initialization working
- [ ] MPS matrix multiply working
- [ ] Custom shaders for element-wise ops
- [ ] Hybrid dispatch implemented
- [ ] MetalMatrix type with full protocol support
- [ ] Benchmarks show speedup for large matrices
- [ ] All tests pass on Metal and non-Metal systems
- [ ] Documentation complete
