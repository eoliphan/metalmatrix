# Phase 1: MVP - Core Protocols (Doubles)

**Status:** Complete ✓
**Estimated Effort:** 2-3 weeks
**Protocols:** 7-9 mandatory protocols
**Dependencies:** Phase 0 complete

## Overview

Implement the minimal viable core.matrix backend with all required protocols for basic matrix operations.

---

## 1.1 AccelerateMatrix Type

### 1.1.1 Type Definition

- [x] Create `src/clojure/metalmatrix/impl/base.clj`
- [x] Define `AccelerateMatrix` deftype with fields:
  - [x] `data` - MemorySegment containing native memory
  - [x] `rows` - number of rows (long)
  - [x] `cols` - number of columns (long)
  - [x] `stride` - leading dimension for BLAS (long)
  - [x] `arena` - Arena managing memory lifecycle
  - [x] `column-major?` - storage order flag (boolean)
- [x] Implement `ILookup` for Clojure interop
- [x] Implement `Seqable` for seq compatibility
- [x] Implement `AutoCloseable` for resource cleanup

### 1.1.2 Tests

- [x] **TEST:** Matrix construction from nested vectors
  ```clojure
  (let [m (construct-matrix :accelerate [[1 2] [3 4]])]
    (is (= [2 2] (shape m)))
    (is (= 1.0 (mget m 0 0))))
  ```
- [x] **TEST:** Memory lifecycle (arena open/close)
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (not (.isClosed (:arena m))))
    (.close m)
    (is (.isClosed (:arena m))))
  ```
- [x] **TEST:** Large matrix allocation (1000x1000)

---

## 1.2 PImplementation Protocol

### 1.2.1 Implementation

- [x] Create `src/clojure/metalmatrix/impl/protocols/mandatory.clj`
- [x] Implement `implementation-key` -> `:accelerate`
- [x] Implement `meta-info` -> `{:doc "Apple Accelerate backend"}`
- [x] Implement `construct-matrix` -> create from nested seqs/arrays
- [x] Implement `new-vector` -> zero-filled 1D vector
- [x] Implement `new-matrix` -> zero-filled 2D matrix
- [x] Implement `new-matrix-nd` -> support 0, 1, 2 dimensions (nil for 3+)
- [x] Implement `supports-dimensionality?` -> true for 0, 1, 2

### 1.2.2 Tests

- [x] **TEST:** `implementation-key` returns `:accelerate`
- [x] **TEST:** `supports-dimensionality?` for 0, 1, 2 dimensions
- [x] **TEST:** `supports-dimensionality?` returns false for 3+ dimensions
- [x] **TEST:** `new-vector` creates zero-filled array
- [x] **TEST:** `new-matrix` creates zero-filled array
- [x] **TEST:** `construct-matrix` handles nested vectors
- [x] **TEST:** `construct-matrix` handles Java arrays

---

## 1.3 PDimensionInfo Protocol

### 1.3.1 Implementation

- [x] Implement `dimensionality` -> return 0 for 1x1, 1 for Nx1/1xN, 2 for MxN
- [x] Implement `get-shape` -> [] for scalar, [n] for vector, [rows cols] for matrix
- [x] Implement `is-scalar?` -> true if dimensionality = 0
- [x] Implement `is-vector?` -> true if dimensionality = 1
- [x] Implement `dimension-count` -> rows/cols by dimension index (0=rows, 1=cols)

### 1.3.2 Tests

- [x] **TEST:** `dimensionality` for scalar (1x1), column vector (Nx1), row vector (1xN), matrix (MxN)
- [x] **TEST:** `get-shape` for all dimension cases
- [x] **TEST:** `dimension-count` for rows (dim 0) and cols (dim 1)
- [x] **TEST:** `is-scalar?` predicate - true for 1x1, false otherwise
- [x] **TEST:** `is-vector?` predicate - true for Nx1 and 1xN, false otherwise
- [x] **TEST:** `dimension-count` throws for out-of-bounds dimensions

---

## 1.4 PIndexedAccess Protocol

### 1.4.1 Implementation

- [x] Implement `get-1d` -> vector element access
- [x] Implement `get-2d` -> matrix element access (considering stride/order)
- [x] Implement `get-nd` -> generalized access with index vector

### 1.4.2 Tests

- [x] **TEST:** `get-1d` for vectors
- [x] **TEST:** `get-2d` for matrices (various positions)
- [x] **TEST:** `get-nd` with index vectors
- [x] **TEST:** Out of bounds throws appropriate exception
- [x] **TEST:** Column-major indexing is correct

---

## 1.5 PIndexedSetting Protocol

### 1.5.1 Implementation

- [x] Implement `set-1d` -> return new matrix with value set (immutable)
- [x] Implement `set-2d` -> return new matrix with value set (immutable)
- [x] Implement `set-nd` -> return new matrix with value set (immutable)
- [x] Implement `is-mutable?` -> true

### 1.5.2 Tests

- [x] **TEST:** `set-1d` returns new vector, original unchanged
- [x] **TEST:** `set-2d` returns new matrix, original unchanged
- [x] **TEST:** `set-nd` returns new matrix, original unchanged
- [x] **TEST:** `is-mutable?` returns true

---

## 1.6 PIndexedSettingMutable Protocol

### 1.6.1 Implementation

- [x] Implement `set-1d!` -> mutate in place
- [x] Implement `set-2d!` -> mutate in place
- [x] Implement `set-nd!` -> mutate in place

### 1.6.2 Tests

- [x] **TEST:** `set-1d!` modifies vector in place
- [x] **TEST:** `set-2d!` modifies matrix in place
- [x] **TEST:** `set-nd!` modifies matrix in place
- [x] **TEST:** Mutation is visible immediately
- [x] **TEST:** Same instance is returned (for chaining)

---

## 1.7 PMatrixCloning Protocol

### 1.7.1 Implementation

- [x] Implement `clone` -> copy native memory to new segment
- [x] Uses direct MemorySegment.copy for O(n) native memory copying
- [x] Clone has its own Arena (independent lifecycle)

### 1.7.2 Tests

- [x] **TEST:** Clone creates independent copy
  ```clojure
  (let [m (matrix [[1 2] [3 4]])
        m2 (mp/clone m)]
    (mp/set-2d! m2 0 0 99.0)
    (is (== 1.0 (mp/get-2d m 0 0)))   ; original unchanged
    (is (== 99.0 (mp/get-2d m2 0 0))))
  ```
- [x] **TEST:** Clone has separate memory arena
- [x] **TEST:** Clone works for vectors
- [x] **TEST:** Clone preserves all values correctly
- [x] **TEST:** Clone has same shape and properties
- [x] **TEST:** Modifications to clone do NOT affect original
- [x] **TEST:** Modifications to original do NOT affect clone
- [x] **TEST:** Clone remains valid after original is closed

---

## 1.8 PTypeInfo Protocol

### 1.8.1 Implementation

- [x] Implement `element-type` -> `Double/TYPE`

### 1.8.2 Tests

- [x] **TEST:** `element-type` returns `Double/TYPE`
- [x] **TEST:** Type is consistent across all matrix sizes

---

## 1.9 PConversion Protocol

### 1.9.1 Implementation

- [x] Implement `convert-to-nested-vectors` -> extract data to Clojure vectors
  - 0D (scalar, 1x1): returns the scalar value itself
  - 1D (vector, Nx1 or 1xN): returns flat vector [v0 v1 v2 ...]
  - 2D (matrix, MxN): returns nested vectors [[row0] [row1] ...]

### 1.9.2 Tests

- [x] **TEST:** Conversion produces correct nested structure
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (= [[1.0 2.0] [3.0 4.0]] (mp/convert-to-nested-vectors m))))
  ```
- [x] **TEST:** Conversion works for vectors (returns flat vector)
- [x] **TEST:** Conversion works for scalars (returns value)
- [x] **TEST:** Round-trip: construct -> convert -> construct gives same values

---

## 1.10 MVP Integration

### 1.10.1 Registration

- [x] Create `src/clojure/metalmatrix/core.clj`
- [x] Import and require all protocol implementations
- [x] Register implementation:
  ```clojure
  (imp/register-implementation (construct-matrix [[1 2] [3 4]]))
  ```

### 1.10.2 Integration Tests

- [x] **TEST:** core.matrix compliance subset for MVP protocols
- [x] **TEST:** Basic usage with `set-current-implementation`
  ```clojure
  (set-current-implementation :accelerate)
  (let [m (matrix [[1 2] [3 4]])]
    (is (= [2 2] (shape m)))
    (is (== 1.0 (mget m 0 0))))
  ```
- [x] **TEST:** Interop with vectorz-clj (coercion)

---

## Completion Criteria

- [x] All 7-9 mandatory protocols implemented
- [x] All unit tests pass
- [x] core.matrix compliance tests pass for MVP protocols
- [x] Can create matrices and access/modify elements
- [x] Memory management is correct (no leaks)
- [x] Implementation registered and discoverable
