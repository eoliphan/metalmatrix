# Phase 1: MVP - Core Protocols (Doubles)

**Status:** Not Started
**Estimated Effort:** 2-3 weeks
**Protocols:** 7-9 mandatory protocols
**Dependencies:** Phase 0 complete

## Overview

Implement the minimal viable core.matrix backend with all required protocols for basic matrix operations.

---

## 1.1 AccelerateMatrix Type

### 1.1.1 Type Definition

- [ ] Create `src/clojure/metalmatrix/impl/base.clj`
- [ ] Define `AccelerateMatrix` deftype with fields:
  - [ ] `data` - MemorySegment containing native memory
  - [ ] `rows` - number of rows (long)
  - [ ] `cols` - number of columns (long)
  - [ ] `stride` - leading dimension for BLAS (long)
  - [ ] `arena` - Arena managing memory lifecycle
  - [ ] `column-major?` - storage order flag (boolean)
- [ ] Implement `ILookup` for Clojure interop
- [ ] Implement `Seqable` for seq compatibility
- [ ] Implement `AutoCloseable` for resource cleanup

### 1.1.2 Tests

- [ ] **TEST:** Matrix construction from nested vectors
  ```clojure
  (let [m (construct-matrix :accelerate [[1 2] [3 4]])]
    (is (= [2 2] (shape m)))
    (is (= 1.0 (mget m 0 0))))
  ```
- [ ] **TEST:** Memory lifecycle (arena open/close)
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (not (.isClosed (:arena m))))
    (.close m)
    (is (.isClosed (:arena m))))
  ```
- [ ] **TEST:** Large matrix allocation (1000x1000)

---

## 1.2 PImplementation Protocol

### 1.2.1 Implementation

- [ ] Create `src/clojure/metalmatrix/impl/protocols/mandatory.clj`
- [ ] Implement `implementation-key` -> `:accelerate`
- [ ] Implement `meta-info` -> `{:doc "Apple Accelerate backend"}`
- [ ] Implement `construct-matrix` -> create from nested seqs/arrays
- [ ] Implement `new-vector` -> zero-filled 1D vector
- [ ] Implement `new-matrix` -> zero-filled 2D matrix
- [ ] Implement `new-matrix-nd` -> support 0, 1, 2 dimensions (nil for 3+)
- [ ] Implement `supports-dimensionality?` -> true for 0, 1, 2

### 1.2.2 Tests

- [ ] **TEST:** `implementation-key` returns `:accelerate`
- [ ] **TEST:** `supports-dimensionality?` for 0, 1, 2 dimensions
- [ ] **TEST:** `supports-dimensionality?` returns false for 3+ dimensions
- [ ] **TEST:** `new-vector` creates zero-filled array
- [ ] **TEST:** `new-matrix` creates zero-filled array
- [ ] **TEST:** `construct-matrix` handles nested vectors
- [ ] **TEST:** `construct-matrix` handles Java arrays

---

## 1.3 PDimensionInfo Protocol

### 1.3.1 Implementation

- [ ] Implement `dimensionality` -> return field (0, 1, or 2)
- [ ] Implement `get-shape` -> [rows cols] or [length] or []
- [ ] Implement `is-scalar?` -> true if dimensionality = 0
- [ ] Implement `is-vector?` -> true if dimensionality = 1
- [ ] Implement `dimension-count` -> rows/cols by dimension index

### 1.3.2 Tests

- [ ] **TEST:** `dimensionality` for scalar, vector, matrix
- [ ] **TEST:** `get-shape` for various dimensions
- [ ] **TEST:** `dimension-count` for each dimension
- [ ] **TEST:** `is-scalar?` predicate
- [ ] **TEST:** `is-vector?` predicate

---

## 1.4 PIndexedAccess Protocol

### 1.4.1 Implementation

- [ ] Implement `get-1d` -> vector element access
- [ ] Implement `get-2d` -> matrix element access (considering stride/order)
- [ ] Implement `get-nd` -> generalized access with index vector

### 1.4.2 Tests

- [ ] **TEST:** `get-1d` for vectors
- [ ] **TEST:** `get-2d` for matrices (various positions)
- [ ] **TEST:** `get-nd` with index vectors
- [ ] **TEST:** Out of bounds throws appropriate exception
- [ ] **TEST:** Column-major indexing is correct

---

## 1.5 PIndexedSetting Protocol

### 1.5.1 Implementation

- [ ] Implement `set-1d` -> return new matrix with value set (immutable)
- [ ] Implement `set-2d` -> return new matrix with value set (immutable)
- [ ] Implement `set-nd` -> return new matrix with value set (immutable)
- [ ] Implement `is-mutable?` -> true

### 1.5.2 Tests

- [ ] **TEST:** `set-1d` returns new vector, original unchanged
- [ ] **TEST:** `set-2d` returns new matrix, original unchanged
- [ ] **TEST:** `set-nd` returns new matrix, original unchanged
- [ ] **TEST:** `is-mutable?` returns true

---

## 1.6 PIndexedSettingMutable Protocol

### 1.6.1 Implementation

- [ ] Implement `set-1d!` -> mutate in place
- [ ] Implement `set-2d!` -> mutate in place
- [ ] Implement `set-nd!` -> mutate in place

### 1.6.2 Tests

- [ ] **TEST:** `set-1d!` modifies vector in place
- [ ] **TEST:** `set-2d!` modifies matrix in place
- [ ] **TEST:** `set-nd!` modifies matrix in place
- [ ] **TEST:** Mutation is visible immediately

---

## 1.7 PMatrixCloning Protocol

### 1.7.1 Implementation

- [ ] Implement `clone` -> copy native memory to new segment
- [ ] Use `cblas_dcopy` for efficient copying

### 1.7.2 Tests

- [ ] **TEST:** Clone creates independent copy
  ```clojure
  (let [m (matrix [[1 2] [3 4]])
        m2 (mp/clone m)]
    (mp/set-2d! m2 0 0 99.0)
    (is (== 1.0 (mp/get-2d m 0 0)))   ; original unchanged
    (is (== 99.0 (mp/get-2d m2 0 0))))
  ```
- [ ] **TEST:** Clone has separate memory arena
- [ ] **TEST:** Clone works for vectors

---

## 1.8 PTypeInfo Protocol

### 1.8.1 Implementation

- [ ] Implement `element-type` -> `Double/TYPE`

### 1.8.2 Tests

- [ ] **TEST:** `element-type` returns `Double/TYPE`
- [ ] **TEST:** Type is consistent across all matrix sizes

---

## 1.9 PConversion Protocol

### 1.9.1 Implementation

- [ ] Implement `convert-to-nested-vectors` -> extract data to Clojure vectors

### 1.9.2 Tests

- [ ] **TEST:** Conversion produces correct nested structure
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (= [[1.0 2.0] [3.0 4.0]] (mp/convert-to-nested-vectors m))))
  ```
- [ ] **TEST:** Conversion works for vectors
- [ ] **TEST:** Conversion works for scalars

---

## 1.10 MVP Integration

### 1.10.1 Registration

- [ ] Create `src/clojure/metalmatrix/core.clj`
- [ ] Import and require all protocol implementations
- [ ] Register implementation:
  ```clojure
  (imp/register-implementation (construct-matrix [[1 2] [3 4]]))
  ```

### 1.10.2 Integration Tests

- [ ] **TEST:** core.matrix compliance subset for MVP protocols
- [ ] **TEST:** Basic usage with `set-current-implementation`
  ```clojure
  (set-current-implementation :accelerate)
  (let [m (matrix [[1 2] [3 4]])]
    (is (= [2 2] (shape m)))
    (is (== 1.0 (mget m 0 0))))
  ```
- [ ] **TEST:** Interop with vectorz-clj (coercion)

---

## Completion Criteria

- [ ] All 7-9 mandatory protocols implemented
- [ ] All unit tests pass
- [ ] core.matrix compliance tests pass for MVP protocols
- [ ] Can create matrices and access/modify elements
- [ ] Memory management is correct (no leaks)
- [ ] Implementation registered and discoverable
