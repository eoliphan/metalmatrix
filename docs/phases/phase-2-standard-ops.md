# Phase 2: Standard Operations (Doubles)

**Status:** Not Started
**Estimated Effort:** 4-6 weeks
**Protocols:** ~20 protocols
**Dependencies:** Phase 1 complete
**Priority Order:** Element-wise ops (highest) -> Matrix multiply -> Vector ops -> Slicing

## Overview

Implement full arithmetic operations, BLAS Level 3, and slicing capabilities.

---

## 2.1 Element-wise Arithmetic (HIGHEST PRIORITY)

### 2.1.1 PMatrixAdd Protocol

- [ ] Create `src/clojure/metalmatrix/impl/protocols/arithmetic.clj`
- [ ] Implement `matrix-add` using `vDSP_vaddD` or `cblas_daxpy`
- [ ] Implement `matrix-sub` using `vDSP_vsubD`
- [ ] **TEST:** Matrix addition
  ```clojure
  (let [a (matrix [[1 2] [3 4]])
        b (matrix [[10 20] [30 40]])]
    (is (m= [[11 22] [33 44]] (mp/matrix-add a b))))
  ```
- [ ] **TEST:** Matrix subtraction
- [ ] **TEST:** Addition with broadcasting (scalar + matrix)

### 2.1.2 PMatrixAddMutable Protocol

- [ ] Implement `matrix-add!` -> in-place addition
- [ ] Implement `matrix-sub!` -> in-place subtraction
- [ ] **TEST:** In-place addition modifies first argument
- [ ] **TEST:** Returns the modified matrix

### 2.1.3 PMatrixScaling Protocol

- [ ] Implement `scale` using `cblas_dscal`
- [ ] Implement `pre-scale` (scalar * matrix)
- [ ] **TEST:** Scale matrix by scalar
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (m= [[2 4] [6 8]] (mp/scale m 2.0))))
  ```
- [ ] **TEST:** Scale with negative value
- [ ] **TEST:** Scale with zero

### 2.1.4 PMatrixMutableScaling Protocol

- [ ] Implement `scale!` -> in-place scaling
- [ ] **TEST:** In-place scaling

### 2.1.5 Element Multiply/Divide

- [ ] Implement `PMatrixMultiply.element-multiply` using `vDSP_vmulD`
- [ ] Implement `PMatrixDivide.element-divide` using `vDSP_vdivD`
- [ ] **TEST:** Element-wise multiplication
- [ ] **TEST:** Element-wise division
- [ ] **TEST:** Division by zero behavior

---

## 2.2 Matrix Multiplication

### 2.2.1 PMatrixMultiply (matrix product)

- [ ] Create C bridge function `mm_dgemm`
- [ ] Implement `matrix-multiply` using `cblas_dgemm`
- [ ] **TEST:** Square matrix multiplication
  ```clojure
  (let [a (matrix [[1 2] [3 4]])
        b (matrix [[5 6] [7 8]])]
    (is (m= [[19 22] [43 50]] (mp/matrix-multiply a b))))
  ```
- [ ] **TEST:** Rectangular matrix multiplication
- [ ] **TEST:** Dimension mismatch throws exception

### 2.2.2 PMatrixProducts (inner/outer)

- [ ] Implement `inner-product` using `cblas_ddot`
- [ ] Implement `outer-product` using `cblas_dger`
- [ ] **TEST:** Inner product of vectors
  ```clojure
  (let [a (matrix [1 2 3])
        b (matrix [4 5 6])]
    (is (== 32.0 (mp/inner-product a b))))
  ```
- [ ] **TEST:** Outer product
  ```clojure
  (let [a (matrix [1 2])
        b (matrix [3 4])]
    (is (m= [[3 4] [6 8]] (mp/outer-product a b))))
  ```

### 2.2.3 PBLASBase Protocol

- [ ] Implement `gemm!` -> C = α*A*B + β*C
- [ ] Implement `gemv!` -> y = α*A*x + β*y
- [ ] **TEST:** gemm! with transpose options
- [ ] **TEST:** gemv! basic operation

---

## 2.3 Vector Operations

### 2.3.1 PVectorOps Protocol

- [ ] Create `src/clojure/metalmatrix/impl/protocols/vector_ops.clj`
- [ ] Implement `length` using `cblas_dnrm2`
- [ ] Implement `length-squared` using dot product
- [ ] Implement `normalise` -> v / ||v||
- [ ] Implement `vector-dot` using `cblas_ddot`
- [ ] **TEST:** Vector length (Euclidean norm)
  ```clojure
  (let [a (matrix [3 4])]
    (is (== 5.0 (mp/length a))))
  ```
- [ ] **TEST:** Normalise produces unit vector
- [ ] **TEST:** Dot product

### 2.3.2 PVectorDistance Protocol

- [ ] Implement `distance` as ||a - b||
- [ ] **TEST:** Distance between vectors
  ```clojure
  (let [a (matrix [0 0])
        b (matrix [3 4])]
    (is (== 5.0 (mp/distance a b))))
  ```

### 2.3.3 PVectorCross Protocol

- [ ] Implement `cross-product` (3D only, direct formula)
- [ ] **TEST:** Cross product of unit vectors
  ```clojure
  (let [a (matrix [1 0 0])
        b (matrix [0 1 0])]
    (is (m= [0 0 1] (mp/cross-product a b))))
  ```
- [ ] **TEST:** Cross product anti-commutativity

---

## 2.4 Transpose and Reshape

### 2.4.1 PTranspose Protocol

- [ ] Create `src/clojure/metalmatrix/impl/protocols/structure.clj`
- [ ] Implement `transpose` (lazy via stride swap where possible)
- [ ] **TEST:** Transpose shape
  ```clojure
  (let [m (matrix [[1 2 3] [4 5 6]])]
    (is (= [3 2] (shape (mp/transpose m)))))
  ```
- [ ] **TEST:** Transpose values
- [ ] **TEST:** Double transpose returns original shape

### 2.4.2 PReshaping Protocol

- [ ] Implement `reshape` using memory views where possible
- [ ] **TEST:** Reshape 2D to 1D
- [ ] **TEST:** Reshape 1D to 2D
- [ ] **TEST:** Reshape with incompatible size throws

---

## 2.5 Slicing Operations

### 2.5.1 PMatrixSlices Protocol

- [ ] Create `src/clojure/metalmatrix/impl/protocols/slicing.clj`
- [ ] Implement `get-row` returning view
- [ ] Implement `get-column` returning view
- [ ] Implement `get-major-slice`
- [ ] **TEST:** Get row
  ```clojure
  (let [m (matrix [[1 2 3] [4 5 6] [7 8 9]])]
    (is (m= [1 2 3] (mp/get-row m 0))))
  ```
- [ ] **TEST:** Get column
- [ ] **TEST:** Slices are views (modification affects original)

### 2.5.2 PSubVector Protocol

- [ ] Implement `subvector` as view with offset
- [ ] **TEST:** Subvector extraction
  ```clojure
  (let [v (matrix [1 2 3 4 5])]
    (is (m= [2 3 4] (mp/subvector v 1 3))))
  ```
- [ ] **TEST:** Subvector out of bounds

### 2.5.3 PSubMatrix Protocol

- [ ] Implement `submatrix` using strided views
- [ ] **TEST:** Submatrix extraction
  ```clojure
  (let [m (matrix [[1 2 3] [4 5 6] [7 8 9]])]
    (is (m= [[5 6] [8 9]] (mp/submatrix m [[1 2] [1 2]]))))
  ```

---

## 2.6 Functional Operations

### 2.6.1 PFunctionalOperations Protocol

- [ ] Create `src/clojure/metalmatrix/impl/protocols/functional.clj`
- [ ] Implement `element-seq` -> lazy sequence of elements
- [ ] Implement `element-map` -> apply function to each element
- [ ] Implement `element-reduce` -> reduce over elements
- [ ] **TEST:** Element sequence order
- [ ] **TEST:** Element map with custom function
- [ ] **TEST:** Element reduce with +

### 2.6.2 PMathsFunctions Protocol

- [ ] Create C bridge functions using vForce:
  - [ ] `mm_sqrt` -> `vvsqrt`
  - [ ] `mm_sin` -> `vvsin`
  - [ ] `mm_cos` -> `vvcos`
  - [ ] `mm_exp` -> `vvexp`
  - [ ] `mm_log` -> `vvlog`
  - [ ] `mm_pow` -> `vvpow`
  - [ ] `mm_abs` -> `vvfabs`
- [ ] Implement all math functions
- [ ] **TEST:** sqrt of known values
- [ ] **TEST:** sin/cos at known angles
- [ ] **TEST:** exp/log round-trip

---

## 2.7 Equality and Aggregation

### 2.7.1 PMatrixEquality Protocol

- [ ] Implement `matrix-equals` with tolerance
- [ ] **TEST:** Equal matrices
- [ ] **TEST:** Unequal matrices
- [ ] **TEST:** Tolerance handling

### 2.7.2 PSummable Protocol

- [ ] Implement `element-sum` using `vDSP_sveD`
- [ ] **TEST:** Sum of matrix elements
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (== 10.0 (mp/element-sum m))))
  ```

### 2.7.3 PElementMinMax Protocol

- [ ] Implement `element-min` using `vDSP_minvD`
- [ ] Implement `element-max` using `vDSP_maxvD`
- [ ] **TEST:** Min element
- [ ] **TEST:** Max element

---

## 2.8 Matrix Properties

### 2.8.1 PMatrixOps (partial)

- [ ] Implement `trace` (sum of diagonal elements)
- [ ] **TEST:** Trace of matrix
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (== 5.0 (mp/trace m))))
  ```
- [ ] Note: `determinant` and `inverse` deferred to Phase 3

---

## 2.9 Phase 2 Integration

### 2.9.1 Compliance Testing

- [ ] Run full core.matrix compliance suite for Phase 2 protocols
- [ ] Fix any compliance failures

### 2.9.2 Benchmarks

- [ ] Benchmark element-wise operations vs vectorz-clj
- [ ] Benchmark gemm at sizes: 10, 100, 500, 1000
- [ ] Document performance characteristics
- [ ] Identify any performance regressions

---

## Completion Criteria

- [ ] All ~20 protocols implemented
- [ ] All unit tests pass
- [ ] core.matrix compliance tests pass
- [ ] Benchmarks show competitive performance vs vectorz-clj
- [ ] Documentation updated with usage examples
