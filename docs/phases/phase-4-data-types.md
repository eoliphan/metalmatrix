# Phase 4: Data Type Extensions

**Status:** Complete
**Estimated Effort:** 3-4 weeks per type
**Dependencies:** Phase 3 complete

## Overview

Extend the implementation to support single precision (float) and complex numbers, completing the full numeric type coverage.

---

## 4.1 Single Precision (Float)

### 4.1.1 AccelerateFloatMatrix Type

- [x] Create `src/clojure/metalmatrix/impl/float.clj`
- [x] Define `AccelerateFloatMatrix` deftype with fields:
  - [x] `data` - MemorySegment containing float data
  - [x] `rows`, `cols`, `stride`, `arena`, `column-major?`
- [x] Implement all Clojure interop interfaces

### 4.1.2 BLAS Bindings (s-prefix)

- [x] Add to Java MethodHandles:
  - [x] `cblas_sdot` - float dot product
  - [x] `cblas_snrm2` - float vector norm
  - [x] `cblas_sscal` - float scale
  - [x] `cblas_scopy` - float copy
  - [x] `cblas_saxpy` - float axpy
  - [x] `cblas_sgemm` - float matrix multiply
  - [x] `cblas_sgemv` - float matrix-vector multiply
- [x] **TEST:** Each BLAS function with float data

### 4.1.3 LAPACK Bindings (s-prefix)

- [x] Add Java MethodHandles bindings:
  - [x] `sgetrf_` - LU factorization
  - [x] `sgeqrf_` + `sorgqr_` - QR factorization
  - [x] `spotrf_` - Cholesky factorization
  - [x] `sgesdd_` - SVD decomposition
  - [x] `sgeev_` / `ssyev_` - Eigenvalue decomposition
  - [x] `sgesv_` - Linear solve
  - [x] `sgels_` - Least squares
  - [x] `sgetri_` - Matrix inverse
  - [x] `slange_` - Matrix norms
- [x] **TEST:** Each decomposition with float data (18 tests, 104 assertions)

### 4.1.4 Protocol Implementations

- [x] Extend all Phase 1-3 protocols for `AccelerateFloatMatrix`:
  - [x] PImplementation (implementation-key: `:accelerate-float`)
  - [x] PDimensionInfo
  - [x] PIndexedAccess, PIndexedSetting, PIndexedSettingMutable
  - [x] PMatrixCloning
  - [x] PTypeInfo (element-type: `Float/TYPE`)
  - [x] All arithmetic protocols (PMatrixMultiply, PMatrixAdd, PMatrixScaling, etc.)
  - [x] All linear algebra protocols (PLU, PQR, PCholesky, PSVD, PSolve, etc.)

### 4.1.5 Tests

- [x] **TEST:** Full test suite for float precision (89 tests, 364 assertions)
- [x] **TEST:** Float/double interop (coercion and conversion)
- [x] **TEST:** Precision loss detection (large numbers, accumulated error)
- [x] **TEST:** Property tests comparing float vs double results

---

## 4.2 Complex Numbers

### 4.2.1 AccelerateComplexMatrix Type

- [x] Create `src/clojure/metalmatrix/impl/complex.clj`
- [x] Define `AccelerateComplexMatrix` deftype:
  - [x] Store as interleaved real/imag pairs (BLAS zgemm format)
  - [x] `data` - MemorySegment with 2*n*m doubles
  - [x] `rows`, `cols`, `stride`, `arena`, `column-major?`
- [x] Implement complex number accessors (mget, mget-real, mget-imag, mset!)

### 4.2.2 Complex Number Representation

- [x] Create `metalmatrix.complex` namespace
- [x] Define `Complex` defrecord with arithmetic support
- [x] Implement complex arithmetic helpers:
  - [x] `complex` / `complex-from-polar` - constructors
  - [x] `real-part`, `imag-part` - accessors
  - [x] `conjugate` - complex conjugate
  - [x] `magnitude`, `phase` - polar form
  - [x] `complex-add`, `complex-sub`, `complex-mul`, `complex-div` - arithmetic
  - [x] `complex-sqrt`, `complex-exp`, `complex-log`, `complex-pow` - math functions
- [x] **TEST:** Complex arithmetic (22 tests, 158 assertions)

### 4.2.3 BLAS Bindings (z-prefix for double-complex)

- [x] Add to Java MethodHandles:
  - [x] `cblas_zdotu_sub` - complex dot product (unconjugated)
  - [x] `cblas_zdotc_sub` - complex dot product (conjugated/Hermitian)
  - [x] `cblas_dznrm2` - complex vector norm (returns double)
  - [x] `cblas_dzasum` - sum of absolute values (returns double)
  - [x] `cblas_zscal` - complex scale by complex scalar
  - [x] `cblas_zdscal` - complex scale by real scalar
  - [x] `cblas_zcopy` - complex copy
  - [x] `cblas_zaxpy` - complex axpy
  - [x] `cblas_zgemm` - complex matrix multiply
  - [x] `cblas_zgemv` - complex matrix-vector multiply
- [x] Handle complex return values (via output parameter)
- [x] **TEST:** Each BLAS function with complex data (10 tests, 47 assertions)

### 4.2.4 LAPACK Bindings (z-prefix)

- [x] Add Java MethodHandles bindings:
  - [x] `zgetrf_` - Complex LU factorization
  - [x] `zgeqrf_` + `zungqr_` - Complex QR factorization
  - [x] `zgesdd_` - Complex SVD
  - [x] `zgeev_` - Complex eigenvalue decomposition
  - [x] `zheev_` - Hermitian eigenvalues (real)
  - [x] `zgesv_` - Complex linear solve
  - [x] `zgels_` - Complex least squares
  - [x] `zgetri_` - Complex matrix inverse
- [x] **TEST:** Each decomposition with complex data (23 tests, 72 assertions)

### 4.2.5 Protocol Implementations

- [x] Extend all protocols for `AccelerateComplexMatrix`:
  - [x] PImplementation (implementation-key: `:accelerate-complex`)
  - [x] PTypeInfo (element-type: custom complex type)
  - [x] PDimensionInfo (dimensionality, get-shape, is-scalar?, is-vector?, dimension-count)
  - [x] PIndexedAccess (mget returns [real imag] pairs)
  - [x] PIndexedSetting / PIndexedSettingMutable (mset takes complex values)
  - [x] PMatrixCloning (clone)
  - [x] PConversion (convert-to-nested-vectors)
  - [x] PMatrixMultiply (matrix-multiply, element-multiply)
  - [x] PMatrixScaling / PMatrixMutableScaling (scale by complex or real)
  - [x] PMatrixAdd / PMatrixAddMutable (matrix-add, matrix-sub)
  - [x] PTranspose (transpose - NOT conjugate transpose)
  - [x] PNegation (negate)
  - [x] PMatrixEquality / PMatrixEqualityEpsilon (complex comparison)
  - [x] PSummable (element-sum returning complex)
  - [x] PMatrixProducts (inner-product using zdotc, outer-product)
  - [x] PMatrixDivide (element-divide)
  - [x] PFunctionalOperations (element-seq, element-map, element-reduce)
  - [x] PMatrixSlices (get-row, get-column, get-major-slice)
  - [x] PSubVector / PSubMatrix
  - [x] PLUDecomposition (lu using zgetrf)
  - [x] PQRDecomposition (qr using zgeqrf/zungqr)
  - [x] PSVDDecomposition (svd using zgesdd)
  - [x] PSolveLinear (solve using zgesv)
  - [x] PLeastSquares (least-squares using zgels)
  - [x] PMatrixOps (trace, determinant, inverse using zgetri)
  - [x] Special handling for:
    - [x] Conjugate transpose (Hermitian transpose)
    - [x] Hermitian matrices
    - [x] Complex eigenvalues (zgeev and zheev)

### 4.2.6 Hermitian Operations

- [x] Implement Hermitian-specific operations:
  - [x] `hermitian?` - check if A = A^H
  - [x] `conjugate-transpose` - A^H
  - [x] Hermitian eigenvalue decomposition (real eigenvalues via zheev)
- [x] **TEST:** Hermitian matrix properties
- [x] **TEST:** Complex eigenvalue decomposition

### 4.2.7 Tests

- [x] **TEST:** Complex arithmetic
- [x] **TEST:** Complex matrix operations
- [x] **TEST:** Hermitian operations
- [x] **TEST:** Complex/real interop

---

## 4.3 Type Dispatch and Coercion

### 4.3.1 Type-based Matrix Construction

- [x] Update `metalmatrix.core/matrix` function with `:type` keyword argument
- [x] Support types: `:double` (default), `:float`, `:complex`
- [x] Type-dispatched factory functions: `zeros`, `ones`, `identity-matrix`, `eye`
- [x] Register all three implementations with core.matrix
- [x] **TEST:** Type-dispatched construction (39 tests, 136 assertions)

### 4.3.2 Cross-type Coercion

- [x] Implement `PCoercion` for all types in `metalmatrix.impl.coercion`
- [x] Define coercion hierarchy: float (0) -> double (1) -> complex (2)
- [x] Explicit conversion functions: `to-float`, `to-double`, `to-complex`
- [x] **TEST:** Automatic promotion in mixed operations
- [x] **TEST:** Explicit type conversion functions (25 tests, 91 assertions)

### 4.3.3 Type Detection

- [x] Implement `metalmatrix.impl.type-detection` namespace
- [x] Auto-detect complex from [real imag] pairs, {:real :imag} maps, Complex records
- [x] Depth-based structure analysis to distinguish 2-column matrices from complex
- [x] Support `:type :auto` in matrix constructor
- [x] **TEST:** Automatic type detection (85 assertions)

---

## 4.4 Single Precision Complex (Optional)

**Status:** Deferred (can be added later if needed)

### 4.4.1 AccelerateComplexFloatMatrix Type

- [ ] Create `AccelerateComplexFloatMatrix` for single precision complex
- [ ] BLAS bindings with c-prefix (cblas_cdotu_sub, cblas_cgemm, etc.)
- [ ] LAPACK bindings with c-prefix
- [ ] Full protocol implementation
- [ ] **TEST:** Single precision complex operations

---

## Float vs Double Performance Benchmarks

**Float is 1.1x to 4.1x faster than double across all operations.**

| Operation | 100x100 | 500x500 | 1000x1000 |
|-----------|---------|---------|-----------|
| LU        | 1.15x   | 1.06x   | **1.45x** |
| QR        | 1.40x   | **1.64x** | 1.50x   |
| SVD       | 1.53x   | 1.36x   | 1.38x     |
| Cholesky  | 1.10x   | 1.45x   | **1.79x** |
| GEMM      | **4.10x** | 2.20x | **3.23x** |
| Solve     | 1.50x   | 1.45x   | 1.42x     |

*Speedup = Double time / Float time*

**Key Findings:**
- Matrix multiplication (GEMM) shows 2.2x-4.1x speedup
- Average speedup ~1.5x across LAPACK operations
- Larger matrices show better speedups due to memory bandwidth

---

## Complex Number Comparison Notes

**vectorz-clj** (the standard core.matrix implementation) does not support complex numbers.

**core.matrix.complex** is an experimental extension library that:
- Never released (stuck at `0.0.1-SNAPSHOT`)
- Last updated years ago
- **Broken with current vectorz-clj/core.matrix versions** (throws "0D get not supported on matrix!" on matrix-multiply)

This means **metalmatrix provides the only working complex matrix implementation** in the Clojure core.matrix ecosystem with:
- Native Accelerate zgemm, zgetrf, zgeqrf, zgesdd, zgeev, zheev, etc.
- Interleaved storage (BLAS-native format)
- Full LAPACK decomposition support
- Hermitian matrix operations

The theoretical performance advantage is significant:
- **Accelerate**: Single native zgemm call
- **core.matrix.complex** (if working): 4 dgemm calls + additions for `(A+Bi)*(C+Di) = (AC-BD) + (AD+BC)i`

---

## Completion Criteria

- [x] Float matrices fully functional
- [x] Complex matrices fully functional
- [x] Type dispatch working
- [x] Cross-type operations with promotion
- [x] All tests pass for new types
- [x] Performance benchmarks for float (1.1x-4.1x faster than double)
