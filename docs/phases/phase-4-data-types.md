# Phase 4: Data Type Extensions

**Status:** Not Started
**Estimated Effort:** 3-4 weeks per type
**Dependencies:** Phase 3 complete

## Overview

Extend the implementation to support single precision (float) and complex numbers, completing the full numeric type coverage.

---

## 4.1 Single Precision (Float)

### 4.1.1 AccelerateFloatMatrix Type

- [ ] Create `src/clojure/metalmatrix/impl/float.clj`
- [ ] Define `AccelerateFloatMatrix` deftype with fields:
  - [ ] `data` - MemorySegment containing float data
  - [ ] `rows`, `cols`, `stride`, `arena`, `column-major?`
- [ ] Implement all Clojure interop interfaces

### 4.1.2 BLAS Bindings (s-prefix)

- [ ] Add to Java MethodHandles:
  - [ ] `cblas_sdot` - float dot product
  - [ ] `cblas_snrm2` - float vector norm
  - [ ] `cblas_sscal` - float scale
  - [ ] `cblas_scopy` - float copy
  - [ ] `cblas_saxpy` - float axpy
  - [ ] `cblas_sgemm` - float matrix multiply
  - [ ] `cblas_sgemv` - float matrix-vector multiply
- [ ] **TEST:** Each BLAS function with float data

### 4.1.3 LAPACK Bindings (s-prefix)

- [ ] Add C bridge wrappers:
  - [ ] `mm_slu` using `sgetrf_`
  - [ ] `mm_sqr` using `sgeqrf_` + `sorgqr_`
  - [ ] `mm_schol` using `spotrf_`
  - [ ] `mm_ssvd` using `sgesdd_`
  - [ ] `mm_seig` using `sgeev_` / `ssyev_`
  - [ ] `mm_ssolve` using `sgesv_`
- [ ] **TEST:** Each decomposition with float data

### 4.1.4 Protocol Implementations

- [ ] Extend all Phase 1-3 protocols for `AccelerateFloatMatrix`:
  - [ ] PImplementation (implementation-key: `:accelerate-float`)
  - [ ] PDimensionInfo
  - [ ] PIndexedAccess, PIndexedSetting, PIndexedSettingMutable
  - [ ] PMatrixCloning
  - [ ] PTypeInfo (element-type: `Float/TYPE`)
  - [ ] All arithmetic protocols
  - [ ] All linear algebra protocols

### 4.1.5 Tests

- [ ] **TEST:** Full test suite for float precision
- [ ] **TEST:** Float/double interop (coercion)
- [ ] **TEST:** Precision loss warnings/detection
- [ ] **TEST:** Property tests comparing float vs double results

---

## 4.2 Complex Numbers

### 4.2.1 AccelerateComplexMatrix Type

- [ ] Create `src/clojure/metalmatrix/impl/complex.clj`
- [ ] Define `AccelerateComplexMatrix` deftype:
  - [ ] Store as interleaved real/imag pairs (BLAS zgemm format)
  - [ ] `data` - MemorySegment with 2*n*m doubles
  - [ ] `rows`, `cols`, `stride`, `arena`
- [ ] Implement complex number accessors

### 4.2.2 Complex Number Representation

- [ ] Create `metalmatrix.complex` namespace
- [ ] Define `Complex` record or use existing library
- [ ] Implement complex arithmetic helpers:
  - [ ] `complex` - create complex from real/imag
  - [ ] `real-part`, `imag-part` - accessors
  - [ ] `conjugate` - complex conjugate
  - [ ] `magnitude`, `phase` - polar form

### 4.2.3 BLAS Bindings (z-prefix for double-complex)

- [ ] Add to Java MethodHandles:
  - [ ] `cblas_zdotu_sub` - complex dot product
  - [ ] `cblas_dznrm2` - complex vector norm
  - [ ] `cblas_zscal` - complex scale
  - [ ] `cblas_zcopy` - complex copy
  - [ ] `cblas_zaxpy` - complex axpy
  - [ ] `cblas_zgemm` - complex matrix multiply
  - [ ] `cblas_zgemv` - complex matrix-vector multiply
- [ ] Handle complex return values (via output parameter)
- [ ] **TEST:** Each BLAS function with complex data

### 4.2.4 LAPACK Bindings (z-prefix)

- [ ] Add C bridge wrappers:
  - [ ] `mm_zlu` using `zgetrf_`
  - [ ] `mm_zqr` using `zgeqrf_` + `zungqr_`
  - [ ] `mm_zsvd` using `zgesdd_`
  - [ ] `mm_zeig` using `zgeev_`
  - [ ] `mm_zheev` using `zheev_` (Hermitian eigenvalues)
  - [ ] `mm_zsolve` using `zgesv_`
- [ ] **TEST:** Each decomposition with complex data

### 4.2.5 Protocol Implementations

- [ ] Extend all protocols for `AccelerateComplexMatrix`:
  - [ ] PImplementation (implementation-key: `:accelerate-complex`)
  - [ ] PTypeInfo (element-type: custom complex type)
  - [ ] Special handling for:
    - [ ] Conjugate transpose (Hermitian transpose)
    - [ ] Hermitian matrices
    - [ ] Complex eigenvalues

### 4.2.6 Hermitian Operations

- [ ] Implement Hermitian-specific operations:
  - [ ] `hermitian?` - check if A = A^H
  - [ ] `conjugate-transpose` - A^H
  - [ ] Hermitian eigenvalue decomposition (real eigenvalues)
- [ ] **TEST:** Hermitian matrix properties
- [ ] **TEST:** Complex eigenvalue decomposition

### 4.2.7 Tests

- [ ] **TEST:** Complex arithmetic
- [ ] **TEST:** Complex matrix operations
- [ ] **TEST:** Hermitian operations
- [ ] **TEST:** Complex/real interop

---

## 4.3 Type Dispatch and Coercion

### 4.3.1 Type-based Matrix Construction

- [ ] Update `metalmatrix.core/matrix` function:
  ```clojure
  (defn matrix
    ([data] (matrix data :double))
    ([data type]
     (case type
       :double (construct-double-matrix data)
       :float (construct-float-matrix data)
       :complex (construct-complex-matrix data))))
  ```
- [ ] **TEST:** Type-dispatched construction

### 4.3.2 Cross-type Coercion

- [ ] Implement `PCoercion` for all types
- [ ] Define coercion hierarchy: float -> double -> complex
- [ ] **TEST:** Automatic promotion in mixed operations
- [ ] **TEST:** Explicit type conversion functions

### 4.3.3 Type Detection

- [ ] Implement type detection for input data
- [ ] Auto-detect complex from data with imaginary parts
- [ ] **TEST:** Automatic type detection

---

## 4.4 Single Precision Complex (Optional)

### 4.4.1 AccelerateComplexFloatMatrix Type

- [ ] Create `AccelerateComplexFloatMatrix` for single precision complex
- [ ] BLAS bindings with c-prefix (cblas_cdotu_sub, cblas_cgemm, etc.)
- [ ] LAPACK bindings with c-prefix
- [ ] Full protocol implementation
- [ ] **TEST:** Single precision complex operations

---

## Completion Criteria

- [ ] Float matrices fully functional
- [ ] Complex matrices fully functional
- [ ] Type dispatch working
- [ ] Cross-type operations with promotion
- [ ] All tests pass for new types
- [ ] Performance benchmarks for float (should be faster than double)
