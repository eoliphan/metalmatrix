# Phase 3: Full Linear Algebra (Doubles)

**Status:** Complete (Core Functionality)
**Estimated Effort:** 4-6 weeks
**Protocols:** ~10 decomposition/solver protocols
**Dependencies:** Phase 2 complete

## Overview

Complete LAPACK integration for matrix decompositions, linear solvers, and advanced matrix operations.

---

## 3.1 LU Decomposition

### 3.1.1 FFM Bindings

- [x] Add FFM binding to `MethodHandles.java` for `dgetrf_`
- [x] Create `src/clojure/metalmatrix/native/lapack.clj` with Clojure wrappers
- [x] Wrapper for `dgetrf_` (LU factorization)
- [x] Extract L, U, P from factored matrix

### 3.1.2 PLUDecomposition Protocol

- [x] Create `src/clojure/metalmatrix/impl/protocols/linear_algebra.clj`
- [x] Create `src/clojure/metalmatrix/native/lapack.clj`
- [x] Implement `lu` returning {:L :U :P}
- [x] **TEST:** Verify P*A = L*U
  ```clojure
  (let [m (matrix [[4 3] [6 3]])
        {:keys [L U P]} (mp/lu m {})]
    (is (m= m (mmul (mp/transpose P) (mmul L U)) 1e-10)))
  ```
- [x] **TEST:** L is lower triangular with unit diagonal
- [x] **TEST:** U is upper triangular
- [x] **TEST:** Singular matrix handling

---

## 3.2 QR Decomposition

### 3.2.1 FFM Bindings

- [x] Add FFM binding to `MethodHandles.java` for `dgeqrf_`
- [x] Add FFM binding to `MethodHandles.java` for `dorgqr_`
- [x] Add Clojure wrappers to `lapack.clj`

### 3.2.2 PQRDecomposition Protocol

- [x] Implement `qr` returning {:Q :R}
- [x] **TEST:** Verify A = Q*R
  ```clojure
  (let [m (matrix [[12 -51 4] [6 167 -68] [-4 24 -41]])
        {:keys [Q R]} (mp/qr m {})]
    (is (m= m (mmul Q R) 1e-10)))
  ```
- [x] **TEST:** Q is orthogonal (Q^T*Q = I)
- [x] **TEST:** R is upper triangular
- [x] **TEST:** Tall matrices (m > n)
- [x] **TEST:** Wide matrices (m < n)

---

## 3.3 Cholesky Decomposition

### 3.3.1 FFM Bindings

- [x] Add FFM binding to `MethodHandles.java` for `dpotrf_`
- [x] Add Clojure wrapper to `lapack.clj`

### 3.3.2 PCholeskyDecomposition Protocol

- [x] Implement `cholesky` returning {:L}
- [x] Support options for upper/lower triangular
- [x] **TEST:** Verify A = L*L^T
  ```clojure
  (let [m (matrix [[4 12 -16] [12 37 -43] [-16 -43 98]])
        {:keys [L]} (mp/cholesky m {:return [:L]})]
    (is (m= m (mmul L (transpose L)) 1e-10)))
  ```
- [x] **TEST:** Non-positive-definite matrix throws
- [x] **TEST:** Non-symmetric matrix throws

---

## 3.4 SVD Decomposition

### 3.4.1 FFM Bindings

- [x] Add FFM binding to `MethodHandles.java` for `dgesdd_`
- [x] Add Clojure wrapper to `lapack.clj` (with workspace query)

### 3.4.2 PSVDDecomposition Protocol

- [x] Implement `svd` returning {:U :S :VT}
- [x] Support options for thin vs full decomposition
- [x] **TEST:** Verify A = U*diag(S)*V^T
  ```clojure
  (let [m (matrix [[1 2] [3 4] [5 6]])
        {:keys [U S V*]} (mp/svd m {})]
    (is (m= m (mmul U (diagonal-matrix S) V*) 1e-10)))
  ```
- [x] **TEST:** Singular values are non-negative and sorted
- [x] **TEST:** U and V are orthogonal
- [x] **TEST:** Rank-deficient matrix

---

## 3.5 Eigenvalue Decomposition

### 3.5.1 FFM Bindings

- [x] Add FFM binding to `MethodHandles.java` for `dgeev_`
- [x] Add FFM binding to `MethodHandles.java` for `dsyev_`
- [x] Add Clojure wrappers to `lapack.clj` (with workspace queries)

### 3.5.2 PEigenDecomposition Protocol

- [x] Implement `eigen` returning {:values :vectors}
- [x] Auto-detect symmetric matrices
- [x] **TEST:** Verify A*v = λ*v for each eigenpair
  ```clojure
  (let [m (matrix [[1 2] [2 1]])
        {:keys [values vectors]} (mp/eigen m {})]
    (doseq [i (range 2)]
      (let [v (get-column vectors i)
            lam (nth values i)]
        (is (m= (scale v lam) (mmul m v) 1e-10)))))
  ```
- [x] **TEST:** Symmetric matrix eigenvalues are real
- [x] **TEST:** General matrix with complex eigenvalues

---

## 3.6 Linear Solvers

### 3.6.1 PSolveLinear Protocol

- [x] Add FFM binding to `MethodHandles.java` for `dgesv_`
- [x] Implement `solve` for A*x = b
- [x] **TEST:** Basic linear solve
  ```clojure
  (let [A (matrix [[3 1] [1 2]])
        b (matrix [9 8])]
    (is (m= [2 3] (mp/solve A b) 1e-10)))
  ```
- [x] **TEST:** Singular matrix throws
- [x] **TEST:** Multiple right-hand sides

### 3.6.2 PLeastSquares Protocol

- [x] Add FFM binding to `MethodHandles.java` for `dgels_`
- [x] Implement `least-squares` for overdetermined systems
- [x] **TEST:** Overdetermined system
  ```clojure
  (let [A (matrix [[1 1] [1 2] [1 3]])
        b (matrix [1 2 2])]
    (let [x (mp/least-squares A b)]
      (is (< (norm (sub (mmul A x) b)) 1.0))))
  ```
- [x] **TEST:** Underdetermined system

---

## 3.7 Matrix Inverse

### 3.7.1 PMatrixOps (inverse)

- [x] Add FFM binding to `MethodHandles.java` for `dgetri_`
- [x] Implement `inverse`
- [x] **TEST:** A*A^-1 = I
  ```clojure
  (let [m (matrix [[4 7] [2 6]])
        m-inv (mp/inverse m)]
    (is (m= (identity-matrix 2) (mmul m m-inv) 1e-10)))
  ```
- [x] **TEST:** Singular matrix throws
- [x] **TEST:** Inverse of identity is identity

### 3.7.2 PMatrixOps (determinant)

- [x] Implement `determinant` using LU decomposition
- [x] **TEST:** Determinant of 2x2
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (== -2.0 (mp/determinant m))))
  ```
- [x] **TEST:** Determinant of singular matrix is 0

---

## 3.8 Norms

### 3.8.1 PNorm Protocol

- [x] Add FFM binding to `MethodHandles.java` for `dlange_`
- [x] Implement `norm` with different norm types:
  - [x] 1-norm (max column sum)
  - [x] 2-norm (Frobenius)
  - [x] Infinity-norm (max row sum)
  - [x] Max-norm (max absolute element)
- [x] **TEST:** Various norms
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (approx= 5.477 (mp/norm m 2) 0.001))
    (is (== 7.0 (mp/norm m Double/POSITIVE_INFINITY)))
    (is (== 6.0 (mp/norm m 1))))
  ```

---

## 3.9 Matrix Rank

### 3.9.1 PMatrixRank Protocol

- [x] Implement `rank` via SVD (count non-zero singular values)
- [x] **TEST:** Full rank matrix
- [x] **TEST:** Rank-deficient matrix
  ```clojure
  (let [m (matrix [[1 2 3] [4 5 6] [7 8 9]])]
    (is (== 2 (mp/rank m))))
  ```
- [x] **TEST:** Tolerance for numerical rank

---

## 3.10 Phase 3 Integration

### 3.10.1 Numerical Stability Tests

- [x] Hilbert matrix test (ill-conditioned)
  ```clojure
  (deftest hilbert-matrix-stability
    (let [n 10
          H (compute-matrix [n n] (fn [i j] (/ 1.0 (+ i j 1))))
          x-true (matrix (repeat n 1.0))
          b (mmul H x-true)
          x-computed (solve H b)]
      (is (< (/ (norm (sub x-computed x-true)) (norm x-true)) 1e-5))))
  ```
- [x] Vandermonde matrix test
- [x] Near-singular matrix handling

### 3.10.2 Benchmarks

- [x] Benchmark decompositions vs vectorz-clj
- [x] Benchmark solve vs vectorz-clj
- [x] Test with large matrices (1000x1000)

**Benchmark Results (Raw LAPACK vs Vectorz-clj):**

| Operation | 100x100 | 500x500 | 1000x1000 |
|-----------|---------|---------|-----------|
| LU        | 3.5x    | 8.5x    | **24.7x** |
| QR        | 1.9x    | 5.0x    | **10.0x** |
| SVD       | 2.6x    | **9.2x** | N/A       |
| Cholesky  | 1.2x    | 2.9x    | **9.1x**  |
| Solve     | 3.2x    | 7.6x    | **24.8x** |

*Speedup = Vectorz time / Accelerate LAPACK time*

**Key Findings:**
- Apple Accelerate LAPACK significantly outperforms pure-Java vectorz-clj for all decompositions
- Speedup increases with matrix size due to better cache utilization and SIMD optimization
- At 1000x1000: LU and Solve are ~25x faster, QR is 10x faster, Cholesky is 9x faster
- Small matrices (<100x100) show overhead from FFI marshaling that reduces effective speedup

---

## Completion Criteria

- [x] All decompositions implemented (LU, QR, Cholesky, SVD, Eigen)
- [x] All solvers implemented (solve, least-squares)
- [x] Inverse and determinant working
- [x] Norms and rank implemented
- [x] Numerical stability acceptable
- [x] Benchmarks show competitive performance (10-25x faster at 1000x1000)
