# Phase 3: Full Linear Algebra (Doubles)

**Status:** Not Started
**Estimated Effort:** 4-6 weeks
**Protocols:** ~10 decomposition/solver protocols
**Dependencies:** Phase 2 complete

## Overview

Complete LAPACK integration for matrix decompositions, linear solvers, and advanced matrix operations.

---

## 3.1 LU Decomposition

### 3.1.1 C Bridge

- [ ] Add to `accelbridge.c`:
  ```c
  int mm_lu(double* A, int m, int n, double* L, double* U, int* P);
  ```
- [ ] Wrapper for `dgetrf_` (LU factorization)
- [ ] Extract L, U, P from factored matrix

### 3.1.2 PLUDecomposition Protocol

- [ ] Create `src/clojure/metalmatrix/impl/protocols/linear_algebra.clj`
- [ ] Create `src/clojure/metalmatrix/native/lapack.clj`
- [ ] Implement `lu` returning {:L :U :P}
- [ ] **TEST:** Verify P*A = L*U
  ```clojure
  (let [m (matrix [[4 3] [6 3]])
        {:keys [L U P]} (mp/lu m {})]
    (is (m= m (mmul (mp/transpose P) (mmul L U)) 1e-10)))
  ```
- [ ] **TEST:** L is lower triangular with unit diagonal
- [ ] **TEST:** U is upper triangular
- [ ] **TEST:** Singular matrix handling

---

## 3.2 QR Decomposition

### 3.2.1 C Bridge

- [ ] Add to `accelbridge.c`:
  ```c
  int mm_qr(double* A, int m, int n, double* Q, double* R);
  ```
- [ ] Wrapper for `dgeqrf_` (QR factorization)
- [ ] Wrapper for `dorgqr_` (extract Q)

### 3.2.2 PQRDecomposition Protocol

- [ ] Implement `qr` returning {:Q :R}
- [ ] **TEST:** Verify A = Q*R
  ```clojure
  (let [m (matrix [[12 -51 4] [6 167 -68] [-4 24 -41]])
        {:keys [Q R]} (mp/qr m {})]
    (is (m= m (mmul Q R) 1e-10)))
  ```
- [ ] **TEST:** Q is orthogonal (Q^T*Q = I)
- [ ] **TEST:** R is upper triangular
- [ ] **TEST:** Tall matrices (m > n)
- [ ] **TEST:** Wide matrices (m < n)

---

## 3.3 Cholesky Decomposition

### 3.3.1 C Bridge

- [ ] Add to `accelbridge.c`:
  ```c
  int mm_chol(double* A, int n, char uplo);
  ```
- [ ] Wrapper for `dpotrf_`

### 3.3.2 PCholeskyDecomposition Protocol

- [ ] Implement `cholesky` returning {:L}
- [ ] Support options for upper/lower triangular
- [ ] **TEST:** Verify A = L*L^T
  ```clojure
  (let [m (matrix [[4 12 -16] [12 37 -43] [-16 -43 98]])
        {:keys [L]} (mp/cholesky m {:return [:L]})]
    (is (m= m (mmul L (transpose L)) 1e-10)))
  ```
- [ ] **TEST:** Non-positive-definite matrix throws
- [ ] **TEST:** Non-symmetric matrix throws

---

## 3.4 SVD Decomposition

### 3.4.1 C Bridge

- [ ] Add to `accelbridge.c`:
  ```c
  int mm_svd(double* A, int m, int n, double* U, double* S, double* Vt);
  ```
- [ ] Wrapper for `dgesdd_` (divide and conquer SVD)

### 3.4.2 PSVDDecomposition Protocol

- [ ] Implement `svd` returning {:U :S :V*}
- [ ] Support options for thin vs full decomposition
- [ ] **TEST:** Verify A = U*diag(S)*V^T
  ```clojure
  (let [m (matrix [[1 2] [3 4] [5 6]])
        {:keys [U S V*]} (mp/svd m {})]
    (is (m= m (mmul U (diagonal-matrix S) V*) 1e-10)))
  ```
- [ ] **TEST:** Singular values are non-negative and sorted
- [ ] **TEST:** U and V are orthogonal
- [ ] **TEST:** Rank-deficient matrix

---

## 3.5 Eigenvalue Decomposition

### 3.5.1 C Bridge

- [ ] Add to `accelbridge.c`:
  ```c
  int mm_eig(double* A, int n, double* eigenvalues_real,
             double* eigenvalues_imag, double* eigenvectors);
  int mm_eig_sym(double* A, int n, double* eigenvalues);
  ```
- [ ] Wrapper for `dgeev_` (general matrices)
- [ ] Wrapper for `dsyev_` (symmetric matrices)

### 3.5.2 PEigenDecomposition Protocol

- [ ] Implement `eigen` returning {:values :vectors}
- [ ] Auto-detect symmetric matrices
- [ ] **TEST:** Verify A*v = λ*v for each eigenpair
  ```clojure
  (let [m (matrix [[1 2] [2 1]])
        {:keys [values vectors]} (mp/eigen m {})]
    (doseq [i (range 2)]
      (let [v (get-column vectors i)
            lam (nth values i)]
        (is (m= (scale v lam) (mmul m v) 1e-10)))))
  ```
- [ ] **TEST:** Symmetric matrix eigenvalues are real
- [ ] **TEST:** General matrix with complex eigenvalues

---

## 3.6 Linear Solvers

### 3.6.1 PSolveLinear Protocol

- [ ] Add C bridge `mm_solve` using `dgesv_`
- [ ] Implement `solve` for A*x = b
- [ ] **TEST:** Basic linear solve
  ```clojure
  (let [A (matrix [[3 1] [1 2]])
        b (matrix [9 8])]
    (is (m= [2 3] (mp/solve A b) 1e-10)))
  ```
- [ ] **TEST:** Singular matrix throws
- [ ] **TEST:** Multiple right-hand sides

### 3.6.2 PLeastSquares Protocol

- [ ] Add C bridge `mm_lstsq` using `dgels_`
- [ ] Implement `least-squares` for overdetermined systems
- [ ] **TEST:** Overdetermined system
  ```clojure
  (let [A (matrix [[1 1] [1 2] [1 3]])
        b (matrix [1 2 2])]
    (let [x (mp/least-squares A b)]
      (is (< (norm (sub (mmul A x) b)) 1.0))))
  ```
- [ ] **TEST:** Underdetermined system

---

## 3.7 Matrix Inverse

### 3.7.1 PMatrixOps (inverse)

- [ ] Add C bridge `mm_inv` using `dgetrf_` + `dgetri_`
- [ ] Implement `inverse`
- [ ] **TEST:** A*A^-1 = I
  ```clojure
  (let [m (matrix [[4 7] [2 6]])
        m-inv (mp/inverse m)]
    (is (m= (identity-matrix 2) (mmul m m-inv) 1e-10)))
  ```
- [ ] **TEST:** Singular matrix throws
- [ ] **TEST:** Inverse of identity is identity

### 3.7.2 PMatrixOps (determinant)

- [ ] Implement `determinant` using LU decomposition
- [ ] **TEST:** Determinant of 2x2
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (== -2.0 (mp/determinant m))))
  ```
- [ ] **TEST:** Determinant of singular matrix is 0

---

## 3.8 Norms

### 3.8.1 PNorm Protocol

- [ ] Add C bridge using `dlange_`
- [ ] Implement `norm` with different norm types:
  - [ ] 1-norm (max column sum)
  - [ ] 2-norm (Frobenius)
  - [ ] Infinity-norm (max row sum)
  - [ ] Max-norm (max absolute element)
- [ ] **TEST:** Various norms
  ```clojure
  (let [m (matrix [[1 2] [3 4]])]
    (is (approx= 5.477 (mp/norm m 2) 0.001))
    (is (== 7.0 (mp/norm m Double/POSITIVE_INFINITY)))
    (is (== 6.0 (mp/norm m 1))))
  ```

---

## 3.9 Matrix Rank

### 3.9.1 PMatrixRank Protocol

- [ ] Implement `rank` via SVD (count non-zero singular values)
- [ ] **TEST:** Full rank matrix
- [ ] **TEST:** Rank-deficient matrix
  ```clojure
  (let [m (matrix [[1 2 3] [4 5 6] [7 8 9]])]
    (is (== 2 (mp/rank m))))
  ```
- [ ] **TEST:** Tolerance for numerical rank

---

## 3.10 Phase 3 Integration

### 3.10.1 Numerical Stability Tests

- [ ] Hilbert matrix test (ill-conditioned)
  ```clojure
  (deftest hilbert-matrix-stability
    (let [n 10
          H (compute-matrix [n n] (fn [i j] (/ 1.0 (+ i j 1))))
          x-true (matrix (repeat n 1.0))
          b (mmul H x-true)
          x-computed (solve H b)]
      (is (< (/ (norm (sub x-computed x-true)) (norm x-true)) 1e-5))))
  ```
- [ ] Vandermonde matrix test
- [ ] Near-singular matrix handling

### 3.10.2 Benchmarks

- [ ] Benchmark decompositions vs vectorz-clj
- [ ] Benchmark solve vs vectorz-clj
- [ ] Test with large matrices (1000x1000)

---

## Completion Criteria

- [ ] All decompositions implemented (LU, QR, Cholesky, SVD, Eigen)
- [ ] All solvers implemented (solve, least-squares)
- [ ] Inverse and determinant working
- [ ] Norms and rank implemented
- [ ] Numerical stability acceptable
- [ ] Benchmarks show competitive performance
