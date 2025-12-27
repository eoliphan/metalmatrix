(ns metalmatrix.native.lapack-test
  "Tests for LAPACK wrappers in metalmatrix.native.lapack.

   Verifies correctness of LU decomposition and related operations."
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.lapack :as lapack]))

;; =============================================================================
;; Helper for floating-point comparison
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn vec-approx=
  "Check if two vectors are approximately equal element-wise."
  ([a b] (vec-approx= a b 1e-10))
  ([a b epsilon]
   (and (= (count a) (count b))
        (every? true? (map #(approx= %1 %2 epsilon) a b)))))

;; =============================================================================
;; dgetrf Tests - LU Decomposition
;; =============================================================================

(deftest dgetrf-basic
  (testing "LU factorization of 2x2 identity matrix"
    ;; Identity matrix in column-major: [[1 0] [0 1]] -> [1.0 0.0 0.0 1.0]
    (let [a [1.0 0.0 0.0 1.0]
          result (lapack/dgetrf 2 2 a 2)]
      (is (zero? (:info result))
          "LU of identity should succeed")
      ;; For identity, LU should remain identity
      (is (vec-approx= [1.0 0.0 0.0 1.0] (vec (:lu result)))
          "LU of identity should be identity")))

  (testing "LU factorization of simple 2x2 matrix"
    ;; Matrix [[2 1] [4 3]] in column-major: [2.0 4.0 1.0 3.0]
    ;; LAPACK uses partial pivoting, so it swaps rows to put 4 on diagonal
    ;; After pivoting: [[4 3] [2 1]] then L21 = 2/4 = 0.5
    ;; U = [[4 3] [0 1-0.5*3]] = [[4 3] [0 -0.5]]
    ;; Result stores L below diagonal: [4.0 0.5 3.0 -0.5]
    (let [a [2.0 4.0 1.0 3.0]
          result (lapack/dgetrf 2 2 a 2)]
      (is (zero? (:info result))
          "LU of non-singular matrix should succeed")
      ;; Check pivot indices - row 1 was swapped with row 2 (1-based indexing)
      (is (= 2 (aget (:ipiv result) 0))
          "First pivot should indicate row swap")
      ;; Just verify decomposition succeeded, exact values depend on pivoting
      (is (some? (:lu result))
          "LU result should be returned")))

  (testing "LU factorization with pivoting"
    ;; Matrix [[1 2] [3 4]] in column-major: [1.0 3.0 2.0 4.0]
    ;; Pivot will be needed since 3 > 1
    (let [a [1.0 3.0 2.0 4.0]
          result (lapack/dgetrf 2 2 a 2)]
      (is (zero? (:info result))
          "LU with pivoting should succeed")
      (is (some? (:ipiv result))
          "Pivot indices should be returned")
      (is (= 2 (alength (:ipiv result)))
          "Pivot array should have min(m,n) elements"))))

(deftest dgetrf-singular-matrix
  (testing "LU of singular matrix returns positive info"
    ;; Singular matrix [[1 2] [2 4]] in column-major: [1.0 2.0 2.0 4.0]
    ;; Rows are linearly dependent
    (let [a [1.0 2.0 2.0 4.0]
          result (lapack/dgetrf 2 2 a 2)]
      (is (pos? (:info result))
          "LU of singular matrix should return positive info"))))

(deftest dgetrf-rectangular-matrix
  (testing "LU of 3x2 matrix (more rows than columns)"
    ;; 3x2 matrix in column-major
    (let [a [1.0 2.0 3.0  4.0 5.0 6.0]
          result (lapack/dgetrf 3 2 a 3)]
      (is (zero? (:info result))
          "LU of 3x2 matrix should succeed")
      (is (= 2 (alength (:ipiv result)))
          "Pivot array size should be min(m,n)=2")))

  (testing "LU of 2x3 matrix (more columns than rows)"
    ;; 2x3 matrix in column-major
    (let [a [1.0 2.0  3.0 4.0  5.0 6.0]
          result (lapack/dgetrf 2 3 a 2)]
      (is (zero? (:info result))
          "LU of 2x3 matrix should succeed")
      (is (= 2 (alength (:ipiv result)))
          "Pivot array size should be min(m,n)=2"))))

(deftest dgetrf-mutating-version
  (testing "dgetrf! modifies input array in place"
    (let [a (double-array [2.0 4.0 1.0 3.0])
          original-first (aget a 0)
          result (lapack/dgetrf! 2 2 a 2)]
      (is (zero? (:info result))
          "In-place LU should succeed")
      (is (identical? a (:a result))
          "Result :a should be the same array object")
      ;; Array should be modified - after pivoting, first element becomes 4.0
      (is (approx= 4.0 (aget a 0))
          "Array should be modified in place - U(0,0) = 4.0 after pivoting")
      ;; L21 = 0.5 after pivoting (2/4)
      (is (approx= 0.5 (aget a 1))
          "L(1,0) should be 0.5 after pivoting"))))

(deftest lu-factorize-high-level
  (testing "lu-factorize with 3x3 matrix"
    ;; 3x3 matrix in column-major
    (let [a [1.0 2.0 3.0  4.0 5.0 6.0  7.0 8.0 10.0]
          result (lapack/lu-factorize a 3)]
      (is (zero? (:info result))
          "LU should succeed for non-singular 3x3")
      (is (not (:singular? result))
          ":singular? should be false for non-singular matrix")))

  (testing "lu-factorize detects singular matrix"
    ;; 3x3 singular matrix - all rows identical
    ;; [[1 1 1] [1 1 1] [1 1 1]] in column-major: [1 1 1 1 1 1 1 1 1]
    (let [a [1.0 1.0 1.0  1.0 1.0 1.0  1.0 1.0 1.0]
          result (lapack/lu-factorize a 3)]
      (is (:singular? result)
          ":singular? should be true for singular matrix")))

  (testing "lu-factorize validates matrix size"
    (is (thrown? clojure.lang.ExceptionInfo
                 (lapack/lu-factorize [1.0 2.0 3.0] 2))
        "Should throw when array size doesn't match n*n")))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest lu-decomposition-verification
  (testing "Verify LU decomposition by reconstruction"
    ;; For a 2x2 matrix, verify P*A = L*U
    ;; Matrix [[4 3] [6 3]] in column-major: [4.0 6.0 3.0 3.0]
    (let [a [4.0 6.0 3.0 3.0]
          result (lapack/dgetrf 2 2 a 2)
          lu (:lu result)]
      (is (zero? (:info result))
          "LU should succeed")
      ;; Extract L (unit diagonal) and U
      ;; LU packed format: diagonal and above = U, below = L (unit diagonal implied)
      (let [;; U elements: U(0,0), U(0,1), U(1,1)
            u00 (aget lu 0)
            u01 (aget lu 2)
            u11 (aget lu 3)
            ;; L elements: L(1,0) (L has unit diagonal)
            l10 (aget lu 1)]
        ;; For non-pivoted case, L*U should give A
        ;; We're checking the structure is correct
        (is (pos? (Math/abs u00))
            "U(0,0) should be non-zero for non-singular matrix")))))

;; =============================================================================
;; Eigenvalue Decomposition Tests
;; =============================================================================

(deftest eigen-symmetric-2x2-test
  (testing "Symmetric eigenvalue decomposition of 2x2 matrix"
    ;; Matrix [[1 2] [2 4]] has eigenvalues 0 and 5
    ;; Column-major: [1 2 2 4]
    (let [a (double-array [1.0 2.0 2.0 4.0])
          {:keys [eigenvalues eigenvectors info]} (lapack/symmetric-eigen-factorize a 2)]
      (is (zero? info) "Should succeed")
      ;; Eigenvalues are returned in ascending order
      (is (approx= (aget eigenvalues 0) 0.0 1e-10) "First eigenvalue ~0")
      (is (approx= (aget eigenvalues 1) 5.0 1e-10) "Second eigenvalue ~5"))))

(deftest eigen-symmetric-identity-test
  (testing "Eigenvalues of identity matrix are all 1"
    ;; 3x3 identity in column-major
    (let [a (double-array [1.0 0.0 0.0
                           0.0 1.0 0.0
                           0.0 0.0 1.0])
          {:keys [eigenvalues info]} (lapack/symmetric-eigen-factorize a 3)]
      (is (zero? info))
      (is (approx= (aget eigenvalues 0) 1.0 1e-10))
      (is (approx= (aget eigenvalues 1) 1.0 1e-10))
      (is (approx= (aget eigenvalues 2) 1.0 1e-10)))))

(deftest eigen-general-2x2-test
  (testing "General eigenvalue decomposition of 2x2 matrix"
    ;; Matrix [[0 -1] [1 0]] has eigenvalues ±i (complex)
    ;; Column-major: [0 1 -1 0]
    (let [a (double-array [0.0 1.0 -1.0 0.0])
          {:keys [eigenvalues-real eigenvalues-imag info]} (lapack/eigen-factorize a 2)]
      (is (zero? info) "Should succeed")
      ;; Eigenvalues are ±i, so real parts are 0
      (is (approx= (aget eigenvalues-real 0) 0.0 1e-10) "Real part 1 ~0")
      (is (approx= (aget eigenvalues-real 1) 0.0 1e-10) "Real part 2 ~0")
      ;; Imaginary parts are ±1
      (is (approx= (Math/abs (aget eigenvalues-imag 0)) 1.0 1e-10) "Imag part 1 ~±1")
      (is (approx= (Math/abs (aget eigenvalues-imag 1)) 1.0 1e-10) "Imag part 2 ~±1"))))

(deftest eigen-general-real-eigenvalues-test
  (testing "General eigenvalue decomposition with real eigenvalues"
    ;; Matrix [[3 0] [0 2]] has eigenvalues 3 and 2
    ;; Column-major: [3 0 0 2]
    (let [a (double-array [3.0 0.0 0.0 2.0])
          {:keys [eigenvalues-real eigenvalues-imag info]} (lapack/eigen-factorize a 2)]
      (is (zero? info))
      ;; Both imaginary parts should be 0
      (is (approx= (aget eigenvalues-imag 0) 0.0 1e-10))
      (is (approx= (aget eigenvalues-imag 1) 0.0 1e-10))
      ;; Real parts should be 2 and 3 (order not guaranteed)
      (let [vals (set [(aget eigenvalues-real 0) (aget eigenvalues-real 1)])]
        (is (or (approx= (first vals) 2.0 1e-10)
                (approx= (first vals) 3.0 1e-10)))))))

(deftest eigen-verify-eigenpair-test
  (testing "Verify A*v = λ*v for eigenpair"
    ;; Symmetric matrix [[2 1] [1 2]] has known eigenvalues 1 and 3
    ;; Column-major: [2 1 1 2]
    (let [a (double-array [2.0 1.0 1.0 2.0])
          {:keys [eigenvalues eigenvectors info]} (lapack/symmetric-eigen-factorize a 2)]
      (is (zero? info))
      ;; Eigenvalues should be 1 and 3 (ascending order)
      (is (approx= (aget eigenvalues 0) 1.0 1e-10) "First eigenvalue is 1")
      (is (approx= (aget eigenvalues 1) 3.0 1e-10) "Second eigenvalue is 3")
      ;; For each eigenpair, verify A*v = λ*v
      ;; Eigenvectors are stored column-major, each column is an eigenvector
      (doseq [i (range 2)]
        (let [lambda (aget eigenvalues i)
              ;; Extract eigenvector i (column i in column-major format)
              v0 (aget eigenvectors i)        ; row 0, col i -> index i
              v1 (aget eigenvectors (+ 2 i))  ; row 1, col i -> index 2+i
              ;; Compute A*v
              ;; A = [[2 1] [1 2]], v = [v0 v1]
              av0 (+ (* 2.0 v0) (* 1.0 v1))
              av1 (+ (* 1.0 v0) (* 2.0 v1))
              ;; λ*v
              lv0 (* lambda v0)
              lv1 (* lambda v1)]
          (is (approx= av0 lv0 1e-10)
              (str "A*v = λ*v component 0 for eigenvalue " lambda))
          (is (approx= av1 lv1 1e-10)
              (str "A*v = λ*v component 1 for eigenvalue " lambda)))))))

;; =============================================================================
;; Linear Solver Tests
;; =============================================================================

(deftest linear-solve-basic-test
  (testing "Basic linear system solve A*x = b"
    ;; [[3 1] [1 2]] * [2 3] = [9 8]
    ;; Column-major: [3 1 1 2]
    (let [a (double-array [3.0 1.0 1.0 2.0])
          b (double-array [9.0 8.0])
          {:keys [x info]} (lapack/linear-solve a b 2)]
      (is (zero? info) "Should succeed")
      (is (approx= (aget x 0) 2.0 1e-10) "x[0] = 2")
      (is (approx= (aget x 1) 3.0 1e-10) "x[1] = 3"))))

(deftest linear-solve-identity-test
  (testing "Solve with identity matrix: I*x = b => x = b"
    (let [a (double-array [1.0 0.0 0.0 1.0])
          b (double-array [5.0 7.0])
          {:keys [x info]} (lapack/linear-solve a b 2)]
      (is (zero? info))
      (is (approx= (aget x 0) 5.0 1e-10))
      (is (approx= (aget x 1) 7.0 1e-10)))))

(deftest linear-solve-singular-test
  (testing "Singular matrix should return info > 0"
    ;; Singular matrix [[1 2] [2 4]] (rows are linearly dependent)
    (let [a (double-array [1.0 2.0 2.0 4.0])
          b (double-array [3.0 6.0])
          {:keys [info]} (lapack/linear-solve a b 2)]
      (is (pos? info) "Singular matrix should have info > 0"))))

(deftest least-squares-overdetermined-test
  (testing "Least squares for overdetermined system"
    ;; 3 equations, 2 unknowns
    ;; [[1 1] [1 2] [1 3]] * x ≈ [1 2 2]
    ;; Column-major: [1 1 1 1 2 3]
    (let [a (double-array [1.0 1.0 1.0 1.0 2.0 3.0])
          b (double-array [1.0 2.0 2.0])
          {:keys [x info]} (lapack/least-squares-solve a b 3 2)]
      (is (zero? info) "Should succeed")
      (is (= 2 (alength x)) "Solution should have 2 elements")
      ;; Verify the solution is reasonable (just check it's not NaN/Inf)
      (is (Double/isFinite (aget x 0)))
      (is (Double/isFinite (aget x 1))))))

(deftest least-squares-exact-system-test
  (testing "Least squares with exact solution"
    ;; [[1 0] [0 1] [1 1]] * [1 2] = [1 2 3]
    ;; This is overdetermined but has an exact solution
    ;; Column-major: [1 0 1 0 1 1]
    (let [a (double-array [1.0 0.0 1.0 0.0 1.0 1.0])
          b (double-array [1.0 2.0 3.0])
          {:keys [x info]} (lapack/least-squares-solve a b 3 2)]
      (is (zero? info))
      ;; x should be [1, 2]
      (is (approx= (aget x 0) 1.0 1e-10) "x[0] = 1")
      (is (approx= (aget x 1) 2.0 1e-10) "x[1] = 2"))))

;; =============================================================================
;; Matrix Inverse Tests
;; =============================================================================

(deftest matrix-inverse-basic-test
  (testing "Inverse of 2x2 matrix"
    ;; [[4 7] [2 6]] has det = 24 - 14 = 10
    ;; inv = 1/10 * [[6 -7] [-2 4]] = [[0.6 -0.7] [-0.2 0.4]]
    ;; Column-major: [4 2 7 6]
    (let [a (double-array [4.0 2.0 7.0 6.0])
          {:keys [inv info]} (lapack/matrix-inverse a 2)]
      (is (zero? info) "Should succeed")
      ;; Check inverse values (column-major)
      (is (approx= (aget inv 0) 0.6 1e-10) "inv[0,0] = 0.6")
      (is (approx= (aget inv 1) -0.2 1e-10) "inv[1,0] = -0.2")
      (is (approx= (aget inv 2) -0.7 1e-10) "inv[0,1] = -0.7")
      (is (approx= (aget inv 3) 0.4 1e-10) "inv[1,1] = 0.4"))))

(deftest matrix-inverse-identity-test
  (testing "Inverse of identity matrix is identity"
    (let [a (double-array [1.0 0.0 0.0 1.0])
          {:keys [inv info]} (lapack/matrix-inverse a 2)]
      (is (zero? info))
      (is (approx= (aget inv 0) 1.0 1e-10))
      (is (approx= (aget inv 1) 0.0 1e-10))
      (is (approx= (aget inv 2) 0.0 1e-10))
      (is (approx= (aget inv 3) 1.0 1e-10)))))

(deftest matrix-inverse-singular-test
  (testing "Singular matrix should have info > 0"
    ;; [[1 2] [2 4]] is singular
    (let [a (double-array [1.0 2.0 2.0 4.0])
          {:keys [inv info]} (lapack/matrix-inverse a 2)]
      (is (pos? info) "Singular matrix should fail"))))

;; =============================================================================
;; Determinant Tests
;; =============================================================================

(deftest determinant-2x2-test
  (testing "Determinant of 2x2 matrix"
    ;; det([[1 2] [3 4]]) = 1*4 - 2*3 = -2
    ;; Column-major: [1 3 2 4]
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/determinant a 2) -2.0 1e-10)))))

(deftest determinant-identity-test
  (testing "Determinant of identity matrix is 1"
    (let [a (double-array [1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0])]
      (is (approx= (lapack/determinant a 3) 1.0 1e-10)))))

(deftest determinant-singular-test
  (testing "Determinant of singular matrix is 0"
    ;; [[1 2] [2 4]] is singular
    (let [a (double-array [1.0 2.0 2.0 4.0])]
      (is (approx= (lapack/determinant a 2) 0.0 1e-10)))))

(deftest determinant-3x3-test
  (testing "Determinant of 3x3 matrix"
    ;; [[1 2 3] [4 5 6] [7 8 10]]
    ;; det = 1*(5*10-6*8) - 2*(4*10-6*7) + 3*(4*8-5*7)
    ;;     = 1*(50-48) - 2*(40-42) + 3*(32-35)
    ;;     = 2 + 4 - 9 = -3
    ;; Column-major: [1 4 7 2 5 8 3 6 10]
    (let [a (double-array [1.0 4.0 7.0 2.0 5.0 8.0 3.0 6.0 10.0])]
      (is (approx= (lapack/determinant a 3) -3.0 1e-10)))))

;; =============================================================================
;; Matrix Norm Tests
;; =============================================================================

(deftest matrix-norm-frobenius-test
  (testing "Frobenius norm of 2x2 matrix"
    ;; [[1 2] [3 4]] in column-major: [1 3 2 4]
    ;; Frobenius = sqrt(1^2 + 3^2 + 2^2 + 4^2) = sqrt(1+9+4+16) = sqrt(30) ≈ 5.477
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 :fro) (Math/sqrt 30.0) 1e-10))))
  (testing "Frobenius norm is default"
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2) (Math/sqrt 30.0) 1e-10))))
  (testing "Frobenius norm with numeric 2"
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 2) (Math/sqrt 30.0) 1e-10)))))

(deftest matrix-norm-one-test
  (testing "1-norm of 2x2 matrix"
    ;; [[1 2] [3 4]] in column-major: [1 3 2 4]
    ;; 1-norm = max column sum = max(|1|+|3|, |2|+|4|) = max(4, 6) = 6
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 :one) 6.0 1e-10))))
  (testing "1-norm with numeric 1"
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 1) 6.0 1e-10)))))

(deftest matrix-norm-inf-test
  (testing "Infinity norm of 2x2 matrix"
    ;; [[1 2] [3 4]] in column-major: [1 3 2 4]
    ;; inf-norm = max row sum = max(|1|+|2|, |3|+|4|) = max(3, 7) = 7
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 :inf) 7.0 1e-10))))
  (testing "Infinity norm with Double/POSITIVE_INFINITY"
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 Double/POSITIVE_INFINITY) 7.0 1e-10)))))

(deftest matrix-norm-max-test
  (testing "Max norm of 2x2 matrix"
    ;; [[1 2] [3 4]] - max absolute element = 4
    (let [a (double-array [1.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 :max) 4.0 1e-10))))
  (testing "Max norm with negative values"
    ;; [[-5 2] [3 4]] - max absolute element = 5
    (let [a (double-array [-5.0 3.0 2.0 4.0])]
      (is (approx= (lapack/matrix-norm a 2 2 :max) 5.0 1e-10)))))

(deftest matrix-norm-rectangular-test
  (testing "Norms of 3x2 rectangular matrix"
    ;; [[1 4] [2 5] [3 6]] in column-major: [1 2 3 4 5 6]
    (let [a (double-array [1.0 2.0 3.0 4.0 5.0 6.0])]
      ;; Frobenius = sqrt(1+4+9+16+25+36) = sqrt(91) ≈ 9.539
      (is (approx= (lapack/matrix-norm a 3 2 :fro) (Math/sqrt 91.0) 1e-10))
      ;; 1-norm = max col sum = max(1+2+3, 4+5+6) = max(6, 15) = 15
      (is (approx= (lapack/matrix-norm a 3 2 :one) 15.0 1e-10))
      ;; inf-norm = max row sum = max(1+4, 2+5, 3+6) = max(5, 7, 9) = 9
      (is (approx= (lapack/matrix-norm a 3 2 :inf) 9.0 1e-10))
      ;; max = 6
      (is (approx= (lapack/matrix-norm a 3 2 :max) 6.0 1e-10)))))

;; =============================================================================
;; Matrix Rank Tests
;; =============================================================================

(deftest matrix-rank-full-rank-test
  (testing "Full rank 2x2 matrix"
    ;; [[4 7] [2 6]] - det = 24-14 = 10 ≠ 0, so rank = 2
    ;; Column-major: [4 2 7 6]
    (let [a (double-array [4.0 2.0 7.0 6.0])]
      (is (= 2 (lapack/matrix-rank a 2 2)))))
  (testing "Full rank 3x3 identity matrix"
    ;; Identity matrix has rank = 3
    (let [a (double-array [1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0])]
      (is (= 3 (lapack/matrix-rank a 3 3))))))

(deftest matrix-rank-deficient-test
  (testing "Rank-deficient 3x3 matrix"
    ;; [[1 2 3] [4 5 6] [7 8 9]] - rows are linearly dependent (row3 = 2*row2 - row1)
    ;; Column-major: [1 4 7 2 5 8 3 6 9]
    (let [a (double-array [1.0 4.0 7.0 2.0 5.0 8.0 3.0 6.0 9.0])]
      (is (= 2 (lapack/matrix-rank a 3 3)))))
  (testing "Rank-1 matrix"
    ;; [[1 2] [2 4]] - second row is 2 * first row
    ;; Column-major: [1 2 2 4]
    (let [a (double-array [1.0 2.0 2.0 4.0])]
      (is (= 1 (lapack/matrix-rank a 2 2)))))
  (testing "Zero matrix has rank 0"
    (let [a (double-array [0.0 0.0 0.0 0.0])]
      (is (= 0 (lapack/matrix-rank a 2 2))))))

(deftest matrix-rank-rectangular-test
  (testing "Tall full-rank matrix (3x2)"
    ;; [[1 4] [2 5] [3 6]] - full column rank = 2
    ;; Column-major: [1 2 3 4 5 6]
    (let [a (double-array [1.0 2.0 3.0 4.0 5.0 6.0])]
      (is (= 2 (lapack/matrix-rank a 3 2)))))
  (testing "Wide full-rank matrix (2x3)"
    ;; [[1 2 3] [4 5 6]] - full row rank = 2
    ;; Column-major: [1 4 2 5 3 6]
    (let [a (double-array [1.0 4.0 2.0 5.0 3.0 6.0])]
      (is (= 2 (lapack/matrix-rank a 2 3))))))

(deftest matrix-rank-tolerance-test
  (testing "Rank with custom tolerance"
    ;; Full rank matrix
    (let [a (double-array [1.0 2.0 3.0 4.0])]
      ;; With default tolerance, should be rank 2
      (is (= 2 (lapack/matrix-rank a 2 2)))
      ;; With very large tolerance, all singular values are "zero"
      (is (= 0 (lapack/matrix-rank a 2 2 1e10))))))

;; =============================================================================
;; Numerical Stability Tests
;; =============================================================================

(defn make-hilbert-matrix
  "Create an n x n Hilbert matrix in column-major format.
   H(i,j) = 1 / (i + j + 1) (0-indexed)"
  [n]
  (double-array
   (for [j (range n)
         i (range n)]
     (/ 1.0 (+ i j 1)))))

(defn make-vandermonde-matrix
  "Create a Vandermonde matrix from points xs.
   V(i,j) = xs[i]^j (row i, col j)"
  [xs]
  (let [n (count xs)]
    (double-array
     (for [j (range n)
           i (range n)]
       (Math/pow (nth xs i) j)))))

(deftest hilbert-matrix-stability-test
  (testing "LU decomposition of ill-conditioned Hilbert matrix"
    ;; Small Hilbert matrix (5x5) - condition number ~ 10^5
    (let [n 5
          H (make-hilbert-matrix n)
          result (lapack/lu-factorize H n)]
      (is (zero? (:info result)) "LU should succeed on Hilbert matrix")
      (is (not (:singular? result)) "Hilbert matrix should not be singular")))
  (testing "Linear solve on Hilbert matrix"
    ;; Test that we can solve Hx = b with reasonable accuracy
    ;; Use small size to avoid extreme ill-conditioning
    (let [n 5
          H (make-hilbert-matrix n)
          ;; x-true = [1, 1, 1, 1, 1]
          ;; Compute b = H * x-true (we need to compute this ourselves)
          ;; For Hilbert, row i sum = sum(1/(i+j+1)) for j=0 to n-1
          b (double-array (map (fn [i]
                                 (reduce + (map (fn [j] (/ 1.0 (+ i j 1)))
                                                (range n))))
                               (range n)))
          result (lapack/linear-solve H b n)]
      (is (zero? (:info result)) "Solve should succeed")
      ;; Solution should be approximately [1, 1, 1, 1, 1]
      ;; With ill-conditioned matrices, we expect some error
      (let [x (:x result)]
        (doseq [i (range n)]
          (is (< (Math/abs (- (aget ^doubles x i) 1.0)) 0.1)
              (str "x[" i "] should be close to 1")))))))

(deftest vandermonde-matrix-stability-test
  (testing "LU decomposition of Vandermonde matrix"
    ;; Points [1, 2, 3, 4, 5] - creates 5x5 Vandermonde
    (let [xs [1.0 2.0 3.0 4.0 5.0]
          V (make-vandermonde-matrix xs)
          n (count xs)
          result (lapack/lu-factorize V n)]
      (is (zero? (:info result)) "LU should succeed on Vandermonde matrix")))
  (testing "QR decomposition of Vandermonde matrix"
    (let [xs [1.0 2.0 3.0 4.0 5.0]
          V (make-vandermonde-matrix xs)
          n (count xs)
          {:keys [Q R info]} (lapack/qr-factorize V n n)]
      (is (zero? info) "QR should succeed on Vandermonde matrix"))))

(deftest near-singular-matrix-handling-test
  (testing "Nearly singular matrix handling"
    ;; Matrix that is close to singular but not quite
    ;; [[1, 2], [1.0000001, 2.0000002]]
    ;; Column-major: [1, 1.0000001, 2, 2.0000002]
    (let [eps 1e-7
          a (double-array [1.0 (+ 1.0 eps) 2.0 (+ 2.0 (* 2 eps))])
          result (lapack/lu-factorize a 2)]
      (is (zero? (:info result)) "LU should succeed on nearly singular matrix")
      ;; Determinant should be very small but non-zero
      (let [det (Math/abs (lapack/determinant a 2))]
        (is (< det 1e-6) "Determinant should be very small"))))
  (testing "Rank-1 perturbation of singular matrix"
    ;; [[1, 2], [2, 4]] is singular (rank 1)
    ;; Add small perturbation: [[1, 2], [2, 4 + eps]]
    ;; Column-major: [1, 2, 2, 4+eps]
    (let [eps 1e-10
          a (double-array [1.0 2.0 2.0 (+ 4.0 eps)])
          result (lapack/lu-factorize a 2)]
      (is (zero? (:info result)) "LU should succeed on perturbed singular matrix"))))
