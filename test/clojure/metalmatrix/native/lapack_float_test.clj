(ns metalmatrix.native.lapack-float-test
  "Tests for single-precision (float) LAPACK wrappers in metalmatrix.native.lapack-float.

   Verifies correctness of LU, QR, Cholesky decompositions and other operations."
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.lapack-float :as lapack-float]))

;; =============================================================================
;; Helper for floating-point comparison
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon.
   Float precision is lower than double, so use larger epsilon."
  ([a b] (approx= a b 1e-5))
  ([a b epsilon]
   (< (Math/abs (- (float a) (float b))) epsilon)))

(defn vec-approx=
  "Check if two vectors are approximately equal element-wise."
  ([a b] (vec-approx= a b 1e-5))
  ([a b epsilon]
   (and (= (count a) (count b))
        (every? true? (map #(approx= %1 %2 epsilon) a b)))))

;; =============================================================================
;; LU Decomposition Tests
;; =============================================================================

(deftest sgetrf-basic
  (testing "LU factorization of 2x2 identity matrix (float)"
    (let [a (float-array [1.0 0.0 0.0 1.0])
          result (lapack-float/sgetrf! 2 2 a 2)]
      (is (zero? (:info result))
          "LU of identity should succeed")
      (is (vec-approx= [1.0 0.0 0.0 1.0] (vec (:a result)))
          "LU of identity should be identity")))

  (testing "LU factorization of simple 2x2 matrix (float)"
    (let [a (float-array [2.0 4.0 1.0 3.0])
          result (lapack-float/sgetrf! 2 2 a 2)]
      (is (zero? (:info result))
          "LU of non-singular matrix should succeed")
      (is (= 2 (aget (:ipiv result) 0))
          "First pivot should indicate row swap")
      (is (some? (:a result))
          "LU result should be returned"))))

(deftest sgetrf-singular-matrix
  (testing "LU of singular matrix returns positive info (float)"
    (let [a (float-array [1.0 2.0 2.0 4.0])
          result (lapack-float/sgetrf! 2 2 a 2)]
      (is (pos? (:info result))
          "LU of singular matrix should return positive info"))))

(deftest lu-factorize-high-level
  (testing "lu-factorize with 3x3 matrix (float)"
    (let [a [1.0 2.0 3.0  4.0 5.0 6.0  7.0 8.0 10.0]
          result (lapack-float/lu-factorize a 3)]
      (is (zero? (:info result))
          "LU should succeed for non-singular 3x3")
      (is (not (:singular? result))
          ":singular? should be false for non-singular matrix")))

  (testing "lu-factorize detects singular matrix (float)"
    (let [a [1.0 1.0 1.0  1.0 1.0 1.0  1.0 1.0 1.0]
          result (lapack-float/lu-factorize a 3)]
      (is (:singular? result)
          ":singular? should be true for singular matrix"))))

(deftest lu-decomposition-verification
  (testing "Verify LU decomposition structure (float)"
    (let [a [4.0 6.0 3.0 3.0]
          result (lapack-float/lu-factorize a 2)
          lu (:lu result)]
      (is (zero? (:info result))
          "LU should succeed")
      (let [u00 (aget ^floats lu 0)]
        (is (pos? (Math/abs u00))
            "U(0,0) should be non-zero for non-singular matrix")))))

;; =============================================================================
;; QR Decomposition Tests
;; =============================================================================

(deftest qr-factorize-basic
  (testing "QR factorization of 3x2 matrix (float)"
    (let [a [1.0 2.0 3.0 4.0 5.0 6.0]
          {:keys [Q R info]} (lapack-float/qr-factorize a 3 2)]
      (is (zero? info) "QR should succeed")
      (is (some? Q) "Q should be returned")
      (is (some? R) "R should be returned")
      ;; Q should have dimensions 3x2
      (is (= 6 (alength ^floats Q)) "Q should be 3x2 = 6 elements")
      ;; R should have dimensions 2x2
      (is (= 4 (alength ^floats R)) "R should be 2x2 = 4 elements")))

  (testing "QR factorization of square matrix (float)"
    (let [a [1.0 0.0 0.0 1.0]
          {:keys [Q R info]} (lapack-float/qr-factorize a 2 2)]
      (is (zero? info) "QR of identity should succeed")
      ;; Q of identity should be approximately identity
      (is (approx= (aget ^floats Q 0) 1.0 1e-4) "Q(0,0) ~ 1")
      (is (approx= (Math/abs (aget ^floats Q 1)) 0.0 1e-4) "Q(1,0) ~ 0")
      (is (approx= (Math/abs (aget ^floats Q 2)) 0.0 1e-4) "Q(0,1) ~ 0")
      (is (approx= (aget ^floats Q 3) 1.0 1e-4) "Q(1,1) ~ 1"))))

(deftest qr-verify-orthogonality
  (testing "Q should be orthogonal: Q^T * Q = I (float)"
    (let [a [1.0 2.0 3.0 4.0 5.0 6.0]
          {:keys [Q info]} (lapack-float/qr-factorize a 3 2)]
      (is (zero? info))
      ;; Q is 3x2, so Q^T*Q should be 2x2 identity
      ;; Q^T*Q = [[q0*q0 q0*q1] [q1*q0 q1*q1]] where q0, q1 are columns of Q
      ;; Column 0: indices 0, 1, 2
      ;; Column 1: indices 3, 4, 5
      (let [q00 (aget ^floats Q 0)
            q10 (aget ^floats Q 1)
            q20 (aget ^floats Q 2)
            q01 (aget ^floats Q 3)
            q11 (aget ^floats Q 4)
            q21 (aget ^floats Q 5)
            ;; Q^T*Q diagonal: should be 1
            dot00 (+ (* q00 q00) (* q10 q10) (* q20 q20))
            dot11 (+ (* q01 q01) (* q11 q11) (* q21 q21))
            ;; Q^T*Q off-diagonal: should be 0
            dot01 (+ (* q00 q01) (* q10 q11) (* q20 q21))]
        (is (approx= dot00 1.0 1e-4) "Q^T*Q(0,0) should be 1")
        (is (approx= dot11 1.0 1e-4) "Q^T*Q(1,1) should be 1")
        (is (approx= dot01 0.0 1e-4) "Q^T*Q(0,1) should be 0")))))

(deftest qr-verify-reconstruction
  (testing "A = Q * R reconstruction (float)"
    (let [;; 2x2 matrix for simpler verification
          a [4.0 3.0 6.0 8.0]  ;; [[4 6] [3 8]] column-major
          {:keys [Q R info]} (lapack-float/qr-factorize a 2 2)]
      (is (zero? info))
      ;; Reconstruct A = Q*R
      ;; Q is 2x2, R is 2x2
      ;; C(i,j) = sum_k Q(i,k) * R(k,j)
      (let [q00 (aget ^floats Q 0)
            q10 (aget ^floats Q 1)
            q01 (aget ^floats Q 2)
            q11 (aget ^floats Q 3)
            r00 (aget ^floats R 0)
            r01 (aget ^floats R 2)
            r10 (aget ^floats R 1)
            r11 (aget ^floats R 3)
            ;; Reconstruct A
            a00 (+ (* q00 r00) (* q01 r10))
            a10 (+ (* q10 r00) (* q11 r10))
            a01 (+ (* q00 r01) (* q01 r11))
            a11 (+ (* q10 r01) (* q11 r11))]
        (is (approx= a00 4.0 1e-4) "Reconstructed A(0,0)")
        (is (approx= a10 3.0 1e-4) "Reconstructed A(1,0)")
        (is (approx= a01 6.0 1e-4) "Reconstructed A(0,1)")
        (is (approx= a11 8.0 1e-4) "Reconstructed A(1,1)")))))

;; =============================================================================
;; Cholesky Decomposition Tests
;; =============================================================================

(deftest cholesky-basic
  (testing "Cholesky factorization of SPD matrix (float)"
    ;; [[4 2] [2 5]] is symmetric positive definite
    ;; Column-major: [4 2 2 5]
    (let [a [4.0 2.0 2.0 5.0]
          {:keys [L info]} (lapack-float/cholesky-factorize a 2)]
      (is (zero? info) "Cholesky should succeed")
      (is (some? L) "L should be returned")))

  (testing "Cholesky of non-SPD matrix fails (float)"
    ;; [[-1 0] [0 1]] is not positive definite
    (let [a [-1.0 0.0 0.0 1.0]
          {:keys [info]} (lapack-float/cholesky-factorize a 2)]
      (is (pos? info) "Cholesky should fail for non-SPD matrix"))))

(deftest cholesky-verify-reconstruction
  (testing "A = L * L^T reconstruction (float)"
    (let [a [4.0 2.0 2.0 5.0]
          {:keys [L info]} (lapack-float/cholesky-factorize a 2)]
      (is (zero? info))
      ;; L is lower triangular, L*L^T should equal A
      (let [l00 (aget ^floats L 0)
            l10 (aget ^floats L 1)
            l01 (aget ^floats L 2)  ;; Should be 0
            l11 (aget ^floats L 3)
            ;; A = L*L^T
            a00 (+ (* l00 l00) (* l01 l01))
            a10 (+ (* l10 l00) (* l11 l01))
            a01 (+ (* l00 l10) (* l01 l11))
            a11 (+ (* l10 l10) (* l11 l11))]
        (is (approx= l01 0.0 1e-6) "L should be lower triangular")
        (is (approx= a00 4.0 1e-4) "Reconstructed A(0,0)")
        (is (approx= a10 2.0 1e-4) "Reconstructed A(1,0)")
        (is (approx= a01 2.0 1e-4) "Reconstructed A(0,1)")
        (is (approx= a11 5.0 1e-4) "Reconstructed A(1,1)")))))

;; =============================================================================
;; SVD Tests
;; =============================================================================

(deftest svd-basic
  (testing "SVD of 2x2 matrix (float)"
    (let [a [3.0 1.0 1.0 3.0]  ;; [[3 1] [1 3]] symmetric
          {:keys [S U VT info]} (lapack-float/svd a 2 2)]
      (is (zero? info) "SVD should succeed")
      (is (some? S) "S should be returned")
      (is (= 2 (alength ^floats S)) "Should have 2 singular values")
      ;; Singular values of [[3 1] [1 3]] are 4 and 2
      ;; They are returned in descending order
      (is (approx= (aget ^floats S 0) 4.0 1e-4) "First singular value is 4")
      (is (approx= (aget ^floats S 1) 2.0 1e-4) "Second singular value is 2")))

  (testing "SVD of rectangular matrix (float)"
    (let [a [1.0 2.0 3.0 4.0 5.0 6.0]  ;; 3x2 matrix
          {:keys [S info]} (lapack-float/svd a 3 2)]
      (is (zero? info) "SVD should succeed for rectangular")
      (is (= 2 (alength ^floats S)) "Should have min(3,2)=2 singular values"))))

;; =============================================================================
;; Eigenvalue Decomposition Tests
;; =============================================================================

(deftest symmetric-eigenvalue-basic
  (testing "Symmetric eigenvalue decomposition of 2x2 matrix (float)"
    ;; [[1 2] [2 4]] has eigenvalues 0 and 5
    ;; Column-major: [1 2 2 4]
    (let [a [1.0 2.0 2.0 4.0]
          {:keys [eigenvalues info]} (lapack-float/symmetric-eigenvalue a 2)]
      (is (zero? info) "Should succeed")
      ;; Eigenvalues are returned in ascending order
      (is (approx= (aget ^floats eigenvalues 0) 0.0 1e-4) "First eigenvalue ~0")
      (is (approx= (aget ^floats eigenvalues 1) 5.0 1e-4) "Second eigenvalue ~5")))

  (testing "Eigenvalues of identity matrix are all 1 (float)"
    (let [a [1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0]
          {:keys [eigenvalues info]} (lapack-float/symmetric-eigenvalue a 3)]
      (is (zero? info))
      (is (approx= (aget ^floats eigenvalues 0) 1.0 1e-4))
      (is (approx= (aget ^floats eigenvalues 1) 1.0 1e-4))
      (is (approx= (aget ^floats eigenvalues 2) 1.0 1e-4)))))

(deftest eigenvalue-general-basic
  (testing "General eigenvalue decomposition with real eigenvalues (float)"
    ;; [[3 0] [0 2]] has eigenvalues 3 and 2
    (let [a [3.0 0.0 0.0 2.0]
          {:keys [eigenvalues-real eigenvalues-imag info]} (lapack-float/eigenvalue-decomposition a 2)]
      (is (zero? info))
      ;; Both imaginary parts should be 0
      (is (approx= (aget ^floats eigenvalues-imag 0) 0.0 1e-4))
      (is (approx= (aget ^floats eigenvalues-imag 1) 0.0 1e-4))
      ;; Real parts should be 2 and 3 (order not guaranteed)
      (let [vals (set [(aget ^floats eigenvalues-real 0) (aget ^floats eigenvalues-real 1)])]
        (is (some #(approx= % 2.0 1e-4) vals))
        (is (some #(approx= % 3.0 1e-4) vals)))))

  (testing "General eigenvalue decomposition with complex eigenvalues (float)"
    ;; [[0 -1] [1 0]] has eigenvalues +/- i
    (let [a [0.0 1.0 -1.0 0.0]
          {:keys [eigenvalues-real eigenvalues-imag info]} (lapack-float/eigenvalue-decomposition a 2)]
      (is (zero? info) "Should succeed")
      ;; Real parts are 0
      (is (approx= (aget ^floats eigenvalues-real 0) 0.0 1e-4))
      (is (approx= (aget ^floats eigenvalues-real 1) 0.0 1e-4))
      ;; Imaginary parts are +/- 1
      (is (approx= (Math/abs (aget ^floats eigenvalues-imag 0)) 1.0 1e-4))
      (is (approx= (Math/abs (aget ^floats eigenvalues-imag 1)) 1.0 1e-4)))))

;; =============================================================================
;; Linear Solver Tests
;; =============================================================================

(deftest linear-solve-basic
  (testing "Basic linear system solve A*x = b (float)"
    ;; [[3 1] [1 2]] * [2 3] = [9 8]
    (let [a [3.0 1.0 1.0 2.0]
          b [9.0 8.0]
          {:keys [x info]} (lapack-float/linear-solve a b 2)]
      (is (zero? info) "Should succeed")
      (is (approx= (aget ^floats x 0) 2.0 1e-4) "x[0] = 2")
      (is (approx= (aget ^floats x 1) 3.0 1e-4) "x[1] = 3")))

  (testing "Solve with identity matrix (float)"
    (let [a [1.0 0.0 0.0 1.0]
          b [5.0 7.0]
          {:keys [x info]} (lapack-float/linear-solve a b 2)]
      (is (zero? info))
      (is (approx= (aget ^floats x 0) 5.0 1e-4))
      (is (approx= (aget ^floats x 1) 7.0 1e-4))))

  (testing "Singular matrix should return info > 0 (float)"
    (let [a [1.0 2.0 2.0 4.0]
          b [3.0 6.0]
          {:keys [info]} (lapack-float/linear-solve a b 2)]
      (is (pos? info) "Singular matrix should have info > 0"))))

(deftest least-squares-basic
  (testing "Least squares for overdetermined system (float)"
    ;; 3 equations, 2 unknowns
    (let [a [1.0 1.0 1.0 1.0 2.0 3.0]
          b [1.0 2.0 2.0]
          {:keys [x info]} (lapack-float/least-squares a b 3 2)]
      (is (zero? info) "Should succeed")
      (is (= 2 (alength ^floats x)) "Solution should have 2 elements")
      (is (Float/isFinite (aget ^floats x 0)))
      (is (Float/isFinite (aget ^floats x 1)))))

  (testing "Least squares with exact solution (float)"
    ;; [[1 0] [0 1] [1 1]] * [1 2] = [1 2 3]
    (let [a [1.0 0.0 1.0 0.0 1.0 1.0]
          b [1.0 2.0 3.0]
          {:keys [x info]} (lapack-float/least-squares a b 3 2)]
      (is (zero? info))
      (is (approx= (aget ^floats x 0) 1.0 1e-4) "x[0] = 1")
      (is (approx= (aget ^floats x 1) 2.0 1e-4) "x[1] = 2"))))

;; =============================================================================
;; Matrix Inverse Tests
;; =============================================================================

(deftest matrix-inverse-basic
  (testing "Inverse of 2x2 matrix (float)"
    ;; [[4 7] [2 6]] has det = 24 - 14 = 10
    ;; inv = 1/10 * [[6 -7] [-2 4]] = [[0.6 -0.7] [-0.2 0.4]]
    (let [a [4.0 2.0 7.0 6.0]
          {:keys [inv info]} (lapack-float/matrix-inverse a 2)]
      (is (zero? info) "Should succeed")
      (is (approx= (aget ^floats inv 0) 0.6 1e-4) "inv[0,0] = 0.6")
      (is (approx= (aget ^floats inv 1) -0.2 1e-4) "inv[1,0] = -0.2")
      (is (approx= (aget ^floats inv 2) -0.7 1e-4) "inv[0,1] = -0.7")
      (is (approx= (aget ^floats inv 3) 0.4 1e-4) "inv[1,1] = 0.4")))

  (testing "Inverse of identity matrix is identity (float)"
    (let [a [1.0 0.0 0.0 1.0]
          {:keys [inv info]} (lapack-float/matrix-inverse a 2)]
      (is (zero? info))
      (is (approx= (aget ^floats inv 0) 1.0 1e-4))
      (is (approx= (aget ^floats inv 1) 0.0 1e-4))
      (is (approx= (aget ^floats inv 2) 0.0 1e-4))
      (is (approx= (aget ^floats inv 3) 1.0 1e-4))))

  (testing "Singular matrix should have info > 0 (float)"
    (let [a [1.0 2.0 2.0 4.0]
          {:keys [info]} (lapack-float/matrix-inverse a 2)]
      (is (pos? info) "Singular matrix should fail"))))

;; =============================================================================
;; Matrix Norm Tests
;; =============================================================================

(deftest matrix-norm-tests
  (testing "Frobenius norm of 2x2 matrix (float)"
    ;; [[1 2] [3 4]] in column-major: [1 3 2 4]
    ;; Frobenius = sqrt(1^2 + 3^2 + 2^2 + 4^2) = sqrt(30) ~ 5.477
    (let [a [1.0 3.0 2.0 4.0]]
      (is (approx= (lapack-float/matrix-norm a 2 2 :fro) (Math/sqrt 30.0) 1e-4))))

  (testing "1-norm of 2x2 matrix (float)"
    ;; 1-norm = max column sum = max(|1|+|3|, |2|+|4|) = max(4, 6) = 6
    (let [a [1.0 3.0 2.0 4.0]]
      (is (approx= (lapack-float/matrix-norm a 2 2 :one) 6.0 1e-4))))

  (testing "Infinity norm of 2x2 matrix (float)"
    ;; inf-norm = max row sum = max(|1|+|2|, |3|+|4|) = max(3, 7) = 7
    (let [a [1.0 3.0 2.0 4.0]]
      (is (approx= (lapack-float/matrix-norm a 2 2 :inf) 7.0 1e-4))))

  (testing "Max norm of 2x2 matrix (float)"
    (let [a [1.0 3.0 2.0 4.0]]
      (is (approx= (lapack-float/matrix-norm a 2 2 :max) 4.0 1e-4)))))

;; =============================================================================
;; Eigenpair Verification Tests
;; =============================================================================

(deftest eigen-verify-eigenpair
  (testing "Verify A*v = lambda*v for eigenpair (float)"
    ;; Symmetric matrix [[2 1] [1 2]] has eigenvalues 1 and 3
    (let [a [2.0 1.0 1.0 2.0]
          {:keys [eigenvalues eigenvectors info]} (lapack-float/symmetric-eigenvalue a 2)]
      (is (zero? info))
      ;; Eigenvalues should be 1 and 3 (ascending order)
      (is (approx= (aget ^floats eigenvalues 0) 1.0 1e-4) "First eigenvalue is 1")
      (is (approx= (aget ^floats eigenvalues 1) 3.0 1e-4) "Second eigenvalue is 3")
      ;; For each eigenpair, verify A*v = lambda*v
      (doseq [i (range 2)]
        (let [lambda (aget ^floats eigenvalues i)
              v0 (aget ^floats eigenvectors i)
              v1 (aget ^floats eigenvectors (+ 2 i))
              ;; A*v
              av0 (+ (* 2.0 v0) (* 1.0 v1))
              av1 (+ (* 1.0 v0) (* 2.0 v1))
              ;; lambda*v
              lv0 (* lambda v0)
              lv1 (* lambda v1)]
          (is (approx= av0 lv0 1e-4)
              (str "A*v = lambda*v component 0 for eigenvalue " lambda))
          (is (approx= av1 lv1 1e-4)
              (str "A*v = lambda*v component 1 for eigenvalue " lambda)))))))

;; =============================================================================
;; Inverse Verification Test
;; =============================================================================

(deftest verify-inverse-multiplication
  (testing "A * A^-1 = I (float)"
    (let [a [4.0 2.0 7.0 6.0]  ;; [[4 7] [2 6]]
          {:keys [inv info]} (lapack-float/matrix-inverse a 2)]
      (is (zero? info))
      ;; Compute A * A^-1
      (let [a00 4.0 a01 7.0 a10 2.0 a11 6.0
            b00 (aget ^floats inv 0) b01 (aget ^floats inv 2)
            b10 (aget ^floats inv 1) b11 (aget ^floats inv 3)
            ;; C = A * B (column-major multiplication)
            c00 (+ (* a00 b00) (* a01 b10))
            c10 (+ (* a10 b00) (* a11 b10))
            c01 (+ (* a00 b01) (* a01 b11))
            c11 (+ (* a10 b01) (* a11 b11))]
        (is (approx= c00 1.0 1e-4) "C(0,0) = 1")
        (is (approx= c10 0.0 1e-4) "C(1,0) = 0")
        (is (approx= c01 0.0 1e-4) "C(0,1) = 0")
        (is (approx= c11 1.0 1e-4) "C(1,1) = 1")))))
