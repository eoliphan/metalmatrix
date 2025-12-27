(ns metalmatrix.impl.protocols.linear-algebra-test
  "Tests for PLUDecomposition protocol in metalmatrix.impl.protocols.linear-algebra.

   Verifies:
   - LU decomposition produces valid L, U, and P matrices
   - P*A = L*U (within tolerance)
   - L is lower triangular with unit diagonal
   - U is upper triangular
   - Singular matrix handling

   Test categories:
   - Basic 2x2 and 3x3 matrices
   - Identity matrices (trivial decomposition)
   - Matrices requiring pivoting
   - Singular matrix detection
   - Reconstruction verification (P*A = L*U)"
  (:require [clojure.test :refer [deftest testing is]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.linear-algebra]  ; Load protocol extensions
            [metalmatrix.impl.protocols.mandatory]       ; Load mandatory protocols
            [metalmatrix.impl.protocols.blas :as blas]   ; For gemm!
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrices-approx=
  "Check if two matrices have approximately equal elements."
  ([a b] (matrices-approx= a b 1e-10))
  ([a b epsilon]
   (and (= (:rows a) (:rows b))
        (= (:cols a) (:cols b))
        (every? true?
                (for [i (range (:rows a))
                      j (range (:cols a))]
                  (approx= (base/mget a i j)
                           (base/mget b i j)
                           epsilon))))))

(defn is-lower-triangular-with-unit-diagonal?
  "Check if matrix L is lower triangular with 1s on the diagonal."
  [L epsilon]
  (let [n (:rows L)]
    (every? true?
            (for [i (range n)
                  j (range n)]
              (cond
                ;; Diagonal should be 1.0
                (== i j) (approx= 1.0 (base/mget L i j) epsilon)
                ;; Above diagonal should be 0.0
                (< i j) (approx= 0.0 (base/mget L i j) epsilon)
                ;; Below diagonal can be anything
                :else true)))))

(defn is-upper-triangular?
  "Check if matrix U is upper triangular (zeros below diagonal)."
  [U epsilon]
  (let [n (:rows U)]
    (every? true?
            (for [i (range n)
                  j (range n)]
              (if (> i j)
                (approx= 0.0 (base/mget U i j) epsilon)
                true)))))

(defn is-permutation-matrix?
  "Check if P is a valid permutation matrix.
   Each row and column should have exactly one 1, rest 0s."
  [P epsilon]
  (let [n (:rows P)]
    (and
     ;; Each row has exactly one 1.0
     (every? true?
             (for [i (range n)]
               (let [row-sum (reduce + (for [j (range n)] (base/mget P i j)))]
                 (approx= 1.0 row-sum epsilon))))
     ;; Each column has exactly one 1.0
     (every? true?
             (for [j (range n)]
               (let [col-sum (reduce + (for [i (range n)] (base/mget P i j)))]
                 (approx= 1.0 col-sum epsilon))))
     ;; Each element is either 0 or 1
     (every? true?
             (for [i (range n)
                   j (range n)]
               (let [v (base/mget P i j)]
                 (or (approx= 0.0 v epsilon)
                     (approx= 1.0 v epsilon))))))))

(defn matrix-multiply
  "Multiply two matrices using BLAS gemm!.
   Returns a new matrix C = A * B."
  [A B]
  (let [m (:rows A)
        n (:cols B)
        C (base/zeros m n)]
    (blas/gemm! C A B 1.0 0.0)
    C))

;; =============================================================================
;; Basic LU Decomposition Tests
;; =============================================================================

(deftest lu-basic-2x2-test
  (testing "LU decomposition of 2x2 matrix [[4 3] [6 3]]"
    (with-open [A (base/->accelerate-matrix [[4 3] [6 3]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (is (instance? AccelerateMatrix L) "L should be an AccelerateMatrix")
          (is (instance? AccelerateMatrix U) "U should be an AccelerateMatrix")
          (is (instance? AccelerateMatrix P) "P should be an AccelerateMatrix")

          (is (= [2 2] (:shape L)) "L should be 2x2")
          (is (= [2 2] (:shape U)) "U should be 2x2")
          (is (= [2 2] (:shape P)) "P should be 2x2")

          (is (is-lower-triangular-with-unit-diagonal? L 1e-10)
              "L should be lower triangular with unit diagonal")
          (is (is-upper-triangular? U 1e-10)
              "U should be upper triangular")
          (is (is-permutation-matrix? P 1e-10)
              "P should be a valid permutation matrix")
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

(deftest lu-basic-3x3-test
  (testing "LU decomposition of 3x3 matrix"
    (with-open [A (base/->accelerate-matrix [[2 1 1]
                                             [4 3 3]
                                             [8 7 9]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (is (= [3 3] (:shape L)) "L should be 3x3")
          (is (= [3 3] (:shape U)) "U should be 3x3")
          (is (= [3 3] (:shape P)) "P should be 3x3")

          (is (is-lower-triangular-with-unit-diagonal? L 1e-10)
              "L should be lower triangular with unit diagonal")
          (is (is-upper-triangular? U 1e-10)
              "U should be upper triangular")
          (is (is-permutation-matrix? P 1e-10)
              "P should be a valid permutation matrix")
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

;; =============================================================================
;; P*A = L*U Verification Tests
;; =============================================================================

(deftest lu-reconstruction-2x2-test
  (testing "P*A = L*U for 2x2 matrix"
    (with-open [A (base/->accelerate-matrix [[4 3] [6 3]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (with-open [PA (matrix-multiply P A)
                      LU (matrix-multiply L U)]
            (is (matrices-approx= PA LU 1e-10)
                "P*A should equal L*U"))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

(deftest lu-reconstruction-3x3-test
  (testing "P*A = L*U for 3x3 matrix"
    (with-open [A (base/->accelerate-matrix [[2 1 1]
                                             [4 3 3]
                                             [8 7 9]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (with-open [PA (matrix-multiply P A)
                      LU (matrix-multiply L U)]
            (is (matrices-approx= PA LU 1e-10)
                "P*A should equal L*U for 3x3 matrix"))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

(deftest lu-reconstruction-4x4-test
  (testing "P*A = L*U for 4x4 matrix requiring pivoting"
    (with-open [A (base/->accelerate-matrix [[1 2 3 4]
                                             [5 6 7 8]
                                             [2 6 4 8]
                                             [3 1 1 2]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (with-open [PA (matrix-multiply P A)
                      LU (matrix-multiply L U)]
            (is (matrices-approx= PA LU 1e-10)
                "P*A should equal L*U for 4x4 matrix"))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

;; =============================================================================
;; Identity Matrix Tests
;; =============================================================================

(deftest lu-identity-matrix-test
  (testing "LU decomposition of 3x3 identity matrix"
    (with-open [I (base/identity-matrix 3)]
      (let [result (mp/lu I nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          ;; For identity matrix: L = I, U = I, P = I
          (is (is-lower-triangular-with-unit-diagonal? L 1e-10))
          (is (is-upper-triangular? U 1e-10))
          (is (is-permutation-matrix? P 1e-10))

          ;; Verify U is also identity for identity input
          (dotimes [i 3]
            (is (approx= 1.0 (base/mget U i i) 1e-10)
                "U diagonal should be 1 for identity matrix")
            (dotimes [j 3]
              (when (not= i j)
                (is (approx= 0.0 (base/mget U i j) 1e-10)
                    "U off-diagonal should be 0 for identity matrix"))))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

;; =============================================================================
;; Pivoting Required Tests
;; =============================================================================

(deftest lu-pivoting-required-test
  (testing "LU decomposition of matrix requiring pivoting (zero on diagonal)"
    (with-open [A (base/->accelerate-matrix [[0 1]
                                             [1 1]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (is (is-lower-triangular-with-unit-diagonal? L 1e-10))
          (is (is-upper-triangular? U 1e-10))
          (is (is-permutation-matrix? P 1e-10))

          ;; P should not be identity (pivoting occurred)
          (with-open [I (base/identity-matrix 2)]
            (is (not (matrices-approx= P I 1e-10))
                "P should not be identity when pivoting is required"))

          ;; Verify reconstruction
          (with-open [PA (matrix-multiply P A)
                      LU (matrix-multiply L U)]
            (is (matrices-approx= PA LU 1e-10)
                "P*A should equal L*U even with pivoting"))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

;; =============================================================================
;; Singular Matrix Tests
;; =============================================================================

(deftest lu-singular-matrix-test
  (testing "LU decomposition of singular matrix returns singular? true"
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [2 4]])]  ; Row 2 = 2 * Row 1
      (let [result (mp/lu A nil)]
        (try
          (is (:singular? result)
              "Singular matrix should be flagged as singular")
          (finally
            (when-let [L (:L result)] (.close L))
            (when-let [U (:U result)] (.close U))
            (when-let [P (:P result)] (.close P))))))))

(deftest lu-singular-3x3-matrix-test
  (testing "LU decomposition of 3x3 singular matrix with zero row"
    ;; Use a matrix with a row of zeros to guarantee exact singularity
    (with-open [A (base/->accelerate-matrix [[1 2 3]
                                             [0 0 0]
                                             [4 5 6]])]
      (let [result (mp/lu A nil)]
        (try
          (is (:singular? result)
              "Matrix with zero row should be flagged as singular")
          (finally
            (when-let [L (:L result)] (.close L))
            (when-let [U (:U result)] (.close U))
            (when-let [P (:P result)] (.close P)))))))

  (testing "LU decomposition of 3x3 numerically singular matrix"
    ;; [[1 2 3] [4 5 6] [7 8 9]] is singular (row3 = 2*row2 - row1)
    ;; but floating-point may produce near-zero instead of exact zero
    (with-open [A (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]
                                             [7 8 9]])]
      (let [result (mp/lu A nil)
            U (:U result)]
        (try
          ;; Check that the last diagonal element of U is essentially zero
          ;; (which indicates numerical singularity)
          (let [u22 (base/mget U 2 2)]
            (is (< (Math/abs u22) 1e-10)
                "Numerically singular matrix should have near-zero U diagonal"))
          (finally
            (when-let [L (:L result)] (.close L))
            (when U (.close U))
            (when-let [P (:P result)] (.close P))))))))

;; =============================================================================
;; Non-Square Matrix Error Test
;; =============================================================================

(deftest lu-non-square-matrix-throws-test
  (testing "LU decomposition of non-square matrix throws exception"
    (with-open [A (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"square"
                            (mp/lu A nil))
          "Non-square matrix should throw exception"))))

;; =============================================================================
;; Return Options Test
;; =============================================================================

(deftest lu-return-options-test
  (testing "LU decomposition with :return option"
    (with-open [A (base/->accelerate-matrix [[4 3] [6 3]])]
      (let [result (mp/lu A {:return [:L :U]})]
        (try
          (is (contains? result :L) "Result should contain :L")
          (is (contains? result :U) "Result should contain :U")
          (is (not (contains? result :P)) "Result should not contain :P when not requested")
          (finally
            (when-let [L (:L result)] (.close L))
            (when-let [U (:U result)] (.close U)))))))

  (testing "LU decomposition with :return [:P] only"
    (with-open [A (base/->accelerate-matrix [[4 3] [6 3]])]
      (let [result (mp/lu A {:return [:P]})]
        (try
          (is (contains? result :P) "Result should contain :P")
          (is (not (contains? result :L)) "Result should not contain :L when not requested")
          (is (not (contains? result :U)) "Result should not contain :U when not requested")
          (finally
            (when-let [P (:P result)] (.close P))))))))

;; =============================================================================
;; Edge Cases
;; =============================================================================

(deftest lu-1x1-matrix-test
  (testing "LU decomposition of 1x1 matrix"
    (with-open [A (base/->accelerate-matrix [[5.0]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (is (= [1 1] (:shape L)))
          (is (= [1 1] (:shape U)))
          (is (= [1 1] (:shape P)))

          ;; L should be [1], U should be [5], P should be [1]
          (is (approx= 1.0 (base/mget L 0 0) 1e-10))
          (is (approx= 5.0 (base/mget U 0 0) 1e-10))
          (is (approx= 1.0 (base/mget P 0 0) 1e-10))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

(deftest lu-diagonal-matrix-test
  (testing "LU decomposition of diagonal matrix"
    (with-open [A (base/->accelerate-matrix [[2 0 0]
                                             [0 3 0]
                                             [0 0 4]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          ;; For diagonal matrix: L = I, U = A, P = I
          (is (is-lower-triangular-with-unit-diagonal? L 1e-10))
          (is (is-upper-triangular? U 1e-10))

          ;; U diagonal should match A diagonal
          (is (approx= 2.0 (base/mget U 0 0) 1e-10))
          (is (approx= 3.0 (base/mget U 1 1) 1e-10))
          (is (approx= 4.0 (base/mget U 2 2) 1e-10))

          ;; Verify reconstruction
          (with-open [PA (matrix-multiply P A)
                      LU (matrix-multiply L U)]
            (is (matrices-approx= PA LU 1e-10)))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

(deftest lu-floating-point-precision-test
  (testing "LU decomposition with floating point values"
    (with-open [A (base/->accelerate-matrix [[1.5 2.5]
                                             [3.7 4.2]])]
      (let [result (mp/lu A nil)
            L (:L result)
            U (:U result)
            P (:P result)]
        (try
          (is (is-lower-triangular-with-unit-diagonal? L 1e-10))
          (is (is-upper-triangular? U 1e-10))

          ;; Verify reconstruction
          (with-open [PA (matrix-multiply P A)
                      LU (matrix-multiply L U)]
            (is (matrices-approx= PA LU 1e-10)
                "P*A = L*U should hold for floating point matrices"))
          (finally
            (when L (.close L))
            (when U (.close U))
            (when P (.close P))))))))

;; =============================================================================
;; QR Decomposition Helper Functions
;; =============================================================================

(defn is-orthogonal?
  "Check if Q is orthogonal (Q^T * Q = I within tolerance)."
  [Q epsilon]
  (let [rows (.-rows Q)
        cols (.-cols Q)]
    ;; Q^T * Q should be identity (cols x cols)
    (with-open [Qt (base/->accelerate-matrix
                    (vec (for [j (range cols)]
                           (vec (for [i (range rows)]
                                  (base/mget Q i j))))))]
      (with-open [QtQ (matrix-multiply Qt Q)]
        (every? true?
                (for [i (range cols)
                      j (range cols)]
                  (approx= (base/mget QtQ i j)
                           (if (= i j) 1.0 0.0)
                           epsilon)))))))

;; =============================================================================
;; QR Decomposition Tests
;; =============================================================================

(deftest qr-basic-2x2-test
  (testing "QR decomposition of basic 2x2 matrix"
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [3 4]])]
      (let [result (mp/qr A nil)
            Q (:Q result)
            R (:R result)]
        (try
          (is (instance? AccelerateMatrix Q))
          (is (instance? AccelerateMatrix R))
          (is (= [2 2] [(:rows Q) (:cols Q)]))
          (is (= [2 2] [(:rows R) (:cols R)]))

          ;; Verify A = Q*R
          (with-open [QR (matrix-multiply Q R)]
            (is (matrices-approx= A QR 1e-10)
                "A = Q*R should hold"))

          ;; Q should be orthogonal
          (is (is-orthogonal? Q 1e-10)
              "Q should be orthogonal")

          ;; R should be upper triangular
          (is (is-upper-triangular? R 1e-10)
              "R should be upper triangular")
          (finally
            (when Q (.close Q))
            (when R (.close R))))))))

(deftest qr-basic-3x3-test
  (testing "QR decomposition of 3x3 matrix"
    (with-open [A (base/->accelerate-matrix [[12 -51 4]
                                             [6 167 -68]
                                             [-4 24 -41]])]
      (let [result (mp/qr A nil)
            Q (:Q result)
            R (:R result)]
        (try
          (is (= [3 3] [(:rows Q) (:cols Q)]))
          (is (= [3 3] [(:rows R) (:cols R)]))

          ;; Verify A = Q*R
          (with-open [QR (matrix-multiply Q R)]
            (is (matrices-approx= A QR 1e-10)
                "A = Q*R should hold for 3x3 matrix"))

          (is (is-orthogonal? Q 1e-10))
          (is (is-upper-triangular? R 1e-10))
          (finally
            (when Q (.close Q))
            (when R (.close R))))))))

(deftest qr-tall-matrix-test
  (testing "QR decomposition of tall matrix (m > n)"
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [3 4]
                                             [5 6]])]
      (let [result (mp/qr A nil)
            Q (:Q result)
            R (:R result)]
        (try
          ;; Q should be 3x2 (thin Q), R should be 2x2
          (is (= [3 2] [(:rows Q) (:cols Q)])
              "Q should be m x min(m,n)")
          (is (= [2 2] [(:rows R) (:cols R)])
              "R should be min(m,n) x n")

          ;; Verify A = Q*R
          (with-open [QR (matrix-multiply Q R)]
            (is (matrices-approx= A QR 1e-10)
                "A = Q*R should hold for tall matrix"))

          (is (is-orthogonal? Q 1e-10))
          (is (is-upper-triangular? R 1e-10))
          (finally
            (when Q (.close Q))
            (when R (.close R))))))))

(deftest qr-wide-matrix-test
  (testing "QR decomposition of wide matrix (m < n)"
    (with-open [A (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (let [result (mp/qr A nil)
            Q (:Q result)
            R (:R result)]
        (try
          ;; Q should be 2x2, R should be 2x3
          (is (= [2 2] [(:rows Q) (:cols Q)])
              "Q should be m x min(m,n)")
          (is (= [2 3] [(:rows R) (:cols R)])
              "R should be min(m,n) x n")

          ;; Verify A = Q*R
          (with-open [QR (matrix-multiply Q R)]
            (is (matrices-approx= A QR 1e-10)
                "A = Q*R should hold for wide matrix"))

          (is (is-orthogonal? Q 1e-10))
          (is (is-upper-triangular? R 1e-10))
          (finally
            (when Q (.close Q))
            (when R (.close R))))))))

(deftest qr-identity-test
  (testing "QR decomposition of identity matrix"
    (with-open [A (base/->accelerate-matrix [[1 0 0]
                                             [0 1 0]
                                             [0 0 1]])]
      (let [result (mp/qr A nil)
            Q (:Q result)
            R (:R result)]
        (try
          ;; For identity: Q = I (possibly with sign flips), R = I (possibly with sign flips)
          ;; But Q*R should still equal I
          (with-open [QR (matrix-multiply Q R)]
            (is (matrices-approx= A QR 1e-10)
                "A = Q*R should hold for identity matrix"))

          (is (is-orthogonal? Q 1e-10))
          (is (is-upper-triangular? R 1e-10))
          (finally
            (when Q (.close Q))
            (when R (.close R))))))))

(deftest qr-return-options-test
  (testing "QR decomposition with :return option"
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [3 4]])]
      ;; Request only Q
      (let [result (mp/qr A {:return [:Q]})
            Q (:Q result)]
        (try
          (is (some? Q) "Should return Q")
          (is (nil? (:R result)) "Should not return R")
          (finally
            (when Q (.close Q)))))

      ;; Request only R
      (let [result (mp/qr A {:return [:R]})
            R (:R result)]
        (try
          (is (nil? (:Q result)) "Should not return Q")
          (is (some? R) "Should return R")
          (finally
            (when R (.close R))))))))

;; =============================================================================
;; Cholesky Decomposition Tests
;; =============================================================================

(defn is-lower-triangular?
  "Check if matrix L is lower triangular (zeros above diagonal)."
  [L epsilon]
  (let [rows (.-rows L)
        cols (.-cols L)]
    (every? true?
            (for [i (range rows)
                  j (range cols)
                  :when (< i j)]  ; above diagonal
              (approx= (base/mget L i j) 0.0 epsilon)))))

(defn transpose-matrix
  "Create transpose of matrix A."
  ^AccelerateMatrix [^AccelerateMatrix A]
  (let [rows (.-rows A)
        cols (.-cols A)]
    (base/->accelerate-matrix
     (vec (for [j (range cols)]
            (vec (for [i (range rows)]
                   (base/mget A i j))))))))

(deftest cholesky-basic-test
  (testing "Cholesky decomposition of 2x2 symmetric positive definite matrix"
    ;; Matrix [[4 2] [2 5]] - symmetric positive definite
    (with-open [A (base/->accelerate-matrix [[4 2]
                                             [2 5]])]
      (let [result (mp/cholesky A nil)
            L (:L result)]
        (try
          ;; Verify L * L^T = A
          (with-open [Lt (transpose-matrix L)
                      LLt (matrix-multiply L Lt)]
            (is (matrices-approx= A LLt 1e-10)
                "A = L * L^T should hold"))

          ;; Verify L is lower triangular
          (is (is-lower-triangular? L 1e-10)
              "L should be lower triangular")

          (finally
            (when L (.close L))))))))

(deftest cholesky-3x3-test
  (testing "Cholesky decomposition of 3x3 symmetric positive definite matrix"
    ;; Matrix from phase-3 doc: [[4 12 -16] [12 37 -43] [-16 -43 98]]
    (with-open [A (base/->accelerate-matrix [[4 12 -16]
                                             [12 37 -43]
                                             [-16 -43 98]])]
      (let [result (mp/cholesky A nil)
            L (:L result)]
        (try
          ;; Verify L * L^T = A
          (with-open [Lt (transpose-matrix L)
                      LLt (matrix-multiply L Lt)]
            (is (matrices-approx= A LLt 1e-10)
                "A = L * L^T should hold for 3x3"))

          ;; Verify L is lower triangular
          (is (is-lower-triangular? L 1e-10)
              "L should be lower triangular")

          (finally
            (when L (.close L))))))))

(deftest cholesky-identity-test
  (testing "Cholesky decomposition of identity matrix"
    ;; Identity is SPD, Cholesky should return identity
    (with-open [A (base/->accelerate-matrix [[1 0 0]
                                             [0 1 0]
                                             [0 0 1]])]
      (let [result (mp/cholesky A nil)
            L (:L result)]
        (try
          ;; L should be identity (for identity input)
          (with-open [Lt (transpose-matrix L)
                      LLt (matrix-multiply L Lt)]
            (is (matrices-approx= A LLt 1e-10)
                "A = L * L^T should hold for identity"))

          (is (is-lower-triangular? L 1e-10))

          (finally
            (when L (.close L))))))))

(deftest cholesky-not-positive-definite-test
  (testing "Cholesky decomposition throws for non-positive-definite matrix"
    ;; [[1 2] [2 1]] has eigenvalues 3 and -1, so not positive definite
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [2 1]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"not positive definite"
                            (mp/cholesky A nil))
          "Should throw for non-positive-definite matrix"))))

(deftest cholesky-not-symmetric-test
  (testing "Cholesky decomposition throws for non-symmetric matrix"
    ;; [[1 2] [3 4]] is not symmetric
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [3 4]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"symmetric"
                            (mp/cholesky A nil))
          "Should throw for non-symmetric matrix"))))

(deftest cholesky-not-square-test
  (testing "Cholesky decomposition throws for non-square matrix"
    (with-open [A (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"square"
                            (mp/cholesky A nil))
          "Should throw for non-square matrix"))))

(deftest cholesky-return-options-test
  (testing "Cholesky decomposition with :return option"
    (with-open [A (base/->accelerate-matrix [[4 2]
                                             [2 5]])]
      (let [result (mp/cholesky A {:return [:L]})
            L (:L result)]
        (try
          (is (some? L) "Should return L")
          (finally
            (when L (.close L))))))))

;; =============================================================================
;; SVD Decomposition Tests
;; =============================================================================

(defn diag-matrix
  "Create a diagonal matrix from singular values vector.
   Returns an m x n matrix with s on the diagonal."
  ^AccelerateMatrix [s ^long m ^long n]
  (let [k (min m n)]
    (base/->accelerate-matrix
     (vec (for [i (range m)]
            (vec (for [j (range n)]
                   (if (and (= i j) (< i k))
                     (aget ^doubles s i)
                     0.0))))))))

(deftest svd-basic-2x2-test
  (testing "SVD decomposition of basic 2x2 matrix"
    (with-open [A (base/->accelerate-matrix [[3 0]
                                             [0 2]])]
      (let [result (mp/svd A nil)
            U (:U result)
            S (:S result)
            VT (:VT result)]
        (try
          ;; Verify A = U * diag(S) * VT
          ;; For diagonal matrix, singular values should be 3 and 2 (sorted descending)
          (is (approx= (aget ^doubles S 0) 3.0 1e-10) "First singular value should be 3")
          (is (approx= (aget ^doubles S 1) 2.0 1e-10) "Second singular value should be 2")

          ;; Verify reconstruction: A = U * diag(S) * VT
          (with-open [Sigma (diag-matrix S 2 2)
                      US (matrix-multiply U Sigma)
                      reconstructed (matrix-multiply US VT)]
            (is (matrices-approx= A reconstructed 1e-10)
                "A = U * diag(S) * VT should hold"))

          ;; Verify U is orthogonal
          (is (is-orthogonal? U 1e-10) "U should be orthogonal")

          ;; Verify VT rows are orthonormal (V is orthogonal, so VT * V = I)
          (with-open [V (transpose-matrix VT)]
            (is (is-orthogonal? V 1e-10) "V should be orthogonal"))

          (finally
            (when U (.close U))
            (when VT (.close VT))))))))

(deftest svd-rectangular-tall-test
  (testing "SVD decomposition of tall 3x2 matrix"
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [3 4]
                                             [5 6]])]
      (let [result (mp/svd A nil)
            U (:U result)
            S (:S result)
            VT (:VT result)]
        (try
          ;; U should be 3x2 (economy mode), VT should be 2x2
          (is (= 3 (.-rows U)) "U should have 3 rows")
          (is (= 2 (.-cols U)) "U should have 2 cols (economy mode)")
          (is (= 2 (.-rows VT)) "VT should have 2 rows")
          (is (= 2 (.-cols VT)) "VT should have 2 cols")
          (is (= 2 (alength ^doubles S)) "Should have 2 singular values")

          ;; Singular values should be positive and in decreasing order
          (is (> (aget ^doubles S 0) (aget ^doubles S 1))
              "Singular values should be in decreasing order")
          (is (pos? (aget ^doubles S 1)) "All singular values should be positive")

          ;; Verify reconstruction
          (with-open [Sigma (diag-matrix S 2 2)
                      US (matrix-multiply U Sigma)
                      reconstructed (matrix-multiply US VT)]
            (is (matrices-approx= A reconstructed 1e-10)
                "A = U * diag(S) * VT should hold for tall matrix"))

          (finally
            (when U (.close U))
            (when VT (.close VT))))))))

(deftest svd-rectangular-wide-test
  (testing "SVD decomposition of wide 2x3 matrix"
    (with-open [A (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (let [result (mp/svd A nil)
            U (:U result)
            S (:S result)
            VT (:VT result)]
        (try
          ;; U should be 2x2, VT should be 2x3 (economy mode)
          (is (= 2 (.-rows U)) "U should have 2 rows")
          (is (= 2 (.-cols U)) "U should have 2 cols")
          (is (= 2 (.-rows VT)) "VT should have 2 rows (economy mode)")
          (is (= 3 (.-cols VT)) "VT should have 3 cols")
          (is (= 2 (alength ^doubles S)) "Should have 2 singular values")

          ;; Verify reconstruction
          (with-open [Sigma (diag-matrix S 2 2)
                      US (matrix-multiply U Sigma)
                      reconstructed (matrix-multiply US VT)]
            (is (matrices-approx= A reconstructed 1e-10)
                "A = U * diag(S) * VT should hold for wide matrix"))

          (finally
            (when U (.close U))
            (when VT (.close VT))))))))

(deftest svd-identity-test
  (testing "SVD decomposition of identity matrix"
    (with-open [A (base/->accelerate-matrix [[1 0 0]
                                             [0 1 0]
                                             [0 0 1]])]
      (let [result (mp/svd A nil)
            U (:U result)
            S (:S result)
            VT (:VT result)]
        (try
          ;; All singular values should be 1
          (is (approx= (aget ^doubles S 0) 1.0 1e-10))
          (is (approx= (aget ^doubles S 1) 1.0 1e-10))
          (is (approx= (aget ^doubles S 2) 1.0 1e-10))

          ;; Reconstruction should give identity
          (with-open [Sigma (diag-matrix S 3 3)
                      US (matrix-multiply U Sigma)
                      reconstructed (matrix-multiply US VT)]
            (is (matrices-approx= A reconstructed 1e-10)))

          (finally
            (when U (.close U))
            (when VT (.close VT))))))))

(deftest svd-rank-deficient-test
  (testing "SVD decomposition of rank-1 matrix"
    ;; Matrix [[1 2] [2 4]] has rank 1 (rows are linearly dependent)
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [2 4]])]
      (let [result (mp/svd A nil)
            U (:U result)
            S (:S result)
            VT (:VT result)]
        (try
          ;; Second singular value should be ~0 (rank deficient)
          (is (approx= (aget ^doubles S 1) 0.0 1e-10)
              "Second singular value should be ~0 for rank-1 matrix")

          ;; First singular value should be non-zero
          (is (> (aget ^doubles S 0) 0.1)
              "First singular value should be significant")

          (finally
            (when U (.close U))
            (when VT (.close VT))))))))

(deftest svd-return-options-test
  (testing "SVD decomposition with :return option"
    (with-open [A (base/->accelerate-matrix [[1 2]
                                             [3 4]])]
      ;; Request only S
      (let [result (mp/svd A {:return [:S]})
            S (:S result)]
        (is (some? S) "Should return S")
        (is (nil? (:U result)) "Should not return U")
        (is (nil? (:VT result)) "Should not return VT"))

      ;; Request U and VT
      (let [result (mp/svd A {:return [:U :VT]})
            U (:U result)
            VT (:VT result)]
        (try
          (is (some? U) "Should return U")
          (is (some? VT) "Should return VT")
          (is (nil? (:S result)) "Should not return S")
          (finally
            (when U (.close U))
            (when VT (.close VT))))))))
