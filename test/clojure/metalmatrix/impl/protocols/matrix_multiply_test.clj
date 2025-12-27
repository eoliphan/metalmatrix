(ns metalmatrix.impl.protocols.matrix-multiply-test
  "Tests for matrix multiplication protocol in metalmatrix.impl.protocols.matrix-multiply.

   Verifies:
   - PMatrixMultiply: matrix-multiply using cblas_dgemm

   Test categories:
   - Square matrix multiplication: A*B where both are n x n
   - Rectangular matrix multiplication: various shapes
   - Dimension mismatch error handling
   - Identity matrix multiplication
   - Scalar multiplication via matrix-multiply
   - Large matrix multiplication"
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.arithmetic]       ; Load all arithmetic protocols including matrix-multiply
            [metalmatrix.impl.protocols.mandatory]        ; Load mandatory protocols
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
   (and (= (:shape a) (:shape b))
        (every? true?
                (for [i (range (:rows a))
                      j (range (:cols a))]
                  (approx= (base/mget a i j)
                           (base/mget b i j)
                           epsilon))))))

;; =============================================================================
;; Square Matrix Multiplication Tests
;; =============================================================================

(deftest matrix-multiply-2x2-test
  (testing "Square matrix multiplication: A*B where A=[[1 2] [3 4]], B=[[5 6] [7 8]]"
    ;; Expected: [[1*5+2*7  1*6+2*8]   = [[19 22]
    ;;            [3*5+4*7  3*6+4*8]]     [43 50]]
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                result (mp/matrix-multiply a b)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Result shape should be [2 2]")
      ;; Row 0
      (is (approx= 19.0 (base/mget result 0 0))
          "Element [0,0] should be 1*5+2*7=19")
      (is (approx= 22.0 (base/mget result 0 1))
          "Element [0,1] should be 1*6+2*8=22")
      ;; Row 1
      (is (approx= 43.0 (base/mget result 1 0))
          "Element [1,0] should be 3*5+4*7=43")
      (is (approx= 50.0 (base/mget result 1 1))
          "Element [1,1] should be 3*6+4*8=50"))))

(deftest matrix-multiply-3x3-test
  (testing "Square 3x3 matrix multiplication"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])
                b (base/->accelerate-matrix [[9 8 7] [6 5 4] [3 2 1]])
                result (mp/matrix-multiply a b)]
      (is (= [3 3] (:shape result))
          "Result shape should be [3 3]")
      ;; First element: 1*9 + 2*6 + 3*3 = 9 + 12 + 9 = 30
      (is (approx= 30.0 (base/mget result 0 0))
          "Element [0,0] should be 30")
      ;; Middle element: 4*8 + 5*5 + 6*2 = 32 + 25 + 12 = 69
      (is (approx= 69.0 (base/mget result 1 1))
          "Element [1,1] should be 69")
      ;; Last element: 7*7 + 8*4 + 9*1 = 49 + 32 + 9 = 90
      (is (approx= 90.0 (base/mget result 2 2))
          "Element [2,2] should be 90"))))

;; =============================================================================
;; Rectangular Matrix Multiplication Tests
;; =============================================================================

(deftest matrix-multiply-rectangular-test
  (testing "Rectangular matrix multiplication: (2x3) * (3x2) = (2x2)"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6]])  ; 2x3
                b (base/->accelerate-matrix [[7 8] [9 10] [11 12]])  ; 3x2
                result (mp/matrix-multiply a b)]
      (is (= [2 2] (:shape result))
          "Result shape should be [2 2]")
      ;; [0,0]: 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
      (is (approx= 58.0 (base/mget result 0 0)))
      ;; [0,1]: 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
      (is (approx= 64.0 (base/mget result 0 1)))
      ;; [1,0]: 4*7 + 5*9 + 6*11 = 28 + 45 + 66 = 139
      (is (approx= 139.0 (base/mget result 1 0)))
      ;; [1,1]: 4*8 + 5*10 + 6*12 = 32 + 50 + 72 = 154
      (is (approx= 154.0 (base/mget result 1 1)))))

  (testing "Rectangular matrix multiplication: (3x2) * (2x4) = (3x4)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4] [5 6]])  ; 3x2
                b (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8]])  ; 2x4
                result (mp/matrix-multiply a b)]
      (is (= [3 4] (:shape result))
          "Result shape should be [3 4]")
      ;; [0,0]: 1*1 + 2*5 = 11
      (is (approx= 11.0 (base/mget result 0 0)))
      ;; [2,3]: 5*4 + 6*8 = 20 + 48 = 68
      (is (approx= 68.0 (base/mget result 2 3)))))

  (testing "Column vector * row vector = matrix: (3x1) * (1x3) = (3x3)"
    (with-open [col (base/->accelerate-matrix [[1] [2] [3]])  ; 3x1
                row (base/->accelerate-matrix [[4 5 6]])       ; 1x3
                result (mp/matrix-multiply col row)]
      (is (= [3 3] (:shape result))
          "Result shape should be [3 3]")
      ;; [i,j] = col[i] * row[j]
      (is (approx= 4.0 (base/mget result 0 0)))  ; 1*4
      (is (approx= 6.0 (base/mget result 0 2)))  ; 1*6
      (is (approx= 10.0 (base/mget result 1 1))) ; 2*5
      (is (approx= 18.0 (base/mget result 2 2))) ; 3*6
      ))

  (testing "Row vector * column vector = scalar (1x1): (1x3) * (3x1) = (1x1)"
    (with-open [row (base/->accelerate-matrix [[1 2 3]])       ; 1x3
                col (base/->accelerate-matrix [[4] [5] [6]])   ; 3x1
                result (mp/matrix-multiply row col)]
      (is (= [1 1] (:shape result))
          "Result shape should be [1 1]")
      ;; dot product: 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
      (is (approx= 32.0 (base/mget result 0 0))))))

;; =============================================================================
;; Identity Matrix Tests
;; =============================================================================

(deftest matrix-multiply-identity-test
  (testing "A * I = A (identity matrix property)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                identity (base/identity-matrix 2)
                result (mp/matrix-multiply a identity)]
      (is (matrices-approx= a result)
          "A * I should equal A")))

  (testing "I * A = A (identity matrix property)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                identity (base/identity-matrix 2)
                result (mp/matrix-multiply identity a)]
      (is (matrices-approx= a result)
          "I * A should equal A")))

  (testing "Rectangular: A * I = A where A is 3x2"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4] [5 6]])
                identity (base/identity-matrix 2)
                result (mp/matrix-multiply a identity)]
      (is (= [3 2] (:shape result)))
      (is (matrices-approx= a result)
          "A * I should equal A for rectangular matrices"))))

;; =============================================================================
;; Zero Matrix Tests
;; =============================================================================

(deftest matrix-multiply-zero-test
  (testing "A * 0 = 0 (zero matrix property)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                zero (base/zeros 2 2)
                result (mp/matrix-multiply a zero)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0")))))

  (testing "0 * A = 0 (zero matrix property)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                zero (base/zeros 2 2)
                result (mp/matrix-multiply zero a)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0"))))))

;; =============================================================================
;; Dimension Mismatch Error Tests
;; =============================================================================

(deftest matrix-multiply-dimension-mismatch-test
  (testing "Incompatible dimensions throw exception: (2x3) * (2x2)"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6]])  ; 2x3
                b (base/->accelerate-matrix [[1 2] [3 4]])]     ; 2x2
      (is (thrown? IllegalArgumentException
                   (mp/matrix-multiply a b))
          "Should throw when A.cols != B.rows")))

  (testing "Incompatible dimensions throw exception: (3x3) * (2x3)"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])  ; 3x3
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]         ; 2x3
      (is (thrown? IllegalArgumentException
                   (mp/matrix-multiply a b))
          "Should throw when A.cols != B.rows")))

  (testing "Incompatible dimensions throw exception: row * row"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])   ; 1x3
                b (base/->accelerate-matrix [[4 5 6]])]  ; 1x3
      (is (thrown? IllegalArgumentException
                   (mp/matrix-multiply a b))
          "Should throw for row * row (1x3 * 1x3)")))

  (testing "Incompatible dimensions throw exception: col * col"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])   ; 3x1
                b (base/->accelerate-matrix [[4] [5] [6]])]  ; 3x1
      (is (thrown? IllegalArgumentException
                   (mp/matrix-multiply a b))
          "Should throw for col * col (3x1 * 3x1)"))))

;; =============================================================================
;; Original Matrix Unchanged Tests
;; =============================================================================

(deftest matrix-multiply-original-unchanged-test
  (testing "Original matrices are not modified by multiplication"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                _ (mp/matrix-multiply a b)]
      ;; Verify a is unchanged
      (is (approx= 1.0 (base/mget a 0 0)))
      (is (approx= 2.0 (base/mget a 0 1)))
      (is (approx= 3.0 (base/mget a 1 0)))
      (is (approx= 4.0 (base/mget a 1 1)))
      ;; Verify b is unchanged
      (is (approx= 5.0 (base/mget b 0 0)))
      (is (approx= 6.0 (base/mget b 0 1)))
      (is (approx= 7.0 (base/mget b 1 0)))
      (is (approx= 8.0 (base/mget b 1 1))))))

;; =============================================================================
;; Scalar Multiplication via matrix-multiply Tests
;; =============================================================================

(deftest matrix-multiply-scalar-test
  (testing "Matrix * scalar delegates to scale"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-multiply m 2.0)]
      (is (= [2 2] (:shape result)))
      ;; Expected: [[2 4] [6 8]]
      (is (approx= 2.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1)))))

  (testing "Scalar * matrix delegates to scale"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-multiply 3.0 m)]
      (is (= [2 2] (:shape result)))
      ;; Expected: [[3 6] [9 12]]
      (is (approx= 3.0 (base/mget result 0 0)))
      (is (approx= 6.0 (base/mget result 0 1)))
      (is (approx= 9.0 (base/mget result 1 0)))
      (is (approx= 12.0 (base/mget result 1 1))))))

;; =============================================================================
;; Large Matrix Tests
;; =============================================================================

(deftest matrix-multiply-large-test
  (testing "Larger matrix multiplication (10x10)"
    ;; Create matrices with known patterns
    ;; A[i,j] = i + 1 (all columns same)
    ;; B[i,j] = 1 (all ones)
    ;; Result C[i,j] = sum_{k=0}^{9} A[i,k] * B[k,j] = 10 * (i+1)
    (let [data-a (vec (for [i (range 10)] (vec (for [j (range 10)] (double (+ i 1))))))
          data-b (vec (for [i (range 10)] (vec (for [j (range 10)] 1.0))))]
      (with-open [a (base/->accelerate-matrix data-a)
                  b (base/->accelerate-matrix data-b)
                  result (mp/matrix-multiply a b)]
        (is (= [10 10] (:shape result)))
        ;; C[5,5] = 10 * 6 = 60
        (is (approx= 60.0 (base/mget result 5 5)))
        ;; C[0,0] = 10 * 1 = 10
        (is (approx= 10.0 (base/mget result 0 0)))
        ;; C[9,9] = 10 * 10 = 100
        (is (approx= 100.0 (base/mget result 9 9)))))))

;; =============================================================================
;; Associativity Test
;; =============================================================================

(deftest matrix-multiply-associativity-test
  (testing "Matrix multiplication is associative: (A*B)*C = A*(B*C)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/->accelerate-matrix [[9 10] [11 12]])
                ab (mp/matrix-multiply a b)
                bc (mp/matrix-multiply b c)
                ab-c (mp/matrix-multiply ab c)
                a-bc (mp/matrix-multiply a bc)]
      (is (matrices-approx= ab-c a-bc)
          "(A*B)*C should equal A*(B*C)"))))

;; =============================================================================
;; Non-Commutativity Test
;; =============================================================================

(deftest matrix-multiply-non-commutativity-test
  (testing "Matrix multiplication is NOT commutative: A*B != B*A (in general)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                ab (mp/matrix-multiply a b)
                ba (mp/matrix-multiply b a)]
      ;; A*B = [[19 22] [43 50]]
      ;; B*A = [[23 34] [31 46]]
      (is (not (matrices-approx= ab ba))
          "A*B should NOT equal B*A for general matrices"))))

;; =============================================================================
;; 1x1 Matrix Tests
;; =============================================================================

(deftest matrix-multiply-1x1-test
  (testing "1x1 * 1x1 matrix multiplication"
    (with-open [a (base/->accelerate-matrix [[3]])
                b (base/->accelerate-matrix [[4]])
                result (mp/matrix-multiply a b)]
      (is (= [1 1] (:shape result)))
      (is (approx= 12.0 (base/mget result 0 0))))))
