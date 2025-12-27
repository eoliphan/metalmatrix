(ns metalmatrix.impl.protocols.blas-test
  "Tests for PBLASBase protocol in metalmatrix.impl.protocols.blas.

   Verifies:
   - gemm! basic operation (C = A*B)
   - gemm! with alpha and beta scaling
   - gemm! with transpose options
   - gemv! basic operation
   - gemv! with transpose

   These tests cover the direct BLAS operations exposed by the PBLASBase protocol."
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.impl.protocols.blas :as blas :refer [gemm! gemv!]]
            [metalmatrix.impl.protocols.mandatory]   ; Load mandatory protocols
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

;; =============================================================================
;; gemm! Basic Operation Tests
;; =============================================================================

(deftest gemm!-basic-test
  (testing "Basic matrix multiplication C = A*B"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/zeros 2 2)]
      (let [result (gemm! c a b 1.0 0.0)]
        (is (identical? result c)
            "gemm! should return the destination matrix")
        ;; Expected: [[1*5+2*7 1*6+2*8] [3*5+4*7 3*6+4*8]]
        ;;         = [[5+14 6+16] [15+28 18+32]]
        ;;         = [[19 22] [43 50]]
        (is (approx= 19.0 (base/mget c 0 0)))
        (is (approx= 22.0 (base/mget c 0 1)))
        (is (approx= 43.0 (base/mget c 1 0)))
        (is (approx= 50.0 (base/mget c 1 1))))))

  (testing "Rectangular matrix multiplication (2x3) * (3x2)"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                b (base/->accelerate-matrix [[7 8] [9 10] [11 12]])
                c (base/zeros 2 2)]
      (gemm! c a b 1.0 0.0)
      ;; Row 0: [1*7+2*9+3*11, 1*8+2*10+3*12] = [7+18+33, 8+20+36] = [58, 64]
      ;; Row 1: [4*7+5*9+6*11, 4*8+5*10+6*12] = [28+45+66, 32+50+72] = [139, 154]
      (is (approx= 58.0 (base/mget c 0 0)))
      (is (approx= 64.0 (base/mget c 0 1)))
      (is (approx= 139.0 (base/mget c 1 0)))
      (is (approx= 154.0 (base/mget c 1 1)))))

  (testing "Matrix multiply with identity matrix"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                i (base/identity-matrix 2)
                c (base/zeros 2 2)]
      (gemm! c a i 1.0 0.0)
      ;; A * I = A
      (is (approx= 1.0 (base/mget c 0 0)))
      (is (approx= 2.0 (base/mget c 0 1)))
      (is (approx= 3.0 (base/mget c 1 0)))
      (is (approx= 4.0 (base/mget c 1 1))))))

;; =============================================================================
;; gemm! Alpha and Beta Scaling Tests
;; =============================================================================

(deftest gemm!-alpha-beta-scaling-test
  (testing "gemm! with alpha scaling: C = 2*A*B"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/zeros 2 2)]
      (gemm! c a b 2.0 0.0)
      ;; Expected: 2 * [[19 22] [43 50]] = [[38 44] [86 100]]
      (is (approx= 38.0 (base/mget c 0 0)))
      (is (approx= 44.0 (base/mget c 0 1)))
      (is (approx= 86.0 (base/mget c 1 0)))
      (is (approx= 100.0 (base/mget c 1 1)))))

  (testing "gemm! with beta scaling: C = A*B + 0.5*C"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/->accelerate-matrix [[10 10] [10 10]])]
      (gemm! c a b 1.0 0.5)
      ;; Expected: [[19 22] [43 50]] + 0.5*[[10 10] [10 10]]
      ;;         = [[19 22] [43 50]] + [[5 5] [5 5]]
      ;;         = [[24 27] [48 55]]
      (is (approx= 24.0 (base/mget c 0 0)))
      (is (approx= 27.0 (base/mget c 0 1)))
      (is (approx= 48.0 (base/mget c 1 0)))
      (is (approx= 55.0 (base/mget c 1 1)))))

  (testing "gemm! with alpha=0.5 and beta=2: C = 0.5*A*B + 2*C"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/->accelerate-matrix [[1 1] [1 1]])]
      (gemm! c a b 0.5 2.0)
      ;; Expected: 0.5*[[19 22] [43 50]] + 2*[[1 1] [1 1]]
      ;;         = [[9.5 11] [21.5 25]] + [[2 2] [2 2]]
      ;;         = [[11.5 13] [23.5 27]]
      (is (approx= 11.5 (base/mget c 0 0)))
      (is (approx= 13.0 (base/mget c 0 1)))
      (is (approx= 23.5 (base/mget c 1 0)))
      (is (approx= 27.0 (base/mget c 1 1)))))

  (testing "gemm! with alpha=0 leaves only beta*C"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/->accelerate-matrix [[10 20] [30 40]])]
      (gemm! c a b 0.0 3.0)
      ;; Expected: 0*A*B + 3*C = 3*[[10 20] [30 40]] = [[30 60] [90 120]]
      (is (approx= 30.0 (base/mget c 0 0)))
      (is (approx= 60.0 (base/mget c 0 1)))
      (is (approx= 90.0 (base/mget c 1 0)))
      (is (approx= 120.0 (base/mget c 1 1))))))

;; =============================================================================
;; gemm! Transpose Tests
;; =============================================================================

(deftest gemm!-transpose-test
  (testing "gemm! with trans-a? = true: C = A^T * B"
    ;; A = [[1 2] [3 4]], A^T = [[1 3] [2 4]]
    ;; B = [[5 6] [7 8]]
    ;; A^T * B = [[1*5+3*7 1*6+3*8] [2*5+4*7 2*6+4*8]]
    ;;        = [[5+21 6+24] [10+28 12+32]]
    ;;        = [[26 30] [38 44]]
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/zeros 2 2)]
      (gemm! c a b 1.0 0.0 true false)
      (is (approx= 26.0 (base/mget c 0 0)))
      (is (approx= 30.0 (base/mget c 0 1)))
      (is (approx= 38.0 (base/mget c 1 0)))
      (is (approx= 44.0 (base/mget c 1 1)))))

  (testing "gemm! with trans-b? = true: C = A * B^T"
    ;; A = [[1 2] [3 4]]
    ;; B = [[5 6] [7 8]], B^T = [[5 7] [6 8]]
    ;; A * B^T = [[1*5+2*6 1*7+2*8] [3*5+4*6 3*7+4*8]]
    ;;        = [[5+12 7+16] [15+24 21+32]]
    ;;        = [[17 23] [39 53]]
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/zeros 2 2)]
      (gemm! c a b 1.0 0.0 false true)
      (is (approx= 17.0 (base/mget c 0 0)))
      (is (approx= 23.0 (base/mget c 0 1)))
      (is (approx= 39.0 (base/mget c 1 0)))
      (is (approx= 53.0 (base/mget c 1 1)))))

  (testing "gemm! with both transposes: C = A^T * B^T"
    ;; A = [[1 2] [3 4]], A^T = [[1 3] [2 4]]
    ;; B = [[5 6] [7 8]], B^T = [[5 7] [6 8]]
    ;; A^T * B^T = [[1*5+3*6 1*7+3*8] [2*5+4*6 2*7+4*8]]
    ;;          = [[5+18 7+24] [10+24 14+32]]
    ;;          = [[23 31] [34 46]]
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/zeros 2 2)]
      (gemm! c a b 1.0 0.0 true true)
      (is (approx= 23.0 (base/mget c 0 0)))
      (is (approx= 31.0 (base/mget c 0 1)))
      (is (approx= 34.0 (base/mget c 1 0)))
      (is (approx= 46.0 (base/mget c 1 1)))))

  (testing "gemm! with transpose for rectangular matrices"
    ;; A is 2x3: [[1 2 3] [4 5 6]]
    ;; A^T is 3x2: [[1 4] [2 5] [3 6]]
    ;; B is 2x2: [[1 0] [0 1]]
    ;; A^T * B is 3x2
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                b (base/identity-matrix 2)
                c (base/zeros 3 2)]
      (gemm! c a b 1.0 0.0 true false)
      ;; A^T * I = A^T
      (is (approx= 1.0 (base/mget c 0 0)))
      (is (approx= 4.0 (base/mget c 0 1)))
      (is (approx= 2.0 (base/mget c 1 0)))
      (is (approx= 5.0 (base/mget c 1 1)))
      (is (approx= 3.0 (base/mget c 2 0)))
      (is (approx= 6.0 (base/mget c 2 1))))))

;; =============================================================================
;; gemv! Basic Operation Tests
;; =============================================================================

(deftest gemv!-basic-test
  (testing "Basic matrix-vector multiplication y = A*x"
    ;; A = [[1 2] [3 4]]
    ;; x = [5 6]
    ;; y = A*x = [1*5+2*6, 3*5+4*6] = [17, 39]
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5] [6]])  ; column vector
                y (base/zeros 2 1)]                      ; column vector
      (let [result (gemv! y a x 1.0 0.0)]
        (is (identical? result y)
            "gemv! should return the destination vector")
        (is (approx= 17.0 (base/mget y 0 0)))
        (is (approx= 39.0 (base/mget y 1 0))))))

  (testing "Matrix-vector multiply with row vectors"
    ;; Same computation but using row vectors for x and y
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5 6]])     ; row vector (1x2)
                y (base/zeros 1 2)]                       ; row vector (1x2)
      (gemv! y a x 1.0 0.0)
      (is (approx= 17.0 (base/mget y 0 0)))
      (is (approx= 39.0 (base/mget y 0 1)))))

  (testing "Matrix-vector multiply with rectangular matrix (3x2)"
    ;; A = [[1 2] [3 4] [5 6]] (3x2)
    ;; x = [7 8] (length 2)
    ;; y = A*x = [1*7+2*8, 3*7+4*8, 5*7+6*8] = [23, 53, 83] (length 3)
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4] [5 6]])
                x (base/->accelerate-matrix [[7] [8]])
                y (base/zeros 3 1)]
      (gemv! y a x 1.0 0.0)
      (is (approx= 23.0 (base/mget y 0 0)))
      (is (approx= 53.0 (base/mget y 1 0)))
      (is (approx= 83.0 (base/mget y 2 0)))))

  (testing "Matrix-vector multiply with identity matrix"
    (with-open [i (base/identity-matrix 3)
                x (base/->accelerate-matrix [[1] [2] [3]])
                y (base/zeros 3 1)]
      (gemv! y i x 1.0 0.0)
      ;; I * x = x
      (is (approx= 1.0 (base/mget y 0 0)))
      (is (approx= 2.0 (base/mget y 1 0)))
      (is (approx= 3.0 (base/mget y 2 0))))))

;; =============================================================================
;; gemv! Alpha and Beta Scaling Tests
;; =============================================================================

(deftest gemv!-alpha-beta-scaling-test
  (testing "gemv! with alpha scaling: y = 2*A*x"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5] [6]])
                y (base/zeros 2 1)]
      (gemv! y a x 2.0 0.0)
      ;; Expected: 2 * [17 39] = [34 78]
      (is (approx= 34.0 (base/mget y 0 0)))
      (is (approx= 78.0 (base/mget y 1 0)))))

  (testing "gemv! with beta scaling: y = A*x + 0.5*y"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5] [6]])
                y (base/->accelerate-matrix [[10] [20]])]
      (gemv! y a x 1.0 0.5)
      ;; Expected: [17 39] + 0.5*[10 20] = [17+5 39+10] = [22 49]
      (is (approx= 22.0 (base/mget y 0 0)))
      (is (approx= 49.0 (base/mget y 1 0)))))

  (testing "gemv! with alpha=0 leaves only beta*y"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5] [6]])
                y (base/->accelerate-matrix [[10] [20]])]
      (gemv! y a x 0.0 3.0)
      ;; Expected: 0*A*x + 3*y = 3*[10 20] = [30 60]
      (is (approx= 30.0 (base/mget y 0 0)))
      (is (approx= 60.0 (base/mget y 1 0))))))

;; =============================================================================
;; gemv! Transpose Tests
;; =============================================================================

(deftest gemv!-transpose-test
  (testing "gemv! with trans? = true: y = A^T * x"
    ;; A = [[1 2] [3 4]], A^T = [[1 3] [2 4]]
    ;; x = [5 6] (length 2 = rows of A)
    ;; y = A^T * x = [1*5+3*6, 2*5+4*6] = [23, 34] (length 2 = cols of A)
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5] [6]])
                y (base/zeros 2 1)]
      (gemv! y a x 1.0 0.0 true)
      (is (approx= 23.0 (base/mget y 0 0)))
      (is (approx= 34.0 (base/mget y 1 0)))))

  (testing "gemv! with transpose for rectangular matrix (3x2)"
    ;; A = [[1 2] [3 4] [5 6]] (3x2)
    ;; A^T = [[1 3 5] [2 4 6]] (2x3)
    ;; x = [7 8 9] (length 3 = rows of A)
    ;; y = A^T * x = [1*7+3*8+5*9, 2*7+4*8+6*9] = [7+24+45, 14+32+54] = [76, 100] (length 2)
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4] [5 6]])
                x (base/->accelerate-matrix [[7] [8] [9]])
                y (base/zeros 2 1)]
      (gemv! y a x 1.0 0.0 true)
      (is (approx= 76.0 (base/mget y 0 0)))
      (is (approx= 100.0 (base/mget y 1 0)))))

  (testing "gemv! with transpose and scaling"
    ;; A = [[1 2] [3 4]], A^T = [[1 3] [2 4]]
    ;; x = [5 6]
    ;; y_initial = [1 1]
    ;; y = 2*A^T*x + 0.5*y_initial = 2*[23, 34] + 0.5*[1, 1] = [46.5, 68.5]
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                x (base/->accelerate-matrix [[5] [6]])
                y (base/->accelerate-matrix [[1] [1]])]
      (gemv! y a x 2.0 0.5 true)
      (is (approx= 46.5 (base/mget y 0 0)))
      (is (approx= 68.5 (base/mget y 1 0))))))

;; =============================================================================
;; Error Handling Tests
;; =============================================================================

(deftest gemm!-dimension-error-test
  (testing "gemm! throws for incompatible C dimensions"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                c (base/zeros 3 2)]  ; Wrong row count
      (is (thrown? IllegalArgumentException
                   (gemm! c a b 1.0 0.0))
          "Should throw for C rows mismatch")))

  (testing "gemm! throws for inner dimension mismatch"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])  ; 2x2
                b (base/->accelerate-matrix [[5 6 7]])       ; 1x3
                c (base/zeros 2 3)]
      (is (thrown? IllegalArgumentException
                   (gemm! c a b 1.0 0.0))
          "Should throw for inner dimension mismatch"))))

(deftest gemv!-dimension-error-test
  (testing "gemv! throws for wrong x length"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])  ; 2x2
                x (base/->accelerate-matrix [[5] [6] [7]])   ; length 3, should be 2
                y (base/zeros 2 1)]
      (is (thrown? IllegalArgumentException
                   (gemv! y a x 1.0 0.0))
          "Should throw for wrong x length")))

  (testing "gemv! throws for wrong y length"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])  ; 2x2
                x (base/->accelerate-matrix [[5] [6]])       ; length 2, correct
                y (base/zeros 3 1)]                          ; length 3, should be 2
      (is (thrown? IllegalArgumentException
                   (gemv! y a x 1.0 0.0))
          "Should throw for wrong y length"))))

;; =============================================================================
;; Large Matrix Tests
;; =============================================================================

(deftest gemm!-large-matrix-test
  (testing "gemm! with larger matrices (10x10)"
    ;; Create 10x10 identity and verify A*I = A
    (let [data (vec (for [i (range 10)] (vec (for [j (range 10)] (double (+ i j))))))]
      (with-open [a (base/->accelerate-matrix data)
                  i (base/identity-matrix 10)
                  c (base/zeros 10 10)]
        (gemm! c a i 1.0 0.0)
        ;; Spot check: c[i,j] should equal a[i,j]
        (is (approx= (base/mget a 5 5) (base/mget c 5 5)))
        (is (approx= (base/mget a 9 0) (base/mget c 9 0)))
        (is (approx= (base/mget a 0 9) (base/mget c 0 9)))))))

(deftest gemv!-large-matrix-test
  (testing "gemv! with larger matrix (10x10)"
    ;; Create 10x10 identity and verify I*x = x
    (let [x-data (vec (for [i (range 10)] [(double (inc i))]))]  ; [1 2 3 ... 10]
      (with-open [i (base/identity-matrix 10)
                  x (base/->accelerate-matrix x-data)
                  y (base/zeros 10 1)]
        (gemv! y i x 1.0 0.0)
        ;; Verify y = x
        (doseq [j (range 10)]
          (is (approx= (base/mget x j 0) (base/mget y j 0))
              (str "Element " j " should match")))))))
