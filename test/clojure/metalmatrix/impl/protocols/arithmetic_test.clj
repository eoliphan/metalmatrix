(ns metalmatrix.impl.protocols.arithmetic-test
  "Tests for arithmetic protocols in metalmatrix.impl.protocols.arithmetic.

   Verifies:
   - PMatrixAdd: matrix-add, matrix-sub with matrices, scalars, and broadcasting
   - PMatrixAddMutable: matrix-add!, matrix-sub! in-place operations
   - PMatrixScaling: scale, pre-scale for scalar multiplication
   - PMatrixMutableScaling: scale! in-place scalar multiplication

   Test categories:
   - Matrix + Matrix: element-wise addition of compatible matrices
   - Matrix - Matrix: element-wise subtraction of compatible matrices
   - Matrix + Scalar: broadcasting scalar addition across all elements
   - Scalar + Matrix: commutative scalar addition
   - Matrix - Scalar: subtracting scalar from all elements
   - Scalar - Matrix: subtracting matrix elements from scalar
   - In-place add!: modifies first argument, returns modified matrix
   - In-place sub!: modifies first argument, returns modified matrix
   - Scale: scalar multiplication returning new matrix
   - Pre-scale: scalar * matrix (commutative with scale)
   - In-place scale!: modifies first argument, returns modified matrix"
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.arithmetic]  ; Load protocol extensions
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
   (and (= (:shape a) (:shape b))
        (every? true?
                (for [i (range (:rows a))
                      j (range (:cols a))]
                  (approx= (base/mget a i j)
                           (base/mget b i j)
                           epsilon))))))

;; =============================================================================
;; Matrix + Matrix Tests
;; =============================================================================

(deftest matrix-add-basic-test
  (testing "Adding two 2x2 matrices"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                result (mp/matrix-add a b)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Shape should be preserved")
      ;; Expected: [[1+5 2+6] [3+7 4+8]] = [[6 8] [10 12]]
      (is (approx= 6.0 (base/mget result 0 0)))
      (is (approx= 8.0 (base/mget result 0 1)))
      (is (approx= 10.0 (base/mget result 1 0)))
      (is (approx= 12.0 (base/mget result 1 1)))))

  (testing "Adding column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[4] [5] [6]])
                result (mp/matrix-add a b)]
      (is (= [3 1] (:shape result)))
      ;; Expected: [[5] [7] [9]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 7.0 (base/mget result 1 0)))
      (is (approx= 9.0 (base/mget result 2 0)))))

  (testing "Adding row vectors"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])
                result (mp/matrix-add a b)]
      (is (= [1 3] (:shape result)))
      ;; Expected: [[5 7 9]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 7.0 (base/mget result 0 1)))
      (is (approx= 9.0 (base/mget result 0 2))))))

(deftest matrix-add-identity-property-test
  (testing "Adding zero matrix (identity element)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                zero (base/zeros 2 2)
                result (mp/matrix-add a zero)]
      (is (matrices-approx= a result)
          "a + 0 should equal a"))))

(deftest matrix-add-commutativity-test
  (testing "Matrix addition is commutative: a + b = b + a"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                result-ab (mp/matrix-add a b)
                result-ba (mp/matrix-add b a)]
      (is (matrices-approx= result-ab result-ba)
          "a + b should equal b + a"))))

(deftest matrix-add-original-unchanged-test
  (testing "Original matrices are not modified"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                _ (mp/matrix-add a b)]
      ;; Verify a is unchanged
      (is (approx= 1.0 (base/mget a 0 0)))
      (is (approx= 4.0 (base/mget a 1 1)))
      ;; Verify b is unchanged
      (is (approx= 5.0 (base/mget b 0 0)))
      (is (approx= 8.0 (base/mget b 1 1))))))

(deftest matrix-add-large-matrix-test
  (testing "Adding larger matrices"
    (let [data-a (vec (for [i (range 10)] (vec (for [j (range 10)] (double (* i j))))))
          data-b (vec (for [i (range 10)] (vec (for [j (range 10)] 1.0))))]
      (with-open [a (base/->accelerate-matrix data-a)
                  b (base/->accelerate-matrix data-b)
                  result (mp/matrix-add a b)]
        (is (= [10 10] (:shape result)))
        ;; Spot check: element (5,5) should be 5*5 + 1 = 26
        (is (approx= 26.0 (base/mget result 5 5)))
        ;; Corner: element (9,9) should be 9*9 + 1 = 82
        (is (approx= 82.0 (base/mget result 9 9)))))))

;; =============================================================================
;; Matrix - Matrix Tests
;; =============================================================================

(deftest matrix-sub-basic-test
  (testing "Subtracting two 2x2 matrices"
    (with-open [a (base/->accelerate-matrix [[5 6] [7 8]])
                b (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-sub a b)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Shape should be preserved")
      ;; Expected: [[5-1 6-2] [7-3 8-4]] = [[4 4] [4 4]]
      (is (approx= 4.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 4.0 (base/mget result 1 0)))
      (is (approx= 4.0 (base/mget result 1 1)))))

  (testing "Subtracting column vectors"
    (with-open [a (base/->accelerate-matrix [[10] [20] [30]])
                b (base/->accelerate-matrix [[1] [2] [3]])
                result (mp/matrix-sub a b)]
      (is (= [3 1] (:shape result)))
      ;; Expected: [[9] [18] [27]]
      (is (approx= 9.0 (base/mget result 0 0)))
      (is (approx= 18.0 (base/mget result 1 0)))
      (is (approx= 27.0 (base/mget result 2 0))))))

(deftest matrix-sub-self-is-zero-test
  (testing "Subtracting matrix from itself yields zero"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-sub a a)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0"))))))

(deftest matrix-sub-original-unchanged-test
  (testing "Original matrices are not modified"
    (with-open [a (base/->accelerate-matrix [[5 6] [7 8]])
                b (base/->accelerate-matrix [[1 2] [3 4]])
                _ (mp/matrix-sub a b)]
      ;; Verify a is unchanged
      (is (approx= 5.0 (base/mget a 0 0)))
      (is (approx= 8.0 (base/mget a 1 1)))
      ;; Verify b is unchanged
      (is (approx= 1.0 (base/mget b 0 0)))
      (is (approx= 4.0 (base/mget b 1 1))))))

;; =============================================================================
;; Matrix + Scalar (Broadcasting) Tests
;; =============================================================================

(deftest matrix-add-scalar-broadcast-test
  (testing "Adding scalar to matrix broadcasts to all elements"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-add m 10)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[11 12] [13 14]]
      (is (approx= 11.0 (base/mget result 0 0)))
      (is (approx= 12.0 (base/mget result 0 1)))
      (is (approx= 13.0 (base/mget result 1 0)))
      (is (approx= 14.0 (base/mget result 1 1)))))

  (testing "Adding zero scalar has no effect"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-add m 0)]
      (is (matrices-approx= m result)
          "m + 0 should equal m")))

  (testing "Adding negative scalar"
    (with-open [m (base/->accelerate-matrix [[10 20] [30 40]])
                result (mp/matrix-add m -5)]
      ;; Expected: [[5 15] [25 35]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 35.0 (base/mget result 1 1)))))

  (testing "Adding floating point scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-add m 0.5)]
      ;; Expected: [[1.5 2.5] [3.5 4.5]]
      (is (approx= 1.5 (base/mget result 0 0)))
      (is (approx= 4.5 (base/mget result 1 1))))))

;; =============================================================================
;; Scalar + Matrix (Commutative Broadcasting) Tests
;; =============================================================================

(deftest scalar-add-matrix-broadcast-test
  (testing "Scalar + Matrix broadcasts scalar to all elements"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-add 10 m)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[11 12] [13 14]]
      (is (approx= 11.0 (base/mget result 0 0)))
      (is (approx= 14.0 (base/mget result 1 1)))))

  (testing "Scalar + Matrix equals Matrix + Scalar (commutativity)"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result-ms (mp/matrix-add m 5)
                result-sm (mp/matrix-add 5 m)]
      (is (matrices-approx= result-ms result-sm)
          "m + s should equal s + m"))))

;; =============================================================================
;; Matrix - Scalar Tests
;; =============================================================================

(deftest matrix-sub-scalar-test
  (testing "Subtracting scalar from matrix"
    (with-open [m (base/->accelerate-matrix [[10 20] [30 40]])
                result (mp/matrix-sub m 5)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[5 15] [25 35]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 15.0 (base/mget result 0 1)))
      (is (approx= 25.0 (base/mget result 1 0)))
      (is (approx= 35.0 (base/mget result 1 1)))))

  (testing "Subtracting zero scalar has no effect"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-sub m 0)]
      (is (matrices-approx= m result)
          "m - 0 should equal m"))))

;; =============================================================================
;; Scalar - Matrix Tests
;; =============================================================================

(deftest scalar-sub-matrix-test
  (testing "Subtracting matrix from scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/matrix-sub 10 m)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[10-1 10-2] [10-3 10-4]] = [[9 8] [7 6]]
      (is (approx= 9.0 (base/mget result 0 0)))
      (is (approx= 8.0 (base/mget result 0 1)))
      (is (approx= 7.0 (base/mget result 1 0)))
      (is (approx= 6.0 (base/mget result 1 1)))))

  (testing "Scalar - Matrix is not commutative with Matrix - Scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result-ms (mp/matrix-sub m 10)
                result-sm (mp/matrix-sub 10 m)]
      ;; m - 10 = [[-9 -8] [-7 -6]]
      ;; 10 - m = [[9 8] [7 6]]
      ;; They should be negatives of each other
      (is (approx= (- (base/mget result-ms 0 0))
                   (base/mget result-sm 0 0))
          "(m - s)[i,j] should equal -(s - m)[i,j]"))))

;; =============================================================================
;; Error Handling Tests
;; =============================================================================

(deftest matrix-add-incompatible-shapes-test
  (testing "Adding matrices with incompatible shapes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (thrown? IllegalArgumentException
                   (mp/matrix-add a b))
          "Should throw for incompatible shapes")))

  (testing "Adding vector and matrix throws exception"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IllegalArgumentException
                   (mp/matrix-add a b))
          "Should throw for incompatible shapes"))))

(deftest matrix-sub-incompatible-shapes-test
  (testing "Subtracting matrices with incompatible shapes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3]])]
      (is (thrown? IllegalArgumentException
                   (mp/matrix-sub a b))
          "Should throw for incompatible shapes"))))

;; =============================================================================
;; 1x1 Matrix (Scalar-like) Tests
;; =============================================================================

(deftest scalar-matrix-operations-test
  (testing "Adding two 1x1 matrices"
    (with-open [a (base/->accelerate-matrix [[5]])
                b (base/->accelerate-matrix [[3]])
                result (mp/matrix-add a b)]
      (is (= [1 1] (:shape result)))
      (is (approx= 8.0 (base/mget result 0 0)))))

  (testing "Subtracting 1x1 matrices"
    (with-open [a (base/->accelerate-matrix [[10]])
                b (base/->accelerate-matrix [[4]])
                result (mp/matrix-sub a b)]
      (is (approx= 6.0 (base/mget result 0 0))))))

;; =============================================================================
;; PMatrixAddMutable: In-Place Addition Tests
;; =============================================================================

(deftest matrix-add!-basic-test
  (testing "In-place addition of two 2x2 matrices"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])]
      (let [result (mp/matrix-add! a b)]
        ;; Result should be the same object as a
        (is (identical? result a)
            "matrix-add! should return the first argument")
        ;; a should now contain the sum
        (is (approx= 6.0 (base/mget a 0 0))
            "Element [0,0] should be 1+5=6")
        (is (approx= 8.0 (base/mget a 0 1))
            "Element [0,1] should be 2+6=8")
        (is (approx= 10.0 (base/mget a 1 0))
            "Element [1,0] should be 3+7=10")
        (is (approx= 12.0 (base/mget a 1 1))
            "Element [1,1] should be 4+8=12")
        ;; b should be unchanged
        (is (approx= 5.0 (base/mget b 0 0))
            "Second argument should be unchanged")
        (is (approx= 8.0 (base/mget b 1 1))
            "Second argument should be unchanged"))))

  (testing "In-place addition with column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[4] [5] [6]])]
      (let [result (mp/matrix-add! a b)]
        (is (identical? result a))
        (is (approx= 5.0 (base/mget a 0 0)))
        (is (approx= 7.0 (base/mget a 1 0)))
        (is (approx= 9.0 (base/mget a 2 0))))))

  (testing "In-place addition with row vectors"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])]
      (let [result (mp/matrix-add! a b)]
        (is (identical? result a))
        (is (approx= 5.0 (base/mget a 0 0)))
        (is (approx= 7.0 (base/mget a 0 1)))
        (is (approx= 9.0 (base/mget a 0 2)))))))

(deftest matrix-add!-scalar-broadcast-test
  (testing "In-place addition with scalar broadcasts to all elements"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (mp/matrix-add! m 10)]
        (is (identical? result m)
            "matrix-add! should return the first argument")
        (is (approx= 11.0 (base/mget m 0 0)))
        (is (approx= 12.0 (base/mget m 0 1)))
        (is (approx= 13.0 (base/mget m 1 0)))
        (is (approx= 14.0 (base/mget m 1 1))))))

  (testing "In-place addition with negative scalar"
    (with-open [m (base/->accelerate-matrix [[10 20] [30 40]])]
      (mp/matrix-add! m -5)
      (is (approx= 5.0 (base/mget m 0 0)))
      (is (approx= 35.0 (base/mget m 1 1)))))

  (testing "In-place addition with zero scalar has no effect"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (mp/matrix-add! m 0)
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 4.0 (base/mget m 1 1))))))

(deftest matrix-add!-chaining-test
  (testing "matrix-add! can be chained"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 1] [1 1]])
                c (base/->accelerate-matrix [[2 2] [2 2]])]
      ;; Chain: a += b += c means a = a + b + c
      (-> a
          (mp/matrix-add! b)
          (mp/matrix-add! c))
      ;; Expected: [[1+1+2 2+1+2] [3+1+2 4+1+2]] = [[4 5] [6 7]]
      (is (approx= 4.0 (base/mget a 0 0)))
      (is (approx= 5.0 (base/mget a 0 1)))
      (is (approx= 6.0 (base/mget a 1 0)))
      (is (approx= 7.0 (base/mget a 1 1))))))

;; =============================================================================
;; PMatrixAddMutable: In-Place Subtraction Tests
;; =============================================================================

(deftest matrix-sub!-basic-test
  (testing "In-place subtraction of two 2x2 matrices"
    (with-open [a (base/->accelerate-matrix [[5 6] [7 8]])
                b (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (mp/matrix-sub! a b)]
        ;; Result should be the same object as a
        (is (identical? result a)
            "matrix-sub! should return the first argument")
        ;; a should now contain the difference
        (is (approx= 4.0 (base/mget a 0 0))
            "Element [0,0] should be 5-1=4")
        (is (approx= 4.0 (base/mget a 0 1))
            "Element [0,1] should be 6-2=4")
        (is (approx= 4.0 (base/mget a 1 0))
            "Element [1,0] should be 7-3=4")
        (is (approx= 4.0 (base/mget a 1 1))
            "Element [1,1] should be 8-4=4")
        ;; b should be unchanged
        (is (approx= 1.0 (base/mget b 0 0))
            "Second argument should be unchanged")
        (is (approx= 4.0 (base/mget b 1 1))
            "Second argument should be unchanged"))))

  (testing "In-place subtraction with column vectors"
    (with-open [a (base/->accelerate-matrix [[10] [20] [30]])
                b (base/->accelerate-matrix [[1] [2] [3]])]
      (let [result (mp/matrix-sub! a b)]
        (is (identical? result a))
        (is (approx= 9.0 (base/mget a 0 0)))
        (is (approx= 18.0 (base/mget a 1 0)))
        (is (approx= 27.0 (base/mget a 2 0)))))))

(deftest matrix-sub!-scalar-broadcast-test
  (testing "In-place subtraction with scalar broadcasts to all elements"
    (with-open [m (base/->accelerate-matrix [[10 20] [30 40]])]
      (let [result (mp/matrix-sub! m 5)]
        (is (identical? result m)
            "matrix-sub! should return the first argument")
        (is (approx= 5.0 (base/mget m 0 0)))
        (is (approx= 15.0 (base/mget m 0 1)))
        (is (approx= 25.0 (base/mget m 1 0)))
        (is (approx= 35.0 (base/mget m 1 1))))))

  (testing "In-place subtraction with zero scalar has no effect"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (mp/matrix-sub! m 0)
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 4.0 (base/mget m 1 1))))))

(deftest matrix-sub!-self-is-zero-test
  (testing "In-place subtraction from self yields zeros"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; Note: We need to be careful here - a -= a should zero out a
      (mp/matrix-sub! a a)
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget a i j))
            (str "Element [" i " " j "] should be 0"))))))

(deftest matrix-sub!-chaining-test
  (testing "matrix-sub! can be chained"
    (with-open [a (base/->accelerate-matrix [[10 10] [10 10]])
                b (base/->accelerate-matrix [[1 1] [1 1]])
                c (base/->accelerate-matrix [[2 2] [2 2]])]
      ;; Chain: a -= b -= c means a = a - b - c
      (-> a
          (mp/matrix-sub! b)
          (mp/matrix-sub! c))
      ;; Expected: [[10-1-2 10-1-2] [10-1-2 10-1-2]] = [[7 7] [7 7]]
      (is (approx= 7.0 (base/mget a 0 0)))
      (is (approx= 7.0 (base/mget a 0 1)))
      (is (approx= 7.0 (base/mget a 1 0)))
      (is (approx= 7.0 (base/mget a 1 1))))))

;; =============================================================================
;; PMatrixAddMutable: Error Handling Tests
;; =============================================================================

(deftest matrix-add!-incompatible-shapes-test
  (testing "In-place addition with incompatible shapes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (thrown? IllegalArgumentException
                   (mp/matrix-add! a b))
          "Should throw for incompatible shapes"))))

(deftest matrix-sub!-incompatible-shapes-test
  (testing "In-place subtraction with incompatible shapes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3]])]
      (is (thrown? IllegalArgumentException
                   (mp/matrix-sub! a b))
          "Should throw for incompatible shapes"))))

;; =============================================================================
;; PMatrixScaling: Scale Tests
;; =============================================================================

(deftest scale-basic-test
  (testing "Scale 2x2 matrix by positive scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/scale m 2.0)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Shape should be preserved")
      ;; Expected: [[1*2 2*2] [3*2 4*2]] = [[2 4] [6 8]]
      (is (approx= 2.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1)))))

  (testing "Scale column vector"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3]])
                result (mp/scale m 3.0)]
      (is (= [3 1] (:shape result)))
      ;; Expected: [[3] [6] [9]]
      (is (approx= 3.0 (base/mget result 0 0)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 9.0 (base/mget result 2 0)))))

  (testing "Scale row vector"
    (with-open [m (base/->accelerate-matrix [[1 2 3]])
                result (mp/scale m 2.5)]
      (is (= [1 3] (:shape result)))
      ;; Expected: [[2.5 5.0 7.5]]
      (is (approx= 2.5 (base/mget result 0 0)))
      (is (approx= 5.0 (base/mget result 0 1)))
      (is (approx= 7.5 (base/mget result 0 2))))))

(deftest scale-negative-scalar-test
  (testing "Scale matrix by negative scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/scale m -2.0)]
      ;; Expected: [[1*-2 2*-2] [3*-2 4*-2]] = [[-2 -4] [-6 -8]]
      (is (approx= -2.0 (base/mget result 0 0)))
      (is (approx= -4.0 (base/mget result 0 1)))
      (is (approx= -6.0 (base/mget result 1 0)))
      (is (approx= -8.0 (base/mget result 1 1)))))

  (testing "Scale by -1 negates all elements"
    (with-open [m (base/->accelerate-matrix [[5 -3] [-7 9]])
                result (mp/scale m -1.0)]
      ;; Expected: [[-5 3] [7 -9]]
      (is (approx= -5.0 (base/mget result 0 0)))
      (is (approx= 3.0 (base/mget result 0 1)))
      (is (approx= 7.0 (base/mget result 1 0)))
      (is (approx= -9.0 (base/mget result 1 1))))))

(deftest scale-zero-test
  (testing "Scale matrix by zero yields all zeros"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/scale m 0.0)]
      (is (= [2 2] (:shape result))
          "Shape should be preserved")
      ;; Expected: [[0 0] [0 0]]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0")))))

  (testing "Scale large matrix by zero"
    (let [data (vec (for [i (range 10)] (vec (for [j (range 10)] (double (+ i j))))))]
      (with-open [m (base/->accelerate-matrix data)
                  result (mp/scale m 0.0)]
        (doseq [i (range 10)
                j (range 10)]
          (is (approx= 0.0 (base/mget result i j))))))))

(deftest scale-identity-property-test
  (testing "Scale by 1 returns equivalent matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/scale m 1.0)]
      (is (matrices-approx= m result)
          "m * 1 should equal m"))))

(deftest scale-original-unchanged-test
  (testing "Original matrix is not modified by scale"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                _ (mp/scale m 5.0)]
      ;; Verify m is unchanged
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 0 1)))
      (is (approx= 3.0 (base/mget m 1 0)))
      (is (approx= 4.0 (base/mget m 1 1))))))

(deftest scale-large-matrix-test
  (testing "Scale larger matrix"
    (let [data (vec (for [i (range 10)] (vec (for [j (range 10)] (double (* i j))))))]
      (with-open [m (base/->accelerate-matrix data)
                  result (mp/scale m 2.0)]
        (is (= [10 10] (:shape result)))
        ;; Spot check: element (5,5) should be 5*5*2 = 50
        (is (approx= 50.0 (base/mget result 5 5)))
        ;; Corner: element (9,9) should be 9*9*2 = 162
        (is (approx= 162.0 (base/mget result 9 9)))))))

;; =============================================================================
;; PMatrixScaling: Pre-scale Tests
;; =============================================================================

(deftest pre-scale-basic-test
  (testing "Pre-scale 2x2 matrix by scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/pre-scale m 2.0)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result)))
      ;; Expected: 2 * [[1 2] [3 4]] = [[2 4] [6 8]]
      (is (approx= 2.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1))))))

(deftest pre-scale-equals-scale-test
  (testing "Pre-scale and scale are equivalent (commutativity)"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result-scale (mp/scale m 3.0)
                result-pre-scale (mp/pre-scale m 3.0)]
      (is (matrices-approx= result-scale result-pre-scale)
          "scale(m, a) should equal pre-scale(m, a)"))))

(deftest pre-scale-negative-test
  (testing "Pre-scale with negative scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/pre-scale m -3.0)]
      ;; Expected: -3 * [[1 2] [3 4]] = [[-3 -6] [-9 -12]]
      (is (approx= -3.0 (base/mget result 0 0)))
      (is (approx= -6.0 (base/mget result 0 1)))
      (is (approx= -9.0 (base/mget result 1 0)))
      (is (approx= -12.0 (base/mget result 1 1)))))

  (testing "Pre-scale by -1 negates all elements"
    (with-open [m (base/->accelerate-matrix [[5 -3] [-7 9]])
                result (mp/pre-scale m -1.0)]
      (is (approx= -5.0 (base/mget result 0 0)))
      (is (approx= 3.0 (base/mget result 0 1)))
      (is (approx= 7.0 (base/mget result 1 0)))
      (is (approx= -9.0 (base/mget result 1 1))))))

(deftest pre-scale-zero-test
  (testing "Pre-scale by zero yields all zeros"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/pre-scale m 0.0)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0"))))))

(deftest pre-scale-original-unchanged-test
  (testing "Original matrix is not modified by pre-scale"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                _ (mp/pre-scale m 5.0)]
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 0 1)))
      (is (approx= 3.0 (base/mget m 1 0)))
      (is (approx= 4.0 (base/mget m 1 1))))))

;; =============================================================================
;; PMatrixMutableScaling: In-Place Scaling Tests
;; =============================================================================

(deftest scale!-basic-test
  (testing "In-place scaling of 2x2 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (mp/scale! m 2.0)]
        ;; Result should be the same object as m
        (is (identical? result m)
            "scale! should return the first argument")
        ;; m should now contain the scaled values
        (is (approx= 2.0 (base/mget m 0 0))
            "Element [0,0] should be 1*2=2")
        (is (approx= 4.0 (base/mget m 0 1))
            "Element [0,1] should be 2*2=4")
        (is (approx= 6.0 (base/mget m 1 0))
            "Element [1,0] should be 3*2=6")
        (is (approx= 8.0 (base/mget m 1 1))
            "Element [1,1] should be 4*2=8"))))

  (testing "In-place scaling of column vector"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3]])]
      (let [result (mp/scale! m 3.0)]
        (is (identical? result m))
        (is (approx= 3.0 (base/mget m 0 0)))
        (is (approx= 6.0 (base/mget m 1 0)))
        (is (approx= 9.0 (base/mget m 2 0))))))

  (testing "In-place scaling of row vector"
    (with-open [m (base/->accelerate-matrix [[1 2 3]])]
      (let [result (mp/scale! m 2.5)]
        (is (identical? result m))
        (is (approx= 2.5 (base/mget m 0 0)))
        (is (approx= 5.0 (base/mget m 0 1)))
        (is (approx= 7.5 (base/mget m 0 2)))))))

(deftest scale!-negative-scalar-test
  (testing "In-place scale with negative scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (mp/scale! m -2.0)
      ;; Expected: [[-2 -4] [-6 -8]]
      (is (approx= -2.0 (base/mget m 0 0)))
      (is (approx= -4.0 (base/mget m 0 1)))
      (is (approx= -6.0 (base/mget m 1 0)))
      (is (approx= -8.0 (base/mget m 1 1)))))

  (testing "In-place scale by -1 negates all elements"
    (with-open [m (base/->accelerate-matrix [[5 -3] [-7 9]])]
      (mp/scale! m -1.0)
      (is (approx= -5.0 (base/mget m 0 0)))
      (is (approx= 3.0 (base/mget m 0 1)))
      (is (approx= 7.0 (base/mget m 1 0)))
      (is (approx= -9.0 (base/mget m 1 1))))))

(deftest scale!-zero-test
  (testing "In-place scale by zero yields all zeros"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (mp/scale! m 0.0)
      (is (= [2 2] (:shape m))
          "Shape should be preserved")
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget m i j))
            (str "Element [" i " " j "] should be 0"))))))

(deftest scale!-identity-property-test
  (testing "In-place scale by 1 leaves matrix unchanged"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (mp/scale! m 1.0)
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 0 1)))
      (is (approx= 3.0 (base/mget m 1 0)))
      (is (approx= 4.0 (base/mget m 1 1))))))

(deftest scale!-chaining-test
  (testing "scale! can be chained"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; Chain: m *= 2 *= 3 = m * 6
      (-> m
          (mp/scale! 2.0)
          (mp/scale! 3.0))
      ;; Expected: [[1*6 2*6] [3*6 4*6]] = [[6 12] [18 24]]
      (is (approx= 6.0 (base/mget m 0 0)))
      (is (approx= 12.0 (base/mget m 0 1)))
      (is (approx= 18.0 (base/mget m 1 0)))
      (is (approx= 24.0 (base/mget m 1 1))))))

(deftest scale!-large-matrix-test
  (testing "In-place scale of larger matrix"
    (let [data (vec (for [i (range 10)] (vec (for [j (range 10)] (double (* i j))))))]
      (with-open [m (base/->accelerate-matrix data)]
        (mp/scale! m 2.0)
        (is (= [10 10] (:shape m)))
        ;; Spot check: element (5,5) should be 5*5*2 = 50
        (is (approx= 50.0 (base/mget m 5 5)))
        ;; Corner: element (9,9) should be 9*9*2 = 162
        (is (approx= 162.0 (base/mget m 9 9)))))))

;; =============================================================================
;; PMatrixMultiply: Element-wise Multiplication Tests
;; =============================================================================

(deftest element-multiply-basic-test
  (testing "Element-wise multiplication of two 2x2 matrices"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                result (mp/element-multiply a b)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Shape should be preserved")
      ;; Expected: [[1*5 2*6] [3*7 4*8]] = [[5 12] [21 32]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 12.0 (base/mget result 0 1)))
      (is (approx= 21.0 (base/mget result 1 0)))
      (is (approx= 32.0 (base/mget result 1 1)))))

  (testing "Element-wise multiplication of column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[4] [5] [6]])
                result (mp/element-multiply a b)]
      (is (= [3 1] (:shape result)))
      ;; Expected: [[4] [10] [18]]
      (is (approx= 4.0 (base/mget result 0 0)))
      (is (approx= 10.0 (base/mget result 1 0)))
      (is (approx= 18.0 (base/mget result 2 0)))))

  (testing "Element-wise multiplication of row vectors"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])
                result (mp/element-multiply a b)]
      (is (= [1 3] (:shape result)))
      ;; Expected: [[4 10 18]]
      (is (approx= 4.0 (base/mget result 0 0)))
      (is (approx= 10.0 (base/mget result 0 1)))
      (is (approx= 18.0 (base/mget result 0 2))))))

(deftest element-multiply-identity-property-test
  (testing "Multiplying by ones matrix (identity element)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                ones (base/->accelerate-matrix [[1 1] [1 1]])
                result (mp/element-multiply a ones)]
      (is (matrices-approx= a result)
          "a * 1 should equal a"))))

(deftest element-multiply-zero-property-test
  (testing "Multiplying by zero matrix yields zero matrix"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                zero (base/zeros 2 2)
                result (mp/element-multiply a zero)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0"))))))

(deftest element-multiply-commutativity-test
  (testing "Element-wise multiplication is commutative: a * b = b * a"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                result-ab (mp/element-multiply a b)
                result-ba (mp/element-multiply b a)]
      (is (matrices-approx= result-ab result-ba)
          "a * b should equal b * a"))))

(deftest element-multiply-scalar-broadcast-test
  (testing "Element-wise multiplication with scalar broadcasts to all elements"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-multiply m 2)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[2 4] [6 8]]
      (is (approx= 2.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1)))))

  (testing "Multiplying by zero scalar yields zero matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-multiply m 0)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0")))))

  (testing "Multiplying by negative scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-multiply m -2)]
      ;; Expected: [[-2 -4] [-6 -8]]
      (is (approx= -2.0 (base/mget result 0 0)))
      (is (approx= -4.0 (base/mget result 0 1)))
      (is (approx= -6.0 (base/mget result 1 0)))
      (is (approx= -8.0 (base/mget result 1 1))))))

(deftest element-multiply-original-unchanged-test
  (testing "Original matrices are not modified"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[5 6] [7 8]])
                _ (mp/element-multiply a b)]
      ;; Verify a is unchanged
      (is (approx= 1.0 (base/mget a 0 0)))
      (is (approx= 4.0 (base/mget a 1 1)))
      ;; Verify b is unchanged
      (is (approx= 5.0 (base/mget b 0 0)))
      (is (approx= 8.0 (base/mget b 1 1))))))

(deftest element-multiply-incompatible-shapes-test
  (testing "Element-wise multiplication with incompatible shapes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (thrown? IllegalArgumentException
                   (mp/element-multiply a b))
          "Should throw for incompatible shapes"))))

(deftest element-multiply-large-matrix-test
  (testing "Element-wise multiplication of larger matrices"
    (let [data-a (vec (for [i (range 10)] (vec (for [j (range 10)] (double (+ i 1))))))
          data-b (vec (for [i (range 10)] (vec (for [j (range 10)] (double (+ j 1))))))]
      (with-open [a (base/->accelerate-matrix data-a)
                  b (base/->accelerate-matrix data-b)
                  result (mp/element-multiply a b)]
        (is (= [10 10] (:shape result)))
        ;; Spot check: element (5,5) should be 6 * 6 = 36
        (is (approx= 36.0 (base/mget result 5 5)))
        ;; Corner: element (9,9) should be 10 * 10 = 100
        (is (approx= 100.0 (base/mget result 9 9)))))))

;; =============================================================================
;; PMatrixDivide: Element-wise Division Tests
;; =============================================================================

(deftest element-divide-basic-test
  (testing "Element-wise division of two 2x2 matrices"
    (with-open [a (base/->accelerate-matrix [[10 12] [21 32]])
                b (base/->accelerate-matrix [[2 3] [7 8]])
                result (mp/element-divide a b)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Shape should be preserved")
      ;; Expected: [[10/2 12/3] [21/7 32/8]] = [[5 4] [3 4]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 3.0 (base/mget result 1 0)))
      (is (approx= 4.0 (base/mget result 1 1)))))

  (testing "Element-wise division of column vectors"
    (with-open [a (base/->accelerate-matrix [[4] [10] [18]])
                b (base/->accelerate-matrix [[2] [5] [6]])
                result (mp/element-divide a b)]
      (is (= [3 1] (:shape result)))
      ;; Expected: [[2] [2] [3]]
      (is (approx= 2.0 (base/mget result 0 0)))
      (is (approx= 2.0 (base/mget result 1 0)))
      (is (approx= 3.0 (base/mget result 2 0)))))

  (testing "Element-wise division of row vectors"
    (with-open [a (base/->accelerate-matrix [[10 20 30]])
                b (base/->accelerate-matrix [[2 4 5]])
                result (mp/element-divide a b)]
      (is (= [1 3] (:shape result)))
      ;; Expected: [[5 5 6]]
      (is (approx= 5.0 (base/mget result 0 0)))
      (is (approx= 5.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 0 2))))))

(deftest element-divide-identity-property-test
  (testing "Dividing by ones matrix returns original matrix"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                ones (base/->accelerate-matrix [[1 1] [1 1]])
                result (mp/element-divide a ones)]
      (is (matrices-approx= a result)
          "a / 1 should equal a"))))

(deftest element-divide-self-is-ones-test
  (testing "Dividing matrix by itself yields ones"
    (with-open [a (base/->accelerate-matrix [[2 3] [4 5]])
                result (mp/element-divide a a)]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 1.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 1"))))))

(deftest element-divide-scalar-broadcast-test
  (testing "Element-wise division by scalar broadcasts to all elements"
    (with-open [m (base/->accelerate-matrix [[10 20] [30 40]])
                result (mp/element-divide m 10)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[1 2] [3 4]]
      (is (approx= 1.0 (base/mget result 0 0)))
      (is (approx= 2.0 (base/mget result 0 1)))
      (is (approx= 3.0 (base/mget result 1 0)))
      (is (approx= 4.0 (base/mget result 1 1)))))

  (testing "Dividing by one scalar returns equivalent matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-divide m 1)]
      (is (matrices-approx= m result)
          "m / 1 should equal m")))

  (testing "Dividing by negative scalar"
    (with-open [m (base/->accelerate-matrix [[10 20] [30 40]])
                result (mp/element-divide m -10)]
      ;; Expected: [[-1 -2] [-3 -4]]
      (is (approx= -1.0 (base/mget result 0 0)))
      (is (approx= -2.0 (base/mget result 0 1)))
      (is (approx= -3.0 (base/mget result 1 0)))
      (is (approx= -4.0 (base/mget result 1 1))))))

(deftest element-divide-scalar-over-matrix-test
  (testing "Scalar divided by matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [4 5]])
                result (mp/element-divide 20 m)]
      (is (instance? AccelerateMatrix result))
      (is (= [2 2] (:shape result)))
      ;; Expected: [[20/1 20/2] [20/4 20/5]] = [[20 10] [5 4]]
      (is (approx= 20.0 (base/mget result 0 0)))
      (is (approx= 10.0 (base/mget result 0 1)))
      (is (approx= 5.0 (base/mget result 1 0)))
      (is (approx= 4.0 (base/mget result 1 1))))))

(deftest element-divide-original-unchanged-test
  (testing "Original matrices are not modified"
    (with-open [a (base/->accelerate-matrix [[10 12] [21 32]])
                b (base/->accelerate-matrix [[2 3] [7 8]])
                _ (mp/element-divide a b)]
      ;; Verify a is unchanged
      (is (approx= 10.0 (base/mget a 0 0)))
      (is (approx= 32.0 (base/mget a 1 1)))
      ;; Verify b is unchanged
      (is (approx= 2.0 (base/mget b 0 0)))
      (is (approx= 8.0 (base/mget b 1 1))))))

(deftest element-divide-incompatible-shapes-test
  (testing "Element-wise division with incompatible shapes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (thrown? IllegalArgumentException
                   (mp/element-divide a b))
          "Should throw for incompatible shapes"))))

(deftest element-divide-by-zero-test
  (testing "Division by zero produces Inf"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[0 1] [1 0]])
                result (mp/element-divide a b)]
      ;; Division by zero should produce Inf
      (is (Double/isInfinite (base/mget result 0 0))
          "1/0 should be Infinity")
      (is (Double/isInfinite (base/mget result 1 1))
          "4/0 should be Infinity")
      ;; Non-zero divisors should work normally
      (is (approx= 2.0 (base/mget result 0 1))
          "2/1 should be 2")
      (is (approx= 3.0 (base/mget result 1 0))
          "3/1 should be 3")))

  (testing "Zero divided by zero produces NaN"
    (with-open [a (base/->accelerate-matrix [[0 1]])
                b (base/->accelerate-matrix [[0 1]])
                result (mp/element-divide a b)]
      ;; 0/0 should produce NaN
      (is (Double/isNaN (base/mget result 0 0))
          "0/0 should be NaN")
      ;; 1/1 should be 1
      (is (approx= 1.0 (base/mget result 0 1))
          "1/1 should be 1")))

  (testing "Scalar division by zero"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-divide m 0)]
      ;; All elements divided by 0 should be Inf
      (doseq [i (range 2)
              j (range 2)]
        (is (Double/isInfinite (base/mget result i j))
            (str "Element [" i " " j "] / 0 should be Infinity"))))))

(deftest element-divide-large-matrix-test
  (testing "Element-wise division of larger matrices"
    (let [data-a (vec (for [i (range 10)] (vec (for [j (range 10)] (double (* (inc i) (inc j)))))))
          data-b (vec (for [i (range 10)] (vec (for [j (range 10)] (double (inc j))))))]
      (with-open [a (base/->accelerate-matrix data-a)
                  b (base/->accelerate-matrix data-b)
                  result (mp/element-divide a b)]
        (is (= [10 10] (:shape result)))
        ;; a[i,j] = (i+1)*(j+1), b[i,j] = (j+1)
        ;; result[i,j] = (i+1)*(j+1)/(j+1) = (i+1)
        ;; Spot check: element (5,5) should be 6
        (is (approx= 6.0 (base/mget result 5 5)))
        ;; Corner: element (9,9) should be 10
        (is (approx= 10.0 (base/mget result 9 9)))))))

;; =============================================================================
;; PMatrixProducts: Inner Product Tests
;; =============================================================================

(deftest inner-product-basic-test
  (testing "Inner product of two vectors: [1 2 3] . [4 5 6] = 32"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])]
      (let [result (mp/inner-product a b)]
        (is (number? result)
            "Result should be a number")
        ;; 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        (is (approx= 32.0 result)
            "Inner product should be 32"))))

  (testing "Inner product of column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[4] [5] [6]])]
      (let [result (mp/inner-product a b)]
        (is (approx= 32.0 result)
            "Inner product should be 32"))))

  (testing "Inner product of orthogonal vectors is zero"
    (with-open [a (base/->accelerate-matrix [[1 0]])
                b (base/->accelerate-matrix [[0 1]])]
      (let [result (mp/inner-product a b)]
        (is (approx= 0.0 result)
            "Orthogonal vectors have inner product 0"))))

  (testing "Inner product of parallel vectors"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[2 4 6]])]
      (let [result (mp/inner-product a b)]
        ;; 1*2 + 2*4 + 3*6 = 2 + 8 + 18 = 28
        (is (approx= 28.0 result)
            "Inner product of parallel vectors")))))

(deftest inner-product-identity-property-test
  (testing "Inner product with ones vector gives sum of elements"
    (with-open [a (base/->accelerate-matrix [[1 2 3 4]])
                ones (base/->accelerate-matrix [[1 1 1 1]])]
      (let [result (mp/inner-product a ones)]
        ;; 1 + 2 + 3 + 4 = 10
        (is (approx= 10.0 result)
            "Inner product with ones gives sum")))))

(deftest inner-product-commutativity-test
  (testing "Inner product is commutative: a . b = b . a"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])]
      (let [result-ab (mp/inner-product a b)
            result-ba (mp/inner-product b a)]
        (is (approx= result-ab result-ba)
            "Inner product should be commutative")))))

(deftest inner-product-self-is-length-squared-test
  (testing "Inner product with self gives squared length"
    (with-open [a (base/->accelerate-matrix [[3 4]])]
      (let [result (mp/inner-product a a)]
        ;; 3^2 + 4^2 = 9 + 16 = 25, sqrt(25) = 5
        (is (approx= 25.0 result)
            "Inner product with self gives squared length")))))

(deftest inner-product-negative-values-test
  (testing "Inner product with negative values"
    (with-open [a (base/->accelerate-matrix [[1 -2 3]])
                b (base/->accelerate-matrix [[-1 2 3]])]
      (let [result (mp/inner-product a b)]
        ;; 1*-1 + (-2)*2 + 3*3 = -1 - 4 + 9 = 4
        (is (approx= 4.0 result)
            "Inner product should handle negative values")))))

(deftest inner-product-original-unchanged-test
  (testing "Original matrices are not modified"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])]
      (let [_ (mp/inner-product a b)]
        ;; Verify a is unchanged
        (is (approx= 1.0 (base/mget a 0 0)))
        (is (approx= 3.0 (base/mget a 0 2)))
        ;; Verify b is unchanged
        (is (approx= 4.0 (base/mget b 0 0)))
        (is (approx= 6.0 (base/mget b 0 2)))))))

(deftest inner-product-incompatible-sizes-test
  (testing "Inner product with incompatible sizes throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5]])]
      (is (thrown? IllegalArgumentException
                   (mp/inner-product a b))
          "Should throw for vectors of different lengths"))))

(deftest inner-product-large-vectors-test
  (testing "Inner product of larger vectors"
    (let [n 100
          data-a (vec (for [j (range n)] (double (inc j))))
          data-b (vec (for [j (range n)] 1.0))]
      (with-open [a (base/->accelerate-matrix [data-a])
                  b (base/->accelerate-matrix [data-b])]
        (let [result (mp/inner-product a b)]
          ;; Sum of 1 to 100 = n*(n+1)/2 = 100*101/2 = 5050
          (is (approx= 5050.0 result)
              "Inner product should be sum of 1 to 100"))))))

;; =============================================================================
;; PMatrixProducts: Outer Product Tests
;; =============================================================================

(deftest outer-product-basic-test
  (testing "Outer product of [1 2] and [3 4] = [[3 4] [6 8]]"
    (with-open [a (base/->accelerate-matrix [[1] [2]])
                b (base/->accelerate-matrix [[3 4]])
                result (mp/outer-product a b)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Shape should be [len(a), len(b)]")
      ;; [[1*3 1*4] [2*3 2*4]] = [[3 4] [6 8]]
      (is (approx= 3.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1)))))

  (testing "Outer product with row vectors"
    ;; [1 2] as row vector and [3 4] as row vector
    ;; Outer product: 2 elements x 2 elements = 2x2 matrix
    (with-open [a (base/->accelerate-matrix [[1 2]])
                b (base/->accelerate-matrix [[3 4]])
                result (mp/outer-product a b)]
      (is (= [2 2] (:shape result))
          "Shape should be [2, 2]")
      ;; [[1*3 1*4] [2*3 2*4]] = [[3 4] [6 8]]
      (is (approx= 3.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1)))))

  (testing "Outer product with column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2]])
                b (base/->accelerate-matrix [[3] [4]])
                result (mp/outer-product a b)]
      (is (= [2 2] (:shape result))
          "Shape should be [2, 2]")
      ;; [[1*3 1*4] [2*3 2*4]] = [[3 4] [6 8]]
      (is (approx= 3.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1))))))

(deftest outer-product-rectangular-test
  (testing "Outer product of [1 2 3] and [4 5] = 3x2 matrix"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[4 5]])
                result (mp/outer-product a b)]
      (is (= [3 2] (:shape result))
          "Shape should be [3, 2]")
      ;; [[1*4 1*5] [2*4 2*5] [3*4 3*5]] = [[4 5] [8 10] [12 15]]
      (is (approx= 4.0 (base/mget result 0 0)))
      (is (approx= 5.0 (base/mget result 0 1)))
      (is (approx= 8.0 (base/mget result 1 0)))
      (is (approx= 10.0 (base/mget result 1 1)))
      (is (approx= 12.0 (base/mget result 2 0)))
      (is (approx= 15.0 (base/mget result 2 1)))))

  (testing "Outer product of [1 2] and [3 4 5] = 2x3 matrix"
    (with-open [a (base/->accelerate-matrix [[1] [2]])
                b (base/->accelerate-matrix [[3 4 5]])
                result (mp/outer-product a b)]
      (is (= [2 3] (:shape result))
          "Shape should be [2, 3]")
      ;; [[1*3 1*4 1*5] [2*3 2*4 2*5]] = [[3 4 5] [6 8 10]]
      (is (approx= 3.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 5.0 (base/mget result 0 2)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= 8.0 (base/mget result 1 1)))
      (is (approx= 10.0 (base/mget result 1 2))))))

(deftest outer-product-zero-test
  (testing "Outer product with zero vector"
    (with-open [a (base/->accelerate-matrix [[1] [2]])
                b (base/->accelerate-matrix [[0 0]])
                result (mp/outer-product a b)]
      (is (= [2 2] (:shape result)))
      ;; All zeros
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= 0.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 0"))))))

(deftest outer-product-ones-test
  (testing "Outer product with ones vectors"
    (with-open [a (base/->accelerate-matrix [[1] [1] [1]])
                b (base/->accelerate-matrix [[1 1 1]])
                result (mp/outer-product a b)]
      (is (= [3 3] (:shape result)))
      ;; All ones
      (doseq [i (range 3)
              j (range 3)]
        (is (approx= 1.0 (base/mget result i j))
            (str "Element [" i " " j "] should be 1"))))))

(deftest outer-product-negative-values-test
  (testing "Outer product with negative values"
    (with-open [a (base/->accelerate-matrix [[1] [-2]])
                b (base/->accelerate-matrix [[-3 4]])
                result (mp/outer-product a b)]
      (is (= [2 2] (:shape result)))
      ;; [[1*-3 1*4] [-2*-3 -2*4]] = [[-3 4] [6 -8]]
      (is (approx= -3.0 (base/mget result 0 0)))
      (is (approx= 4.0 (base/mget result 0 1)))
      (is (approx= 6.0 (base/mget result 1 0)))
      (is (approx= -8.0 (base/mget result 1 1))))))

(deftest outer-product-original-unchanged-test
  (testing "Original matrices are not modified"
    (with-open [a (base/->accelerate-matrix [[1] [2]])
                b (base/->accelerate-matrix [[3 4]])
                _ (mp/outer-product a b)]
      ;; Verify a is unchanged
      (is (approx= 1.0 (base/mget a 0 0)))
      (is (approx= 2.0 (base/mget a 1 0)))
      ;; Verify b is unchanged
      (is (approx= 3.0 (base/mget b 0 0)))
      (is (approx= 4.0 (base/mget b 0 1))))))

(deftest outer-product-large-vectors-test
  (testing "Outer product of larger vectors"
    (let [m 10
          n 10
          data-a (vec (for [i (range m)] [(double (inc i))]))
          data-b [(vec (for [j (range n)] (double (inc j))))]]
      (with-open [a (base/->accelerate-matrix data-a)
                  b (base/->accelerate-matrix data-b)
                  result (mp/outer-product a b)]
        (is (= [m n] (:shape result)))
        ;; Spot check: result[4,4] = 5 * 5 = 25
        (is (approx= 25.0 (base/mget result 4 4)))
        ;; Corner: result[9,9] = 10 * 10 = 100
        (is (approx= 100.0 (base/mget result 9 9)))
        ;; Edge: result[0,9] = 1 * 10 = 10
        (is (approx= 10.0 (base/mget result 0 9)))
        ;; Edge: result[9,0] = 10 * 1 = 10
        (is (approx= 10.0 (base/mget result 9 0)))))))
