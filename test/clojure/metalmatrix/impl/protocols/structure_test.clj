(ns metalmatrix.impl.protocols.structure-test
  "Tests for structure protocols in metalmatrix.impl.protocols.structure.

   Verifies:
   - PTranspose: transpose operation for matrices and vectors
   - PReshaping: reshape operation for matrices

   Test categories:
   - Transpose shape: verifies dimensions are swapped correctly
   - Transpose values: verifies element positions are correct
   - Double transpose: verifies M^T^T = M
   - Vector transpose: row vector <-> column vector
   - Scalar transpose: 1x1 matrix remains unchanged
   - Reshape 2D to 1D: flatten matrix to row vector
   - Reshape 1D to 2D: reshape row vector to matrix
   - Reshape incompatible: throws exception when sizes don't match"
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.structure]  ; Load protocol extensions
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
;; PTranspose: Shape Tests
;; =============================================================================

(deftest transpose-shape-test
  (testing "Transpose of 2x3 matrix has shape [3 2]"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                t (mp/transpose m)]
      (is (instance? AccelerateMatrix t)
          "Result should be an AccelerateMatrix")
      (is (= [3 2] (:shape t))
          "Transposed shape should be [3 2]")))

  (testing "Transpose of 3x2 matrix has shape [2 3]"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4] [5 6]])
                t (mp/transpose m)]
      (is (= [2 3] (:shape t))
          "Transposed shape should be [2 3]")))

  (testing "Transpose of square matrix preserves shape"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])
                t (mp/transpose m)]
      (is (= [3 3] (:shape t))
          "Transposed shape should still be [3 3]")))

  (testing "Transpose of 2x2 matrix has shape [2 2]"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                t (mp/transpose m)]
      (is (= [2 2] (:shape t))
          "Transposed shape should be [2 2]"))))

;; =============================================================================
;; PTranspose: Value Tests
;; =============================================================================

(deftest transpose-values-test
  (testing "Transpose values for 2x3 matrix"
    ;; Original: [[1 2 3] [4 5 6]]
    ;; Transposed: [[1 4] [2 5] [3 6]]
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                t (mp/transpose m)]
      ;; Check all transposed values: T[i,j] = M[j,i]
      (is (approx= 1.0 (base/mget t 0 0)) "T[0,0] = M[0,0] = 1")
      (is (approx= 4.0 (base/mget t 0 1)) "T[0,1] = M[1,0] = 4")
      (is (approx= 2.0 (base/mget t 1 0)) "T[1,0] = M[0,1] = 2")
      (is (approx= 5.0 (base/mget t 1 1)) "T[1,1] = M[1,1] = 5")
      (is (approx= 3.0 (base/mget t 2 0)) "T[2,0] = M[0,2] = 3")
      (is (approx= 6.0 (base/mget t 2 1)) "T[2,1] = M[1,2] = 6")))

  (testing "Transpose values for 2x2 matrix"
    ;; Original: [[1 2] [3 4]]
    ;; Transposed: [[1 3] [2 4]]
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                t (mp/transpose m)]
      (is (approx= 1.0 (base/mget t 0 0)) "T[0,0] = M[0,0] = 1")
      (is (approx= 3.0 (base/mget t 0 1)) "T[0,1] = M[1,0] = 3")
      (is (approx= 2.0 (base/mget t 1 0)) "T[1,0] = M[0,1] = 2")
      (is (approx= 4.0 (base/mget t 1 1)) "T[1,1] = M[1,1] = 4")))

  (testing "Transpose preserves diagonal elements"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])
                t (mp/transpose m)]
      ;; Diagonal should be unchanged: 1, 5, 9
      (is (approx= 1.0 (base/mget t 0 0)) "Diagonal [0,0] unchanged")
      (is (approx= 5.0 (base/mget t 1 1)) "Diagonal [1,1] unchanged")
      (is (approx= 9.0 (base/mget t 2 2)) "Diagonal [2,2] unchanged"))))

;; =============================================================================
;; PTranspose: Double Transpose Tests
;; =============================================================================

(deftest double-transpose-test
  (testing "Double transpose returns original shape"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (= [2 3] (:shape tt))
          "Double transpose should return to original shape [2 3]")))

  (testing "Double transpose returns original values"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (matrices-approx= m tt)
          "M^T^T should equal M")))

  (testing "Double transpose of square matrix returns original"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (matrices-approx= m tt)
          "M^T^T should equal M for square matrix")))

  (testing "Double transpose of rectangular matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8] [9 10 11 12]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (= [3 4] (:shape tt))
          "Double transpose should return to original shape [3 4]")
      (is (matrices-approx= m tt)
          "M^T^T should equal M"))))

;; =============================================================================
;; PTranspose: Vector Tests
;; =============================================================================

(deftest transpose-vector-test
  (testing "Transpose of row vector gives column vector"
    (with-open [m (base/->accelerate-matrix [[1 2 3]])
                t (mp/transpose m)]
      (is (= [3 1] (:shape t))
          "Row vector (1x3) transposed should be column vector (3x1)")
      (is (approx= 1.0 (base/mget t 0 0)))
      (is (approx= 2.0 (base/mget t 1 0)))
      (is (approx= 3.0 (base/mget t 2 0)))))

  (testing "Transpose of column vector gives row vector"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3]])
                t (mp/transpose m)]
      (is (= [1 3] (:shape t))
          "Column vector (3x1) transposed should be row vector (1x3)")
      (is (approx= 1.0 (base/mget t 0 0)))
      (is (approx= 2.0 (base/mget t 0 1)))
      (is (approx= 3.0 (base/mget t 0 2)))))

  (testing "Double transpose of row vector returns original"
    (with-open [m (base/->accelerate-matrix [[1 2 3]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (= [1 3] (:shape tt))
          "Double transpose should return to original shape [1 3]")
      (is (matrices-approx= m tt)
          "M^T^T should equal M for row vector")))

  (testing "Double transpose of column vector returns original"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (= [3 1] (:shape tt))
          "Double transpose should return to original shape [3 1]")
      (is (matrices-approx= m tt)
          "M^T^T should equal M for column vector"))))

;; =============================================================================
;; PTranspose: Scalar (1x1) Tests
;; =============================================================================

(deftest transpose-scalar-test
  (testing "Transpose of 1x1 matrix returns same value"
    (with-open [m (base/->accelerate-matrix [[42]])
                t (mp/transpose m)]
      (is (= [1 1] (:shape t))
          "Scalar (1x1) transpose should have shape [1 1]")
      (is (approx= 42.0 (base/mget t 0 0))
          "Value should be unchanged")))

  (testing "Double transpose of 1x1 matrix returns original"
    (with-open [m (base/->accelerate-matrix [[7]])
                t (mp/transpose m)
                tt (mp/transpose t)]
      (is (matrices-approx= m tt)
          "M^T^T should equal M for scalar"))))

;; =============================================================================
;; PTranspose: Original Unchanged Tests
;; =============================================================================

(deftest transpose-original-unchanged-test
  (testing "Original matrix is not modified by transpose"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                _ (mp/transpose m)]
      ;; Verify m is unchanged
      (is (= [2 3] (:shape m))
          "Original shape should be unchanged")
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 0 1)))
      (is (approx= 3.0 (base/mget m 0 2)))
      (is (approx= 4.0 (base/mget m 1 0)))
      (is (approx= 5.0 (base/mget m 1 1)))
      (is (approx= 6.0 (base/mget m 1 2))))))

;; =============================================================================
;; PTranspose: Large Matrix Tests
;; =============================================================================

(deftest transpose-large-matrix-test
  (testing "Transpose of larger matrix"
    (let [rows 10
          cols 15
          data (vec (for [i (range rows)]
                      (vec (for [j (range cols)]
                             (double (+ (* i cols) j))))))]
      (with-open [m (base/->accelerate-matrix data)
                  t (mp/transpose m)]
        (is (= [cols rows] (:shape t))
            "Shape should be swapped to [15 10]")
        ;; Spot check: T[j,i] should equal M[i,j]
        ;; M[0,0] = 0, T[0,0] = 0
        (is (approx= 0.0 (base/mget t 0 0)))
        ;; M[5,7] = 5*15+7 = 82, T[7,5] should be 82
        (is (approx= 82.0 (base/mget t 7 5)))
        ;; M[9,14] = 9*15+14 = 149, T[14,9] should be 149
        (is (approx= 149.0 (base/mget t 14 9)))))))

;; =============================================================================
;; PTranspose: Symmetric Matrix Tests
;; =============================================================================

(deftest transpose-symmetric-matrix-test
  (testing "Transpose of symmetric matrix equals original"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [2 4 5] [3 5 6]])
                t (mp/transpose m)]
      (is (matrices-approx= m t)
          "Symmetric matrix should equal its transpose"))))

;; =============================================================================
;; PTranspose: Negative and Floating Point Values Tests
;; =============================================================================

(deftest transpose-negative-values-test
  (testing "Transpose handles negative values"
    (with-open [m (base/->accelerate-matrix [[-1 -2] [3 -4]])
                t (mp/transpose m)]
      (is (approx= -1.0 (base/mget t 0 0)))
      (is (approx= 3.0 (base/mget t 0 1)))
      (is (approx= -2.0 (base/mget t 1 0)))
      (is (approx= -4.0 (base/mget t 1 1)))))

  (testing "Transpose handles floating point values"
    (with-open [m (base/->accelerate-matrix [[1.5 2.7] [3.14 4.2]])
                t (mp/transpose m)]
      (is (approx= 1.5 (base/mget t 0 0)))
      (is (approx= 3.14 (base/mget t 0 1)))
      (is (approx= 2.7 (base/mget t 1 0)))
      (is (approx= 4.2 (base/mget t 1 1))))))

;; =============================================================================
;; PReshaping: Reshape 2D to 1D Tests (Flatten)
;; =============================================================================

(deftest reshape-2d-to-1d-test
  (testing "Reshape 2x3 matrix to 1D (flatten)"
    ;; Original: [[1 2 3] [4 5 6]]
    ;; Flattened to [6]: [[1 2 3 4 5 6]]
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                r (mp/reshape m [6])]
      (is (instance? AccelerateMatrix r)
          "Result should be an AccelerateMatrix")
      (is (= [1 6] (:shape r))
          "Flattened shape should be [1 6] (row vector)")
      ;; Verify elements are in row-major order
      (is (approx= 1.0 (base/mget r 0 0)) "Element 0 should be 1")
      (is (approx= 2.0 (base/mget r 0 1)) "Element 1 should be 2")
      (is (approx= 3.0 (base/mget r 0 2)) "Element 2 should be 3")
      (is (approx= 4.0 (base/mget r 0 3)) "Element 3 should be 4")
      (is (approx= 5.0 (base/mget r 0 4)) "Element 4 should be 5")
      (is (approx= 6.0 (base/mget r 0 5)) "Element 5 should be 6")))

  (testing "Reshape 3x2 matrix to 1D (flatten)"
    ;; Original: [[1 2] [3 4] [5 6]]
    ;; Flattened: [[1 2 3 4 5 6]]
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4] [5 6]])
                r (mp/reshape m [6])]
      (is (= [1 6] (:shape r))
          "Flattened shape should be [1 6]")
      ;; Verify row-major order: 1,2 then 3,4 then 5,6
      (is (approx= 1.0 (base/mget r 0 0)))
      (is (approx= 2.0 (base/mget r 0 1)))
      (is (approx= 3.0 (base/mget r 0 2)))
      (is (approx= 4.0 (base/mget r 0 3)))
      (is (approx= 5.0 (base/mget r 0 4)))
      (is (approx= 6.0 (base/mget r 0 5)))))

  (testing "Reshape 1x1 to 1D"
    (with-open [m (base/->accelerate-matrix [[42]])
                r (mp/reshape m [1])]
      (is (= [1 1] (:shape r)))
      (is (approx= 42.0 (base/mget r 0 0))))))

;; =============================================================================
;; PReshaping: Reshape 1D to 2D Tests
;; =============================================================================

(deftest reshape-1d-to-2d-test
  (testing "Reshape row vector to 2x3 matrix"
    ;; Original: [[1 2 3 4 5 6]] (1x6 row vector)
    ;; Reshaped to [2 3]: [[1 2 3] [4 5 6]]
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5 6]])
                r (mp/reshape m [2 3])]
      (is (instance? AccelerateMatrix r)
          "Result should be an AccelerateMatrix")
      (is (= [2 3] (:shape r))
          "Reshaped shape should be [2 3]")
      ;; First row: 1, 2, 3
      (is (approx= 1.0 (base/mget r 0 0)) "[0,0] should be 1")
      (is (approx= 2.0 (base/mget r 0 1)) "[0,1] should be 2")
      (is (approx= 3.0 (base/mget r 0 2)) "[0,2] should be 3")
      ;; Second row: 4, 5, 6
      (is (approx= 4.0 (base/mget r 1 0)) "[1,0] should be 4")
      (is (approx= 5.0 (base/mget r 1 1)) "[1,1] should be 5")
      (is (approx= 6.0 (base/mget r 1 2)) "[1,2] should be 6")))

  (testing "Reshape row vector to 3x2 matrix"
    ;; Original: [[1 2 3 4 5 6]]
    ;; Reshaped to [3 2]: [[1 2] [3 4] [5 6]]
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5 6]])
                r (mp/reshape m [3 2])]
      (is (= [3 2] (:shape r))
          "Reshaped shape should be [3 2]")
      ;; Row 0: 1, 2
      (is (approx= 1.0 (base/mget r 0 0)))
      (is (approx= 2.0 (base/mget r 0 1)))
      ;; Row 1: 3, 4
      (is (approx= 3.0 (base/mget r 1 0)))
      (is (approx= 4.0 (base/mget r 1 1)))
      ;; Row 2: 5, 6
      (is (approx= 5.0 (base/mget r 2 0)))
      (is (approx= 6.0 (base/mget r 2 1)))))

  (testing "Reshape column vector to 2x3 matrix"
    ;; Original: [[1] [2] [3] [4] [5] [6]] (6x1 column vector)
    ;; Reshaped to [2 3]: [[1 2 3] [4 5 6]]
    (with-open [m (base/->accelerate-matrix [[1] [2] [3] [4] [5] [6]])
                r (mp/reshape m [2 3])]
      (is (= [2 3] (:shape r))
          "Reshaped shape should be [2 3]")
      ;; First row
      (is (approx= 1.0 (base/mget r 0 0)))
      (is (approx= 2.0 (base/mget r 0 1)))
      (is (approx= 3.0 (base/mget r 0 2)))
      ;; Second row
      (is (approx= 4.0 (base/mget r 1 0)))
      (is (approx= 5.0 (base/mget r 1 1)))
      (is (approx= 6.0 (base/mget r 1 2))))))

;; =============================================================================
;; PReshaping: Reshape 2D to 2D Tests
;; =============================================================================

(deftest reshape-2d-to-2d-test
  (testing "Reshape 2x3 to 3x2"
    ;; Original: [[1 2 3] [4 5 6]]
    ;; Row-major order: 1, 2, 3, 4, 5, 6
    ;; Reshaped to [3 2]: [[1 2] [3 4] [5 6]]
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                r (mp/reshape m [3 2])]
      (is (= [3 2] (:shape r)))
      ;; Row 0: 1, 2
      (is (approx= 1.0 (base/mget r 0 0)))
      (is (approx= 2.0 (base/mget r 0 1)))
      ;; Row 1: 3, 4
      (is (approx= 3.0 (base/mget r 1 0)))
      (is (approx= 4.0 (base/mget r 1 1)))
      ;; Row 2: 5, 6
      (is (approx= 5.0 (base/mget r 2 0)))
      (is (approx= 6.0 (base/mget r 2 1)))))

  (testing "Reshape 3x2 to 2x3"
    ;; Original: [[1 2] [3 4] [5 6]]
    ;; Row-major order: 1, 2, 3, 4, 5, 6
    ;; Reshaped to [2 3]: [[1 2 3] [4 5 6]]
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4] [5 6]])
                r (mp/reshape m [2 3])]
      (is (= [2 3] (:shape r)))
      ;; Row 0: 1, 2, 3
      (is (approx= 1.0 (base/mget r 0 0)))
      (is (approx= 2.0 (base/mget r 0 1)))
      (is (approx= 3.0 (base/mget r 0 2)))
      ;; Row 1: 4, 5, 6
      (is (approx= 4.0 (base/mget r 1 0)))
      (is (approx= 5.0 (base/mget r 1 1)))
      (is (approx= 6.0 (base/mget r 1 2)))))

  (testing "Reshape to same shape returns same values"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                r (mp/reshape m [2 3])]
      (is (= [2 3] (:shape r)))
      (is (matrices-approx= m r)))))

;; =============================================================================
;; PReshaping: Incompatible Size Tests
;; =============================================================================

(deftest reshape-incompatible-size-test
  (testing "Reshape with incompatible size throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      ;; Original has 6 elements, trying to reshape to 4
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"element count mismatch"
                            (mp/reshape m [2 2])))))

  (testing "Reshape to larger size throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; Original has 4 elements, trying to reshape to 6
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"element count mismatch"
                            (mp/reshape m [2 3])))))

  (testing "Reshape 1D to incompatible 2D throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5]])]
      ;; Original has 5 elements, trying to reshape to 6
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"element count mismatch"
                            (mp/reshape m [2 3])))))

  (testing "Exception contains useful error data"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (try
        (mp/reshape m [2 2])
        (is false "Should have thrown exception")
        (catch clojure.lang.ExceptionInfo e
          (let [data (ex-data e)]
            (is (= [2 3] (:old-shape data)))
            (is (= [2 2] (:new-shape data)))
            (is (= 6 (:old-size data)))
            (is (= 4 (:new-size data))))))))

  (testing "Reshape to zero size is rejected"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"element count mismatch"
                            (mp/reshape m [0]))))))

;; =============================================================================
;; PReshaping: Original Unchanged Tests
;; =============================================================================

(deftest reshape-original-unchanged-test
  (testing "Original matrix is not modified by reshape"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                _ (mp/reshape m [3 2])]
      ;; Verify m is unchanged
      (is (= [2 3] (:shape m))
          "Original shape should be unchanged")
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 0 1)))
      (is (approx= 3.0 (base/mget m 0 2)))
      (is (approx= 4.0 (base/mget m 1 0)))
      (is (approx= 5.0 (base/mget m 1 1)))
      (is (approx= 6.0 (base/mget m 1 2))))))
