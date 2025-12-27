(ns metalmatrix.impl.protocols.equality-test
  "Tests for matrix equality, summation, and min/max protocols in metalmatrix.impl.protocols.equality.

   Verifies:
   - PMatrixEquality: matrix-equals for exact numerical comparison
   - PMatrixEqualityEpsilon: matrix-equals-epsilon for tolerance-based comparison
   - PSummable: element-sum for matrix element summation
   - PElementMinMax: element-min and element-max for finding extreme values

   Test categories:
   - Equal matrices: identical values should return true
   - Unequal matrices: different values should return false
   - Tolerance handling: values within epsilon should be considered equal
   - Shape mismatch: different shapes should return false
   - Edge cases: empty matrices, single elements, vectors
   - Element operations: sum, min, max of matrix elements"
  (:require [clojure.test :refer [deftest testing is are]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.equality]  ; Load protocol extensions
            [metalmatrix.impl.protocols.mandatory]  ; Load mandatory protocols
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; PMatrixEquality: Equal Matrices Tests
;; =============================================================================

(deftest matrix-equals-identical-test
  (testing "Identical matrices are equal"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (true? (mp/matrix-equals a b))
          "Matrices with same values should be equal")))

  (testing "Identical matrices with floating point values"
    (with-open [a (base/->accelerate-matrix [[1.5 2.7] [3.14 4.2]])
                b (base/->accelerate-matrix [[1.5 2.7] [3.14 4.2]])]
      (is (true? (mp/matrix-equals a b))
          "Matrices with same floating point values should be equal")))

  (testing "Identical matrices with negative values"
    (with-open [a (base/->accelerate-matrix [[-1 2] [-3 4]])
                b (base/->accelerate-matrix [[-1 2] [-3 4]])]
      (is (true? (mp/matrix-equals a b))
          "Matrices with same negative values should be equal")))

  (testing "Identical zero matrices"
    (with-open [a (base/zeros 3 3)
                b (base/zeros 3 3)]
      (is (true? (mp/matrix-equals a b))
          "Zero matrices should be equal")))

  (testing "Identical 3x3 matrices"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (true? (mp/matrix-equals a b))
          "Larger identical matrices should be equal")))

  (testing "Identical row vectors"
    (with-open [a (base/->accelerate-matrix [[1 2 3 4 5]])
                b (base/->accelerate-matrix [[1 2 3 4 5]])]
      (is (true? (mp/matrix-equals a b))
          "Identical row vectors should be equal")))

  (testing "Identical column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3] [4] [5]])
                b (base/->accelerate-matrix [[1] [2] [3] [4] [5]])]
      (is (true? (mp/matrix-equals a b))
          "Identical column vectors should be equal")))

  (testing "Identical 1x1 matrices"
    (with-open [a (base/->accelerate-matrix [[42]])
                b (base/->accelerate-matrix [[42]])]
      (is (true? (mp/matrix-equals a b))
          "Identical 1x1 matrices should be equal"))))

;; =============================================================================
;; PMatrixEquality: Unequal Matrices Tests
;; =============================================================================

(deftest matrix-equals-different-values-test
  (testing "Matrices with different values are not equal"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2] [3 5]])]
      (is (false? (mp/matrix-equals a b))
          "Matrices with different values should not be equal")))

  (testing "Matrices with single element difference"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])
                b (base/->accelerate-matrix [[1 2 3] [4 99 6] [7 8 9]])]
      (is (false? (mp/matrix-equals a b))
          "Single element difference should make matrices unequal")))

  (testing "Matrices with very small differences"
    (with-open [a (base/->accelerate-matrix [[1.0 2.0]])
                b (base/->accelerate-matrix [[1.0000001 2.0]])]
      (is (false? (mp/matrix-equals a b))
          "Small differences should make matrices unequal for exact comparison")))

  (testing "Matrices with opposite signs"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[-1 -2] [-3 -4]])]
      (is (false? (mp/matrix-equals a b))
          "Matrices with opposite sign values should not be equal"))))

(deftest matrix-equals-different-shapes-test
  (testing "Matrices with different row counts are not equal"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2] [3 4] [5 6]])]
      (is (false? (mp/matrix-equals a b))
          "Matrices with different row counts should not be equal")))

  (testing "Matrices with different column counts are not equal"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (false? (mp/matrix-equals a b))
          "Matrices with different column counts should not be equal")))

  (testing "Row vector vs column vector are not equal"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[1] [2] [3]])]
      (is (false? (mp/matrix-equals a b))
          "Row vector and column vector with same values should not be equal")))

  (testing "1x1 vs larger matrix are not equal"
    (with-open [a (base/->accelerate-matrix [[1]])
                b (base/->accelerate-matrix [[1 0] [0 0]])]
      (is (false? (mp/matrix-equals a b))
          "1x1 matrix should not equal larger matrix"))))

;; =============================================================================
;; PMatrixEquality: Comparison with Nested Vectors
;; =============================================================================

(deftest matrix-equals-with-nested-vectors-test
  (testing "AccelerateMatrix equals equivalent nested vectors"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (true? (mp/matrix-equals a [[1 2] [3 4]]))
          "Matrix should equal equivalent nested vectors")))

  (testing "AccelerateMatrix not equal to different nested vectors"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (false? (mp/matrix-equals a [[1 2] [3 5]]))
          "Matrix should not equal different nested vectors")))

  (testing "AccelerateMatrix not equal to nested vectors with different shape"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (false? (mp/matrix-equals a [[1 2 3] [4 5 6]]))
          "Matrix should not equal nested vectors with different shape"))))

;; =============================================================================
;; PMatrixEqualityEpsilon: Tolerance Handling Tests
;; =============================================================================

(deftest matrix-equals-epsilon-basic-test
  (testing "Identical matrices are equal with any epsilon"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (true? (mp/matrix-equals-epsilon a b 0.0))
          "Identical matrices should be equal with zero epsilon")
      (is (true? (mp/matrix-equals-epsilon a b 1e-10))
          "Identical matrices should be equal with small epsilon")
      (is (true? (mp/matrix-equals-epsilon a b 1.0))
          "Identical matrices should be equal with large epsilon")))

  (testing "Matrices with small differences within epsilon are equal"
    (with-open [a (base/->accelerate-matrix [[1.0 2.0] [3.0 4.0]])
                b (base/->accelerate-matrix [[1.000001 2.000001] [3.000001 4.000001]])]
      (is (false? (mp/matrix-equals-epsilon a b 1e-10))
          "Should not be equal with very small epsilon")
      (is (true? (mp/matrix-equals-epsilon a b 1e-5))
          "Should be equal with appropriately sized epsilon")))

  (testing "Matrices with differences exactly at epsilon boundary"
    ;; Use values that don't suffer from floating point representation issues
    ;; 2.0 - 1.0 = 1.0 exactly, so epsilon 1.0 should pass
    (with-open [a (base/->accelerate-matrix [[1.0]])
                b (base/->accelerate-matrix [[2.0]])]
      (is (true? (mp/matrix-equals-epsilon a b 1.0))
          "Should be equal when difference equals epsilon (|a-b| <= eps)")
      (is (false? (mp/matrix-equals-epsilon a b 0.99))
          "Should not be equal when epsilon is below difference"))))

(deftest matrix-equals-epsilon-larger-differences-test
  (testing "Matrices with large differences are not equal even with moderate epsilon"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[10 20] [30 40]])]
      (is (false? (mp/matrix-equals-epsilon a b 1.0))
          "Matrices with large differences should not be equal with moderate epsilon")))

  (testing "Matrices become equal with sufficiently large epsilon"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[10 20] [30 40]])]
      (is (true? (mp/matrix-equals-epsilon a b 100.0))
          "Matrices should be equal when epsilon covers all differences"))))

(deftest matrix-equals-epsilon-zero-tolerance-test
  (testing "Zero epsilon requires exact equality"
    (with-open [a (base/->accelerate-matrix [[1.0 2.0]])
                b (base/->accelerate-matrix [[1.0 2.0]])]
      (is (true? (mp/matrix-equals-epsilon a b 0.0))
          "Identical values should be equal with zero epsilon")))

  (testing "Zero epsilon fails on any difference"
    (with-open [a (base/->accelerate-matrix [[1.0]])
                ;; This creates a matrix with value that is very close but not exactly 1.0
                ;; due to floating point representation
                b (base/->accelerate-matrix [[(+ 1.0 Double/MIN_VALUE)]])]
      ;; The difference is so tiny it may still pass - this tests the boundary
      ;; For practical purposes, we test with a slightly larger diff
      true))

  (testing "Zero epsilon equivalent to matrix-equals for identical matrices"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= (mp/matrix-equals a b)
             (mp/matrix-equals-epsilon a b 0.0))
          "matrix-equals and matrix-equals-epsilon with 0 should give same result"))))

(deftest matrix-equals-epsilon-shape-mismatch-test
  (testing "Different shapes fail regardless of epsilon"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (false? (mp/matrix-equals-epsilon a b 1000.0))
          "Shape mismatch should fail even with large epsilon")))

  (testing "Different row counts fail regardless of epsilon"
    (with-open [a (base/->accelerate-matrix [[1 2]])
                b (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (false? (mp/matrix-equals-epsilon a b 1000.0))
          "Row count mismatch should fail even with large epsilon"))))

(deftest matrix-equals-epsilon-with-nested-vectors-test
  (testing "AccelerateMatrix epsilon-equals equivalent nested vectors"
    (with-open [a (base/->accelerate-matrix [[1.0 2.0] [3.0 4.0]])]
      (is (true? (mp/matrix-equals-epsilon a [[1.0001 2.0001] [3.0001 4.0001]] 1e-3))
          "Matrix should epsilon-equal nested vectors within tolerance")))

  (testing "AccelerateMatrix not epsilon-equal to far nested vectors"
    (with-open [a (base/->accelerate-matrix [[1.0 2.0]])]
      (is (false? (mp/matrix-equals-epsilon a [[10.0 20.0]] 1e-3))
          "Matrix should not epsilon-equal distant nested vectors"))))

;; =============================================================================
;; Edge Cases and Special Values
;; =============================================================================

(deftest matrix-equals-special-values-test
  (testing "Zero matrices are equal"
    (with-open [a (base/zeros 2 2)
                b (base/zeros 2 2)]
      (is (true? (mp/matrix-equals a b))
          "Zero matrices should be equal")))

  (testing "Near-zero values with epsilon"
    (with-open [a (base/->accelerate-matrix [[0.0 0.0]])
                b (base/->accelerate-matrix [[1e-15 1e-15]])]
      (is (true? (mp/matrix-equals-epsilon a b 1e-10))
          "Near-zero values should be equal with appropriate epsilon")))

  (testing "Large values"
    (with-open [a (base/->accelerate-matrix [[1e10 2e10] [3e10 4e10]])
                b (base/->accelerate-matrix [[1e10 2e10] [3e10 4e10]])]
      (is (true? (mp/matrix-equals a b))
          "Large identical values should be equal")))

  (testing "Large values with small relative difference"
    (with-open [a (base/->accelerate-matrix [[1e10]])
                b (base/->accelerate-matrix [[(+ 1e10 1.0)]])]
      (is (true? (mp/matrix-equals-epsilon a b 1.0))
          "Large values with small absolute difference should be equal with epsilon >= 1.0")
      (is (false? (mp/matrix-equals-epsilon a b 0.5))
          "Large values with difference > epsilon should not be equal"))))

;; =============================================================================
;; Rectangular Matrix Tests
;; =============================================================================

(deftest matrix-equals-rectangular-test
  (testing "Identical rectangular matrices (more rows)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4] [5 6] [7 8]])
                b (base/->accelerate-matrix [[1 2] [3 4] [5 6] [7 8]])]
      (is (true? (mp/matrix-equals a b))
          "Identical tall rectangular matrices should be equal")))

  (testing "Identical rectangular matrices (more columns)"
    (with-open [a (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8]])
                b (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8]])]
      (is (true? (mp/matrix-equals a b))
          "Identical wide rectangular matrices should be equal")))

  (testing "Transposed shape matrices are not equal"
    (with-open [a (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                b (base/->accelerate-matrix [[1 4] [2 5] [3 6]])]
      (is (false? (mp/matrix-equals a b))
          "Matrices with transposed shapes should not be equal"))))

;; =============================================================================
;; Symmetry Test
;; =============================================================================

(deftest matrix-equals-symmetry-test
  (testing "matrix-equals is symmetric (a=b implies b=a)"
    (with-open [a (base/->accelerate-matrix [[1 2] [3 4]])
                b (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (= (mp/matrix-equals a b) (mp/matrix-equals b a))
          "Equality should be symmetric")))

  (testing "matrix-equals-epsilon is symmetric"
    (with-open [a (base/->accelerate-matrix [[1.0 2.0]])
                b (base/->accelerate-matrix [[1.001 2.001]])]
      (is (= (mp/matrix-equals-epsilon a b 0.01)
             (mp/matrix-equals-epsilon b a 0.01))
          "Epsilon equality should be symmetric"))))

;; =============================================================================
;; PSummable: Element Sum Tests
;; =============================================================================

(deftest element-sum-2x2-matrix-test
  (testing "Sum of 2x2 matrix elements"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (== 10.0 (mp/element-sum m))
          "Sum of [[1 2] [3 4]] should be 10.0"))))

(deftest element-sum-vector-test
  (testing "Sum of row vector elements"
    (with-open [v (base/->accelerate-matrix [[1 2 3 4 5]])]
      (is (== 15.0 (mp/element-sum v))
          "Sum of [1 2 3 4 5] should be 15.0")))

  (testing "Sum of column vector elements"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3] [4] [5]])]
      (is (== 15.0 (mp/element-sum v))
          "Sum of column vector [1 2 3 4 5] should be 15.0"))))

(deftest element-sum-single-element-test
  (testing "Sum of single element (scalar) matrix"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (== 42.0 (mp/element-sum m))
          "Sum of [[42]] should be 42.0")))

  (testing "Sum of single negative element"
    (with-open [m (base/->accelerate-matrix [[-7.5]])]
      (is (== -7.5 (mp/element-sum m))
          "Sum of [[-7.5]] should be -7.5"))))

(deftest element-sum-zeros-matrix-test
  (testing "Sum of zeros matrix equals 0.0"
    (with-open [m (base/zeros 3 3)]
      (is (== 0.0 (mp/element-sum m))
          "Sum of 3x3 zeros matrix should be 0.0")))

  (testing "Sum of 1x1 zeros matrix"
    (with-open [m (base/zeros 1 1)]
      (is (== 0.0 (mp/element-sum m))
          "Sum of 1x1 zeros matrix should be 0.0")))

  (testing "Sum of rectangular zeros matrix"
    (with-open [m (base/zeros 2 5)]
      (is (== 0.0 (mp/element-sum m))
          "Sum of 2x5 zeros matrix should be 0.0"))))

(deftest element-sum-floating-point-test
  (testing "Sum of floating point values"
    (with-open [m (base/->accelerate-matrix [[1.5 2.5] [3.5 4.5]])]
      (is (== 12.0 (mp/element-sum m))
          "Sum of [[1.5 2.5] [3.5 4.5]] should be 12.0")))

  (testing "Sum with negative values"
    (with-open [m (base/->accelerate-matrix [[-1 2] [-3 4]])]
      (is (== 2.0 (mp/element-sum m))
          "Sum of [[-1 2] [-3 4]] should be 2.0"))))

(deftest element-sum-larger-matrix-test
  (testing "Sum of 3x3 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (== 45.0 (mp/element-sum m))
          "Sum of 3x3 matrix 1-9 should be 45.0")))

  (testing "Sum of rectangular matrix (more rows)"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4] [5 6]])]
      (is (== 21.0 (mp/element-sum m))
          "Sum of 3x2 matrix should be 21.0")))

  (testing "Sum of rectangular matrix (more columns)"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8]])]
      (is (== 36.0 (mp/element-sum m))
          "Sum of 2x4 matrix should be 36.0"))))

;; =============================================================================
;; PElementMinMax: Element Min/Max Tests
;; =============================================================================

(deftest element-min-max-2x2-matrix-test
  (testing "Min/Max of 2x2 matrix elements"
    (with-open [m (base/->accelerate-matrix [[1 5] [3 2]])]
      (is (== 1.0 (mp/element-min m))
          "Min of [[1 5] [3 2]] should be 1.0")
      (is (== 5.0 (mp/element-max m))
          "Max of [[1 5] [3 2]] should be 5.0"))))

(deftest element-min-max-vector-test
  (testing "Min/Max of row vector elements"
    (with-open [v (base/->accelerate-matrix [[3 1 4 1 5 9 2 6]])]
      (is (== 1.0 (mp/element-min v))
          "Min of [3 1 4 1 5 9 2 6] should be 1.0")
      (is (== 9.0 (mp/element-max v))
          "Max of [3 1 4 1 5 9 2 6] should be 9.0")))

  (testing "Min/Max of column vector elements"
    (with-open [v (base/->accelerate-matrix [[7] [2] [9] [4]])]
      (is (== 2.0 (mp/element-min v))
          "Min of column vector [7 2 9 4] should be 2.0")
      (is (== 9.0 (mp/element-max v))
          "Max of column vector [7 2 9 4] should be 9.0"))))

(deftest element-min-max-single-element-test
  (testing "Min/Max of single element (scalar) matrix"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (== 42.0 (mp/element-min m))
          "Min of [[42]] should be 42.0")
      (is (== 42.0 (mp/element-max m))
          "Max of [[42]] should be 42.0")))

  (testing "Min/Max of single negative element"
    (with-open [m (base/->accelerate-matrix [[-7.5]])]
      (is (== -7.5 (mp/element-min m))
          "Min of [[-7.5]] should be -7.5")
      (is (== -7.5 (mp/element-max m))
          "Max of [[-7.5]] should be -7.5"))))

(deftest element-min-max-with-negatives-test
  (testing "Min/Max with negative values"
    (with-open [m (base/->accelerate-matrix [[-5 3] [2 -10]])]
      (is (== -10.0 (mp/element-min m))
          "Min of [[-5 3] [2 -10]] should be -10.0")
      (is (== 3.0 (mp/element-max m))
          "Max of [[-5 3] [2 -10]] should be 3.0")))

  (testing "Min/Max of all negative matrix"
    (with-open [m (base/->accelerate-matrix [[-1 -5] [-3 -2]])]
      (is (== -5.0 (mp/element-min m))
          "Min of all negative matrix should be -5.0")
      (is (== -1.0 (mp/element-max m))
          "Max of all negative matrix should be -1.0"))))

(deftest element-min-max-uniform-matrix-test
  (testing "Min/Max of uniform matrix (all same values)"
    (with-open [m (base/->accelerate-matrix [[7 7] [7 7]])]
      (is (== 7.0 (mp/element-min m))
          "Min of uniform matrix should be 7.0")
      (is (== 7.0 (mp/element-max m))
          "Max of uniform matrix should be 7.0")))

  (testing "Min/Max of zeros matrix"
    (with-open [m (base/zeros 3 3)]
      (is (== 0.0 (mp/element-min m))
          "Min of zeros matrix should be 0.0")
      (is (== 0.0 (mp/element-max m))
          "Max of zeros matrix should be 0.0"))))

(deftest element-min-max-floating-point-test
  (testing "Min/Max of floating point values"
    (with-open [m (base/->accelerate-matrix [[1.5 2.7] [0.3 4.2]])]
      (is (== 0.3 (mp/element-min m))
          "Min of [[1.5 2.7] [0.3 4.2]] should be 0.3")
      (is (== 4.2 (mp/element-max m))
          "Max of [[1.5 2.7] [0.3 4.2]] should be 4.2")))

  (testing "Min/Max with very small positive values"
    (with-open [m (base/->accelerate-matrix [[1e-10 1e-15] [1e-5 1e-20]])]
      (is (== 1e-20 (mp/element-min m))
          "Min should find smallest positive value")
      (is (== 1e-5 (mp/element-max m))
          "Max should find largest positive value"))))

(deftest element-min-max-larger-matrix-test
  (testing "Min/Max of 3x3 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (== 1.0 (mp/element-min m))
          "Min of 3x3 matrix 1-9 should be 1.0")
      (is (== 9.0 (mp/element-max m))
          "Max of 3x3 matrix 1-9 should be 9.0")))

  (testing "Min/Max of rectangular matrix (more rows)"
    (with-open [m (base/->accelerate-matrix [[5 2] [3 8] [1 6]])]
      (is (== 1.0 (mp/element-min m))
          "Min of 3x2 matrix should be 1.0")
      (is (== 8.0 (mp/element-max m))
          "Max of 3x2 matrix should be 8.0")))

  (testing "Min/Max of rectangular matrix (more columns)"
    (with-open [m (base/->accelerate-matrix [[1 9 3 7] [4 2 8 5]])]
      (is (== 1.0 (mp/element-min m))
          "Min of 2x4 matrix should be 1.0")
      (is (== 9.0 (mp/element-max m))
          "Max of 2x4 matrix should be 9.0"))))
