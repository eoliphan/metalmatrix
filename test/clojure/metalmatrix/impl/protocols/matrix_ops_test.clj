(ns metalmatrix.impl.protocols.matrix-ops-test
  "Tests for PMatrixOps protocol in metalmatrix.impl.protocols.matrix-ops.

   Verifies:
   - trace: sum of diagonal elements for square matrices
   - determinant: matrix determinant via LU decomposition
   - inverse: matrix inverse via LU + getri

   Test categories:
   - Identity matrix trace: trace(I_n) = n
   - General square matrices: trace of known values
   - Non-square matrices: should throw exception
   - Edge cases: 1x1 matrix, floating point values"
  (:require [clojure.test :refer [deftest testing is]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.matrix-ops]  ; Load protocol extensions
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

;; =============================================================================
;; PMatrixOps: Trace of Identity Matrix Tests
;; =============================================================================

(deftest trace-identity-matrix-4x4-test
  (testing "Trace of 4x4 identity matrix equals dimension"
    (with-open [I (base/identity-matrix 4)]
      (is (== 4.0 (mp/trace I))
          "Trace of 4x4 identity matrix should be 4.0"))))

(deftest trace-identity-matrix-various-sizes-test
  (testing "Trace of 1x1 identity matrix"
    (with-open [I (base/identity-matrix 1)]
      (is (== 1.0 (mp/trace I))
          "Trace of 1x1 identity matrix should be 1.0")))

  (testing "Trace of 2x2 identity matrix"
    (with-open [I (base/identity-matrix 2)]
      (is (== 2.0 (mp/trace I))
          "Trace of 2x2 identity matrix should be 2.0")))

  (testing "Trace of 3x3 identity matrix"
    (with-open [I (base/identity-matrix 3)]
      (is (== 3.0 (mp/trace I))
          "Trace of 3x3 identity matrix should be 3.0")))

  (testing "Trace of 5x5 identity matrix"
    (with-open [I (base/identity-matrix 5)]
      (is (== 5.0 (mp/trace I))
          "Trace of 5x5 identity matrix should be 5.0")))

  (testing "Trace of 10x10 identity matrix"
    (with-open [I (base/identity-matrix 10)]
      (is (== 10.0 (mp/trace I))
          "Trace of 10x10 identity matrix should be 10.0"))))

;; =============================================================================
;; PMatrixOps: Trace of 2x2 Matrix Tests
;; =============================================================================

(deftest trace-2x2-matrix-test
  (testing "Trace of 2x2 matrix [[1 2] [3 4]] = 1 + 4 = 5"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (== 5.0 (mp/trace m))
          "Trace of [[1 2] [3 4]] should be 5.0")))

  (testing "Trace of 2x2 zeros matrix"
    (with-open [m (base/zeros 2 2)]
      (is (== 0.0 (mp/trace m))
          "Trace of 2x2 zeros matrix should be 0.0")))

  (testing "Trace of 2x2 matrix with negative diagonal"
    (with-open [m (base/->accelerate-matrix [[-3 5] [7 -2]])]
      (is (== -5.0 (mp/trace m))
          "Trace of [[-3 5] [7 -2]] should be -5.0")))

  (testing "Trace of 2x2 matrix with floating point diagonal"
    (with-open [m (base/->accelerate-matrix [[1.5 2.0] [3.0 4.5]])]
      (is (== 6.0 (mp/trace m))
          "Trace of [[1.5 2.0] [3.0 4.5]] should be 6.0"))))

;; =============================================================================
;; PMatrixOps: Trace of 3x3 Matrix Tests
;; =============================================================================

(deftest trace-3x3-matrix-test
  (testing "Trace of 3x3 matrix [[1 2 3] [4 5 6] [7 8 9]] = 1 + 5 + 9 = 15"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (== 15.0 (mp/trace m))
          "Trace of 3x3 matrix 1-9 should be 15.0")))

  (testing "Trace of 3x3 diagonal matrix"
    (with-open [m (base/->accelerate-matrix [[2 0 0] [0 3 0] [0 0 5]])]
      (is (== 10.0 (mp/trace m))
          "Trace of diagonal matrix [[2 0 0] [0 3 0] [0 0 5]] should be 10.0")))

  (testing "Trace of 3x3 matrix with known values"
    (with-open [m (base/->accelerate-matrix [[10 20 30] [40 50 60] [70 80 90]])]
      (is (== 150.0 (mp/trace m))
          "Trace of [[10 20 30] [40 50 60] [70 80 90]] should be 150.0")))

  (testing "Trace of 3x3 matrix with mixed positive/negative diagonal"
    (with-open [m (base/->accelerate-matrix [[5 1 2] [3 -7 4] [6 8 2]])]
      (is (== 0.0 (mp/trace m))
          "Trace of [[5 1 2] [3 -7 4] [6 8 2]] should be 0.0 (5 + (-7) + 2)"))))

;; =============================================================================
;; PMatrixOps: Trace of 1x1 Matrix Tests
;; =============================================================================

(deftest trace-1x1-matrix-test
  (testing "Trace of 1x1 matrix equals the single element"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (== 42.0 (mp/trace m))
          "Trace of [[42]] should be 42.0")))

  (testing "Trace of 1x1 matrix with negative value"
    (with-open [m (base/->accelerate-matrix [[-7.5]])]
      (is (== -7.5 (mp/trace m))
          "Trace of [[-7.5]] should be -7.5")))

  (testing "Trace of 1x1 zero matrix"
    (with-open [m (base/->accelerate-matrix [[0]])]
      (is (== 0.0 (mp/trace m))
          "Trace of [[0]] should be 0.0"))))

;; =============================================================================
;; PMatrixOps: Trace of Non-Square Matrices (Error Cases)
;; =============================================================================

(deftest trace-non-square-matrix-throws-test
  (testing "Trace of 2x3 matrix throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"Matrix must be square"
                            (mp/trace m))
          "Trace of non-square matrix should throw")))

  (testing "Trace of 3x2 matrix throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4] [5 6]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"Matrix must be square"
                            (mp/trace m))
          "Trace of non-square matrix should throw")))

  (testing "Trace of row vector (1xN) throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"Matrix must be square"
                            (mp/trace m))
          "Trace of row vector should throw")))

  (testing "Trace of column vector (Nx1) throws exception"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3] [4] [5]])]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo
                            #"Matrix must be square"
                            (mp/trace m))
          "Trace of column vector should throw"))))

;; =============================================================================
;; PMatrixOps: Trace Edge Cases
;; =============================================================================

(deftest trace-large-matrix-test
  (testing "Trace of 100x100 identity matrix"
    (with-open [I (base/identity-matrix 100)]
      (is (== 100.0 (mp/trace I))
          "Trace of 100x100 identity matrix should be 100.0"))))

(deftest trace-floating-point-precision-test
  (testing "Trace with small floating point values"
    (with-open [m (base/->accelerate-matrix [[1e-10 0] [0 2e-10]])]
      (let [result (mp/trace m)
            expected 3e-10]
        (is (< (Math/abs (- result expected)) 1e-20)
            "Trace should correctly sum small floating point values"))))

  (testing "Trace with large floating point values"
    (with-open [m (base/->accelerate-matrix [[1e10 0] [0 2e10]])]
      (let [result (mp/trace m)
            expected 3e10]
        (is (< (Math/abs (- result expected)) 1)
            "Trace should correctly sum large floating point values")))))

;; =============================================================================
;; PMatrixOps: Determinant and Inverse (Phase 3 - Now Implemented)
;; =============================================================================

(deftest determinant-test
  (testing "determinant of 2x2 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; det = 1*4 - 2*3 = -2
      (is (approx= -2.0 (mp/determinant m) 1e-10)
          "determinant should be -2 for [[1 2] [3 4]]")))

  (testing "determinant of identity matrix is 1"
    (with-open [m (base/->accelerate-matrix [[1 0] [0 1]])]
      (is (approx= 1.0 (mp/determinant m) 1e-10)
          "determinant of identity should be 1")))

  (testing "determinant of singular matrix is 0"
    (with-open [m (base/->accelerate-matrix [[1 2] [2 4]])]
      (is (approx= 0.0 (mp/determinant m) 1e-10)
          "determinant of singular matrix should be 0"))))

(deftest inverse-test
  (testing "inverse of 2x2 matrix"
    (with-open [m (base/->accelerate-matrix [[4 7] [2 6]])
                m-inv (mp/inverse m)]
      ;; Verify A * A^-1 = I
      (with-open [I (mp/matrix-multiply m m-inv)]
        (is (approx= 1.0 (base/mget I 0 0) 1e-10))
        (is (approx= 0.0 (base/mget I 0 1) 1e-10))
        (is (approx= 0.0 (base/mget I 1 0) 1e-10))
        (is (approx= 1.0 (base/mget I 1 1) 1e-10)))))

  (testing "inverse of identity matrix is identity"
    (with-open [m (base/->accelerate-matrix [[1 0] [0 1]])
                m-inv (mp/inverse m)]
      (is (approx= 1.0 (base/mget m-inv 0 0) 1e-10))
      (is (approx= 0.0 (base/mget m-inv 0 1) 1e-10))
      (is (approx= 0.0 (base/mget m-inv 1 0) 1e-10))
      (is (approx= 1.0 (base/mget m-inv 1 1) 1e-10))))

  (testing "inverse of singular matrix throws exception"
    (with-open [m (base/->accelerate-matrix [[1 2] [2 4]])]
      (is (thrown? Exception (mp/inverse m))
          "inverse of singular matrix should throw"))))
