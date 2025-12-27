(ns metalmatrix.impl.protocols.mandatory-test
  "Tests for mandatory protocols in metalmatrix.impl.protocols.mandatory.

   Verifies:
   - PImplementation: implementation-key, meta-info, construct-matrix, etc.
   - PDimensionInfo: dimensionality, get-shape, is-scalar?, is-vector?, dimension-count
   - PIndexedAccess: get-1d, get-2d, get-nd
   - PIndexedSetting: set-1d, set-2d, set-nd, is-mutable?
   - PIndexedSettingMutable: set-1d!, set-2d!, set-nd!
   - PMatrixCloning: clone with independent memory
   - PTypeInfo: element-type returns Double/TYPE"
  (:require [clojure.test :refer [deftest testing is]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.mandatory]  ; Load protocol extensions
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
;; Reference Matrix for Protocol Tests
;; =============================================================================

(def ^:private test-matrix
  "A reference matrix for testing protocol methods.
   We use zeros since it's lightweight and doesn't need closing in every test."
  (base/zeros 2 2))

;; =============================================================================
;; implementation-key Tests
;; =============================================================================

(deftest implementation-key-returns-accelerate
  (testing "implementation-key returns :accelerate keyword"
    (is (= :accelerate (mp/implementation-key test-matrix))
        "Should return :accelerate as the implementation identifier"))

  (testing "implementation-key works with any AccelerateMatrix instance"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (= :accelerate (mp/implementation-key m))))))

;; =============================================================================
;; meta-info Tests
;; =============================================================================

(deftest meta-info-returns-documentation
  (testing "meta-info returns map with :doc key"
    (let [info (mp/meta-info test-matrix)]
      (is (map? info)
          "meta-info should return a map")
      (is (contains? info :doc)
          "meta-info should contain :doc key")
      (is (string? (:doc info))
          ":doc value should be a string")
      (is (clojure.string/includes? (:doc info) "Accelerate")
          ":doc should mention Accelerate backend"))))

;; =============================================================================
;; construct-matrix Tests
;; =============================================================================

(deftest construct-matrix-from-nested-vectors
  (testing "construct-matrix from 2D nested vectors"
    (with-open [m (mp/construct-matrix test-matrix [[1 2] [3 4]])]
      (is (instance? AccelerateMatrix m)
          "Should return AccelerateMatrix")
      (is (= [2 2] (:shape m))
          "Shape should be [2 2]")
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 0 1)))
      (is (approx= 3.0 (base/mget m 1 0)))
      (is (approx= 4.0 (base/mget m 1 1)))))

  (testing "construct-matrix from nested lists"
    (with-open [m (mp/construct-matrix test-matrix '((1 2 3) (4 5 6)))]
      (is (instance? AccelerateMatrix m))
      (is (= [2 3] (:shape m)))
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 6.0 (base/mget m 1 2))))))

(deftest construct-matrix-from-1d-sequence
  (testing "construct-matrix from 1D vector creates column vector"
    (with-open [m (mp/construct-matrix test-matrix [1 2 3])]
      (is (instance? AccelerateMatrix m))
      (is (= [3 1] (:shape m))
          "1D input should create column vector (n x 1)")
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 1 0)))
      (is (approx= 3.0 (base/mget m 2 0)))))

  (testing "construct-matrix from 1D list"
    (with-open [m (mp/construct-matrix test-matrix '(5 6 7 8))]
      (is (= [4 1] (:shape m)))
      (is (approx= 8.0 (base/mget m 3 0))))))

(deftest construct-matrix-from-scalar
  (testing "construct-matrix from scalar creates 1x1 matrix"
    (with-open [m (mp/construct-matrix test-matrix 42)]
      (is (instance? AccelerateMatrix m))
      (is (= [1 1] (:shape m))
          "Scalar should create 1x1 matrix")
      (is (approx= 42.0 (base/mget m 0 0)))))

  (testing "construct-matrix from floating point scalar"
    (with-open [m (mp/construct-matrix test-matrix 3.14159)]
      (is (= [1 1] (:shape m)))
      (is (approx= 3.14159 (base/mget m 0 0))))))

(deftest construct-matrix-from-accelerate-matrix
  (testing "construct-matrix from AccelerateMatrix clones it"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])
                cloned (mp/construct-matrix test-matrix original)]
      (is (instance? AccelerateMatrix cloned))
      (is (= (:shape original) (:shape cloned)))
      (is (approx= (base/mget original 0 0) (base/mget cloned 0 0)))
      (is (approx= (base/mget original 1 1) (base/mget cloned 1 1)))
      ;; Verify they are different instances
      (is (not (identical? original cloned))
          "Cloned matrix should be a different instance"))))

(deftest construct-matrix-from-java-arrays
  (testing "construct-matrix from 1D Java double array"
    (let [arr (double-array [1.0 2.0 3.0])]
      (with-open [m (mp/construct-matrix test-matrix arr)]
        (is (instance? AccelerateMatrix m))
        (is (= [3 1] (:shape m))
            "1D Java array should create column vector")
        (is (approx= 1.0 (base/mget m 0 0)))
        (is (approx= 3.0 (base/mget m 2 0))))))

  (testing "construct-matrix from 1D Java int array"
    (let [arr (int-array [10 20 30])]
      (with-open [m (mp/construct-matrix test-matrix arr)]
        (is (instance? AccelerateMatrix m))
        (is (= [3 1] (:shape m)))
        (is (approx= 10.0 (base/mget m 0 0))))))

  (testing "construct-matrix from 2D Java array"
    (let [arr (into-array [(double-array [1.0 2.0])
                           (double-array [3.0 4.0])])]
      (with-open [m (mp/construct-matrix test-matrix arr)]
        (is (instance? AccelerateMatrix m))
        (is (= [2 2] (:shape m)))
        (is (approx= 1.0 (base/mget m 0 0)))
        (is (approx= 4.0 (base/mget m 1 1)))))))

;; =============================================================================
;; new-vector Tests
;; =============================================================================

(deftest new-vector-creates-column-vector
  (testing "new-vector creates zero-filled column vector"
    (with-open [v (mp/new-vector test-matrix 5)]
      (is (instance? AccelerateMatrix v)
          "Should return AccelerateMatrix")
      (is (= [5 1] (:shape v))
          "Should be a 5x1 column vector")
      (is (= 5 (:rows v)))
      (is (= 1 (:cols v)))
      (doseq [i (range 5)]
        (is (approx= 0.0 (base/mget v i 0))
            (str "Element at row " i " should be 0")))))

  (testing "new-vector with length 1"
    (with-open [v (mp/new-vector test-matrix 1)]
      (is (= [1 1] (:shape v)))
      (is (approx= 0.0 (base/mget v 0 0)))))

  (testing "new-vector with large length"
    (with-open [v (mp/new-vector test-matrix 1000)]
      (is (= [1000 1] (:shape v)))
      (is (approx= 0.0 (base/mget v 0 0)))
      (is (approx= 0.0 (base/mget v 999 0))))))

;; =============================================================================
;; new-matrix Tests
;; =============================================================================

(deftest new-matrix-creates-zero-filled-matrix
  (testing "new-matrix creates zero-filled 2D matrix"
    (with-open [m (mp/new-matrix test-matrix 3 4)]
      (is (instance? AccelerateMatrix m)
          "Should return AccelerateMatrix")
      (is (= [3 4] (:shape m))
          "Should be 3x4 matrix")
      (is (= 3 (:rows m)))
      (is (= 4 (:cols m)))
      (doseq [i (range 3)
              j (range 4)]
        (is (approx= 0.0 (base/mget m i j))
            (str "Element at (" i "," j ") should be 0")))))

  (testing "new-matrix with square dimensions"
    (with-open [m (mp/new-matrix test-matrix 5 5)]
      (is (= [5 5] (:shape m)))
      (is (= 25 (:size m)))))

  (testing "new-matrix with 1x1"
    (with-open [m (mp/new-matrix test-matrix 1 1)]
      (is (= [1 1] (:shape m)))
      (is (approx= 0.0 (base/mget m 0 0))))))

;; =============================================================================
;; new-matrix-nd Tests
;; =============================================================================

(deftest new-matrix-nd-supports-0d-1d-2d
  (testing "new-matrix-nd with 0 dimensions (scalar)"
    (with-open [m (mp/new-matrix-nd test-matrix [])]
      (is (instance? AccelerateMatrix m)
          "0D should return AccelerateMatrix")
      (is (= [1 1] (:shape m))
          "0D represented as 1x1 matrix")))

  (testing "new-matrix-nd with 1 dimension (vector)"
    (with-open [m (mp/new-matrix-nd test-matrix [5])]
      (is (instance? AccelerateMatrix m))
      (is (= [5 1] (:shape m))
          "1D should be column vector")
      (is (= 5 (:rows m)))
      (is (= 1 (:cols m)))))

  (testing "new-matrix-nd with 2 dimensions (matrix)"
    (with-open [m (mp/new-matrix-nd test-matrix [3 4])]
      (is (instance? AccelerateMatrix m))
      (is (= [3 4] (:shape m)))
      (is (= 3 (:rows m)))
      (is (= 4 (:cols m)))))

  (testing "new-matrix-nd with 3+ dimensions returns nil"
    (is (nil? (mp/new-matrix-nd test-matrix [2 3 4]))
        "3D should return nil (not supported)")
    (is (nil? (mp/new-matrix-nd test-matrix [2 3 4 5]))
        "4D should return nil"))

  (testing "new-matrix-nd with shape as list"
    (with-open [m (mp/new-matrix-nd test-matrix '(2 3))]
      (is (= [2 3] (:shape m))))))

;; =============================================================================
;; supports-dimensionality? Tests
;; =============================================================================

(deftest supports-dimensionality-for-0-1-2
  (testing "supports-dimensionality? returns true for 0D"
    (is (true? (mp/supports-dimensionality? test-matrix 0))
        "Should support 0D (scalars)"))

  (testing "supports-dimensionality? returns true for 1D"
    (is (true? (mp/supports-dimensionality? test-matrix 1))
        "Should support 1D (vectors)"))

  (testing "supports-dimensionality? returns true for 2D"
    (is (true? (mp/supports-dimensionality? test-matrix 2))
        "Should support 2D (matrices)"))

  (testing "supports-dimensionality? returns false for 3D+"
    (is (false? (mp/supports-dimensionality? test-matrix 3))
        "Should not support 3D")
    (is (false? (mp/supports-dimensionality? test-matrix 4))
        "Should not support 4D")
    (is (false? (mp/supports-dimensionality? test-matrix 10))
        "Should not support 10D")))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest protocol-integration
  (testing "Can use protocol methods together"
    (with-open [m1 (mp/new-matrix test-matrix 2 3)
                m2 (mp/construct-matrix m1 [[1 2 3] [4 5 6]])]
      (is (= :accelerate (mp/implementation-key m1)))
      (is (= :accelerate (mp/implementation-key m2)))
      (is (= [2 3] (:shape m1)))
      (is (= [2 3] (:shape m2)))
      (is (approx= 0.0 (base/mget m1 0 0)))
      (is (approx= 1.0 (base/mget m2 0 0)))))

  (testing "Protocol methods work with different matrix sizes"
    (doseq [size [1 2 5 10 100]]
      (with-open [v (mp/new-vector test-matrix size)
                  m (mp/new-matrix test-matrix size size)]
        (is (= [size 1] (:shape v)))
        (is (= [size size] (:shape m)))
        (is (= :accelerate (mp/implementation-key v)))
        (is (= :accelerate (mp/implementation-key m)))))))

;; =============================================================================
;; PDimensionInfo Protocol Tests
;; =============================================================================

;; -----------------------------------------------------------------------------
;; dimensionality Tests
;; -----------------------------------------------------------------------------

(deftest dimensionality-for-scalar
  (testing "1x1 matrix has dimensionality 0 (scalar)"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (= 0 (mp/dimensionality m))
          "1x1 matrix should be treated as 0D scalar"))))

(deftest dimensionality-for-column-vector
  (testing "Nx1 matrix has dimensionality 1 (column vector)"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (= 1 (mp/dimensionality v))
          "Nx1 matrix should be 1D (column vector)")))

  (testing "5x1 column vector"
    (with-open [v (base/zeros 5 1)]
      (is (= 1 (mp/dimensionality v))))))

(deftest dimensionality-for-row-vector
  (testing "1xN matrix has dimensionality 1 (row vector)"
    (with-open [v (base/->accelerate-matrix [[1 2 3 4]])]
      (is (= 1 (mp/dimensionality v))
          "1xN matrix should be 1D (row vector)")))

  (testing "1x5 row vector"
    (with-open [v (base/zeros 1 5)]
      (is (= 1 (mp/dimensionality v))))))

(deftest dimensionality-for-matrix
  (testing "MxN matrix where M>1 and N>1 has dimensionality 2"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (= 2 (mp/dimensionality m))
          "2x2 matrix should be 2D")))

  (testing "3x4 matrix"
    (with-open [m (base/zeros 3 4)]
      (is (= 2 (mp/dimensionality m)))))

  (testing "Large matrix"
    (with-open [m (base/zeros 100 50)]
      (is (= 2 (mp/dimensionality m))))))

;; -----------------------------------------------------------------------------
;; get-shape Tests
;; -----------------------------------------------------------------------------

(deftest get-shape-for-scalar
  (testing "1x1 matrix has empty shape []"
    (with-open [m (base/->accelerate-matrix [[3.14]])]
      (is (= [] (mp/get-shape m))
          "0D scalar should have empty shape vector"))))

(deftest get-shape-for-column-vector
  (testing "Nx1 matrix has shape [N]"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (= [3] (mp/get-shape v))
          "3x1 column vector should have shape [3]")))

  (testing "5x1 column vector"
    (with-open [v (base/zeros 5 1)]
      (is (= [5] (mp/get-shape v))))))

(deftest get-shape-for-row-vector
  (testing "1xN matrix has shape [N]"
    (with-open [v (base/->accelerate-matrix [[1 2 3 4]])]
      (is (= [4] (mp/get-shape v))
          "1x4 row vector should have shape [4]")))

  (testing "1x7 row vector"
    (with-open [v (base/zeros 1 7)]
      (is (= [7] (mp/get-shape v))))))

(deftest get-shape-for-matrix
  (testing "MxN matrix has shape [M N]"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= [2 3] (mp/get-shape m))
          "2x3 matrix should have shape [2 3]")))

  (testing "4x5 matrix"
    (with-open [m (base/zeros 4 5)]
      (is (= [4 5] (mp/get-shape m)))))

  (testing "Square matrix"
    (with-open [m (base/identity-matrix 3)]
      (is (= [3 3] (mp/get-shape m))))))

;; -----------------------------------------------------------------------------
;; is-scalar? Tests
;; -----------------------------------------------------------------------------

(deftest is-scalar-predicate
  (testing "1x1 matrix is scalar"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (true? (mp/is-scalar? m))
          "1x1 matrix should be scalar")))

  (testing "Column vector is not scalar"
    (with-open [v (base/->accelerate-matrix [[1] [2]])]
      (is (false? (mp/is-scalar? v))
          "2x1 column vector should not be scalar")))

  (testing "Row vector is not scalar"
    (with-open [v (base/->accelerate-matrix [[1 2]])]
      (is (false? (mp/is-scalar? v))
          "1x2 row vector should not be scalar")))

  (testing "2D matrix is not scalar"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (false? (mp/is-scalar? m))
          "2x2 matrix should not be scalar"))))

;; -----------------------------------------------------------------------------
;; is-vector? Tests
;; -----------------------------------------------------------------------------

(deftest is-vector-predicate
  (testing "Column vector is vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (true? (mp/is-vector? v))
          "3x1 column vector should be vector")))

  (testing "Row vector is vector"
    (with-open [v (base/->accelerate-matrix [[1 2 3]])]
      (is (true? (mp/is-vector? v))
          "1x3 row vector should be vector")))

  (testing "1x1 matrix is not vector (it's scalar)"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (false? (mp/is-vector? m))
          "1x1 matrix should not be vector, it's scalar")))

  (testing "2D matrix is not vector"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (false? (mp/is-vector? m))
          "2x2 matrix should not be vector"))))

;; -----------------------------------------------------------------------------
;; dimension-count Tests
;; -----------------------------------------------------------------------------

(deftest dimension-count-for-rows
  (testing "dimension-count 0 returns rows for matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= 2 (mp/dimension-count m 0))
          "dimension 0 should return number of rows")))

  (testing "dimension-count 0 for column vector"
    (with-open [v (base/zeros 5 1)]
      (is (= 5 (mp/dimension-count v 0)))))

  (testing "dimension-count 0 for row vector"
    (with-open [v (base/zeros 1 4)]
      (is (= 1 (mp/dimension-count v 0))))))

(deftest dimension-count-for-cols
  (testing "dimension-count 1 returns cols for matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= 3 (mp/dimension-count m 1))
          "dimension 1 should return number of columns")))

  (testing "dimension-count 1 for column vector"
    (with-open [v (base/zeros 5 1)]
      (is (= 1 (mp/dimension-count v 1)))))

  (testing "dimension-count 1 for row vector"
    (with-open [v (base/zeros 1 4)]
      (is (= 4 (mp/dimension-count v 1))))))

(deftest dimension-count-out-of-bounds
  (testing "dimension-count throws for dimension >= 2"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/dimension-count m 2))
          "dimension 2 should throw IndexOutOfBoundsException")
      (is (thrown? IndexOutOfBoundsException
                   (mp/dimension-count m 5))
          "dimension 5 should throw IndexOutOfBoundsException"))))

;; -----------------------------------------------------------------------------
;; PDimensionInfo Integration Tests
;; -----------------------------------------------------------------------------

(deftest pdimensioninfo-integration
  (testing "PDimensionInfo methods are consistent with each other"
    ;; Scalar case
    (with-open [scalar (base/->accelerate-matrix [[7]])]
      (is (= 0 (mp/dimensionality scalar)))
      (is (= [] (mp/get-shape scalar)))
      (is (true? (mp/is-scalar? scalar)))
      (is (false? (mp/is-vector? scalar))))

    ;; Column vector case
    (with-open [col-vec (base/zeros 4 1)]
      (is (= 1 (mp/dimensionality col-vec)))
      (is (= [4] (mp/get-shape col-vec)))
      (is (false? (mp/is-scalar? col-vec)))
      (is (true? (mp/is-vector? col-vec)))
      (is (= 4 (mp/dimension-count col-vec 0)))
      (is (= 1 (mp/dimension-count col-vec 1))))

    ;; Row vector case
    (with-open [row-vec (base/zeros 1 6)]
      (is (= 1 (mp/dimensionality row-vec)))
      (is (= [6] (mp/get-shape row-vec)))
      (is (false? (mp/is-scalar? row-vec)))
      (is (true? (mp/is-vector? row-vec)))
      (is (= 1 (mp/dimension-count row-vec 0)))
      (is (= 6 (mp/dimension-count row-vec 1))))

    ;; Matrix case
    (with-open [matrix (base/zeros 3 5)]
      (is (= 2 (mp/dimensionality matrix)))
      (is (= [3 5] (mp/get-shape matrix)))
      (is (false? (mp/is-scalar? matrix)))
      (is (false? (mp/is-vector? matrix)))
      (is (= 3 (mp/dimension-count matrix 0)))
      (is (= 5 (mp/dimension-count matrix 1))))))

;; =============================================================================
;; PIndexedAccess Protocol Tests
;; =============================================================================

;; -----------------------------------------------------------------------------
;; get-1d Tests
;; -----------------------------------------------------------------------------

(deftest get-1d-for-column-vector
  (testing "get-1d for column vector (Nx1)"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3] [4]])]
      (is (approx= 1.0 (mp/get-1d v 0))
          "First element should be 1.0")
      (is (approx= 2.0 (mp/get-1d v 1)))
      (is (approx= 3.0 (mp/get-1d v 2)))
      (is (approx= 4.0 (mp/get-1d v 3))
          "Last element should be 4.0")))

  (testing "get-1d for column vector with larger size"
    (with-open [v (base/->accelerate-matrix [[10] [20] [30] [40] [50]])]
      (is (approx= 10.0 (mp/get-1d v 0)))
      (is (approx= 30.0 (mp/get-1d v 2)))
      (is (approx= 50.0 (mp/get-1d v 4))))))

(deftest get-1d-for-row-vector
  (testing "get-1d for row vector (1xN)"
    (with-open [v (base/->accelerate-matrix [[1 2 3 4]])]
      (is (approx= 1.0 (mp/get-1d v 0))
          "First element should be 1.0")
      (is (approx= 2.0 (mp/get-1d v 1)))
      (is (approx= 3.0 (mp/get-1d v 2)))
      (is (approx= 4.0 (mp/get-1d v 3))
          "Last element should be 4.0")))

  (testing "get-1d for row vector with larger size"
    (with-open [v (base/->accelerate-matrix [[10 20 30 40 50]])]
      (is (approx= 10.0 (mp/get-1d v 0)))
      (is (approx= 30.0 (mp/get-1d v 2)))
      (is (approx= 50.0 (mp/get-1d v 4))))))

(deftest get-1d-out-of-bounds
  (testing "get-1d throws for negative index"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-1d v -1))
          "Negative index should throw")))

  (testing "get-1d throws for index >= size (column vector)"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-1d v 3))
          "Index equal to size should throw")
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-1d v 10))
          "Index greater than size should throw")))

  (testing "get-1d throws for index >= size (row vector)"
    (with-open [v (base/->accelerate-matrix [[1 2 3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-1d v 3)))
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-1d v 5))))))

;; -----------------------------------------------------------------------------
;; get-2d Tests
;; -----------------------------------------------------------------------------

(deftest get-2d-for-matrix
  (testing "get-2d for 2x3 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (is (approx= 1.0 (mp/get-2d m 0 0))
          "Element at (0,0) should be 1.0")
      (is (approx= 2.0 (mp/get-2d m 0 1)))
      (is (approx= 3.0 (mp/get-2d m 0 2)))
      (is (approx= 4.0 (mp/get-2d m 1 0)))
      (is (approx= 5.0 (mp/get-2d m 1 1)))
      (is (approx= 6.0 (mp/get-2d m 1 2))
          "Element at (1,2) should be 6.0")))

  (testing "get-2d for 3x2 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2]
                                             [3 4]
                                             [5 6]])]
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 2.0 (mp/get-2d m 0 1)))
      (is (approx= 3.0 (mp/get-2d m 1 0)))
      (is (approx= 4.0 (mp/get-2d m 1 1)))
      (is (approx= 5.0 (mp/get-2d m 2 0)))
      (is (approx= 6.0 (mp/get-2d m 2 1))))))

(deftest get-2d-for-square-matrix
  (testing "get-2d for 3x3 identity-like pattern"
    (with-open [m (base/identity-matrix 3)]
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 0.0 (mp/get-2d m 0 1)))
      (is (approx= 0.0 (mp/get-2d m 0 2)))
      (is (approx= 0.0 (mp/get-2d m 1 0)))
      (is (approx= 1.0 (mp/get-2d m 1 1)))
      (is (approx= 0.0 (mp/get-2d m 1 2)))
      (is (approx= 0.0 (mp/get-2d m 2 0)))
      (is (approx= 0.0 (mp/get-2d m 2 1)))
      (is (approx= 1.0 (mp/get-2d m 2 2))))))

(deftest get-2d-for-1x1-scalar
  (testing "get-2d for 1x1 matrix (scalar)"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (approx= 42.0 (mp/get-2d m 0 0))))))

(deftest get-2d-for-vectors
  (testing "get-2d for column vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (approx= 1.0 (mp/get-2d v 0 0)))
      (is (approx= 2.0 (mp/get-2d v 1 0)))
      (is (approx= 3.0 (mp/get-2d v 2 0)))))

  (testing "get-2d for row vector"
    (with-open [v (base/->accelerate-matrix [[1 2 3]])]
      (is (approx= 1.0 (mp/get-2d v 0 0)))
      (is (approx= 2.0 (mp/get-2d v 0 1)))
      (is (approx= 3.0 (mp/get-2d v 0 2))))))

(deftest get-2d-out-of-bounds
  (testing "get-2d throws for negative row"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-2d m -1 0)))))

  (testing "get-2d throws for negative column"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-2d m 0 -1)))))

  (testing "get-2d throws for row >= rows"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-2d m 2 0)))
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-2d m 5 0)))))

  (testing "get-2d throws for col >= cols"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-2d m 0 2)))
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-2d m 0 10))))))

;; -----------------------------------------------------------------------------
;; get-nd Tests
;; -----------------------------------------------------------------------------

(deftest get-nd-with-empty-indexes
  (testing "get-nd with [] for scalar (1x1)"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (is (approx= 42.0 (mp/get-nd m []))
          "Empty index vector should return the scalar value")))

  (testing "get-nd with [] returns (0,0) for any matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (approx= 1.0 (mp/get-nd m []))))))

(deftest get-nd-with-single-index
  (testing "get-nd with [i] for column vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (approx= 1.0 (mp/get-nd v [0])))
      (is (approx= 2.0 (mp/get-nd v [1])))
      (is (approx= 3.0 (mp/get-nd v [2])))))

  (testing "get-nd with [i] for row vector"
    (with-open [v (base/->accelerate-matrix [[10 20 30]])]
      (is (approx= 10.0 (mp/get-nd v [0])))
      (is (approx= 20.0 (mp/get-nd v [1])))
      (is (approx= 30.0 (mp/get-nd v [2]))))))

(deftest get-nd-with-two-indexes
  (testing "get-nd with [i j] for matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (is (approx= 1.0 (mp/get-nd m [0 0])))
      (is (approx= 2.0 (mp/get-nd m [0 1])))
      (is (approx= 3.0 (mp/get-nd m [0 2])))
      (is (approx= 4.0 (mp/get-nd m [1 0])))
      (is (approx= 5.0 (mp/get-nd m [1 1])))
      (is (approx= 6.0 (mp/get-nd m [1 2]))))))

(deftest get-nd-with-list-indexes
  (testing "get-nd works with list as index collection"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (approx= 1.0 (mp/get-nd m '(0 0))))
      (is (approx= 4.0 (mp/get-nd m '(1 1)))))))

(deftest get-nd-out-of-bounds
  (testing "get-nd throws for single index out of bounds"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-nd v [3])))))

  (testing "get-nd throws for 2D index out of bounds"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-nd m [2 0])))
      (is (thrown? IndexOutOfBoundsException
                   (mp/get-nd m [0 2]))))))

(deftest get-nd-unsupported-dimensions
  (testing "get-nd throws for 3+ index dimensions"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IllegalArgumentException
                   (mp/get-nd m [0 0 0]))
          "3D indexing should throw IllegalArgumentException")
      (is (thrown? IllegalArgumentException
                   (mp/get-nd m [0 0 0 0]))
          "4D indexing should throw IllegalArgumentException"))))

;; -----------------------------------------------------------------------------
;; Column-Major Indexing Correctness Tests
;; -----------------------------------------------------------------------------

(deftest column-major-indexing-correctness
  (testing "get-2d returns correct values for column-major storage"
    ;; Create a matrix and verify the logical indexing is correct
    ;; regardless of underlying column-major storage
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]
                                             [7 8 9]])]
      ;; First row
      (is (approx= 1.0 (mp/get-2d m 0 0)) "m[0,0] = 1")
      (is (approx= 2.0 (mp/get-2d m 0 1)) "m[0,1] = 2")
      (is (approx= 3.0 (mp/get-2d m 0 2)) "m[0,2] = 3")
      ;; Second row
      (is (approx= 4.0 (mp/get-2d m 1 0)) "m[1,0] = 4")
      (is (approx= 5.0 (mp/get-2d m 1 1)) "m[1,1] = 5")
      (is (approx= 6.0 (mp/get-2d m 1 2)) "m[1,2] = 6")
      ;; Third row
      (is (approx= 7.0 (mp/get-2d m 2 0)) "m[2,0] = 7")
      (is (approx= 8.0 (mp/get-2d m 2 1)) "m[2,1] = 8")
      (is (approx= 9.0 (mp/get-2d m 2 2)) "m[2,2] = 9")))

  (testing "Indexing matches seq output (row-major view)"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [rows (vec (seq m))]
        ;; Verify seq gives us rows in correct order
        (is (approx= 1.0 (first (first rows))))
        (is (approx= 2.0 (second (first rows))))
        (is (approx= 3.0 (first (second rows))))
        (is (approx= 4.0 (second (second rows))))
        ;; Verify get-2d matches
        (is (approx= (first (first rows)) (mp/get-2d m 0 0)))
        (is (approx= (second (first rows)) (mp/get-2d m 0 1)))
        (is (approx= (first (second rows)) (mp/get-2d m 1 0)))
        (is (approx= (second (second rows)) (mp/get-2d m 1 1)))))))

;; -----------------------------------------------------------------------------
;; PIndexedAccess Integration Tests
;; -----------------------------------------------------------------------------

(deftest pindexedaccess-integration
  (testing "All indexed access methods are consistent"
    ;; For a column vector, get-1d and get-nd with [i] should match
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (doseq [i (range 3)]
        (is (approx= (mp/get-1d v i) (mp/get-nd v [i]))
            (str "get-1d and get-nd should match for index " i))))

    ;; For a row vector, same consistency
    (with-open [v (base/->accelerate-matrix [[1 2 3]])]
      (doseq [i (range 3)]
        (is (approx= (mp/get-1d v i) (mp/get-nd v [i])))))

    ;; For a matrix, get-2d and get-nd with [i j] should match
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (doseq [i (range 2)
              j (range 2)]
        (is (approx= (mp/get-2d m i j) (mp/get-nd m [i j]))
            (str "get-2d and get-nd should match for (" i "," j ")"))))))

(deftest pindexedaccess-with-mget-consistency
  (testing "Protocol methods match base/mget"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (doseq [i (range 2)
              j (range 3)]
        (is (approx= (base/mget m i j) (mp/get-2d m i j))
            (str "get-2d should match mget for (" i "," j ")"))
        (is (approx= (base/mget m i j) (mp/get-nd m [i j]))
            (str "get-nd should match mget for (" i "," j ")"))))))

(deftest pindexedaccess-edge-cases
  (testing "Large matrix access at corners"
    (with-open [m (base/zeros 100 100)]
      ;; Set corner values using mset!
      (base/mset! m 0 0 1.0)
      (base/mset! m 0 99 2.0)
      (base/mset! m 99 0 3.0)
      (base/mset! m 99 99 4.0)
      ;; Verify using get-2d
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 2.0 (mp/get-2d m 0 99)))
      (is (approx= 3.0 (mp/get-2d m 99 0)))
      (is (approx= 4.0 (mp/get-2d m 99 99)))))

  (testing "Single element vector"
    (with-open [v (base/->accelerate-matrix [[42]])]
      ;; For 1x1, this is a scalar, but get-1d should still work for index 0
      ;; Actually, for 1x1 it's treated as 0D, but we can still access with get-2d
      (is (approx= 42.0 (mp/get-2d v 0 0)))
      (is (approx= 42.0 (mp/get-nd v []))))))

;; =============================================================================
;; PIndexedSetting Protocol Tests
;; =============================================================================

;; -----------------------------------------------------------------------------
;; set-1d Tests
;; -----------------------------------------------------------------------------

(deftest set-1d-returns-new-vector
  (testing "set-1d for column vector returns new vector, original unchanged"
    (with-open [original (base/->accelerate-matrix [[1] [2] [3] [4]])]
      (let [original-val (mp/get-1d original 1)]
        (with-open [modified (mp/set-1d original 1 99.0)]
          ;; Modified has new value
          (is (approx= 99.0 (mp/get-1d modified 1))
              "Modified vector should have new value at index 1")
          ;; Original unchanged
          (is (approx= original-val (mp/get-1d original 1))
              "Original vector should be unchanged")
          (is (approx= 2.0 (mp/get-1d original 1))
              "Original should still have value 2.0")
          ;; Other elements preserved
          (is (approx= 1.0 (mp/get-1d modified 0)))
          (is (approx= 3.0 (mp/get-1d modified 2)))
          (is (approx= 4.0 (mp/get-1d modified 3)))))))

  (testing "set-1d for row vector returns new vector, original unchanged"
    (with-open [original (base/->accelerate-matrix [[1 2 3 4]])]
      (with-open [modified (mp/set-1d original 2 55.0)]
        ;; Modified has new value
        (is (approx= 55.0 (mp/get-1d modified 2)))
        ;; Original unchanged
        (is (approx= 3.0 (mp/get-1d original 2)))
        ;; Other elements preserved
        (is (approx= 1.0 (mp/get-1d modified 0)))
        (is (approx= 2.0 (mp/get-1d modified 1)))
        (is (approx= 4.0 (mp/get-1d modified 3)))))))

(deftest set-1d-multiple-modifications
  (testing "Multiple set-1d operations are independent"
    (with-open [original (base/->accelerate-matrix [[1] [2] [3]])]
      (with-open [m1 (mp/set-1d original 0 10.0)
                  m2 (mp/set-1d original 1 20.0)
                  m3 (mp/set-1d original 2 30.0)]
        ;; Each modification is independent
        (is (approx= 10.0 (mp/get-1d m1 0)))
        (is (approx= 2.0 (mp/get-1d m1 1)))
        (is (approx= 3.0 (mp/get-1d m1 2)))

        (is (approx= 1.0 (mp/get-1d m2 0)))
        (is (approx= 20.0 (mp/get-1d m2 1)))
        (is (approx= 3.0 (mp/get-1d m2 2)))

        (is (approx= 1.0 (mp/get-1d m3 0)))
        (is (approx= 2.0 (mp/get-1d m3 1)))
        (is (approx= 30.0 (mp/get-1d m3 2)))

        ;; Original still unchanged
        (is (approx= 1.0 (mp/get-1d original 0)))
        (is (approx= 2.0 (mp/get-1d original 1)))
        (is (approx= 3.0 (mp/get-1d original 2)))))))

(deftest set-1d-out-of-bounds
  (testing "set-1d throws for negative index"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-1d v -1 99.0)))))

  (testing "set-1d throws for index >= size"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-1d v 3 99.0)))
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-1d v 10 99.0))))))

;; -----------------------------------------------------------------------------
;; set-2d Tests
;; -----------------------------------------------------------------------------

(deftest set-2d-returns-new-matrix
  (testing "set-2d for 2D matrix returns new matrix, original unchanged"
    (with-open [original (base/->accelerate-matrix [[1 2 3]
                                                    [4 5 6]])]
      (with-open [modified (mp/set-2d original 1 1 99.0)]
        ;; Modified has new value
        (is (approx= 99.0 (mp/get-2d modified 1 1))
            "Modified matrix should have new value at (1,1)")
        ;; Original unchanged
        (is (approx= 5.0 (mp/get-2d original 1 1))
            "Original matrix should still have 5.0 at (1,1)")
        ;; Other elements preserved in modified
        (is (approx= 1.0 (mp/get-2d modified 0 0)))
        (is (approx= 2.0 (mp/get-2d modified 0 1)))
        (is (approx= 3.0 (mp/get-2d modified 0 2)))
        (is (approx= 4.0 (mp/get-2d modified 1 0)))
        (is (approx= 6.0 (mp/get-2d modified 1 2))))))

  (testing "set-2d at corners"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [m00 (mp/set-2d original 0 0 10.0)
                  m01 (mp/set-2d original 0 1 20.0)
                  m10 (mp/set-2d original 1 0 30.0)
                  m11 (mp/set-2d original 1 1 40.0)]
        ;; Each corner modification is independent
        (is (approx= 10.0 (mp/get-2d m00 0 0)))
        (is (approx= 2.0 (mp/get-2d m00 0 1)))

        (is (approx= 1.0 (mp/get-2d m01 0 0)))
        (is (approx= 20.0 (mp/get-2d m01 0 1)))

        (is (approx= 1.0 (mp/get-2d m10 0 0)))
        (is (approx= 30.0 (mp/get-2d m10 1 0)))

        (is (approx= 1.0 (mp/get-2d m11 0 0)))
        (is (approx= 40.0 (mp/get-2d m11 1 1)))

        ;; Original unchanged
        (is (approx= 1.0 (mp/get-2d original 0 0)))
        (is (approx= 2.0 (mp/get-2d original 0 1)))
        (is (approx= 3.0 (mp/get-2d original 1 0)))
        (is (approx= 4.0 (mp/get-2d original 1 1)))))))

(deftest set-2d-for-vectors
  (testing "set-2d works for column vector"
    (with-open [original (base/->accelerate-matrix [[1] [2] [3]])]
      (with-open [modified (mp/set-2d original 1 0 99.0)]
        (is (approx= 99.0 (mp/get-2d modified 1 0)))
        (is (approx= 2.0 (mp/get-2d original 1 0))))))

  (testing "set-2d works for row vector"
    (with-open [original (base/->accelerate-matrix [[1 2 3]])]
      (with-open [modified (mp/set-2d original 0 1 99.0)]
        (is (approx= 99.0 (mp/get-2d modified 0 1)))
        (is (approx= 2.0 (mp/get-2d original 0 1)))))))

(deftest set-2d-out-of-bounds
  (testing "set-2d throws for negative row"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d m -1 0 99.0)))))

  (testing "set-2d throws for negative column"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d m 0 -1 99.0)))))

  (testing "set-2d throws for row >= rows"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d m 2 0 99.0)))))

  (testing "set-2d throws for col >= cols"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d m 0 2 99.0))))))

;; -----------------------------------------------------------------------------
;; set-nd Tests
;; -----------------------------------------------------------------------------

(deftest set-nd-with-empty-indexes
  (testing "set-nd with [] for scalar (1x1)"
    (with-open [original (base/->accelerate-matrix [[42]])]
      (with-open [modified (mp/set-nd original [] 99.0)]
        (is (approx= 99.0 (mp/get-nd modified []))
            "Modified should have new scalar value")
        (is (approx= 42.0 (mp/get-nd original []))
            "Original should be unchanged")))))

(deftest set-nd-with-single-index
  (testing "set-nd with [i] for column vector"
    (with-open [original (base/->accelerate-matrix [[1] [2] [3]])]
      (with-open [modified (mp/set-nd original [1] 99.0)]
        (is (approx= 99.0 (mp/get-nd modified [1])))
        (is (approx= 2.0 (mp/get-nd original [1]))))))

  (testing "set-nd with [i] for row vector"
    (with-open [original (base/->accelerate-matrix [[10 20 30]])]
      (with-open [modified (mp/set-nd original [1] 99.0)]
        (is (approx= 99.0 (mp/get-nd modified [1])))
        (is (approx= 20.0 (mp/get-nd original [1])))))))

(deftest set-nd-with-two-indexes
  (testing "set-nd with [i j] for matrix"
    (with-open [original (base/->accelerate-matrix [[1 2 3]
                                                    [4 5 6]])]
      (with-open [modified (mp/set-nd original [1 2] 99.0)]
        (is (approx= 99.0 (mp/get-nd modified [1 2])))
        (is (approx= 6.0 (mp/get-nd original [1 2])))
        ;; Other elements preserved
        (is (approx= 1.0 (mp/get-nd modified [0 0])))
        (is (approx= 5.0 (mp/get-nd modified [1 1])))))))

(deftest set-nd-with-list-indexes
  (testing "set-nd works with list as index collection"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [modified (mp/set-nd original '(1 1) 99.0)]
        (is (approx= 99.0 (mp/get-nd modified '(1 1))))
        (is (approx= 4.0 (mp/get-nd original '(1 1))))))))

(deftest set-nd-unsupported-dimensions
  (testing "set-nd throws for 3+ index dimensions"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IllegalArgumentException
                   (mp/set-nd m [0 0 0] 99.0))
          "3D indexing should throw IllegalArgumentException")
      (is (thrown? IllegalArgumentException
                   (mp/set-nd m [0 0 0 0] 99.0))
          "4D indexing should throw IllegalArgumentException"))))

;; -----------------------------------------------------------------------------
;; is-mutable? Tests
;; -----------------------------------------------------------------------------

(deftest is-mutable-returns-true
  (testing "is-mutable? returns true for matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (true? (mp/is-mutable? m))
          "AccelerateMatrix should be mutable")))

  (testing "is-mutable? returns true for column vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (true? (mp/is-mutable? v)))))

  (testing "is-mutable? returns true for row vector"
    (with-open [v (base/->accelerate-matrix [[1 2 3]])]
      (is (true? (mp/is-mutable? v)))))

  (testing "is-mutable? returns true for scalar (1x1)"
    (with-open [s (base/->accelerate-matrix [[42]])]
      (is (true? (mp/is-mutable? s)))))

  (testing "is-mutable? returns true for zeros matrix"
    (with-open [m (base/zeros 5 5)]
      (is (true? (mp/is-mutable? m))))))

;; -----------------------------------------------------------------------------
;; PIndexedSetting Integration Tests
;; -----------------------------------------------------------------------------

(deftest pindexedsetting-integration
  (testing "All set methods preserve matrix shape"
    (with-open [original (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (with-open [m1 (mp/set-2d original 0 0 99.0)]
        (is (= (:shape original) (:shape m1))
            "Shape should be preserved after set-2d"))))

  (testing "Chained set operations work correctly"
    (with-open [original (base/->accelerate-matrix [[1] [2] [3]])]
      (with-open [step1 (mp/set-1d original 0 10.0)]
        (with-open [step2 (mp/set-1d step1 1 20.0)]
          (with-open [step3 (mp/set-1d step2 2 30.0)]
            ;; Final result has all changes
            (is (approx= 10.0 (mp/get-1d step3 0)))
            (is (approx= 20.0 (mp/get-1d step3 1)))
            (is (approx= 30.0 (mp/get-1d step3 2)))
            ;; Original still unchanged
            (is (approx= 1.0 (mp/get-1d original 0)))
            (is (approx= 2.0 (mp/get-1d original 1)))
            (is (approx= 3.0 (mp/get-1d original 2)))))))))

(deftest pindexedsetting-consistency-with-get
  (testing "set-1d and get-1d are consistent"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3] [4] [5]])]
      (doseq [i (range 5)]
        (with-open [modified (mp/set-1d v i (* i 10.0))]
          (is (approx= (* i 10.0) (mp/get-1d modified i))
              (str "set-1d/get-1d should be consistent at index " i))))))

  (testing "set-2d and get-2d are consistent"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4] [5 6]])]
      (doseq [i (range 3)
              j (range 2)]
        (with-open [modified (mp/set-2d m i j (* (+ (* i 10) j) 1.0))]
          (is (approx= (* (+ (* i 10) j) 1.0) (mp/get-2d modified i j))
              (str "set-2d/get-2d should be consistent at (" i "," j ")")))))))

(deftest original-values-preserved-after-set
  (testing "Verify original values remain intact after multiple set operations"
    (with-open [original (base/->accelerate-matrix [[1 2 3]
                                                    [4 5 6]
                                                    [7 8 9]])]
      ;; Store original values
      (let [original-values (for [i (range 3) j (range 3)]
                              [i j (mp/get-2d original i j)])]
        ;; Perform many set operations
        (doseq [i (range 3)
                j (range 3)]
          (with-open [_modified (mp/set-2d original i j 999.0)]
            ;; Check that original is still unchanged
            (doseq [[oi oj ov] original-values]
              (is (approx= ov (mp/get-2d original oi oj))
                  (str "Original value at (" oi "," oj ") should be " ov)))))))))

;; =============================================================================
;; PIndexedSettingMutable Protocol Tests
;; =============================================================================

;; -----------------------------------------------------------------------------
;; set-1d! Tests
;; -----------------------------------------------------------------------------

(deftest set-1d!-modifies-column-vector-in-place
  (testing "set-1d! modifies column vector in place"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3] [4]])]
      ;; Modify in place
      (mp/set-1d! v 1 99.0)
      ;; Verify mutation is visible immediately
      (is (approx= 99.0 (mp/get-1d v 1))
          "Modified value should be visible immediately")
      ;; Other elements unchanged
      (is (approx= 1.0 (mp/get-1d v 0)))
      (is (approx= 3.0 (mp/get-1d v 2)))
      (is (approx= 4.0 (mp/get-1d v 3)))))

  (testing "set-1d! modifies all positions in column vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (mp/set-1d! v 0 10.0)
      (mp/set-1d! v 1 20.0)
      (mp/set-1d! v 2 30.0)
      ;; All mutations visible
      (is (approx= 10.0 (mp/get-1d v 0)))
      (is (approx= 20.0 (mp/get-1d v 1)))
      (is (approx= 30.0 (mp/get-1d v 2))))))

(deftest set-1d!-modifies-row-vector-in-place
  (testing "set-1d! modifies row vector in place"
    (with-open [v (base/->accelerate-matrix [[1 2 3 4]])]
      ;; Modify in place
      (mp/set-1d! v 2 55.0)
      ;; Verify mutation is visible immediately
      (is (approx= 55.0 (mp/get-1d v 2))
          "Modified value should be visible immediately")
      ;; Other elements unchanged
      (is (approx= 1.0 (mp/get-1d v 0)))
      (is (approx= 2.0 (mp/get-1d v 1)))
      (is (approx= 4.0 (mp/get-1d v 3))))))

(deftest set-1d!-returns-same-instance
  (testing "set-1d! returns the same matrix instance for chaining"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (let [returned (mp/set-1d! v 0 99.0)]
        (is (identical? v returned)
            "set-1d! should return the same matrix instance"))))

  (testing "set-1d! can be chained"
    (with-open [v (base/->accelerate-matrix [[0] [0] [0]])]
      (-> v
          (mp/set-1d! 0 1.0)
          (mp/set-1d! 1 2.0)
          (mp/set-1d! 2 3.0))
      (is (approx= 1.0 (mp/get-1d v 0)))
      (is (approx= 2.0 (mp/get-1d v 1)))
      (is (approx= 3.0 (mp/get-1d v 2))))))

(deftest set-1d!-out-of-bounds
  (testing "set-1d! throws for negative index"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-1d! v -1 99.0)))))

  (testing "set-1d! throws for index >= size"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-1d! v 3 99.0)))
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-1d! v 10 99.0))))))

;; -----------------------------------------------------------------------------
;; set-2d! Tests
;; -----------------------------------------------------------------------------

(deftest set-2d!-modifies-matrix-in-place
  (testing "set-2d! modifies 2D matrix in place"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      ;; Modify in place
      (mp/set-2d! m 1 1 99.0)
      ;; Verify mutation is visible immediately
      (is (approx= 99.0 (mp/get-2d m 1 1))
          "Modified value should be visible immediately")
      ;; Other elements unchanged
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 2.0 (mp/get-2d m 0 1)))
      (is (approx= 3.0 (mp/get-2d m 0 2)))
      (is (approx= 4.0 (mp/get-2d m 1 0)))
      (is (approx= 6.0 (mp/get-2d m 1 2)))))

  (testing "set-2d! modifies all positions in matrix"
    (with-open [m (base/->accelerate-matrix [[0 0] [0 0]])]
      (mp/set-2d! m 0 0 1.0)
      (mp/set-2d! m 0 1 2.0)
      (mp/set-2d! m 1 0 3.0)
      (mp/set-2d! m 1 1 4.0)
      ;; All mutations visible
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 2.0 (mp/get-2d m 0 1)))
      (is (approx= 3.0 (mp/get-2d m 1 0)))
      (is (approx= 4.0 (mp/get-2d m 1 1))))))

(deftest set-2d!-returns-same-instance
  (testing "set-2d! returns the same matrix instance for chaining"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [returned (mp/set-2d! m 0 0 99.0)]
        (is (identical? m returned)
            "set-2d! should return the same matrix instance"))))

  (testing "set-2d! can be chained"
    (with-open [m (base/zeros 2 2)]
      (-> m
          (mp/set-2d! 0 0 1.0)
          (mp/set-2d! 0 1 2.0)
          (mp/set-2d! 1 0 3.0)
          (mp/set-2d! 1 1 4.0))
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 2.0 (mp/get-2d m 0 1)))
      (is (approx= 3.0 (mp/get-2d m 1 0)))
      (is (approx= 4.0 (mp/get-2d m 1 1))))))

(deftest set-2d!-for-vectors
  (testing "set-2d! works for column vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (mp/set-2d! v 1 0 99.0)
      (is (approx= 99.0 (mp/get-2d v 1 0)))))

  (testing "set-2d! works for row vector"
    (with-open [v (base/->accelerate-matrix [[1 2 3]])]
      (mp/set-2d! v 0 1 99.0)
      (is (approx= 99.0 (mp/get-2d v 0 1))))))

(deftest set-2d!-out-of-bounds
  (testing "set-2d! throws for negative row"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d! m -1 0 99.0)))))

  (testing "set-2d! throws for negative column"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d! m 0 -1 99.0)))))

  (testing "set-2d! throws for row >= rows"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d! m 2 0 99.0)))))

  (testing "set-2d! throws for col >= cols"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IndexOutOfBoundsException
                   (mp/set-2d! m 0 2 99.0))))))

;; -----------------------------------------------------------------------------
;; set-nd! Tests
;; -----------------------------------------------------------------------------

(deftest set-nd!-with-empty-indexes
  (testing "set-nd! with [] for scalar (1x1)"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (mp/set-nd! m [] 99.0)
      (is (approx= 99.0 (mp/get-nd m []))
          "Modified scalar should have new value"))))

(deftest set-nd!-with-single-index
  (testing "set-nd! with [i] for column vector"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (mp/set-nd! v [1] 99.0)
      (is (approx= 99.0 (mp/get-nd v [1])))
      (is (approx= 1.0 (mp/get-nd v [0])))
      (is (approx= 3.0 (mp/get-nd v [2])))))

  (testing "set-nd! with [i] for row vector"
    (with-open [v (base/->accelerate-matrix [[10 20 30]])]
      (mp/set-nd! v [1] 99.0)
      (is (approx= 99.0 (mp/get-nd v [1])))
      (is (approx= 10.0 (mp/get-nd v [0])))
      (is (approx= 30.0 (mp/get-nd v [2]))))))

(deftest set-nd!-with-two-indexes
  (testing "set-nd! with [i j] for matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (mp/set-nd! m [1 2] 99.0)
      (is (approx= 99.0 (mp/get-nd m [1 2])))
      ;; Other elements unchanged
      (is (approx= 1.0 (mp/get-nd m [0 0])))
      (is (approx= 5.0 (mp/get-nd m [1 1]))))))

(deftest set-nd!-returns-same-instance
  (testing "set-nd! returns the same matrix instance for chaining"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [returned (mp/set-nd! m [0 0] 99.0)]
        (is (identical? m returned)
            "set-nd! should return the same matrix instance"))))

  (testing "set-nd! can be chained"
    (with-open [m (base/zeros 2 2)]
      (-> m
          (mp/set-nd! [0 0] 1.0)
          (mp/set-nd! [0 1] 2.0)
          (mp/set-nd! [1 0] 3.0)
          (mp/set-nd! [1 1] 4.0))
      (is (approx= 1.0 (mp/get-nd m [0 0])))
      (is (approx= 2.0 (mp/get-nd m [0 1])))
      (is (approx= 3.0 (mp/get-nd m [1 0])))
      (is (approx= 4.0 (mp/get-nd m [1 1]))))))

(deftest set-nd!-with-list-indexes
  (testing "set-nd! works with list as index collection"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (mp/set-nd! m '(1 1) 99.0)
      (is (approx= 99.0 (mp/get-nd m '(1 1)))))))

(deftest set-nd!-unsupported-dimensions
  (testing "set-nd! throws for 3+ index dimensions"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (thrown? IllegalArgumentException
                   (mp/set-nd! m [0 0 0] 99.0))
          "3D indexing should throw IllegalArgumentException")
      (is (thrown? IllegalArgumentException
                   (mp/set-nd! m [0 0 0 0] 99.0))
          "4D indexing should throw IllegalArgumentException"))))

;; -----------------------------------------------------------------------------
;; Mutation Visibility Tests
;; -----------------------------------------------------------------------------

(deftest mutation-visible-immediately
  (testing "Mutations are visible immediately after set-1d!"
    (with-open [v (base/->accelerate-matrix [[1] [2] [3]])]
      (is (approx= 2.0 (mp/get-1d v 1)) "Before mutation")
      (mp/set-1d! v 1 99.0)
      (is (approx= 99.0 (mp/get-1d v 1)) "After mutation")))

  (testing "Mutations are visible immediately after set-2d!"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (approx= 4.0 (mp/get-2d m 1 1)) "Before mutation")
      (mp/set-2d! m 1 1 99.0)
      (is (approx= 99.0 (mp/get-2d m 1 1)) "After mutation")))

  (testing "Mutations are visible immediately after set-nd!"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (approx= 3.0 (mp/get-nd m [1 0])) "Before mutation")
      (mp/set-nd! m [1 0] 99.0)
      (is (approx= 99.0 (mp/get-nd m [1 0])) "After mutation"))))

(deftest multiple-mutations-accumulate
  (testing "Multiple mutations to same element accumulate"
    (with-open [m (base/->accelerate-matrix [[0]])]
      (mp/set-2d! m 0 0 1.0)
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (mp/set-2d! m 0 0 2.0)
      (is (approx= 2.0 (mp/get-2d m 0 0)))
      (mp/set-2d! m 0 0 3.0)
      (is (approx= 3.0 (mp/get-2d m 0 0)))))

  (testing "Multiple mutations to different elements work correctly"
    (with-open [m (base/zeros 3 3)]
      (doseq [i (range 3)
              j (range 3)]
        (mp/set-2d! m i j (double (+ (* i 10) j))))
      ;; Verify all values
      (doseq [i (range 3)
              j (range 3)]
        (is (approx= (double (+ (* i 10) j)) (mp/get-2d m i j))
            (str "Value at (" i "," j ") should be " (+ (* i 10) j)))))))

;; -----------------------------------------------------------------------------
;; PIndexedSettingMutable Integration Tests
;; -----------------------------------------------------------------------------

(deftest pindexedsettingmutable-integration
  (testing "All mutable set methods preserve matrix shape"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (let [original-shape (:shape m)]
        (mp/set-2d! m 0 0 99.0)
        (is (= original-shape (:shape m))
            "Shape should be preserved after set-2d!"))))

  (testing "Mutable and immutable operations can be mixed"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; Mutable operation
      (mp/set-2d! original 0 0 10.0)
      (is (approx= 10.0 (mp/get-2d original 0 0)))

      ;; Immutable operation (creates copy)
      (with-open [modified (mp/set-2d original 1 1 99.0)]
        ;; Original has mutable change but not immutable one
        (is (approx= 10.0 (mp/get-2d original 0 0)))
        (is (approx= 4.0 (mp/get-2d original 1 1)))

        ;; Modified has both
        (is (approx= 10.0 (mp/get-2d modified 0 0)))
        (is (approx= 99.0 (mp/get-2d modified 1 1)))))))

(deftest mutable-vs-immutable-behavior
  (testing "set-2d! mutates in place, set-2d creates new matrix"
    (with-open [m1 (base/->accelerate-matrix [[1 2] [3 4]])
                m2 (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; Mutable operation
      (let [returned (mp/set-2d! m1 0 0 99.0)]
        (is (identical? m1 returned) "set-2d! returns same instance")
        (is (approx= 99.0 (mp/get-2d m1 0 0)) "Original is mutated"))

      ;; Immutable operation
      (with-open [m2-new (mp/set-2d m2 0 0 99.0)]
        (is (not (identical? m2 m2-new)) "set-2d returns new instance")
        (is (approx= 1.0 (mp/get-2d m2 0 0)) "Original unchanged")
        (is (approx= 99.0 (mp/get-2d m2-new 0 0)) "New has change")))))

;; =============================================================================
;; PMatrixCloning Protocol Tests
;; =============================================================================

;; -----------------------------------------------------------------------------
;; clone Tests
;; -----------------------------------------------------------------------------

(deftest clone-creates-independent-copy
  (testing "clone creates an independent copy of a matrix"
    (with-open [original (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (with-open [cloned (mp/clone original)]
        ;; Verify clone is not the same instance
        (is (not (identical? original cloned))
            "Clone should be a different instance")
        ;; Verify all values match
        (doseq [i (range 2)
                j (range 3)]
          (is (approx= (mp/get-2d original i j) (mp/get-2d cloned i j))
              (str "Value at (" i "," j ") should match"))))))

  (testing "clone of vector creates independent copy"
    (with-open [original (base/->accelerate-matrix [[1] [2] [3] [4] [5]])]
      (with-open [cloned (mp/clone original)]
        (is (not (identical? original cloned)))
        (doseq [i (range 5)]
          (is (approx= (mp/get-1d original i) (mp/get-1d cloned i))))))))

(deftest clone-modifications-independent
  (testing "Modifications to clone do NOT affect original"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [cloned (mp/clone original)]
        ;; Modify the clone
        (mp/set-2d! cloned 0 0 99.0)
        (mp/set-2d! cloned 1 1 88.0)

        ;; Clone has new values
        (is (approx= 99.0 (mp/get-2d cloned 0 0))
            "Clone should have modified value")
        (is (approx= 88.0 (mp/get-2d cloned 1 1))
            "Clone should have modified value")

        ;; Original is unchanged
        (is (approx= 1.0 (mp/get-2d original 0 0))
            "Original should be unchanged at (0,0)")
        (is (approx= 4.0 (mp/get-2d original 1 1))
            "Original should be unchanged at (1,1)"))))

  (testing "Modifications to original do NOT affect clone"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [cloned (mp/clone original)]
        ;; Modify the original
        (mp/set-2d! original 0 0 99.0)
        (mp/set-2d! original 1 1 88.0)

        ;; Original has new values
        (is (approx= 99.0 (mp/get-2d original 0 0)))
        (is (approx= 88.0 (mp/get-2d original 1 1)))

        ;; Clone is unchanged
        (is (approx= 1.0 (mp/get-2d cloned 0 0))
            "Clone should be unchanged at (0,0)")
        (is (approx= 4.0 (mp/get-2d cloned 1 1))
            "Clone should be unchanged at (1,1)")))))

(deftest clone-has-separate-memory-arena
  (testing "Clone has its own memory arena (separate lifecycle)"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [cloned (mp/clone original)]
        ;; Verify clone has its own arena
        (is (some? (:arena cloned))
            "Clone should have its own arena")
        ;; Verify arenas are different
        (is (not (identical? (:arena original) (:arena cloned)))
            "Clone should have a different arena than original")
        ;; Clean up clone
        (.close cloned))))

  (testing "Clone remains valid after original is closed"
    (let [cloned (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
                   (mp/clone original))]
      ;; Original is now closed, but clone should still work
      (try
        (is (approx= 1.0 (mp/get-2d cloned 0 0))
            "Clone should remain valid after original is closed")
        (is (approx= 4.0 (mp/get-2d cloned 1 1))
            "Clone should remain valid after original is closed")
        (finally
          (.close cloned))))))

(deftest clone-works-for-vectors
  (testing "clone works for column vector"
    (with-open [original (base/->accelerate-matrix [[10] [20] [30]])]
      (with-open [cloned (mp/clone original)]
        ;; Same shape
        (is (= (:shape original) (:shape cloned))
            "Clone should have same shape")
        ;; Same values
        (is (approx= 10.0 (mp/get-1d cloned 0)))
        (is (approx= 20.0 (mp/get-1d cloned 1)))
        (is (approx= 30.0 (mp/get-1d cloned 2)))
        ;; Independent
        (mp/set-1d! cloned 1 99.0)
        (is (approx= 99.0 (mp/get-1d cloned 1)))
        (is (approx= 20.0 (mp/get-1d original 1))))))

  (testing "clone works for row vector"
    (with-open [original (base/->accelerate-matrix [[10 20 30]])]
      (with-open [cloned (mp/clone original)]
        ;; Same shape
        (is (= (:shape original) (:shape cloned)))
        ;; Same values
        (is (approx= 10.0 (mp/get-1d cloned 0)))
        (is (approx= 20.0 (mp/get-1d cloned 1)))
        (is (approx= 30.0 (mp/get-1d cloned 2)))
        ;; Independent
        (mp/set-1d! cloned 2 99.0)
        (is (approx= 99.0 (mp/get-1d cloned 2)))
        (is (approx= 30.0 (mp/get-1d original 2)))))))

(deftest clone-preserves-all-values
  (testing "clone preserves all values for 2D matrix"
    (with-open [original (base/->accelerate-matrix [[1.1 2.2 3.3]
                                                    [4.4 5.5 6.6]
                                                    [7.7 8.8 9.9]])]
      (with-open [cloned (mp/clone original)]
        (doseq [i (range 3)
                j (range 3)]
          (is (approx= (mp/get-2d original i j) (mp/get-2d cloned i j))
              (str "Value at (" i "," j ") should be preserved"))))))

  (testing "clone preserves all values for large matrix"
    (with-open [original (base/zeros 50 50)]
      ;; Set some non-zero values
      (mp/set-2d! original 0 0 1.0)
      (mp/set-2d! original 25 25 100.0)
      (mp/set-2d! original 49 49 999.0)

      (with-open [cloned (mp/clone original)]
        ;; Check specific values
        (is (approx= 1.0 (mp/get-2d cloned 0 0)))
        (is (approx= 100.0 (mp/get-2d cloned 25 25)))
        (is (approx= 999.0 (mp/get-2d cloned 49 49)))
        ;; Check zeros are preserved
        (is (approx= 0.0 (mp/get-2d cloned 10 10)))
        (is (approx= 0.0 (mp/get-2d cloned 30 40)))))))

(deftest clone-preserves-shape-and-properties
  (testing "clone preserves shape"
    (with-open [original (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8]])]
      (with-open [cloned (mp/clone original)]
        (is (= (:shape original) (:shape cloned))
            "Shape should be preserved")
        (is (= (:rows original) (:rows cloned))
            "Rows should be preserved")
        (is (= (:cols original) (:cols cloned))
            "Cols should be preserved"))))

  (testing "clone preserves stride"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [cloned (mp/clone original)]
        (is (= (:stride original) (:stride cloned))
            "Stride should be preserved"))))

  (testing "clone preserves column-major? flag"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [cloned (mp/clone original)]
        (is (= (:column-major? original) (:column-major? cloned))
            "column-major? flag should be preserved"))))

  (testing "clone preserves size"
    (with-open [original (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (with-open [cloned (mp/clone original)]
        (is (= (:size original) (:size cloned))
            "Size should be preserved")))))

(deftest clone-for-scalar
  (testing "clone works for 1x1 matrix (scalar)"
    (with-open [original (base/->accelerate-matrix [[42.5]])]
      (with-open [cloned (mp/clone original)]
        (is (= (:shape original) (:shape cloned)))
        (is (approx= 42.5 (mp/get-2d cloned 0 0)))
        ;; Modify clone, original unchanged
        (mp/set-2d! cloned 0 0 99.0)
        (is (approx= 99.0 (mp/get-2d cloned 0 0)))
        (is (approx= 42.5 (mp/get-2d original 0 0)))))))

(deftest clone-integration-with-other-protocols
  (testing "clone works with PDimensionInfo"
    (with-open [original (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (with-open [cloned (mp/clone original)]
        (is (= (mp/dimensionality original) (mp/dimensionality cloned)))
        (is (= (mp/get-shape original) (mp/get-shape cloned)))
        (is (= (mp/is-vector? original) (mp/is-vector? cloned)))
        (is (= (mp/is-scalar? original) (mp/is-scalar? cloned))))))

  (testing "clone produces AccelerateMatrix"
    (with-open [original (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [cloned (mp/clone original)]
        (is (instance? AccelerateMatrix cloned)
            "Clone should be an AccelerateMatrix"))))

  (testing "clone can be cloned (multiple generations)"
    (with-open [gen1 (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [gen2 (mp/clone gen1)]
        (with-open [gen3 (mp/clone gen2)]
          ;; All should have same values
          (is (approx= 1.0 (mp/get-2d gen1 0 0)))
          (is (approx= 1.0 (mp/get-2d gen2 0 0)))
          (is (approx= 1.0 (mp/get-2d gen3 0 0)))
          ;; All are independent
          (mp/set-2d! gen1 0 0 10.0)
          (mp/set-2d! gen2 0 0 20.0)
          (mp/set-2d! gen3 0 0 30.0)
          (is (approx= 10.0 (mp/get-2d gen1 0 0)))
          (is (approx= 20.0 (mp/get-2d gen2 0 0)))
          (is (approx= 30.0 (mp/get-2d gen3 0 0))))))))

;; =============================================================================
;; PTypeInfo Protocol Tests
;; =============================================================================

(deftest element-type-returns-double-type
  (testing "element-type returns Double/TYPE for 2D matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (= Double/TYPE (mp/element-type m))
          "Should return Double/TYPE for matrix")))

  (testing "element-type returns Double/TYPE for zeros matrix"
    (with-open [m (base/zeros 3 3)]
      (is (= Double/TYPE (mp/element-type m))
          "Should return Double/TYPE for zeros matrix"))))

(deftest element-type-consistent-across-sizes
  (testing "element-type is consistent for 1x1 matrix (scalar)"
    (with-open [m (base/->accelerate-matrix [[42.5]])]
      (is (= Double/TYPE (mp/element-type m))
          "Should return Double/TYPE for 1x1 scalar matrix")))

  (testing "element-type is consistent for column vector"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3]])]
      (is (= Double/TYPE (mp/element-type m))
          "Should return Double/TYPE for column vector")))

  (testing "element-type is consistent for row vector"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5]])]
      (is (= Double/TYPE (mp/element-type m))
          "Should return Double/TYPE for row vector")))

  (testing "element-type is consistent for large matrix"
    (with-open [m (base/zeros 100 100)]
      (is (= Double/TYPE (mp/element-type m))
          "Should return Double/TYPE for 100x100 matrix")))

  (testing "element-type is consistent across various sizes"
    (doseq [[rows cols] [[1 1] [1 5] [5 1] [2 3] [10 20] [50 50]]]
      (with-open [m (base/zeros rows cols)]
        (is (= Double/TYPE (mp/element-type m))
            (str "Should return Double/TYPE for " rows "x" cols " matrix"))))))

;; =============================================================================
;; PConversion Protocol Tests
;; =============================================================================

(deftest convert-to-nested-vectors-2d-matrix
  (testing "conversion produces correct nested structure for 2D matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (= [[1.0 2.0] [3.0 4.0]] result)
            "Should produce nested vectors for 2D matrix"))))

  (testing "conversion produces correct nested structure for larger matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (= [[1.0 2.0 3.0] [4.0 5.0 6.0] [7.0 8.0 9.0]] result)
            "Should produce nested vectors for 3x3 matrix"))))

  (testing "conversion works for non-square matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4] [5 6 7 8]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (= [[1.0 2.0 3.0 4.0] [5.0 6.0 7.0 8.0]] result)
            "Should produce nested vectors for 2x4 matrix")))))

(deftest convert-to-nested-vectors-1d-vector
  (testing "conversion works for column vector (returns flat vector)"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (= [1.0 2.0 3.0] result)
            "Column vector should produce flat vector")
        (is (vector? result)
            "Result should be a vector")
        (is (not (sequential? (first result)))
            "First element should not be a sequence"))))

  (testing "conversion works for row vector (returns flat vector)"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (= [1.0 2.0 3.0 4.0 5.0] result)
            "Row vector should produce flat vector")
        (is (vector? result)
            "Result should be a vector")))))

(deftest convert-to-nested-vectors-0d-scalar
  (testing "conversion works for scalar (returns value)"
    (with-open [m (base/->accelerate-matrix [[42.5]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (approx= 42.5 result)
            "Scalar should return the value itself")
        (is (number? result)
            "Result should be a number, not a vector"))))

  (testing "conversion works for zero scalar"
    (with-open [m (base/->accelerate-matrix [[0.0]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (approx= 0.0 result)
            "Zero scalar should return 0.0")
        (is (number? result)
            "Result should be a number"))))

  (testing "conversion works for negative scalar"
    (with-open [m (base/->accelerate-matrix [[-99.5]])]
      (let [result (mp/convert-to-nested-vectors m)]
        (is (approx= -99.5 result)
            "Negative scalar should return the value")
        (is (number? result)
            "Result should be a number")))))

(deftest convert-to-nested-vectors-round-trip
  (testing "round-trip: construct -> convert -> construct gives same values"
    (let [original-data [[1 2 3] [4 5 6]]]
      (with-open [m1 (base/->accelerate-matrix original-data)]
        (let [converted (mp/convert-to-nested-vectors m1)]
          (with-open [m2 (base/->accelerate-matrix converted)]
            (is (= (:shape m1) (:shape m2))
                "Shapes should match after round-trip")
            (dotimes [i 2]
              (dotimes [j 3]
                (is (approx= (base/mget m1 i j) (base/mget m2 i j))
                    (str "Value at [" i "," j "] should match after round-trip")))))))))

  (testing "round-trip with vector"
    (let [original-data [[1] [2] [3] [4]]]
      (with-open [m1 (base/->accelerate-matrix original-data)]
        (let [converted (mp/convert-to-nested-vectors m1)]
          ;; For vectors, we need to convert back to column vector format
          (with-open [m2 (mp/construct-matrix m1 converted)]
            (is (= (mp/dimensionality m1) (mp/dimensionality m2))
                "Dimensionality should match after round-trip")
            ;; Both should have 4 elements
            (is (== 4 (count converted))
                "Converted vector should have 4 elements"))))))

  (testing "round-trip with scalar"
    (with-open [m1 (base/->accelerate-matrix [[3.14159]])]
      (let [converted (mp/convert-to-nested-vectors m1)]
        ;; Scalar value reconstructed as scalar matrix
        (with-open [m2 (mp/construct-matrix m1 converted)]
          (is (approx= (base/mget m1 0 0) (base/mget m2 0 0))
              "Scalar value should match after round-trip"))))))
