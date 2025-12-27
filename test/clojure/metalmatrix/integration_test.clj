(ns metalmatrix.integration-test
  "Integration tests for the :accelerate core.matrix implementation.

   These tests verify that the metalmatrix implementation works correctly
   when used through the core.matrix public API, including:

   - Implementation registration and discovery
   - Basic matrix operations via set-current-implementation
   - core.matrix API functions (matrix, shape, mget, mset, etc.)
   - Interop with vectorz-clj (coercion between implementations)"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            ;; Load the metalmatrix.core namespace to register the implementation
            [metalmatrix.core]
            ;; core.matrix API
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [clojure.core.matrix.implementations :as imp])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrix-approx=
  "Check if two nested vectors (matrices) are approximately equal."
  ([a b] (matrix-approx= a b 1e-10))
  ([a b epsilon]
   (cond
     ;; Both numbers
     (and (number? a) (number? b))
     (approx= a b epsilon)

     ;; Both sequences
     (and (sequential? a) (sequential? b))
     (and (= (count a) (count b))
          (every? true? (map #(matrix-approx= %1 %2 epsilon) a b)))

     ;; Mismatch
     :else false)))

;; =============================================================================
;; Fixture: Save and restore implementation
;; =============================================================================

(def ^:dynamic *original-impl* nil)

(defn with-accelerate-impl [f]
  ;; Save current implementation, set to :accelerate, run tests, restore
  (binding [*original-impl* (m/current-implementation)]
    (m/set-current-implementation :accelerate)
    (try
      (f)
      (finally
        (when *original-impl*
          (m/set-current-implementation *original-impl*))))))

(use-fixtures :each with-accelerate-impl)

;; =============================================================================
;; Implementation Registration Tests
;; =============================================================================

(deftest implementation-registration-test
  (testing "Implementation is registered under :accelerate"
    (is (some? (imp/get-canonical-object :accelerate))
        ":accelerate implementation should be registered"))

  (testing "Can get implementation key"
    (let [m (m/matrix [[1 2] [3 4]])]
      (is (= :accelerate (mp/implementation-key m))
          "Implementation key should be :accelerate")))

  (testing "set-current-implementation works"
    (m/set-current-implementation :accelerate)
    (is (= :accelerate (m/current-implementation))
        "Current implementation should be :accelerate")))

;; =============================================================================
;; Basic Usage with set-current-implementation
;; =============================================================================

(deftest basic-usage-test
  (testing "Create matrix and check shape"
    (let [mat (m/matrix [[1 2] [3 4]])]
      (is (instance? AccelerateMatrix mat)
          "Matrix should be an AccelerateMatrix instance")
      (is (= [2 2] (m/shape mat))
          "Shape should be [2 2]")))

  (testing "Element access with mget"
    (let [mat (m/matrix [[1 2] [3 4]])]
      (is (== 1.0 (m/mget mat 0 0))
          "Element at (0,0) should be 1")
      (is (== 2.0 (m/mget mat 0 1))
          "Element at (0,1) should be 2")
      (is (== 3.0 (m/mget mat 1 0))
          "Element at (1,0) should be 3")
      (is (== 4.0 (m/mget mat 1 1))
          "Element at (1,1) should be 4")))

  (testing "Element setting with mset (immutable)"
    (let [mat (m/matrix [[1 2] [3 4]])
          mat2 (m/mset mat 0 0 99.0)]
      (is (instance? AccelerateMatrix mat2)
          "Result should be an AccelerateMatrix")
      (is (== 99.0 (m/mget mat2 0 0))
          "New matrix should have updated value")
      (is (== 1.0 (m/mget mat 0 0))
          "Original matrix should be unchanged")))

  (testing "Element setting with mset! (mutable)"
    (let [mat (m/matrix [[1 2] [3 4]])]
      (m/mset! mat 0 0 99.0)
      (is (== 99.0 (m/mget mat 0 0))
          "Matrix should be mutated in place"))))

;; =============================================================================
;; core.matrix API Functions
;; =============================================================================

(deftest core-matrix-api-test
  (testing "row-count and column-count"
    (let [mat (m/matrix [[1 2 3] [4 5 6]])]
      (is (= 2 (m/row-count mat))
          "Should have 2 rows")
      (is (= 3 (m/column-count mat))
          "Should have 3 columns")))

  (testing "ecount (element count)"
    (let [mat (m/matrix [[1 2 3] [4 5 6]])]
      (is (= 6 (m/ecount mat))
          "Should have 6 elements")))

  (testing "dimensionality"
    (let [scalar (m/matrix [[42]])
          vec (m/matrix [[1] [2] [3]])
          mat (m/matrix [[1 2] [3 4]])]
      (is (= 0 (m/dimensionality scalar))
          "1x1 matrix should have dimensionality 0 (scalar)")
      (is (= 1 (m/dimensionality vec))
          "Column vector should have dimensionality 1")
      (is (= 2 (m/dimensionality mat))
          "2x2 matrix should have dimensionality 2")))

  (testing "element-type"
    (let [mat (m/matrix [[1 2] [3 4]])]
      (is (= Double/TYPE (m/element-type mat))
          "Element type should be Double/TYPE")))

  (testing "clone creates independent copy"
    (let [mat (m/matrix [[1 2] [3 4]])
          mat-clone (m/clone mat)]
      (is (instance? AccelerateMatrix mat-clone)
          "Clone should be an AccelerateMatrix")
      (m/mset! mat-clone 0 0 99.0)
      (is (== 99.0 (m/mget mat-clone 0 0))
          "Clone should be modified")
      (is (== 1.0 (m/mget mat 0 0))
          "Original should be unchanged")))

  (testing "new-matrix creates zero-filled matrix"
    (let [mat (m/new-matrix :accelerate 3 4)]
      (is (instance? AccelerateMatrix mat)
          "new-matrix should return AccelerateMatrix")
      (is (= [3 4] (m/shape mat))
          "Should have shape [3 4]")
      (is (== 0.0 (m/mget mat 0 0))
          "Elements should be zero")))

  (testing "new-vector creates zero-filled vector"
    (let [vec (m/new-vector :accelerate 5)]
      (is (instance? AccelerateMatrix vec)
          "new-vector should return AccelerateMatrix")
      (is (= [5] (m/shape vec))
          "Vector should have shape [5]")
      (is (== 0.0 (m/mget vec 0))
          "Elements should be zero"))))

;; =============================================================================
;; Matrix Predicates
;; =============================================================================

(deftest matrix-predicates-test
  (testing "scalar?"
    (let [scalar (m/matrix [[42]])
          non-scalar (m/matrix [[1 2] [3 4]])]
      (is (m/scalar? scalar)
          "1x1 matrix should be a scalar")
      (is (not (m/scalar? non-scalar))
          "2x2 matrix should not be a scalar")))

  (testing "vec? (vector predicate)"
    (let [col-vec (m/matrix [[1] [2] [3]])
          row-vec (m/matrix [[1 2 3]])
          matrix (m/matrix [[1 2] [3 4]])]
      (is (m/vec? col-vec)
          "Column vector should be a vector")
      (is (m/vec? row-vec)
          "Row vector should be a vector")
      (is (not (m/vec? matrix))
          "2x2 matrix should not be a vector")))

  (testing "mutable?"
    (let [mat (m/matrix [[1 2] [3 4]])]
      (is (m/mutable? mat)
          "AccelerateMatrix should be mutable"))))

;; =============================================================================
;; Conversion Tests
;; =============================================================================

(deftest conversion-test
  (testing "Convert to nested vectors - 2D matrix"
    (let [mat (m/matrix [[1 2] [3 4]])
          vecs (mp/convert-to-nested-vectors mat)]
      (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] vecs)
          "Should convert to nested vectors correctly")))

  (testing "Convert to nested vectors - column vector"
    (let [vec (m/matrix [[1] [2] [3]])
          result (mp/convert-to-nested-vectors vec)]
      (is (= [1.0 2.0 3.0] result)
          "Column vector should convert to flat vector")))

  (testing "Convert to nested vectors - row vector"
    (let [vec (m/matrix [[1 2 3]])
          result (mp/convert-to-nested-vectors vec)]
      (is (= [1.0 2.0 3.0] result)
          "Row vector should convert to flat vector")))

  (testing "Convert to nested vectors - scalar"
    (let [scalar (m/matrix [[42]])
          result (mp/convert-to-nested-vectors scalar)]
      (is (approx= 42.0 result)
          "Scalar should convert to single value")))

  (testing "Round-trip: construct -> convert -> construct"
    (let [data [[1 2 3] [4 5 6]]
          mat1 (m/matrix data)
          vecs (mp/convert-to-nested-vectors mat1)
          mat2 (m/matrix vecs)]
      (is (matrix-approx= data vecs)
          "Conversion should preserve values")
      (is (= (m/shape mat1) (m/shape mat2))
          "Round-trip should preserve shape"))))

;; =============================================================================
;; Interop with vectorz-clj
;; =============================================================================

(deftest vectorz-interop-test
  (testing "Coerce vectorz matrix to accelerate matrix via nested vectors"
    ;; First create a vectorz matrix
    (m/set-current-implementation :vectorz)
    (let [vectorz-mat (m/matrix [[1 2] [3 4]])
          ;; Convert to nested vectors first (portable representation)
          vectorz-vecs (mp/convert-to-nested-vectors vectorz-mat)]
      ;; Now switch to accelerate and construct from nested vectors
      (m/set-current-implementation :accelerate)
      (let [accel-mat (mp/construct-matrix
                       (imp/get-canonical-object :accelerate)
                       vectorz-vecs)]
        (is (instance? AccelerateMatrix accel-mat)
            "Coerced matrix should be AccelerateMatrix")
        (is (= [2 2] (m/shape accel-mat))
            "Shape should be preserved")
        (is (== 1.0 (m/mget accel-mat 0 0))
            "Values should be preserved")
        (is (== 4.0 (m/mget accel-mat 1 1))
            "Values should be preserved"))))

  (testing "Coerce accelerate matrix to vectorz matrix"
    (m/set-current-implementation :accelerate)
    (let [accel-mat (m/matrix [[1 2] [3 4]])]
      (m/set-current-implementation :vectorz)
      (let [vectorz-mat (mp/construct-matrix
                         (imp/get-canonical-object :vectorz)
                         (mp/convert-to-nested-vectors accel-mat))]
        (is (= [2 2] (m/shape vectorz-mat))
            "Shape should be preserved")
        (is (== 1.0 (m/mget vectorz-mat 0 0))
            "Values should be preserved")
        (is (== 4.0 (m/mget vectorz-mat 1 1))
            "Values should be preserved")))))

;; =============================================================================
;; Edge Cases
;; =============================================================================

(deftest edge-cases-test
  (testing "Single element matrix"
    (let [mat (m/matrix [[42]])]
      (is (= [] (m/shape mat))
          "1x1 matrix should have empty shape (scalar)")
      ;; For a 0D matrix (1x1), access with get-nd []
      (is (== 42.0 (mp/get-nd mat []))
          "Can access scalar with empty index vector")
      ;; Also verify 2D access works
      (is (== 42.0 (m/mget mat 0 0))
          "Can access scalar with explicit 2D indices")))

  (testing "Row vector (1 x N)"
    (let [vec (m/matrix [[1 2 3 4 5]])]
      (is (= [5] (m/shape vec))
          "Row vector should have shape [5]")
      (is (== 3.0 (m/mget vec 2))
          "Can access with single index")))

  (testing "Column vector (N x 1)"
    (let [vec (m/matrix [[1] [2] [3] [4] [5]])]
      (is (= [5] (m/shape vec))
          "Column vector should have shape [5]")
      (is (== 3.0 (m/mget vec 2))
          "Can access with single index")))

  (testing "Large matrix"
    (let [size 100
          data (vec (for [i (range size)]
                      (vec (for [j (range size)]
                             (double (+ (* i size) j))))))
          mat (m/matrix data)]
      (is (= [size size] (m/shape mat))
          "Large matrix should have correct shape")
      (is (== 0.0 (m/mget mat 0 0))
          "First element correct")
      (is (== 9999.0 (m/mget mat 99 99))
          "Last element correct"))))

;; =============================================================================
;; Convenience Functions from metalmatrix.core
;; =============================================================================

(deftest metalmatrix-core-api-test
  (testing "accelerate-matrix function"
    (let [mat (metalmatrix.core/accelerate-matrix [[1 2] [3 4]])]
      (is (instance? AccelerateMatrix mat))
      (is (= [2 2] (m/shape mat)))
      (is (== 1.0 (m/mget mat 0 0)))))

  (testing "zeros function"
    (let [mat (metalmatrix.core/zeros 3 4)]
      (is (instance? AccelerateMatrix mat))
      (is (= [3 4] (m/shape mat)))
      (is (== 0.0 (m/mget mat 0 0)))
      (is (== 0.0 (m/mget mat 2 3)))))

  (testing "ones function"
    (let [mat (metalmatrix.core/ones 3 4)]
      (is (instance? AccelerateMatrix mat))
      (is (= [3 4] (m/shape mat)))
      (is (== 1.0 (m/mget mat 0 0)))
      (is (== 1.0 (m/mget mat 2 3)))))

  (testing "identity-matrix function"
    (let [mat (metalmatrix.core/identity-matrix 3)]
      (is (instance? AccelerateMatrix mat))
      (is (= [3 3] (m/shape mat)))
      (is (== 1.0 (m/mget mat 0 0)))
      (is (== 1.0 (m/mget mat 1 1)))
      (is (== 1.0 (m/mget mat 2 2)))
      (is (== 0.0 (m/mget mat 0 1)))
      (is (== 0.0 (m/mget mat 1 0)))))

  (testing "implementation-info function"
    (let [info (metalmatrix.core/implementation-info)]
      (is (= :accelerate (:implementation info)))
      (is (= Double/TYPE (:element-type info)))
      (is (= :column-major (:storage info))))))
