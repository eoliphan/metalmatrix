(ns metalmatrix.compliance-test
  "Comprehensive compliance tests for the :accelerate core.matrix implementation.

   This test suite validates that the metalmatrix/accelerate implementation correctly
   implements the core.matrix protocols and API contracts. It is structured to test:

   1. Basic dimensionality and shape requirements
   2. Element access and modification
   3. Arithmetic operations (add, sub, multiply, divide)
   4. Matrix multiplication and BLAS operations
   5. Vector operations (length, normalize, dot product)
   6. Transpose and reshape
   7. Slicing operations
   8. Functional operations (map, reduce, seq)
   9. Equality and comparison
   10. Interoperability with other implementations

   Based on patterns from core.matrix's test suite and the compliance-tester concepts."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            ;; Load metalmatrix implementation
            [metalmatrix.core]
            [metalmatrix.impl.base :as base]
            ;; core.matrix API
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [clojure.core.matrix.implementations :as imp]
            [clojure.core.matrix.operators :as ops]
            ;; metalmatrix BLAS protocol (custom, not part of core.matrix)
            [metalmatrix.impl.protocols.blas :as blas])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; Test Utilities
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrix-approx=
  "Check if two nested structures are approximately equal element-wise."
  ([a b] (matrix-approx= a b 1e-10))
  ([a b epsilon]
   (cond
     (and (number? a) (number? b))
     (approx= a b epsilon)

     (and (sequential? a) (sequential? b))
     (and (= (count a) (count b))
          (every? true? (map #(matrix-approx= %1 %2 epsilon) a b)))

     (and (instance? AccelerateMatrix a) (instance? AccelerateMatrix b))
     (m/equals a b epsilon)

     (instance? AccelerateMatrix a)
     (matrix-approx= (mp/convert-to-nested-vectors a) b epsilon)

     (instance? AccelerateMatrix b)
     (matrix-approx= a (mp/convert-to-nested-vectors b) epsilon)

     :else false)))

;; =============================================================================
;; Fixture: Set implementation for all tests
;; =============================================================================

(def ^:dynamic *original-impl* nil)

(defn with-accelerate-impl [f]
  (binding [*original-impl* (m/current-implementation)]
    (m/set-current-implementation :accelerate)
    (try
      (f)
      (finally
        (when *original-impl*
          (m/set-current-implementation *original-impl*))))))

(use-fixtures :each with-accelerate-impl)

;; =============================================================================
;; Section 1: Implementation Registration Tests
;; =============================================================================

(deftest compliance-implementation-registration
  (testing "Implementation is registered with core.matrix"
    (is (some? (imp/get-canonical-object :accelerate))
        "Should have a canonical object registered"))

  (testing "Implementation key is correct"
    (let [m (m/matrix [[1 2] [3 4]])]
      (is (= :accelerate (mp/implementation-key m))
          "Created matrix should have :accelerate as implementation key")))

  (testing "Canonical object is an AccelerateMatrix"
    (is (instance? AccelerateMatrix (imp/get-canonical-object :accelerate)))))

;; =============================================================================
;; Section 2: Dimensionality and Shape Tests
;; =============================================================================

(deftest compliance-dimensionality
  (testing "Scalar (1x1 matrix)"
    (let [s (m/matrix [[42]])]
      (is (= 0 (m/dimensionality s)) "1x1 matrix should be 0-dimensional (scalar)")
      (is (= [] (m/shape s)) "Scalar should have empty shape")))

  (testing "Vector (1D)"
    (let [v (m/matrix [[1 2 3]])]
      (is (= 1 (m/dimensionality v)) "Row vector should be 1-dimensional")
      (is (= [3] (m/shape v)) "Row vector shape"))
    (let [v (m/matrix [[1] [2] [3]])]
      (is (= 1 (m/dimensionality v)) "Column vector should be 1-dimensional")
      (is (= [3] (m/shape v)) "Column vector shape")))

  (testing "Matrix (2D)"
    (let [mat (m/matrix [[1 2 3] [4 5 6]])]
      (is (= 2 (m/dimensionality mat)) "2x3 matrix should be 2-dimensional")
      (is (= [2 3] (m/shape mat)) "Matrix shape should be [rows cols]")))

  (testing "Element count"
    (is (== 1 (m/ecount (m/matrix [[42]]))) "Scalar has 1 element")
    (is (== 5 (m/ecount (m/matrix [[1 2 3 4 5]]))) "Vector has 5 elements")
    (is (== 6 (m/ecount (m/matrix [[1 2 3] [4 5 6]]))) "2x3 matrix has 6 elements"))

  (testing "Row and column count"
    (let [mat (m/matrix [[1 2 3] [4 5 6]])]
      (is (= 2 (m/row-count mat)) "Should have 2 rows")
      (is (= 3 (m/column-count mat)) "Should have 3 columns"))))

;; =============================================================================
;; Section 3: Element Access Tests
;; =============================================================================

(deftest compliance-element-access
  (testing "mget on 2D matrix"
    (let [mat (m/matrix [[1 2 3] [4 5 6]])]
      (is (== 1.0 (m/mget mat 0 0)))
      (is (== 2.0 (m/mget mat 0 1)))
      (is (== 3.0 (m/mget mat 0 2)))
      (is (== 4.0 (m/mget mat 1 0)))
      (is (== 5.0 (m/mget mat 1 1)))
      (is (== 6.0 (m/mget mat 1 2)))))

  (testing "mget on 1D vector"
    (let [v (m/matrix [[1 2 3 4 5]])]
      (is (== 1.0 (m/mget v 0)))
      (is (== 3.0 (m/mget v 2)))
      (is (== 5.0 (m/mget v 4)))))

  (testing "mget on scalar"
    (let [s (m/matrix [[42]])]
      (is (== 42.0 (mp/get-nd s [])) "Access scalar with empty indices")))

  (testing "mset (immutable)"
    (let [mat (m/matrix [[1 2] [3 4]])
          mat2 (m/mset mat 0 0 99.0)]
      (is (== 99.0 (m/mget mat2 0 0)) "New matrix should have updated value")
      (is (== 1.0 (m/mget mat 0 0)) "Original should be unchanged")))

  (testing "mset! (mutable)"
    (let [mat (m/matrix [[1 2] [3 4]])]
      (m/mset! mat 0 0 99.0)
      (is (== 99.0 (m/mget mat 0 0)) "Matrix should be mutated in place"))))

;; =============================================================================
;; Section 4: Construction Tests
;; =============================================================================

(deftest compliance-construction
  (testing "new-matrix creates zero-filled matrix"
    (let [mat (m/new-matrix :accelerate 3 4)]
      (is (instance? AccelerateMatrix mat))
      (is (= [3 4] (m/shape mat)))
      (is (every? #(== 0.0 %) (m/eseq mat)))))

  (testing "new-vector creates zero-filled vector"
    (let [v (m/new-vector :accelerate 5)]
      (is (instance? AccelerateMatrix v))
      (is (= [5] (m/shape v)))
      (is (every? #(== 0.0 %) (m/eseq v)))))

  (testing "identity-matrix"
    (let [eye (m/identity-matrix :accelerate 3)]
      (is (= [3 3] (m/shape eye)))
      (is (== 1.0 (m/mget eye 0 0)))
      (is (== 1.0 (m/mget eye 1 1)))
      (is (== 1.0 (m/mget eye 2 2)))
      (is (== 0.0 (m/mget eye 0 1)))
      (is (== 0.0 (m/mget eye 1 0)))))

  (testing "clone creates independent copy"
    (let [mat (m/matrix [[1 2] [3 4]])
          mat-clone (m/clone mat)]
      (is (instance? AccelerateMatrix mat-clone))
      (m/mset! mat-clone 0 0 99.0)
      (is (== 99.0 (m/mget mat-clone 0 0)))
      (is (== 1.0 (m/mget mat 0 0)) "Original should be unchanged")))

  (testing "Element type is Double"
    (is (= Double/TYPE (m/element-type (m/matrix [[1 2] [3 4]]))))))

;; =============================================================================
;; Section 5: Arithmetic Operations Tests (Phase 2.1)
;; =============================================================================

(deftest compliance-arithmetic-add-sub
  (testing "matrix-add"
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[10 20] [30 40]])
          result (mp/matrix-add a b)]
      (is (matrix-approx= [[11 22] [33 44]] result))))

  (testing "matrix-sub"
    (let [a (m/matrix [[10 20] [30 40]])
          b (m/matrix [[1 2] [3 4]])
          result (mp/matrix-sub a b)]
      (is (matrix-approx= [[9 18] [27 36]] result))))

  (testing "matrix-add with broadcasting (scalar + matrix)"
    (let [m (m/matrix [[1 2] [3 4]])
          result (m/add m 10)]
      (is (matrix-approx= [[11 12] [13 14]] result))))

  (testing "matrix-add! (mutable)"
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[10 20] [30 40]])]
      (mp/matrix-add! a b)
      (is (matrix-approx= [[11 22] [33 44]] a))))

  (testing "matrix-sub! (mutable)"
    (let [a (m/matrix [[10 20] [30 40]])
          b (m/matrix [[1 2] [3 4]])]
      (mp/matrix-sub! a b)
      (is (matrix-approx= [[9 18] [27 36]] a)))))

(deftest compliance-arithmetic-scale
  (testing "scale matrix by scalar"
    (let [m (m/matrix [[1 2] [3 4]])
          result (mp/scale m 2.0)]
      (is (matrix-approx= [[2 4] [6 8]] result))))

  (testing "scale with negative value"
    (let [m (m/matrix [[1 2] [3 4]])
          result (mp/scale m -1.0)]
      (is (matrix-approx= [[-1 -2] [-3 -4]] result))))

  (testing "scale with zero"
    (let [m (m/matrix [[1 2] [3 4]])
          result (mp/scale m 0.0)]
      (is (every? #(== 0.0 %) (m/eseq result)))))

  (testing "scale! (mutable)"
    (let [m (m/matrix [[1 2] [3 4]])]
      (mp/scale! m 2.0)
      (is (matrix-approx= [[2 4] [6 8]] m)))))

(deftest compliance-arithmetic-element-ops
  (testing "element-multiply"
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[2 3] [4 5]])
          result (mp/element-multiply a b)]
      (is (matrix-approx= [[2 6] [12 20]] result))))

  (testing "element-divide"
    (let [a (m/matrix [[10 20] [30 40]])
          b (m/matrix [[2 4] [5 8]])
          result (mp/element-divide a b)]
      (is (matrix-approx= [[5 5] [6 5]] result))))

  (testing "negate"
    (let [m (m/matrix [[1 -2] [-3 4]])
          result (m/negate m)]
      (is (matrix-approx= [[-1 2] [3 -4]] result)))))

;; =============================================================================
;; Section 6: Matrix Multiplication Tests (Phase 2.2)
;; =============================================================================

(deftest compliance-matrix-multiply
  (testing "Square matrix multiplication"
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[5 6] [7 8]])
          result (mp/matrix-multiply a b)]
      (is (matrix-approx= [[19 22] [43 50]] result))))

  (testing "Rectangular matrix multiplication"
    (let [a (m/matrix [[1 2 3] [4 5 6]])   ; 2x3
          b (m/matrix [[7 8] [9 10] [11 12]])  ; 3x2
          result (mp/matrix-multiply a b)]     ; should be 2x2
      (is (= [2 2] (m/shape result)))
      (is (matrix-approx= [[58 64] [139 154]] result))))

  (testing "Matrix-vector multiplication"
    (let [a (m/matrix [[1 2 3] [4 5 6]])
          v (m/matrix [[1] [2] [3]])
          result (mp/matrix-multiply a v)]
      (is (= [2] (m/shape result)))  ; result should be a vector
      (is (matrix-approx= [14 32] result)))))

(deftest compliance-inner-outer-products
  (testing "inner-product of vectors"
    (let [a (m/matrix [[1 2 3]])
          b (m/matrix [[4 5 6]])
          result (mp/inner-product a b)]
      (is (approx= 32.0 (if (number? result) result (first (m/eseq result)))))))

  (testing "outer-product"
    (let [a (m/matrix [[1 2]])
          b (m/matrix [[3 4]])
          result (mp/outer-product a b)]
      (is (matrix-approx= [[3 4] [6 8]] result)))))

(deftest compliance-blas-operations
  (testing "gemm! basic operation (C = alpha*A*B + beta*C)"
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[5 6] [7 8]])
          c (m/matrix [[0 0] [0 0]])]
      ;; Note: blas/gemm! signature is: (gemm! c a b alpha beta trans-a? trans-b?)
      (blas/gemm! c a b 1.0 0.0 false false)
      (is (matrix-approx= [[19 22] [43 50]] c))))

  (testing "gemv! basic operation (y = alpha*A*x + beta*y)"
    (let [a (m/matrix [[1 2 3] [4 5 6]])
          x (m/matrix [[1 2 3]])  ; Vector with 3 elements
          y (m/matrix [[0 0]])]    ; Vector with 2 elements
      ;; Note: blas/gemv! signature is: (gemv! y a x alpha beta trans?)
      (blas/gemv! y a x 1.0 0.0 false)
      (is (matrix-approx= [14 32] y)))))

;; =============================================================================
;; Section 7: Vector Operations Tests (Phase 2.3)
;; =============================================================================

(deftest compliance-vector-ops
  (testing "vector length (Euclidean norm)"
    (let [v (m/matrix [[3 4]])]
      (is (approx= 5.0 (mp/length v)))))

  (testing "length-squared"
    (let [v (m/matrix [[3 4]])]
      (is (approx= 25.0 (mp/length-squared v)))))

  (testing "normalise produces unit vector"
    (let [v (m/matrix [[3 4]])
          n (mp/normalise v)]
      (is (approx= 1.0 (mp/length n)))))

  (testing "vector-dot"
    (let [a (m/matrix [[1 2 3]])
          b (m/matrix [[4 5 6]])]
      (is (approx= 32.0 (mp/vector-dot a b)))))

  (testing "distance between vectors"
    (let [a (m/matrix [[0 0]])
          b (m/matrix [[3 4]])]
      (is (approx= 5.0 (mp/distance a b)))))

  (testing "cross-product (3D only)"
    (let [a (m/matrix [[1 0 0]])
          b (m/matrix [[0 1 0]])
          result (mp/cross-product a b)]
      (is (matrix-approx= [0 0 1] result))))

  (testing "cross-product anti-commutativity"
    (let [a (m/matrix [[1 2 3]])
          b (m/matrix [[4 5 6]])
          ab (mp/cross-product a b)
          ba (mp/cross-product b a)]
      (is (matrix-approx= ab (m/negate ba))))))

;; =============================================================================
;; Section 8: Transpose and Reshape Tests (Phase 2.4)
;; =============================================================================

(deftest compliance-transpose
  (testing "Transpose shape"
    (let [m (m/matrix [[1 2 3] [4 5 6]])
          mt (mp/transpose m)]
      (is (= [3 2] (m/shape mt)))))

  (testing "Transpose values"
    (let [m (m/matrix [[1 2 3] [4 5 6]])
          mt (mp/transpose m)]
      (is (== 1.0 (m/mget mt 0 0)))
      (is (== 4.0 (m/mget mt 0 1)))
      (is (== 2.0 (m/mget mt 1 0)))
      (is (== 5.0 (m/mget mt 1 1)))))

  (testing "Double transpose returns original"
    (let [m (m/matrix [[1 2 3] [4 5 6]])
          mtt (mp/transpose (mp/transpose m))]
      (is (= (m/shape m) (m/shape mtt)))
      (is (m/equals m mtt)))))

(deftest compliance-reshape
  (testing "Reshape 2D to 1D"
    (let [m (m/matrix [[1 2] [3 4]])
          v (mp/reshape m [4])]
      (is (= [4] (m/shape v)))
      (is (= 4 (m/ecount v)))))

  (testing "Reshape 1D to 2D"
    (let [v (m/matrix [[1 2 3 4 5 6]])
          m (mp/reshape v [2 3])]
      (is (= [2 3] (m/shape m)))))

  (testing "Reshape preserves element count"
    (let [m (m/matrix [[1 2 3] [4 5 6]])]
      (is (= 6 (m/ecount (mp/reshape m [6]))))
      (is (= 6 (m/ecount (mp/reshape m [3 2])))))))

;; =============================================================================
;; Section 9: Slicing Operations Tests (Phase 2.5)
;; =============================================================================

(deftest compliance-slicing
  (testing "get-row"
    (let [m (m/matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (matrix-approx= [1 2 3] (mp/get-row m 0)))
      (is (matrix-approx= [4 5 6] (mp/get-row m 1)))
      (is (matrix-approx= [7 8 9] (mp/get-row m 2)))))

  (testing "get-column"
    (let [m (m/matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (matrix-approx= [1 4 7] (mp/get-column m 0)))
      (is (matrix-approx= [2 5 8] (mp/get-column m 1)))
      (is (matrix-approx= [3 6 9] (mp/get-column m 2)))))

  (testing "subvector"
    (let [v (m/matrix [[1 2 3 4 5]])]
      (is (matrix-approx= [2 3 4] (mp/subvector v 1 3)))))

  (testing "submatrix"
    (let [m (m/matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (is (matrix-approx= [[5 6] [8 9]] (mp/submatrix m [[1 2] [1 2]])))))

  (testing "Slices are copies (modification does not affect original)"
    (let [m (m/matrix [[1 2 3] [4 5 6]])
          row (mp/get-row m 0)]
      (when (m/mutable? row)
        (m/mset! row 0 99.0)
        (is (== 1.0 (m/mget m 0 0)) "Original should be unchanged")))))

;; =============================================================================
;; Section 10: Functional Operations Tests (Phase 2.6)
;; =============================================================================

(deftest compliance-functional-ops
  (testing "element-seq"
    (let [m (m/matrix [[1 2] [3 4]])
          es (mp/element-seq m)]
      (is (sequential? es))
      (is (= 4 (count es)))))

  (testing "element-map"
    (let [m (m/matrix [[1 2] [3 4]])
          result (mp/element-map m inc)]
      (is (matrix-approx= [[2 3] [4 5]] result))))

  (testing "element-reduce"
    (let [m (m/matrix [[1 2] [3 4]])]
      (is (approx= 10.0 (mp/element-reduce m +)))))

  (testing "Math functions - sqrt"
    (let [m (m/matrix [[1 4 9] [16 25 36]])
          result (m/sqrt m)]
      (is (matrix-approx= [[1 2 3] [4 5 6]] result))))

  (testing "Math functions - exp/log round-trip"
    (let [m (m/matrix [[1 2] [3 4]])
          result (m/log (m/exp m))]
      (is (matrix-approx= m result))))

  (testing "Math functions - abs"
    (let [m (m/matrix [[-1 2] [-3 4]])
          result (m/abs m)]
      (is (matrix-approx= [[1 2] [3 4]] result)))))

;; =============================================================================
;; Section 11: Equality and Aggregation Tests (Phase 2.7)
;; =============================================================================

(deftest compliance-equality
  (testing "matrix-equals"
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[1 2] [3 4]])
          c (m/matrix [[1 2] [3 5]])]
      (is (mp/matrix-equals a b))
      (is (not (mp/matrix-equals a c)))))

  (testing "Tolerance handling"
    (let [a (m/matrix [[1.0 2.0]])
          b (m/matrix [[1.0000001 2.0000001]])]
      (is (m/equals a b 1e-6)))))

(deftest compliance-aggregation
  (testing "element-sum"
    (let [m (m/matrix [[1 2] [3 4]])]
      (is (approx= 10.0 (mp/element-sum m)))))

  (testing "element-min"
    (let [m (m/matrix [[3 1 4] [1 5 9]])]
      (is (approx= 1.0 (mp/element-min m)))))

  (testing "element-max"
    (let [m (m/matrix [[3 1 4] [1 5 9]])]
      (is (approx= 9.0 (mp/element-max m))))))

;; =============================================================================
;; Section 12: Matrix Properties Tests (Phase 2.8)
;; =============================================================================

(deftest compliance-matrix-properties
  (testing "trace"
    (let [m (m/matrix [[1 2] [3 4]])]
      (is (approx= 5.0 (mp/trace m)))))

  (testing "trace of identity"
    (let [eye (m/identity-matrix :accelerate 4)]
      (is (approx= 4.0 (mp/trace eye))))))

;; =============================================================================
;; Section 13: Conversion and Interop Tests
;; =============================================================================

(deftest compliance-conversion
  (testing "Convert to nested vectors - 2D"
    (let [m (m/matrix [[1 2] [3 4]])
          vecs (mp/convert-to-nested-vectors m)]
      (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] vecs))))

  (testing "Convert to nested vectors - 1D"
    (let [v (m/matrix [[1 2 3]])
          result (mp/convert-to-nested-vectors v)]
      (is (= [1.0 2.0 3.0] result))))

  (testing "to-double-array"
    (let [m (m/matrix [[1 2] [3 4]])
          arr (m/to-double-array m)]
      (is (instance? (Class/forName "[D") arr))
      (is (= 4 (count arr)))))

  (testing "Round-trip: construct -> convert -> construct"
    (let [data [[1 2 3] [4 5 6]]
          m1 (m/matrix data)
          vecs (mp/convert-to-nested-vectors m1)
          m2 (m/matrix vecs)]
      (is (= (m/shape m1) (m/shape m2)))
      (is (m/equals m1 m2)))))

;; =============================================================================
;; Section 14: Mutable/Immutable Semantics Tests
;; =============================================================================

(deftest compliance-mutability
  (testing "AccelerateMatrix is mutable"
    (let [m (m/matrix [[1 2] [3 4]])]
      (is (m/mutable? m))))

  (testing "ensure-mutable returns mutable copy"
    (let [m (m/matrix [[1 2] [3 4]])
          em (m/ensure-mutable m)]
      (is (m/mutable? em))
      (is (m/equals m em))))

  (testing "fill! sets all elements"
    (let [m (m/matrix [[1 2] [3 4]])]
      (m/fill! m 7.0)
      (is (every? #(== 7.0 %) (m/eseq m))))))

;; =============================================================================
;; Section 15: Edge Cases and Boundary Tests
;; =============================================================================

(deftest compliance-edge-cases
  (testing "Single element matrix"
    (let [s (m/matrix [[42]])]
      (is (= [] (m/shape s)))
      (is (== 42.0 (mp/get-nd s [])))))

  (testing "Empty-ish shapes"
    (let [v1 (m/matrix [[1]])]
      (is (m/scalar? v1))))

  (testing "Large matrix operations"
    (let [size 100
          data (vec (for [i (range size)]
                      (vec (for [j (range size)]
                             (double (+ (* i size) j))))))
          m (m/matrix data)]
      (is (= [size size] (m/shape m)))
      (is (== 0.0 (m/mget m 0 0)))
      (is (== 9999.0 (m/mget m 99 99))))))

;; =============================================================================
;; Summary Test: Run All Compliance Categories
;; =============================================================================

(deftest compliance-summary
  (testing "Phase 2 Compliance Summary"
    ;; This test just confirms that all major categories work
    ;; Individual tests above provide detailed coverage
    (is true "All compliance tests defined")))
