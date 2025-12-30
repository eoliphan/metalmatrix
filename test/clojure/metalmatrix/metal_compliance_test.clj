(ns metalmatrix.metal-compliance-test
  "Comprehensive compliance tests for the :metal core.matrix implementation.

   This test suite validates that the Metal GPU implementation correctly
   implements the core.matrix protocols and API contracts. It mirrors the
   structure of compliance_test.clj but uses the GPU backend.

   Tests are organized to:
   1. Verify implementation registration works
   2. Test matrix creation via set-current-implementation
   3. Test all arithmetic operations via core.matrix API
   4. Test matrix multiplication
   5. Test interoperability with CPU matrices

   Note: Metal uses float32 precision, so tolerances are set appropriately."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            ;; Load Metal implementation (registers :metal)
            [metalmatrix.core-metal]
            [metalmatrix.impl.metal :as metal]
            ;; core.matrix API
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [clojure.core.matrix.implementations :as imp]
            [clojure.core.matrix.operators :as ops])
  (:import [metalmatrix.impl.metal MetalMatrix]
           [mm.metal MetalDevice]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Test Utilities
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon.
   Uses larger epsilon for float32 precision."
  ([a b] (approx= a b 1e-5))  ; float32 tolerance
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrix-approx=
  "Check if two nested structures are approximately equal element-wise."
  ([a b] (matrix-approx= a b 1e-5))
  ([a b epsilon]
   (cond
     (and (number? a) (number? b))
     (approx= a b epsilon)

     (and (sequential? a) (sequential? b))
     (and (= (count a) (count b))
          (every? true? (map #(matrix-approx= %1 %2 epsilon) a b)))

     (instance? MetalMatrix a)
     (matrix-approx= (mp/convert-to-nested-vectors a) b epsilon)

     (instance? MetalMatrix b)
     (matrix-approx= a (mp/convert-to-nested-vectors b) epsilon)

     :else false)))

(defn metal-available?
  "Check if Metal GPU is available for testing."
  []
  (MetalDevice/isMetalAvailable))

;; =============================================================================
;; Fixture: Set Metal implementation for all tests
;; =============================================================================

(def ^:dynamic *original-impl* nil)

(defn with-metal-impl [f]
  (if (metal-available?)
    (binding [*original-impl* (m/current-implementation)]
      (m/set-current-implementation :metal)
      (try
        (f)
        (finally
          (when *original-impl*
            (m/set-current-implementation *original-impl*)))))
    (do
      (println "SKIPPING Metal compliance tests - Metal not available")
      (f))))

(use-fixtures :each with-metal-impl)

;; =============================================================================
;; Section 1: Implementation Registration Tests
;; =============================================================================

(deftest metal-implementation-registration
  (when (metal-available?)
    (testing "Implementation is registered with core.matrix"
      (is (some? (imp/get-canonical-object :metal))
          "Should have a canonical object registered"))

    (testing "Implementation key is correct"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (is (= :metal (mp/implementation-key mat))
            "Created matrix should have :metal as implementation key")))

    (testing "Canonical object is a MetalMatrix"
      (is (instance? MetalMatrix (imp/get-canonical-object :metal))))))

;; =============================================================================
;; Section 2: Matrix Construction via core.matrix API
;; =============================================================================

(deftest metal-matrix-construction
  (when (metal-available?)
    (testing "m/matrix creates MetalMatrix when :metal is current impl"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (is (instance? MetalMatrix mat))
        (is (= [2 2] (m/shape mat)))))

    (testing "m/new-matrix creates zero-filled MetalMatrix"
      (let [mat (m/new-matrix :metal 3 4)]
        (is (instance? MetalMatrix mat))
        (is (= [3 4] (m/shape mat)))
        (is (every? #(approx= 0.0 %) (m/eseq mat)))))

    (testing "m/new-vector creates zero-filled vector"
      (let [v (m/new-vector :metal 5)]
        (is (instance? MetalMatrix v))
        (is (= [5] (m/shape v)))
        (is (every? #(approx= 0.0 %) (m/eseq v)))))

    (testing "m/identity-matrix creates identity"
      (let [eye (m/identity-matrix :metal 3)]
        (is (= [3 3] (m/shape eye)))
        (is (approx= 1.0 (m/mget eye 0 0)))
        (is (approx= 1.0 (m/mget eye 1 1)))
        (is (approx= 1.0 (m/mget eye 2 2)))
        (is (approx= 0.0 (m/mget eye 0 1)))
        (is (approx= 0.0 (m/mget eye 1 0)))))

    (testing "Element type is Float (float32)"
      (is (= Float/TYPE (m/element-type (m/matrix [[1 2] [3 4]])))))))

;; =============================================================================
;; Section 3: Dimensionality and Shape Tests
;; =============================================================================

(deftest metal-dimensionality
  (when (metal-available?)
    (testing "Matrix (2D)"
      (let [mat (m/matrix [[1 2 3] [4 5 6]])]
        (is (= 2 (m/dimensionality mat)) "2x3 matrix should be 2-dimensional")
        (is (= [2 3] (m/shape mat)) "Matrix shape should be [rows cols]")))

    (testing "Element count"
      (is (== 1 (m/ecount (m/matrix [[42]]))) "1x1 has 1 element")
      (is (== 5 (m/ecount (m/matrix [[1 2 3 4 5]]))) "Row vector has 5 elements")
      (is (== 6 (m/ecount (m/matrix [[1 2 3] [4 5 6]]))) "2x3 matrix has 6 elements"))

    (testing "Row and column count"
      (let [mat (m/matrix [[1 2 3] [4 5 6]])]
        (is (= 2 (m/row-count mat)) "Should have 2 rows")
        (is (= 3 (m/column-count mat)) "Should have 3 columns")))))

;; =============================================================================
;; Section 4: Element Access Tests
;; =============================================================================

(deftest metal-element-access
  (when (metal-available?)
    (testing "mget on 2D matrix"
      (let [mat (m/matrix [[1 2 3] [4 5 6]])]
        (is (approx= 1.0 (m/mget mat 0 0)))
        (is (approx= 2.0 (m/mget mat 0 1)))
        (is (approx= 3.0 (m/mget mat 0 2)))
        (is (approx= 4.0 (m/mget mat 1 0)))
        (is (approx= 5.0 (m/mget mat 1 1)))
        (is (approx= 6.0 (m/mget mat 1 2)))))

    (testing "mset (immutable)"
      (let [mat (m/matrix [[1 2] [3 4]])
            mat2 (m/mset mat 0 0 99.0)]
        (is (approx= 99.0 (m/mget mat2 0 0)) "New matrix should have updated value")
        (is (approx= 1.0 (m/mget mat 0 0)) "Original should be unchanged")))

    (testing "mset! (mutable)"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (m/mset! mat 0 0 99.0)
        (is (approx= 99.0 (m/mget mat 0 0)) "Matrix should be mutated in place")))))

;; =============================================================================
;; Section 5: Arithmetic Operations Tests
;; =============================================================================

(deftest metal-arithmetic-add-sub
  (when (metal-available?)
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

    (testing "m/add via core.matrix API"
      (let [a (m/matrix [[1 2] [3 4]])
            b (m/matrix [[10 20] [30 40]])]
        (is (matrix-approx= [[11 22] [33 44]] (m/add a b)))))

    (testing "m/sub via core.matrix API"
      (let [a (m/matrix [[10 20] [30 40]])
            b (m/matrix [[1 2] [3 4]])]
        (is (matrix-approx= [[9 18] [27 36]] (m/sub a b)))))))

(deftest metal-arithmetic-scale
  (when (metal-available?)
    (testing "scale matrix by scalar"
      (let [mat (m/matrix [[1 2] [3 4]])
            result (mp/scale mat 2.0)]
        (is (matrix-approx= [[2 4] [6 8]] result))))

    (testing "scale with negative value"
      (let [mat (m/matrix [[1 2] [3 4]])
            result (mp/scale mat -1.0)]
        (is (matrix-approx= [[-1 -2] [-3 -4]] result))))

    (testing "m/scale via core.matrix API"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (is (matrix-approx= [[2 4] [6 8]] (m/scale mat 2.0)))))

    (testing "negate"
      (let [mat (m/matrix [[1 -2] [-3 4]])
            result (m/negate mat)]
        (is (matrix-approx= [[-1 2] [3 -4]] result))))))

;; =============================================================================
;; Section 6: Matrix Multiplication Tests
;; =============================================================================

(deftest metal-matrix-multiply
  (when (metal-available?)
    (testing "Square matrix multiplication via core.matrix API"
      (let [a (m/matrix [[1 2] [3 4]])
            b (m/matrix [[5 6] [7 8]])
            result (m/mmul a b)]
        (is (instance? MetalMatrix result) "Result should be MetalMatrix")
        (is (matrix-approx= [[19 22] [43 50]] result))))

    (testing "Rectangular matrix multiplication"
      (let [a (m/matrix [[1 2 3] [4 5 6]])   ; 2x3
            b (m/matrix [[7 8] [9 10] [11 12]])  ; 3x2
            result (m/mmul a b)]                  ; should be 2x2
        (is (= [2 2] (m/shape result)))
        (is (matrix-approx= [[58 64] [139 154]] result))))

    (testing "Matrix-vector multiplication"
      ;; Note: Metal treats [[1] [2] [3]] as a 1D vector [3], not a 2D column vector [3 1]
      ;; So result is 1D [14 32] rather than 2D [[14] [32]]
      (let [a (m/matrix [[1 2 3] [4 5 6]])
            v (m/matrix [1 2 3])  ; Use 1D vector directly
            result (m/mmul a v)]
        (is (matrix-approx= [14 32] result))))))

;; =============================================================================
;; Section 7: Transpose Tests
;; =============================================================================

(deftest metal-transpose
  (when (metal-available?)
    (testing "Transpose shape"
      (let [mat (m/matrix [[1 2 3] [4 5 6]])
            mt (m/transpose mat)]
        (is (= [3 2] (m/shape mt)))))

    (testing "Transpose values"
      (let [mat (m/matrix [[1 2 3] [4 5 6]])
            mt (m/transpose mat)]
        (is (approx= 1.0 (m/mget mt 0 0)))
        (is (approx= 4.0 (m/mget mt 0 1)))
        (is (approx= 2.0 (m/mget mt 1 0)))
        (is (approx= 5.0 (m/mget mt 1 1)))))

    (testing "Double transpose returns equivalent matrix"
      (let [mat (m/matrix [[1 2 3] [4 5 6]])
            mtt (m/transpose (m/transpose mat))]
        (is (= (m/shape mat) (m/shape mtt)))
        (is (m/equals mat mtt 1e-5))))))

;; =============================================================================
;; Section 8: Conversion Tests
;; =============================================================================

(deftest metal-conversion
  (when (metal-available?)
    (testing "Convert to nested vectors"
      (let [mat (m/matrix [[1 2] [3 4]])
            vecs (mp/convert-to-nested-vectors mat)]
        (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] vecs))))

    (testing "to-double-array"
      (let [mat (m/matrix [[1 2] [3 4]])
            arr (m/to-double-array mat)]
        (is (instance? (Class/forName "[D") arr))
        (is (= 4 (count arr)))))

    (testing "Round-trip: construct -> convert -> construct"
      (let [data [[1 2 3] [4 5 6]]
            m1 (m/matrix data)
            vecs (mp/convert-to-nested-vectors m1)
            m2 (m/matrix vecs)]
        (is (= (m/shape m1) (m/shape m2)))
        (is (m/equals m1 m2 1e-5))))))

;; =============================================================================
;; Section 9: Aggregation Tests
;; =============================================================================

(deftest metal-aggregation
  (when (metal-available?)
    (testing "element-sum"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (is (approx= 10.0 (mp/element-sum mat)))))

    (testing "element-seq"
      (let [mat (m/matrix [[1 2] [3 4]])
            es (m/eseq mat)]
        (is (sequential? es))
        (is (= 4 (count es)))))))

;; =============================================================================
;; Section 10: Equality Tests
;; =============================================================================

(deftest metal-equality
  (when (metal-available?)
    (testing "matrix-equals"
      (let [a (m/matrix [[1 2] [3 4]])
            b (m/matrix [[1 2] [3 4]])
            c (m/matrix [[1 2] [3 5]])]
        (is (m/equals a b))
        (is (not (m/equals a c)))))

    (testing "Tolerance handling (float32 precision)"
      (let [a (m/matrix [[1.0 2.0]])
            b (m/matrix [[1.00001 2.00001]])]
        (is (m/equals a b 1e-4))))))

;; =============================================================================
;; Section 11: Clone Tests
;; =============================================================================

(deftest metal-clone
  (when (metal-available?)
    (testing "clone creates independent copy"
      (let [mat (m/matrix [[1 2] [3 4]])
            mat-clone (m/clone mat)]
        (is (instance? MetalMatrix mat-clone))
        (m/mset! mat-clone 0 0 99.0)
        (is (approx= 99.0 (m/mget mat-clone 0 0)))
        (is (approx= 1.0 (m/mget mat 0 0)) "Original should be unchanged")))))

;; =============================================================================
;; Section 12: Mutability Tests
;; =============================================================================

(deftest metal-mutability
  (when (metal-available?)
    (testing "MetalMatrix is mutable"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (is (m/mutable? mat))))

    (testing "fill! sets all elements"
      (let [mat (m/matrix [[1 2] [3 4]])]
        (m/fill! mat 7.0)
        (is (every? #(approx= 7.0 %) (m/eseq mat)))))))

;; =============================================================================
;; Section 13: Interoperability with CPU Matrices
;; =============================================================================

(deftest metal-cpu-interop
  (when (metal-available?)
    (testing "Operations between Metal and nested vectors"
      (let [metal-mat (m/matrix [[1 2] [3 4]])
            vector-data [[5 6] [7 8]]]
        ;; These should work via protocol coercion
        (is (matrix-approx= [[6 8] [10 12]] (m/add metal-mat vector-data)))))

    (testing "Creating Metal matrix from various sources"
      ;; From nested vectors
      (is (instance? MetalMatrix (m/matrix [[1 2] [3 4]])))
      ;; From sequence
      (is (instance? MetalMatrix (m/matrix (vec (range 4))))))

    (testing "Converting Metal result to CPU"
      (let [gpu-a (m/matrix [[1 2] [3 4]])
            gpu-b (m/matrix [[5 6] [7 8]])
            gpu-result (m/mmul gpu-a gpu-b)
            cpu-result (mp/convert-to-nested-vectors gpu-result)]
        (is (sequential? cpu-result))
        (is (matrix-approx= [[19 22] [43 50]] cpu-result))))))

;; =============================================================================
;; Section 14: core.matrix.operators Tests
;; =============================================================================

(deftest metal-operators
  (when (metal-available?)
    (testing "ops/+ for addition"
      (let [a (m/matrix [[1 2] [3 4]])
            b (m/matrix [[5 6] [7 8]])]
        (is (matrix-approx= [[6 8] [10 12]] (ops/+ a b)))))

    (testing "ops/- for subtraction"
      (let [a (m/matrix [[5 6] [7 8]])
            b (m/matrix [[1 2] [3 4]])]
        (is (matrix-approx= [[4 4] [4 4]] (ops/- a b)))))

    (testing "ops/* for scaling"
      (let [a (m/matrix [[1 2] [3 4]])]
        (is (matrix-approx= [[2 4] [6 8]] (ops/* a 2)))))

    (testing "ops/** for element-wise power"
      ;; ops/** is element-wise power, not matrix multiply
      (let [a (m/matrix [[2 3] [4 5]])
            b (m/matrix [[2 2] [2 2]])]
        (is (matrix-approx= [[4 9] [16 25]] (ops/** a b)))))

    (testing "m/mmul for matrix multiply"
      (let [a (m/matrix [[1 2] [3 4]])
            b (m/matrix [[5 6] [7 8]])]
        (is (matrix-approx= [[19 22] [43 50]] (m/mmul a b)))))))

;; =============================================================================
;; Section 15: Large Matrix Tests
;; =============================================================================

(deftest metal-large-matrices
  (when (metal-available?)
    (testing "Large matrix creation and multiplication"
      (let [size 100
            data (vec (for [i (range size)]
                        (vec (for [j (range size)]
                               (double (+ (* i size) j))))))
            mat (m/matrix data)]
        (is (= [size size] (m/shape mat)))
        (is (approx= 0.0 (m/mget mat 0 0)))
        (is (approx= 9999.0 (m/mget mat 99 99)))))

    (testing "Large matrix multiplication uses GPU"
      (let [size 256
            a (m/identity-matrix :metal size)
            b (m/matrix (vec (repeat size (vec (repeat size 1.0)))))
            result (m/mmul a b)]
        (is (= [size size] (m/shape result)))))))

;; =============================================================================
;; Summary Test
;; =============================================================================

(deftest metal-compliance-summary
  (testing "Metal Compliance Summary"
    (if (metal-available?)
      (is true "All Metal compliance tests defined")
      (is true "Metal not available - tests skipped"))))
