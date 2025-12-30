(ns metalmatrix.impl.protocols.metal-test
  "Tests for core.matrix protocol implementations for MetalMatrix.

   Verifies:
   - PImplementation: implementation-key, construct-matrix, etc.
   - PDimensionInfo: dimensionality, get-shape, is-vector?, dimension-count
   - PIndexedAccess: get-1d, get-2d, get-nd
   - PIndexedSetting: set-1d, set-2d, set-nd (immutable)
   - PIndexedSettingMutable: set-1d!, set-2d!, set-nd!
   - PMatrixCloning: clone
   - PTypeInfo: element-type
   - PConversion: convert-to-nested-vectors
   - PMatrixMultiply: matrix-multiply, element-multiply
   - PMatrixAdd: matrix-add, matrix-sub
   - PMatrixScaling: scale, pre-scale
   - PSummable: element-sum
   - PTranspose: transpose
   - PNegation: negate"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.metal :as metal]
            [metalmatrix.impl.protocols.metal] ; Load protocol extensions
            [metalmatrix.dispatch :as dispatch])
  (:import [metalmatrix.impl.metal MetalMatrix]))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(def ^:dynamic *test-device* nil)

(defn with-metal-device
  "Fixture to ensure Metal device is available for tests."
  [f]
  (if (dispatch/metal-available?)
    (binding [*test-device* (dispatch/get-device)]
      (f))
    (println "Skipping Metal protocol tests - Metal not available")))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon.
   Default epsilon is larger (1e-4) due to float32 precision."
  ([a b] (approx= a b 1e-4))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrix-approx=
  "Check if two nested vectors (matrices) are approximately equal."
  ([a b] (matrix-approx= a b 1e-4))
  ([a b epsilon]
   (and (= (count a) (count b))
        (every? true?
                (map (fn [row-a row-b]
                       (and (= (count row-a) (count row-b))
                            (every? true? (map #(approx= %1 %2 epsilon) row-a row-b))))
                     a b)))))

(defmacro when-metal
  "Only run body if Metal is available."
  [& body]
  `(when (dispatch/metal-available?)
     ~@body))

;; =============================================================================
;; PImplementation Protocol Tests
;; =============================================================================

(deftest implementation-key-test
  (when-metal
   (testing "implementation-key returns :metal"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= :metal (mp/implementation-key m))
           "MetalMatrix implementation-key should be :metal")))))

(deftest meta-info-test
  (when-metal
   (testing "meta-info returns map with :doc"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (map? (mp/meta-info m)))
       (is (string? (:doc (mp/meta-info m))))))))

(deftest construct-matrix-test
  (when-metal
   (testing "construct-matrix from nested vectors"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/construct-matrix m [[5 6] [7 8]])]
       (is (instance? MetalMatrix result))
       (is (approx= 5.0 (mp/get-2d result 0 0)))
       (is (approx= 8.0 (mp/get-2d result 1 1)))))

   (testing "construct-matrix from scalar"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/construct-matrix m 42.0)]
       (is (instance? MetalMatrix result))
       (is (= [1 1] [(:rows result) (:cols result)]))
       (is (approx= 42.0 (mp/get-2d result 0 0)))))

   (testing "construct-matrix clones MetalMatrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/construct-matrix m m)]
       (is (instance? MetalMatrix result))
       (is (not (identical? m result)))
       (is (approx= 1.0 (mp/get-2d result 0 0)))))))

(deftest new-vector-test
  (when-metal
   (testing "new-vector creates zero column vector"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           v (mp/new-vector m 5)]
       (is (instance? MetalMatrix v))
       (is (= 5 (:rows v)))
       (is (= 1 (:cols v)))
       (is (approx= 0.0 (mp/get-2d v 0 0)))
       (is (approx= 0.0 (mp/get-2d v 4 0)))))))

(deftest new-matrix-test
  (when-metal
   (testing "new-matrix creates zero matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/new-matrix m 3 4)]
       (is (instance? MetalMatrix result))
       (is (= 3 (:rows result)))
       (is (= 4 (:cols result)))
       (is (approx= 0.0 (mp/get-2d result 0 0)))
       (is (approx= 0.0 (mp/get-2d result 2 3)))))))

(deftest new-matrix-nd-test
  (when-metal
   (testing "new-matrix-nd for 2D"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/new-matrix-nd m [3 4])]
       (is (instance? MetalMatrix result))
       (is (= 3 (:rows result)))
       (is (= 4 (:cols result)))))

   (testing "new-matrix-nd for 1D creates column vector"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/new-matrix-nd m [5])]
       (is (instance? MetalMatrix result))
       (is (= 5 (:rows result)))
       (is (= 1 (:cols result)))))

   (testing "new-matrix-nd returns nil for 3D"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (nil? (mp/new-matrix-nd m [2 3 4])))))))

(deftest supports-dimensionality-test
  (when-metal
   (testing "supports 0, 1, 2 dimensions"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (true? (mp/supports-dimensionality? m 0)))
       (is (true? (mp/supports-dimensionality? m 1)))
       (is (true? (mp/supports-dimensionality? m 2)))
       (is (false? (mp/supports-dimensionality? m 3)))))))

;; =============================================================================
;; PDimensionInfo Protocol Tests
;; =============================================================================

(deftest dimensionality-test
  (when-metal
   (testing "1x1 matrix is 0D (scalar-like)"
     (let [m (metal/->metal-matrix [[42.0]] :device *test-device*)]
       (is (= 0 (mp/dimensionality m)))))

   (testing "column vector is 1D"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)]
       (is (= 1 (mp/dimensionality m)))))

   (testing "row vector is 1D"
     (let [m (metal/->metal-matrix [[1 2 3]] :device *test-device*)]
       (is (= 1 (mp/dimensionality m)))))

   (testing "regular matrix is 2D"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= 2 (mp/dimensionality m)))))))

(deftest get-shape-test
  (when-metal
   (testing "0D shape is []"
     (let [m (metal/->metal-matrix [[42.0]] :device *test-device*)]
       (is (= [] (mp/get-shape m)))))

   (testing "column vector shape is [n]"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)]
       (is (= [3] (mp/get-shape m)))))

   (testing "row vector shape is [n]"
     (let [m (metal/->metal-matrix [[1 2 3]] :device *test-device*)]
       (is (= [3] (mp/get-shape m)))))

   (testing "matrix shape is [rows cols]"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= [2 3] (mp/get-shape m)))))))

(deftest is-scalar-test
  (when-metal
   (testing "1x1 is scalar"
     (let [m (metal/->metal-matrix [[42.0]] :device *test-device*)]
       (is (true? (mp/is-scalar? m)))))

   (testing "2x2 is not scalar"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (false? (mp/is-scalar? m)))))))

(deftest is-vector-test
  (when-metal
   (testing "column vector is vector"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)]
       (is (true? (mp/is-vector? m)))))

   (testing "row vector is vector"
     (let [m (metal/->metal-matrix [[1 2 3]] :device *test-device*)]
       (is (true? (mp/is-vector? m)))))

   (testing "matrix is not vector"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (false? (mp/is-vector? m)))))))

(deftest dimension-count-test
  (when-metal
   (testing "dimension-count for dimension 0 is rows"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= 2 (mp/dimension-count m 0)))))

   (testing "dimension-count for dimension 1 is cols"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= 3 (mp/dimension-count m 1)))))))

;; =============================================================================
;; PIndexedAccess Protocol Tests
;; =============================================================================

(deftest get-1d-test
  (when-metal
   (testing "get-1d for column vector"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)]
       (is (approx= 1.0 (mp/get-1d m 0)))
       (is (approx= 2.0 (mp/get-1d m 1)))
       (is (approx= 3.0 (mp/get-1d m 2)))))

   (testing "get-1d for row vector"
     (let [m (metal/->metal-matrix [[1 2 3]] :device *test-device*)]
       (is (approx= 1.0 (mp/get-1d m 0)))
       (is (approx= 2.0 (mp/get-1d m 1)))
       (is (approx= 3.0 (mp/get-1d m 2)))))))

(deftest get-2d-test
  (when-metal
   (testing "get-2d for matrix"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (approx= 1.0 (mp/get-2d m 0 0)))
       (is (approx= 3.0 (mp/get-2d m 0 2)))
       (is (approx= 4.0 (mp/get-2d m 1 0)))
       (is (approx= 6.0 (mp/get-2d m 1 2)))))))

(deftest get-nd-test
  (when-metal
   (testing "get-nd with 0 indices for scalar"
     (let [m (metal/->metal-matrix [[42.0]] :device *test-device*)]
       (is (approx= 42.0 (mp/get-nd m [])))))

   (testing "get-nd with 1 index for vector"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)]
       (is (approx= 2.0 (mp/get-nd m [1])))))

   (testing "get-nd with 2 indices for matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (approx= 4.0 (mp/get-nd m [1 1])))))))

;; =============================================================================
;; PIndexedSetting Protocol Tests (Immutable)
;; =============================================================================

(deftest set-1d-test
  (when-metal
   (testing "set-1d returns new matrix"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)
           result (mp/set-1d m 1 99.0)]
       (is (instance? MetalMatrix result))
       (is (not (identical? m result)))
       (is (approx= 99.0 (mp/get-1d result 1)))
        ;; Original unchanged
       (is (approx= 2.0 (mp/get-1d m 1)))))))

(deftest set-2d-test
  (when-metal
   (testing "set-2d returns new matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/set-2d m 1 1 99.0)]
       (is (instance? MetalMatrix result))
       (is (not (identical? m result)))
       (is (approx= 99.0 (mp/get-2d result 1 1)))
        ;; Original unchanged
       (is (approx= 4.0 (mp/get-2d m 1 1)))))))

(deftest set-nd-test
  (when-metal
   (testing "set-nd returns new matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/set-nd m [1 0] 99.0)]
       (is (instance? MetalMatrix result))
       (is (approx= 99.0 (mp/get-nd result [1 0])))
        ;; Original unchanged
       (is (approx= 3.0 (mp/get-nd m [1 0])))))))

(deftest is-mutable-test
  (when-metal
   (testing "MetalMatrix is mutable"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (true? (mp/is-mutable? m)))))))

;; =============================================================================
;; PIndexedSettingMutable Protocol Tests (In-place)
;; =============================================================================

(deftest set-1d!-test
  (when-metal
   (testing "set-1d! modifies in place"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)]
       (mp/set-1d! m 1 99.0)
       (is (approx= 99.0 (mp/get-1d m 1)))))))

(deftest set-2d!-test
  (when-metal
   (testing "set-2d! modifies in place"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (mp/set-2d! m 1 1 99.0)
       (is (approx= 99.0 (mp/get-2d m 1 1)))))))

(deftest set-nd!-test
  (when-metal
   (testing "set-nd! modifies in place"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (mp/set-nd! m [0 1] 99.0)
       (is (approx= 99.0 (mp/get-nd m [0 1])))))))

;; =============================================================================
;; PMatrixCloning Protocol Tests
;; =============================================================================

(deftest clone-test
  (when-metal
   (testing "clone creates independent copy"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           cloned (mp/clone m)]
       (is (instance? MetalMatrix cloned))
       (is (not (identical? m cloned)))
        ;; Modify original
       (mp/set-2d! m 0 0 99.0)
        ;; Clone should be unchanged
       (is (approx= 1.0 (mp/get-2d cloned 0 0)))))))

;; =============================================================================
;; PTypeInfo Protocol Tests
;; =============================================================================

(deftest element-type-test
  (when-metal
   (testing "element-type returns Float/TYPE for MetalMatrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= Float/TYPE (mp/element-type m)))))))

;; =============================================================================
;; PConversion Protocol Tests
;; =============================================================================

(deftest convert-to-nested-vectors-test
  (when-metal
   (testing "0D returns scalar value"
     (let [m (metal/->metal-matrix [[42.0]] :device *test-device*)]
       (is (approx= 42.0 (mp/convert-to-nested-vectors m)))))

   (testing "1D column vector returns flat vector"
     (let [m (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)
           result (mp/convert-to-nested-vectors m)]
       (is (vector? result))
       (is (= 3 (count result)))
       (is (approx= 1.0 (first result)))
       (is (approx= 3.0 (last result)))))

   (testing "1D row vector returns flat vector"
     (let [m (metal/->metal-matrix [[1 2 3]] :device *test-device*)
           result (mp/convert-to-nested-vectors m)]
       (is (vector? result))
       (is (= 3 (count result)))))

   (testing "2D matrix returns nested vectors"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/convert-to-nested-vectors m)]
       (is (vector? result))
       (is (every? vector? result))
       (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] result))))))

;; =============================================================================
;; PMatrixMultiply Protocol Tests
;; =============================================================================

(deftest matrix-multiply-test
  (when-metal
   (testing "matrix-multiply using MPS GEMM"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           result (mp/matrix-multiply a b)]
       (is (instance? MetalMatrix result))
        ;; [[1*5+2*7  1*6+2*8]   = [[19 22]
        ;;  [3*5+4*7  3*6+4*8]]     [43 50]]
       (is (approx= 19.0 (mp/get-2d result 0 0)))
       (is (approx= 22.0 (mp/get-2d result 0 1)))
       (is (approx= 43.0 (mp/get-2d result 1 0)))
       (is (approx= 50.0 (mp/get-2d result 1 1)))))

   (testing "matrix-multiply non-square"
     (let [a (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)  ; 2x3
           b (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)       ; 3x1
           result (mp/matrix-multiply a b)]
       (is (= 2 (:rows result)))
       (is (= 1 (:cols result)))
        ;; [1*1+2*2+3*3] = [14]
        ;; [4*1+5*2+6*3]   [32]
       (is (approx= 14.0 (mp/get-2d result 0 0)))
       (is (approx= 32.0 (mp/get-2d result 1 0)))))

   (testing "matrix-multiply with scalar"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/matrix-multiply m 2.0)]
       (is (approx= 2.0 (mp/get-2d result 0 0)))
       (is (approx= 8.0 (mp/get-2d result 1 1)))))))

(deftest element-multiply-test
  (when-metal
   (testing "element-multiply matrices"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           result (mp/element-multiply a b)]
       (is (instance? MetalMatrix result))
       (is (approx= 5.0 (mp/get-2d result 0 0)))   ; 1*5
       (is (approx= 12.0 (mp/get-2d result 0 1)))  ; 2*6
       (is (approx= 21.0 (mp/get-2d result 1 0)))  ; 3*7
       (is (approx= 32.0 (mp/get-2d result 1 1))))) ; 4*8

   (testing "element-multiply with scalar"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/element-multiply m 2.0)]
       (is (approx= 2.0 (mp/get-2d result 0 0)))
       (is (approx= 8.0 (mp/get-2d result 1 1)))))))

;; =============================================================================
;; PMatrixAdd Protocol Tests
;; =============================================================================

(deftest matrix-add-test
  (when-metal
   (testing "matrix-add two matrices"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           result (mp/matrix-add a b)]
       (is (instance? MetalMatrix result))
       (is (approx= 6.0 (mp/get-2d result 0 0)))
       (is (approx= 8.0 (mp/get-2d result 0 1)))
       (is (approx= 10.0 (mp/get-2d result 1 0)))
       (is (approx= 12.0 (mp/get-2d result 1 1)))))

   (testing "matrix-add with scalar"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/matrix-add m 10.0)]
       (is (approx= 11.0 (mp/get-2d result 0 0)))
       (is (approx= 14.0 (mp/get-2d result 1 1)))))))

(deftest matrix-sub-test
  (when-metal
   (testing "matrix-sub two matrices"
     (let [a (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           b (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/matrix-sub a b)]
       (is (instance? MetalMatrix result))
       (is (approx= 4.0 (mp/get-2d result 0 0)))
       (is (approx= 4.0 (mp/get-2d result 0 1)))
       (is (approx= 4.0 (mp/get-2d result 1 0)))
       (is (approx= 4.0 (mp/get-2d result 1 1)))))

   (testing "matrix-sub with scalar"
     (let [m (metal/->metal-matrix [[10 20] [30 40]] :device *test-device*)
           result (mp/matrix-sub m 5.0)]
       (is (approx= 5.0 (mp/get-2d result 0 0)))
       (is (approx= 35.0 (mp/get-2d result 1 1)))))))

;; =============================================================================
;; PMatrixAddMutable Protocol Tests
;; =============================================================================

(deftest matrix-add!-test
  (when-metal
   (testing "matrix-add! modifies in place"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)]
       (mp/matrix-add! a b)
       (is (approx= 6.0 (mp/get-2d a 0 0)))
       (is (approx= 12.0 (mp/get-2d a 1 1)))))))

(deftest matrix-sub!-test
  (when-metal
   (testing "matrix-sub! modifies in place"
     (let [a (metal/->metal-matrix [[10 20] [30 40]] :device *test-device*)
           b (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (mp/matrix-sub! a b)
       (is (approx= 9.0 (mp/get-2d a 0 0)))
       (is (approx= 36.0 (mp/get-2d a 1 1)))))))

;; =============================================================================
;; PMatrixScaling Protocol Tests
;; =============================================================================

(deftest scale-test
  (when-metal
   (testing "scale matrix by scalar"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/scale m 2.0)]
       (is (instance? MetalMatrix result))
       (is (approx= 2.0 (mp/get-2d result 0 0)))
       (is (approx= 4.0 (mp/get-2d result 0 1)))
       (is (approx= 6.0 (mp/get-2d result 1 0)))
       (is (approx= 8.0 (mp/get-2d result 1 1)))))

   (testing "scale by negative"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/scale m -1.0)]
       (is (approx= -1.0 (mp/get-2d result 0 0)))
       (is (approx= -4.0 (mp/get-2d result 1 1)))))))

(deftest pre-scale-test
  (when-metal
   (testing "pre-scale is same as scale (commutative)"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/pre-scale m 3.0)]
       (is (approx= 3.0 (mp/get-2d result 0 0)))
       (is (approx= 12.0 (mp/get-2d result 1 1)))))))

;; =============================================================================
;; PMatrixMutableScaling Protocol Tests
;; =============================================================================

(deftest scale!-test
  (when-metal
   (testing "scale! modifies in place"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (mp/scale! m 2.0)
       (is (approx= 2.0 (mp/get-2d m 0 0)))
       (is (approx= 8.0 (mp/get-2d m 1 1)))))))

;; =============================================================================
;; PSummable Protocol Tests
;; =============================================================================

(deftest element-sum-test
  (when-metal
   (testing "element-sum of matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (approx= 10.0 (mp/element-sum m)))))

   (testing "element-sum of zeros"
     (let [m (metal/zeros 3 3 :device *test-device*)]
       (is (approx= 0.0 (mp/element-sum m)))))

   (testing "element-sum of ones"
     (let [m (metal/ones 3 3 :device *test-device*)]
       (is (approx= 9.0 (mp/element-sum m)))))))

;; =============================================================================
;; PTranspose Protocol Tests
;; =============================================================================

(deftest transpose-test
  (when-metal
   (testing "transpose square matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (mp/transpose m)]
       (is (instance? MetalMatrix result))
       (is (= 2 (:rows result)))
       (is (= 2 (:cols result)))
       (is (approx= 1.0 (mp/get-2d result 0 0)))
       (is (approx= 3.0 (mp/get-2d result 0 1)))
       (is (approx= 2.0 (mp/get-2d result 1 0)))
       (is (approx= 4.0 (mp/get-2d result 1 1)))))

   (testing "transpose non-square matrix"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)
           result (mp/transpose m)]
       (is (= 3 (:rows result)))
       (is (= 2 (:cols result)))
       (is (approx= 1.0 (mp/get-2d result 0 0)))
       (is (approx= 4.0 (mp/get-2d result 0 1)))
       (is (approx= 2.0 (mp/get-2d result 1 0)))
       (is (approx= 5.0 (mp/get-2d result 1 1)))
       (is (approx= 3.0 (mp/get-2d result 2 0)))
       (is (approx= 6.0 (mp/get-2d result 2 1)))))))

;; =============================================================================
;; PNegation Protocol Tests
;; =============================================================================

(deftest negate-test
  (when-metal
   (testing "negate matrix"
     (let [m (metal/->metal-matrix [[1 -2] [-3 4]] :device *test-device*)
           result (mp/negate m)]
       (is (instance? MetalMatrix result))
       (is (approx= -1.0 (mp/get-2d result 0 0)))
       (is (approx= 2.0 (mp/get-2d result 0 1)))
       (is (approx= 3.0 (mp/get-2d result 1 0)))
       (is (approx= -4.0 (mp/get-2d result 1 1)))))))

;; =============================================================================
;; PMatrixDivide Protocol Tests
;; =============================================================================

(deftest element-divide-test
  (when-metal
   (testing "element-divide unary (reciprocal)"
     (let [m (metal/->metal-matrix [[2 4] [5 10]] :device *test-device*)
           result (mp/element-divide m)]
       (is (approx= 0.5 (mp/get-2d result 0 0)))
       (is (approx= 0.25 (mp/get-2d result 0 1)))
       (is (approx= 0.2 (mp/get-2d result 1 0)))
       (is (approx= 0.1 (mp/get-2d result 1 1)))))

   (testing "element-divide by scalar"
     (let [m (metal/->metal-matrix [[10 20] [30 40]] :device *test-device*)
           result (mp/element-divide m 10.0)]
       (is (approx= 1.0 (mp/get-2d result 0 0)))
       (is (approx= 4.0 (mp/get-2d result 1 1)))))

   (testing "element-divide matrices"
     (let [a (metal/->metal-matrix [[10 20] [30 40]] :device *test-device*)
           b (metal/->metal-matrix [[2 4] [5 8]] :device *test-device*)
           result (mp/element-divide a b)]
       (is (approx= 5.0 (mp/get-2d result 0 0)))
       (is (approx= 5.0 (mp/get-2d result 0 1)))
       (is (approx= 6.0 (mp/get-2d result 1 0)))
       (is (approx= 5.0 (mp/get-2d result 1 1)))))))

;; =============================================================================
;; PMatrixProducts Protocol Tests
;; =============================================================================

(deftest inner-product-test
  (when-metal
   (testing "inner product (dot product)"
     (let [a (metal/->metal-matrix [[1] [2] [3]] :device *test-device*)
           b (metal/->metal-matrix [[4] [5] [6]] :device *test-device*)]
        ;; 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
       (is (approx= 32.0 (mp/inner-product a b)))))))

(deftest outer-product-test
  (when-metal
   (testing "outer product"
     (let [a (metal/->metal-matrix [[1] [2]] :device *test-device*)
           b (metal/->metal-matrix [[3] [4]] :device *test-device*)
           result (mp/outer-product a b)]
        ;; [[1*3 1*4]   = [[3 4]
        ;;  [2*3 2*4]]     [6 8]]
       (is (= 2 (:rows result)))
       (is (= 2 (:cols result)))
       (is (approx= 3.0 (mp/get-2d result 0 0)))
       (is (approx= 4.0 (mp/get-2d result 0 1)))
       (is (approx= 6.0 (mp/get-2d result 1 0)))
       (is (approx= 8.0 (mp/get-2d result 1 1)))))))

;; =============================================================================
;; PMatrixEquality Protocol Tests
;; =============================================================================

(deftest matrix-equals-test
  (when-metal
   (testing "equal matrices"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (true? (mp/matrix-equals a b)))))

   (testing "unequal matrices"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[1 2] [3 5]] :device *test-device*)]
       (is (false? (mp/matrix-equals a b)))))))

;; =============================================================================
;; PDoubleArrayOutput Protocol Tests
;; =============================================================================

(deftest to-double-array-test
  (when-metal
   (testing "to-double-array returns flat array"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           arr (mp/to-double-array m)]
       (is (= (type arr) (Class/forName "[D")))
       (is (= 4 (alength arr)))
       (is (approx= 1.0 (aget arr 0)))
       (is (approx= 2.0 (aget arr 1)))
       (is (approx= 3.0 (aget arr 2)))
       (is (approx= 4.0 (aget arr 3)))))))

(deftest as-double-array-test
  (when-metal
   (testing "as-double-array returns nil (no mutable view)"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (nil? (mp/as-double-array m)))))))

;; =============================================================================
;; PZeroDimensionAccess Protocol Tests
;; =============================================================================

(deftest get-0d-test
  (when-metal
   (testing "get-0d returns scalar value"
     (let [m (metal/->metal-matrix [[42.0]] :device *test-device*)]
       (is (approx= 42.0 (mp/get-0d m)))))))

(deftest set-0d!-test
  (when-metal
   (testing "set-0d! modifies single element"
     (let [m (metal/->metal-matrix [[1.0]] :device *test-device*)]
       (mp/set-0d! m 99.0)
       (is (approx= 99.0 (mp/get-0d m)))))))

;; =============================================================================
;; Integration with core.matrix API
;; =============================================================================

(deftest core-matrix-api-integration
  (when-metal
   (testing "m/matrix creates MetalMatrix via construct-matrix"
      ;; Note: This requires registration of :metal implementation
      ;; For now, test that protocols work via direct protocol calls
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= :metal (mp/implementation-key m)))))

   (testing "Operations work through core.matrix functions"
     (let [a (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           b (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)]
        ;; Test that mp/ protocol functions work
       (is (approx= 6.0 (mp/get-2d (mp/matrix-add a b) 0 0)))))))

;; =============================================================================
;; Large Matrix GEMM Test
;; =============================================================================

(deftest large-matrix-gemm-test
  (when-metal
   (testing "GEMM with 64x64 matrices"
     (let [;; Create two 64x64 identity matrices
           a (metal/identity-matrix 64 :device *test-device*)
           b (metal/identity-matrix 64 :device *test-device*)
           result (mp/matrix-multiply a b)]
        ;; I * I = I
       (is (= 64 (:rows result)))
       (is (= 64 (:cols result)))
        ;; Check diagonal elements are 1
       (doseq [i (range 64)]
         (is (approx= 1.0 (mp/get-2d result i i))
             (str "Diagonal element (" i "," i ") should be 1")))
        ;; Check some off-diagonal elements are 0
       (is (approx= 0.0 (mp/get-2d result 0 1)))
       (is (approx= 0.0 (mp/get-2d result 63 62)))))))
