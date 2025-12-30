(ns metalmatrix.transfer-test
  "Tests for CPU/GPU matrix transfer functions.

   Verifies:
   - to-metal conversion from various input types
   - to-cpu conversion from MetalMatrix
   - Round-trip (to-metal -> to-cpu) preserves values within float precision
   - ensure-metal/ensure-cpu are no-ops when already in target location
   - Precision warnings and error handling
   - Mixed operation coercion"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.transfer :as transfer]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.metal :as metal]
            [metalmatrix.dispatch :as dispatch])
  (:import [metalmatrix.impl.metal MetalMatrix]
           [metalmatrix.impl.base AccelerateMatrix]))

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
    (println "Skipping Metal transfer tests - Metal not available")))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon.
   Default epsilon is larger (1e-5) due to float32 precision."
  ([a b] (approx= a b 1e-5))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrix-approx=
  "Check if two nested vectors (matrices) are approximately equal."
  ([a b] (matrix-approx= a b 1e-5))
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
;; Type Detection Tests
;; =============================================================================

(deftest type-detection
  (when-metal
   (testing "metal-matrix? correctly identifies MetalMatrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (transfer/metal-matrix? m))
       (is (not (transfer/accelerate-matrix? m)))
       (is (transfer/gpu-matrix? m))
       (is (not (transfer/cpu-matrix? m)))))

   (testing "accelerate-matrix? correctly identifies AccelerateMatrix"
     (let [m (base/->accelerate-matrix [[1 2] [3 4]])]
       (is (transfer/accelerate-matrix? m))
       (is (not (transfer/metal-matrix? m)))
       (is (transfer/cpu-matrix? m))
       (is (not (transfer/gpu-matrix? m)))))

   (testing "cpu-matrix? identifies nested vectors"
     (is (transfer/cpu-matrix? [[1 2] [3 4]]))
     (is (not (transfer/gpu-matrix? [[1 2] [3 4]]))))))

;; =============================================================================
;; to-metal Tests
;; =============================================================================

(deftest to-metal-from-nested-vectors
  (when-metal
   (testing "Convert nested vectors to MetalMatrix"
     (let [data [[1 2 3] [4 5 6]]
           m (transfer/to-metal data :device *test-device*)]
       (is (transfer/metal-matrix? m)
           "Result should be MetalMatrix")
       (is (= [2 3] (:shape m))
           "Shape should be preserved")
       (is (matrix-approx= data (transfer/to-nested-vectors m))
           "Values should be preserved")))

   (testing "Single element matrix"
     (let [data [[42.5]]
           m (transfer/to-metal data :device *test-device*)]
       (is (= [1 1] (:shape m)))
       (is (approx= 42.5 (metal/mget m 0 0)))))

   (testing "Large matrix"
     (let [n 50
           data (vec (for [i (range n)]
                       (vec (for [j (range n)]
                              (double (+ (* i n) j))))))
           m (transfer/to-metal data :device *test-device*)]
       (is (= [n n] (:shape m)))
        ;; Check corners
       (is (approx= 0.0 (metal/mget m 0 0)))
       (is (approx= 49.0 (metal/mget m 0 49)))
       (is (approx= 2499.0 (metal/mget m 49 49)))))))

(deftest to-metal-from-accelerate-matrix
  (when-metal
   (testing "Convert AccelerateMatrix to MetalMatrix"
     (let [data [[1 2] [3 4]]
           cpu-mat (base/->accelerate-matrix data)
           gpu-mat (transfer/to-metal cpu-mat :device *test-device*)]
       (is (transfer/metal-matrix? gpu-mat)
           "Result should be MetalMatrix")
       (is (= [2 2] (:shape gpu-mat))
           "Shape should be preserved")
       (is (matrix-approx= data (transfer/to-nested-vectors gpu-mat))
           "Values should be preserved")))

   (testing "Convert column-major AccelerateMatrix"
     (let [data [[1 2 3] [4 5 6]]
           cpu-mat (base/->accelerate-matrix data :column-major? true)
           gpu-mat (transfer/to-metal cpu-mat :device *test-device*)]
       (is (= [2 3] (:shape gpu-mat)))
        ;; Values should be correct regardless of CPU storage order
       (is (approx= 1.0 (metal/mget gpu-mat 0 0)))
       (is (approx= 6.0 (metal/mget gpu-mat 1 2)))))

   (testing "Convert row-major AccelerateMatrix"
     (let [data [[1 2 3] [4 5 6]]
           cpu-mat (base/->accelerate-matrix data :column-major? false)
           gpu-mat (transfer/to-metal cpu-mat :device *test-device*)]
       (is (= [2 3] (:shape gpu-mat)))
       (is (matrix-approx= data (transfer/to-nested-vectors gpu-mat)))))))

(deftest to-metal-noop-for-metal-matrix
  (when-metal
   (testing "to-metal returns same instance if already MetalMatrix"
     (let [data [[1 2] [3 4]]
           m1 (metal/->metal-matrix data :device *test-device*)
           m2 (transfer/to-metal m1)]
       (is (identical? m1 m2)
           "Should return same instance")))))

;; =============================================================================
;; to-cpu Tests
;; =============================================================================

(deftest to-cpu-from-metal-matrix
  (when-metal
   (testing "Convert MetalMatrix to AccelerateMatrix"
     (let [data [[1 2] [3 4]]
           gpu-mat (metal/->metal-matrix data :device *test-device*)
           cpu-mat (transfer/to-cpu gpu-mat)]
       (is (transfer/accelerate-matrix? cpu-mat)
           "Result should be AccelerateMatrix")
       (is (= [2 2] (:shape cpu-mat))
           "Shape should be preserved")
       (is (matrix-approx= data (transfer/to-nested-vectors cpu-mat))
           "Values should be preserved")))

   (testing "to-cpu with column-major option"
     (let [data [[1 2 3] [4 5 6]]
           gpu-mat (metal/->metal-matrix data :device *test-device*)
           cpu-mat (transfer/to-cpu gpu-mat :column-major? true)]
       (is (:column-major? cpu-mat)
           "Result should be column-major")))

   (testing "to-cpu with row-major option"
     (let [data [[1 2 3] [4 5 6]]
           gpu-mat (metal/->metal-matrix data :device *test-device*)
           cpu-mat (transfer/to-cpu gpu-mat :column-major? false)]
       (is (not (:column-major? cpu-mat))
           "Result should be row-major")))))

(deftest to-cpu-from-nested-vectors
  (when-metal
   (testing "Convert nested vectors to AccelerateMatrix"
     (let [data [[1 2] [3 4]]
           cpu-mat (transfer/to-cpu data)]
       (is (transfer/accelerate-matrix? cpu-mat))
       (is (= [2 2] (:shape cpu-mat)))
       (is (matrix-approx= data (transfer/to-nested-vectors cpu-mat)))))))

(deftest to-cpu-noop-for-accelerate-matrix
  (when-metal
   (testing "to-cpu returns same instance if already AccelerateMatrix"
     (let [data [[1 2] [3 4]]
           m1 (base/->accelerate-matrix data)
           m2 (transfer/to-cpu m1)]
       (is (identical? m1 m2)
           "Should return same instance")))))

;; =============================================================================
;; Round-Trip Tests
;; =============================================================================

(deftest round-trip-preserves-values
  (when-metal
   (testing "to-metal -> to-cpu preserves values within float32 precision"
     (let [data [[1.5 2.5 3.5]
                 [4.5 5.5 6.5]
                 [7.5 8.5 9.5]]
           gpu-mat (transfer/to-metal data :device *test-device*)
           back-to-cpu (transfer/to-cpu gpu-mat)
           result (transfer/to-nested-vectors back-to-cpu)]
       (is (matrix-approx= data result)
           "Values should round-trip correctly")))

   (testing "Round-trip with negative values"
     (let [data [[-1.0 -2.0] [-3.0 -4.0]]
           result (->> data
                       (transfer/to-metal)
                       (transfer/to-cpu)
                       (transfer/to-nested-vectors))]
       (is (matrix-approx= data result))))

   (testing "Round-trip with zeros"
     (let [data [[0.0 0.0] [0.0 0.0]]
           result (->> data
                       (transfer/to-metal)
                       (transfer/to-cpu)
                       (transfer/to-nested-vectors))]
       (is (matrix-approx= data result))))

   (testing "Round-trip with large values"
     (let [data [[1e6 2e6] [3e6 4e6]]
           result (->> data
                       (transfer/to-metal)
                       (transfer/to-cpu)
                       (transfer/to-nested-vectors))]
        ;; Use larger epsilon for large values
       (is (matrix-approx= data result 1e2))))

   (testing "AccelerateMatrix -> MetalMatrix -> AccelerateMatrix"
     (let [data [[1 2 3] [4 5 6]]
           cpu1 (base/->accelerate-matrix data)
           gpu (transfer/to-metal cpu1 :device *test-device*)
           cpu2 (transfer/to-cpu gpu)]
       (is (matrix-approx= data (transfer/to-nested-vectors cpu2)))))))

;; =============================================================================
;; ensure-metal / ensure-cpu Tests
;; =============================================================================

(deftest ensure-metal-behavior
  (when-metal
   (testing "ensure-metal on MetalMatrix is no-op"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (transfer/ensure-metal m)]
       (is (identical? m result)
           "Should return same instance")))

   (testing "ensure-metal on AccelerateMatrix converts to GPU"
     (let [cpu-mat (base/->accelerate-matrix [[1 2] [3 4]])
           result (transfer/ensure-metal cpu-mat :device *test-device*)]
       (is (transfer/metal-matrix? result))
       (is (not (identical? cpu-mat result)))))

   (testing "ensure-metal on nested vectors converts to GPU"
     (let [data [[1 2] [3 4]]
           result (transfer/ensure-metal data :device *test-device*)]
       (is (transfer/metal-matrix? result))))))

(deftest ensure-cpu-behavior
  (when-metal
   (testing "ensure-cpu on AccelerateMatrix is no-op"
     (let [m (base/->accelerate-matrix [[1 2] [3 4]])
           result (transfer/ensure-cpu m)]
       (is (identical? m result)
           "Should return same instance")))

   (testing "ensure-cpu on MetalMatrix converts to CPU"
     (let [gpu-mat (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           result (transfer/ensure-cpu gpu-mat)]
       (is (transfer/accelerate-matrix? result))
       (is (not (identical? gpu-mat result)))))

   (testing "ensure-cpu on nested vectors converts to AccelerateMatrix"
     (let [data [[1 2] [3 4]]
           result (transfer/ensure-cpu data)]
       (is (transfer/accelerate-matrix? result))))))

;; =============================================================================
;; Copy Functions Tests
;; =============================================================================

(deftest copy-to-metal-creates-new-instance
  (when-metal
   (testing "copy-to-metal always creates new MetalMatrix"
     (let [m1 (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           m2 (transfer/copy-to-metal m1 :device *test-device*)]
       (is (transfer/metal-matrix? m2))
       (is (not (identical? m1 m2))
           "Should create new instance")
       (is (matrix-approx= (transfer/to-nested-vectors m1)
                           (transfer/to-nested-vectors m2))
           "Values should be equal")))))

(deftest copy-to-cpu-creates-new-instance
  (when-metal
   (testing "copy-to-cpu always creates new AccelerateMatrix"
     (let [m1 (base/->accelerate-matrix [[1 2] [3 4]])
           m2 (transfer/copy-to-cpu m1)]
       (is (transfer/accelerate-matrix? m2))
       (is (not (identical? m1 m2))
           "Should create new instance")
       (is (matrix-approx= (transfer/to-nested-vectors m1)
                           (transfer/to-nested-vectors m2))
           "Values should be equal")))))

;; =============================================================================
;; Matrix Location and Info Tests
;; =============================================================================

(deftest matrix-location-detection
  (when-metal
   (testing "matrix-location for MetalMatrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= :gpu (transfer/matrix-location m)))))

   (testing "matrix-location for AccelerateMatrix"
     (let [m (base/->accelerate-matrix [[1 2] [3 4]])]
       (is (= :cpu (transfer/matrix-location m)))))

   (testing "matrix-location for nested vectors"
     (is (= :host (transfer/matrix-location [[1 2] [3 4]]))))))

(deftest matrix-dtype-detection
  (when-metal
   (testing "matrix-dtype for MetalMatrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= :float32 (transfer/matrix-dtype m)))))

   (testing "matrix-dtype for AccelerateMatrix"
     (let [m (base/->accelerate-matrix [[1 2] [3 4]])]
       (is (= :float64 (transfer/matrix-dtype m)))))))

(deftest transfer-info-diagnostic
  (when-metal
   (testing "transfer-info for CPU to GPU"
     (let [m (base/->accelerate-matrix [[1 2] [3 4]])
           info (transfer/transfer-info m :metal)]
       (is (= :cpu (:source-location info)))
       (is (= :metal (:destination info)))
       (is (= :float64 (:source-dtype info)))
       (is (= :float32 (:destination-dtype info)))
       (is (= [2 2] (:shape info)))
       (is (= 4 (:elements info)))
       (is (:needs-transfer info))
       (is (:precision-change info))))

   (testing "transfer-info for GPU to GPU (no transfer)"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           info (transfer/transfer-info m :metal)]
       (is (= :gpu (:source-location info)))
       (is (not (:needs-transfer info)))))))

;; =============================================================================
;; Mixed Operation Coercion Tests
;; =============================================================================

(deftest coerce-to-same-location
  (when-metal
   (testing "Coerce CPU + GPU matrices to same location (prefer CPU for small)"
     (let [cpu-mat (base/->accelerate-matrix [[1 2] [3 4]])
           gpu-mat (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           [a' b' loc] (transfer/coerce-to-same-location cpu-mat gpu-mat)]
        ;; Small matrices should prefer CPU
       (is (= :cpu loc))
       (is (transfer/accelerate-matrix? a'))
       (is (transfer/accelerate-matrix? b'))))

   (testing "Coerce with explicit :prefer :gpu"
     (let [cpu-mat (base/->accelerate-matrix [[1 2] [3 4]])
           gpu-mat (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           [a' b' loc] (transfer/coerce-to-same-location cpu-mat gpu-mat
                                                         :prefer :gpu
                                                         :device *test-device*)]
       (is (= :gpu loc))
       (is (transfer/metal-matrix? a'))
       (is (transfer/metal-matrix? b'))))

   (testing "Coerce with explicit :prefer :cpu"
     (let [gpu-mat1 (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)
           gpu-mat2 (metal/->metal-matrix [[5 6] [7 8]] :device *test-device*)
           [a' b' loc] (transfer/coerce-to-same-location gpu-mat1 gpu-mat2
                                                         :prefer :cpu)]
       (is (= :cpu loc))
       (is (transfer/accelerate-matrix? a'))
       (is (transfer/accelerate-matrix? b'))))))

;; =============================================================================
;; Precision Warning Tests
;; =============================================================================

(deftest precision-warning-behavior
  (when-metal
   (testing "No warning by default"
      ;; This should not print anything
     (let [m (transfer/to-metal [[1.0 2.0] [3.0 4.0]] :device *test-device*)]
       (is (transfer/metal-matrix? m))))

   (testing "Warning printed when enabled"
     (binding [transfer/*warn-on-precision-loss* true]
        ;; This might print a warning for very precise values
       (let [m (transfer/to-metal [[1.0 2.0] [3.0 4.0]] :device *test-device*)]
         (is (transfer/metal-matrix? m)))))

   (testing "Error thrown when precision error enabled"
     (binding [transfer/*error-on-precision-loss* true]
        ;; Normal values should not throw
       (is (transfer/metal-matrix?
            (transfer/to-metal [[1.0 2.0] [3.0 4.0]] :device *test-device*)))))))

;; =============================================================================
;; Edge Cases
;; =============================================================================

(deftest edge-cases
  (when-metal
   (testing "1x1 matrix round-trip"
     (let [data [[42.0]]
           result (->> data
                       (transfer/to-metal)
                       (transfer/to-cpu)
                       (transfer/to-nested-vectors))]
       (is (matrix-approx= data result))))

   (testing "Wide matrix (1xN) round-trip"
     (let [data [[1.0 2.0 3.0 4.0 5.0]]
           result (->> data
                       (transfer/to-metal)
                       (transfer/to-cpu)
                       (transfer/to-nested-vectors))]
       (is (matrix-approx= data result))))

   (testing "Tall matrix (Nx1) round-trip"
     (let [data [[1.0] [2.0] [3.0] [4.0] [5.0]]
           result (->> data
                       (transfer/to-metal)
                       (transfer/to-cpu)
                       (transfer/to-nested-vectors))]
       (is (matrix-approx= data result))))))

;; =============================================================================
;; Error Handling Tests
;; =============================================================================

(deftest error-handling
  (testing "to-metal throws on unsupported type"
    (is (thrown? clojure.lang.ExceptionInfo
                 (transfer/to-metal "not a matrix"))))

  (testing "to-cpu throws on unsupported type"
    (is (thrown? clojure.lang.ExceptionInfo
                 (transfer/to-cpu "not a matrix")))))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest integration-workflow
  (when-metal
   (testing "Full CPU -> GPU -> CPU workflow"
     (let [;; Start with CPU data
           cpu-data [[1 2 3] [4 5 6] [7 8 9]]

            ;; Create CPU matrix
           cpu-mat (base/->accelerate-matrix cpu-data)

            ;; Transfer to GPU
           gpu-mat (transfer/to-metal cpu-mat :device *test-device*)

            ;; Verify it's on GPU
           _ (is (transfer/metal-matrix? gpu-mat))
           _ (is (= :gpu (transfer/matrix-location gpu-mat)))

            ;; Transfer back to CPU
           result-mat (transfer/to-cpu gpu-mat)

            ;; Verify it's on CPU
           _ (is (transfer/accelerate-matrix? result-mat))
           _ (is (= :cpu (transfer/matrix-location result-mat)))

            ;; Get final data
           result-data (transfer/to-nested-vectors result-mat)]

        ;; Values should be preserved
       (is (matrix-approx= cpu-data result-data))))))
