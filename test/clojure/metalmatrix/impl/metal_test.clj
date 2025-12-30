(ns metalmatrix.impl.metal-test
  "Tests for MetalMatrix deftype in metalmatrix.impl.metal.

   Verifies:
   - Matrix construction from nested vectors
   - Element access via mget/mset!
   - ILookup protocol implementation
   - Seqable protocol implementation
   - Factory functions (zeros, ones, identity-matrix)
   - CPU cache behavior
   - Shape and size properties
   - Row-major storage order
   - Float32 precision handling"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.impl.metal :as metal]
            [metalmatrix.dispatch :as dispatch])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]
           [metalmatrix.impl.metal MetalMatrix]))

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
    (println "Skipping Metal tests - Metal not available")))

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
;; Metal Availability Tests
;; =============================================================================

(deftest metal-availability
  (testing "Metal device is available on this system"
    ;; This test passes if Metal is available or skips gracefully if not
    (if (dispatch/metal-available?)
      (do
        (is (some? (dispatch/get-device))
            "Should have a Metal device")
        (is (some? (dispatch/get-queue))
            "Should have a command queue"))
      (println "Metal not available - skipping Metal availability test"))))

;; =============================================================================
;; Matrix Construction from Nested Vectors
;; =============================================================================

(deftest construction-from-nested-vectors
  (when-metal
   (testing "Create 2x2 matrix from [[1 2] [3 4]]"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= [2 2] (:shape m))
           "Shape should be [2 2]")
       (is (= 2 (:rows m))
           "Should have 2 rows")
       (is (= 2 (:cols m))
           "Should have 2 columns")
       (is (approx= 1.0 (metal/mget m 0 0))
           "Element at (0,0) should be 1")
       (is (approx= 2.0 (metal/mget m 0 1))
           "Element at (0,1) should be 2")
       (is (approx= 3.0 (metal/mget m 1 0))
           "Element at (1,0) should be 3")
       (is (approx= 4.0 (metal/mget m 1 1))
           "Element at (1,1) should be 4")))

   (testing "Create 1x1 matrix (single element)"
     (let [m (metal/->metal-matrix [[42.5]] :device *test-device*)]
       (is (= [1 1] (:shape m))
           "Shape should be [1 1]")
       (is (approx= 42.5 (metal/mget m 0 0))
           "Single element should be 42.5")))

   (testing "Create 3x3 matrix"
     (let [m (metal/->metal-matrix [[1 2 3]
                                    [4 5 6]
                                    [7 8 9]] :device *test-device*)]
       (is (= [3 3] (:shape m))
           "Shape should be [3 3]")
       (is (= 9 (:size m))
           "Size should be 9")
       (is (approx= 5.0 (metal/mget m 1 1))
           "Center element should be 5")))

   (testing "Create non-square matrix 2x3"
     (let [m (metal/->metal-matrix [[1 2 3]
                                    [4 5 6]] :device *test-device*)]
       (is (= [2 3] (:shape m))
           "Shape should be [2 3]")
       (is (= 6 (:size m))
           "Size should be 6")
       (is (approx= 1.0 (metal/mget m 0 0)))
       (is (approx= 3.0 (metal/mget m 0 2)))
       (is (approx= 6.0 (metal/mget m 1 2)))))

   (testing "Create non-square matrix 3x2"
     (let [m (metal/->metal-matrix [[1 2]
                                    [3 4]
                                    [5 6]] :device *test-device*)]
       (is (= [3 2] (:shape m))
           "Shape should be [3 2]")
       (is (= 6 (:size m))
           "Size should be 6")
       (is (approx= 5.0 (metal/mget m 2 0)))
       (is (approx= 6.0 (metal/mget m 2 1)))))

   (testing "Create matrix with negative values"
     (let [m (metal/->metal-matrix [[-1 -2] [-3 -4]] :device *test-device*)]
       (is (approx= -1.0 (metal/mget m 0 0)))
       (is (approx= -4.0 (metal/mget m 1 1)))))

   (testing "Create matrix with floating point values"
     (let [m (metal/->metal-matrix [[1.5 2.5] [3.5 4.5]] :device *test-device*)]
       (is (approx= 1.5 (metal/mget m 0 0)))
       (is (approx= 4.5 (metal/mget m 1 1)))))))

;; =============================================================================
;; ILookup Protocol Tests
;; =============================================================================

(deftest ilookup-access
  (when-metal
   (testing "ILookup access for :rows"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= 2 (:rows m)))
       (is (= 2 (get m :rows)))))

   (testing "ILookup access for :cols"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= 3 (:cols m)))
       (is (= 3 (get m :cols)))))

   (testing "ILookup access for :shape"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= [2 3] (:shape m)))
       (is (= [2 3] (get m :shape)))))

   (testing "ILookup access for :size"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= 6 (:size m)))
       (is (= 6 (get m :size)))))

   (testing "ILookup access for :buffer"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (some? (:buffer m))
           "Buffer should be accessible")
       (is (instance? MemorySegment (:buffer m))
           "Buffer should be a MemorySegment")))

   (testing "ILookup access for :device"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (some? (:device m))
           "Device should be accessible")))

   (testing "ILookup access for :row-major?"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (true? (:row-major? m))
           "MetalMatrix is always row-major")))

   (testing "ILookup access for :dtype"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= :float32 (:dtype m))
           "MetalMatrix uses float32")))

   (testing "ILookup access for :row-bytes"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (pos? (:row-bytes m))
           "Row bytes should be positive")
       (is (zero? (mod (:row-bytes m) 256))
           "Row bytes should be 256-byte aligned")))

   (testing "ILookup with not-found value"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (is (= :default (get m :nonexistent :default))
           "Should return not-found for unknown keys")
       (is (nil? (get m :nonexistent))
           "Should return nil for unknown keys without default")))))

;; =============================================================================
;; Seqable Protocol Tests
;; =============================================================================

(deftest seqable-seq-returns-nested-vectors
  (when-metal
   (testing "seq returns correct nested vectors for 2x2 matrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (let [result (seq m)]
         (is (some? result)
             "seq should return non-nil")
         (is (= 2 (count result))
             "Should have 2 rows")
         (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] result)
             "seq should return correct nested vectors"))))

   (testing "seq returns correct nested vectors for 3x3 matrix"
     (let [m (metal/->metal-matrix [[1 2 3]
                                    [4 5 6]
                                    [7 8 9]] :device *test-device*)]
       (let [result (seq m)]
         (is (= 3 (count result)))
         (is (matrix-approx= [[1.0 2.0 3.0]
                              [4.0 5.0 6.0]
                              [7.0 8.0 9.0]] result)))))

   (testing "seq returns correct nested vectors for non-square matrix"
     (let [m (metal/->metal-matrix [[1 2 3 4]
                                    [5 6 7 8]] :device *test-device*)]
       (let [result (seq m)]
         (is (= 2 (count result)))
         (is (= 4 (count (first result))))
         (is (matrix-approx= [[1.0 2.0 3.0 4.0]
                              [5.0 6.0 7.0 8.0]] result)))))

   (testing "matrix->nested-vectors returns vector of vectors"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (let [result (metal/matrix->nested-vectors m)]
         (is (vector? result)
             "Result should be a vector")
         (is (every? vector? result)
             "Each row should be a vector")
         (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] result)))))))

;; =============================================================================
;; Factory Functions Tests
;; =============================================================================

(deftest zeros-factory-function
  (when-metal
   (testing "zeros creates all-zero matrix"
     (let [m (metal/zeros 3 4 :device *test-device*)]
       (is (= [3 4] (:shape m)))
       (is (= 12 (:size m)))
       (is (approx= 0.0 (metal/mget m 0 0)))
       (is (approx= 0.0 (metal/mget m 2 3)))
       (is (every? #(approx= 0.0 %)
                   (flatten (seq m)))
           "All elements should be 0")))

   (testing "zeros creates correct row-bytes alignment"
     (let [m (metal/zeros 2 3 :device *test-device*)]
       (is (zero? (mod (:row-bytes m) 256))
           "Row bytes should be 256-byte aligned")))))

(deftest ones-factory-function
  (when-metal
   (testing "ones creates all-one matrix"
     (let [m (metal/ones 3 4 :device *test-device*)]
       (is (= [3 4] (:shape m)))
       (is (approx= 1.0 (metal/mget m 0 0)))
       (is (approx= 1.0 (metal/mget m 2 3)))
       (is (every? #(approx= 1.0 %)
                   (flatten (seq m)))
           "All elements should be 1")))

   (testing "ones creates correct row-bytes alignment"
     (let [m (metal/ones 2 3 :device *test-device*)]
       (is (zero? (mod (:row-bytes m) 256))
           "Row bytes should be 256-byte aligned")))))

(deftest identity-matrix-factory-function
  (when-metal
   (testing "identity-matrix creates correct diagonal"
     (let [m (metal/identity-matrix 3 :device *test-device*)]
       (is (= [3 3] (:shape m)))
        ;; Diagonal should be 1
       (is (approx= 1.0 (metal/mget m 0 0)))
       (is (approx= 1.0 (metal/mget m 1 1)))
       (is (approx= 1.0 (metal/mget m 2 2)))
        ;; Off-diagonal should be 0
       (is (approx= 0.0 (metal/mget m 0 1)))
       (is (approx= 0.0 (metal/mget m 0 2)))
       (is (approx= 0.0 (metal/mget m 1 0)))
       (is (approx= 0.0 (metal/mget m 1 2)))
       (is (approx= 0.0 (metal/mget m 2 0)))
       (is (approx= 0.0 (metal/mget m 2 1)))))

   (testing "identity-matrix with size 1"
     (let [m (metal/identity-matrix 1 :device *test-device*)]
       (is (= [1 1] (:shape m)))
       (is (approx= 1.0 (metal/mget m 0 0)))))

   (testing "identity-matrix with larger size"
     (let [m (metal/identity-matrix 5 :device *test-device*)]
       (is (= [5 5] (:shape m)))
       (doseq [i (range 5)]
         (doseq [j (range 5)]
           (if (= i j)
             (is (approx= 1.0 (metal/mget m i j))
                 (str "Diagonal element (" i "," j ") should be 1"))
             (is (approx= 0.0 (metal/mget m i j))
                 (str "Off-diagonal element (" i "," j ") should be 0")))))))))

;; =============================================================================
;; mset! Mutation Tests
;; =============================================================================

(deftest mset-mutation
  (when-metal
   (testing "mset! modifies single element"
     (let [m (metal/zeros 2 2 :device *test-device*)]
       (metal/mset! m 0 0 42.0)
       (is (approx= 42.0 (metal/mget m 0 0))
           "Modified element should be 42.0")
       (is (approx= 0.0 (metal/mget m 0 1))
           "Other elements should remain 0")
       (is (approx= 0.0 (metal/mget m 1 0)))
       (is (approx= 0.0 (metal/mget m 1 1)))))

   (testing "mset! modifies multiple elements"
     (let [m (metal/zeros 3 3 :device *test-device*)]
       (metal/mset! m 0 0 1.0)
       (metal/mset! m 1 1 2.0)
       (metal/mset! m 2 2 3.0)
       (is (approx= 1.0 (metal/mget m 0 0)))
       (is (approx= 2.0 (metal/mget m 1 1)))
       (is (approx= 3.0 (metal/mget m 2 2)))))

   (testing "mset! overwrites existing values"
     (let [m (metal/ones 2 2 :device *test-device*)]
       (is (approx= 1.0 (metal/mget m 0 0)))
       (metal/mset! m 0 0 99.0)
       (is (approx= 99.0 (metal/mget m 0 0))
           "Should overwrite existing value")))

   (testing "mset! returns nil"
     (let [m (metal/zeros 2 2 :device *test-device*)]
       (is (nil? (metal/mset! m 0 0 1.0))
           "mset! should return nil")))))

;; =============================================================================
;; CPU Cache Behavior Tests
;; =============================================================================

(deftest cpu-cache-behavior
  (when-metal
   (testing "CPU cache is populated lazily on first access"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
        ;; Access through mget should trigger cache population
       (is (approx= 1.0 (metal/mget m 0 0)))
        ;; Subsequent access should use cached data
       (is (approx= 4.0 (metal/mget m 1 1)))))

   (testing "mset! invalidates cache"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
        ;; Populate cache
       (is (approx= 1.0 (metal/mget m 0 0)))
        ;; Modify element - should invalidate cache
       (metal/mset! m 0 0 99.0)
        ;; Next read should see the new value
       (is (approx= 99.0 (metal/mget m 0 0)))))

   (testing "seq uses CPU cache"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
        ;; seq should populate cache
       (let [result1 (vec (seq m))
             result2 (vec (seq m))]
          ;; Both results should be equal
         (is (matrix-approx= result1 result2)))))))

;; =============================================================================
;; Shape and Size Utilities Tests
;; =============================================================================

(deftest shape-and-size-utilities
  (when-metal
   (testing "shape function returns [rows cols]"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= [2 3] (metal/shape m)))))

   (testing "element-count returns total elements"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (= 6 (metal/element-count m)))))))

;; =============================================================================
;; Row-Major Storage Tests
;; =============================================================================

(deftest row-major-storage-order
  (when-metal
   (testing "MetalMatrix is always row-major"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (true? (:row-major? m))
           "Should be row-major")))

   (testing "Row bytes are 256-byte aligned"
     (let [m (metal/->metal-matrix [[1 2 3] [4 5 6]] :device *test-device*)]
       (is (zero? (mod (:row-bytes m) 256))
           "Row bytes should be 256-byte aligned for MPS performance")))

   (testing "Large matrix maintains alignment"
     (let [m (metal/zeros 100 100 :device *test-device*)]
       (is (zero? (mod (:row-bytes m) 256))
           "Large matrix should maintain 256-byte alignment")))))

;; =============================================================================
;; Float32 Precision Tests
;; =============================================================================

(deftest float32-precision
  (when-metal
   (testing "Values within float32 range are preserved"
     (let [values [[1.0 2.0] [3.0 4.0]]
           m (metal/->metal-matrix values :device *test-device*)]
       (is (matrix-approx= values (metal/matrix->nested-vectors m)))))

   (testing "Small values are preserved with float32 precision"
     (let [m (metal/->metal-matrix [[1e-10 2e-10] [3e-10 4e-10]] :device *test-device*)]
        ;; Float32 can represent these values, though with less precision
       (is (approx= 1e-10 (metal/mget m 0 0) 1e-15))))

   (testing "Large values are preserved with float32 precision"
     (let [m (metal/->metal-matrix [[1e10 2e10] [3e10 4e10]] :device *test-device*)]
       (is (approx= 1e10 (metal/mget m 0 0) 1e5))))

   (testing "Precision conversion utilities"
     (is (= (float 1.5) (metal/double->float 1.5)))
     (is (= 1.5 (metal/float->double (float 1.5)))))))

;; =============================================================================
;; Print Method Tests
;; =============================================================================

(deftest print-method-formatting
  (when-metal
   (testing "Matrix prints with correct format"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (let [printed (pr-str m)]
         (is (clojure.string/includes? printed "#MetalMatrix")
             "Should include type name")
         (is (clojure.string/includes? printed "2x2")
             "Should include dimensions")
         (is (clojure.string/includes? printed ":gpu")
             "Should indicate GPU storage"))))))

;; =============================================================================
;; Error Handling Tests
;; =============================================================================

(deftest error-handling
  (testing "Creating matrix without Metal device throws"
    ;; Temporarily override dispatch/get-device to return nil
    (with-redefs [dispatch/get-device (constantly nil)]
      (is (thrown? clojure.lang.ExceptionInfo
                   (metal/->metal-matrix [[1 2] [3 4]]))
          "Should throw when Metal device is not available")
      (is (thrown? clojure.lang.ExceptionInfo
                   (metal/zeros 2 2))
          "zeros should throw when Metal device is not available")
      (is (thrown? clojure.lang.ExceptionInfo
                   (metal/ones 2 2))
          "ones should throw when Metal device is not available")
      (is (thrown? clojure.lang.ExceptionInfo
                   (metal/identity-matrix 2))
          "identity-matrix should throw when Metal device is not available"))))

;; =============================================================================
;; Large Matrix Tests
;; =============================================================================

(deftest large-matrix-allocation
  (when-metal
   (testing "Create 100x100 matrix with zeros"
     (let [m (metal/zeros 100 100 :device *test-device*)]
       (is (= [100 100] (:shape m))
           "Shape should be [100 100]")
       (is (= 10000 (:size m))
           "Size should be 10,000")
        ;; Check corners
       (is (approx= 0.0 (metal/mget m 0 0))
           "Top-left corner should be 0")
       (is (approx= 0.0 (metal/mget m 0 99))
           "Top-right corner should be 0")
       (is (approx= 0.0 (metal/mget m 99 0))
           "Bottom-left corner should be 0")
       (is (approx= 0.0 (metal/mget m 99 99))
           "Bottom-right corner should be 0")))

   (testing "Create 100x100 matrix with ones and modify"
     (let [m (metal/ones 100 100 :device *test-device*)]
       (is (= [100 100] (:shape m)))
        ;; Check that corners are 1
       (is (approx= 1.0 (metal/mget m 0 0)))
       (is (approx= 1.0 (metal/mget m 99 99)))
        ;; Modify center and verify
       (metal/mset! m 50 50 42.0)
       (is (approx= 42.0 (metal/mget m 50 50))
           "Modified center should be 42.0")
        ;; Verify other elements unchanged
       (is (approx= 1.0 (metal/mget m 50 51))
           "Adjacent element should still be 1.0")))))

;; =============================================================================
;; MPS Integration Tests
;; =============================================================================

(deftest mps-integration
  (when-metal
   (testing "get-mps-matrix returns valid MPSMatrix"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (let [mps-mat (metal/get-mps-matrix m)]
         (is (some? mps-mat)
             "Should return MPSMatrix")
         (is (instance? MemorySegment mps-mat)
             "MPSMatrix should be a MemorySegment"))))

   (testing "get-mps-buffer returns valid buffer"
     (let [m (metal/->metal-matrix [[1 2] [3 4]] :device *test-device*)]
       (let [buffer (metal/get-mps-buffer m)]
         (is (some? buffer)
             "Should return buffer")
         (is (instance? MemorySegment buffer)
             "Buffer should be a MemorySegment")
         (is (= (:buffer m) buffer)
             "Should be the same buffer"))))))
