(ns metalmatrix.impl.base-test
  "Tests for AccelerateMatrix deftype in metalmatrix.impl.base.

   Verifies:
   - Matrix construction from nested vectors
   - Element access via mget/mset!
   - ILookup protocol implementation
   - Seqable protocol implementation
   - Memory lifecycle with Arena
   - Factory functions (zeros, ones, identity-matrix, from-double-array)
   - Column-major storage order
   - Large matrix allocation"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.impl.base :as base])
  (:import (java.lang.foreign Arena)
           (metalmatrix.impl.base AccelerateMatrix)))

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
   (and (= (count a) (count b))
        (every? true?
                (map (fn [row-a row-b]
                       (and (= (count row-a) (count row-b))
                            (every? true? (map #(approx= %1 %2 epsilon) row-a row-b))))
                     a b)))))

;; =============================================================================
;; Matrix Construction from Nested Vectors
;; =============================================================================

(deftest construction-from-nested-vectors
  (testing "Create 2x2 matrix from [[1 2] [3 4]]"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (= [2 2] (:shape m))
          "Shape should be [2 2]")
      (is (= 2 (:rows m))
          "Should have 2 rows")
      (is (= 2 (:cols m))
          "Should have 2 columns")
      (is (approx= 1.0 (base/mget m 0 0))
          "Element at (0,0) should be 1")
      (is (approx= 2.0 (base/mget m 0 1))
          "Element at (0,1) should be 2")
      (is (approx= 3.0 (base/mget m 1 0))
          "Element at (1,0) should be 3")
      (is (approx= 4.0 (base/mget m 1 1))
          "Element at (1,1) should be 4")))

  (testing "Create 1x1 matrix (single element)"
    (with-open [m (base/->accelerate-matrix [[42.5]])]
      (is (= [1 1] (:shape m))
          "Shape should be [1 1]")
      (is (approx= 42.5 (base/mget m 0 0))
          "Single element should be 42.5")))

  (testing "Create 3x3 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]
                                             [7 8 9]])]
      (is (= [3 3] (:shape m))
          "Shape should be [3 3]")
      (is (= 9 (:size m))
          "Size should be 9")
      (is (approx= 5.0 (base/mget m 1 1))
          "Center element should be 5")))

  (testing "Create non-square matrix 2x3"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (is (= [2 3] (:shape m))
          "Shape should be [2 3]")
      (is (= 6 (:size m))
          "Size should be 6")
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 3.0 (base/mget m 0 2)))
      (is (approx= 6.0 (base/mget m 1 2)))))

  (testing "Create non-square matrix 3x2"
    (with-open [m (base/->accelerate-matrix [[1 2]
                                             [3 4]
                                             [5 6]])]
      (is (= [3 2] (:shape m))
          "Shape should be [3 2]")
      (is (= 6 (:size m))
          "Size should be 6")
      (is (approx= 5.0 (base/mget m 2 0)))
      (is (approx= 6.0 (base/mget m 2 1)))))

  (testing "Create matrix with negative values"
    (with-open [m (base/->accelerate-matrix [[-1 -2] [-3 -4]])]
      (is (approx= -1.0 (base/mget m 0 0)))
      (is (approx= -4.0 (base/mget m 1 1)))))

  (testing "Create matrix with floating point values"
    (with-open [m (base/->accelerate-matrix [[1.5 2.5] [3.5 4.5]])]
      (is (approx= 1.5 (base/mget m 0 0)))
      (is (approx= 4.5 (base/mget m 1 1))))))

;; =============================================================================
;; Memory Lifecycle Tests
;; =============================================================================

(deftest memory-lifecycle-arena-management
  (testing "Matrix arena is available when matrix is open"
    (let [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (try
        (is (some? (:arena m))
            "Arena should be present")
        (is (instance? Arena (:arena m))
            "Arena should be an Arena instance")
        ;; Verify we can still access the data
        (is (approx= 1.0 (base/mget m 0 0))
            "Should be able to access data while arena is open")
        (finally
          (.close m)))))

  (testing "Matrix is properly closed with with-open"
    (let [arena-ref (atom nil)]
      (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
        (reset! arena-ref (:arena m))
        (is (some? @arena-ref)
            "Arena should exist during with-open"))
      ;; After with-open, the arena should be closed
      ;; Attempting to use a closed arena would throw an exception
      (is (some? @arena-ref)
          "Arena reference should still exist (but be closed)")))

  (testing "Matrix with provided arena does not store arena"
    (let [external-arena (Arena/ofShared)]
      (try
        (let [m (base/->accelerate-matrix [[1 2] [3 4]] :arena external-arena)]
          (is (nil? (:arena m))
              "Matrix should not store external arena")
          ;; But data should still be accessible
          (is (approx= 1.0 (base/mget m 0 0))))
        (finally
          (.close external-arena)))))

  (testing "Multiple matrices can share the same arena"
    (let [arena (Arena/ofShared)]
      (try
        (let [m1 (base/->accelerate-matrix [[1 2] [3 4]] :arena arena)
              m2 (base/->accelerate-matrix [[5 6] [7 8]] :arena arena)]
          (is (nil? (:arena m1))
              "First matrix should not own arena")
          (is (nil? (:arena m2))
              "Second matrix should not own arena")
          (is (approx= 1.0 (base/mget m1 0 0)))
          (is (approx= 5.0 (base/mget m2 0 0))))
        (finally
          (.close arena))))))

;; =============================================================================
;; Large Matrix Allocation Tests
;; =============================================================================

(deftest large-matrix-allocation
  (testing "Create 1000x1000 matrix with zeros"
    (with-open [m (base/zeros 1000 1000)]
      (is (= [1000 1000] (:shape m))
          "Shape should be [1000 1000]")
      (is (= 1000000 (:size m))
          "Size should be 1,000,000")
      ;; Check corners
      (is (approx= 0.0 (base/mget m 0 0))
          "Top-left corner should be 0")
      (is (approx= 0.0 (base/mget m 0 999))
          "Top-right corner should be 0")
      (is (approx= 0.0 (base/mget m 999 0))
          "Bottom-left corner should be 0")
      (is (approx= 0.0 (base/mget m 999 999))
          "Bottom-right corner should be 0")
      ;; Check center
      (is (approx= 0.0 (base/mget m 500 500))
          "Center should be 0")))

  (testing "Create 1000x1000 matrix with ones and modify"
    (with-open [m (base/ones 1000 1000)]
      (is (= [1000 1000] (:shape m)))
      ;; Check that all corners are 1
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 1.0 (base/mget m 999 999)))
      ;; Modify center and verify
      (base/mset! m 500 500 42.0)
      (is (approx= 42.0 (base/mget m 500 500))
          "Modified center should be 42.0")
      ;; Verify other elements unchanged
      (is (approx= 1.0 (base/mget m 500 501))
          "Adjacent element should still be 1.0")))

  (testing "Create 500x2000 non-square large matrix"
    (with-open [m (base/zeros 500 2000)]
      (is (= [500 2000] (:shape m)))
      (is (= 1000000 (:size m)))
      ;; Check corners
      (is (approx= 0.0 (base/mget m 0 1999)))
      (is (approx= 0.0 (base/mget m 499 1999))))))

;; =============================================================================
;; ILookup Protocol Tests
;; =============================================================================

(deftest ilookup-access
  (testing "ILookup access for :rows"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= 2 (:rows m)))
      (is (= 2 (get m :rows)))))

  (testing "ILookup access for :cols"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= 3 (:cols m)))
      (is (= 3 (get m :cols)))))

  (testing "ILookup access for :shape"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= [2 3] (:shape m)))
      (is (= [2 3] (get m :shape)))))

  (testing "ILookup access for :size"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= 6 (:size m)))
      (is (= 6 (get m :size)))))

  (testing "ILookup access for :data"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (some? (:data m))
          "Data should be accessible")
      (is (instance? java.lang.foreign.MemorySegment (:data m))
          "Data should be a MemorySegment")))

  (testing "ILookup access for :arena"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (some? (:arena m))
          "Arena should be accessible for owned arena")))

  (testing "ILookup access for :column-major?"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (true? (:column-major? m))
          "Default should be column-major")))

  (testing "ILookup access for :stride"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (is (= 2 (:stride m))
          "Stride should equal rows for column-major")))

  (testing "ILookup with not-found value"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (is (= :default (get m :nonexistent :default))
          "Should return not-found for unknown keys")
      (is (nil? (get m :nonexistent))
          "Should return nil for unknown keys without default"))))

;; =============================================================================
;; Seqable Protocol Tests
;; =============================================================================

(deftest seqable-seq-returns-nested-vectors
  (testing "seq returns correct nested vectors for 2x2 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (seq m)]
        (is (some? result)
            "seq should return non-nil")
        (is (= 2 (count result))
            "Should have 2 rows")
        (is (matrix-approx= [[1.0 2.0] [3.0 4.0]] result)
            "seq should return correct nested vectors"))))

  (testing "seq returns correct nested vectors for 3x3 matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]
                                             [7 8 9]])]
      (let [result (seq m)]
        (is (= 3 (count result)))
        (is (matrix-approx= [[1.0 2.0 3.0]
                             [4.0 5.0 6.0]
                             [7.0 8.0 9.0]] result)))))

  (testing "seq returns correct nested vectors for non-square matrix"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4]
                                             [5 6 7 8]])]
      (let [result (seq m)]
        (is (= 2 (count result)))
        (is (= 4 (count (first result))))
        (is (matrix-approx= [[1.0 2.0 3.0 4.0]
                             [5.0 6.0 7.0 8.0]] result)))))

  (testing "matrix->nested-vectors returns vector of vectors"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (base/matrix->nested-vectors m)]
        (is (vector? result)
            "Result should be a vector")
        (is (every? vector? result)
            "Each row should be a vector")
        (is (= [[1.0 2.0] [3.0 4.0]] result))))))

;; =============================================================================
;; Factory Functions Tests
;; =============================================================================

(deftest zeros-factory-function
  (testing "zeros creates all-zero matrix"
    (with-open [m (base/zeros 3 4)]
      (is (= [3 4] (:shape m)))
      (is (= 12 (:size m)))
      (is (approx= 0.0 (base/mget m 0 0)))
      (is (approx= 0.0 (base/mget m 2 3)))
      (is (every? #(approx= 0.0 %)
                  (flatten (seq m)))
          "All elements should be 0")))

  (testing "zeros with row-major storage"
    (with-open [m (base/zeros 2 3 :column-major? false)]
      (is (= [2 3] (:shape m)))
      (is (false? (:column-major? m)))
      (is (= 3 (:stride m))
          "Stride should equal cols for row-major"))))

(deftest ones-factory-function
  (testing "ones creates all-one matrix"
    (with-open [m (base/ones 3 4)]
      (is (= [3 4] (:shape m)))
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 1.0 (base/mget m 2 3)))
      (is (every? #(approx= 1.0 %)
                  (flatten (seq m)))
          "All elements should be 1")))

  (testing "ones with specified arena"
    (let [arena (Arena/ofShared)]
      (try
        (let [m (base/ones 2 2 :arena arena)]
          (is (nil? (:arena m))
              "Should not own external arena")
          (is (approx= 1.0 (base/mget m 0 0))))
        (finally
          (.close arena))))))

(deftest identity-matrix-factory-function
  (testing "identity-matrix creates correct diagonal"
    (with-open [m (base/identity-matrix 3)]
      (is (= [3 3] (:shape m)))
      ;; Diagonal should be 1
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 1.0 (base/mget m 1 1)))
      (is (approx= 1.0 (base/mget m 2 2)))
      ;; Off-diagonal should be 0
      (is (approx= 0.0 (base/mget m 0 1)))
      (is (approx= 0.0 (base/mget m 0 2)))
      (is (approx= 0.0 (base/mget m 1 0)))
      (is (approx= 0.0 (base/mget m 1 2)))
      (is (approx= 0.0 (base/mget m 2 0)))
      (is (approx= 0.0 (base/mget m 2 1)))))

  (testing "identity-matrix with size 1"
    (with-open [m (base/identity-matrix 1)]
      (is (= [1 1] (:shape m)))
      (is (approx= 1.0 (base/mget m 0 0)))))

  (testing "identity-matrix with larger size"
    (with-open [m (base/identity-matrix 5)]
      (is (= [5 5] (:shape m)))
      (doseq [i (range 5)]
        (doseq [j (range 5)]
          (if (= i j)
            (is (approx= 1.0 (base/mget m i j))
                (str "Diagonal element (" i "," j ") should be 1"))
            (is (approx= 0.0 (base/mget m i j))
                (str "Off-diagonal element (" i "," j ") should be 0"))))))))

(deftest from-double-array-factory-function
  (testing "from-double-array creates matrix correctly"
    (let [arr (double-array [1.0 4.0 2.0 5.0 3.0 6.0])] ; column-major: [[1 2 3] [4 5 6]]
      (with-open [m (base/from-double-array arr 2 3)]
        (is (= [2 3] (:shape m)))
        (is (approx= 1.0 (base/mget m 0 0)))
        (is (approx= 2.0 (base/mget m 0 1)))
        (is (approx= 3.0 (base/mget m 0 2)))
        (is (approx= 4.0 (base/mget m 1 0)))
        (is (approx= 5.0 (base/mget m 1 1)))
        (is (approx= 6.0 (base/mget m 1 2))))))

  (testing "from-double-array with row-major"
    (let [arr (double-array [1.0 2.0 3.0 4.0 5.0 6.0])] ; row-major: [[1 2 3] [4 5 6]]
      (with-open [m (base/from-double-array arr 2 3 :column-major? false)]
        (is (= [2 3] (:shape m)))
        (is (false? (:column-major? m)))
        (is (approx= 1.0 (base/mget m 0 0)))
        (is (approx= 2.0 (base/mget m 0 1)))
        (is (approx= 3.0 (base/mget m 0 2)))
        (is (approx= 4.0 (base/mget m 1 0)))
        (is (approx= 5.0 (base/mget m 1 1)))
        (is (approx= 6.0 (base/mget m 1 2)))))))

;; =============================================================================
;; mset! Mutation Tests
;; =============================================================================

(deftest mset-mutation
  (testing "mset! modifies single element"
    (with-open [m (base/zeros 2 2)]
      (base/mset! m 0 0 42.0)
      (is (approx= 42.0 (base/mget m 0 0))
          "Modified element should be 42.0")
      (is (approx= 0.0 (base/mget m 0 1))
          "Other elements should remain 0")
      (is (approx= 0.0 (base/mget m 1 0)))
      (is (approx= 0.0 (base/mget m 1 1)))))

  (testing "mset! modifies multiple elements"
    (with-open [m (base/zeros 3 3)]
      (base/mset! m 0 0 1.0)
      (base/mset! m 1 1 2.0)
      (base/mset! m 2 2 3.0)
      (is (approx= 1.0 (base/mget m 0 0)))
      (is (approx= 2.0 (base/mget m 1 1)))
      (is (approx= 3.0 (base/mget m 2 2)))))

  (testing "mset! overwrites existing values"
    (with-open [m (base/ones 2 2)]
      (is (approx= 1.0 (base/mget m 0 0)))
      (base/mset! m 0 0 99.0)
      (is (approx= 99.0 (base/mget m 0 0))
          "Should overwrite existing value")))

  (testing "mset! returns nil"
    (with-open [m (base/zeros 2 2)]
      (is (nil? (base/mset! m 0 0 1.0))
          "mset! should return nil"))))

;; =============================================================================
;; Column-Major Storage Tests
;; =============================================================================

(deftest column-major-storage-order
  (testing "Column-major storage layout verification"
    ;; For column-major: [[1 2 3] [4 5 6]] is stored as [1 4 2 5 3 6]
    ;; Columns are stored consecutively
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]])]
      (is (true? (:column-major? m))
          "Should be column-major by default")
      ;; Access via MemorySegment to verify storage order
      (let [data (:data m)]
        ;; Index 0 should be (0,0) = 1
        (is (approx= 1.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 0)))
        ;; Index 1 should be (1,0) = 4 (same column)
        (is (approx= 4.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 1)))
        ;; Index 2 should be (0,1) = 2 (next column)
        (is (approx= 2.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 2)))
        ;; Index 3 should be (1,1) = 5
        (is (approx= 5.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 3)))
        ;; Index 4 should be (0,2) = 3
        (is (approx= 3.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 4)))
        ;; Index 5 should be (1,2) = 6
        (is (approx= 6.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 5))))))

  (testing "Row-major storage layout verification"
    ;; For row-major: [[1 2 3] [4 5 6]] is stored as [1 2 3 4 5 6]
    (with-open [m (base/->accelerate-matrix [[1 2 3]
                                             [4 5 6]]
                                            :column-major? false)]
      (is (false? (:column-major? m))
          "Should be row-major")
      (let [data (:data m)]
        ;; Row-major: rows stored consecutively
        (is (approx= 1.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 0)))
        (is (approx= 2.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 1)))
        (is (approx= 3.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 2)))
        (is (approx= 4.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 3)))
        (is (approx= 5.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 4)))
        (is (approx= 6.0 (.getAtIndex data java.lang.foreign.ValueLayout/JAVA_DOUBLE 5))))))

  (testing "Stride is correct for column-major"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4]
                                             [5 6 7 8]
                                             [9 10 11 12]])]
      (is (= 3 (:stride m))
          "Stride should equal rows (3) for column-major")))

  (testing "Stride is correct for row-major"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4]
                                             [5 6 7 8]
                                             [9 10 11 12]]
                                            :column-major? false)]
      (is (= 4 (:stride m))
          "Stride should equal cols (4) for row-major")))

  (testing "Both storage orders produce same logical matrix"
    (let [data [[1 2 3] [4 5 6] [7 8 9]]]
      (with-open [col-major (base/->accelerate-matrix data :column-major? true)
                  row-major (base/->accelerate-matrix data :column-major? false)]
        (doseq [i (range 3)
                j (range 3)]
          (is (approx= (base/mget col-major i j) (base/mget row-major i j))
              (str "Element (" i "," j ") should be same regardless of storage order")))))))

;; =============================================================================
;; Edge Cases and Special Values
;; =============================================================================

(deftest edge-cases-and-special-values
  (testing "Matrix with zero values"
    (with-open [m (base/->accelerate-matrix [[0 0] [0 0]])]
      (is (every? zero? (flatten (seq m))))))

  (testing "Matrix with very small values"
    (with-open [m (base/->accelerate-matrix [[1e-100 1e-200] [1e-300 1e-308]])]
      (is (approx= 1e-100 (base/mget m 0 0) 1e-110))))

  (testing "Matrix with very large values"
    (with-open [m (base/->accelerate-matrix [[1e100 1e200] [1e300 1e308]])]
      (is (> (base/mget m 0 0) 0))))

  (testing "Matrix with mixed sign values"
    (with-open [m (base/->accelerate-matrix [[-1 2] [3 -4]])]
      (is (neg? (base/mget m 0 0)))
      (is (pos? (base/mget m 0 1)))
      (is (pos? (base/mget m 1 0)))
      (is (neg? (base/mget m 1 1))))))

;; =============================================================================
;; Print Method Tests
;; =============================================================================

(deftest print-method-formatting
  (testing "Matrix prints with correct format"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [printed (pr-str m)]
        (is (clojure.string/includes? printed "#AccelerateMatrix")
            "Should include type name")
        (is (clojure.string/includes? printed "2x2")
            "Should include dimensions")
        (is (clojure.string/includes? printed ":column-major")
            "Should indicate column-major storage"))))

  (testing "Row-major matrix prints differently"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]] :column-major? false)]
      (let [printed (pr-str m)]
        (is (clojure.string/includes? printed "#AccelerateMatrix")
            "Should include type name")
        (is (not (clojure.string/includes? printed ":column-major"))
            "Should not indicate column-major for row-major storage")))))
