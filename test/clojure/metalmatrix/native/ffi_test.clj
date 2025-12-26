(ns metalmatrix.native.ffi-test
  "Tests for Java 21+ FFM API integration with Apple Accelerate framework.

   Verifies:
   - Library loading (Accelerate framework)
   - Symbol lookup for CBLAS functions
   - ValueLayout sizes matching C sizeof
   - MethodHandle availability
   - Memory round-trip through native segments"
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.ffi :as ffi])
  (:import [mm.ffi AccelerateLoader TypeLayouts MethodHandles]))

;; =============================================================================
;; Library Loading Tests
;; =============================================================================

(deftest library-loads-successfully
  (testing "Accelerate framework is available on macOS"
    (is (true? (AccelerateLoader/isAccelerateAvailable))
        "AccelerateLoader.isAccelerateAvailable() should return true on macOS")))

;; =============================================================================
;; Symbol Lookup Tests
;; =============================================================================

(deftest symbol-lookup-cblas-ddot
  (testing "cblas_ddot symbol can be found in Accelerate framework"
    (let [symbol (AccelerateLoader/findSymbol "cblas_ddot")]
      (is (some? symbol)
          "findSymbol(\"cblas_ddot\") should return a non-null MemorySegment")
      (is (not (.equals (.address symbol) 0))
          "cblas_ddot symbol address should not be null/zero"))))

;; =============================================================================
;; Layout Size Tests
;; =============================================================================

(deftest layout-sizes-match-c-sizeof
  (testing "JAVA_DOUBLE layout is 8 bytes (sizeof(double))"
    (is (= 8 (.byteSize TypeLayouts/JAVA_DOUBLE))
        "JAVA_DOUBLE should be 8 bytes"))

  (testing "JAVA_FLOAT layout is 4 bytes (sizeof(float))"
    (is (= 4 (.byteSize TypeLayouts/JAVA_FLOAT))
        "JAVA_FLOAT should be 4 bytes"))

  (testing "JAVA_INT layout is 4 bytes (sizeof(int))"
    (is (= 4 (.byteSize TypeLayouts/JAVA_INT))
        "JAVA_INT should be 4 bytes"))

  (testing "JAVA_LONG layout is 8 bytes (sizeof(long))"
    (is (= 8 (.byteSize TypeLayouts/JAVA_LONG))
        "JAVA_LONG should be 8 bytes")))

(deftest layout-size-helper-methods
  (testing "TypeLayouts helper methods return correct sizes"
    (is (= 8 (TypeLayouts/sizeOfDouble))
        "sizeOfDouble() should return 8")
    (is (= 4 (TypeLayouts/sizeOfFloat))
        "sizeOfFloat() should return 4")
    (is (= 4 (TypeLayouts/sizeOfInt))
        "sizeOfInt() should return 4")
    (is (= 8 (TypeLayouts/sizeOfLong))
        "sizeOfLong() should return 8")))

;; =============================================================================
;; MethodHandle Tests
;; =============================================================================

(deftest method-handles-are-callable
  (testing "ddot() method handle is not null"
    (let [handle (MethodHandles/ddot)]
      (is (some? handle)
          "MethodHandles.ddot() should return a non-null MethodHandle")
      (is (instance? java.lang.invoke.MethodHandle handle)
          "ddot() should return a MethodHandle instance"))))

(deftest additional-method-handles-available
  (testing "Other BLAS method handles are available"
    (is (some? (MethodHandles/dnrm2))
        "dnrm2 handle should be available")
    (is (some? (MethodHandles/dscal))
        "dscal handle should be available")
    (is (some? (MethodHandles/dcopy))
        "dcopy handle should be available")
    (is (some? (MethodHandles/daxpy))
        "daxpy handle should be available")
    (is (some? (MethodHandles/dgemm))
        "dgemm handle should be available")
    (is (some? (MethodHandles/dgemv))
        "dgemv handle should be available")))

;; =============================================================================
;; Memory Round-Trip Tests
;; =============================================================================

(deftest round-trip-data-through-native-memory
  (testing "Round-trip Clojure vector through native memory segment"
    (let [input [1.0 2.0 3.0 4.0 5.0]]
      (ffi/with-arena [arena]
        (let [segment (ffi/doubles->segment arena input)
              output (ffi/segment->doubles segment)]
          (is (= input output)
              "Data should survive round-trip through native memory")))))

  (testing "Round-trip empty vector"
    (let [input []]
      (ffi/with-arena [arena]
        (let [segment (ffi/doubles->segment arena input)
              output (ffi/segment->doubles segment)]
          (is (= input output)
              "Empty vector should survive round-trip")))))

  (testing "Round-trip single element"
    (let [input [42.5]]
      (ffi/with-arena [arena]
        (let [segment (ffi/doubles->segment arena input)
              output (ffi/segment->doubles segment)]
          (is (= input output)
              "Single element should survive round-trip")))))

  (testing "Round-trip with negative and special values"
    (let [input [-1.0 0.0 1.0 Double/MAX_VALUE Double/MIN_VALUE]]
      (ffi/with-arena [arena]
        (let [segment (ffi/doubles->segment arena input)
              output (ffi/segment->doubles segment)]
          (is (= input output)
              "Special values should survive round-trip")))))

  (testing "Round-trip to double array"
    (let [input [1.5 2.5 3.5]]
      (ffi/with-arena [arena]
        (let [segment (ffi/doubles->segment arena input)
              output (vec (ffi/segment->double-array segment))]
          (is (= input output)
              "segment->double-array should produce correct values")))))

  (testing "Individual element access"
    (ffi/with-arena [arena]
      (let [segment (ffi/doubles->segment arena [10.0 20.0 30.0])]
        (is (= 10.0 (ffi/segment-get-double segment 0)))
        (is (= 20.0 (ffi/segment-get-double segment 1)))
        (is (= 30.0 (ffi/segment-get-double segment 2))))))

  (testing "Individual element modification"
    (ffi/with-arena [arena]
      (let [segment (ffi/doubles->segment arena [1.0 2.0 3.0])]
        (ffi/segment-set-double! segment 1 99.0)
        (is (= [1.0 99.0 3.0] (ffi/segment->doubles segment))
            "Modified element should be reflected in output")))))
