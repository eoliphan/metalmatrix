(ns metalmatrix.metal.memory-test
  "Tests for Metal GPU memory management.

   Tests buffer allocation, CPU/GPU data transfer, and zero-copy access.
   All tests skip gracefully if Metal is not available."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.metal.memory :as mem])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(def ^:dynamic *device* nil)

(defn with-metal-device
  "Test fixture that creates a Metal device for tests that need it.
   Skips tests if Metal is not available."
  [f]
  (if (MetalDevice/isMetalAvailable)
    (binding [*device* (MetalDevice/getDefaultDevice)]
      (f))
    (do
      (println "SKIPPING Metal memory tests - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Buffer Allocation Tests
;; =============================================================================

(deftest create-buffer-test
  (testing "Buffer creation with different storage modes"
    (when *device*
      (testing "Default storage mode (shared)"
        (let [buffer (mem/create-buffer *device* 1024)]
          (is (instance? MemorySegment buffer)
              "Buffer should be a MemorySegment")
          (is (not (.equals buffer MemorySegment/NULL))
              "Buffer should not be NULL")))

      (testing "Explicit shared storage mode"
        (let [buffer (mem/create-buffer *device* 1024 :shared)]
          (is (instance? MemorySegment buffer))
          (is (not (.equals buffer MemorySegment/NULL)))))

      (testing "Managed storage mode"
        (let [buffer (mem/create-buffer *device* 1024 :managed)]
          (is (instance? MemorySegment buffer))
          (is (not (.equals buffer MemorySegment/NULL)))))

      (testing "Private storage mode"
        (let [buffer (mem/create-buffer *device* 1024 :private)]
          (is (instance? MemorySegment buffer))
          (is (not (.equals buffer MemorySegment/NULL)))))

      (testing "Invalid storage mode throws"
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Unknown storage mode"
                              (mem/create-buffer *device* 1024 :invalid)))))))

(deftest create-shared-buffer-test
  (testing "create-shared-buffer allocates correct size"
    (when *device*
      (let [size 2048
            buffer (mem/create-shared-buffer *device* size)]
        (is (instance? MemorySegment buffer))
        (is (= size (mem/buffer-length buffer))
            "Buffer length should match requested size")))))

(deftest create-managed-buffer-test
  (testing "create-managed-buffer allocates correctly"
    (when *device*
      (let [size 4096
            buffer (mem/create-managed-buffer *device* size)]
        (is (instance? MemorySegment buffer))
        (is (= size (mem/buffer-length buffer)))))))

(deftest create-private-buffer-test
  (testing "create-private-buffer allocates correctly"
    (when *device*
      (let [size 8192
            buffer (mem/create-private-buffer *device* size)]
        (is (instance? MemorySegment buffer))
        (is (= size (mem/buffer-length buffer)))))))

;; =============================================================================
;; Buffer Utilities Tests
;; =============================================================================

(deftest buffer-length-test
  (testing "buffer-length returns correct size"
    (when *device*
      (doseq [size [64 1024 (* 1024 1024)]]
        (let [buffer (mem/create-shared-buffer *device* size)]
          (is (= size (mem/buffer-length buffer))
              (str "Buffer of size " size " should report correct length")))))))

(deftest buffer-contents-test
  (testing "buffer-contents returns valid segment for shared buffer"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* 1024)
            contents (mem/buffer-contents buffer)]
        (is (instance? MemorySegment contents))
        (is (not (.equals contents MemorySegment/NULL)))
        (is (= 1024 (.byteSize contents))
            "Contents segment should have buffer's size")))))

;; =============================================================================
;; CPU to GPU Transfer Tests
;; =============================================================================

(deftest copy-doubles-to-gpu-test
  (testing "Copy double array to GPU"
    (when *device*
      (let [data (double-array [1.0 2.0 3.0 4.0 5.0])
            buffer (mem/create-shared-buffer *device* (* 5 8))
            n (mem/copy-doubles-to-gpu buffer data)]
        (is (= 5 n) "Should copy 5 elements"))))

  (testing "Copy double vector to GPU"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* (* 4 8))
            n (mem/copy-to-gpu buffer [1.0 2.0 3.0 4.0])]
        (is (= 4 n)))))

  (testing "Copy nested vectors (matrix) to GPU"
    (when *device*
      (let [matrix [[1.0 2.0 3.0]
                    [4.0 5.0 6.0]]
            buffer (mem/create-shared-buffer *device* (* 6 8))
            n (mem/copy-to-gpu buffer matrix)]
        (is (= 6 n) "Should flatten and copy 6 elements")))))

(deftest copy-floats-to-gpu-test
  (testing "Copy float array to GPU"
    (when *device*
      (let [data (float-array [1.0 2.0 3.0])
            buffer (mem/create-shared-buffer *device* (* 3 4))
            n (mem/copy-floats-to-gpu buffer data)]
        (is (= 3 n)))))

  (testing "Copy sequence as floats to GPU"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* (* 4 4))
            n (mem/copy-to-gpu buffer [1 2 3 4] {:type :floats})]
        (is (= 4 n))))))

(deftest copy-with-offset-test
  (testing "Copy to GPU with byte offset"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* (* 10 8))
            ;; First write at start
            _ (mem/copy-to-gpu buffer [1.0 2.0 3.0])
            ;; Then write with offset (after 3 doubles = 24 bytes)
            _ (mem/copy-to-gpu buffer [4.0 5.0] {:offset 24})
            result (mem/copy-from-gpu buffer :doubles 5)]
        (is (= [1.0 2.0 3.0 4.0 5.0] (vec result)))))))

(deftest copy-exceeds-buffer-throws-test
  (testing "Copy that exceeds buffer size throws"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* 16)]  ; 2 doubles
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"exceeds buffer size"
                              (mem/copy-to-gpu buffer [1.0 2.0 3.0 4.0])))))))

;; =============================================================================
;; GPU to CPU Transfer Tests
;; =============================================================================

(deftest copy-doubles-from-gpu-test
  (testing "Copy doubles from GPU to array"
    (when *device*
      (let [data [1.5 2.5 3.5 4.5]
            buffer (mem/create-shared-buffer *device* (* 4 8))
            _ (mem/copy-to-gpu buffer data)
            result (mem/copy-doubles-from-gpu buffer 4)]
        (is (instance? (Class/forName "[D") result)
            "Should return double array")
        (is (= data (vec result))))))

  (testing "Copy doubles from GPU as vector"
    (when *device*
      (let [data [10.0 20.0 30.0]
            buffer (mem/create-shared-buffer *device* (* 3 8))
            _ (mem/copy-to-gpu buffer data)
            result (mem/copy-from-gpu buffer :doubles 3 {:as :vec})]
        (is (vector? result))
        (is (= data result))))))

(deftest copy-floats-from-gpu-test
  (testing "Copy floats from GPU"
    (when *device*
      (let [data [1.0 2.0 3.0]
            buffer (mem/create-shared-buffer *device* (* 3 4))
            _ (mem/copy-to-gpu buffer data {:type :floats})
            result (mem/copy-floats-from-gpu buffer 3)]
        (is (instance? (Class/forName "[F") result))
        ;; Float precision comparison
        (is (every? (fn [[a b]] (< (Math/abs (- a b)) 0.0001))
                    (map vector data (vec result))))))))

(deftest copy-from-with-offset-test
  (testing "Read from GPU with byte offset"
    (when *device*
      (let [data [1.0 2.0 3.0 4.0 5.0]
            buffer (mem/create-shared-buffer *device* (* 5 8))
            _ (mem/copy-to-gpu buffer data)
            ;; Read 3 elements starting at offset 16 (2 doubles in)
            result (mem/copy-from-gpu buffer :doubles 3 {:offset 16})]
        (is (= [3.0 4.0 5.0] (vec result)))))))

(deftest copy-from-exceeds-buffer-throws-test
  (testing "Read that exceeds buffer size throws"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* 16)]  ; 2 doubles
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"exceeds buffer size"
                              (mem/copy-from-gpu buffer :doubles 10)))))))

;; =============================================================================
;; Round-Trip Tests
;; =============================================================================

(deftest doubles-round-trip-test
  (testing "Write doubles to GPU, read back, verify correctness"
    (when *device*
      (let [original [1.1 2.2 3.3 4.4 5.5 6.6 7.7 8.8 9.9 10.0]
            buffer (mem/create-shared-buffer *device* (* (count original) 8))
            _ (mem/copy-to-gpu buffer original)
            result (mem/copy-from-gpu buffer :doubles (count original) {:as :vec})]
        (is (= original result)
            "Round-trip should preserve data exactly")))))

(deftest floats-round-trip-test
  (testing "Write floats to GPU, read back, verify correctness"
    (when *device*
      (let [original [1.5 2.5 3.5 4.5 5.5]
            buffer (mem/create-shared-buffer *device* (* (count original) 4))
            _ (mem/copy-to-gpu buffer original {:type :floats})
            result (mem/copy-from-gpu buffer :floats (count original) {:as :vec})]
        ;; Float precision comparison
        (is (every? (fn [[a b]] (< (Math/abs (- a b)) 0.0001))
                    (map vector original result))
            "Round-trip should preserve data within float precision")))))

(deftest large-buffer-round-trip-test
  (testing "Large buffer round-trip (1M doubles)"
    (when *device*
      (let [n 1000000
            original (mapv double (range n))
            buffer (mem/create-shared-buffer *device* (* n 8))
            _ (mem/copy-to-gpu buffer (double-array original))
            result (mem/copy-from-gpu buffer :doubles n {:as :vec})]
        (is (= (count original) (count result)))
        ;; Check first, last, and some middle values
        (is (= (first original) (first result)))
        (is (= (last original) (last result)))
        (is (= (nth original 500000) (nth result 500000)))))))

;; =============================================================================
;; Zero-Copy Access Tests
;; =============================================================================

(deftest zero-copy-read-test
  (testing "Direct read from buffer contents"
    (when *device*
      (let [data [100.0 200.0 300.0]
            buffer (mem/create-shared-buffer *device* (* 3 8))
            _ (mem/copy-to-gpu buffer data)]
        (is (= 100.0 (mem/get-double-at buffer 0)))
        (is (= 200.0 (mem/get-double-at buffer 1)))
        (is (= 300.0 (mem/get-double-at buffer 2)))))))

(deftest zero-copy-write-test
  (testing "Direct write to buffer contents"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* (* 3 8))]
        (mem/set-double-at! buffer 0 42.0)
        (mem/set-double-at! buffer 1 43.0)
        (mem/set-double-at! buffer 2 44.0)
        (is (= 42.0 (mem/get-double-at buffer 0)))
        (is (= 43.0 (mem/get-double-at buffer 1)))
        (is (= 44.0 (mem/get-double-at buffer 2)))))))

(deftest zero-copy-float-test
  (testing "Direct float read/write"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* (* 2 4))]
        (mem/set-float-at! buffer 0 1.5)
        (mem/set-float-at! buffer 1 2.5)
        (is (< (Math/abs (- 1.5 (mem/get-float-at buffer 0))) 0.0001))
        (is (< (Math/abs (- 2.5 (mem/get-float-at buffer 1))) 0.0001))))))

;; =============================================================================
;; Convenience Function Tests
;; =============================================================================

(deftest create-buffer-from-doubles-test
  (testing "Create and initialize buffer in one step"
    (when *device*
      (let [data [1.0 2.0 3.0 4.0]
            buffer (mem/create-buffer-from-doubles *device* data)]
        (is (= (* 4 8) (mem/buffer-length buffer)))
        (is (= data (mem/buffer->vec buffer :doubles)))))))

(deftest create-buffer-from-floats-test
  (testing "Create and initialize float buffer"
    (when *device*
      (let [data [1.0 2.0 3.0]
            buffer (mem/create-buffer-from-floats *device* data)
            result (mem/buffer->vec buffer :floats)]
        (is (= (* 3 4) (mem/buffer-length buffer)))
        (is (every? (fn [[a b]] (< (Math/abs (- a b)) 0.0001))
                    (map vector data result)))))))

(deftest buffer->vec-test
  (testing "Read entire buffer as vector"
    (when *device*
      (let [data [5.0 6.0 7.0 8.0 9.0]
            buffer (mem/create-shared-buffer *device* (* 5 8))
            _ (mem/copy-to-gpu buffer data)]
        (is (= data (mem/buffer->vec buffer :doubles)))))))

;; =============================================================================
;; Managed Buffer Tests
;; =============================================================================

(deftest managed-buffer-sync-test
  (testing "Managed buffer with explicit sync"
    (when *device*
      (let [buffer (mem/create-managed-buffer *device* (* 4 8))]
        ;; Write data
        (mem/copy-to-gpu buffer [1.0 2.0 3.0 4.0])
        ;; Notify buffer was modified
        (mem/notify-buffer-modified! buffer)
        ;; Read back
        (let [result (mem/buffer->vec buffer :doubles)]
          (is (= [1.0 2.0 3.0 4.0] result)))))))

(deftest notify-buffer-modified-partial-test
  (testing "Notify partial buffer modification"
    (when *device*
      (let [buffer (mem/create-managed-buffer *device* (* 10 8))]
        ;; Modify only first 3 elements (24 bytes)
        (mem/copy-to-gpu buffer [1.0 2.0 3.0])
        ;; Notify only modified range
        (mem/notify-buffer-modified! buffer 0 24)
        ;; Should not throw
        (is (= [1.0 2.0 3.0] (vec (mem/copy-from-gpu buffer :doubles 3))))))))

;; =============================================================================
;; with-gpu-buffer Macro Tests
;; =============================================================================

(deftest with-gpu-buffer-test
  (testing "with-gpu-buffer provides buffer binding"
    (when *device*
      (let [result (mem/with-gpu-buffer [buf (mem/create-shared-buffer *device* 64)]
                     (mem/copy-to-gpu buf [1.0 2.0])
                     (mem/buffer->vec buf :doubles))]
        (is (= [1.0 2.0 0.0 0.0 0.0 0.0 0.0 0.0] result)
            "Buffer should contain written values plus zeros")))))

;; =============================================================================
;; Edge Case Tests
;; =============================================================================

(deftest empty-data-test
  (testing "Copy empty data"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* 64)]
        ;; Empty array should be valid
        (is (= 0 (mem/copy-to-gpu buffer [])))))))

(deftest single-element-test
  (testing "Single element round-trip"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* 8)]
        (mem/copy-to-gpu buffer [42.0])
        (is (= [42.0] (mem/buffer->vec buffer :doubles)))))))

(deftest minimum-buffer-size-test
  (testing "Minimum buffer allocation"
    (when *device*
      (let [buffer (mem/create-shared-buffer *device* 1)]
        (is (= 1 (mem/buffer-length buffer)))))))
