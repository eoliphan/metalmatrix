(ns metalmatrix.metal.commands-test
  "Tests for Metal GPU command buffer management.

   Tests command buffer creation, submission, status checking,
   blit encoder operations, and GPU-to-GPU buffer copies.
   All tests skip gracefully if Metal is not available."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.metal.commands :as cmd]
            [metalmatrix.metal.memory :as mem])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(def ^:dynamic *device* nil)
(def ^:dynamic *queue* nil)

(defn with-metal-device-and-queue
  "Test fixture that creates a Metal device and command queue for tests.
   Skips tests if Metal is not available."
  [f]
  (if (MetalDevice/isMetalAvailable)
    (binding [*device* (MetalDevice/getDefaultDevice)
              *queue* (MetalDevice/createCommandQueue (MetalDevice/getDefaultDevice))]
      (f))
    (do
      (println "SKIPPING Metal commands tests - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device-and-queue)

;; =============================================================================
;; Command Buffer Creation Tests
;; =============================================================================

(deftest create-command-buffer-test
  (testing "Command buffer creation"
    (when *queue*
      (testing "creates valid command buffer"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (is (instance? MemorySegment cmd-buf)
              "Command buffer should be a MemorySegment")
          (is (not (.equals cmd-buf MemorySegment/NULL))
              "Command buffer should not be NULL")))

      (testing "multiple command buffers can be created"
        (let [buf1 (cmd/create-command-buffer *queue*)
              buf2 (cmd/create-command-buffer *queue*)]
          (is (instance? MemorySegment buf1))
          (is (instance? MemorySegment buf2))
          ;; They should be different objects
          (is (not (.equals buf1 buf2))
              "Each command buffer should be unique"))))))

;; =============================================================================
;; Command Buffer Status Tests
;; =============================================================================

(deftest status-constants-test
  (testing "Status constants are defined correctly"
    (is (= 0 cmd/status-not-enqueued))
    (is (= 1 cmd/status-enqueued))
    (is (= 2 cmd/status-committed))
    (is (= 3 cmd/status-scheduled))
    (is (= 4 cmd/status-completed))
    (is (= 5 cmd/status-error))))

(deftest status-test
  (testing "Command buffer status"
    (when *queue*
      (testing "new command buffer has status not-enqueued"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (is (= cmd/status-not-enqueued (cmd/status cmd-buf))
              "Fresh command buffer should be not-enqueued")))

      (testing "status-keyword returns keyword"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (is (= :not-enqueued (cmd/status-keyword cmd-buf)))))

      (testing "completed? returns false for new buffer"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (is (not (cmd/completed? cmd-buf)))))

      (testing "error? returns false for new buffer"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (is (not (cmd/error? cmd-buf))))))))

;; =============================================================================
;; Commit and Wait Tests
;; =============================================================================

(deftest commit-and-wait-test
  (testing "Commit and wait operations"
    (when *queue*
      (testing "commit! submits command buffer"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          ;; Need to encode something or just commit empty buffer
          (cmd/commit! cmd-buf)
          ;; Status should be committed or later
          (is (>= (cmd/status cmd-buf) cmd/status-committed)
              "Committed buffer should have status >= committed")))

      (testing "wait-until-completed! blocks until done"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (cmd/commit! cmd-buf)
          (cmd/wait-until-completed! cmd-buf)
          (is (cmd/completed? cmd-buf)
              "After wait, buffer should be completed")))

      (testing "execute-sync! commits and waits"
        (let [cmd-buf (cmd/create-command-buffer *queue*)]
          (cmd/execute-sync! cmd-buf)
          (is (cmd/completed? cmd-buf)
              "After execute-sync!, buffer should be completed"))))))

;; =============================================================================
;; Blit Encoder Tests
;; =============================================================================

(deftest create-blit-encoder-test
  (testing "Blit encoder creation"
    (when *queue*
      (testing "creates valid blit encoder"
        (let [cmd-buf (cmd/create-command-buffer *queue*)
              encoder (cmd/create-blit-encoder cmd-buf)]
          (is (instance? MemorySegment encoder)
              "Encoder should be a MemorySegment")
          (is (not (.equals encoder MemorySegment/NULL))
              "Encoder should not be NULL")
          ;; Clean up
          (cmd/end-encoding! encoder))))))

(deftest end-encoding-test
  (testing "End encoding"
    (when *queue*
      (testing "end-encoding! completes without error"
        (let [cmd-buf (cmd/create-command-buffer *queue*)
              encoder (cmd/create-blit-encoder cmd-buf)]
          ;; Should not throw
          (is (nil? (cmd/end-encoding! encoder))))))))

(deftest with-blit-encoder-test
  (testing "with-blit-encoder macro"
    (when *queue*
      (testing "provides encoder and auto-ends"
        (let [cmd-buf (cmd/create-command-buffer *queue*)
              result (cmd/with-blit-encoder [encoder cmd-buf]
                       ;; Return something to verify body executed
                       (instance? MemorySegment encoder))]
          (is result "Body should execute with valid encoder")))

      (testing "returns body result"
        (let [cmd-buf (cmd/create-command-buffer *queue*)
              result (cmd/with-blit-encoder [encoder cmd-buf]
                       42)]
          (is (= 42 result)))))))

;; =============================================================================
;; Buffer Copy Tests
;; =============================================================================

(deftest copy-buffer-test
  (testing "GPU buffer copy with blit encoder"
    (when *device*
      (testing "copy-buffer! encodes copy operation"
        (let [src-data [1.0 2.0 3.0 4.0]
              size (* 4 8)  ; 4 doubles
              src-buf (mem/create-buffer-from-doubles *device* src-data)
              dst-buf (mem/create-shared-buffer *device* size)
              cmd-buf (cmd/create-command-buffer *queue*)]
          ;; Encode copy
          (cmd/with-blit-encoder [encoder cmd-buf]
            (cmd/copy-buffer! encoder src-buf 0 dst-buf 0 size))
          ;; Execute
          (cmd/execute-sync! cmd-buf)
          ;; Verify
          (is (= src-data (mem/buffer->vec dst-buf :doubles))
              "Destination should contain copied data")))

      (testing "copy-buffer! with offsets"
        (let [src-data [1.0 2.0 3.0 4.0 5.0 6.0]
              src-buf (mem/create-buffer-from-doubles *device* src-data)
              dst-buf (mem/create-shared-buffer *device* (* 6 8))
              cmd-buf (cmd/create-command-buffer *queue*)]
          ;; Copy middle 2 elements (index 2-3) to start of dst
          (cmd/with-blit-encoder [encoder cmd-buf]
            (cmd/copy-buffer! encoder src-buf 16 dst-buf 0 16))  ; 16 = 2 doubles
          (cmd/execute-sync! cmd-buf)
          ;; First 2 elements of dst should be 3.0, 4.0
          (is (= [3.0 4.0] (vec (mem/copy-from-gpu dst-buf :doubles 2)))))))))

;; =============================================================================
;; GPU Copy Helper Tests
;; =============================================================================

(deftest gpu-copy-test
  (testing "gpu-copy! high-level helper"
    (when *device*
      (testing "copies entire buffer"
        (let [src-data [10.0 20.0 30.0 40.0 50.0]
              size (* 5 8)
              src-buf (mem/create-buffer-from-doubles *device* src-data)
              dst-buf (mem/create-shared-buffer *device* size)]
          (cmd/gpu-copy! *queue* src-buf dst-buf size)
          (is (= src-data (mem/buffer->vec dst-buf :doubles)))))

      (testing "copies with offsets"
        (let [src-data [1.0 2.0 3.0 4.0 5.0]
              src-buf (mem/create-buffer-from-doubles *device* src-data)
              dst-buf (mem/create-shared-buffer *device* (* 5 8))]
          ;; Copy 3 doubles starting at offset 8 (1 double) from src
          ;; to offset 16 (2 doubles) in dst
          (cmd/gpu-copy! *queue* src-buf dst-buf 24
                         {:src-offset 8 :dst-offset 16})
          ;; dst[2], dst[3], dst[4] should be 2.0, 3.0, 4.0
          (let [result (mem/copy-from-gpu dst-buf :doubles 5 {:as :vec})]
            (is (= 2.0 (nth result 2)))
            (is (= 3.0 (nth result 3)))
            (is (= 4.0 (nth result 4)))))))))

(deftest gpu-copy-full-test
  (testing "gpu-copy-full! copies entire source buffer"
    (when *device*
      (let [src-data [100.0 200.0 300.0]
            src-buf (mem/create-buffer-from-doubles *device* src-data)
            dst-buf (mem/create-shared-buffer *device* (* 3 8))]
        (cmd/gpu-copy-full! *queue* src-buf dst-buf)
        (is (= src-data (mem/buffer->vec dst-buf :doubles)))))))

;; =============================================================================
;; With-Command-Buffer Macro Tests
;; =============================================================================

(deftest with-command-buffer-test
  (testing "with-command-buffer macro"
    (when *queue*
      (testing "provides command buffer and auto-executes"
        (let [executed (atom false)]
          (cmd/with-command-buffer [cmd-buf *queue*]
            (reset! executed true)
            (is (instance? MemorySegment cmd-buf)))
          (is @executed "Body should execute")))

      (testing "returns body result"
        (let [result (cmd/with-command-buffer [cmd-buf *queue*]
                       :success)]
          (is (= :success result))))

      (testing "command buffer is completed after macro"
        ;; We can't easily check status after macro since buffer is local
        ;; but we can verify operations complete correctly
        (when *device*
          (let [src-buf (mem/create-buffer-from-doubles *device* [1.0 2.0])
                dst-buf (mem/create-shared-buffer *device* 16)]
            (cmd/with-command-buffer [cmd-buf *queue*]
              (cmd/with-blit-encoder [encoder cmd-buf]
                (cmd/copy-buffer! encoder src-buf 0 dst-buf 0 16)))
            ;; After macro, copy should be complete
            (is (= [1.0 2.0] (mem/buffer->vec dst-buf :doubles)))))))))

;; =============================================================================
;; Full Pipeline Tests
;; =============================================================================

(deftest full-pipeline-test
  (testing "Full GPU command pipeline"
    (when *device*
      (testing "create buffers, copy data, verify results"
        (let [;; Source data
              src-data (vec (map double (range 100)))
              size (* 100 8)  ; 100 doubles

              ;; Create and initialize source buffer
              src-buf (mem/create-buffer-from-doubles *device* src-data)

              ;; Create destination buffer
              dst-buf (mem/create-shared-buffer *device* size)]

          ;; Perform GPU copy
          (cmd/with-command-buffer [cmd-buf *queue*]
            (cmd/with-blit-encoder [encoder cmd-buf]
              (cmd/copy-buffer! encoder src-buf 0 dst-buf 0 size)))

          ;; Verify all data copied correctly
          (let [result (mem/buffer->vec dst-buf :doubles)]
            (is (= (count src-data) (count result))
                "Result should have same element count")
            (is (= src-data result)
                "All data should match"))))

      (testing "chain of GPU operations"
        (let [initial-data [1.0 2.0 3.0 4.0]
              size (* 4 8)
              buf-a (mem/create-buffer-from-doubles *device* initial-data)
              buf-b (mem/create-shared-buffer *device* size)
              buf-c (mem/create-shared-buffer *device* size)]

          ;; Copy A -> B
          (cmd/gpu-copy-full! *queue* buf-a buf-b)

          ;; Copy B -> C
          (cmd/gpu-copy-full! *queue* buf-b buf-c)

          ;; C should have original data
          (is (= initial-data (mem/buffer->vec buf-c :doubles))
              "Data should survive chain of copies")))

      (testing "large data copy"
        (let [n 100000
              src-data (vec (map double (range n)))
              size (* n 8)
              src-buf (mem/create-buffer-from-doubles *device* src-data)
              dst-buf (mem/create-shared-buffer *device* size)]

          (cmd/gpu-copy-full! *queue* src-buf dst-buf)

          (let [result (mem/buffer->vec dst-buf :doubles)]
            ;; Check first, last, and some middle values
            (is (= (first src-data) (first result)))
            (is (= (last src-data) (last result)))
            (is (= (nth src-data 50000) (nth result 50000)))))))))

;; =============================================================================
;; Edge Case Tests
;; =============================================================================

(deftest edge-case-tests
  (testing "Edge cases"
    (when *device*
      (testing "zero-size copy"
        (let [src-buf (mem/create-shared-buffer *device* 64)
              dst-buf (mem/create-shared-buffer *device* 64)]
          ;; Zero-size copy should not throw
          (cmd/gpu-copy! *queue* src-buf dst-buf 0)))

      (testing "single byte copy"
        (let [src-buf (mem/create-shared-buffer *device* 8)
              dst-buf (mem/create-shared-buffer *device* 8)]
          ;; Copy single byte
          (cmd/gpu-copy! *queue* src-buf dst-buf 1)))

      (testing "multiple command buffers in sequence"
        (let [data [1.0 2.0 3.0]
              buf1 (mem/create-buffer-from-doubles *device* data)
              buf2 (mem/create-shared-buffer *device* 24)
              buf3 (mem/create-shared-buffer *device* 24)]

          ;; First command buffer
          (cmd/with-command-buffer [cmd *queue*]
            (cmd/with-blit-encoder [enc cmd]
              (cmd/copy-buffer! enc buf1 0 buf2 0 24)))

          ;; Second command buffer
          (cmd/with-command-buffer [cmd *queue*]
            (cmd/with-blit-encoder [enc cmd]
              (cmd/copy-buffer! enc buf2 0 buf3 0 24)))

          (is (= data (mem/buffer->vec buf3 :doubles))))))))

;; =============================================================================
;; Private Buffer Copy Tests
;; =============================================================================

(deftest private-buffer-copy-test
  (testing "Blit encoder can copy to/from private buffers"
    (when *device*
      (testing "shared -> private -> shared copy"
        (let [data [1.0 2.0 3.0 4.0]
              size (* 4 8)
              ;; Create buffers
              src-shared (mem/create-buffer-from-doubles *device* data)
              private-buf (mem/create-private-buffer *device* size)
              dst-shared (mem/create-shared-buffer *device* size)]

          ;; Copy shared -> private
          (cmd/with-command-buffer [cmd *queue*]
            (cmd/with-blit-encoder [enc cmd]
              (cmd/copy-buffer! enc src-shared 0 private-buf 0 size)))

          ;; Copy private -> shared
          (cmd/with-command-buffer [cmd *queue*]
            (cmd/with-blit-encoder [enc cmd]
              (cmd/copy-buffer! enc private-buf 0 dst-shared 0 size)))

          ;; Verify data survived round-trip through private buffer
          (is (= data (mem/buffer->vec dst-shared :doubles))
              "Data should survive round-trip through private buffer"))))))
