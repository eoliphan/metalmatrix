(ns metalmatrix.metal.device-test
  "Tests for Metal GPU device bindings.

   Verifies that the Metal FFM bindings work correctly:
   - Metal availability detection
   - Device name retrieval
   - Command queue creation
   - Buffer allocation"
  (:require [clojure.test :refer [deftest testing is use-fixtures]])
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
      (println "SKIPPING Metal tests - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Metal Availability Tests
;; =============================================================================

(deftest metal-availability-test
  (testing "isMetalAvailable returns a boolean"
    (let [available (MetalDevice/isMetalAvailable)]
      (is (boolean? available)
          "isMetalAvailable should return a boolean"))))

(deftest default-device-test
  (testing "getDefaultDevice returns a MemorySegment"
    (when (MetalDevice/isMetalAvailable)
      (let [device (MetalDevice/getDefaultDevice)]
        (is (instance? MemorySegment device)
            "Device should be a MemorySegment")
        (is (not (.equals device MemorySegment/NULL))
            "Device should not be NULL")))))

;; =============================================================================
;; Device Property Tests
;; =============================================================================

(deftest device-name-test
  (testing "getDeviceName returns a non-empty string"
    (when *device*
      (let [name (MetalDevice/getDeviceName *device*)]
        (is (string? name)
            "Device name should be a string")
        (is (not (empty? name))
            "Device name should not be empty")
        (println "Metal device name:" name)))))

(deftest device-capabilities-test
  (testing "Device capability properties are accessible"
    (when *device*
      (testing "maxBufferLength returns a positive value"
        (let [max-buffer (MetalDevice/getMaxBufferLength *device*)]
          (is (pos? max-buffer)
              "Max buffer length should be positive")
          (println "Max buffer length:" max-buffer "bytes"
                   "(" (/ max-buffer 1024.0 1024.0 1024.0) "GB)")))

      (testing "recommendedMaxWorkingSetSize returns a positive value"
        (let [max-working-set (MetalDevice/getRecommendedMaxWorkingSetSize *device*)]
          (is (pos? max-working-set)
              "Max working set size should be positive")
          (println "Recommended max working set:" max-working-set "bytes"
                   "(" (/ max-working-set 1024.0 1024.0 1024.0) "GB)"))))))

;; =============================================================================
;; Command Queue Tests
;; =============================================================================

(deftest command-queue-test
  (testing "createCommandQueue returns a valid command queue"
    (when *device*
      (let [queue (MetalDevice/createCommandQueue *device*)]
        (is (instance? MemorySegment queue)
            "Command queue should be a MemorySegment")
        (is (not (.equals queue MemorySegment/NULL))
            "Command queue should not be NULL")))))

;; =============================================================================
;; Buffer Tests
;; =============================================================================

(deftest buffer-creation-test
  (testing "Buffer creation with different storage modes"
    (when *device*
      (testing "Shared buffer creation"
        (let [buffer (MetalDevice/createSharedBuffer *device* 1024)]
          (is (instance? MemorySegment buffer)
              "Buffer should be a MemorySegment")
          (is (not (.equals buffer MemorySegment/NULL))
              "Shared buffer should not be NULL")))

      (testing "Private buffer creation"
        (let [buffer (MetalDevice/createPrivateBuffer *device* 1024)]
          (is (instance? MemorySegment buffer)
              "Buffer should be a MemorySegment")
          (is (not (.equals buffer MemorySegment/NULL))
              "Private buffer should not be NULL")))

      (testing "Buffer with explicit options"
        (let [buffer (MetalDevice/createBuffer
                      *device*
                      2048
                      MetalDevice/MTLResourceStorageModeShared)]
          (is (instance? MemorySegment buffer)
              "Buffer should be a MemorySegment")
          (is (not (.equals buffer MemorySegment/NULL))
              "Buffer with explicit options should not be NULL"))))))

;; =============================================================================
;; Storage Mode Constants Tests
;; =============================================================================

(deftest storage-mode-constants-test
  (testing "Storage mode constants have expected values"
    (is (= 0 MetalDevice/MTLResourceStorageModeShared)
        "Shared mode should be 0")
    (is (= 16 MetalDevice/MTLResourceStorageModeManaged)
        "Managed mode should be 16 (1 << 4)")
    (is (= 32 MetalDevice/MTLResourceStorageModePrivate)
        "Private mode should be 32 (2 << 4)")))

;; =============================================================================
;; Integration Test
;; =============================================================================

(deftest metal-integration-test
  (testing "Full Metal device workflow"
    (when (MetalDevice/isMetalAvailable)
      (let [device (MetalDevice/getDefaultDevice)
            name (MetalDevice/getDeviceName device)
            queue (MetalDevice/createCommandQueue device)
            buffer (MetalDevice/createSharedBuffer device (* 1024 1024))]  ; 1 MB buffer
        (is (not (empty? name))
            "Should have device name")
        (is (not (.equals queue MemorySegment/NULL))
            "Should have valid command queue")
        (is (not (.equals buffer MemorySegment/NULL))
            "Should have valid buffer")
        (println "Integration test passed for device:" name)))))
