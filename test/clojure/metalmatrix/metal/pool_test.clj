(ns metalmatrix.metal.pool-test
  "Tests for Metal GPU buffer pool.

   Tests buffer pooling, acquisition/release, size bucketing,
   and cleanup functionality.
   All tests skip gracefully if Metal is not available."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.metal.pool :as pool]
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
      (println "SKIPPING Metal pool tests - Metal not available on this system")
      (f))))

(defn with-clean-pool
  "Test fixture that ensures pool is initialized and cleaned between tests."
  [f]
  (pool/init-pool!)
  (try
    (f)
    (finally
      (pool/clear-pool!)
      (pool/stop-cleanup-thread!))))

(use-fixtures :once with-metal-device)
(use-fixtures :each with-clean-pool)

;; =============================================================================
;; Size Bucketing Tests
;; =============================================================================

(deftest next-power-of-2-test
  (testing "next-power-of-2 calculations"
    (is (= 1 (pool/next-power-of-2 0)))
    (is (= 1 (pool/next-power-of-2 1)))
    (is (= 2 (pool/next-power-of-2 2)))
    (is (= 4 (pool/next-power-of-2 3)))
    (is (= 4 (pool/next-power-of-2 4)))
    (is (= 8 (pool/next-power-of-2 5)))
    (is (= 1024 (pool/next-power-of-2 1000)))
    (is (= 8192 (pool/next-power-of-2 5000)))
    (is (= 65536 (pool/next-power-of-2 65535)))
    (is (= 65536 (pool/next-power-of-2 65536)))))

(deftest size-to-bucket-test
  (testing "Size bucketing with minimum 4096 bytes"
    (is (= 4096 (pool/size-to-bucket 100))
        "Small sizes should round to minimum 4096")
    (is (= 4096 (pool/size-to-bucket 1000)))
    (is (= 4096 (pool/size-to-bucket 4096)))
    (is (= 8192 (pool/size-to-bucket 4097)))
    (is (= 8192 (pool/size-to-bucket 5000)))
    (is (= 8192 (pool/size-to-bucket 8192)))
    (is (= 16384 (pool/size-to-bucket 8193)))))

;; =============================================================================
;; Pool Initialization Tests
;; =============================================================================

(deftest init-pool-test
  (testing "Pool initialization"
    (pool/init-pool!)
    (let [stats (pool/pool-stats)]
      (is (= 0 (:total-bytes stats)))
      (is (= 0 (:bucket-count stats)))
      (is (= 0 (:buffer-count stats)))
      (is (= 0 (:hits stats)))
      (is (= 0 (:misses stats))))))

(deftest clear-pool-test
  (testing "Pool clearing"
    (when *device*
      ;; Add some buffers to pool
      (let [buf1 (pool/acquire-buffer *device* 4096)
            buf2 (pool/acquire-buffer *device* 8192)]
        (pool/release-buffer buf1)
        (pool/release-buffer buf2)
        ;; Verify buffers are in pool
        (is (pos? (:buffer-count (pool/pool-stats))))
        ;; Clear pool
        (pool/clear-pool!)
        ;; Verify pool is empty
        (let [stats (pool/pool-stats)]
          (is (= 0 (:total-bytes stats)))
          (is (= 0 (:buffer-count stats))))))))

;; =============================================================================
;; Buffer Acquisition Tests
;; =============================================================================

(deftest acquire-buffer-test
  (testing "Acquire buffer creates new buffer when pool is empty"
    (when *device*
      (let [buffer (pool/acquire-buffer *device* 4096)]
        (is (instance? MemorySegment buffer))
        (is (not (.equals buffer MemorySegment/NULL)))
        (is (>= (mem/buffer-length buffer) 4096)))))

  (testing "Acquire buffer with explicit storage mode"
    (when *device*
      (let [buffer (pool/acquire-buffer *device* 4096 :shared)]
        (is (instance? MemorySegment buffer)))
      (let [buffer (pool/acquire-buffer *device* 4096 :managed)]
        (is (instance? MemorySegment buffer)))))

  (testing "Acquire buffer allocates bucketed size"
    (when *device*
      ;; Request 1000 bytes, should get at least 4096 (bucket size)
      (let [buffer (pool/acquire-buffer *device* 1000)]
        (is (>= (mem/buffer-length buffer) 4096))))))

;; =============================================================================
;; Buffer Release Tests
;; =============================================================================

(deftest release-buffer-test
  (testing "Release buffer adds to pool"
    (when *device*
      (let [buffer (pool/acquire-buffer *device* 4096)
            initial-stats (pool/pool-stats)
            released (pool/release-buffer buffer)]
        (is released "Buffer should be added to pool")
        (let [stats (pool/pool-stats)]
          (is (pos? (:buffer-count stats)))
          (is (= 1 (:releases stats))))))))

(deftest release-respects-max-buffers-test
  (testing "Release respects max-buffers-per-size limit"
    (when *device*
      (binding [pool/*max-buffers-per-size* 2]
        ;; Create and release 3 buffers of same size
        (let [buf1 (pool/acquire-buffer *device* 4096)
              buf2 (pool/acquire-buffer *device* 4096)
              buf3 (pool/acquire-buffer *device* 4096)]
          (is (pool/release-buffer buf1) "First buffer should be pooled")
          (is (pool/release-buffer buf2) "Second buffer should be pooled")
          (is (not (pool/release-buffer buf3)) "Third buffer should NOT be pooled"))))))

;; =============================================================================
;; Acquire/Release Cycle Tests
;; =============================================================================

(deftest acquire-release-cycle-test
  (testing "Acquire-release cycle reuses buffers"
    (when *device*
      ;; Acquire and release a buffer
      (let [buf1 (pool/acquire-buffer *device* 4096)]
        (pool/release-buffer buf1)
        ;; Stats should show the release
        (let [stats1 (pool/pool-stats)]
          (is (= 1 (:releases stats1)))
          (is (= 1 (:buffer-count stats1))))
        ;; Acquire again - should get from pool
        (let [buf2 (pool/acquire-buffer *device* 4096)
              stats2 (pool/pool-stats)]
          (is (= 1 (:hits stats2))
              "Second acquire should be a cache hit")
          (is (= 0 (:buffer-count stats2))
              "Buffer should be removed from pool"))))))

(deftest different-sizes-test
  (testing "Different sizes use different buckets"
    (when *device*
      (let [buf1 (pool/acquire-buffer *device* 4096)
            buf2 (pool/acquire-buffer *device* 8192)]
        (pool/release-buffer buf1)
        (pool/release-buffer buf2)
        (let [stats (pool/pool-stats)]
          (is (= 2 (:bucket-count stats))
              "Should have 2 different size buckets")
          (is (= 2 (:buffer-count stats))))))))

(deftest storage-mode-matching-test
  (testing "Storage modes are matched correctly"
    (when *device*
      ;; Release a shared buffer
      (let [shared-buf (pool/acquire-buffer *device* 4096 :shared)]
        (pool/release-buffer shared-buf :shared))
      ;; Acquire with managed mode should miss (wrong storage mode)
      (let [_managed-buf (pool/acquire-buffer *device* 4096 :managed)
            stats (pool/pool-stats)]
        ;; One miss for acquiring with different storage mode
        (is (>= (:misses stats) 1))))))

;; =============================================================================
;; with-pooled-buffer Macro Tests
;; =============================================================================

(deftest with-pooled-buffer-test
  (testing "with-pooled-buffer provides buffer and releases it"
    (when *device*
      (let [initial-releases (:releases (pool/pool-stats))]
        (pool/with-pooled-buffer [buf *device* 4096]
          (is (instance? MemorySegment buf))
          (is (>= (mem/buffer-length buf) 4096)))
        ;; After the macro, buffer should be back in pool
        (let [stats (pool/pool-stats)]
          (is (= (inc initial-releases) (:releases stats)))))))

  (testing "with-pooled-buffer with storage mode"
    (when *device*
      (let [initial-releases (:releases (pool/pool-stats))]
        (pool/with-pooled-buffer [buf *device* 4096 :managed]
          (is (instance? MemorySegment buf)))
        (is (= (inc initial-releases) (:releases (pool/pool-stats)))))))

  (testing "with-pooled-buffer releases on exception"
    (when *device*
      (let [initial-releases (:releases (pool/pool-stats))]
        (is (thrown? Exception
                     (pool/with-pooled-buffer [buf *device* 4096]
                       (throw (Exception. "test error")))))
        ;; Buffer should still be released despite exception
        (is (= (inc initial-releases) (:releases (pool/pool-stats))))))))

;; =============================================================================
;; Pool Statistics Tests
;; =============================================================================

(deftest pool-stats-test
  (testing "Pool statistics accuracy"
    (when *device*
      (let [stats1 (pool/pool-stats)]
        (is (= 0.0 (:hit-rate stats1))))
      ;; Create some activity
      (let [buf1 (pool/acquire-buffer *device* 4096)]
        (pool/release-buffer buf1)
        ;; Acquire from pool (hit)
        (let [buf2 (pool/acquire-buffer *device* 4096)]
          (pool/release-buffer buf2))
        ;; Acquire from pool again
        (let [_buf3 (pool/acquire-buffer *device* 4096)
              stats (pool/pool-stats)]
          (is (= 2 (:hits stats)) "Should have 2 cache hits")
          (is (= 1 (:misses stats)) "Should have 1 cache miss (initial)")
          (is (> (:hit-rate stats) 0.6) "Hit rate should be ~66%"))))))

(deftest buffers-by-size-test
  (testing "buffers-by-size tracks different bucket sizes"
    (when *device*
      (let [buf1 (pool/acquire-buffer *device* 4096)
            buf2 (pool/acquire-buffer *device* 8192)
            buf3 (pool/acquire-buffer *device* 4096)]
        (pool/release-buffer buf1)
        (pool/release-buffer buf2)
        (pool/release-buffer buf3)
        (let [stats (pool/pool-stats)]
          (is (= 2 (get-in stats [:buffers-by-size 4096])))
          (is (= 1 (get-in stats [:buffers-by-size 8192]))))))))

;; =============================================================================
;; Pool Configuration Tests
;; =============================================================================

(deftest configure-pool-test
  (testing "Pool configuration"
    (let [config (pool/configure-pool!
                  :max-pool-size-bytes (* 256 1024 1024)
                  :max-buffers-per-size 4
                  :buffer-ttl-ms 30000)]
      (is (= (* 256 1024 1024) (:max-pool-size-bytes config)))
      (is (= 4 (:max-buffers-per-size config)))
      (is (= 30000 (:buffer-ttl-ms config))))))

(deftest recommended-pool-config-test
  (testing "Recommended pool configuration"
    (let [config (pool/recommended-pool-config)]
      (is (pos? (:max-pool-size-bytes config)))
      (is (pos? (:max-buffers-per-size config)))
      (is (pos? (:buffer-ttl-ms config))))

    (let [config (pool/recommended-pool-config (* 8 1024 1024 1024))]
      (is (= (* 2 1024 1024 1024) (:max-pool-size-bytes config))
          "Should use 25% of available memory"))))

;; =============================================================================
;; Cleanup Thread Tests
;; =============================================================================

(deftest cleanup-thread-test
  (testing "Cleanup thread lifecycle"
    (is (not (pool/cleanup-thread-running?))
        "Cleanup thread should not be running initially")
    (pool/start-cleanup-thread!)
    (is (pool/cleanup-thread-running?)
        "Cleanup thread should be running after start")
    (pool/stop-cleanup-thread!)
    (is (not (pool/cleanup-thread-running?))
        "Cleanup thread should not be running after stop")))

(deftest cleanup-thread-removes-expired-test
  (testing "Cleanup thread removes expired buffers"
    (when *device*
      ;; Use a very short TTL for testing
      (binding [pool/*buffer-ttl-ms* 50]
        (let [buf (pool/acquire-buffer *device* 4096)]
          (pool/release-buffer buf))
        ;; Wait for buffer to expire
        (Thread/sleep 100)
        ;; Manually trigger cleanup
        (#'pool/cleanup-expired-buffers!)
        (let [stats (pool/pool-stats)]
          (is (= 0 (:buffer-count stats))
              "Expired buffer should be removed")
          (is (= 1 (:evictions stats))
              "Should record eviction"))))))

;; =============================================================================
;; Max Pool Size Tests
;; =============================================================================

(deftest max-pool-size-test
  (testing "Pool respects max size limit"
    (when *device*
      (binding [pool/*max-pool-size-bytes* 8192]
        ;; First 8KB buffer should be pooled
        (let [buf1 (pool/acquire-buffer *device* 4096)]
          (is (pool/release-buffer buf1)))
        ;; Second 8KB buffer would exceed limit - should not be pooled
        (let [buf2 (pool/acquire-buffer *device* 4097)] ; Will bucket to 8192
          (is (not (pool/release-buffer buf2))
              "Buffer should not be pooled when it would exceed max size"))))))

;; =============================================================================
;; Concurrent Access Tests
;; =============================================================================

(deftest concurrent-acquire-release-test
  (testing "Concurrent acquire/release is thread-safe"
    (when *device*
      (let [iterations 100
            threads 4
            latch (java.util.concurrent.CountDownLatch. threads)
            errors (atom [])]
        (dotimes [_ threads]
          (future
            (try
              (dotimes [_ iterations]
                (let [buf (pool/acquire-buffer *device* 4096)]
                  (pool/release-buffer buf)))
              (catch Exception e
                (swap! errors conj e))
              (finally
                (.countDown latch)))))
        (.await latch 10 java.util.concurrent.TimeUnit/SECONDS)
        (is (empty? @errors) "No errors should occur during concurrent access")
        ;; Verify pool state is consistent
        (let [stats (pool/pool-stats)]
          (is (>= (:releases stats) 0))
          (is (>= (:hits stats) 0)))))))

;; =============================================================================
;; Matrix Buffer Integration Tests
;; =============================================================================

(deftest acquire-matrix-buffer-test
  (testing "acquire-matrix-buffer for MetalMatrix"
    (when *device*
      (let [buffer (pool/acquire-matrix-buffer *device* 100 100 256)]
        (is (instance? MemorySegment buffer))
        (is (>= (mem/buffer-length buffer) (* 100 256)))))))

(deftest release-matrix-buffer-test
  (testing "release-matrix-buffer"
    (when *device*
      (let [buffer (pool/acquire-matrix-buffer *device* 10 10 256)]
        (is (pool/release-matrix-buffer buffer))
        (is (= 1 (:releases (pool/pool-stats))))))))

;; =============================================================================
;; Utility Function Tests
;; =============================================================================

(deftest estimate-pool-memory-test
  (testing "estimate-pool-memory"
    (is (= 40960 (pool/estimate-pool-memory 10 4096)))
    ;; Small request sizes get bucketed up
    (is (= 40960 (pool/estimate-pool-memory 10 1000)))))
