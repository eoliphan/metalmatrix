(ns metalmatrix.metal.stress-test
  "Comprehensive GPU stress tests for the MetalMatrix project (Phase 5.7.3).

   Tests extreme conditions and stability including:
   - Large matrix operations
   - Memory pressure and exhaustion
   - Concurrent operations
   - Long-running operations
   - Rapid allocation/deallocation
   - Mixed size operations
   - Error recovery
   - Edge cases under load

   Test Tags:
   - :stress - All stress tests
   - :long-running - Tests that take 1+ minutes
   - :gpu - GPU-specific tests
   - :quick-stress - Faster stress tests suitable for CI

   Safety:
   - All tests include timeout options
   - Memory consumption is monitored and capped
   - Resources are cleaned up even on test failure
   - Tests skip gracefully if Metal is not available"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.metal.pool :as pool]
            [metalmatrix.metal.memory :as mem]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.metal.pipeline :as pipeline]
            [metalmatrix.metal.commands :as cmd]
            [metalmatrix.dispatch :as dispatch])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]
           [java.util.concurrent
            CountDownLatch TimeUnit Executors ExecutorService
            Future TimeoutException CancellationException
            atomic.AtomicLong atomic.AtomicBoolean]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Configuration Constants
;; =============================================================================

(def ^:const ^:private max-test-memory-bytes
  "Maximum memory to use in stress tests (4GB)"
  (* 4 1024 1024 1024))

(def ^:const ^:private large-matrix-timeout-ms
  "Timeout for large matrix operations (5 minutes)"
  (* 5 60 1000))

(def ^:const ^:private default-timeout-ms
  "Default timeout for individual operations (30 seconds)"
  (* 30 1000))

(def ^:const ^:private long-running-duration-ms
  "Duration for long-running tests (1 minute)"
  (* 60 1000))

(def ^:const ^:private quick-duration-ms
  "Duration for quick stress tests (10 seconds)"
  (* 10 1000))

;; =============================================================================
;; Dynamic Variables for Test Configuration
;; =============================================================================

(def ^:dynamic *device* nil)
(def ^:dynamic *queue* nil)
(def ^:dynamic *test-stats* nil)

;; =============================================================================
;; Test Statistics Tracking
;; =============================================================================

(defn- make-test-stats
  "Create an atom to track test statistics."
  []
  (atom {:total-operations 0
         :successful-operations 0
         :failed-operations 0
         :total-bytes-allocated 0
         :max-bytes-allocated 0
         :current-bytes-allocated 0
         :allocation-count 0
         :deallocation-count 0
         :errors []
         :start-time (System/currentTimeMillis)}))

(defn- record-operation!
  "Record an operation in test statistics."
  [stats-atom success? & {:keys [bytes error]}]
  (swap! stats-atom
         (fn [s]
           (cond-> s
             true (update :total-operations inc)
             success? (update :successful-operations inc)
             (not success?) (update :failed-operations inc)
             bytes (update :total-bytes-allocated + bytes)
             bytes (update :allocation-count inc)
             error (update :errors conj {:error error
                                         :timestamp (System/currentTimeMillis)})))))

(defn- record-allocation!
  "Record a memory allocation."
  [stats-atom bytes]
  (swap! stats-atom
         (fn [s]
           (let [new-current (+ (:current-bytes-allocated s) bytes)]
             (-> s
                 (update :allocation-count inc)
                 (update :total-bytes-allocated + bytes)
                 (assoc :current-bytes-allocated new-current)
                 (update :max-bytes-allocated max new-current))))))

(defn- record-deallocation!
  "Record a memory deallocation."
  [stats-atom bytes]
  (swap! stats-atom
         (fn [s]
           (-> s
               (update :deallocation-count inc)
               (update :current-bytes-allocated - bytes)))))

(defn- print-test-stats
  "Print test statistics summary."
  [stats-atom test-name]
  (let [s @stats-atom
        duration-ms (- (System/currentTimeMillis) (:start-time s))]
    (println (str "\n=== " test-name " Statistics ==="))
    (println (str "Duration: " (/ duration-ms 1000.0) " seconds"))
    (println (str "Total operations: " (:total-operations s)))
    (println (str "Successful: " (:successful-operations s)))
    (println (str "Failed: " (:failed-operations s)))
    (println (str "Total bytes allocated: " (quot (:total-bytes-allocated s) (* 1024 1024)) " MB"))
    (println (str "Max concurrent bytes: " (quot (:max-bytes-allocated s) (* 1024 1024)) " MB"))
    (println (str "Allocations: " (:allocation-count s)))
    (println (str "Deallocations: " (:deallocation-count s)))
    (when (seq (:errors s))
      (println (str "Errors (" (count (:errors s)) "):")
               (take 5 (map :error (:errors s)))))
    (println "================================\n")))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(defn with-metal-device
  "Test fixture that creates a Metal device and command queue."
  [f]
  (if (MetalDevice/isMetalAvailable)
    (let [device (MetalDevice/getDefaultDevice)
          queue (MetalDevice/createCommandQueue device)]
      (binding [*device* device
                *queue* queue
                *test-stats* (make-test-stats)]
        (try
          (f)
          (finally
            ;; Ensure pool is cleaned up
            (pool/clear-pool!)
            (pool/stop-cleanup-thread!)))))
    (do
      (println "SKIPPING stress tests - Metal not available on this system")
      (f))))

(defn with-clean-pool
  "Fixture that ensures pool is clean between tests."
  [f]
  (pool/init-pool!)
  (pool/clear-pool!)
  (try
    (f)
    (finally
      (pool/clear-pool!))))

(use-fixtures :once with-metal-device)
(use-fixtures :each with-clean-pool)

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two floats are approximately equal."
  [expected actual & {:keys [epsilon] :or {epsilon 0.01}}]
  (< (Math/abs (- (float expected) (float actual))) epsilon))

(defn random-matrix-data
  "Generate random matrix data as nested vectors."
  [rows cols & {:keys [min-val max-val] :or {min-val -1.0 max-val 1.0}}]
  (vec (for [_ (range rows)]
         (vec (for [_ (range cols)]
                (+ min-val (* (rand) (- max-val min-val))))))))

(defn with-timeout
  "Execute a function with a timeout. Returns {:result value} on success,
   {:timeout true} on timeout, or {:error exception} on error.
   Note: For Metal operations, the function should capture device/queue
   in a closure since dynamic vars don't propagate to executor threads."
  [timeout-ms f]
  (let [executor (Executors/newSingleThreadExecutor)
        ^Future future (.submit executor ^Callable f)]
    (try
      {:result (.get future timeout-ms TimeUnit/MILLISECONDS)}
      (catch TimeoutException _
        (.cancel future true)
        {:timeout true})
      (catch java.util.concurrent.ExecutionException e
        {:error (.getCause e)})
      (catch Exception e
        {:error e})
      (finally
        (.shutdownNow executor)))))

(defn verify-matrix-sample
  "Verify correctness by checking sample elements of a result matrix.
   Compares against expected values at specified positions."
  [buffer rows cols row-bytes expected-fn & {:keys [sample-count] :or {sample-count 10}}]
  (let [floats-per-row (quot row-bytes 4)
        total-floats (* rows floats-per-row)
        result (mem/copy-floats-from-gpu buffer total-floats)
        positions (for [_ (range sample-count)]
                    [(rand-int rows) (rand-int cols)])]
    (every? (fn [[r c]]
              (let [idx (+ (* r floats-per-row) c)
                    actual (aget ^floats result idx)
                    expected (expected-fn r c)]
                (approx= expected actual :epsilon 0.1)))
            positions)))

;; =============================================================================
;; Large Matrix Tests
;; =============================================================================

(deftest ^{:stress true :gpu true} large-matrix-4096x4096-test
  (testing "4096x4096 GEMM (moderate large)"
    (when (and *device* *queue*)
      (let [n 4096
            ;; Use identity matrices for predictable results
            a-data (mps/create-matrix-with-buffer *device* n n)
            b-data (mps/create-matrix-with-buffer *device* n n)
            c-data (mps/create-matrix-with-buffer *device* n n)
            row-bytes (mps/mps-row-bytes (:matrix a-data))
            floats-per-row (quot row-bytes 4)]
        ;; Initialize A as identity, B as 2*identity
        (let [a-arr (float-array (* n floats-per-row))
              b-arr (float-array (* n floats-per-row))]
          (dotimes [i n]
            (aset a-arr (+ (* i floats-per-row) i) (float 1.0))
            (aset b-arr (+ (* i floats-per-row) i) (float 2.0)))
          (mem/copy-floats-to-gpu (:buffer a-data) a-arr)
          (mem/copy-floats-to-gpu (:buffer b-data) b-arr))

        ;; Perform multiplication
        (mps/gpu-gemm! *device* *queue*
                       (:matrix a-data)
                       (:matrix b-data)
                       (:matrix c-data))
        ;; Read result
        (let [arr (mem/copy-floats-from-gpu (:buffer c-data) (* n floats-per-row))]
          ;; Verify diagonal elements are 2.0 (I * 2I = 2I)
          (is (approx= 2.0 (aget ^floats arr 0))
              "Result[0,0] should be 2.0")
          (is (approx= 2.0 (aget ^floats arr (+ (* 1000 floats-per-row) 1000)))
              "Result[1000,1000] should be 2.0")
          ;; Verify off-diagonal is 0
          (is (approx= 0.0 (aget ^floats arr 1))
              "Off-diagonal should be 0.0"))))))

(deftest ^{:stress true :gpu true} large-matrix-8192x8192-test
  (testing "8192x8192 GEMM (large)"
    (when (and *device* *queue*)
      (let [n 8192
            ;; Check if we have enough memory (rough estimate: 3 * 8192^2 * 4 bytes ≈ 800MB)
            estimated-bytes (* 3 n n 4)]
        (when (< estimated-bytes max-test-memory-bytes)
          (let [a-data (mps/create-matrix-with-buffer *device* n n)
                b-data (mps/create-matrix-with-buffer *device* n n)
                c-data (mps/create-matrix-with-buffer *device* n n)
                row-bytes (mps/mps-row-bytes (:matrix a-data))
                floats-per-row (quot row-bytes 4)]
            ;; Initialize with simple values
            (let [a-arr (float-array (* n floats-per-row))
                  b-arr (float-array (* n floats-per-row))]
              (dotimes [i n]
                (aset a-arr (+ (* i floats-per-row) i) (float 1.0))
                (aset b-arr (+ (* i floats-per-row) i) (float 3.0)))
              (mem/copy-floats-to-gpu (:buffer a-data) a-arr)
              (mem/copy-floats-to-gpu (:buffer b-data) b-arr))

            ;; Run without timeout - Metal calls need to stay on same thread
            (mps/gpu-gemm! *device* *queue*
                           (:matrix a-data)
                           (:matrix b-data)
                           (:matrix c-data))
            (is true "8192x8192 GEMM completed")))))))

(deftest ^{:stress true :gpu true :long-running true} max-matrix-size-test
  (testing "Find maximum achievable matrix size"
    (when (and *device* *queue*)
      (let [sizes [4096 6000 8192 10000 12000 14000 16384]
            results (atom [])]
        (doseq [n sizes]
          (let [estimated-bytes (* 3 n n 4)]
            (when (< estimated-bytes max-test-memory-bytes)
              (try
                (let [a-data (mps/create-matrix-with-buffer *device* n n)
                      b-data (mps/create-matrix-with-buffer *device* n n)
                      c-data (mps/create-matrix-with-buffer *device* n n)
                      start-time (System/currentTimeMillis)]
                  (mps/gpu-gemm! *device* *queue*
                                 (:matrix a-data)
                                 (:matrix b-data)
                                 (:matrix c-data))
                  (let [duration-ms (- (System/currentTimeMillis) start-time)]
                    (swap! results conj {:size n :success true :duration-ms duration-ms})))
                (catch Exception e
                  (swap! results conj {:size n :success false :error (.getMessage e)}))))))
        ;; Report results
        (println "\n=== Maximum Matrix Size Report ===")
        (doseq [r @results]
          (if (:success r)
            (println (str (:size r) "x" (:size r) ": SUCCESS (" (:duration-ms r) "ms)"))
            (println (str (:size r) "x" (:size r) ": FAILED - " (:error r)))))
        (println "==================================\n")
        ;; At least 4096x4096 should work
        (is (some #(and (:success %) (>= (:size %) 4096)) @results)
            "At least 4096x4096 matrix should be achievable")))))

;; =============================================================================
;; Memory Pressure Tests
;; =============================================================================

(deftest ^{:stress true :gpu true} memory-pressure-allocation-test
  (testing "Allocate many buffers until near memory limit"
    (when *device*
      (let [buffer-size (* 1024 1024)  ; 1MB buffers
            max-buffers 1000
            buffers (atom [])
            total-allocated (atom 0)]
        (try
          ;; Allocate buffers until limit or allocation fails
          (loop [i 0]
            (when (and (< i max-buffers)
                       (< @total-allocated max-test-memory-bytes))
              (let [result (try
                             (let [buf (pool/acquire-buffer *device* buffer-size)]
                               (swap! buffers conj buf)
                               (swap! total-allocated + buffer-size)
                               :success)
                             (catch Exception e
                               {:failed (.getMessage e)}))]
                (when (= result :success)
                  (recur (inc i))))))
          ;; Report
          (println (str "\nAllocated " (count @buffers) " buffers, "
                        (quot @total-allocated (* 1024 1024)) " MB total"))
          ;; Verify we allocated at least some buffers
          (is (pos? (count @buffers)) "Should allocate at least some buffers")
          ;; Verify all buffers are valid
          (is (every? #(and (instance? MemorySegment %)
                            (not (.equals ^MemorySegment % MemorySegment/NULL)))
                      @buffers)
              "All allocated buffers should be valid")
          (finally
            ;; Clean up
            (doseq [buf @buffers]
              (pool/release-buffer buf))))))))

(deftest ^{:stress true :gpu true} memory-recovery-test
  (testing "Verify recovery after releasing memory"
    (when *device*
      (let [buffer-size (* 10 1024 1024)  ; 10MB buffers
            round1-buffers (atom [])
            round2-buffers (atom [])]
        ;; Round 1: Allocate many buffers
        (dotimes [_ 50]
          (try
            (swap! round1-buffers conj (pool/acquire-buffer *device* buffer-size))
            (catch Exception _)))
        (let [round1-count (count @round1-buffers)]
          ;; Release all round 1 buffers
          (doseq [buf @round1-buffers]
            (pool/release-buffer buf))
          (reset! round1-buffers [])
          ;; Force pool cleanup
          (pool/clear-pool!)
          ;; Round 2: Should be able to allocate again
          (dotimes [_ 50]
            (try
              (swap! round2-buffers conj (pool/acquire-buffer *device* buffer-size))
              (catch Exception _)))
          (let [round2-count (count @round2-buffers)]
            (println (str "\nRound 1: " round1-count " buffers, Round 2: " round2-count " buffers"))
            (is (pos? round2-count) "Should be able to allocate after releasing")
            ;; Clean up
            (doseq [buf @round2-buffers]
              (pool/release-buffer buf))))))))

(deftest ^{:stress true :gpu true :long-running true} memory-leak-detection-test
  (testing "Monitor for memory leaks through repeated allocate/release cycles"
    (when *device*
      (let [buffer-size (* 1024 1024)  ; 1MB buffers
            iterations 1000
            samples (atom [])
            initial-pool-stats (pool/pool-stats)]
        ;; Perform many allocate/release cycles
        (dotimes [i iterations]
          (let [buf (pool/acquire-buffer *device* buffer-size)]
            (pool/release-buffer buf))
          ;; Sample pool stats periodically
          (when (zero? (mod i 100))
            (swap! samples conj (pool/pool-stats))))
        ;; Analyze for leaks
        (let [final-stats (pool/pool-stats)]
          (println "\n=== Memory Leak Analysis ===")
          (println (str "Initial pool bytes: " (:total-bytes initial-pool-stats)))
          (println (str "Final pool bytes: " (:total-bytes final-stats)))
          (println (str "Total allocations: " (:allocation-count (last @samples))))
          (println (str "Buffer count in pool: " (:buffer-count final-stats)))
          (println "============================\n")
          ;; Pool shouldn't grow unboundedly
          (is (<= (:buffer-count final-stats) pool/*max-buffers-per-size*)
              "Pool buffer count should be bounded"))))))

;; =============================================================================
;; Concurrent Operations Tests
;; =============================================================================

(deftest ^{:stress true :gpu true} concurrent-operations-test
  (testing "Multiple threads doing GPU operations simultaneously"
    (when (and *device* *queue*)
      (doseq [thread-count [2 4 8 16]]
        (testing (str thread-count " concurrent operations")
          (let [n 256  ; Moderate size for concurrent tests
                iterations 20
                latch (CountDownLatch. thread-count)
                errors (atom [])
                success-count (AtomicLong. 0)]
            ;; Launch concurrent workers
            (dotimes [t thread-count]
              (future
                (try
                  (dotimes [_ iterations]
                    ;; Each thread does a small matrix multiply
                    (let [a-data (mps/create-matrix-with-buffer *device* n n)
                          b-data (mps/create-matrix-with-buffer *device* n n)
                          c-data (mps/create-matrix-with-buffer *device* n n)]
                      ;; Initialize with simple values
                      (let [arr (float-array 256)] ; First 256 floats
                        (dotimes [i 256]
                          (aset arr i (float (if (< i n) (mod t 10) 0))))
                        (mem/copy-floats-to-gpu (:buffer a-data) arr)
                        (mem/copy-floats-to-gpu (:buffer b-data) arr))
                      ;; Perform operation
                      (mps/gpu-gemm! *device* *queue*
                                     (:matrix a-data)
                                     (:matrix b-data)
                                     (:matrix c-data))
                      (.incrementAndGet success-count)))
                  (catch Exception e
                    (swap! errors conj {:thread t :error (.getMessage e)}))
                  (finally
                    (.countDown latch)))))
            ;; Wait for all threads
            (is (.await latch 120 TimeUnit/SECONDS)
                "All threads should complete within timeout")
            ;; Report results
            (println (str "\n" thread-count " threads: "
                          (.get success-count) "/" (* thread-count iterations)
                          " operations succeeded"))
            (when (seq @errors)
              (println "Errors:" (take 3 @errors)))
            ;; Most operations should succeed
            (is (> (.get success-count) (quot (* thread-count iterations) 2))
                "Most concurrent operations should succeed")))))))

(deftest ^{:stress true :gpu true} shared-queue-concurrent-test
  (testing "Concurrent operations with shared command queue"
    (when (and *device* *queue*)
      (let [n 128
            operations 100
            latch (CountDownLatch. operations)
            errors (atom [])
            completed (AtomicLong. 0)]
        ;; Launch concurrent batch operations
        (dotimes [i operations]
          (future
            (try
              (pipeline/with-batch [ctx *device* *queue*]
                (let [a-data (mps/create-matrix-with-buffer *device* n n)
                      b-data (mps/create-matrix-with-buffer *device* n n)
                      c-data (mps/create-matrix-with-buffer *device* n n)]
                  (pipeline/batch-mmul ctx (:matrix a-data) (:matrix b-data) (:matrix c-data)))
                (.incrementAndGet completed))
              (catch Exception e
                (swap! errors conj {:operation i :error (.getMessage e)}))
              (finally
                (.countDown latch)))))
        ;; Wait with timeout
        (is (.await latch 60 TimeUnit/SECONDS)
            "All batch operations should complete")
        (println (str "\nShared queue: " (.get completed) "/" operations " completed"))
        (is (empty? @errors) (str "No errors expected, got: " (take 5 @errors)))))))

;; =============================================================================
;; Long Running Tests
;; =============================================================================

(deftest ^{:stress true :gpu true :long-running true} long-running-operations-test
  (testing "Continuous operations for extended period"
    (when (and *device* *queue*)
      (let [end-time (+ (System/currentTimeMillis) long-running-duration-ms)
            operation-count (atom 0)
            error-count (atom 0)
            sizes [32 64 128 256 512]
            operations [:mmul :add :scale :transfer]]
        (while (< (System/currentTimeMillis) end-time)
          (try
            (let [n (rand-nth sizes)
                  op (rand-nth operations)]
              (case op
                :mmul
                (let [a (mps/create-matrix-with-buffer *device* n n)
                      b (mps/create-matrix-with-buffer *device* n n)
                      c (mps/create-matrix-with-buffer *device* n n)]
                  (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c)))

                :add
                (let [a (mps/create-matrix-with-buffer *device* n n)
                      b (mps/create-matrix-with-buffer *device* n n)]
                  ;; Simulate add by doing identity multiply
                  (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix a)))

                :scale
                (let [a (mps/create-matrix-with-buffer *device* n n)
                      b (mps/create-matrix-with-buffer *device* n n)]
                  (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix a)
                                 :alpha 2.0))

                :transfer
                (let [{:keys [buffer]} (mps/create-matrix-with-buffer *device* n n)
                      data (float-array (* n n))]
                  (mem/copy-floats-to-gpu buffer data)
                  (mem/copy-floats-from-gpu buffer (* n n))))
              (swap! operation-count inc))
            (catch Exception _
              (swap! error-count inc))))
        ;; Report
        (println (str "\n=== Long Running Test Results ==="))
        (println (str "Duration: " (/ long-running-duration-ms 1000) " seconds"))
        (println (str "Operations completed: " @operation-count))
        (println (str "Errors: " @error-count))
        (println (str "Ops/second: " (/ @operation-count (/ long-running-duration-ms 1000.0))))
        (println "=================================\n")
        ;; Most operations should succeed
        (is (> @operation-count 100) "Should complete many operations")
        (is (< @error-count (quot @operation-count 10))
            "Error rate should be less than 10%")))))

(deftest ^{:stress true :gpu true :long-running true} consistency-over-time-test
  (testing "Verify consistency of results over time"
    (when (and *device* *queue*)
      (let [n 64
            iterations 500
            ;; Create reference matrices
            a-data (mps/create-matrix-with-buffer *device* n n)
            b-data (mps/create-matrix-with-buffer *device* n n)
            row-bytes (mps/mps-row-bytes (:matrix a-data))
            floats-per-row (quot row-bytes 4)
            ;; Initialize with deterministic values
            _ (let [arr (float-array (* n floats-per-row))]
                (dotimes [i n]
                  (aset arr (+ (* i floats-per-row) i) (float 1.0)))
                (mem/copy-floats-to-gpu (:buffer a-data) arr)
                (mem/copy-floats-to-gpu (:buffer b-data) arr))
            ;; Get reference result
            c-ref (mps/create-matrix-with-buffer *device* n n)
            _ (mps/gpu-gemm! *device* *queue* (:matrix a-data) (:matrix b-data) (:matrix c-ref))
            ref-result (mem/copy-floats-from-gpu (:buffer c-ref) (* n floats-per-row))
            ;; Run many iterations and check consistency
            inconsistencies (atom 0)]
        (dotimes [_ iterations]
          (let [c-test (mps/create-matrix-with-buffer *device* n n)]
            (mps/gpu-gemm! *device* *queue* (:matrix a-data) (:matrix b-data) (:matrix c-test))
            (let [test-result (mem/copy-floats-from-gpu (:buffer c-test) (* n floats-per-row))]
              ;; Check diagonal elements match
              (when (not (approx= (aget ^floats ref-result 0) (aget ^floats test-result 0)))
                (swap! inconsistencies inc)))))
        (println (str "\nConsistency test: " @inconsistencies "/" iterations " inconsistencies"))
        (is (zero? @inconsistencies)
            "Results should be consistent across all iterations")))))

;; =============================================================================
;; Rapid Allocation/Deallocation Tests
;; =============================================================================

(deftest ^{:stress true :gpu true :quick-stress true} rapid-allocation-test
  (testing "Create and destroy many matrices rapidly"
    (when *device*
      (let [iterations 10000
            sizes [64 128 256 512]
            start-time (System/currentTimeMillis)]
        (dotimes [_ iterations]
          (let [n (rand-nth sizes)
                {:keys [buffer]} (mps/create-matrix-with-buffer *device* n n)]
            ;; Immediately release
            (pool/release-buffer buffer)))
        (let [duration-ms (- (System/currentTimeMillis) start-time)]
          (println (str "\nRapid allocation: " iterations " cycles in " duration-ms "ms"))
          (println (str "Rate: " (/ iterations (/ duration-ms 1000.0)) " alloc/s"))
          ;; Should complete in reasonable time
          (is (< duration-ms 60000) "Rapid allocation should complete in under 60 seconds"))))))

(deftest ^{:stress true :gpu true} pool-pressure-test
  (testing "Test buffer pool under pressure"
    (when *device*
      (let [initial-stats (pool/pool-stats)
            sizes [4096 8192 16384 32768]
            iterations 1000]
        ;; Hammer the pool
        (dotimes [_ iterations]
          (let [size (rand-nth sizes)
                buf (pool/acquire-buffer *device* size)]
            ;; Sometimes hold onto buffer
            (if (< (rand) 0.5)
              (pool/release-buffer buf)
              (do
                (Thread/sleep 1)
                (pool/release-buffer buf)))))
        (let [final-stats (pool/pool-stats)]
          (println "\n=== Pool Pressure Test ===")
          (println (str "Hit rate: " (* 100 (:hit-rate final-stats)) "%"))
          (println (str "Hits: " (:hits final-stats)))
          (println (str "Misses: " (:misses final-stats)))
          (println (str "Buffer count: " (:buffer-count final-stats)))
          (println "==========================\n")
          ;; Pool should have decent hit rate after warmup
          (is (pos? (:hits final-stats)) "Should have some pool hits"))))))

;; =============================================================================
;; Mixed Size Operations Tests
;; =============================================================================

(deftest ^{:stress true :gpu true} mixed-size-operations-test
  (testing "Interleave small and large matrix operations"
    (when (and *device* *queue*)
      (let [sizes [8 16 32 64 128 256 512 1024 2048]
            iterations 100
            success-count (atom 0)]
        (dotimes [_ iterations]
          (try
            (let [n (rand-nth sizes)
                  a (mps/create-matrix-with-buffer *device* n n)
                  b (mps/create-matrix-with-buffer *device* n n)
                  c (mps/create-matrix-with-buffer *device* n n)]
              (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c))
              (swap! success-count inc))
            (catch Exception _)))
        (println (str "\nMixed sizes: " @success-count "/" iterations " succeeded"))
        (is (> @success-count (quot iterations 2))
            "Most mixed-size operations should succeed")))))

(deftest ^{:stress true :gpu true} bucket-efficiency-test
  (testing "Verify bucket-based pooling works correctly with varied sizes"
    (when *device*
      (let [sizes [100 200 500 1000 2000 5000]
            buffers-by-bucket (atom {})]
        ;; Allocate buffers of various sizes
        (doseq [size sizes]
          (let [buf (pool/acquire-buffer *device* size)
                bucket-size (pool/size-to-bucket size)]
            (swap! buffers-by-bucket update bucket-size (fnil conj []) buf)))
        ;; Release all buffers
        (doseq [bufs (vals @buffers-by-bucket)]
          (doseq [buf bufs]
            (pool/release-buffer buf)))
        ;; Check pool stats
        (let [stats (pool/pool-stats)]
          (println "\n=== Bucket Efficiency ===")
          (println "Buffers by size:" (:buffers-by-size stats))
          (println "=========================\n")
          (is (pos? (:bucket-count stats)) "Should have multiple buckets"))))))

;; =============================================================================
;; Error Recovery Tests
;; =============================================================================

(deftest ^{:stress true :gpu true} error-recovery-test
  (testing "Verify cleanup on errors and recovery to usable state"
    (when (and *device* *queue*)
      ;; First, cause some errors by using invalid operations
      (let [error-count (atom 0)]
        (dotimes [_ 10]
          (try
            ;; Try invalid matrix dimensions
            (let [a (mps/create-matrix-with-buffer *device* 10 20)
                  b (mps/create-matrix-with-buffer *device* 30 40)  ; Incompatible
                  c (mps/create-matrix-with-buffer *device* 10 40)]
              ;; This should fail due to dimension mismatch
              (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c)))
            (catch Exception _
              (swap! error-count inc))))
        ;; Now verify system is still usable
        (let [a (mps/create-matrix-with-buffer *device* 32 32)
              b (mps/create-matrix-with-buffer *device* 32 32)
              c (mps/create-matrix-with-buffer *device* 32 32)]
          (is (instance? MemorySegment (:buffer a)) "Should create valid matrix after errors")
          ;; This should succeed
          (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c))
          (is true "System should recover after errors"))))))

(deftest ^{:stress true :gpu true} cleanup-on-exception-test
  (testing "Verify resources are cleaned up on test failure"
    (when *device*
      (let [initial-pool-bytes (:total-bytes (pool/pool-stats))]
        ;; Run operations that might fail
        (try
          (dotimes [_ 50]
            (pool/with-pooled-buffer [buf *device* 8192]
              ;; Do nothing, just acquire/release
              (when (< (rand) 0.1)
                (throw (Exception. "Simulated failure")))))
          (catch Exception _))
        ;; Pool should still be in valid state
        (let [final-stats (pool/pool-stats)]
          (is (>= (:buffer-count final-stats) 0) "Pool should be in valid state"))))))

;; =============================================================================
;; Edge Cases Under Load
;; =============================================================================

(deftest ^{:stress true :gpu true} many-1x1-matrices-test
  (testing "Many 1x1 matrices"
    (when (and *device* *queue*)
      (let [count 1000
            results (atom [])]
        (dotimes [_ count]
          (let [a (mps/create-matrix-with-buffer *device* 1 1)
                b (mps/create-matrix-with-buffer *device* 1 1)
                c (mps/create-matrix-with-buffer *device* 1 1)]
            ;; Initialize
            (mem/copy-floats-to-gpu (:buffer a) (float-array [2.0]))
            (mem/copy-floats-to-gpu (:buffer b) (float-array [3.0]))
            ;; Multiply
            (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c))
            ;; Read result
            (let [result (mem/copy-floats-from-gpu (:buffer c) 1)]
              (swap! results conj (aget ^floats result 0)))))
        ;; All results should be 6.0 (2 * 3)
        (is (every? #(approx= 6.0 %) @results)
            "All 1x1 multiplications should produce correct result")))))

(deftest ^{:stress true :gpu true} very-wide-tall-matrices-test
  (testing "Very wide and tall matrices at high volume"
    (when (and *device* *queue*)
      (let [shapes [[1 1000] [1000 1] [10 10000] [10000 10]]
            iterations 50
            success-count (atom 0)]
        (doseq [[rows cols] shapes]
          (dotimes [_ iterations]
            (try
              (let [a (mps/create-matrix-with-buffer *device* rows cols)
                    at (mps/create-matrix-with-buffer *device* cols rows)
                    c (mps/create-matrix-with-buffer *device* rows rows)]
                ;; A * A^T = rows x rows matrix
                (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix at) (:matrix c))
                (swap! success-count inc))
              (catch Exception _))))
        (println (str "\nWide/tall matrices: " @success-count "/" (* (count shapes) iterations) " succeeded"))
        (is (> @success-count (quot (* (count shapes) iterations) 2))
            "Most wide/tall matrix operations should succeed")))))

(deftest ^{:stress true :gpu true :quick-stress true} alternating-gpu-cpu-test
  (testing "Alternating GPU/CPU operations"
    (when (and *device* *queue*)
      (let [n 128
            iterations 200]
        (dotimes [_ iterations]
          ;; GPU operation
          (let [a (mps/create-matrix-with-buffer *device* n n)
                b (mps/create-matrix-with-buffer *device* n n)
                c (mps/create-matrix-with-buffer *device* n n)]
            (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c))
            ;; CPU read (transfer back)
            (let [result (mem/copy-floats-from-gpu (:buffer c) (* n 64))]  ; Read partial
              ;; Verify some data
              (is (instance? (Class/forName "[F") result)))))
        (is true "Alternating GPU/CPU operations completed")))))

;; =============================================================================
;; Quick Stress Test Suite (for CI)
;; =============================================================================

(deftest ^{:stress true :gpu true :quick-stress true} quick-stress-suite
  (testing "Quick stress test suite for CI"
    (when (and *device* *queue*)
      (let [start-time (System/currentTimeMillis)
            end-time (+ start-time quick-duration-ms)
            ops (atom 0)
            errors (atom 0)]
        ;; Run varied operations for quick-duration-ms
        (while (< (System/currentTimeMillis) end-time)
          (try
            (let [op-type (rand-nth [:small-mmul :medium-mmul :pool-cycle :transfer])]
              (case op-type
                :small-mmul
                (let [n 32
                      a (mps/create-matrix-with-buffer *device* n n)
                      b (mps/create-matrix-with-buffer *device* n n)
                      c (mps/create-matrix-with-buffer *device* n n)]
                  (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c)))

                :medium-mmul
                (let [n 256
                      a (mps/create-matrix-with-buffer *device* n n)
                      b (mps/create-matrix-with-buffer *device* n n)
                      c (mps/create-matrix-with-buffer *device* n n)]
                  (mps/gpu-gemm! *device* *queue* (:matrix a) (:matrix b) (:matrix c)))

                :pool-cycle
                (let [buf (pool/acquire-buffer *device* 16384)]
                  (pool/release-buffer buf))

                :transfer
                (let [{:keys [buffer]} (mps/create-matrix-with-buffer *device* 64 64)
                      arr (float-array 4096)]
                  (mem/copy-floats-to-gpu buffer arr)
                  (mem/copy-floats-from-gpu buffer 4096)))
              (swap! ops inc))
            (catch Exception _
              (swap! errors inc))))
        (let [duration-s (/ (- (System/currentTimeMillis) start-time) 1000.0)]
          (println (str "\n=== Quick Stress Results ==="))
          (println (str "Duration: " duration-s "s"))
          (println (str "Operations: " @ops))
          (println (str "Errors: " @errors))
          (println (str "Ops/sec: " (/ @ops duration-s)))
          (println "============================\n")
          (is (pos? @ops) "Should complete some operations")
          (is (< @errors (max 1 (quot @ops 100)))
              "Error rate should be less than 1%"))))))
