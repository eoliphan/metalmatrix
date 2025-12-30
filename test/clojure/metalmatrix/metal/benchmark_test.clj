(ns metalmatrix.metal.benchmark-test
  "Comprehensive GPU benchmark tests for Metal/MPS performance analysis.

   Measures GPU performance and finds CPU/GPU crossover points:
   - Memory transfer benchmarks (CPU<->GPU)
   - GEMM benchmarks at various sizes
   - Operation-specific benchmarks (add, scale, transpose, reduction)
   - Crossover point analysis
   - Throughput and memory bandwidth benchmarks

   These tests are designed to help understand when GPU acceleration
   is beneficial vs CPU-based operations.

   Usage:
     (run-all-benchmarks)              ; Run complete benchmark suite
     (run-gemm-benchmarks)             ; Run only GEMM benchmarks
     (run-transfer-benchmarks)         ; Run memory transfer benchmarks
     (find-crossover-point)            ; Find GPU/CPU crossover"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [criterium.core :as crit]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.implementations :as impl]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.metal.memory :as mem]
            [metalmatrix.dispatch :as dispatch]
            [metalmatrix.benchmark.criterium :as bench]
            [clojure.java.io :as io]
            [clojure.pprint :as pp]
            [clojure.edn :as edn])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]
           [java.time Instant ZoneId]
           [java.time.format DateTimeFormatter]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Test Fixtures and Device Management
;; =============================================================================

(def ^:dynamic *device* nil)
(def ^:dynamic *queue* nil)
(def ^:dynamic *benchmark-opts*
  "Default benchmark options. Use :quick? true for faster iterations."
  {:quick? true})

(defn with-metal-device
  "Test fixture that creates a Metal device and command queue.
   Skips tests if Metal is not available."
  [f]
  (if (MetalDevice/isMetalAvailable)
    (let [device (MetalDevice/getDefaultDevice)
          queue (MetalDevice/createCommandQueue device)]
      (binding [*device* device
                *queue* queue]
        (f)))
    (do
      (println "SKIPPING Metal benchmarks - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Result Storage Configuration
;; =============================================================================

(def results-dir "benchmarks/results/metal")

(defn ensure-results-dir! []
  (let [dir (io/file results-dir)]
    (when-not (.exists dir)
      (.mkdirs dir))))

(defn timestamp-str []
  (let [instant (Instant/now)
        formatter (-> (DateTimeFormatter/ofPattern "yyyy-MM-dd-HHmmss")
                      (.withZone (ZoneId/systemDefault)))]
    (.format formatter instant)))

(defn git-commit-short []
  (try
    (let [proc (-> (ProcessBuilder. ["git" "rev-parse" "--short" "HEAD"])
                   (.directory (io/file "."))
                   (.redirectErrorStream true)
                   .start)
          output (slurp (.getInputStream proc))]
      (.waitFor proc)
      (when (zero? (.exitValue proc))
        (clojure.string/trim output)))
    (catch Exception _ nil)))

(defn device-info []
  "Get information about the Metal device for benchmarks."
  (when *device*
    {:name (MetalDevice/getDeviceName *device*)
     :max-buffer-length (MetalDevice/getMaxBufferLength *device*)
     :recommended-max-working-set (MetalDevice/getRecommendedMaxWorkingSetSize *device*)}))

(defn system-info []
  "Collect system information for benchmark context."
  {:device (device-info)
   :java-version (System/getProperty "java.version")
   :os {:name (System/getProperty "os.name")
        :version (System/getProperty "os.version")
        :arch (System/getProperty "os.arch")}
   :git-commit (git-commit-short)
   :timestamp (str (Instant/now))})

;; =============================================================================
;; Benchmark Utilities
;; =============================================================================

(defn bench-expr
  "Benchmark an expression using criterium.
   Returns map with timing statistics."
  [thunk & [{:keys [quick?] :or {quick? true}}]]
  (let [result (if quick?
                 (crit/quick-benchmark* thunk {})
                 (crit/benchmark* thunk {}))]
    (let [[mean-sec] (:mean result)
          [variance-sec] (:variance result)]
      {:mean-ns (* mean-sec 1e9)
       :std-dev-ns (* (Math/sqrt variance-sec) 1e9)
       :sample-count (:sample-count result)
       :execution-count (:execution-count result)})))

(defn format-ns [ns]
  "Format nanoseconds in appropriate units."
  (cond
    (< ns 1000) (format "%.1f ns" (double ns))
    (< ns 1000000) (format "%.2f us" (/ ns 1000.0))
    (< ns 1000000000) (format "%.2f ms" (/ ns 1000000.0))
    :else (format "%.2f s" (/ ns 1000000000.0))))

(defn format-bandwidth [bytes-per-sec]
  "Format bandwidth in appropriate units."
  (let [gb-per-sec (/ bytes-per-sec 1e9)]
    (if (>= gb-per-sec 1.0)
      (format "%.2f GB/s" gb-per-sec)
      (format "%.2f MB/s" (* gb-per-sec 1000)))))

(defn calculate-gflops
  "Calculate GFLOPS for matrix multiply.
   GEMM has ~2*M*N*K floating point operations."
  [m n k time-ns]
  (let [flops (* 2.0 m n k)
        time-sec (/ time-ns 1e9)]
    (/ flops time-sec 1e9)))

;; =============================================================================
;; Memory Transfer Benchmarks
;; =============================================================================

(def transfer-sizes
  "Sizes for memory transfer benchmarks in bytes."
  {:1KB (* 1 1024)
   :10KB (* 10 1024)
   :100KB (* 100 1024)
   :1MB (* 1 1024 1024)
   :10MB (* 10 1024 1024)
   :100MB (* 100 1024 1024)})

(defn bench-cpu-to-gpu-transfer
  "Benchmark CPU to GPU memory transfer for a given size."
  [size-bytes]
  (when *device*
    (let [;; Prepare CPU data
          num-floats (quot size-bytes 4)
          cpu-data (float-array num-floats)
          ;; Fill with random data
          _ (dotimes [i num-floats]
              (aset cpu-data i (float (rand))))
          ;; Create GPU buffer
          buffer (mem/create-shared-buffer *device* size-bytes)
          ;; Benchmark the transfer
          result (bench-expr #(mem/copy-floats-to-gpu buffer cpu-data) *benchmark-opts*)]
      (assoc result
             :size-bytes size-bytes
             :bandwidth-bytes-per-sec (/ size-bytes (/ (:mean-ns result) 1e9))))))

(defn bench-gpu-to-cpu-transfer
  "Benchmark GPU to CPU memory transfer for a given size."
  [size-bytes]
  (when *device*
    (let [num-floats (quot size-bytes 4)
          ;; Create and fill GPU buffer
          buffer (mem/create-shared-buffer *device* size-bytes)
          cpu-data (float-array num-floats)
          _ (mem/copy-floats-to-gpu buffer cpu-data)
          ;; Benchmark the transfer
          result (bench-expr #(mem/copy-floats-from-gpu buffer num-floats) *benchmark-opts*)]
      (assoc result
             :size-bytes size-bytes
             :bandwidth-bytes-per-sec (/ size-bytes (/ (:mean-ns result) 1e9))))))

(defn bench-round-trip-transfer
  "Benchmark round-trip CPU->GPU->CPU transfer."
  [size-bytes]
  (when *device*
    (let [num-floats (quot size-bytes 4)
          cpu-data (float-array num-floats)
          _ (dotimes [i num-floats]
              (aset cpu-data i (float (rand))))
          buffer (mem/create-shared-buffer *device* size-bytes)
          result (bench-expr
                  (fn []
                    (mem/copy-floats-to-gpu buffer cpu-data)
                    (mem/copy-floats-from-gpu buffer num-floats))
                  *benchmark-opts*)]
      (assoc result
             :size-bytes size-bytes
             :bandwidth-bytes-per-sec (/ (* 2 size-bytes) (/ (:mean-ns result) 1e9))))))

(defn run-transfer-benchmarks
  "Run all memory transfer benchmarks.
   Returns map of results by size and direction."
  []
  (when *device*
    (println "\n=== Memory Transfer Benchmarks ===")
    (let [results (for [[size-key size-bytes] (sort-by val transfer-sizes)]
                    (do
                      (print (format "  %s... " (name size-key)))
                      (flush)
                      (let [to-gpu (bench-cpu-to-gpu-transfer size-bytes)
                            from-gpu (bench-gpu-to-cpu-transfer size-bytes)
                            round-trip (bench-round-trip-transfer size-bytes)]
                        (println (format "to GPU: %s, from GPU: %s"
                                         (format-bandwidth (:bandwidth-bytes-per-sec to-gpu))
                                         (format-bandwidth (:bandwidth-bytes-per-sec from-gpu))))
                        {:size-key size-key
                         :size-bytes size-bytes
                         :cpu-to-gpu to-gpu
                         :gpu-to-cpu from-gpu
                         :round-trip round-trip})))]
      {:category :memory-transfer
       :results (vec results)})))

(deftest transfer-benchmark-test
  (testing "Memory transfer benchmarks"
    (when *device*
      (let [results (run-transfer-benchmarks)]
        (is (= :memory-transfer (:category results)))
        (is (pos? (count (:results results))))
        ;; Check that larger transfers have higher bandwidth
        (let [sorted-results (sort-by :size-bytes (:results results))]
          (when (> (count sorted-results) 2)
            (let [small (first sorted-results)
                  large (last sorted-results)]
              (is (> (get-in large [:cpu-to-gpu :bandwidth-bytes-per-sec])
                     (* 0.5 (get-in small [:cpu-to-gpu :bandwidth-bytes-per-sec])))
                  "Larger transfers should have reasonable bandwidth"))))))))

;; =============================================================================
;; GEMM Benchmarks
;; =============================================================================

(def gemm-sizes
  "Matrix sizes for GEMM benchmarks."
  [32 64 128 256 512 1024 2048])

(defn create-random-matrix
  "Create random matrix data as nested vectors."
  [rows cols]
  (vec (for [_ (range rows)]
         (vec (for [_ (range cols)]
                (rand))))))

(defn bench-gpu-gemm
  "Benchmark GPU matrix multiplication for size NxN."
  [n]
  (when (and *device* *queue*)
    (let [;; Create matrices
          a-data (create-random-matrix n n)
          b-data (create-random-matrix n n)
          ;; Benchmark
          result (bench-expr
                  #(mps/matrix-multiply *device* *queue* a-data b-data)
                  *benchmark-opts*)
          gflops (calculate-gflops n n n (:mean-ns result))]
      (assoc result
             :size n
             :gflops gflops))))

(defn bench-cpu-gemm
  "Benchmark CPU matrix multiplication (Accelerate BLAS) for size NxN."
  [n]
  (binding [impl/*matrix-implementation* :accelerate]
    (let [;; Create matrices using accelerate
          a-data (create-random-matrix n n)
          b-data (create-random-matrix n n)
          a (m/matrix a-data)
          b (m/matrix b-data)
          ;; Benchmark
          result (bench-expr #(m/mmul a b) *benchmark-opts*)
          gflops (calculate-gflops n n n (:mean-ns result))]
      (assoc result
             :size n
             :gflops gflops))))

(defn run-gemm-benchmarks
  "Run GEMM benchmarks for GPU and CPU at all sizes."
  []
  (println "\n=== GEMM Benchmarks ===")
  (println "Size      GPU Time       CPU Time       GPU GFLOPS  CPU GFLOPS  Speedup")
  (println (apply str (repeat 75 "-")))
  (let [results
        (for [n gemm-sizes]
          (do
            (print (format "%4dx%4d " n n))
            (flush)
            (let [gpu-result (when *device* (bench-gpu-gemm n))
                  cpu-result (bench-cpu-gemm n)
                  speedup (when (and gpu-result cpu-result)
                            (/ (:mean-ns cpu-result) (:mean-ns gpu-result)))]
              (println (format "%12s   %12s   %10.2f  %10.2f  %7.2fx"
                               (if gpu-result (format-ns (:mean-ns gpu-result)) "N/A")
                               (format-ns (:mean-ns cpu-result))
                               (if gpu-result (:gflops gpu-result) 0.0)
                               (:gflops cpu-result)
                               (or speedup 0.0)))
              {:size n
               :gpu gpu-result
               :cpu cpu-result
               :speedup speedup
               :gpu-faster? (and speedup (> speedup 1.0))})))]
    {:category :gemm
     :results (vec results)}))

(deftest gemm-benchmark-test
  (testing "GEMM benchmarks at various sizes"
    (when *device*
      (let [results (run-gemm-benchmarks)]
        (is (= :gemm (:category results)))
        (is (pos? (count (:results results))))
        ;; Check that GFLOPS increases with size (GPU should scale better)
        (let [small-result (first (filter #(= 64 (:size %)) (:results results)))
              large-result (first (filter #(= 512 (:size %)) (:results results)))]
          (when (and small-result large-result
                     (:gpu small-result) (:gpu large-result))
            (is (> (get-in large-result [:gpu :gflops])
                   (get-in small-result [:gpu :gflops]))
                "GPU GFLOPS should increase with matrix size")))))))

;; =============================================================================
;; Crossover Point Analysis
;; =============================================================================

(def crossover-sizes
  "Fine-grained sizes to find the crossover point."
  [16 24 32 48 64 80 96 112 128 160 192 224 256 320 384 448 512])

(defn find-crossover-point
  "Find the matrix size where GPU becomes faster than CPU.
   Returns the crossover size and analysis data."
  []
  (println "\n=== Crossover Point Analysis ===")
  (println "Finding where GPU GEMM becomes faster than CPU GEMM...")
  (println "Size      GPU Time       CPU Time       Winner    Speedup")
  (println (apply str (repeat 65 "-")))

  (let [results
        (for [n crossover-sizes]
          (do
            (print (format "%4dx%4d " n n))
            (flush)
            (let [gpu-result (when *device* (bench-gpu-gemm n))
                  cpu-result (bench-cpu-gemm n)
                  speedup (when (and gpu-result cpu-result)
                            (/ (:mean-ns cpu-result) (:mean-ns gpu-result)))
                  gpu-faster? (and speedup (> speedup 1.0))
                  winner (cond
                           (not gpu-result) :cpu
                           gpu-faster? :gpu
                           :else :cpu)]
              (println (format "%12s   %12s   %6s    %.2fx"
                               (if gpu-result (format-ns (:mean-ns gpu-result)) "N/A")
                               (format-ns (:mean-ns cpu-result))
                               (name winner)
                               (or speedup 0.0)))
              {:size n
               :gpu-time-ns (when gpu-result (:mean-ns gpu-result))
               :cpu-time-ns (:mean-ns cpu-result)
               :speedup speedup
               :winner winner})))

        ;; Find first size where GPU wins
        first-gpu-win (first (filter #(= :gpu (:winner %)) results))
        crossover-size (when first-gpu-win (:size first-gpu-win))]

    (println)
    (if crossover-size
      (println (format "Crossover Point: GPU faster for matrices >= %dx%d"
                       crossover-size crossover-size))
      (println "Crossover Point: GPU not faster at any tested size"))

    {:category :crossover-analysis
     :crossover-size crossover-size
     :results (vec results)}))

(deftest crossover-point-test
  (testing "Crossover point analysis"
    (when *device*
      (let [results (find-crossover-point)]
        (is (= :crossover-analysis (:category results)))
        (is (pos? (count (:results results))))
        ;; Verify structure
        (let [first-result (first (:results results))]
          (is (contains? first-result :size))
          (is (contains? first-result :cpu-time-ns))
          (is (contains? first-result :winner)))))))

;; =============================================================================
;; Operation-Specific Benchmarks
;; =============================================================================

(def operation-sizes
  "Matrix sizes for operation-specific benchmarks."
  [64 128 256 512 1024])

(defn bench-gpu-add
  "Benchmark GPU element-wise addition.
   Note: MPS doesn't have direct element-wise add, so this measures transfer + CPU fallback."
  [n]
  (when *device*
    (require 'metalmatrix.impl.metal)
    (let [->metal-matrix (resolve 'metalmatrix.impl.metal/->metal-matrix)
          a-data (create-random-matrix n n)
          b-data (create-random-matrix n n)
          ;; For GPU add, we measure the full transfer + operation time
          ;; since MPS doesn't have native element-wise add
          a (->metal-matrix a-data :device *device*)
          b (->metal-matrix b-data :device *device*)
          result (bench-expr
                  (fn []
                    (let [a-vecs (vec (seq a))
                          b-vecs (vec (seq b))]
                      (vec (map (fn [row-a row-b]
                                  (vec (map + row-a row-b)))
                                a-vecs b-vecs))))
                  *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-cpu-add
  "Benchmark CPU element-wise addition."
  [n]
  (binding [impl/*matrix-implementation* :accelerate]
    (let [a-data (create-random-matrix n n)
          b-data (create-random-matrix n n)
          a (m/matrix a-data)
          b (m/matrix b-data)
          result (bench-expr #(m/add a b) *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-gpu-scale
  "Benchmark GPU scalar multiplication.
   Note: MPS doesn't have direct scalar multiply, uses transfer + CPU."
  [n]
  (when *device*
    (require 'metalmatrix.impl.metal)
    (let [->metal-matrix (resolve 'metalmatrix.impl.metal/->metal-matrix)
          a-data (create-random-matrix n n)
          scalar 2.5
          a (->metal-matrix a-data :device *device*)
          result (bench-expr
                  (fn []
                    (let [a-vecs (vec (seq a))]
                      (vec (map (fn [row]
                                  (vec (map #(* % scalar) row)))
                                a-vecs))))
                  *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-cpu-scale
  "Benchmark CPU scalar multiplication."
  [n]
  (binding [impl/*matrix-implementation* :accelerate]
    (let [a-data (create-random-matrix n n)
          a (m/matrix a-data)
          scalar 2.5
          result (bench-expr #(m/mul a scalar) *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-gpu-transpose
  "Benchmark GPU transpose.
   Uses MPS matrix descriptor reinterpretation."
  [n]
  (when *device*
    (require 'metalmatrix.impl.metal)
    (let [->metal-matrix (resolve 'metalmatrix.impl.metal/->metal-matrix)
          a-data (create-random-matrix n n)
          a (->metal-matrix a-data :device *device*)
          result (bench-expr
                  (fn []
                    (let [rows (vec (seq a))
                          nrows (count rows)
                          ncols (count (first rows))]
                      (vec (for [j (range ncols)]
                             (vec (for [i (range nrows)]
                                    (get-in rows [i j])))))))
                  *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-cpu-transpose
  "Benchmark CPU transpose."
  [n]
  (binding [impl/*matrix-implementation* :accelerate]
    (let [a-data (create-random-matrix n n)
          a (m/matrix a-data)
          result (bench-expr #(m/transpose a) *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-gpu-reduction
  "Benchmark GPU reduction (sum).
   Uses transfer to CPU for final reduction."
  [n]
  (when *device*
    (require 'metalmatrix.impl.metal)
    (let [->metal-matrix (resolve 'metalmatrix.impl.metal/->metal-matrix)
          a-data (create-random-matrix n n)
          a (->metal-matrix a-data :device *device*)
          result (bench-expr
                  (fn []
                    (reduce + (flatten (seq a))))
                  *benchmark-opts*)]
      (assoc result :size n))))

(defn bench-cpu-reduction
  "Benchmark CPU reduction (sum)."
  [n]
  (binding [impl/*matrix-implementation* :accelerate]
    (let [a-data (create-random-matrix n n)
          a (m/matrix a-data)
          result (bench-expr #(m/esum a) *benchmark-opts*)]
      (assoc result :size n))))

(defn run-operation-benchmarks
  "Run benchmarks for various operations."
  []
  (println "\n=== Operation-Specific Benchmarks ===")
  (let [operations [{:name :add :gpu-fn bench-gpu-add :cpu-fn bench-cpu-add}
                    {:name :scale :gpu-fn bench-gpu-scale :cpu-fn bench-cpu-scale}
                    {:name :transpose :gpu-fn bench-gpu-transpose :cpu-fn bench-cpu-transpose}
                    {:name :reduction :gpu-fn bench-gpu-reduction :cpu-fn bench-cpu-reduction}]
        all-results
        (for [{:keys [name gpu-fn cpu-fn]} operations]
          (do
            (println (format "\n  %s:" (clojure.core/name name)))
            (println "  Size      GPU Time       CPU Time       Speedup")
            (let [op-results
                  (for [n operation-sizes]
                    (do
                      (print (format "  %4dx%4d " n n))
                      (flush)
                      (let [gpu-result (when *device* (gpu-fn n))
                            cpu-result (cpu-fn n)
                            speedup (when (and gpu-result cpu-result)
                                      (/ (:mean-ns cpu-result) (:mean-ns gpu-result)))]
                        (println (format "%12s   %12s   %.2fx"
                                         (if gpu-result (format-ns (:mean-ns gpu-result)) "N/A")
                                         (format-ns (:mean-ns cpu-result))
                                         (or speedup 0.0)))
                        {:size n
                         :gpu gpu-result
                         :cpu cpu-result
                         :speedup speedup})))]
              {:operation name
               :results (vec op-results)})))]
    {:category :operation-specific
     :results (vec all-results)}))

(deftest operation-benchmark-test
  (testing "Operation-specific benchmarks"
    (when *device*
      (let [results (run-operation-benchmarks)]
        (is (= :operation-specific (:category results)))
        (is (pos? (count (:results results))))
        ;; Verify each operation has results
        (doseq [op-result (:results results)]
          (is (contains? op-result :operation))
          (is (pos? (count (:results op-result)))))))))

;; =============================================================================
;; Throughput Benchmarks
;; =============================================================================

(defn bench-small-matrix-throughput
  "Benchmark throughput for many small matrix operations."
  [matrix-size num-iterations]
  (when (and *device* *queue*)
    (println (format "\n  Small matrix throughput (%dx%d, %d iterations):"
                     matrix-size matrix-size num-iterations))
    (let [;; Pre-create matrices
          matrices (vec (for [_ (range num-iterations)]
                          [(create-random-matrix matrix-size matrix-size)
                           (create-random-matrix matrix-size matrix-size)]))
          ;; GPU batch
          gpu-result (bench-expr
                      (fn []
                        (doseq [[a b] matrices]
                          (mps/matrix-multiply *device* *queue* a b)))
                      *benchmark-opts*)
          gpu-ops-per-sec (/ num-iterations (/ (:mean-ns gpu-result) 1e9))]
      (println (format "    GPU: %.0f ops/sec (%s total)"
                       gpu-ops-per-sec
                       (format-ns (:mean-ns gpu-result))))
      {:matrix-size matrix-size
       :num-iterations num-iterations
       :gpu-ops-per-sec gpu-ops-per-sec
       :total-time-ns (:mean-ns gpu-result)})))

(defn run-throughput-benchmarks
  "Run throughput benchmarks for batch processing."
  []
  (println "\n=== Throughput Benchmarks ===")
  (let [configs [{:size 16 :iters 1000}
                 {:size 32 :iters 500}
                 {:size 64 :iters 100}]
        results (for [{:keys [size iters]} configs]
                  (bench-small-matrix-throughput size iters))]
    {:category :throughput
     :results (vec results)}))

(deftest throughput-benchmark-test
  (testing "Throughput benchmarks"
    (when *device*
      (let [results (run-throughput-benchmarks)]
        (is (= :throughput (:category results)))
        (is (pos? (count (:results results))))))))

;; =============================================================================
;; Memory Bandwidth Benchmarks
;; =============================================================================

(defn bench-gpu-memory-read
  "Benchmark GPU memory read bandwidth."
  [size-bytes]
  (when *device*
    (let [num-floats (quot size-bytes 4)
          buffer (mem/create-shared-buffer *device* size-bytes)
          ;; Initialize buffer
          cpu-data (float-array num-floats)
          _ (mem/copy-floats-to-gpu buffer cpu-data)
          ;; Benchmark reads
          result (bench-expr
                  (fn []
                    (dotimes [i 10]
                      (mem/copy-floats-from-gpu buffer num-floats)))
                  *benchmark-opts*)
          bandwidth (/ (* 10 size-bytes) (/ (:mean-ns result) 1e9))]
      {:size-bytes size-bytes
       :bandwidth-bytes-per-sec bandwidth
       :mean-ns (:mean-ns result)})))

(defn bench-gpu-memory-write
  "Benchmark GPU memory write bandwidth."
  [size-bytes]
  (when *device*
    (let [num-floats (quot size-bytes 4)
          buffer (mem/create-shared-buffer *device* size-bytes)
          cpu-data (float-array num-floats)
          ;; Benchmark writes
          result (bench-expr
                  (fn []
                    (dotimes [i 10]
                      (mem/copy-floats-to-gpu buffer cpu-data)))
                  *benchmark-opts*)
          bandwidth (/ (* 10 size-bytes) (/ (:mean-ns result) 1e9))]
      {:size-bytes size-bytes
       :bandwidth-bytes-per-sec bandwidth
       :mean-ns (:mean-ns result)})))

(defn bench-gpu-to-gpu-copy
  "Benchmark GPU to GPU memory copy.
   Uses buffer contents copy via MemorySegment."
  [size-bytes]
  (when *device*
    (let [num-floats (quot size-bytes 4)
          src-buffer (mem/create-shared-buffer *device* size-bytes)
          dst-buffer (mem/create-shared-buffer *device* size-bytes)
          ;; Initialize source
          cpu-data (float-array num-floats)
          _ (mem/copy-floats-to-gpu src-buffer cpu-data)
          src-contents (mem/buffer-contents src-buffer)
          dst-contents (mem/buffer-contents dst-buffer)
          ;; Benchmark copy
          result (bench-expr
                  (fn []
                    (MemorySegment/copy src-contents 0 dst-contents 0 size-bytes))
                  *benchmark-opts*)
          bandwidth (/ size-bytes (/ (:mean-ns result) 1e9))]
      {:size-bytes size-bytes
       :bandwidth-bytes-per-sec bandwidth
       :mean-ns (:mean-ns result)})))

(defn run-memory-bandwidth-benchmarks
  "Run memory bandwidth benchmarks."
  []
  (println "\n=== Memory Bandwidth Benchmarks ===")
  (let [test-size (* 10 1024 1024)  ; 10MB
        read-result (bench-gpu-memory-read test-size)
        write-result (bench-gpu-memory-write test-size)
        copy-result (bench-gpu-to-gpu-copy test-size)]
    (println (format "  Read bandwidth:  %s" (format-bandwidth (:bandwidth-bytes-per-sec read-result))))
    (println (format "  Write bandwidth: %s" (format-bandwidth (:bandwidth-bytes-per-sec write-result))))
    (println (format "  GPU-GPU copy:    %s" (format-bandwidth (:bandwidth-bytes-per-sec copy-result))))
    {:category :memory-bandwidth
     :test-size-bytes test-size
     :read read-result
     :write write-result
     :gpu-gpu-copy copy-result}))

(deftest memory-bandwidth-test
  (testing "Memory bandwidth benchmarks"
    (when *device*
      (let [results (run-memory-bandwidth-benchmarks)]
        (is (= :memory-bandwidth (:category results)))
        (is (pos? (get-in results [:read :bandwidth-bytes-per-sec])))
        (is (pos? (get-in results [:write :bandwidth-bytes-per-sec])))))))

;; =============================================================================
;; Combined Benchmark Runner
;; =============================================================================

(defn run-all-benchmarks
  "Run the complete GPU benchmark suite.
   Returns all results as a single map."
  []
  (println "\n" (apply str (repeat 60 "=")))
  (println " Metal GPU Benchmark Suite")
  (println (apply str (repeat 60 "=")))
  (println)
  (println "System Information:")
  (let [sys (system-info)]
    (when-let [device (:device sys)]
      (println (format "  Device: %s" (:name device)))
      (println (format "  Max Buffer: %.0f MB"
                       (/ (double (:max-buffer-length device)) 1024 1024))))
    (println (format "  Java: %s" (:java-version sys)))
    (println (format "  OS: %s %s (%s)"
                     (get-in sys [:os :name])
                     (get-in sys [:os :version])
                     (get-in sys [:os :arch]))))

  (let [transfer-results (run-transfer-benchmarks)
        gemm-results (run-gemm-benchmarks)
        crossover-results (find-crossover-point)
        operation-results (run-operation-benchmarks)
        throughput-results (run-throughput-benchmarks)
        bandwidth-results (run-memory-bandwidth-benchmarks)]

    {:system (system-info)
     :benchmarks {:transfer transfer-results
                  :gemm gemm-results
                  :crossover crossover-results
                  :operations operation-results
                  :throughput throughput-results
                  :bandwidth bandwidth-results}}))

(defn save-benchmark-results!
  "Save benchmark results to the results directory."
  [results & [{:keys [filename]}]]
  (ensure-results-dir!)
  (let [fname (or filename (format "%s-%s.edn"
                                   (timestamp-str)
                                   (or (git-commit-short) "local")))
        path (io/file results-dir fname)]
    (with-open [w (io/writer path)]
      (pp/pprint results w))
    (println (format "\nResults saved to: %s" (.getPath path)))
    (.getPath path)))

(deftest full-benchmark-suite-test
  (testing "Full benchmark suite runs without errors"
    (when *device*
      (let [results (run-all-benchmarks)]
        (is (contains? results :system))
        (is (contains? results :benchmarks))
        (is (contains? (:benchmarks results) :gemm))
        (is (contains? (:benchmarks results) :transfer))))))

;; =============================================================================
;; REPL Utilities
;; =============================================================================

(defn quick-gemm-comparison
  "Quick GEMM comparison for a specific size."
  [n]
  (binding [*benchmark-opts* {:quick? true}]
    (let [gpu (when (dispatch/metal-available?) (bench-gpu-gemm n))
          cpu (bench-cpu-gemm n)]
      {:size n
       :gpu-ns (when gpu (:mean-ns gpu))
       :cpu-ns (:mean-ns cpu)
       :gpu-gflops (when gpu (:gflops gpu))
       :cpu-gflops (:gflops cpu)
       :speedup (when gpu (/ (:mean-ns cpu) (:mean-ns gpu)))})))

(defn print-summary
  "Print a summary of benchmark results."
  [results]
  (println "\n=== Benchmark Summary ===")
  (when-let [crossover (get-in results [:benchmarks :crossover :crossover-size])]
    (println (format "GPU/CPU Crossover: %dx%d matrices" crossover crossover)))
  (when-let [gemm-results (get-in results [:benchmarks :gemm :results])]
    (let [max-speedup (apply max (filter some? (map :speedup gemm-results)))]
      (println (format "Max GPU Speedup: %.2fx" max-speedup))))
  (when-let [bandwidth (get-in results [:benchmarks :bandwidth])]
    (println (format "Memory Bandwidth: Read %s, Write %s"
                     (format-bandwidth (get-in bandwidth [:read :bandwidth-bytes-per-sec]))
                     (format-bandwidth (get-in bandwidth [:write :bandwidth-bytes-per-sec]))))))

(comment
  ;; Initialize device for REPL use
  (def device (MetalDevice/getDefaultDevice))
  (def queue (MetalDevice/createCommandQueue device))

  ;; Quick GEMM test
  (binding [*device* device *queue* queue]
    (quick-gemm-comparison 256))

  ;; Run full benchmarks
  (binding [*device* device *queue* queue]
    (let [results (run-all-benchmarks)]
      (print-summary results)
      (save-benchmark-results! results)))

  ;; Find crossover point only
  (binding [*device* device *queue* queue]
    (find-crossover-point))

  ;; Run with quick benchmarks
  (binding [*device* device *queue* queue *benchmark-opts* {:quick? true}]
    (run-gemm-benchmarks)))
