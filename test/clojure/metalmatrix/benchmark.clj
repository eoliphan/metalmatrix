(ns metalmatrix.benchmark
  "Benchmark harness for comparing Metal Matrix (Accelerate) performance against vectorz-clj.

   Provides utilities for timing matrix operations, comparing implementations,
   and generating performance reports with speedup ratios."
  (:require [clojure.core.matrix :as m]
            [clojure.core.matrix.implementations :as impl])
  (:import [java.util Random]))

;; -----------------------------------------------------------------------------
;; Configuration
;; -----------------------------------------------------------------------------

(def ^:dynamic *warmup-iterations*
  "Number of warmup iterations before timing."
  10)

(def ^:dynamic *benchmark-iterations*
  "Number of timed iterations for averaging."
  100)

(def ^:dynamic *gc-before-benchmark*
  "Whether to run GC before each benchmark."
  true)

;; -----------------------------------------------------------------------------
;; Utility Functions
;; -----------------------------------------------------------------------------

(defn random-double-array
  "Generate a random double array of size n."
  [^long n]
  (let [rng (Random.)
        arr (double-array n)]
    (dotimes [i n]
      (aset arr i (.nextDouble rng)))
    arr))

(defn random-matrix-data
  "Generate random matrix data as nested vectors for the given dimensions."
  [rows cols]
  (let [rng (Random.)]
    (vec (repeatedly rows
           #(vec (repeatedly cols (fn [] (.nextDouble rng))))))))

(defn force-gc
  "Force garbage collection and wait for finalization."
  []
  (System/gc)
  (Thread/sleep 50)
  (System/gc))

;; -----------------------------------------------------------------------------
;; Timing Infrastructure
;; -----------------------------------------------------------------------------

(defn nanos->ms
  "Convert nanoseconds to milliseconds."
  [nanos]
  (/ nanos 1000000.0))

(defn nanos->us
  "Convert nanoseconds to microseconds."
  [nanos]
  (/ nanos 1000.0))

(defmacro time-ns
  "Execute body and return elapsed time in nanoseconds."
  [& body]
  `(let [start# (System/nanoTime)
         _# (do ~@body)
         end# (System/nanoTime)]
     (- end# start#)))

(defmacro time-with-result
  "Execute body and return map with :result and :elapsed-ns."
  [& body]
  `(let [start# (System/nanoTime)
         result# (do ~@body)
         end# (System/nanoTime)]
     {:result result#
      :elapsed-ns (- end# start#)}))

(defn warmup
  "Execute thunk for warmup iterations to trigger JIT compilation."
  [thunk iterations]
  (dotimes [_ iterations]
    (thunk)))

(defn benchmark-fn
  "Benchmark a thunk function.
   Returns a map with timing statistics:
   - :mean-ns      Average time in nanoseconds
   - :min-ns       Minimum time
   - :max-ns       Maximum time
   - :std-dev-ns   Standard deviation
   - :iterations   Number of iterations run"
  ([thunk] (benchmark-fn thunk {}))
  ([thunk {:keys [warmup-iterations iterations gc?]
           :or {warmup-iterations *warmup-iterations*
                iterations *benchmark-iterations*
                gc? *gc-before-benchmark*}}]
   ;; Warmup phase
   (warmup thunk warmup-iterations)

   ;; Optional GC
   (when gc? (force-gc))

   ;; Timed phase
   (let [times (long-array iterations)]
     (dotimes [i iterations]
       (aset times i (time-ns (thunk))))

     (let [times-vec (vec times)
           sum (reduce + times-vec)
           mean (/ sum iterations)
           min-t (reduce min times-vec)
           max-t (reduce max times-vec)
           variance (/ (reduce + (map #(let [d (- % mean)] (* d d)) times-vec))
                       iterations)
           std-dev (Math/sqrt variance)]
       {:mean-ns mean
        :min-ns min-t
        :max-ns max-t
        :std-dev-ns std-dev
        :iterations iterations}))))

(defmacro bench
  "Convenience macro for benchmarking an expression.
   Usage: (bench (m/mmul matrix-a matrix-b))"
  [& body]
  `(benchmark-fn (fn [] ~@body)))

;; -----------------------------------------------------------------------------
;; Implementation Switching
;; -----------------------------------------------------------------------------

(defn set-implementation!
  "Set the current matrix implementation.
   Valid implementations: :vectorz, :accelerate, :persistent-vector, :ndarray"
  [impl-key]
  (impl/set-current-implementation impl-key))

(defn get-implementation
  "Get the current matrix implementation keyword."
  []
  impl/*matrix-implementation*)

(defmacro with-implementation
  "Execute body with the specified matrix implementation."
  [impl-key & body]
  `(binding [impl/*matrix-implementation* ~impl-key]
     ~@body))

(defn available-implementations
  "Return a set of available matrix implementations."
  []
  (set (keys impl/KNOWN-IMPLEMENTATIONS)))

;; -----------------------------------------------------------------------------
;; Benchmark Operations
;; -----------------------------------------------------------------------------

(defn bench-matrix-creation
  "Benchmark matrix creation for given dimensions."
  [rows cols & [{:as opts}]]
  (let [data (random-matrix-data rows cols)]
    (benchmark-fn #(m/matrix data) opts)))

(defn bench-element-access
  "Benchmark element access (mget) on a matrix."
  [matrix & [{:as opts}]]
  (let [rows (m/row-count matrix)
        cols (m/column-count matrix)
        mid-row (quot rows 2)
        mid-col (quot cols 2)]
    (benchmark-fn #(m/mget matrix mid-row mid-col) opts)))

(defn bench-element-set
  "Benchmark element setting (mset) on a matrix."
  [matrix & [{:as opts}]]
  (let [rows (m/row-count matrix)
        cols (m/column-count matrix)
        mid-row (quot rows 2)
        mid-col (quot cols 2)]
    (benchmark-fn #(m/mset matrix mid-row mid-col 42.0) opts)))

(defn bench-add
  "Benchmark matrix addition."
  [matrix-a matrix-b & [{:as opts}]]
  (benchmark-fn #(m/add matrix-a matrix-b) opts))

(defn bench-sub
  "Benchmark matrix subtraction."
  [matrix-a matrix-b & [{:as opts}]]
  (benchmark-fn #(m/sub matrix-a matrix-b) opts))

(defn bench-mul
  "Benchmark element-wise multiplication."
  [matrix-a matrix-b & [{:as opts}]]
  (benchmark-fn #(m/mul matrix-a matrix-b) opts))

(defn bench-div
  "Benchmark element-wise division."
  [matrix-a matrix-b & [{:as opts}]]
  (benchmark-fn #(m/div matrix-a matrix-b) opts))

(defn bench-scale
  "Benchmark scalar multiplication."
  [matrix scalar & [{:as opts}]]
  (benchmark-fn #(m/scale matrix scalar) opts))

(defn bench-mmul
  "Benchmark matrix multiplication."
  [matrix-a matrix-b & [{:as opts}]]
  (benchmark-fn #(m/mmul matrix-a matrix-b) opts))

(defn bench-transpose
  "Benchmark matrix transpose."
  [matrix & [{:as opts}]]
  (benchmark-fn #(m/transpose matrix) opts))

(defn bench-dot-product
  "Benchmark vector dot product."
  [vec-a vec-b & [{:as opts}]]
  (benchmark-fn #(m/dot vec-a vec-b) opts))

(defn bench-determinant
  "Benchmark matrix determinant."
  [matrix & [{:as opts}]]
  (benchmark-fn #(m/det matrix) opts))

(defn bench-inverse
  "Benchmark matrix inverse."
  [matrix & [{:as opts}]]
  (benchmark-fn #(m/inverse matrix) opts))

;; -----------------------------------------------------------------------------
;; Comparative Benchmarking
;; -----------------------------------------------------------------------------

(defn compare-implementations
  "Run a benchmark function with two implementations and compare results.

   Arguments:
   - impl-a: First implementation keyword (e.g., :accelerate)
   - impl-b: Second implementation keyword (e.g., :vectorz)
   - setup-fn: Zero-arg function that returns benchmark setup data
   - bench-fn: Function that takes setup data and returns a thunk to benchmark
   - opts: Optional benchmark options

   Returns a map with:
   - :impl-a, :impl-b - Implementation keywords
   - :results-a, :results-b - Timing results for each implementation
   - :speedup - Ratio of impl-b time to impl-a time (> 1 means impl-a is faster)"
  [impl-a impl-b setup-fn bench-fn & [{:as opts}]]
  (let [;; Setup with impl-a
        setup-data-a (with-implementation impl-a (setup-fn))
        thunk-a (bench-fn setup-data-a)
        results-a (benchmark-fn thunk-a opts)

        ;; Setup with impl-b
        setup-data-b (with-implementation impl-b (setup-fn))
        thunk-b (bench-fn setup-data-b)
        results-b (benchmark-fn thunk-b opts)

        speedup (/ (:mean-ns results-b) (:mean-ns results-a))]
    {:impl-a impl-a
     :impl-b impl-b
     :results-a results-a
     :results-b results-b
     :speedup speedup}))

(defn compare-matrix-creation
  "Compare matrix creation performance between two implementations."
  [impl-a impl-b rows cols & [{:as opts}]]
  (let [data (random-matrix-data rows cols)]
    (compare-implementations
      impl-a impl-b
      (constantly data)
      (fn [d] #(m/matrix d))
      opts)))

(defn compare-mmul
  "Compare matrix multiplication performance between two implementations."
  [impl-a impl-b rows-a cols-a cols-b & [{:as opts}]]
  (let [data-a (random-matrix-data rows-a cols-a)
        data-b (random-matrix-data cols-a cols-b)]
    (compare-implementations
      impl-a impl-b
      (fn [] {:a (m/matrix data-a) :b (m/matrix data-b)})
      (fn [{:keys [a b]}] #(m/mmul a b))
      opts)))

(defn compare-add
  "Compare matrix addition performance between two implementations."
  [impl-a impl-b rows cols & [{:as opts}]]
  (let [data-a (random-matrix-data rows cols)
        data-b (random-matrix-data rows cols)]
    (compare-implementations
      impl-a impl-b
      (fn [] {:a (m/matrix data-a) :b (m/matrix data-b)})
      (fn [{:keys [a b]}] #(m/add a b))
      opts)))

(defn compare-dot-product
  "Compare vector dot product performance between two implementations."
  [impl-a impl-b size & [{:as opts}]]
  (let [data-a (vec (repeatedly size #(rand)))
        data-b (vec (repeatedly size #(rand)))]
    (compare-implementations
      impl-a impl-b
      (fn [] {:a (m/matrix data-a) :b (m/matrix data-b)})
      (fn [{:keys [a b]}] #(m/dot a b))
      opts)))

;; -----------------------------------------------------------------------------
;; Benchmark Suite
;; -----------------------------------------------------------------------------

(def default-sizes
  "Default matrix sizes for benchmarking."
  {:small [10 10]
   :medium [100 100]
   :large [500 500]
   :xlarge [1000 1000]})

(defn run-benchmark-suite
  "Run a comprehensive benchmark suite comparing two implementations.

   Options:
   - :sizes - Map of size names to [rows cols] dimensions
   - :operations - Set of operation keywords to benchmark
   - :iterations - Number of benchmark iterations
   - :warmup-iterations - Number of warmup iterations

   Returns a nested map of results organized by operation and size."
  [impl-a impl-b & [{:keys [sizes operations iterations warmup-iterations]
                     :or {sizes default-sizes
                          operations #{:create :add :mmul :dot :element-access}
                          iterations 50
                          warmup-iterations 5}}]]
  (let [opts {:iterations iterations
              :warmup-iterations warmup-iterations}
        results (atom {})]

    (println (format "Benchmark Suite: %s vs %s" (name impl-a) (name impl-b)))
    (println (str (apply str (repeat 60 "="))))

    (doseq [[size-name [rows cols]] sizes]
      (println (format "\nSize: %s (%dx%d)" (name size-name) rows cols))
      (println (str (apply str (repeat 40 "-"))))

      ;; Matrix Creation
      (when (operations :create)
        (print "  Matrix creation... ")
        (flush)
        (let [result (compare-matrix-creation impl-a impl-b rows cols opts)]
          (swap! results assoc-in [:create size-name] result)
          (println (format "speedup: %.2fx" (:speedup result)))))

      ;; Element Access
      (when (operations :element-access)
        (print "  Element access... ")
        (flush)
        (let [data (random-matrix-data rows cols)
              result (compare-implementations
                       impl-a impl-b
                       #(m/matrix data)
                       (fn [mat]
                         (let [r (quot rows 2) c (quot cols 2)]
                           #(m/mget mat r c)))
                       opts)]
          (swap! results assoc-in [:element-access size-name] result)
          (println (format "speedup: %.2fx" (:speedup result)))))

      ;; Addition
      (when (operations :add)
        (print "  Matrix addition... ")
        (flush)
        (let [result (compare-add impl-a impl-b rows cols opts)]
          (swap! results assoc-in [:add size-name] result)
          (println (format "speedup: %.2fx" (:speedup result)))))

      ;; Matrix Multiplication
      (when (operations :mmul)
        (print "  Matrix multiply... ")
        (flush)
        (let [result (compare-mmul impl-a impl-b rows cols cols opts)]
          (swap! results assoc-in [:mmul size-name] result)
          (println (format "speedup: %.2fx" (:speedup result)))))

      ;; Dot Product (for vectors)
      (when (operations :dot)
        (print "  Dot product... ")
        (flush)
        (let [result (compare-dot-product impl-a impl-b (* rows cols) opts)]
          (swap! results assoc-in [:dot size-name] result)
          (println (format "speedup: %.2fx" (:speedup result))))))

    @results))

;; -----------------------------------------------------------------------------
;; Report Generation
;; -----------------------------------------------------------------------------

(defn format-time
  "Format nanoseconds in appropriate units."
  [ns]
  (cond
    (< ns 1000) (format "%.1f ns" (double ns))
    (< ns 1000000) (format "%.2f us" (/ ns 1000.0))
    (< ns 1000000000) (format "%.2f ms" (/ ns 1000000.0))
    :else (format "%.2f s" (/ ns 1000000000.0))))

(defn generate-report
  "Generate a formatted text report from benchmark results."
  [results impl-a impl-b]
  (let [sb (StringBuilder.)]
    (.append sb "\n")
    (.append sb "=============================================================================\n")
    (.append sb (format "              BENCHMARK REPORT: %s vs %s\n"
                        (name impl-a) (name impl-b)))
    (.append sb "=============================================================================\n\n")

    (doseq [[operation sizes] (sort-by key results)]
      (.append sb (format "Operation: %s\n" (name operation)))
      (.append sb (str (apply str (repeat 70 "-")) "\n"))
      (.append sb (format "%-12s | %-15s | %-15s | %-10s | %s\n"
                          "Size" (name impl-a) (name impl-b) "Speedup" "Winner"))
      (.append sb (str (apply str (repeat 70 "-")) "\n"))

      (doseq [[size-name data] (sort-by (fn [[k _]]
                                           (case k :small 0 :medium 1 :large 2 :xlarge 3 4))
                                        sizes)]
        (let [{:keys [results-a results-b speedup]} data
              winner (if (> speedup 1.0) impl-a impl-b)]
          (.append sb (format "%-12s | %-15s | %-15s | %8.2fx  | %s\n"
                              (name size-name)
                              (format-time (:mean-ns results-a))
                              (format-time (:mean-ns results-b))
                              speedup
                              (name winner)))))
      (.append sb "\n"))

    (.append sb "=============================================================================\n")
    (.append sb "Notes:\n")
    (.append sb "  - Speedup > 1.0 means the first implementation is faster\n")
    (.append sb "  - Speedup < 1.0 means the second implementation is faster\n")
    (.append sb "=============================================================================\n")

    (str sb)))

(defn print-report
  "Print a formatted benchmark report."
  [results impl-a impl-b]
  (println (generate-report results impl-a impl-b)))

(defn results->csv
  "Convert benchmark results to CSV format."
  [results impl-a impl-b]
  (let [sb (StringBuilder.)]
    (.append sb "operation,size,impl_a,impl_b,mean_ns_a,mean_ns_b,speedup\n")
    (doseq [[operation sizes] results
            [size-name data] sizes]
      (let [{:keys [results-a results-b speedup]} data]
        (.append sb (format "%s,%s,%s,%s,%.0f,%.0f,%.4f\n"
                            (name operation)
                            (name size-name)
                            (name impl-a)
                            (name impl-b)
                            (double (:mean-ns results-a))
                            (double (:mean-ns results-b))
                            speedup))))
    (str sb)))

;; -----------------------------------------------------------------------------
;; Quick Benchmark Functions
;; -----------------------------------------------------------------------------

(defn quick-compare
  "Quickly compare a single operation between implementations.
   Returns a summary map."
  [impl-a impl-b operation-fn description & [{:as opts}]]
  (println (format "Benchmarking: %s" description))
  (let [result-a (with-implementation impl-a
                   (benchmark-fn operation-fn opts))
        result-b (with-implementation impl-b
                   (benchmark-fn operation-fn opts))
        speedup (/ (:mean-ns result-b) (:mean-ns result-a))]
    {:description description
     :impl-a {:name impl-a :mean-ns (:mean-ns result-a)}
     :impl-b {:name impl-b :mean-ns (:mean-ns result-b)}
     :speedup speedup
     :winner (if (> speedup 1.0) impl-a impl-b)}))

(defn quick-mmul-benchmark
  "Quick matrix multiplication benchmark for common sizes."
  [impl-a impl-b]
  (println "\nQuick Matrix Multiplication Benchmark")
  (println "=====================================")
  (doseq [n [32 64 128 256 512]]
    (let [data-a (random-matrix-data n n)
          data-b (random-matrix-data n n)
          result-a (with-implementation impl-a
                     (let [ma (m/matrix data-a)
                           mb (m/matrix data-b)]
                       (benchmark-fn #(m/mmul ma mb) {:iterations 10})))
          result-b (with-implementation impl-b
                     (let [ma (m/matrix data-a)
                           mb (m/matrix data-b)]
                       (benchmark-fn #(m/mmul ma mb) {:iterations 10})))
          speedup (/ (:mean-ns result-b) (:mean-ns result-a))]
      (println (format "  %4dx%4d: %s = %s, %s = %s, speedup = %.2fx"
                       n n
                       (name impl-a) (format-time (:mean-ns result-a))
                       (name impl-b) (format-time (:mean-ns result-b))
                       speedup)))))

;; -----------------------------------------------------------------------------
;; Entry Point & Examples
;; -----------------------------------------------------------------------------

(defn run-full-comparison
  "Run a full benchmark comparison between :accelerate and :vectorz implementations.
   This is the main entry point for benchmarking."
  ([] (run-full-comparison :accelerate :vectorz))
  ([impl-a impl-b]
   (let [results (run-benchmark-suite impl-a impl-b
                   {:sizes {:small [10 10]
                            :medium [100 100]
                            :large [500 500]}
                    :operations #{:create :add :mmul :dot :element-access}
                    :iterations 50
                    :warmup-iterations 10})]
     (print-report results impl-a impl-b)
     results)))

(comment
  ;; Example usage:

  ;; Set implementation
  (set-implementation! :vectorz)

  ;; Check available implementations
  (available-implementations)

  ;; Simple timing
  (let [m (m/matrix (random-matrix-data 100 100))]
    (bench (m/transpose m)))

  ;; Compare implementations
  (compare-mmul :accelerate :vectorz 100 100 100)

  ;; Run full benchmark suite
  (run-full-comparison :accelerate :vectorz)

  ;; Quick matrix multiplication benchmark
  (quick-mmul-benchmark :accelerate :vectorz)

  ;; Generate CSV report
  (let [results (run-benchmark-suite :accelerate :vectorz)]
    (spit "benchmark-results.csv" (results->csv results :accelerate :vectorz)))

  ;; Custom benchmark
  (quick-compare
    :accelerate :vectorz
    #(m/mmul (m/matrix (random-matrix-data 200 200))
             (m/matrix (random-matrix-data 200 200)))
    "200x200 matrix multiplication")
  )
