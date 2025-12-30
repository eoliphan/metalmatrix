(ns metalmatrix.metal.benchmark-runner
  "CLI runner for Metal GPU benchmarks.

   Provides command-line interface for running specific benchmarks,
   outputting results in various formats, and comparing against baselines.

   Usage:
     clj -M:metal-benchmark                    # Run full suite
     clj -M:metal-benchmark --suite gemm       # Run GEMM benchmarks only
     clj -M:metal-benchmark --suite crossover  # Find crossover point
     clj -M:metal-benchmark --format csv       # Output as CSV
     clj -M:metal-benchmark --compare-baseline # Compare to saved baseline
     clj -M:metal-benchmark --save-baseline    # Save as new baseline

   Benchmark Suites:
     all       - Run all benchmarks (default)
     gemm      - GEMM benchmarks at various sizes
     transfer  - Memory transfer benchmarks
     crossover - CPU/GPU crossover point analysis
     operations - Element-wise, scale, transpose, reduction
     throughput - Small matrix batch throughput
     bandwidth  - Memory bandwidth tests"
  (:require [metalmatrix.metal.benchmark-test :as bench]
            [clojure.tools.cli :refer [parse-opts]]
            [clojure.string :as str]
            [clojure.java.io :as io]
            [clojure.pprint :as pp]
            [clojure.edn :as edn])
  (:import [mm.metal MetalDevice]
           [java.time Instant ZoneId]
           [java.time.format DateTimeFormatter])
  (:gen-class))

;; =============================================================================
;; CLI Options
;; =============================================================================

(def cli-options
  [["-s" "--suite SUITE" "Benchmark suite to run (all, gemm, transfer, crossover, operations, throughput, bandwidth)"
    :default :all
    :parse-fn keyword
    :validate [#{:all :gemm :transfer :crossover :operations :throughput :bandwidth}
               "Must be one of: all, gemm, transfer, crossover, operations, throughput, bandwidth"]]

   ["-f" "--format FORMAT" "Output format (console, csv, edn, json)"
    :default :console
    :parse-fn keyword
    :validate [#{:console :csv :edn :json} "Must be one of: console, csv, edn, json"]]

   ["-o" "--output FILE" "Output file path (defaults to stdout for console, auto-generated for others)"
    :default nil]

   [nil "--sizes SIZES" "Comma-separated matrix sizes to benchmark"
    :default nil
    :parse-fn #(vec (map (fn [s] (Integer/parseInt (str/trim s)))
                         (str/split % #",")))]

   [nil "--save-baseline" "Save results as baseline for future comparisons"
    :default false]

   [nil "--compare-baseline" "Compare results against saved baseline"
    :default false]

   [nil "--quick" "Use quick benchmarks (faster but less accurate)"
    :default true]

   [nil "--full" "Use full benchmarks (slower but more accurate)"
    :default false]

   ["-v" "--verbose" "Verbose output"
    :default false]

   ["-h" "--help" "Show this help"]])

(defn usage [options-summary]
  (->> ["Metal GPU Benchmark Runner"
        ""
        "Usage: clj -M:metal-benchmark [options]"
        ""
        "Options:"
        options-summary
        ""
        "Benchmark Suites:"
        "  all        - Run all benchmarks (default)"
        "  gemm       - Matrix multiplication at various sizes"
        "  transfer   - CPU/GPU memory transfer benchmarks"
        "  crossover  - Find GPU/CPU crossover point"
        "  operations - Element-wise ops (add, scale, transpose, reduce)"
        "  throughput - Small matrix batch processing"
        "  bandwidth  - GPU memory bandwidth tests"
        ""
        "Output Formats:"
        "  console    - Human-readable table output (default)"
        "  csv        - Comma-separated values"
        "  edn        - Clojure EDN format"
        "  json       - JSON format"
        ""
        "Examples:"
        "  clj -M:metal-benchmark                          # Full suite"
        "  clj -M:metal-benchmark --suite gemm --sizes 128,256,512"
        "  clj -M:metal-benchmark --suite crossover --full"
        "  clj -M:metal-benchmark --format csv -o gemm.csv"
        "  clj -M:metal-benchmark --save-baseline"
        "  clj -M:metal-benchmark --compare-baseline"]
       (str/join \newline)))

;; =============================================================================
;; Result Formatting
;; =============================================================================

(defn format-console-gemm
  "Format GEMM results as console table."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "\nGEMM Benchmark Results\n")
    (.append sb (apply str (repeat 75 "=")))
    (.append sb "\n")
    (.append sb "Size      GPU Time       CPU Time       GPU GFLOPS  CPU GFLOPS  Speedup\n")
    (.append sb (apply str (repeat 75 "-")))
    (.append sb "\n")
    (doseq [{:keys [size gpu cpu speedup]} (:results results)]
      (.append sb (format "%4dx%4d %12s   %12s   %10.2f  %10.2f  %7.2fx\n"
                          size size
                          (if gpu (bench/format-ns (:mean-ns gpu)) "N/A")
                          (bench/format-ns (:mean-ns cpu))
                          (if gpu (:gflops gpu) 0.0)
                          (:gflops cpu)
                          (or speedup 0.0))))
    (str sb)))

(defn format-console-transfer
  "Format transfer results as console table."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "\nMemory Transfer Benchmark Results\n")
    (.append sb (apply str (repeat 65 "=")))
    (.append sb "\n")
    (.append sb "Size       CPU->GPU         GPU->CPU         Round-trip\n")
    (.append sb (apply str (repeat 65 "-")))
    (.append sb "\n")
    (doseq [{:keys [size-key cpu-to-gpu gpu-to-cpu round-trip]} (:results results)]
      (.append sb (format "%-8s   %12s     %12s     %12s\n"
                          (name size-key)
                          (bench/format-bandwidth (:bandwidth-bytes-per-sec cpu-to-gpu))
                          (bench/format-bandwidth (:bandwidth-bytes-per-sec gpu-to-cpu))
                          (bench/format-bandwidth (:bandwidth-bytes-per-sec round-trip)))))
    (str sb)))

(defn format-console-crossover
  "Format crossover results as console table."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "\nCrossover Point Analysis\n")
    (.append sb (apply str (repeat 60 "=")))
    (.append sb "\n")
    (.append sb "Size      GPU Time       CPU Time       Winner    Speedup\n")
    (.append sb (apply str (repeat 60 "-")))
    (.append sb "\n")
    (doseq [{:keys [size gpu-time-ns cpu-time-ns winner speedup]} (:results results)]
      (.append sb (format "%4dx%4d %12s   %12s   %6s    %.2fx\n"
                          size size
                          (if gpu-time-ns (bench/format-ns gpu-time-ns) "N/A")
                          (bench/format-ns cpu-time-ns)
                          (name winner)
                          (or speedup 0.0))))
    (.append sb "\n")
    (if-let [crossover (:crossover-size results)]
      (.append sb (format "Crossover Point: GPU faster for matrices >= %dx%d\n"
                          crossover crossover))
      (.append sb "Crossover Point: GPU not faster at any tested size\n"))
    (str sb)))

(defn format-console-operations
  "Format operation benchmarks as console table."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "\nOperation-Specific Benchmark Results\n")
    (.append sb (apply str (repeat 60 "=")))
    (.append sb "\n")
    (doseq [{:keys [operation results]} (:results results)]
      (.append sb (format "\n%s:\n" (str/upper-case (name operation))))
      (.append sb "  Size      GPU Time       CPU Time       Speedup\n")
      (doseq [{:keys [size gpu cpu speedup]} results]
        (.append sb (format "  %4dx%4d %12s   %12s   %.2fx\n"
                            size size
                            (if gpu (bench/format-ns (:mean-ns gpu)) "N/A")
                            (bench/format-ns (:mean-ns cpu))
                            (or speedup 0.0)))))
    (str sb)))

(defn format-console
  "Format all results for console output."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "\n")
    (.append sb (apply str (repeat 70 "=")))
    (.append sb "\n METAL GPU BENCHMARK RESULTS\n")
    (.append sb (apply str (repeat 70 "=")))
    (.append sb "\n")

    ;; System info
    (when-let [sys (:system results)]
      (.append sb "\nSystem Information:\n")
      (when-let [device (:device sys)]
        (.append sb (format "  Device: %s\n" (:name device)))
        (.append sb (format "  Max Buffer: %.0f MB\n"
                            (/ (double (:max-buffer-length device)) 1024 1024))))
      (.append sb (format "  Java: %s\n" (:java-version sys)))
      (.append sb (format "  OS: %s %s\n"
                          (get-in sys [:os :name])
                          (get-in sys [:os :version])))
      (.append sb (format "  Git Commit: %s\n" (or (:git-commit sys) "unknown")))
      (.append sb (format "  Timestamp: %s\n" (:timestamp sys))))

    ;; Individual benchmark results
    (when-let [gemm (get-in results [:benchmarks :gemm])]
      (.append sb (format-console-gemm gemm)))

    (when-let [transfer (get-in results [:benchmarks :transfer])]
      (.append sb (format-console-transfer transfer)))

    (when-let [crossover (get-in results [:benchmarks :crossover])]
      (.append sb (format-console-crossover crossover)))

    (when-let [operations (get-in results [:benchmarks :operations])]
      (.append sb (format-console-operations operations)))

    ;; Summary
    (.append sb "\n")
    (.append sb (apply str (repeat 70 "=")))
    (.append sb "\n SUMMARY\n")
    (.append sb (apply str (repeat 70 "-")))
    (.append sb "\n")

    (when-let [crossover (get-in results [:benchmarks :crossover :crossover-size])]
      (.append sb (format "  GPU/CPU Crossover: %dx%d matrices\n" crossover crossover)))

    (when-let [gemm-results (get-in results [:benchmarks :gemm :results])]
      (when-let [max-speedup (apply max (filter some? (map :speedup gemm-results)))]
        (.append sb (format "  Max GPU Speedup: %.2fx\n" max-speedup))))

    (when-let [bandwidth (get-in results [:benchmarks :bandwidth])]
      (.append sb (format "  Read Bandwidth: %s\n"
                          (bench/format-bandwidth (get-in bandwidth [:read :bandwidth-bytes-per-sec]))))
      (.append sb (format "  Write Bandwidth: %s\n"
                          (bench/format-bandwidth (get-in bandwidth [:write :bandwidth-bytes-per-sec])))))

    (.append sb (apply str (repeat 70 "=")))
    (.append sb "\n")

    (str sb)))

(defn format-csv-gemm
  "Format GEMM results as CSV."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "size,gpu_time_ns,cpu_time_ns,gpu_gflops,cpu_gflops,speedup\n")
    (doseq [{:keys [size gpu cpu speedup]} (:results results)]
      (.append sb (format "%d,%.2f,%.2f,%.2f,%.2f,%.2f\n"
                          size
                          (if gpu (:mean-ns gpu) 0.0)
                          (:mean-ns cpu)
                          (if gpu (:gflops gpu) 0.0)
                          (:gflops cpu)
                          (or speedup 0.0))))
    (str sb)))

(defn format-csv-transfer
  "Format transfer results as CSV."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "size_key,size_bytes,to_gpu_bandwidth,from_gpu_bandwidth,roundtrip_bandwidth\n")
    (doseq [{:keys [size-key size-bytes cpu-to-gpu gpu-to-cpu round-trip]} (:results results)]
      (.append sb (format "%s,%d,%.0f,%.0f,%.0f\n"
                          (name size-key)
                          size-bytes
                          (:bandwidth-bytes-per-sec cpu-to-gpu)
                          (:bandwidth-bytes-per-sec gpu-to-cpu)
                          (:bandwidth-bytes-per-sec round-trip))))
    (str sb)))

(defn format-csv-crossover
  "Format crossover results as CSV."
  [results]
  (let [sb (StringBuilder.)]
    (.append sb "size,gpu_time_ns,cpu_time_ns,winner,speedup\n")
    (doseq [{:keys [size gpu-time-ns cpu-time-ns winner speedup]} (:results results)]
      (.append sb (format "%d,%.2f,%.2f,%s,%.2f\n"
                          size
                          (or gpu-time-ns 0.0)
                          cpu-time-ns
                          (name winner)
                          (or speedup 0.0))))
    (str sb)))

(defn format-csv
  "Format results as CSV based on suite type."
  [results suite]
  (case suite
    :gemm (format-csv-gemm (get-in results [:benchmarks :gemm]))
    :transfer (format-csv-transfer (get-in results [:benchmarks :transfer]))
    :crossover (format-csv-crossover (get-in results [:benchmarks :crossover]))
    ;; Default: format GEMM if available
    (if-let [gemm (get-in results [:benchmarks :gemm])]
      (format-csv-gemm gemm)
      "No CSV-compatible data available")))

(defn format-json
  "Format results as JSON."
  [results]
  ;; Simple JSON serialization (for full JSON support, use cheshire)
  (pr-str results))

(defn format-edn
  "Format results as EDN."
  [results]
  (with-out-str (pp/pprint results)))

;; =============================================================================
;; Baseline Management
;; =============================================================================

(def baseline-dir "benchmarks/results/metal")
(def baseline-file "baseline.edn")

(defn load-baseline []
  "Load the baseline results if available."
  (let [path (io/file baseline-dir baseline-file)]
    (when (.exists path)
      (edn/read-string (slurp path)))))

(defn save-baseline! [results]
  "Save results as the baseline."
  (let [dir (io/file baseline-dir)]
    (when-not (.exists dir)
      (.mkdirs dir))
    (let [path (io/file baseline-dir baseline-file)]
      (with-open [w (io/writer path)]
        (pp/pprint results w))
      (println (format "Baseline saved to: %s" (.getPath path))))))

(defn compare-to-baseline
  "Compare current results to baseline."
  [current-results]
  (if-let [baseline (load-baseline)]
    (let [current-gemm (get-in current-results [:benchmarks :gemm :results])
          baseline-gemm (get-in baseline [:benchmarks :gemm :results])
          comparisons
          (when (and current-gemm baseline-gemm)
            (for [curr current-gemm]
              (let [size (:size curr)
                    base (first (filter #(= (:size %) size) baseline-gemm))
                    curr-speedup (:speedup curr)
                    base-speedup (when base (:speedup base))
                    change (when (and curr-speedup base-speedup)
                             (* 100 (/ (- curr-speedup base-speedup) base-speedup)))]
                {:size size
                 :current-speedup curr-speedup
                 :baseline-speedup base-speedup
                 :percent-change change
                 :status (cond
                           (nil? change) :no-baseline
                           (> change 5) :improved
                           (< change -5) :regressed
                           :else :unchanged)})))]
      {:baseline-timestamp (get-in baseline [:system :timestamp])
       :current-timestamp (get-in current-results [:system :timestamp])
       :comparisons comparisons})
    {:error "No baseline found. Run with --save-baseline first."}))

(defn print-baseline-comparison
  "Print comparison against baseline."
  [comparison]
  (println "\n=== Baseline Comparison ===")
  (if (:error comparison)
    (println (:error comparison))
    (do
      (println (format "Baseline: %s" (:baseline-timestamp comparison)))
      (println (format "Current:  %s" (:current-timestamp comparison)))
      (println)
      (println "Size      Baseline    Current     Change      Status")
      (println (apply str (repeat 60 "-")))
      (doseq [{:keys [size current-speedup baseline-speedup percent-change status]}
              (:comparisons comparison)]
        (println (format "%4dx%4d   %6.2fx     %6.2fx     %+6.1f%%     %s"
                         size size
                         (or baseline-speedup 0.0)
                         (or current-speedup 0.0)
                         (or percent-change 0.0)
                         (name status))))
      (println)
      ;; Summary
      (let [improved (count (filter #(= :improved (:status %)) (:comparisons comparison)))
            regressed (count (filter #(= :regressed (:status %)) (:comparisons comparison)))
            unchanged (count (filter #(= :unchanged (:status %)) (:comparisons comparison)))]
        (println (format "Summary: %d improved, %d regressed, %d unchanged"
                         improved regressed unchanged))))))

;; =============================================================================
;; Suite Runners
;; =============================================================================

(defn run-suite
  "Run a specific benchmark suite."
  [suite opts]
  (case suite
    :all (bench/run-all-benchmarks)
    :gemm {:benchmarks {:gemm (bench/run-gemm-benchmarks)}
           :system (bench/system-info)}
    :transfer {:benchmarks {:transfer (bench/run-transfer-benchmarks)}
               :system (bench/system-info)}
    :crossover {:benchmarks {:crossover (bench/find-crossover-point)}
                :system (bench/system-info)}
    :operations {:benchmarks {:operations (bench/run-operation-benchmarks)}
                 :system (bench/system-info)}
    :throughput {:benchmarks {:throughput (bench/run-throughput-benchmarks)}
                 :system (bench/system-info)}
    :bandwidth {:benchmarks {:bandwidth (bench/run-memory-bandwidth-benchmarks)}
                :system (bench/system-info)}))

;; =============================================================================
;; Main Entry Point
;; =============================================================================

(defn run-benchmarks!
  "Main benchmark execution function."
  [{:keys [suite format output save-baseline compare-baseline quick full verbose]
    :as opts}]
  (println "Metal GPU Benchmark Runner")
  (println (apply str (repeat 40 "=")))

  ;; Check Metal availability
  (when-not (MetalDevice/isMetalAvailable)
    (println "ERROR: Metal is not available on this system.")
    (System/exit 1))

  ;; Set benchmark options
  (binding [bench/*device* (MetalDevice/getDefaultDevice)
            bench/*queue* (MetalDevice/createCommandQueue (MetalDevice/getDefaultDevice))
            bench/*benchmark-opts* {:quick? (not full)}]

    (println (format "Running %s benchmark suite..." (name suite)))
    (when verbose
      (println (format "  Quick mode: %s" (not full)))
      (println (format "  Output format: %s" (name format))))

    ;; Run benchmarks
    (let [results (run-suite suite opts)

          ;; Format output
          formatted (case format
                      :console (format-console results)
                      :csv (format-csv results suite)
                      :edn (format-edn results)
                      :json (format-json results))]

      ;; Output results
      (if output
        (do
          (spit output formatted)
          (println (format "Results written to: %s" output)))
        (println formatted))

      ;; Save baseline if requested
      (when save-baseline
        (save-baseline! results))

      ;; Compare to baseline if requested
      (when compare-baseline
        (let [comparison (compare-to-baseline results)]
          (print-baseline-comparison comparison)))

      ;; Return results
      results)))

(defn -main
  "CLI entry point."
  [& args]
  (let [{:keys [options arguments errors summary]} (parse-opts args cli-options)]
    (cond
      ;; Help requested
      (:help options)
      (do (println (usage summary))
          (System/exit 0))

      ;; Parse errors
      errors
      (do (println "Errors:")
          (doseq [e errors]
            (println (str "  " e)))
          (println)
          (println (usage summary))
          (System/exit 1))

      ;; Run benchmarks
      :else
      (let [exit-code (try
                        (run-benchmarks! options)
                        0
                        (catch Exception e
                          (println (format "ERROR: %s" (.getMessage e)))
                          (when (:verbose options)
                            (.printStackTrace e))
                          1))]
        (System/exit exit-code)))))

;; =============================================================================
;; REPL Utilities
;; =============================================================================

(defn quick-run
  "Quick benchmark run for development."
  ([] (quick-run {}))
  ([opts]
   (binding [bench/*device* (MetalDevice/getDefaultDevice)
             bench/*queue* (MetalDevice/createCommandQueue (MetalDevice/getDefaultDevice))
             bench/*benchmark-opts* {:quick? true}]
     (run-suite (get opts :suite :gemm) opts))))

(comment
  ;; Quick GEMM benchmarks
  (quick-run)

  ;; Crossover analysis
  (quick-run {:suite :crossover})

  ;; Full suite
  (quick-run {:suite :all})

  ;; Save as baseline
  (let [results (quick-run {:suite :all})]
    (save-baseline! results))

  ;; Compare to baseline
  (let [results (quick-run {:suite :all})]
    (print-baseline-comparison (compare-to-baseline results)))

  ;; Format as CSV
  (let [results (quick-run)]
    (println (format-csv results :gemm))))
