(ns metalmatrix.benchmark.runner
  "CLI entry point for the benchmark suite.

   Runs comparative benchmarks between implementations, validates against
   thresholds, saves results, and reports status.

   Usage:
     clj -M:benchmark                    # Run full suite
     clj -M:benchmark --ops mmul,dot     # Run specific operations
     clj -M:benchmark --sizes small,medium
     clj -M:benchmark --quick            # Use quick-bench for faster iteration
     clj -M:benchmark --no-save          # Don't save results
     clj -M:benchmark --no-check         # Skip threshold checking
     clj -M:benchmark --save-baseline    # Save as baseline
     clj -M:benchmark --compare-baseline # Compare to baseline"
  (:require [metalmatrix.benchmark.criterium :as crit]
            [metalmatrix.benchmark.history :as history]
            [metalmatrix.benchmark.thresholds :as thresh]
            [metalmatrix.core]  ;; Register :accelerate implementation
            [clojure.string :as str]
            [clojure.tools.cli :refer [parse-opts]])
  (:gen-class))

;; -----------------------------------------------------------------------------
;; CLI Options
;; -----------------------------------------------------------------------------

(def cli-options
  [["-o" "--ops OPERATIONS" "Comma-separated list of operations to benchmark"
    :default nil
    :parse-fn #(set (map keyword (str/split % #",")))]

   ["-s" "--sizes SIZES" "Comma-separated list of sizes to benchmark"
    :default nil
    :parse-fn #(set (map keyword (str/split % #",")))]

   ["-a" "--impl-a IMPL" "First implementation: accelerate, vectorz, or metal (default: accelerate)"
    :default :accelerate
    :parse-fn keyword
    :validate [#{:accelerate :vectorz :metal} "Must be accelerate, vectorz, or metal"]]

   ["-b" "--impl-b IMPL" "Second implementation: accelerate, vectorz, or metal (default: vectorz)"
    :default :vectorz
    :parse-fn keyword
    :validate [#{:accelerate :vectorz :metal} "Must be accelerate, vectorz, or metal"]]

   [nil "--three-way" "Compare all three implementations (accelerate, vectorz, metal)"
    :default false]

   ["-q" "--quick" "Use quick-bench for faster iteration"
    :default false]

   [nil "--no-save" "Don't save results to history"
    :default false]

   [nil "--no-check" "Skip threshold checking"
    :default false]

   [nil "--save-baseline" "Save results as baseline"
    :default false]

   [nil "--compare-baseline" "Compare to baseline after running"
    :default false]

   ["-d" "--description DESC" "Description for this benchmark run"
    :default nil]

   ["-v" "--verbose" "Verbose output"
    :default false]

   ["-h" "--help" "Show help"]])

(defn usage [options-summary]
  (->> ["Metal Matrix Benchmark Suite"
        ""
        "Usage: clj -M:benchmark [options]"
        ""
        "Options:"
        options-summary
        ""
        "Implementations:"
        "  :accelerate - CPU with Apple Accelerate BLAS/LAPACK"
        "  :vectorz    - Pure Java vectorz-clj"
        "  :metal      - GPU with Metal Performance Shaders (MPS)"
        ""
        "Operations:"
        "  Phase 1: construct, access, mutate, clone, convert (foundational)"
        "  Phase 2: dot, nrm2, add, sub, mul, scale, mmul, transpose, determinant, inverse"
        "  Phase 5: metal-mmul, metal-construct, metal-access, metal-to-vectors (GPU)"
        "Sizes: small (10x10), medium (100x100), large (500x500), xlarge (1000x1000)"
        ""
        "Examples:"
        "  clj -M:benchmark                        # Full suite (accelerate vs vectorz)"
        "  clj -M:benchmark --impl-a accelerate --impl-b metal  # CPU vs GPU"
        "  clj -M:benchmark --three-way --ops mmul              # Compare all three"
        "  clj -M:benchmark --ops mmul,dot         # Specific operations"
        "  clj -M:benchmark --quick --ops mmul     # Quick benchmark"
        "  clj -M:benchmark --save-baseline        # Create baseline"
        ""
        "For GPU-specific benchmarks (crossover analysis, throughput, etc.):"
        "  clj -M:metal-benchmark                  # Run Metal GPU benchmark suite"]
       (str/join \newline)))

;; -----------------------------------------------------------------------------
;; Benchmark Execution
;; -----------------------------------------------------------------------------

(def default-operations
  "Default set of operations to benchmark.
   Phase 1 ops are foundational, Phase 2+ ops require BLAS."
  #{:construct :access :clone :convert})  ;; Phase 1 defaults

(def default-sizes
  "Default set of sizes to benchmark."
  #{:small :medium :large})

(defn run-single-benchmark
  "Run a single benchmark comparison.
   Returns the comparison result."
  [impl-a impl-b operation size opts]
  (when (:verbose opts)
    (println (format "  Benchmarking %s @ %s..." (name operation) (name size))))
  (let [bench-opts {:quick? (:quick opts)}
        result (crit/compare-operation impl-a impl-b operation size bench-opts)]
    (when (:verbose opts)
      (println (format "    -> speedup: %.2fx" (:speedup result))))
    result))

(defn run-benchmark-suite
  "Run the full benchmark suite.

   Returns a sequence of comparison results."
  [{:keys [impl-a impl-b ops sizes quick verbose] :as opts}]
  (let [operations (or ops default-operations)
        size-set (or sizes default-sizes)]
    (println (format "\nBenchmark Suite: %s vs %s"
                     (name impl-a) (name impl-b)))
    (println (format "Operations: %s" (str/join ", " (map name operations))))
    (println (format "Sizes: %s" (str/join ", " (map name size-set))))
    (when quick
      (println "(Using quick-bench mode)"))
    (println (str (apply str (repeat 60 "="))))
    (println)

    (for [size (sort-by {:small 0 :medium 1 :large 2 :xlarge 3} size-set)
          operation (sort operations)]
      (do
        (print (format "  %s @ %s... " (name operation) (name size)))
        (flush)
        (let [result (run-single-benchmark impl-a impl-b operation size opts)]
          (println (format "%.2fx" (:speedup result)))
          result)))))

(defn run-three-way-suite
  "Run a three-way comparison: accelerate vs vectorz vs metal.

   Returns a sequence of three-way comparison results."
  [{:keys [ops sizes quick verbose] :as opts}]
  (let [operations (or ops default-operations)
        size-set (or sizes default-sizes)]
    (println "\nThree-Way Benchmark Suite: Accelerate vs Vectorz vs Metal")
    (println (format "Operations: %s" (str/join ", " (map name operations))))
    (println (format "Sizes: %s" (str/join ", " (map name size-set))))
    (when quick
      (println "(Using quick-bench mode)"))
    (println (str (apply str (repeat 70 "="))))
    (println)

    (for [size (sort-by {:small 0 :medium 1 :large 2 :xlarge 3} size-set)
          operation (sort operations)]
      (do
        (print (format "  %s @ %s... " (name operation) (name size)))
        (flush)
        (let [result (crit/compare-three-impls operation size {:quick? quick})]
          (println (format "Accel: %.2fx over Vectorz%s"
                           (get-in result [:speedups :accel-vs-vectorz])
                           (if-let [metal-speedup (get-in result [:speedups :accel-vs-metal])]
                             (format ", Metal: %.2fx over Accel" metal-speedup)
                             "")))
          result)))))

;; -----------------------------------------------------------------------------
;; Main Entry Point
;; -----------------------------------------------------------------------------

(defn run-benchmarks!
  "Main benchmark execution function.

   Returns exit code: 0 for success, 1 for threshold failures."
  [opts]
  (let [;; Run benchmarks (either three-way or two-way)
        results (doall (if (:three-way opts)
                         (run-three-way-suite opts)
                         (run-benchmark-suite opts)))

        ;; Create result set
        result-set (history/create-result-set
                    results
                    {:description (:description opts)})

        ;; Validate thresholds (unless disabled)
        validation (when-not (:no-check opts)
                     (thresh/validate-results results))

        ;; Save results (unless disabled)
        _ (when-not (:no-save opts)
            (if (:save-baseline opts)
              (history/save-as-baseline! result-set)
              (history/save-results! result-set)))

        ;; Compare to baseline (if requested)
        _ (when (:compare-baseline opts)
            (println "\n=== Baseline Comparison ===")
            (if-let [comparisons (history/compare-to-baseline result-set)]
              (do
                (doseq [{:keys [operation size current-speedup baseline-speedup
                                percent-change regression?]} comparisons
                        :when (some? baseline-speedup)]
                  (let [indicator (cond regression? "REGRESSION"
                                        (> percent-change 5) "IMPROVED"
                                        :else "SAME")]
                    (println (format "  %s @ %s: %.2fx -> %.2fx (%+.1f%%) [%s]"
                                     (name operation)
                                     (name size)
                                     baseline-speedup
                                     current-speedup
                                     percent-change
                                     indicator)))))
              (println "  No baseline found. Run with --save-baseline first.")))]

    ;; Print validation summary
    (when validation
      (thresh/print-validation-summary validation))

    ;; Return exit code
    (if (or (:no-check opts) (:all-passed? validation))
      0
      1)))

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
      (let [exit-code (run-benchmarks! options)]
        (System/exit exit-code)))))

;; -----------------------------------------------------------------------------
;; REPL Utilities
;; -----------------------------------------------------------------------------

(defn quick-run
  "Quick benchmark run for development.
   Returns results without saving or checking thresholds."
  ([] (quick-run {}))
  ([opts]
   (run-benchmarks! (merge {:quick true
                            :no-save true
                            :no-check true
                            :ops #{:mmul}
                            :sizes #{:small :medium}}
                           opts))))

(defn full-run
  "Full benchmark run with all defaults."
  ([] (full-run {}))
  ([opts]
   (run-benchmarks! (merge {:impl-a :accelerate
                            :impl-b :vectorz}
                           opts))))

(comment
  ;; Quick run for development
  (quick-run)

  ;; Quick run with specific operations
  (quick-run {:ops #{:dot :mmul}})

  ;; Full run
  (full-run)

  ;; Full run and save as baseline
  (full-run {:save-baseline true})

  ;; Full run and compare to baseline
  (full-run {:compare-baseline true})

  ;; Parse CLI options
  (parse-opts ["--ops" "mmul,dot" "--quick"] cli-options))
