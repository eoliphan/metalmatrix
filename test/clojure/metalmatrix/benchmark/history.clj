(ns metalmatrix.benchmark.history
  "Persistence layer for benchmark results.

   Saves results to EDN files in benchmarks/results/ for historical tracking.
   Supports loading history, comparing against baselines, and detecting regressions."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.pprint :as pprint])
  (:import [java.time Instant ZoneId]
           [java.time.format DateTimeFormatter]))

;; -----------------------------------------------------------------------------
;; Configuration
;; -----------------------------------------------------------------------------

(def results-dir
  "Directory for storing benchmark results."
  "benchmarks/results")

(def baseline-file
  "Filename for the reference baseline."
  "baseline.edn")

;; -----------------------------------------------------------------------------
;; Utilities
;; -----------------------------------------------------------------------------

(defn- ensure-results-dir!
  "Ensure the results directory exists."
  []
  (let [dir (io/file results-dir)]
    (when-not (.exists dir)
      (.mkdirs dir))))

(defn- timestamp-str
  "Generate a timestamp string for filenames."
  []
  (let [instant (Instant/now)
        formatter (-> (DateTimeFormatter/ofPattern "yyyy-MM-dd-HHmmss")
                      (.withZone (ZoneId/systemDefault)))]
    (.format formatter instant)))

(defn- git-commit-short
  "Get the short git commit hash, or nil if not in a git repo."
  []
  (try
    (let [proc (-> (ProcessBuilder. ["git" "rev-parse" "--short" "HEAD"])
                   (.directory (io/file "."))
                   (.redirectErrorStream true)
                   .start)
          output (slurp (.getInputStream proc))]
      (.waitFor proc)
      (when (zero? (.exitValue proc))
        (str/trim output)))
    (catch Exception _
      nil)))

(defn- java-version
  "Get the Java version string."
  []
  (System/getProperty "java.version"))

(defn- os-info
  "Get OS information."
  []
  {:name (System/getProperty "os.name")
   :version (System/getProperty "os.version")
   :arch (System/getProperty "os.arch")})

;; -----------------------------------------------------------------------------
;; Result Structure
;; -----------------------------------------------------------------------------

(defn create-result-set
  "Create a result set structure for saving.

   Arguments:
   - results: Sequence of comparison result maps
   - opts: Optional metadata

   Returns a complete result set map."
  [results & [{:keys [description tags]}]]
  {:version 1
   :timestamp (str (Instant/now))
   :git-commit (git-commit-short)
   :java-version (java-version)
   :os (os-info)
   :description description
   :tags (or tags [])
   :results (vec results)})

;; -----------------------------------------------------------------------------
;; Saving Results
;; -----------------------------------------------------------------------------

(defn result-filename
  "Generate a filename for a result set."
  ([] (result-filename nil))
  ([suffix]
   (let [ts (timestamp-str)
         commit (git-commit-short)
         base (if commit
                (format "%s-%s" ts commit)
                ts)]
     (if suffix
       (format "%s-%s.edn" base suffix)
       (format "%s.edn" base)))))

(defn save-results!
  "Save a result set to the results directory.

   Arguments:
   - result-set: Complete result set map (from create-result-set)
   - opts: {:filename \"custom.edn\"} or auto-generated

   Returns the path to the saved file."
  [result-set & [{:keys [filename]}]]
  (ensure-results-dir!)
  (let [fname (or filename (result-filename))
        path (io/file results-dir fname)]
    (with-open [w (io/writer path)]
      (pprint/pprint result-set w))
    (println (format "Saved results to: %s" (.getPath path)))
    (.getPath path)))

(defn save-as-baseline!
  "Save a result set as the baseline for future comparisons.

   This overwrites the existing baseline file."
  [result-set]
  (save-results! result-set {:filename baseline-file}))

;; -----------------------------------------------------------------------------
;; Loading Results
;; -----------------------------------------------------------------------------

(defn load-result-file
  "Load a single result file."
  [path]
  (when (.exists (io/file path))
    (edn/read-string (slurp path))))

(defn load-baseline
  "Load the baseline result set, if it exists."
  []
  (load-result-file (io/file results-dir baseline-file)))

(defn list-result-files
  "List all result files in the results directory."
  []
  (let [dir (io/file results-dir)]
    (when (.exists dir)
      (->> (.listFiles dir)
           (filter #(.endsWith (.getName %) ".edn"))
           (filter #(not= (.getName %) ".gitkeep"))
           (sort-by #(.getName %))
           (reverse)))))

(defn load-history
  "Load all result sets from history.

   Returns a sequence of result sets, most recent first."
  []
  (->> (list-result-files)
       (map #(load-result-file %))
       (filter some?)))

(defn load-latest
  "Load the most recent result set (excluding baseline)."
  []
  (let [files (list-result-files)
        non-baseline (filter #(not= (.getName %) baseline-file) files)]
    (when (seq non-baseline)
      (load-result-file (first non-baseline)))))

;; -----------------------------------------------------------------------------
;; Result Analysis
;; -----------------------------------------------------------------------------

(defn find-result
  "Find a specific result in a result set by operation and size."
  [result-set operation size]
  (->> (:results result-set)
       (filter #(and (= (:operation %) operation)
                     (= (:size %) size)))
       first))

(defn compare-to-baseline
  "Compare a result set against the baseline.

   Returns a sequence of comparison maps with:
   - :operation, :size - identifiers
   - :current-speedup - speedup in current results
   - :baseline-speedup - speedup in baseline
   - :regression? - true if current is slower
   - :improvement? - true if current is faster
   - :delta - difference in speedup"
  [current-results]
  (when-let [baseline (load-baseline)]
    (for [result (:results current-results)]
      (let [op (:operation result)
            size (:size result)
            baseline-result (find-result baseline op size)
            current-speedup (:speedup result)
            baseline-speedup (:speedup baseline-result)]
        (when baseline-speedup
          {:operation op
           :size size
           :current-speedup current-speedup
           :baseline-speedup baseline-speedup
           :delta (- current-speedup baseline-speedup)
           :percent-change (* 100 (/ (- current-speedup baseline-speedup)
                                     baseline-speedup))
           :regression? (< current-speedup baseline-speedup)
           :improvement? (> current-speedup baseline-speedup)})))))

(defn detect-regressions
  "Detect regressions compared to baseline.

   Returns a sequence of operations that have regressed."
  [current-results & [{:keys [tolerance] :or {tolerance 0.1}}]]
  (->> (compare-to-baseline current-results)
       (filter some?)
       (filter (fn [{:keys [current-speedup baseline-speedup]}]
                 (< current-speedup (* baseline-speedup (- 1 tolerance)))))))

;; -----------------------------------------------------------------------------
;; Reporting
;; -----------------------------------------------------------------------------

(defn format-comparison-report
  "Generate a markdown comparison report."
  [comparisons]
  (let [sb (StringBuilder.)]
    (.append sb "# Benchmark Comparison Report\n\n")
    (.append sb "| Operation | Size | Current | Baseline | Delta | Status |\n")
    (.append sb "|-----------|------|---------|----------|-------|--------|\n")
    (doseq [{:keys [operation size current-speedup baseline-speedup
                    percent-change regression? improvement?]} comparisons
            :when (some? baseline-speedup)]
      (let [status (cond regression? ":x: Regression"
                         improvement? ":white_check_mark: Improved"
                         :else ":heavy_minus_sign: Same")]
        (.append sb (format "| %s | %s | %.2fx | %.2fx | %+.1f%% | %s |\n"
                            (name operation)
                            (name size)
                            current-speedup
                            baseline-speedup
                            percent-change
                            status))))
    (str sb)))

(defn print-history-summary
  "Print a summary of benchmark history."
  []
  (let [history (load-history)]
    (println (format "\nBenchmark History: %d result sets" (count history)))
    (println (str (apply str (repeat 60 "="))))
    (doseq [result-set (take 10 history)]
      (println (format "  %s - %s (%s)"
                       (or (:git-commit result-set) "no-commit")
                       (:timestamp result-set)
                       (or (:description result-set) "no description"))))))

;; -----------------------------------------------------------------------------
;; Cleanup
;; -----------------------------------------------------------------------------

(defn prune-history!
  "Remove old result files, keeping the most recent n files.
   Always keeps the baseline."
  [keep-count]
  (let [files (list-result-files)
        non-baseline (filter #(not= (.getName %) baseline-file) files)
        to-delete (drop keep-count non-baseline)]
    (doseq [f to-delete]
      (println (format "Deleting old result: %s" (.getName f)))
      (.delete f))
    (count to-delete)))

;; -----------------------------------------------------------------------------
;; REPL Utilities
;; -----------------------------------------------------------------------------

(comment
  ;; List result files
  (list-result-files)

  ;; Load baseline
  (load-baseline)

  ;; Load latest results
  (load-latest)

  ;; Print history summary
  (print-history-summary)

  ;; Create and save a result set
  (save-results!
   (create-result-set [{:operation :mmul
                        :size :medium
                        :speedup 3.5}]
                      {:description "Test run"}))

  ;; Compare to baseline
  (compare-to-baseline (load-latest))

  ;; Prune old results
  (prune-history! 20))
