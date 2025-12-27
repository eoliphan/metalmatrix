(ns metalmatrix.benchmark.thresholds
  "Threshold checking for benchmark performance assertions.

   Loads thresholds from benchmarks/thresholds.edn and validates
   benchmark results against configured minimum speedup requirements."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]))

;; -----------------------------------------------------------------------------
;; Configuration Loading
;; -----------------------------------------------------------------------------

(def thresholds-file
  "Path to the thresholds configuration file."
  "benchmarks/thresholds.edn")

(defn load-thresholds
  "Load thresholds configuration from file.
   Returns the parsed config map or default config if file not found."
  []
  (let [f (io/file thresholds-file)]
    (if (.exists f)
      (edn/read-string (slurp f))
      ;; Default thresholds if file not found
      {:defaults {:min-speedup 1.0
                  :warn-speedup 1.5}
       :operations {}
       :size-adjustments {}})))

(def ^:dynamic *thresholds*
  "Current thresholds configuration. Rebindable for testing."
  nil)

(defn get-thresholds
  "Get current thresholds, loading from file if not bound."
  []
  (or *thresholds* (load-thresholds)))

;; -----------------------------------------------------------------------------
;; Threshold Lookup
;; -----------------------------------------------------------------------------

(defn get-operation-thresholds
  "Get thresholds for a specific operation.
   Falls back to defaults if operation not configured."
  [operation]
  (let [config (get-thresholds)
        defaults (:defaults config)
        op-config (get-in config [:operations operation])]
    (merge defaults op-config)))

(defn get-size-multiplier
  "Get the size adjustment multiplier for a specific size."
  [size]
  (let [config (get-thresholds)
        adjustment (get-in config [:size-adjustments size])]
    (or (:multiplier adjustment) 1.0)))

(defn adjusted-threshold
  "Get the threshold adjusted for operation and size."
  [operation size threshold-key]
  (let [op-thresholds (get-operation-thresholds operation)
        base-value (get op-thresholds threshold-key)
        multiplier (get-size-multiplier size)]
    (* base-value multiplier)))

(defn min-speedup-for
  "Get the minimum required speedup for an operation at a size."
  [operation size]
  (adjusted-threshold operation size :min-speedup))

(defn warn-speedup-for
  "Get the warning threshold speedup for an operation at a size."
  [operation size]
  (adjusted-threshold operation size :warn-speedup))

;; -----------------------------------------------------------------------------
;; Validation
;; -----------------------------------------------------------------------------

(defn validate-result
  "Validate a single benchmark result against thresholds.

   Returns a map with:
   - :operation, :size, :speedup - from result
   - :min-speedup, :warn-speedup - thresholds
   - :status - :pass, :warn, or :fail
   - :message - human-readable status message"
  [{:keys [operation size speedup] :as result}]
  (let [min-req (min-speedup-for operation size)
        warn-req (warn-speedup-for operation size)
        status (cond
                 (< speedup min-req) :fail
                 (< speedup warn-req) :warn
                 :else :pass)
        message (case status
                  :fail (format "%s@%s: FAIL - speedup %.2fx < required %.2fx"
                                (name operation) (name size) speedup min-req)
                  :warn (format "%s@%s: WARN - speedup %.2fx < recommended %.2fx"
                                (name operation) (name size) speedup warn-req)
                  :pass (format "%s@%s: PASS - speedup %.2fx"
                                (name operation) (name size) speedup))]
    {:operation operation
     :size size
     :speedup speedup
     :min-speedup min-req
     :warn-speedup warn-req
     :status status
     :message message}))

(defn validate-results
  "Validate a sequence of benchmark results.

   Returns a map with:
   - :validations - sequence of validation results
   - :passed - count of passed
   - :warned - count of warnings
   - :failed - count of failures
   - :all-passed? - true if no failures
   - :all-ok? - true if no failures or warnings"
  [results]
  (let [validations (map validate-result results)
        by-status (group-by :status validations)]
    {:validations (vec validations)
     :passed (count (:pass by-status))
     :warned (count (:warn by-status))
     :failed (count (:fail by-status))
     :all-passed? (empty? (:fail by-status))
     :all-ok? (and (empty? (:fail by-status))
                   (empty? (:warn by-status)))}))

;; -----------------------------------------------------------------------------
;; Reporting
;; -----------------------------------------------------------------------------

(defn print-validation-summary
  "Print a summary of validation results."
  [{:keys [validations passed warned failed all-passed?]}]
  (println "\n=== Threshold Validation Summary ===")
  (println (format "Passed: %d | Warnings: %d | Failed: %d"
                   passed warned failed))
  (println)

  ;; Print failures first
  (when (seq (filter #(= :fail (:status %)) validations))
    (println "FAILURES:")
    (doseq [v (filter #(= :fail (:status %)) validations)]
      (println (format "  :x: %s" (:message v))))
    (println))

  ;; Then warnings
  (when (seq (filter #(= :warn (:status %)) validations))
    (println "WARNINGS:")
    (doseq [v (filter #(= :warn (:status %)) validations)]
      (println (format "  :warning: %s" (:message v))))
    (println))

  ;; Summary line
  (if all-passed?
    (println ":white_check_mark: All thresholds passed!")
    (println ":x: Some thresholds failed!")))

(defn validation-report-markdown
  "Generate a markdown report of validation results."
  [{:keys [validations passed warned failed]}]
  (let [sb (StringBuilder.)]
    (.append sb "## Threshold Validation Report\n\n")
    (.append sb (format "**Summary:** %d passed, %d warnings, %d failed\n\n"
                        passed warned failed))
    (.append sb "| Operation | Size | Speedup | Required | Status |\n")
    (.append sb "|-----------|------|---------|----------|--------|\n")
    (doseq [{:keys [operation size speedup min-speedup status]} validations]
      (let [status-str (case status
                         :pass ":white_check_mark:"
                         :warn ":warning:"
                         :fail ":x:")]
        (.append sb (format "| %s | %s | %.2fx | %.2fx | %s |\n"
                            (name operation)
                            (name size)
                            speedup
                            min-speedup
                            status-str))))
    (str sb)))

;; -----------------------------------------------------------------------------
;; Convenience Functions
;; -----------------------------------------------------------------------------

(defn check-result
  "Quick check if a single result passes thresholds.
   Returns true if passed, false if failed."
  [{:keys [operation size speedup]}]
  (>= speedup (min-speedup-for operation size)))

(defn failures-only
  "Filter validation results to only failures."
  [{:keys [validations]}]
  (filter #(= :fail (:status %)) validations))

(defn warnings-only
  "Filter validation results to only warnings."
  [{:keys [validations]}]
  (filter #(= :warn (:status %)) validations))

;; -----------------------------------------------------------------------------
;; REPL Utilities
;; -----------------------------------------------------------------------------

(comment
  ;; Load thresholds
  (load-thresholds)

  ;; Get thresholds for an operation
  (get-operation-thresholds :mmul)

  ;; Get adjusted threshold
  (min-speedup-for :mmul :large)
  (warn-speedup-for :mmul :large)

  ;; Validate a result
  (validate-result {:operation :mmul :size :medium :speedup 2.5})

  ;; Validate multiple results
  (validate-results
   [{:operation :mmul :size :medium :speedup 4.0}
    {:operation :add :size :medium :speedup 0.8}
    {:operation :dot :size :small :speedup 1.6}])

  ;; Print validation summary
  (print-validation-summary
   (validate-results
    [{:operation :mmul :size :medium :speedup 4.0}
     {:operation :add :size :medium :speedup 0.8}])))
