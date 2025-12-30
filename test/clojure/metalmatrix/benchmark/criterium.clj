(ns metalmatrix.benchmark.criterium
  "Criterium-based benchmarking for statistically rigorous performance measurement.

   Provides wrappers around criterium that return structured results suitable
   for comparison, persistence, and threshold checking.

   Supports three implementations:
   - :accelerate - CPU with Apple Accelerate BLAS/LAPACK
   - :vectorz    - Pure Java vectorz-clj implementation
   - :metal      - GPU with Metal Performance Shaders (MPS)

   For Metal benchmarks, see also metalmatrix.metal.benchmark-test for
   GPU-specific benchmarks including crossover point analysis."
  (:require [criterium.core :as crit]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [clojure.core.matrix.implementations :as impl]))

;; -----------------------------------------------------------------------------
;; Configuration
;; -----------------------------------------------------------------------------

(def ^:dynamic *quick-bench*
  "Use quick-bench instead of full benchmark for faster iteration."
  false)

(def size-specs
  "Standard size specifications for benchmarks."
  {:small  {:dims [10 10] :vector-size 100}
   :medium {:dims [100 100] :vector-size 10000}
   :large  {:dims [500 500] :vector-size 250000}
   :xlarge {:dims [1000 1000] :vector-size 1000000}})

;; -----------------------------------------------------------------------------
;; Criterium Wrappers
;; -----------------------------------------------------------------------------

(defn- extract-stats
  "Extract relevant statistics from criterium results."
  [crit-result]
  (let [[mean-sec] (:mean crit-result)
        [variance-sec] (:variance crit-result)
        mean-ns (* mean-sec 1e9)
        std-dev-ns (* (Math/sqrt variance-sec) 1e9)]
    {:mean-ns mean-ns
     :std-dev-ns std-dev-ns
     :variance-ns (* variance-sec 1e18)
     :sample-count (:sample-count crit-result)
     :gc-count (get-in crit-result [:total-gc-count] 0)
     :execution-count (:execution-count crit-result)
     :outliers (:outliers crit-result)}))

(defn bench-expr
  "Benchmark an expression using criterium and return structured results.

   Arguments:
   - thunk: Zero-arg function to benchmark
   - opts: Optional map with :quick? boolean (use quick-bench if true)

   Returns map with timing statistics."
  ([thunk] (bench-expr thunk {}))
  ([thunk {:keys [quick?] :or {quick? *quick-bench*}}]
   (let [result (if quick?
                  (crit/quick-benchmark* thunk {})
                  (crit/benchmark* thunk {}))]
     (extract-stats result))))

(defmacro bench
  "Convenience macro for benchmarking an expression.
   Usage: (bench (m/mmul A B))"
  [& body]
  `(bench-expr (fn [] ~@body)))

(defmacro quick-bench
  "Quick benchmark for development iteration.
   Faster but less statistically rigorous."
  [& body]
  `(bench-expr (fn [] ~@body) {:quick? true}))

;; -----------------------------------------------------------------------------
;; Implementation-Aware Benchmarking
;; -----------------------------------------------------------------------------

(defn bench-with-impl
  "Benchmark a thunk with a specific matrix implementation.

   Arguments:
   - impl-key: Implementation keyword (:accelerate, :vectorz, etc.)
   - setup-fn: Zero-arg function that returns setup data
   - op-fn: Function that takes setup data and returns a thunk to benchmark
   - opts: Benchmark options

   Returns structured result with implementation info."
  [impl-key setup-fn op-fn & [{:as opts}]]
  (binding [impl/*matrix-implementation* impl-key]
    (let [setup-data (setup-fn)
          thunk (op-fn setup-data)
          result (bench-expr thunk opts)]
      (assoc result :implementation impl-key))))

(defn compare-impls
  "Compare performance of two implementations.

   Returns map with:
   - :impl-a, :impl-b - Implementation results
   - :speedup - Ratio of impl-b time to impl-a time"
  [impl-a impl-b setup-fn op-fn & [{:as opts}]]
  (let [result-a (bench-with-impl impl-a setup-fn op-fn opts)
        result-b (bench-with-impl impl-b setup-fn op-fn opts)
        speedup (/ (:mean-ns result-b) (:mean-ns result-a))]
    {:impl-a result-a
     :impl-b result-b
     :speedup speedup
     :faster (if (> speedup 1.0) impl-a impl-b)}))

;; -----------------------------------------------------------------------------
;; Standard Operations
;; -----------------------------------------------------------------------------

(defn random-matrix
  "Create a random matrix with the current implementation."
  [rows cols]
  (m/matrix (vec (repeatedly rows #(vec (repeatedly cols rand))))))

(defn random-vector
  "Create a random vector with the current implementation."
  [size]
  (m/matrix (vec (repeatedly size rand))))

;; Helper to create random nested vector data (not a matrix yet)
(defn random-nested-vectors
  "Create random nested vectors (raw data, not a matrix)."
  [rows cols]
  (vec (repeatedly rows #(vec (repeatedly cols rand)))))

;; Operation setup and benchmark functions
(def operations
  "Map of operation keywords to {:setup setup-fn :op op-fn} maps.

   Phase 1 operations (:construct, :access, :mutate, :clone, :convert)
   test foundational matrix operations.

   Phase 2+ operations (:dot, :mmul, :add, etc.) test BLAS-accelerated
   math operations."

  {;; -------------------------------------------------------------------------
   ;; Phase 1: Foundational Operations
   ;; -------------------------------------------------------------------------

   :construct
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:data (random-nested-vectors r c)}))
    :op (fn [{:keys [data]}] #(m/matrix data))
    :description "Matrix construction from nested vectors"
    :phase 1}

   :access
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims
                   mat (random-matrix r c)
                   ;; Pre-generate 100 random index pairs for access
                   indices (vec (repeatedly 100 #(vector (rand-int r) (rand-int c))))]
               {:mat mat :indices indices :r r :c c}))
    :op (fn [{:keys [mat indices]}]
          #(doseq [[i j] indices]
             (m/mget mat i j)))
    :description "Random element access (100 accesses)"
    :phase 1}

   :mutate
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims
                   mat (random-matrix r c)
                   ;; Pre-generate 100 random mutations
                   mutations (vec (repeatedly 100 #(vector (rand-int r) (rand-int c) (rand))))]
               {:mat mat :mutations mutations}))
    :op (fn [{:keys [mat mutations]}]
          #(doseq [[i j v] mutations]
             (m/mset! mat i j v)))
    :description "Random element mutation (100 mutations)"
    :phase 1}

   :clone
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:mat (random-matrix r c)}))
    :op (fn [{:keys [mat]}] #(m/clone mat))
    :description "Matrix cloning"
    :phase 1}

   :convert
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:mat (random-matrix r c)}))
    :op (fn [{:keys [mat]}] #(m/to-nested-vectors mat))
    :description "Convert to nested vectors"
    :phase 1}

   ;; -------------------------------------------------------------------------
   ;; Phase 2+: BLAS Operations
   ;; -------------------------------------------------------------------------

   :dot
   {:setup (fn [{:keys [vector-size]}]
             {:a (random-vector vector-size)
              :b (random-vector vector-size)})
    :op (fn [{:keys [a b]}] #(m/dot a b))
    :description "Vector dot product"}

   :nrm2
   {:setup (fn [{:keys [vector-size]}]
             {:a (random-vector vector-size)})
    :op (fn [{:keys [a]}] #(m/length a))
    :description "Vector L2 norm"}

   :add
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)
                :b (random-matrix r c)}))
    :op (fn [{:keys [a b]}] #(m/add a b))
    :description "Matrix addition"}

   :sub
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)
                :b (random-matrix r c)}))
    :op (fn [{:keys [a b]}] #(m/sub a b))
    :description "Matrix subtraction"}

   :mul
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)
                :b (random-matrix r c)}))
    :op (fn [{:keys [a b]}] #(m/mul a b))
    :description "Element-wise multiply"}

   :scale
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)
                :alpha (rand)}))
    :op (fn [{:keys [a alpha]}] #(m/scale a alpha))
    :description "Scalar multiply"}

   :mmul
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)
                :b (random-matrix c r)}))  ; Ensure compatible dims
    :op (fn [{:keys [a b]}] #(m/mmul a b))
    :description "Matrix multiplication"}

   :transpose
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)}))
    :op (fn [{:keys [a]}] #(m/transpose a))
    :description "Matrix transpose"}

   :determinant
   {:setup (fn [{:keys [dims]}]
             (let [[r _] dims]
               {:a (random-matrix r r)}))  ; Square matrix
    :op (fn [{:keys [a]}] #(m/det a))
    :description "Matrix determinant"}

   :inverse
   {:setup (fn [{:keys [dims]}]
             (let [[r _] dims
                   ;; Create a diagonally dominant matrix for invertibility
                   m (random-matrix r r)
                   diag-add (m/scale (m/identity-matrix r) (+ r 1))]
               {:a (m/add m diag-add)}))
    :op (fn [{:keys [a]}] #(m/inverse a))
    :description "Matrix inverse"}

   ;; -------------------------------------------------------------------------
   ;; Phase 3: Linear Algebra Operations
   ;; -------------------------------------------------------------------------

   :lu
   {:setup (fn [{:keys [dims]}]
             (let [[r _] dims]
               {:a (random-matrix r r)}))  ; Square matrix
    :op (fn [{:keys [a]}] #(mp/lu a {}))
    :description "LU decomposition"
    :phase 3}

   :qr
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)}))
    :op (fn [{:keys [a]}] #(mp/qr a {}))
    :description "QR decomposition"
    :phase 3}

   :cholesky
   {:setup (fn [{:keys [dims]}]
             (let [[r _] dims
                   ;; Create SPD matrix: A^T * A + diagonal dominance
                   mat (random-matrix r r)
                   ata (m/mmul (m/transpose mat) mat)
                   diag-add (m/scale (m/identity-matrix r) r)]
               {:a (m/add ata diag-add)}))
    :op (fn [{:keys [a]}] #(mp/cholesky a {}))
    :description "Cholesky decomposition"
    :phase 3}

   :svd
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)}))
    :op (fn [{:keys [a]}] #(mp/svd a {}))
    :description "SVD decomposition"
    :phase 3}

   ;; NOTE: :eigen skipped - vectorz doesn't implement mp/eigen

   :solve
   {:setup (fn [{:keys [dims]}]
             (let [[r _] dims
                   ;; Create well-conditioned system
                   A (random-matrix r r)
                   diag-add (m/scale (m/identity-matrix r) (+ r 1))]
               {:A (m/add A diag-add)
                :b (random-vector r)}))
    :op (fn [{:keys [A b]}] #(mp/solve A b))
    :description "Linear solve A*x=b"
    :phase 3}

   :least-squares
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims
                   ;; Overdetermined: 2r rows, c cols
                   rows (* 2 r)]
               {:A (random-matrix rows c)
                :b (random-vector rows)}))
    :op (fn [{:keys [A b]}] #(mp/least-squares A b))
    :description "Least squares solve"
    :phase 3}

   ;; NOTE: :norm skipped - protocol has different signature

   :rank
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (random-matrix r c)}))
    :op (fn [{:keys [a]}] #(mp/rank a))
    :description "Matrix rank via SVD"
    :phase 3}})

;; Phase 3 operation set for convenience
(def phase-3-ops
  "Phase 3 linear algebra operations (excludes eigen/norm - vectorz doesn't support)"
  #{:lu :qr :cholesky :svd :solve :least-squares
    :inverse :determinant :rank})

(defn bench-operation
  "Benchmark a specific operation at a specific size.

   Arguments:
   - impl: Implementation keyword
   - operation: Operation keyword (:dot, :mmul, etc.)
   - size-key: Size keyword (:small, :medium, :large, :xlarge)
   - opts: Benchmark options

   Returns structured result map."
  [impl operation size-key & [{:as opts}]]
  (let [{:keys [setup op description]} (get operations operation)
        size-spec (get size-specs size-key)]
    (when-not setup
      (throw (ex-info "Unknown operation" {:operation operation})))
    (when-not size-spec
      (throw (ex-info "Unknown size" {:size size-key})))
    (let [result (bench-with-impl impl
                                  #(setup size-spec)
                                  op
                                  opts)]
      (assoc result
             :operation operation
             :size size-key
             :description description))))

(defn compare-operation
  "Compare an operation across two implementations.

   Returns comparison result with speedup calculation."
  [impl-a impl-b operation size-key & [{:as opts}]]
  (let [{:keys [setup op description]} (get operations operation)
        size-spec (get size-specs size-key)]
    (when-not setup
      (throw (ex-info "Unknown operation" {:operation operation})))
    (when-not size-spec
      (throw (ex-info "Unknown size" {:size size-key})))
    (let [result (compare-impls impl-a impl-b
                                #(setup size-spec)
                                op
                                opts)]
      (assoc result
             :operation operation
             :size size-key
             :description description))))

;; -----------------------------------------------------------------------------
;; Formatting & Display
;; -----------------------------------------------------------------------------

(defn format-ns
  "Format nanoseconds in appropriate units."
  [ns]
  (cond
    (< ns 1000) (format "%.1f ns" (double ns))
    (< ns 1000000) (format "%.2f us" (/ ns 1000.0))
    (< ns 1000000000) (format "%.2f ms" (/ ns 1000000.0))
    :else (format "%.2f s" (/ ns 1000000000.0))))

(defn print-result
  "Pretty-print a benchmark result."
  [{:keys [implementation operation size mean-ns std-dev-ns sample-count]}]
  (println (format "  %s %s@%s: %s (+/- %s) [%d samples]"
                   (name implementation)
                   (name operation)
                   (name size)
                   (format-ns mean-ns)
                   (format-ns std-dev-ns)
                   sample-count)))

(defn print-comparison
  "Pretty-print a comparison result."
  [{:keys [impl-a impl-b speedup operation size faster]}]
  (println (format "  %s@%s: %s vs %s"
                   (name operation)
                   (name size)
                   (name (:implementation impl-a))
                   (name (:implementation impl-b))))
  (println (format "    %s: %s (+/- %s)"
                   (name (:implementation impl-a))
                   (format-ns (:mean-ns impl-a))
                   (format-ns (:std-dev-ns impl-a))))
  (println (format "    %s: %s (+/- %s)"
                   (name (:implementation impl-b))
                   (format-ns (:mean-ns impl-b))
                   (format-ns (:std-dev-ns impl-b))))
  (println (format "    Speedup: %.2fx (%s is faster)"
                   speedup
                   (name faster))))

;; -----------------------------------------------------------------------------
;; Metal GPU Benchmarks
;; -----------------------------------------------------------------------------

(defn metal-available?
  "Check if Metal GPU is available for benchmarks."
  []
  (try
    (require 'metalmatrix.dispatch)
    (let [dispatch-ns (find-ns 'metalmatrix.dispatch)
          avail-fn (ns-resolve dispatch-ns 'metal-available?)]
      (and avail-fn (avail-fn)))
    (catch Exception _ false)))

(defn metal-random-matrix
  "Create a random MetalMatrix for benchmarking.
   Returns a MetalMatrix instance with GPU-resident data."
  [rows cols]
  (require 'metalmatrix.impl.metal)
  (require 'metalmatrix.dispatch)
  (let [metal-ns (find-ns 'metalmatrix.impl.metal)
        ->metal-matrix (ns-resolve metal-ns '->metal-matrix)
        dispatch-ns (find-ns 'metalmatrix.dispatch)
        get-device (ns-resolve dispatch-ns 'get-device)
        data (vec (repeatedly rows #(vec (repeatedly cols rand))))]
    (->metal-matrix data :device (get-device))))

(def metal-operations
  "Metal-specific benchmark operations.
   These use GPU acceleration via MPS."

  {:metal-mmul
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:a (metal-random-matrix r c)
                :b (metal-random-matrix c r)}))
    :op (fn [{:keys [a b]}]
          ;; Use MPS matrix multiply
          (require 'metalmatrix.metal.mps)
          (require 'metalmatrix.dispatch)
          (let [mps-ns (find-ns 'metalmatrix.metal.mps)
                dispatch-ns (find-ns 'metalmatrix.dispatch)
                matrix-multiply (ns-resolve mps-ns 'matrix-multiply)
                get-device (ns-resolve dispatch-ns 'get-device)
                get-queue (ns-resolve dispatch-ns 'get-queue)
                device (get-device)
                queue (get-queue)
                a-data (vec (seq a))
                b-data (vec (seq b))]
            #(matrix-multiply device queue a-data b-data)))
    :description "GPU matrix multiplication via MPS"
    :phase 5}

   :metal-construct
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:data (random-nested-vectors r c)}))
    :op (fn [{:keys [data]}]
          (require 'metalmatrix.impl.metal)
          (require 'metalmatrix.dispatch)
          (let [metal-ns (find-ns 'metalmatrix.impl.metal)
                ->metal-matrix (ns-resolve metal-ns '->metal-matrix)
                dispatch-ns (find-ns 'metalmatrix.dispatch)
                get-device (ns-resolve dispatch-ns 'get-device)
                device (get-device)]
            #(->metal-matrix data :device device)))
    :description "MetalMatrix construction (CPU->GPU transfer)"
    :phase 5}

   :metal-access
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims
                   mat (metal-random-matrix r c)
                   ;; Pre-generate indices for access
                   indices (vec (repeatedly 100 #(vector (rand-int r) (rand-int c))))]
               {:mat mat :indices indices}))
    :op (fn [{:keys [mat indices]}]
          (require 'metalmatrix.impl.metal)
          (let [metal-ns (find-ns 'metalmatrix.impl.metal)
                mget (ns-resolve metal-ns 'mget)]
            #(doseq [[i j] indices]
               (mget mat i j))))
    :description "MetalMatrix random element access (100 accesses)"
    :phase 5}

   :metal-to-vectors
   {:setup (fn [{:keys [dims]}]
             (let [[r c] dims]
               {:mat (metal-random-matrix r c)}))
    :op (fn [{:keys [mat]}]
          #(vec (seq mat)))
    :description "MetalMatrix to nested vectors (GPU->CPU transfer)"
    :phase 5}})

(defn bench-metal-operation
  "Benchmark a Metal-specific operation.

   Arguments:
   - operation: Metal operation keyword (:metal-mmul, :metal-construct, etc.)
   - size-key: Size keyword (:small, :medium, :large, :xlarge)
   - opts: Benchmark options

   Returns structured result map or nil if Metal unavailable."
  [operation size-key & [{:as opts}]]
  (when (metal-available?)
    (let [{:keys [setup op description]} (get metal-operations operation)
          size-spec (get size-specs size-key)]
      (when-not setup
        (throw (ex-info "Unknown Metal operation" {:operation operation})))
      (when-not size-spec
        (throw (ex-info "Unknown size" {:size size-key})))
      (let [setup-data (setup size-spec)
            thunk (op setup-data)
            result (bench-expr thunk (merge {:quick? *quick-bench*} opts))]
        (assoc result
               :operation operation
               :size size-key
               :description description
               :implementation :metal)))))

(defn compare-cpu-gpu
  "Compare CPU (Accelerate) vs GPU (Metal) for an operation.

   Returns comparison result with speedup calculation,
   or nil if Metal unavailable."
  [cpu-operation metal-operation size-key & [{:as opts}]]
  (when (metal-available?)
    (let [{cpu-setup :setup cpu-op :op} (get operations cpu-operation)
          {metal-setup :setup metal-op :op} (get metal-operations metal-operation)
          size-spec (get size-specs size-key)]
      (when-not cpu-setup
        (throw (ex-info "Unknown CPU operation" {:operation cpu-operation})))
      (when-not metal-setup
        (throw (ex-info "Unknown Metal operation" {:operation metal-operation})))

      ;; Run CPU benchmark
      (binding [impl/*matrix-implementation* :accelerate]
        (let [cpu-setup-data (cpu-setup size-spec)
              cpu-thunk (cpu-op cpu-setup-data)
              cpu-result (bench-expr cpu-thunk (merge {:quick? *quick-bench*} opts))

              ;; Run Metal benchmark
              metal-setup-data (metal-setup size-spec)
              metal-thunk (metal-op metal-setup-data)
              metal-result (bench-expr metal-thunk (merge {:quick? *quick-bench*} opts))

              speedup (/ (:mean-ns cpu-result) (:mean-ns metal-result))]
          {:cpu (assoc cpu-result :operation cpu-operation :implementation :accelerate)
           :gpu (assoc metal-result :operation metal-operation :implementation :metal)
           :speedup speedup
           :gpu-faster? (> speedup 1.0)
           :size size-key})))))

(defn compare-three-impls
  "Compare all three implementations: accelerate, vectorz, and metal.

   Returns map with results for each implementation and pairwise speedups."
  [operation size-key & [{:as opts}]]
  (let [size-spec (get size-specs size-key)
        {:keys [setup op]} (get operations operation)
        opts (merge {:quick? *quick-bench*} opts)]
    (when-not setup
      (throw (ex-info "Unknown operation" {:operation operation})))

    (let [;; Accelerate benchmark
          accel-result (binding [impl/*matrix-implementation* :accelerate]
                         (let [data (setup size-spec)
                               thunk (op data)]
                           (bench-expr thunk opts)))

          ;; Vectorz benchmark
          vectorz-result (binding [impl/*matrix-implementation* :vectorz]
                           (let [data (setup size-spec)
                                 thunk (op data)]
                             (bench-expr thunk opts)))

          ;; Metal benchmark (if available)
          metal-operation (keyword (str "metal-" (name operation)))
          metal-result (when (and (metal-available?)
                                  (contains? metal-operations metal-operation))
                         (let [{:keys [setup op]} (get metal-operations metal-operation)
                               data (setup size-spec)
                               thunk (op data)]
                           (bench-expr thunk opts)))]

      {:operation operation
       :size size-key
       :accelerate (assoc accel-result :implementation :accelerate)
       :vectorz (assoc vectorz-result :implementation :vectorz)
       :metal (when metal-result (assoc metal-result :implementation :metal))
       :speedups
       {:accel-vs-vectorz (/ (:mean-ns vectorz-result) (:mean-ns accel-result))
        :accel-vs-metal (when metal-result
                          (/ (:mean-ns accel-result) (:mean-ns metal-result)))
        :vectorz-vs-metal (when metal-result
                            (/ (:mean-ns vectorz-result) (:mean-ns metal-result)))}})))

(defn print-three-impl-comparison
  "Pretty-print a three-implementation comparison."
  [{:keys [operation size accelerate vectorz metal speedups]}]
  (println)
  (println (format "=== %s @ %s ===" (name operation) (name size)))
  (println (format "  Accelerate: %s (+/- %s)"
                   (format-ns (:mean-ns accelerate))
                   (format-ns (:std-dev-ns accelerate))))
  (println (format "  Vectorz:    %s (+/- %s)"
                   (format-ns (:mean-ns vectorz))
                   (format-ns (:std-dev-ns vectorz))))
  (when metal
    (println (format "  Metal GPU:  %s (+/- %s)"
                     (format-ns (:mean-ns metal))
                     (format-ns (:std-dev-ns metal)))))
  (println)
  (println "  Speedups:")
  (println (format "    Accelerate vs Vectorz: %.2fx (Accelerate %s)"
                   (:accel-vs-vectorz speedups)
                   (if (> (:accel-vs-vectorz speedups) 1) "faster" "slower")))
  (when (:accel-vs-metal speedups)
    (println (format "    Accelerate vs Metal:   %.2fx (Metal %s)"
                     (:accel-vs-metal speedups)
                     (if (> (:accel-vs-metal speedups) 1) "faster" "slower")))
    (println (format "    Vectorz vs Metal:      %.2fx (Metal %s)"
                     (:vectorz-vs-metal speedups)
                     (if (> (:vectorz-vs-metal speedups) 1) "faster" "slower")))))

;; -----------------------------------------------------------------------------
;; REPL Utilities
;; -----------------------------------------------------------------------------

(comment
  ;; Example usage:

  ;; Single operation benchmark
  (bench-operation :vectorz :mmul :medium)

  ;; Compare implementations
  (print-comparison (compare-operation :accelerate :vectorz :mmul :medium))

  ;; Quick benchmark expression
  (quick-bench (Thread/sleep 10))

  ;; Full benchmark with criterium stats
  (bench (Thread/sleep 10))

  ;; Metal-specific benchmarks
  (bench-metal-operation :metal-mmul :medium)

  ;; Compare CPU vs GPU
  (compare-cpu-gpu :mmul :metal-mmul :medium)

  ;; Compare all three implementations
  (print-three-impl-comparison
   (compare-three-impls :mmul :medium))

  ;; Check Metal availability
  (metal-available?))
