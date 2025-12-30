(ns metalmatrix.dispatch
  "Hybrid CPU/GPU dispatch for matrix operations.

   Automatically selects between Accelerate (CPU) and Metal (GPU) backends
   based on matrix dimensions and operation type.

   Key concepts:
   - *gpu-threshold*: Minimum elements for GPU dispatch (default 10000)
   - *force-backend*: Override automatic selection (:cpu, :gpu, or nil)
   - with-backend macro: Execute code with a specific backend

   The dispatcher considers:
   - Matrix size (total elements)
   - Operation type (GEMM benefits from GPU at smaller sizes)
   - Metal availability on the system
   - Explicit user preferences"
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Configuration
;; =============================================================================

(def ^:dynamic *gpu-threshold*
  "Minimum total elements for GPU dispatch.
   Matrices smaller than this use CPU for lower overhead.
   Default: 10000 (100x100 = 10000 elements)"
  10000)

(def ^:dynamic *force-backend*
  "Force a specific backend (:cpu, :gpu, or nil for auto).
   Useful for testing or when user knows best."
  nil)

(def ^:private operation-thresholds
  "Operation-specific threshold multipliers.
   GEMM benefits from GPU at smaller sizes than element-wise ops."
  {:gemm    0.5    ; GPU beneficial at half the default threshold
   :add     1.0    ; Standard threshold
   :sub     1.0
   :mul     1.0
   :div     1.0
   :scale   1.2    ; Slightly higher - overhead may not be worth it
   :default 1.0})

(defn set-gpu-threshold!
  "Set the GPU dispatch threshold globally.

   Parameters:
     n - Minimum number of elements for GPU dispatch

   Example:
     (set-gpu-threshold! 50000) ; Use GPU only for 50000+ elements"
  [n]
  (alter-var-root #'*gpu-threshold* (constantly n)))

(defn get-gpu-threshold
  "Get the current GPU dispatch threshold."
  []
  *gpu-threshold*)

;; =============================================================================
;; Backend Detection
;; =============================================================================

(defonce ^:private cached-device (atom nil))
(defonce ^:private cached-queue (atom nil))
(defonce ^:private metal-available-cached (atom nil))

(defn metal-available?
  "Check if Metal GPU is available on this system.
   Result is cached after first check."
  []
  (if-let [cached @metal-available-cached]
    cached
    (let [available (try
                      (MetalDevice/isMetalAvailable)
                      (catch Exception _e
                        false))]
      (reset! metal-available-cached available)
      available)))

(defn get-device
  "Get the default Metal device (cached).
   Returns nil if Metal is not available."
  ^MemorySegment []
  (or @cached-device
      (when (metal-available?)
        (let [device (MetalDevice/getDefaultDevice)]
          (when (and device (not (.equals ^MemorySegment device MemorySegment/NULL)))
            (reset! cached-device device)
            device)))))

(defn get-queue
  "Get a command queue for the default device (cached).
   Returns nil if Metal is not available."
  ^MemorySegment []
  (or @cached-queue
      (when-let [dev (get-device)]
        (let [queue (MetalDevice/createCommandQueue dev)]
          (when (and queue (not (.equals ^MemorySegment queue MemorySegment/NULL)))
            (reset! cached-queue queue)
            queue)))))

(defn reset-metal-cache!
  "Reset the cached Metal device and queue.
   Useful for testing or after device changes."
  []
  (reset! cached-device nil)
  (reset! cached-queue nil)
  (reset! metal-available-cached nil))

(defn get-device-info
  "Get information about the current Metal device.
   Returns a map with device details, or nil if Metal is not available."
  []
  (when-let [dev (get-device)]
    {:name (MetalDevice/getDeviceName dev)
     :max-buffer-length (MetalDevice/getMaxBufferLength dev)
     :recommended-max-working-set (MetalDevice/getRecommendedMaxWorkingSetSize dev)}))

;; =============================================================================
;; Backend Selection
;; =============================================================================

(defn effective-threshold
  "Calculate effective threshold for an operation type."
  [op]
  (let [multiplier (get operation-thresholds op (:default operation-thresholds))]
    (long (* *gpu-threshold* multiplier))))

(defn choose-backend
  "Choose backend for operation based on matrix size.
   Returns :gpu or :cpu.

   Parameters:
     rows - number of rows
     cols - number of columns (or elements for vectors)
     op   - operation keyword (some ops have different thresholds)

   Examples:
     (choose-backend 100 100)       ; => :gpu (10000 elements)
     (choose-backend 50 50)         ; => :cpu (2500 elements)
     (choose-backend 100 50 :gemm)  ; => :gpu (5000 elements, lower threshold)"
  ([rows cols]
   (choose-backend rows cols :default))
  ([rows cols op]
   (cond
     ;; Forced backend
     (= *force-backend* :cpu) :cpu
     (= *force-backend* :gpu) :gpu

     ;; No Metal available
     (not (metal-available?)) :cpu

     ;; Size-based threshold
     (< (* (long rows) (long cols)) (effective-threshold op)) :cpu

     ;; GPU for large matrices
     :else :gpu)))

(defn choose-backend-for-matrices
  "Choose backend for operation based on multiple matrix sizes.
   Uses the largest matrix to determine the backend.

   Parameters:
     dims - sequence of [rows cols] pairs
     op   - operation keyword

   Example:
     (choose-backend-for-matrices [[100 200] [200 50]] :gemm)"
  [dims op]
  (let [max-elements (reduce max 0 (map (fn [[r c]] (* (long r) (long c))) dims))]
    (cond
      (= *force-backend* :cpu) :cpu
      (= *force-backend* :gpu) :gpu
      (not (metal-available?)) :cpu
      (< max-elements (effective-threshold op)) :cpu
      :else :gpu)))

(defmacro with-backend
  "Execute body with a forced backend.

   Usage:
     (with-backend :gpu
       (m/mmul a b))

     (with-backend :cpu
       (do-cpu-intensive-ops))"
  [backend & body]
  `(binding [*force-backend* ~backend]
     ~@body))

(defmacro with-threshold
  "Execute body with a specific GPU threshold.

   Usage:
     (with-threshold 50000
       (m/mmul a b))  ; Only uses GPU if >= 50000 elements"
  [threshold & body]
  `(binding [*gpu-threshold* ~threshold]
     ~@body))

;; =============================================================================
;; Dispatch Utilities
;; =============================================================================

(defn dispatch-info
  "Get diagnostic information about how dispatch would work.
   Useful for debugging and profiling.

   Parameters:
     rows - number of rows
     cols - number of columns
     op   - operation keyword (optional)

   Returns a map with dispatch details."
  ([rows cols]
   (dispatch-info rows cols :default))
  ([rows cols op]
   {:elements (* (long rows) (long cols))
    :operation op
    :effective-threshold (effective-threshold op)
    :selected-backend (choose-backend rows cols op)
    :forced-backend *force-backend*
    :metal-available (metal-available?)
    :has-device (some? (get-device))
    :has-queue (some? (get-queue))}))

(defn backend-stats
  "Get statistics about the current backend configuration."
  []
  {:gpu-threshold *gpu-threshold*
   :forced-backend *force-backend*
   :metal-available (metal-available?)
   :device-info (get-device-info)
   :operation-thresholds operation-thresholds})

;; =============================================================================
;; Dispatched Operations (Stubs)
;; =============================================================================
;; These are placeholder implementations showing the dispatch pattern.
;; Actual implementations will integrate with MetalMatrix type in Phase 5.5.

(defn dispatch-gemm
  "Matrix multiplication with automatic backend selection.
   Returns result matrix as nested vectors.

   Note: This is a stub that shows the dispatch pattern.
   Actual GPU implementation requires Metal buffers."
  [a b]
  (let [a-rows (count a)
        a-cols (count (first a))
        b-cols (count (first b))
        backend (choose-backend a-rows a-cols :gemm)]
    {:backend backend
     :operation :gemm
     :dimensions {:a [a-rows a-cols]
                  :b [(count b) b-cols]
                  :result [a-rows b-cols]}
     :note "Stub implementation - actual GEMM would be performed here"}))

(defn dispatch-add
  "Element-wise addition with automatic backend selection.

   Note: This is a stub that shows the dispatch pattern."
  [a b]
  (let [rows (count a)
        cols (count (first a))
        backend (choose-backend rows cols :add)]
    {:backend backend
     :operation :add
     :dimensions [rows cols]
     :note "Stub implementation - actual addition would be performed here"}))

(defn dispatch-scale
  "Scalar multiplication with automatic backend selection.

   Note: This is a stub that shows the dispatch pattern."
  [a scalar]
  (let [rows (count a)
        cols (count (first a))
        backend (choose-backend rows cols :scale)]
    {:backend backend
     :operation :scale
     :dimensions [rows cols]
     :scalar scalar
     :note "Stub implementation - actual scaling would be performed here"}))

(defn dispatch-operation
  "Generic dispatcher for matrix operations.

   Parameters:
     op         - operation keyword (:add, :sub, :mul, :gemm, etc.)
     dims       - sequence of [rows cols] pairs for input matrices
     cpu-fn     - function to call for CPU backend
     gpu-fn     - function to call for GPU backend
     args       - arguments to pass to the operation function

   Returns the result of the appropriate backend function."
  [op dims cpu-fn gpu-fn & args]
  (case (choose-backend-for-matrices dims op)
    :cpu (apply cpu-fn args)
    :gpu (apply gpu-fn args)))

;; =============================================================================
;; Batch Operations
;; =============================================================================

(defn batch-dispatch
  "Dispatch a batch of operations, potentially amortizing GPU overhead.

   For small individual matrices that together exceed the threshold,
   batch processing on GPU may be more efficient than many CPU calls.

   Parameters:
     operations - sequence of {:op :dims :args} maps

   Returns:
     {:backend :gpu|:cpu, :count n, :total-elements m}"
  [operations]
  (let [total-elements (reduce + 0
                               (for [{:keys [dims]} operations
                                     [r c] dims]
                                 (* (long r) (long c))))
        ;; For batch operations, we use a lower threshold since
        ;; GPU overhead is amortized across many operations
        batch-threshold (quot *gpu-threshold* 2)]
    {:backend (cond
                (= *force-backend* :cpu) :cpu
                (= *force-backend* :gpu) :gpu
                (not (metal-available?)) :cpu
                (< total-elements batch-threshold) :cpu
                :else :gpu)
     :count (count operations)
     :total-elements total-elements}))

;; =============================================================================
;; Transparent Dispatch - Helper Functions
;; =============================================================================

(defn- matrix-shape
  "Extract the shape [rows cols] from various matrix representations.

   Supports:
   - Nested vectors [[row1] [row2] ...]
   - AccelerateMatrix instances
   - Any object satisfying PDimensionInfo protocol"
  [m]
  (cond
    ;; Nested vectors
    (and (vector? m) (vector? (first m)))
    [(count m) (count (first m))]

    ;; AccelerateMatrix - check by duck typing for :rows/:cols keys
    (and (instance? clojure.lang.ILookup m)
         (get m :rows)
         (get m :cols))
    [(get m :rows) (get m :cols)]

    ;; Try core.matrix PDimensionInfo protocol
    :else
    (try
      (require 'clojure.core.matrix.protocols)
      (let [mp (find-ns 'clojure.core.matrix.protocols)
            dim-fn (ns-resolve mp 'dimension-count)]
        (if (and dim-fn (dim-fn m 0))
          [(dim-fn m 0) (dim-fn m 1)]
          (throw (ex-info "Unknown matrix type" {:m (type m)}))))
      (catch Exception _e
        (throw (ex-info "Unknown matrix type - cannot determine shape" {:m (type m)}))))))

(defn- to-nested-vectors
  "Convert a matrix to nested vectors (row-major).

   Supports:
   - Nested vectors (returned as-is)
   - AccelerateMatrix instances
   - Any Seqable matrix type"
  [m]
  (cond
    ;; Already nested vectors
    (and (vector? m) (vector? (first m)))
    m

    ;; AccelerateMatrix - use seq to get rows
    (and (instance? clojure.lang.Seqable m)
         (instance? clojure.lang.ILookup m)
         (get m :rows))
    (vec (map vec (seq m)))

    ;; Generic seqable - convert to nested vectors
    (instance? clojure.lang.Seqable m)
    (vec (map vec (seq m)))

    :else
    (throw (ex-info "Cannot convert to nested vectors" {:m (type m)}))))

(defn- from-nested-vectors
  "Convert nested vectors to the same type as the reference matrix.
   Returns nested vectors if reference is nested vectors,
   or creates an AccelerateMatrix if reference is AccelerateMatrix."
  [result reference]
  (cond
    ;; Reference is nested vectors - return as-is
    (and (vector? reference) (vector? (first reference)))
    result

    ;; Reference is AccelerateMatrix - convert result to AccelerateMatrix
    (and (instance? clojure.lang.ILookup reference)
         (get reference :rows))
    (do
      (require 'metalmatrix.impl.base)
      (let [base-ns (find-ns 'metalmatrix.impl.base)
            ctor (ns-resolve base-ns '->accelerate-matrix)]
        (if ctor
          (ctor result)
          result)))

    ;; Default - return nested vectors
    :else
    result))

;; =============================================================================
;; GPU Backend Operations
;; =============================================================================

(defn- gpu-mmul
  "Perform matrix multiplication on GPU using Metal Performance Shaders.
   Returns result as nested vectors."
  [a b]
  (require 'metalmatrix.metal.mps)
  (let [mps-ns (find-ns 'metalmatrix.metal.mps)
        matrix-multiply (ns-resolve mps-ns 'matrix-multiply)
        device (get-device)
        queue (get-queue)
        a-data (to-nested-vectors a)
        b-data (to-nested-vectors b)]
    (if (and device queue matrix-multiply)
      (matrix-multiply device queue a-data b-data)
      (throw (ex-info "GPU matrix multiply not available"
                      {:device device :queue queue})))))

(defn- gpu-add
  "Perform element-wise addition on GPU.
   Note: MPS doesn't have direct element-wise add, so this is a placeholder.
   For now, falls back to CPU."
  [_a _b]
  ;; MPS doesn't have a direct element-wise add operation
  ;; This would require a custom Metal compute shader
  (throw (ex-info "GPU element-wise add not implemented" {})))

(defn- gpu-scale
  "Perform scalar multiplication on GPU.
   Note: MPS doesn't have direct scalar multiply, so this is a placeholder.
   For now, falls back to CPU."
  [_a _scalar]
  ;; MPS doesn't have a direct scalar multiply operation
  ;; This would require a custom Metal compute shader
  (throw (ex-info "GPU scalar multiply not implemented" {})))

;; =============================================================================
;; CPU Backend Operations
;; =============================================================================

(defn- cpu-mmul
  "Perform matrix multiplication on CPU using core.matrix/mmul."
  [a b]
  (require 'clojure.core.matrix)
  (let [mmul-fn (resolve 'clojure.core.matrix/mmul)]
    (if mmul-fn
      (to-nested-vectors (mmul-fn a b))
      ;; Fallback to manual implementation if core.matrix not available
      (let [a-data (to-nested-vectors a)
            b-data (to-nested-vectors b)
            a-rows (count a-data)
            a-cols (count (first a-data))
            b-cols (count (first b-data))]
        (vec (for [i (range a-rows)]
               (vec (for [j (range b-cols)]
                      (reduce + (for [k (range a-cols)]
                                  (* (get-in a-data [i k])
                                     (get-in b-data [k j]))))))))))))

(defn- cpu-add
  "Perform element-wise addition on CPU using core.matrix/add."
  [a b]
  (require 'clojure.core.matrix)
  (let [add-fn (resolve 'clojure.core.matrix/add)]
    (if add-fn
      (to-nested-vectors (add-fn a b))
      ;; Fallback to manual implementation
      (let [a-data (to-nested-vectors a)
            b-data (to-nested-vectors b)]
        (vec (map (fn [row-a row-b]
                    (vec (map + row-a row-b)))
                  a-data b-data))))))

(defn- cpu-scale
  "Perform scalar multiplication on CPU using core.matrix/mul."
  [a scalar]
  (require 'clojure.core.matrix)
  (let [mul-fn (resolve 'clojure.core.matrix/mul)]
    (if mul-fn
      (to-nested-vectors (mul-fn a scalar))
      ;; Fallback to manual implementation
      (let [a-data (to-nested-vectors a)]
        (vec (map (fn [row]
                    (vec (map #(* % scalar) row)))
                  a-data))))))

;; =============================================================================
;; Transparent Dispatch Operations
;; =============================================================================

(def ^:dynamic *log-fallback*
  "When true, log a warning when GPU operation falls back to CPU.
   Default: false"
  false)

(defn- log-fallback-warning
  "Log a warning when falling back from GPU to CPU."
  [op reason]
  (when *log-fallback*
    (println (str "Warning: " op " falling back to CPU: " reason))))

(defn- try-gpu-with-fallback
  "Try GPU operation, fall back to CPU if GPU fails.
   Returns [result backend-used]."
  [op gpu-fn cpu-fn args]
  (if (not (metal-available?))
    ;; No Metal - use CPU directly
    [(apply cpu-fn args) :cpu]
    ;; Try GPU, fall back to CPU on failure
    (try
      [(apply gpu-fn args) :gpu]
      (catch Exception e
        (log-fallback-warning op (.getMessage e))
        [(apply cpu-fn args) :cpu]))))

(defn auto-mmul
  "Matrix multiplication with automatic backend selection.

   Works with nested vectors or AccelerateMatrix instances.
   Returns same type as input.

   Arguments:
     a - Left matrix (nested vectors or AccelerateMatrix)
     b - Right matrix (nested vectors or AccelerateMatrix)

   Returns: Result matrix in same format as input a

   Example:
     (auto-mmul [[1 2] [3 4]] [[5 6] [7 8]])
     ;; => [[19.0 22.0] [43.0 50.0]]"
  [a b]
  (let [[rows-a cols-a] (matrix-shape a)
        [_rows-b cols-b] (matrix-shape b)
        backend (choose-backend rows-a cols-a :gemm)]
    (case backend
      :gpu
      (let [[result actual-backend]
            (try-gpu-with-fallback :mmul gpu-mmul cpu-mmul [a b])]
        (if (= actual-backend :gpu)
          (from-nested-vectors result a)
          (from-nested-vectors result a)))

      :cpu
      (from-nested-vectors (cpu-mmul a b) a))))

(defn auto-add
  "Element-wise addition with automatic backend selection.

   Works with nested vectors or AccelerateMatrix instances.
   Returns same type as input.

   Arguments:
     a - First matrix (nested vectors or AccelerateMatrix)
     b - Second matrix (nested vectors or AccelerateMatrix)

   Returns: Result matrix in same format as input a

   Example:
     (auto-add [[1 2] [3 4]] [[5 6] [7 8]])
     ;; => [[6 8] [10 12]]"
  [a b]
  (let [[rows cols] (matrix-shape a)
        backend (choose-backend rows cols :add)]
    (case backend
      :gpu
      (let [[result _actual-backend]
            (try-gpu-with-fallback :add gpu-add cpu-add [a b])]
        (from-nested-vectors result a))

      :cpu
      (from-nested-vectors (cpu-add a b) a))))

(defn auto-scale
  "Scalar multiplication with automatic backend selection.

   Works with nested vectors or AccelerateMatrix instances.
   Returns same type as input.

   Arguments:
     a      - Matrix (nested vectors or AccelerateMatrix)
     scalar - Scalar value to multiply by

   Returns: Result matrix in same format as input a

   Example:
     (auto-scale [[1 2] [3 4]] 2.0)
     ;; => [[2.0 4.0] [6.0 8.0]]"
  [a scalar]
  (let [[rows cols] (matrix-shape a)
        backend (choose-backend rows cols :scale)]
    (case backend
      :gpu
      (let [[result _actual-backend]
            (try-gpu-with-fallback :scale gpu-scale cpu-scale [a scalar])]
        (from-nested-vectors result a))

      :cpu
      (from-nested-vectors (cpu-scale a scalar) a))))

(defn auto-sub
  "Element-wise subtraction with automatic backend selection.

   Works with nested vectors or AccelerateMatrix instances.
   Returns same type as input.

   Arguments:
     a - First matrix (nested vectors or AccelerateMatrix)
     b - Second matrix (nested vectors or AccelerateMatrix)

   Returns: Result matrix in same format as input a (a - b)"
  [a b]
  (let [[rows cols] (matrix-shape a)]
    ;; Subtraction is always CPU for now (no GPU implementation)
    (from-nested-vectors
     (let [a-data (to-nested-vectors a)
           b-data (to-nested-vectors b)]
       (vec (map (fn [row-a row-b]
                   (vec (map - row-a row-b)))
                 a-data b-data)))
     a)))

(defn auto-transpose
  "Matrix transpose with automatic backend selection.

   Works with nested vectors or AccelerateMatrix instances.
   Returns same type as input.

   Arguments:
     a - Matrix to transpose (nested vectors or AccelerateMatrix)

   Returns: Transposed matrix in same format as input"
  [a]
  (let [a-data (to-nested-vectors a)
        rows (count a-data)
        cols (count (first a-data))]
    (from-nested-vectors
     (vec (for [j (range cols)]
            (vec (for [i (range rows)]
                   (get-in a-data [i j])))))
     a)))

;; =============================================================================
;; Dispatch Result Info
;; =============================================================================

(defn auto-mmul-info
  "Get information about how auto-mmul would dispatch.
   Useful for debugging and understanding dispatch decisions.

   Arguments:
     a - Left matrix
     b - Right matrix

   Returns: Map with dispatch information"
  [a b]
  (let [[rows-a cols-a] (matrix-shape a)
        [rows-b cols-b] (matrix-shape b)]
    {:operation :mmul
     :a-shape [rows-a cols-a]
     :b-shape [rows-b cols-b]
     :result-shape [rows-a cols-b]
     :selected-backend (choose-backend rows-a cols-a :gemm)
     :metal-available (metal-available?)
     :threshold (effective-threshold :gemm)
     :elements (* rows-a cols-a)}))

;; =============================================================================
;; Async Operations
;; =============================================================================
;; GPU operations can run asynchronously while CPU continues working.
;; These functions return futures that yield results when complete.

(defonce ^:private pending-gpu-ops (atom 0))

(defn gpu-busy?
  "Check if GPU has pending operations.
   Returns true if there are pending GPU operations."
  []
  (pos? @pending-gpu-ops))

(defn sync!
  "Force synchronization of all pending GPU work.
   Blocks until all pending GPU operations complete.
   Returns the number of operations that were pending."
  []
  (let [pending @pending-gpu-ops]
    ;; In a real implementation, this would wait for Metal command buffers
    ;; For now, we rely on futures being resolved
    (while (gpu-busy?)
      (Thread/sleep 1))
    pending))

(defn- async-gpu-mmul
  "Asynchronous GPU matrix multiplication.
   Returns a promise that completes when GPU finishes."
  [a b]
  (let [p (promise)]
    (swap! pending-gpu-ops inc)
    (future
      (try
        (let [result (gpu-mmul a b)]
          (deliver p result))
        (catch Exception e
          ;; Fall back to CPU on GPU failure
          (log-fallback-warning :mmul (.getMessage e))
          (deliver p (cpu-mmul a b)))
        (finally
          (swap! pending-gpu-ops dec))))
    p))

(defn- async-gpu-add
  "Asynchronous GPU element-wise addition.
   Returns a promise that completes when GPU finishes."
  [a b]
  (let [p (promise)]
    (swap! pending-gpu-ops inc)
    (future
      (try
        (let [result (gpu-add a b)]
          (deliver p result))
        (catch Exception e
          ;; Fall back to CPU on GPU failure
          (log-fallback-warning :add (.getMessage e))
          (deliver p (cpu-add a b)))
        (finally
          (swap! pending-gpu-ops dec))))
    p))

(defn- async-gpu-scale
  "Asynchronous GPU scalar multiplication.
   Returns a promise that completes when GPU finishes."
  [a scalar]
  (let [p (promise)]
    (swap! pending-gpu-ops inc)
    (future
      (try
        (let [result (gpu-scale a scalar)]
          (deliver p result))
        (catch Exception e
          ;; Fall back to CPU on GPU failure
          (log-fallback-warning :scale (.getMessage e))
          (deliver p (cpu-scale a scalar)))
        (finally
          (swap! pending-gpu-ops dec))))
    p))

(defn async-mmul
  "Asynchronous matrix multiplication.
   Returns a future that yields the result.

   For GPU: submits to Metal and returns immediately
   For CPU: runs in thread pool

   The result type matches the input type (nested vectors or AccelerateMatrix).

   Arguments:
     a - Left matrix (nested vectors or AccelerateMatrix)
     b - Right matrix (nested vectors or AccelerateMatrix)

   Returns: A future/promise that yields the result matrix

   Usage:
     (let [result (async-mmul a b)]
       ; do other work
       @result)  ; blocks until complete

   Example:
     (let [f (async-mmul [[1 2] [3 4]] [[5 6] [7 8]])]
       (println \"Computing in background...\")
       @f)  ; => [[19.0 22.0] [43.0 50.0]]"
  [a b]
  (let [[rows-a cols-a] (matrix-shape a)
        backend (choose-backend rows-a cols-a :gemm)]
    (case backend
      :gpu (let [result-promise (async-gpu-mmul a b)]
             (reify
               clojure.lang.IDeref
               (deref [_] (from-nested-vectors @result-promise a))
               clojure.lang.IBlockingDeref
               (deref [_ timeout-ms timeout-val]
                 (let [result (deref result-promise timeout-ms ::timeout)]
                   (if (= result ::timeout)
                     timeout-val
                     (from-nested-vectors result a))))
               clojure.lang.IPending
               (isRealized [_] (realized? result-promise))))
      :cpu (future (auto-mmul a b)))))

(defn async-add
  "Asynchronous element-wise addition.
   Returns a future that yields the result.

   For GPU: submits to Metal and returns immediately
   For CPU: runs in thread pool

   The result type matches the input type.

   Arguments:
     a - First matrix (nested vectors or AccelerateMatrix)
     b - Second matrix (nested vectors or AccelerateMatrix)

   Returns: A future/promise that yields the result matrix

   Usage:
     (let [result (async-add a b)]
       ; do other work
       @result)  ; blocks until complete"
  [a b]
  (let [[rows cols] (matrix-shape a)
        backend (choose-backend rows cols :add)]
    (case backend
      :gpu (let [result-promise (async-gpu-add a b)]
             (reify
               clojure.lang.IDeref
               (deref [_] (from-nested-vectors @result-promise a))
               clojure.lang.IBlockingDeref
               (deref [_ timeout-ms timeout-val]
                 (let [result (deref result-promise timeout-ms ::timeout)]
                   (if (= result ::timeout)
                     timeout-val
                     (from-nested-vectors result a))))
               clojure.lang.IPending
               (isRealized [_] (realized? result-promise))))
      :cpu (future (auto-add a b)))))

(defn async-scale
  "Asynchronous scalar multiplication.
   Returns a future that yields the result.

   For GPU: submits to Metal and returns immediately
   For CPU: runs in thread pool

   The result type matches the input type.

   Arguments:
     a      - Matrix (nested vectors or AccelerateMatrix)
     scalar - Scalar value to multiply by

   Returns: A future/promise that yields the result matrix

   Usage:
     (let [result (async-scale a 2.0)]
       ; do other work
       @result)  ; blocks until complete"
  [a scalar]
  (let [[rows cols] (matrix-shape a)
        backend (choose-backend rows cols :scale)]
    (case backend
      :gpu (let [result-promise (async-gpu-scale a scalar)]
             (reify
               clojure.lang.IDeref
               (deref [_] (from-nested-vectors @result-promise a))
               clojure.lang.IBlockingDeref
               (deref [_ timeout-ms timeout-val]
                 (let [result (deref result-promise timeout-ms ::timeout)]
                   (if (= result ::timeout)
                     timeout-val
                     (from-nested-vectors result a))))
               clojure.lang.IPending
               (isRealized [_] (realized? result-promise))))
      :cpu (future (auto-scale a scalar)))))

;; =============================================================================
;; Batch Async Operations
;; =============================================================================

(defn async-batch
  "Execute multiple operations in parallel.
   Returns a vector of futures.

   Each operation is specified as a vector [op & args] where op is one of:
   - :mmul - matrix multiplication (args: a b)
   - :add  - element-wise addition (args: a b)
   - :scale - scalar multiplication (args: a scalar)

   Arguments:
     ops - Variable number of [op & args] vectors

   Returns: Vector of futures, one per operation

   Usage:
     (let [[r1 r2 r3] (async-batch
                       [:mmul a b]
                       [:add c d]
                       [:scale e 2.0])]
       [@r1 @r2 @r3])

   Example:
     (let [a [[1 2] [3 4]]
           b [[5 6] [7 8]]
           [mmul-result add-result] (async-batch
                                      [:mmul a b]
                                      [:add a b])]
       {:mmul @mmul-result
        :add @add-result})"
  [& ops]
  (mapv (fn [[op & args]]
          (case op
            :mmul (apply async-mmul args)
            :add (apply async-add args)
            :scale (apply async-scale args)
            (throw (ex-info (str "Unknown async operation: " op)
                            {:op op :args args}))))
        ops))

;; =============================================================================
;; Wait Helpers
;; =============================================================================

(defn await-all
  "Wait for all futures to complete.
   Returns a vector of results in the same order as input futures.

   Arguments:
     futures - A sequence of futures/promises to wait for

   Returns: Vector of deref'd results

   Example:
     (let [futures (async-batch [:mmul a b] [:add c d])]
       (await-all futures))  ; => [mmul-result add-result]"
  [futures]
  (mapv deref futures))

(defn await-any
  "Wait for any future to complete.
   Returns [index result] of the first completed future.

   Uses polling to check which future completes first.
   If multiple futures are already realized, returns the first one found.

   Arguments:
     futures - A sequence of futures/promises to wait for

   Returns: [index result] where index is the position in the input sequence

   Example:
     (let [[idx result] (await-any [(async-mmul a b) (async-add c d)])]
       (println \"First completed:\" idx)
       result)"
  [futures]
  (let [futures-vec (vec futures)
        n (count futures-vec)]
    (loop []
      ;; Check if any future is realized
      (if-let [idx (first (filter #(realized? (futures-vec %)) (range n)))]
        [idx @(futures-vec idx)]
        (do
          (Thread/sleep 1)
          (recur))))))

(defn await-first
  "Wait for the first future to complete and return its result.
   Unlike await-any, does not return the index.

   Arguments:
     futures - A sequence of futures/promises to wait for

   Returns: The result of the first completed future

   Example:
     (await-first [(async-mmul a b) (async-add c d)])"
  [futures]
  (second (await-any futures)))

;; =============================================================================
;; Mixed Matrix Type Support (CPU/GPU Transparent Operations)
;; =============================================================================

(defn- detect-matrix-type
  "Detect the type of a matrix for dispatch purposes.
   Returns :metal, :accelerate, :vectors, or :unknown."
  [m]
  (cond
    (nil? m) :unknown

    ;; Check for MetalMatrix by duck typing
    (and (instance? clojure.lang.ILookup m)
         (= :float32 (get m :dtype)))
    :metal

    ;; Check for AccelerateMatrix by duck typing (has :column-major? key)
    (and (instance? clojure.lang.ILookup m)
         (contains? #{true false} (get m :column-major?)))
    :accelerate

    ;; Nested vectors
    (and (vector? m) (vector? (first m)))
    :vectors

    :else :unknown))

(defn- mixed-types?
  "Check if matrices have mixed types (CPU and GPU)."
  [& matrices]
  (let [types (set (map detect-matrix-type matrices))]
    (and (contains? types :metal)
         (or (contains? types :accelerate)
             (contains? types :vectors)))))

(defn coerce-for-operation
  "Coerce matrices to compatible types for an operation.

   When mixing CPU (AccelerateMatrix, vectors) and GPU (MetalMatrix) matrices:
   - If the operation is beneficial on GPU and matrices are large enough, transfer all to GPU
   - Otherwise, transfer all to CPU

   Arguments:
     op       - Operation keyword (:gemm, :add, etc.)
     matrices - Sequence of matrices to coerce

   Options (keyword arguments):
     :prefer  - :gpu, :cpu, or :auto (default :auto)
     :device  - Metal device for GPU operations

   Returns: Vector of coerced matrices (all same type)"
  [op matrices & {:keys [prefer device]
                  :or {prefer :auto}}]
  (if-not (apply mixed-types? matrices)
    ;; All same type - return as-is
    (vec matrices)
    ;; Mixed types - need to coerce
    (let [;; Calculate total elements for threshold decision
          total-elements (reduce +
                                 (map (fn [m]
                                        (let [[r c] (matrix-shape m)]
                                          (* (long r) (long c))))
                                      matrices))
          ;; Decide which backend to use
          use-gpu? (cond
                     (= prefer :gpu) true
                     (= prefer :cpu) false
                     ;; Auto - based on size and operation
                     (not (metal-available?)) false
                     (>= total-elements (effective-threshold op)) true
                     :else false)]
      (if use-gpu?
        ;; Coerce all to GPU
        (do
          (require 'metalmatrix.transfer)
          (let [to-metal (resolve 'metalmatrix.transfer/to-metal)]
            (mapv #(to-metal % :device (or device (get-device))) matrices)))
        ;; Coerce all to CPU
        (do
          (require 'metalmatrix.transfer)
          (let [to-cpu (resolve 'metalmatrix.transfer/to-cpu)]
            (mapv to-cpu matrices)))))))

(defn with-auto-transfer
  "Execute a function with automatic matrix transfer for mixed types.

   This is a helper for implementing operations that work transparently
   on both CPU and GPU matrices.

   Arguments:
     op     - Operation keyword for threshold calculation
     f      - Function to execute with coerced matrices
     matrices - Matrices to coerce

   Options (keyword arguments):
     :prefer - :gpu, :cpu, or :auto (default :auto)
     :device - Metal device for GPU operations

   Returns: Result of applying f to coerced matrices

   Example:
     (with-auto-transfer :gemm mmul-impl [matrix-a matrix-b])"
  [op f matrices & {:keys [prefer device] :or {prefer :auto}}]
  (let [coerced (coerce-for-operation op matrices :prefer prefer :device device)]
    (apply f coerced)))

(defn transparent-mmul
  "Matrix multiplication that transparently handles mixed CPU/GPU matrices.

   When one matrix is on GPU and another on CPU:
   - For large matrices (above threshold), transfers both to GPU
   - For small matrices, transfers both to CPU

   Arguments:
     a - Left matrix (AccelerateMatrix, MetalMatrix, or vectors)
     b - Right matrix (AccelerateMatrix, MetalMatrix, or vectors)

   Options (keyword arguments):
     :prefer - :gpu, :cpu, or :auto (default :auto)
     :device - Metal device for GPU operations

   Returns: Result matrix (same type as determined by coercion)

   Example:
     (transparent-mmul cpu-matrix gpu-matrix)
     (transparent-mmul gpu-matrix [[1 2] [3 4]])"
  [a b & {:keys [prefer device] :or {prefer :auto}}]
  (let [[a' b'] (coerce-for-operation :gemm [a b] :prefer prefer :device device)
        result-type (detect-matrix-type a')]
    (case result-type
      :metal
      (do
        (require 'metalmatrix.metal.mps)
        (let [mps-ns (find-ns 'metalmatrix.metal.mps)
              matrix-multiply (ns-resolve mps-ns 'matrix-multiply)
              a-data (to-nested-vectors a')
              b-data (to-nested-vectors b')
              dev (or device (get-device))
              queue (get-queue)]
          ;; Return as MetalMatrix
          (require 'metalmatrix.impl.metal)
          (let [metal-ns (find-ns 'metalmatrix.impl.metal)
                ->metal-matrix (ns-resolve metal-ns '->metal-matrix)
                result-data (matrix-multiply dev queue a-data b-data)]
            (->metal-matrix result-data :device dev))))

      :accelerate
      (auto-mmul a' b')

      :vectors
      (cpu-mmul a' b')

      ;; Default
      (cpu-mmul a' b'))))

(defn transparent-add
  "Element-wise addition that transparently handles mixed CPU/GPU matrices.

   Arguments:
     a - First matrix
     b - Second matrix

   Options (keyword arguments):
     :prefer - :gpu, :cpu, or :auto (default :auto)
     :device - Metal device for GPU operations

   Returns: Result matrix"
  [a b & {:keys [prefer device] :or {prefer :auto}}]
  (let [[a' b'] (coerce-for-operation :add [a b] :prefer prefer :device device)
        result-type (detect-matrix-type a')]
    (case result-type
      ;; GPU add not yet implemented - always use CPU
      :metal
      (do
        ;; Convert result back to MetalMatrix after CPU operation
        (require 'metalmatrix.transfer)
        (let [to-cpu (resolve 'metalmatrix.transfer/to-cpu)
              to-metal (resolve 'metalmatrix.transfer/to-metal)
              cpu-result (cpu-add (to-cpu a') (to-cpu b'))]
          (to-metal cpu-result :device (or device (get-device)))))

      :accelerate
      (auto-add a' b')

      :vectors
      (cpu-add a' b')

      ;; Default
      (cpu-add a' b'))))

(defn transparent-scale
  "Scalar multiplication that transparently handles CPU/GPU matrices.

   Arguments:
     a      - Matrix
     scalar - Scalar value

   Options (keyword arguments):
     :prefer - :gpu, :cpu, or :auto (default :auto)
     :device - Metal device for GPU operations

   Returns: Result matrix"
  [a scalar & {:keys [prefer device] :or {prefer :auto}}]
  (let [[a'] (coerce-for-operation :scale [a] :prefer prefer :device device)
        result-type (detect-matrix-type a')]
    (case result-type
      ;; GPU scale not yet implemented - always use CPU
      :metal
      (do
        ;; Convert result back to MetalMatrix after CPU operation
        (require 'metalmatrix.transfer)
        (let [to-cpu (resolve 'metalmatrix.transfer/to-cpu)
              to-metal (resolve 'metalmatrix.transfer/to-metal)
              cpu-result (cpu-scale (to-cpu a') scalar)]
          (to-metal cpu-result :device (or device (get-device)))))

      :accelerate
      (auto-scale a' scalar)

      :vectors
      (cpu-scale a' scalar)

      ;; Default
      (cpu-scale a' scalar))))

(defn operation-will-transfer?
  "Check if an operation between matrices would require a transfer.

   Useful for understanding performance implications.

   Arguments:
     op       - Operation keyword (:gemm, :add, etc.)
     matrices - Matrices to check

   Returns: Map with transfer info"
  [op matrices]
  (let [types (mapv detect-matrix-type matrices)
        has-metal (some #{:metal} types)
        has-cpu (some #{:accelerate :vectors} types)
        mixed (and has-metal has-cpu)
        total-elements (reduce +
                               (map (fn [m]
                                      (let [[r c] (matrix-shape m)]
                                        (* (long r) (long c))))
                                    matrices))
        would-use-gpu (and (metal-available?)
                           (>= total-elements (effective-threshold op)))]
    {:types types
     :mixed mixed
     :needs-transfer mixed
     :would-use-gpu would-use-gpu
     :total-elements total-elements
     :threshold (effective-threshold op)}))
