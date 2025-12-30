(ns metalmatrix.transfer
  "CPU/GPU matrix transfer functions for metalmatrix.

   This namespace provides functions for transferring matrices between
   CPU (AccelerateMatrix, double64) and GPU (MetalMatrix, float32) memory.

   Key functions:
   - to-metal   : Convert any matrix to MetalMatrix (GPU)
   - to-cpu     : Convert MetalMatrix to AccelerateMatrix (CPU)
   - ensure-metal : Ensure matrix is on GPU (no-op if already MetalMatrix)
   - ensure-cpu   : Ensure matrix is on CPU (no-op if already AccelerateMatrix)

   Precision Note:
   - AccelerateMatrix uses double precision (64-bit, ~15 decimal digits)
   - MetalMatrix uses float precision (32-bit, ~7 decimal digits)
   - Converting double -> float may result in precision loss
   - Use *warn-on-precision-loss* to enable warnings

   Example:
     (let [cpu-mat (base/->accelerate-matrix [[1 2] [3 4]])
           gpu-mat (to-metal cpu-mat)]
       ;; Use gpu-mat with Metal operations
       (to-cpu gpu-mat))  ; Convert back to CPU"
  (:require [metalmatrix.impl.base :as base]
            [metalmatrix.impl.metal :as metal]
            [metalmatrix.metal.memory :as mem]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.dispatch :as dispatch])
  (:import [metalmatrix.impl.metal MetalMatrix]
           [metalmatrix.impl.base AccelerateMatrix]
           [java.lang.foreign MemorySegment ValueLayout]
           [clojure.lang Atom]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Configuration
;; =============================================================================

(def ^:dynamic *warn-on-precision-loss*
  "When true, prints a warning when converting double to float may lose precision.
   Default: false"
  false)

(def ^:dynamic *error-on-precision-loss*
  "When true, throws an exception if any value cannot be exactly represented in float32.
   Default: false"
  false)

(def ^:private float-max 3.4028235E38)
(def ^:private float-min 1.17549435E-38)
(def ^:private float-precision-digits 7)

;; =============================================================================
;; Precision Helpers
;; =============================================================================

(defn- significant-digits-differ?
  "Check if double and its float representation differ in significant digits.
   Returns true if precision loss is significant."
  [^double d]
  (let [f (float d)
        back-to-double (double f)
        relative-error (if (zero? d)
                         (Math/abs back-to-double)
                         (Math/abs (/ (- d back-to-double) d)))]
    ;; Float32 has about 7 decimal digits of precision
    ;; Allow some tolerance for normal rounding
    (> relative-error 1e-6)))

(defn- check-precision-loss
  "Check a value for precision loss when converting to float32.
   Warns or throws based on configuration."
  [^double value]
  (when (or *warn-on-precision-loss* *error-on-precision-loss*)
    (let [abs-val (Math/abs value)
          out-of-range? (and (not (zero? value))
                             (or (> abs-val float-max)
                                 (< abs-val float-min)))
          precision-lost? (significant-digits-differ? value)]
      (when (or out-of-range? precision-lost?)
        (let [msg (str "Precision loss converting " value " to float32"
                       (when out-of-range? " (value out of float32 range)"))]
          (if *error-on-precision-loss*
            (throw (ex-info msg {:value value
                                 :out-of-range out-of-range?
                                 :precision-lost precision-lost?}))
            (println "Warning:" msg)))))))

(defn- check-matrix-precision-loss
  "Check all values in nested vectors for precision loss."
  [data]
  (when (or *warn-on-precision-loss* *error-on-precision-loss*)
    (doseq [row data
            value row]
      (check-precision-loss (double value)))))

;; =============================================================================
;; Type Detection
;; =============================================================================

(defn metal-matrix?
  "Returns true if x is a MetalMatrix (GPU-resident matrix)."
  [x]
  (instance? MetalMatrix x))

(defn accelerate-matrix?
  "Returns true if x is an AccelerateMatrix (CPU-resident matrix)."
  [x]
  (instance? AccelerateMatrix x))

(defn gpu-matrix?
  "Returns true if x is a GPU-resident matrix (currently only MetalMatrix)."
  [x]
  (metal-matrix? x))

(defn cpu-matrix?
  "Returns true if x is a CPU-resident matrix (AccelerateMatrix or nested vectors)."
  [x]
  (or (accelerate-matrix? x)
      (and (vector? x) (vector? (first x)))))

;; =============================================================================
;; Conversion to Nested Vectors
;; =============================================================================

(defn- matrix->nested-vectors
  "Convert any supported matrix type to nested vectors.
   Works with AccelerateMatrix, MetalMatrix, and plain nested vectors."
  [m]
  (cond
    (and (vector? m) (vector? (first m)))
    m

    (metal-matrix? m)
    (metal/matrix->nested-vectors m)

    (accelerate-matrix? m)
    (base/matrix->nested-vectors m)

    (instance? clojure.lang.Seqable m)
    (vec (map vec (seq m)))

    :else
    (throw (ex-info "Cannot convert to nested vectors"
                    {:type (type m)}))))

;; =============================================================================
;; To Metal (CPU -> GPU)
;; =============================================================================

(defn to-metal
  "Convert any matrix to a MetalMatrix (GPU-resident).

   Supported input types:
   - MetalMatrix      : Returns as-is (no-op)
   - AccelerateMatrix : Copies CPU memory to GPU buffer
   - Nested vectors   : Creates GPU buffer directly
   - Any Seqable      : Converts via nested vectors

   Precision note:
   Input values (double64) are converted to float32 for GPU storage.
   Use *warn-on-precision-loss* to enable warnings.

   Arguments:
     m - Matrix to convert (any supported type)

   Options (keyword arguments):
     :device - Metal device to use (default: dispatch/get-device)

   Returns: MetalMatrix instance

   Example:
     (to-metal [[1 2] [3 4]])
     (to-metal cpu-matrix :device my-device)"
  [m & {:keys [device]}]
  (cond
    ;; Already a MetalMatrix - return as-is
    (metal-matrix? m)
    m

    ;; AccelerateMatrix - convert from CPU to GPU
    (accelerate-matrix? m)
    (let [data (base/matrix->nested-vectors m)]
      (check-matrix-precision-loss data)
      (metal/->metal-matrix data :device (or device (dispatch/get-device))))

    ;; Nested vectors - create directly
    (and (vector? m) (vector? (first m)))
    (do
      (check-matrix-precision-loss m)
      (metal/->metal-matrix m :device (or device (dispatch/get-device))))

    ;; Any seqable - convert via nested vectors
    (instance? clojure.lang.Seqable m)
    (let [data (vec (map vec (seq m)))]
      (check-matrix-precision-loss data)
      (metal/->metal-matrix data :device (or device (dispatch/get-device))))

    :else
    (throw (ex-info "Cannot convert to MetalMatrix"
                    {:type (type m)}))))

;; =============================================================================
;; To CPU (GPU -> CPU)
;; =============================================================================

(defn to-cpu
  "Convert a MetalMatrix to an AccelerateMatrix (CPU-resident).

   If the MetalMatrix has a cached CPU version (from previous reads),
   returns a new AccelerateMatrix from that cached data.

   Precision note:
   MetalMatrix stores float32, AccelerateMatrix stores double64.
   No precision loss occurs going from float32 to double64.

   Arguments:
     m - MetalMatrix to convert

   Options (keyword arguments):
     :column-major? - Storage order for result (default: true, for BLAS compat)
     :arena         - Arena for memory management (default: creates shared arena)

   Returns: AccelerateMatrix instance

   Example:
     (to-cpu gpu-matrix)
     (to-cpu gpu-matrix :column-major? false)"
  [m & {:keys [column-major? arena]
        :or {column-major? true}}]
  (cond
    ;; Already an AccelerateMatrix - return as-is
    (accelerate-matrix? m)
    m

    ;; Nested vectors - create AccelerateMatrix
    (and (vector? m) (vector? (first m)))
    (base/->accelerate-matrix m :column-major? column-major? :arena arena)

    ;; MetalMatrix - read from GPU and create AccelerateMatrix
    (metal-matrix? m)
    (let [;; Use seq which triggers CPU cache via ensure-cpu-cache
          data (metal/matrix->nested-vectors m)]
      (base/->accelerate-matrix data :column-major? column-major? :arena arena))

    ;; Any seqable - convert via nested vectors
    (instance? clojure.lang.Seqable m)
    (let [data (vec (map vec (seq m)))]
      (base/->accelerate-matrix data :column-major? column-major? :arena arena))

    :else
    (throw (ex-info "Cannot convert to AccelerateMatrix"
                    {:type (type m)}))))

;; =============================================================================
;; Ensure Functions
;; =============================================================================

(defn ensure-metal
  "Ensure a matrix is on the GPU (MetalMatrix).

   If already a MetalMatrix, returns it unchanged.
   Otherwise, converts to MetalMatrix.

   This is useful when you want to ensure GPU processing but
   don't want to pay transfer costs if already on GPU.

   Arguments:
     m - Matrix to ensure is on GPU

   Options (keyword arguments):
     :device - Metal device to use if transfer is needed

   Returns: MetalMatrix instance (possibly the same as input)"
  [m & {:keys [device]}]
  (if (metal-matrix? m)
    m
    (to-metal m :device device)))

(defn ensure-cpu
  "Ensure a matrix is on the CPU (AccelerateMatrix).

   If already an AccelerateMatrix, returns it unchanged.
   If already nested vectors, converts to AccelerateMatrix.
   Otherwise, converts from GPU to CPU.

   This is useful when you want to ensure CPU processing but
   don't want to pay transfer costs if already on CPU.

   Arguments:
     m - Matrix to ensure is on CPU

   Options (keyword arguments):
     :column-major? - Storage order if conversion is needed (default: true)
     :arena         - Arena for memory management if conversion is needed

   Returns: AccelerateMatrix instance (possibly the same as input)"
  [m & {:keys [column-major? arena]
        :or {column-major? true}}]
  (if (accelerate-matrix? m)
    m
    (to-cpu m :column-major? column-major? :arena arena)))

;; =============================================================================
;; Convenience Functions
;; =============================================================================

(defn to-nested-vectors
  "Convert any supported matrix type to nested Clojure vectors.

   This is useful for interop with other libraries or for debugging.

   Arguments:
     m - Matrix to convert

   Returns: Nested vectors [[row1] [row2] ...]"
  [m]
  (matrix->nested-vectors m))

(defn copy-to-metal
  "Copy a matrix to GPU, always creating a new MetalMatrix.

   Unlike to-metal, this always creates a new GPU buffer even if
   the input is already a MetalMatrix. Use this when you need
   an independent copy on the GPU.

   Arguments:
     m - Matrix to copy

   Options (keyword arguments):
     :device - Metal device to use

   Returns: New MetalMatrix instance"
  [m & {:keys [device]}]
  (let [data (matrix->nested-vectors m)]
    (check-matrix-precision-loss data)
    (metal/->metal-matrix data :device (or device (dispatch/get-device)))))

(defn copy-to-cpu
  "Copy a matrix to CPU, always creating a new AccelerateMatrix.

   Unlike to-cpu, this always creates a new CPU allocation even if
   the input is already an AccelerateMatrix. Use this when you need
   an independent copy on the CPU.

   Arguments:
     m - Matrix to copy

   Options (keyword arguments):
     :column-major? - Storage order (default: true)
     :arena         - Arena for memory management

   Returns: New AccelerateMatrix instance"
  [m & {:keys [column-major? arena]
        :or {column-major? true}}]
  (let [data (matrix->nested-vectors m)]
    (base/->accelerate-matrix data :column-major? column-major? :arena arena)))

;; =============================================================================
;; Shape and Location Info
;; =============================================================================

(defn matrix-location
  "Return the storage location of a matrix.

   Returns:
     :gpu   - MetalMatrix (GPU-resident)
     :cpu   - AccelerateMatrix (CPU-resident)
     :host  - Nested vectors (Clojure heap)
     :unknown - Other types"
  [m]
  (cond
    (metal-matrix? m) :gpu
    (accelerate-matrix? m) :cpu
    (and (vector? m) (vector? (first m))) :host
    :else :unknown))

(defn matrix-dtype
  "Return the data type of a matrix.

   Returns:
     :float32 - MetalMatrix (single precision)
     :float64 - AccelerateMatrix (double precision)
     :unknown - Other types"
  [m]
  (cond
    (metal-matrix? m) :float32
    (accelerate-matrix? m) :float64
    :else :unknown))

(defn transfer-info
  "Get information about what a transfer would involve.

   Useful for debugging and understanding transfer costs.

   Arguments:
     src - Source matrix
     dst - Destination type (:metal, :cpu, or :vectors)

   Returns: Map with transfer details"
  [src dst]
  (let [src-loc (matrix-location src)
        src-dtype (matrix-dtype src)
        [rows cols] (cond
                      (metal-matrix? src) [(:rows src) (:cols src)]
                      (accelerate-matrix? src) [(:rows src) (:cols src)]
                      (and (vector? src) (vector? (first src)))
                      [(count src) (count (first src))]
                      :else [0 0])
        elements (* rows cols)
        needs-transfer? (not= src-loc (case dst
                                        :metal :gpu
                                        :cpu :cpu
                                        :vectors :host))
        precision-change? (and (= src-dtype :float64)
                               (= dst :metal))]
    {:source-location src-loc
     :destination dst
     :source-dtype src-dtype
     :destination-dtype (case dst
                          :metal :float32
                          :cpu :float64
                          :vectors :unknown)
     :shape [rows cols]
     :elements elements
     :needs-transfer needs-transfer?
     :precision-change precision-change?
     :bytes-to-transfer (if needs-transfer?
                          (case dst
                            :metal (* elements 4)  ; float32
                            :cpu (* elements 8)   ; float64
                            :vectors (* elements 8))
                          0)}))

;; =============================================================================
;; Mixed Operation Helpers
;; =============================================================================

(defn coerce-to-same-location
  "Coerce two matrices to the same storage location.

   Uses the following rules:
   1. If either is MetalMatrix and matrices are large enough, use GPU
   2. Otherwise use CPU

   Arguments:
     a - First matrix
     b - Second matrix

   Options (keyword arguments):
     :prefer   - :gpu or :cpu (default: auto based on size)
     :device   - Metal device if GPU is chosen

   Returns: [a' b' location] where a' and b' are on the same device"
  [a b & {:keys [prefer device]}]
  (let [a-loc (matrix-location a)
        b-loc (matrix-location b)
        [rows-a cols-a] (cond
                          (metal-matrix? a) [(:rows a) (:cols a)]
                          (accelerate-matrix? a) [(:rows a) (:cols a)]
                          :else [(count a) (count (first a))])
        elements (* rows-a cols-a)
        use-gpu? (cond
                   (= prefer :gpu) true
                   (= prefer :cpu) false
                   ;; If either is already on GPU and it's big enough, use GPU
                   (and (or (= a-loc :gpu) (= b-loc :gpu))
                        (>= elements (dispatch/get-gpu-threshold)))
                   true
                   ;; Otherwise CPU
                   :else false)]
    (if use-gpu?
      [(ensure-metal a :device device)
       (ensure-metal b :device device)
       :gpu]
      [(ensure-cpu a)
       (ensure-cpu b)
       :cpu])))

(defn with-precision-warning
  "Execute body with precision warnings enabled.

   Example:
     (with-precision-warning
       (to-metal large-double-matrix))"
  [& body]
  `(binding [*warn-on-precision-loss* true]
     ~@body))

(defmacro with-precision-error
  "Execute body with precision errors enabled.

   Any precision loss will throw an exception.

   Example:
     (with-precision-error
       (to-metal [[1.0 2.0] [3.0 4.0]]))"
  [& body]
  `(binding [*error-on-precision-loss* true]
     ~@body))
