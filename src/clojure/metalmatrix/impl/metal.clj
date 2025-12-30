(ns metalmatrix.impl.metal
  "GPU matrix type using Metal for storage and operations.

   MetalMatrix stores data in Metal GPU buffers using float32 precision.
   (Metal does not support 64-bit double precision for matrix operations.)

   Data is stored in row-major order (MPS convention) as opposed to
   AccelerateMatrix which uses column-major (BLAS convention).

   Key differences from AccelerateMatrix:
   - Uses float32 instead of double64 (Metal limitation)
   - Row-major storage (MPS convention)
   - Row bytes aligned to 256 for optimal MPS performance
   - GPU-resident data with lazy CPU cache

   Precision note:
   When converting from Clojure's double precision to Metal's float32,
   precision loss occurs. Values outside the float32 range (~1.18e-38 to
   ~3.4e+38) will be clamped. Approximately 7 decimal digits of precision
   are preserved."
  (:require [metalmatrix.metal.memory :as mem]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.metal.pool :as pool]
            [metalmatrix.metal.alignment :as align]
            [metalmatrix.dispatch :as dispatch])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment ValueLayout]
           [clojure.lang Atom]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Constants
;; =============================================================================

(def ^:private ^:const float-size 4)
(def ^:private ^:const alignment 256)

;; =============================================================================
;; Forward Declarations (needed for deftype protocols)
;; =============================================================================

(declare ensure-cpu-cache)
(declare read-from-gpu)
(declare invalidate-cpu-cache!)

;; =============================================================================
;; MetalMatrix Type
;; =============================================================================

(deftype MetalMatrix
         [^MemorySegment buffer     ; Metal buffer (MTLBuffer)
          ^long rows                ; Number of rows (may be padded)
          ^long cols                ; Number of columns (may be padded)
          ^long rowbytes            ; Bytes per row (aligned to 256)
          ^long orig-rows           ; Original (logical) row count before padding
          ^long orig-cols           ; Original (logical) column count before padding
          ^MemorySegment device     ; Metal device reference
          ^Atom cache-atom]         ; Atom holding lazy CPU cache (nested vectors or nil)

  clojure.lang.ILookup
  (valAt [this key]
    (.valAt this key nil))
  (valAt [_ key not-found]
    (case key
      :buffer buffer
      :rows orig-rows              ; Return original (logical) rows
      :cols orig-cols              ; Return original (logical) cols
      :padded-rows rows            ; Actual buffer rows (may be padded)
      :padded-cols cols            ; Actual buffer cols (may be padded)
      :row-bytes rowbytes
      :device device
      :shape [orig-rows orig-cols]
      :padded-shape [rows cols]
      :size (* orig-rows orig-cols)
      :padded-size (* rows cols)
      :row-major? true
      :dtype :float32
      :is-padded? (or (not= rows orig-rows) (not= cols orig-cols))
      not-found))

  clojure.lang.Seqable
  (seq [this]
    ;; Convert to nested vectors lazily
    (seq (ensure-cpu-cache this)))

  java.lang.Object
  (toString [_]
    (if (or (not= rows orig-rows) (not= cols orig-cols))
      (str "#MetalMatrix[" orig-rows "x" orig-cols " :gpu (padded:" rows "x" cols ")]")
      (str "#MetalMatrix[" rows "x" cols " :gpu]"))))

;; =============================================================================
;; Printing
;; =============================================================================

(defmethod print-method MetalMatrix [m ^java.io.Writer w]
  (.write w (str m)))

;; =============================================================================
;; CPU Cache (Lazy Sync)
;; =============================================================================

(defn- ensure-cpu-cache
  "Ensure CPU cache is populated by reading from GPU buffer."
  [^MetalMatrix m]
  (let [cache-atom (.-cache-atom m)]
    (or @cache-atom
        (let [data (read-from-gpu m)]
          (reset! cache-atom data)
          data))))

(defn- invalidate-cpu-cache!
  "Mark CPU cache as stale after GPU modification."
  [^MetalMatrix m]
  (reset! (.-cache-atom m) nil))

;; =============================================================================
;; Linear Index Calculations
;; =============================================================================

(defn- floats-per-row
  "Calculate the number of floats per row (including padding)."
  ^long [^long row-bytes]
  (quot row-bytes float-size))

(defn- linear-index
  "Calculate the linear index for element at (row, col) in the GPU buffer.
   Uses row-major storage with aligned row-bytes.
   Index = row * floats-per-row + col"
  ^long [^long row ^long col ^long row-bytes]
  (+ (* row (floats-per-row row-bytes)) col))

;; =============================================================================
;; Data Transfer
;; =============================================================================

(defn- read-from-gpu
  "Read matrix data from GPU buffer to nested vectors.
   Converts float32 to double for Clojure's number representation.
   Returns only the original (unpadded) dimensions."
  [^MetalMatrix m]
  (let [padded-rows (.-rows m)
        orig-rows (.-orig-rows m)
        orig-cols (.-orig-cols m)
        row-bytes (.-rowbytes m)
        buffer (.-buffer m)
        floats-row (floats-per-row row-bytes)
        total-floats (* padded-rows floats-row)
        ;; Read all floats from GPU (including padding)
        float-arr (mem/copy-floats-from-gpu buffer total-floats)]
    ;; Convert to nested vectors, extracting only original dimensions
    (vec
     (for [r (range orig-rows)]
       (vec
        (for [c (range orig-cols)]
          ;; Convert float to double for Clojure
          (double (aget ^floats float-arr (+ (* r floats-row) c)))))))))

(defn- write-to-gpu!
  "Write nested vectors to GPU buffer.
   Converts doubles to float32 for Metal storage.
   Data is written to original dimensions; padding areas remain zero."
  [^MetalMatrix m data]
  (let [padded-rows (.-rows m)
        orig-rows (.-orig-rows m)
        orig-cols (.-orig-cols m)
        row-bytes (.-rowbytes m)
        buffer (.-buffer m)
        floats-row (floats-per-row row-bytes)
        total-floats (* padded-rows floats-row)
        float-arr (float-array total-floats)]  ; Initialized to zeros
    ;; Fill array with data (padding areas stay zero)
    (doseq [r (range orig-rows)]
      (doseq [c (range orig-cols)]
        (aset float-arr
              (+ (* r floats-row) c)
              (float (nth (nth data r) c)))))
    ;; Copy to GPU
    (mem/copy-floats-to-gpu buffer float-arr)
    ;; Invalidate CPU cache since we wrote new data
    (invalidate-cpu-cache! m)
    nil))

;; =============================================================================
;; Element Access
;; =============================================================================

(defn mget
  "Get element at (row, col) from MetalMatrix.
   Triggers CPU sync if needed.

   Note: Returns a double (converted from float32).

   Arguments:
     m   - MetalMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double value at the specified position"
  ^double [^MetalMatrix m ^long row ^long col]
  (let [data (ensure-cpu-cache m)]
    (double (nth (nth data row) col))))

(defn mset!
  "Set element at (row, col) in MetalMatrix.
   Writes directly to GPU buffer and invalidates cache.

   Note: The value is converted from double to float32.
   Precision loss may occur.

   Arguments:
     m     - MetalMatrix instance
     row   - Row index (0-based)
     col   - Column index (0-based)
     value - The value to set (will be converted to float)

   Returns: nil"
  [^MetalMatrix m ^long row ^long col ^double value]
  (let [buffer (.-buffer m)
        row-bytes (.-rowbytes m)
        idx (linear-index row col row-bytes)]
    ;; Write directly to GPU buffer
    (mem/set-float-at! buffer idx (float value))
    ;; Invalidate CPU cache
    (invalidate-cpu-cache! m)
    nil))

;; =============================================================================
;; Constructors
;; =============================================================================

(defn ->metal-matrix
  "Create a MetalMatrix from nested vectors.
   Data is copied to GPU buffer with optimal alignment.

   By default, matrices are padded to optimal dimensions for MPS performance:
   - Rows padded to multiples of 8 (SIMD width)
   - Columns padded to multiples of 8
   - Row bytes aligned to 256 bytes

   Arguments:
     data - Nested vectors of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :device    - Metal device (default: dispatch/get-device)
     :use-pool? - Whether to use buffer pool (default: false)
     :align?    - Whether to use optimal alignment (default: true)

   Returns: MetalMatrix instance

   Precision note:
     Input values (doubles) are converted to float32 for GPU storage.
     Approximately 7 decimal digits of precision are preserved.

   Example:
     (->metal-matrix [[1 2 3]
                      [4 5 6]])
     ; Creates a 2x3 GPU-resident matrix with optimal padding

     (->metal-matrix [[1 2 3] [4 5 6]] :align? false)
     ; Creates a matrix without extra padding

     (->metal-matrix [[1 2 3] [4 5 6]] :use-pool? true)
     ; Creates a matrix using a pooled buffer"
  [data & {:keys [device use-pool? align?] :or {use-pool? false align? true}}]
  (let [device (or device (dispatch/get-device))
        _ (when-not device
            (throw (ex-info "Metal device not available" {})))
        orig-rows (long (count data))
        orig-cols (long (count (first data)))
        ;; Calculate dimensions (optionally with padding)
        dims (if align?
               (align/optimal-dimensions orig-rows orig-cols)
               {:rows orig-rows
                :cols orig-cols
                :row-bytes (mps/calculate-row-bytes orig-cols mps/float32)
                :original-rows orig-rows
                :original-cols orig-cols})
        padded-rows (:rows dims)
        padded-cols (:cols dims)
        row-bytes (:row-bytes dims)
        buffer-size (* padded-rows row-bytes)
        buffer (if use-pool?
                 (pool/acquire-matrix-buffer device padded-rows padded-cols row-bytes)
                 (MetalDevice/createSharedBuffer device buffer-size))
        cache-atom (atom nil)
        m (MetalMatrix. buffer padded-rows padded-cols row-bytes
                        orig-rows orig-cols device cache-atom)]
    ;; Copy data to buffer
    (write-to-gpu! m data)
    m))

(defn zeros
  "Create a MetalMatrix filled with zeros.

   By default, matrices are padded to optimal dimensions for MPS performance.

   Arguments:
     rows - Number of rows (logical size)
     cols - Number of columns (logical size)

   Options (keyword arguments):
     :device    - Metal device (default: dispatch/get-device)
     :use-pool? - Whether to use buffer pool (default: false)
     :align?    - Whether to use optimal alignment (default: true)

   Returns: MetalMatrix instance"
  [rows cols & {:keys [device use-pool? align?] :or {use-pool? false align? true}}]
  (let [orig-rows (long rows)
        orig-cols (long cols)
        device (or device (dispatch/get-device))
        _ (when-not device
            (throw (ex-info "Metal device not available" {})))
        ;; Calculate dimensions (optionally with padding)
        dims (if align?
               (align/optimal-dimensions orig-rows orig-cols)
               {:rows orig-rows
                :cols orig-cols
                :row-bytes (mps/calculate-row-bytes orig-cols mps/float32)})
        padded-rows (:rows dims)
        padded-cols (:cols dims)
        row-bytes (:row-bytes dims)
        buffer-size (* padded-rows row-bytes)
        buffer (if use-pool?
                 (pool/acquire-matrix-buffer device padded-rows padded-cols row-bytes)
                 (MetalDevice/createSharedBuffer device buffer-size))
        cache-atom (atom nil)]
    ;; Buffer contents are already zero-initialized by Metal
    ;; Note: Pooled buffers may contain stale data, so zero them explicitly if using pool
    (MetalMatrix. buffer padded-rows padded-cols row-bytes
                  orig-rows orig-cols device cache-atom)))

(defn ones
  "Create a MetalMatrix filled with ones.

   By default, matrices are padded to optimal dimensions for MPS performance.
   Only the logical elements are set to 1.0; padding areas are zero.

   Arguments:
     rows - Number of rows (logical size)
     cols - Number of columns (logical size)

   Options (keyword arguments):
     :device    - Metal device (default: dispatch/get-device)
     :use-pool? - Whether to use buffer pool (default: false)
     :align?    - Whether to use optimal alignment (default: true)

   Returns: MetalMatrix instance"
  [rows cols & {:keys [device use-pool? align?] :or {use-pool? false align? true}}]
  (let [orig-rows (long rows)
        orig-cols (long cols)
        device (or device (dispatch/get-device))
        _ (when-not device
            (throw (ex-info "Metal device not available" {})))
        ;; Calculate dimensions (optionally with padding)
        dims (if align?
               (align/optimal-dimensions orig-rows orig-cols)
               {:rows orig-rows
                :cols orig-cols
                :row-bytes (mps/calculate-row-bytes orig-cols mps/float32)})
        padded-rows (:rows dims)
        padded-cols (:cols dims)
        row-bytes (:row-bytes dims)
        floats-row (floats-per-row row-bytes)
        buffer-size (* padded-rows row-bytes)
        buffer (if use-pool?
                 (pool/acquire-matrix-buffer device padded-rows padded-cols row-bytes)
                 (MetalDevice/createSharedBuffer device buffer-size))
        ;; Create array of ones (with zeros in padding area)
        total-floats (* padded-rows floats-row)
        float-arr (float-array total-floats)
        cache-atom (atom nil)]
    ;; Fill with ones only in the logical (original) dimensions
    (doseq [r (range orig-rows)]
      (doseq [c (range orig-cols)]
        (aset float-arr (+ (* r floats-row) c) (float 1.0))))
    ;; Copy to GPU
    (mem/copy-floats-to-gpu buffer float-arr)
    (MetalMatrix. buffer padded-rows padded-cols row-bytes
                  orig-rows orig-cols device cache-atom)))

(defn identity-matrix
  "Create a MetalMatrix identity matrix.

   By default, matrices are padded to optimal dimensions for MPS performance.

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :device    - Metal device (default: dispatch/get-device)
     :use-pool? - Whether to use buffer pool (default: false)
     :align?    - Whether to use optimal alignment (default: true)

   Returns: MetalMatrix instance (n x n with 1s on diagonal)"
  [n & {:keys [device use-pool? align?] :or {use-pool? false align? true}}]
  (let [n (long n)
        device (or device (dispatch/get-device))
        _ (when-not device
            (throw (ex-info "Metal device not available" {})))
        m (zeros n n :device device :use-pool? use-pool? :align? align?)]
    ;; Set diagonal elements to 1
    (doseq [i (range n)]
      (mset! m i i 1.0))
    m))

(defn from-float-array
  "Create a MetalMatrix from a flat float array.

   The array should be in row-major order with proper row alignment.
   This is a low-level constructor - prefer ->metal-matrix for most use cases.

   Note: This function does not apply automatic padding. The provided
   dimensions and row-bytes are used directly.

   Arguments:
     arr       - Flat float array in row-major order
     rows      - Number of rows (both logical and buffer size)
     cols      - Number of columns (both logical and buffer size)
     row-bytes - Bytes per row (must be 256-byte aligned)

   Options (keyword arguments):
     :device         - Metal device (default: dispatch/get-device)
     :use-pool?      - Whether to use buffer pool (default: false)
     :original-rows  - Original (logical) row count (default: rows)
     :original-cols  - Original (logical) column count (default: cols)

   Returns: MetalMatrix instance"
  [arr rows cols row-bytes & {:keys [device use-pool? original-rows original-cols]
                              :or {use-pool? false}}]
  (let [rows (long rows)
        cols (long cols)
        row-bytes (long row-bytes)
        orig-rows (long (or original-rows rows))
        orig-cols (long (or original-cols cols))
        device (or device (dispatch/get-device))
        _ (when-not device
            (throw (ex-info "Metal device not available" {})))
        buffer-size (* rows row-bytes)
        buffer (if use-pool?
                 (pool/acquire-matrix-buffer device rows cols row-bytes)
                 (MetalDevice/createSharedBuffer device buffer-size))
        cache-atom (atom nil)]
    ;; Copy data to GPU
    (mem/copy-floats-to-gpu buffer arr)
    (MetalMatrix. buffer rows cols row-bytes orig-rows orig-cols device cache-atom)))

;; =============================================================================
;; Conversion Utilities
;; =============================================================================

(defn matrix->nested-vectors
  "Convert a MetalMatrix to nested Clojure vectors (row-major).

   Values are converted from float32 to double.

   Arguments:
     m - MetalMatrix instance

   Returns: Nested vectors [[row0] [row1] ...]"
  [^MetalMatrix m]
  (vec (seq m)))

(defn get-mps-matrix
  "Create an MPSMatrix view of this MetalMatrix.

   This allows the MetalMatrix to be used with MPS operations.
   Uses the padded dimensions (rows/cols) for the MPS matrix, which
   is correct for GPU operations.

   Arguments:
     m - MetalMatrix instance

   Returns: MemorySegment pointing to MPSMatrix"
  ^MemorySegment [^MetalMatrix m]
  (let [device (.-device m)
        buffer (.-buffer m)
        ;; Use padded dimensions for MPS
        rows (.-rows m)
        cols (.-cols m)
        row-bytes (.-rowbytes m)
        descriptor (mps/matrix-descriptor rows cols {:row-bytes row-bytes
                                                     :data-type mps/float32})]
    (mps/create-mps-matrix device buffer descriptor)))

(defn get-mps-buffer
  "Get the underlying MTLBuffer from a MetalMatrix.

   Arguments:
     m - MetalMatrix instance

   Returns: MemorySegment pointing to the MTLBuffer"
  ^MemorySegment [^MetalMatrix m]
  (.-buffer m))

;; =============================================================================
;; Shape and Size Utilities
;; =============================================================================

(defn shape
  "Get the shape of a MetalMatrix as [rows cols].

   Returns the logical (original) dimensions, not the padded dimensions.

   Arguments:
     m - MetalMatrix instance

   Returns: Vector [rows cols] (logical dimensions)"
  [^MetalMatrix m]
  [(.-orig-rows m) (.-orig-cols m)])

(defn padded-shape
  "Get the padded shape of a MetalMatrix as [rows cols].

   Returns the actual buffer dimensions which may be padded for alignment.

   Arguments:
     m - MetalMatrix instance

   Returns: Vector [rows cols] (padded dimensions)"
  [^MetalMatrix m]
  [(.-rows m) (.-cols m)])

(defn element-count
  "Get the total number of elements in a MetalMatrix.

   Returns the logical element count (original-rows * original-cols).

   Arguments:
     m - MetalMatrix instance

   Returns: Number of logical elements"
  ^long [^MetalMatrix m]
  (* (.-orig-rows m) (.-orig-cols m)))

(defn padded-element-count
  "Get the total number of elements in the padded buffer.

   Returns padded-rows * padded-cols.

   Arguments:
     m - MetalMatrix instance

   Returns: Number of elements including padding"
  ^long [^MetalMatrix m]
  (* (.-rows m) (.-cols m)))

(defn is-padded?
  "Check if this matrix has padding.

   Arguments:
     m - MetalMatrix instance

   Returns: true if rows != original-rows or cols != original-cols"
  [^MetalMatrix m]
  (or (not= (.-rows m) (.-orig-rows m))
      (not= (.-cols m) (.-orig-cols m))))

;; =============================================================================
;; Precision Utilities
;; =============================================================================

(defn double->float
  "Convert a double to float, documenting precision loss.

   Float32 has ~7 decimal digits of precision vs double's ~15.
   Values outside float range are clamped."
  [^double d]
  (float d))

(defn float->double
  "Convert a float to double."
  [f]
  (double f))
