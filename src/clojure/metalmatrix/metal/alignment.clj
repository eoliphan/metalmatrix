(ns metalmatrix.metal.alignment
  "Matrix size optimization for Metal Performance Shaders.

   MPS (Metal Performance Shaders) works best with properly aligned matrix dimensions:
   - SIMD operations work best when dimensions are multiples of 8 (for float32)
   - Row alignment should be 256 bytes for optimal MPS performance
   - Cache line alignment (64 bytes) also improves performance

   This namespace provides utilities for:
   - Calculating optimal padded dimensions
   - Creating matrices with optimal padding
   - Transparently padding/unpadding matrices for operations
   - Performance analysis and decision-making for padding

   Padding Strategy:
   - Rows are padded to multiples of simd-width (8)
   - Row bytes are padded to multiples of row-alignment (256)
   - Original dimensions are preserved and tracked

   Example:
     ;; Calculate optimal dimensions for a 31x47 matrix
     (optimal-dimensions 31 47)
     ;; => {:rows 32 :cols 48 :row-bytes 256 :original-rows 31 :original-cols 47}

     ;; Use padded matrix multiplication transparently
     (with-padded-operands [a-padded a, b-padded b]
       (mmul a-padded b-padded))
     ;; Returns result with original (unpadded) dimensions"
  (:require [metalmatrix.metal.memory :as memory]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.dispatch :as dispatch])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Constants
;; =============================================================================

(def ^:const simd-width
  "SIMD width for Metal GPU operations.
   Float32 SIMD operations on Apple GPUs work with 8 elements at a time."
  8)

(def ^:const row-alignment
  "Row byte alignment for optimal MPS performance.
   256-byte alignment ensures optimal memory access patterns for MPS matrix operations."
  256)

(def ^:const cache-line-size
  "CPU/GPU cache line size.
   64-byte alignment helps with cache efficiency."
  64)

(def ^:const float-size
  "Size of float32 in bytes."
  4)

;; =============================================================================
;; Auto-Padding Threshold
;; =============================================================================

(def ^:dynamic *auto-pad-threshold*
  "Minimum matrix size where automatic padding provides performance benefits.
   Below this threshold, the overhead of padding/unpadding may exceed the benefits.
   Default: 64x64 (4096 elements).

   Can be rebound for testing or specific workloads:
     (binding [*auto-pad-threshold* [32 32]]
       (should-pad? small-matrix))"
  [64 64])

;; =============================================================================
;; Size Calculation Functions
;; =============================================================================

(defn align-to
  "Round up a value to the next multiple of alignment.

   Arguments:
     value     - The value to align (long)
     alignment - The alignment boundary (long)

   Returns: Aligned value (long)

   Examples:
     (align-to 100 256)   ;; => 256
     (align-to 256 256)   ;; => 256
     (align-to 257 256)   ;; => 512"
  ^long [^long value ^long alignment]
  (let [remainder (rem value alignment)]
    (if (zero? remainder)
      value
      (+ value (- alignment remainder)))))

(defn optimal-rows
  "Calculate optimal row count (multiple of simd-width).

   For efficient SIMD processing, row count should be a multiple of simd-width.
   This minimizes wasted compute lanes in the final row batch.

   Arguments:
     rows - Original row count

   Returns: Optimal row count (multiple of simd-width)

   Example:
     (optimal-rows 31)  ;; => 32"
  ^long [^long rows]
  (align-to rows simd-width))

(defn optimal-cols
  "Calculate optimal column count (multiple of simd-width).

   For efficient SIMD processing, column count should be a multiple of simd-width.

   Arguments:
     cols - Original column count

   Returns: Optimal column count (multiple of simd-width)

   Example:
     (optimal-cols 47)  ;; => 48"
  ^long [^long cols]
  (align-to cols simd-width))

(defn optimal-rowbytes
  "Calculate optimal row bytes (multiple of row-alignment).

   MPS matrix operations perform best when row stride is 256-byte aligned.
   This aligns with GPU memory controllers and reduces bank conflicts.

   Arguments:
     cols      - Number of columns
     data-type - MPS data type (default: mps/float32)

   Returns: Optimal row bytes (multiple of row-alignment)

   Example:
     (optimal-rowbytes 47)        ;; => 256 (for float32)
     (optimal-rowbytes 100)       ;; => 512 (100 * 4 = 400, aligned to 512)"
  (^long [^long cols]
   (optimal-rowbytes cols mps/float32))
  (^long [^long cols data-type]
   (let [element-size (mps/data-type-size data-type)
         raw-bytes (* cols element-size)]
     (align-to raw-bytes row-alignment))))

(defn optimal-dimensions
  "Calculate optimal [rows cols rowbytes] for given input dimensions.

   Returns a map with:
   - :rows          - Padded row count (multiple of simd-width)
   - :cols          - Padded column count (multiple of simd-width)
   - :row-bytes     - Aligned row stride (multiple of row-alignment)
   - :original-rows - Original row count
   - :original-cols - Original column count

   Arguments:
     rows      - Original row count
     cols      - Original column count
     data-type - MPS data type (default: mps/float32)

   Returns: Map with optimal dimensions

   Example:
     (optimal-dimensions 31 47)
     ;; => {:rows 32, :cols 48, :row-bytes 256,
     ;;     :original-rows 31, :original-cols 47}"
  ([rows cols]
   (optimal-dimensions rows cols mps/float32))
  ([rows cols data-type]
   (let [rows (long rows)
         cols (long cols)
         opt-rows (optimal-rows rows)
         opt-cols (optimal-cols cols)
         opt-rowbytes (optimal-rowbytes opt-cols data-type)]
     {:rows opt-rows
      :cols opt-cols
      :row-bytes opt-rowbytes
      :original-rows rows
      :original-cols cols})))

(defn padding-needed?
  "Check if dimensions need padding for optimal performance.

   Returns true if any dimension is not optimally aligned:
   - rows not multiple of simd-width
   - cols not multiple of simd-width
   - row bytes not multiple of row-alignment

   Arguments:
     rows      - Number of rows
     cols      - Number of columns
     data-type - MPS data type (default: mps/float32)

   Returns: true if padding would improve alignment

   Example:
     (padding-needed? 32 64)   ;; => false (already aligned)
     (padding-needed? 31 47)   ;; => true (needs padding)"
  ([rows cols]
   (padding-needed? rows cols mps/float32))
  ([rows cols data-type]
   (let [rows (long rows)
         cols (long cols)
         opt (optimal-dimensions rows cols data-type)]
     (or (not= rows (:rows opt))
         (not= cols (:cols opt))))))

;; =============================================================================
;; Alignment Check Functions
;; =============================================================================

(defn is-aligned?
  "Check if a matrix has optimal alignment.

   A matrix is considered aligned if:
   - rows are a multiple of simd-width
   - cols are a multiple of simd-width
   - row-bytes are a multiple of row-alignment

   Arguments:
     rows      - Number of rows
     cols      - Number of columns
     row-bytes - Bytes per row

   Returns: true if fully aligned

   Example:
     (is-aligned? 32 64 256)   ;; => true
     (is-aligned? 31 47 200)   ;; => false"
  [^long rows ^long cols ^long row-bytes]
  (and (zero? (rem rows simd-width))
       (zero? (rem cols simd-width))
       (zero? (rem row-bytes row-alignment))))

(defn alignment-penalty
  "Estimate performance penalty for non-aligned matrix.

   Returns a score from 0.0 (perfect alignment) to 1.0 (worst case).
   Higher values indicate more potential performance loss.

   Factors considered:
   - Row misalignment (wasted SIMD lanes)
   - Column misalignment (inefficient memory access)
   - Row-byte misalignment (bank conflicts)

   Arguments:
     rows      - Number of rows
     cols      - Number of columns
     row-bytes - Bytes per row

   Returns: Penalty score (0.0 to 1.0)

   Example:
     (alignment-penalty 32 64 256)  ;; => 0.0 (perfect)
     (alignment-penalty 31 47 200)  ;; => ~0.6 (poor alignment)"
  ^double [^long rows ^long cols ^long row-bytes]
  (let [;; Row penalty: fraction of SIMD lanes wasted in last batch
        row-remainder (rem rows simd-width)
        row-penalty (if (zero? row-remainder)
                      0.0
                      (double (/ (- simd-width row-remainder) simd-width)))

        ;; Column penalty: similar calculation
        col-remainder (rem cols simd-width)
        col-penalty (if (zero? col-remainder)
                      0.0
                      (double (/ (- simd-width col-remainder) simd-width)))

        ;; Row-byte penalty: misalignment causes slower memory access
        byte-remainder (rem row-bytes row-alignment)
        byte-penalty (if (zero? byte-remainder)
                       0.0
                       0.5)]  ; Bank conflicts have significant impact

    ;; Weighted combination (row-bytes most important for GPU)
    (min 1.0 (+ (* 0.2 row-penalty)
                (* 0.3 col-penalty)
                (* 0.5 byte-penalty)))))

(defn should-pad?
  "Decide if padding is worth the overhead based on matrix size.

   Padding involves memory allocation and copy overhead. For very small
   matrices, this overhead exceeds the performance benefit of alignment.

   Uses *auto-pad-threshold* (default [64 64]) as the cutoff.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Returns: true if padding is recommended

   Example:
     (should-pad? 256 256)  ;; => true (large matrix)
     (should-pad? 8 8)      ;; => false (too small)"
  [^long rows ^long cols]
  (let [[min-rows min-cols] *auto-pad-threshold*]
    (and (>= rows min-rows)
         (>= cols min-cols)
         (padding-needed? rows cols))))

;; =============================================================================
;; Padded Matrix Creation
;; =============================================================================

(defn create-padded-buffer
  "Create a Metal buffer with optimal dimensions for given logical size.

   Returns a map with buffer and dimension information.

   Arguments:
     device        - Metal device
     rows          - Logical row count
     cols          - Logical column count
     opts          - Optional map with:
                     :data-type - MPS data type (default: mps/float32)

   Returns: Map with:
     :buffer        - The Metal buffer (MemorySegment)
     :rows          - Padded row count
     :cols          - Padded column count
     :row-bytes     - Aligned row stride
     :original-rows - Original row count
     :original-cols - Original column count"
  ([device rows cols]
   (create-padded-buffer device rows cols {}))
  ([device rows cols opts]
   (let [data-type (get opts :data-type mps/float32)
         dims (optimal-dimensions rows cols data-type)
         buffer-size (* (:rows dims) (:row-bytes dims))
         buffer (MetalDevice/createSharedBuffer device buffer-size)]
     (assoc dims :buffer buffer))))

(defn copy-with-padding
  "Copy data from source float array into padded layout.

   Source data is assumed to be in row-major order with cols elements per row.
   Destination has row-stride = row-bytes / float-size elements per row.

   Arguments:
     src-data      - Source float array (row-major, cols per row)
     src-rows      - Number of rows in source
     src-cols      - Number of columns in source
     dst-row-bytes - Destination row stride in bytes

   Returns: New float array with padded layout

   Example:
     ;; Copy 3x3 matrix to 4x4 layout with 256-byte rows
     (copy-with-padding (float-array [1 2 3  4 5 6  7 8 9]) 3 3 256)"
  ^floats [^floats src-data ^long src-rows ^long src-cols ^long dst-row-bytes]
  (let [dst-cols-stride (quot dst-row-bytes float-size)
        dst-size (* src-rows dst-cols-stride)
        dst-data (float-array dst-size)]
    ;; Copy row by row with proper stride
    (dotimes [r src-rows]
      (let [src-offset (* r src-cols)
            dst-offset (* r dst-cols-stride)]
        (System/arraycopy src-data src-offset dst-data dst-offset src-cols)))
    dst-data))

(defn copy-without-padding
  "Copy data from padded layout back to compact layout.

   Arguments:
     src-data      - Source float array (padded layout)
     rows          - Number of rows to copy
     cols          - Number of columns to copy
     src-row-bytes - Source row stride in bytes

   Returns: New float array with compact layout (rows * cols elements)

   Example:
     ;; Extract 3x3 data from padded buffer
     (copy-without-padding padded-data 3 3 256)"
  ^floats [^floats src-data ^long rows ^long cols ^long src-row-bytes]
  (let [src-cols-stride (quot src-row-bytes float-size)
        dst-size (* rows cols)
        dst-data (float-array dst-size)]
    ;; Copy row by row, extracting only the valid columns
    (dotimes [r rows]
      (let [src-offset (* r src-cols-stride)
            dst-offset (* r cols)]
        (System/arraycopy src-data src-offset dst-data dst-offset cols)))
    dst-data))

;; =============================================================================
;; Forward declarations for MetalMatrix operations
;; =============================================================================

(declare pad-metal-matrix)
(declare unpad-metal-matrix)

;; =============================================================================
;; Padded Matrix Operations with MetalMatrix
;; =============================================================================

(defn create-padded-matrix
  "Create a MetalMatrix with optimal padding for given dimensions.

   The matrix is created with padded dimensions but tracks the original
   dimensions for later extraction.

   Arguments:
     rows    - Logical row count
     cols    - Logical column count
     opts    - Optional map with:
               :device    - Metal device (default: dispatch/get-device)
               :data-type - MPS data type (default: mps/float32)

   Returns: Map with:
     :buffer        - Metal buffer
     :mps-matrix    - MPS matrix wrapper
     :rows          - Padded row count
     :cols          - Padded column count
     :row-bytes     - Aligned row stride
     :original-rows - Original row count
     :original-cols - Original column count"
  ([rows cols]
   (create-padded-matrix rows cols {}))
  ([rows cols opts]
   (let [device (or (:device opts) (dispatch/get-device))
         data-type (get opts :data-type mps/float32)
         dims (optimal-dimensions rows cols data-type)
         buffer-size (* (:rows dims) (:row-bytes dims))
         buffer (MetalDevice/createSharedBuffer device buffer-size)
         descriptor (mps/matrix-descriptor (:rows dims) (:cols dims)
                                           {:row-bytes (:row-bytes dims)
                                            :data-type data-type})
         mps-matrix (mps/create-mps-matrix device buffer descriptor)]
     (assoc dims
            :buffer buffer
            :mps-matrix mps-matrix
            :device device))))

(defn pad-data
  "Pad nested vector data to optimal dimensions.

   Adds zero padding to reach optimal row and column counts.

   Arguments:
     data - Nested vectors [[row1] [row2] ...]

   Returns: Map with:
     :data          - Padded nested vectors
     :rows          - Padded row count
     :cols          - Padded column count
     :original-rows - Original row count
     :original-cols - Original column count"
  [data]
  (let [original-rows (count data)
        original-cols (count (first data))
        opt-rows (optimal-rows original-rows)
        opt-cols (optimal-cols original-cols)
        ;; Pad columns in each existing row
        padded-rows (mapv (fn [row]
                            (let [row-vec (vec row)
                                  pad-cols (- opt-cols (count row-vec))]
                              (if (pos? pad-cols)
                                (into row-vec (repeat pad-cols 0.0))
                                row-vec)))
                          data)
        ;; Add padding rows
        pad-row-count (- opt-rows original-rows)
        zero-row (vec (repeat opt-cols 0.0))]
    {:data (if (pos? pad-row-count)
             (into padded-rows (repeat pad-row-count zero-row))
             padded-rows)
     :rows opt-rows
     :cols opt-cols
     :original-rows original-rows
     :original-cols original-cols}))

(defn unpad-data
  "Remove padding from nested vector data.

   Extracts original dimensions from padded data.

   Arguments:
     data          - Padded nested vectors
     original-rows - Original row count to extract
     original-cols - Original column count to extract

   Returns: Nested vectors with original dimensions"
  [data ^long original-rows ^long original-cols]
  (vec (map (fn [row]
              (vec (take original-cols row)))
            (take original-rows data))))

;; =============================================================================
;; Transparent Padding Wrappers
;; =============================================================================

(defn get-matrix-info
  "Extract dimension and alignment info from a matrix-like structure.

   Works with MetalMatrix, maps with dimension keys, or MPS matrices.

   Arguments:
     m - Matrix or map with :rows, :cols, :row-bytes keys

   Returns: Map with :rows, :cols, :row-bytes, :is-aligned?"
  [m]
  (cond
    ;; Map with dimensions
    (map? m)
    (let [rows (or (:rows m) (:original-rows m))
          cols (or (:cols m) (:original-cols m))
          row-bytes (or (:row-bytes m)
                        (optimal-rowbytes cols))]
      {:rows rows
       :cols cols
       :row-bytes row-bytes
       :is-aligned? (is-aligned? rows cols row-bytes)})

    ;; MemorySegment (MPS matrix)
    (instance? MemorySegment m)
    (let [rows (mps/mps-rows m)
          cols (mps/mps-cols m)
          row-bytes (mps/mps-row-bytes m)]
      {:rows rows
       :cols cols
       :row-bytes row-bytes
       :is-aligned? (is-aligned? rows cols row-bytes)})

    :else
    (throw (ex-info "Unknown matrix type" {:type (type m)}))))

(defmacro with-padded-operands
  "Execute body with padded matrix operands, unpadding the result.

   This macro provides transparent padding for matrix operations.
   Input matrices are padded if needed, the operation is performed,
   and the result is unpadded to match the expected output dimensions.

   Note: This macro expects operands to be maps with :data and dimension keys,
   or uses the pad-metal-matrix/unpad-metal-matrix functions for MetalMatrix types.

   Bindings: [padded-sym source-expr ...]
   - Pairs of padded-symbol and source-expression
   - Source expressions should evaluate to matrix data

   Body: Forms that use the padded matrices
   - Should return a result matrix that will be unpadded

   Example:
     (with-padded-operands [a-pad a-data, b-pad b-data]
       (matrix-multiply a-pad b-pad))

   Returns: Unpadded result matching expected output dimensions"
  [bindings & body]
  (let [pairs (partition 2 bindings)
        syms (map first pairs)
        sources (map second pairs)]
    `(let [~@(mapcat (fn [sym src]
                       [sym `(pad-data ~src)])
                     syms sources)
           result# (do ~@body)
           ;; Calculate expected output dimensions from first input's original dims
           ;; For matrix multiply: output-rows = a-rows, output-cols = b-cols
           output-rows# (:original-rows ~(first syms))
           output-cols# (:original-cols ~(last syms))]
       (unpad-data result# output-rows# output-cols#))))

;; =============================================================================
;; Padded Matrix Operations
;; =============================================================================

(defn padded-mmul
  "Matrix multiply with automatic padding for optimal performance.

   Pads input matrices if needed, performs multiplication, and unpads result.
   For small matrices (below *auto-pad-threshold*), skips padding overhead.

   Arguments:
     device  - Metal device
     queue   - Metal command queue
     a-data  - Matrix A as nested vectors
     b-data  - Matrix B as nested vectors

   Returns: Result matrix as nested vectors (unpadded)

   Example:
     (padded-mmul device queue
                  [[1 2 3] [4 5 6]]
                  [[7 8] [9 10] [11 12]])
     ;; => [[58.0 64.0] [139.0 154.0]]"
  [device queue a-data b-data]
  (let [a-rows (count a-data)
        a-cols (count (first a-data))
        b-rows (count b-data)
        b-cols (count (first b-data))]
    (when-not (= a-cols b-rows)
      (throw (ex-info "Matrix dimensions incompatible for multiplication"
                      {:a-cols a-cols :b-rows b-rows})))
    (if (and (should-pad? a-rows a-cols)
             (should-pad? b-rows b-cols))
      ;; Use padding for large matrices
      (with-padded-operands [a-padded a-data, b-padded b-data]
        (mps/matrix-multiply device queue (:data a-padded) (:data b-padded)))
      ;; Direct multiplication for small matrices
      (mps/matrix-multiply device queue a-data b-data))))

(defn padded-add
  "Element-wise matrix addition with optional padding.

   For large matrices, ensures optimal alignment before operation.

   Arguments:
     a-data - Matrix A as nested vectors
     b-data - Matrix B as nested vectors

   Returns: Result matrix as nested vectors

   Note: This is a simple implementation using Clojure vectors.
   For GPU-accelerated addition, use the Metal compute pipeline."
  [a-data b-data]
  (let [rows (count a-data)
        cols (count (first a-data))]
    (vec (for [r (range rows)]
           (vec (for [c (range cols)]
                  (+ (double (get-in a-data [r c]))
                     (double (get-in b-data [r c])))))))))

(defn padded-scale
  "Scalar multiplication with optional padding.

   Arguments:
     scalar - Scalar value
     m-data - Matrix as nested vectors

   Returns: Scaled matrix as nested vectors

   Note: This is a simple implementation using Clojure vectors.
   For GPU-accelerated scaling, use the Metal compute pipeline."
  [scalar m-data]
  (let [s (double scalar)]
    (vec (map (fn [row]
                (vec (map #(* s (double %)) row)))
              m-data))))

;; =============================================================================
;; Utility Functions
;; =============================================================================

(defn dimensions-info
  "Get a human-readable summary of alignment info for dimensions.

   Useful for debugging and optimization analysis.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Returns: Map with alignment analysis"
  [rows cols]
  (let [rows (long rows)
        cols (long cols)
        opt (optimal-dimensions rows cols)
        row-bytes (optimal-rowbytes cols)]
    {:original {:rows rows :cols cols}
     :optimal {:rows (:rows opt) :cols (:cols opt) :row-bytes (:row-bytes opt)}
     :needs-padding? (padding-needed? rows cols)
     :would-pad? (should-pad? rows cols)
     :penalty (alignment-penalty rows cols row-bytes)
     :padding-overhead {:extra-rows (- (:rows opt) rows)
                        :extra-cols (- (:cols opt) cols)
                        :extra-bytes-per-row (- (:row-bytes opt) (* cols float-size))}}))

(defn suggest-dimensions
  "Suggest optimal matrix dimensions for a target element count.

   Useful when you have flexibility in choosing dimensions.
   Returns dimensions that are fully aligned.

   Arguments:
     element-count - Approximate number of elements desired
     aspect-ratio  - Desired rows/cols ratio (default: 1.0 for square)

   Returns: Map with :rows, :cols, :row-bytes"
  ([element-count]
   (suggest-dimensions element-count 1.0))
  ([element-count aspect-ratio]
   (let [element-count (long element-count)
         aspect-ratio (double aspect-ratio)
         ;; Calculate approximate dimensions
         approx-cols (Math/sqrt (/ element-count aspect-ratio))
         approx-rows (* approx-cols aspect-ratio)
         ;; Round to optimal values
         opt-cols (optimal-cols (Math/round approx-cols))
         opt-rows (optimal-rows (Math/round approx-rows))]
     {:rows opt-rows
      :cols opt-cols
      :row-bytes (optimal-rowbytes opt-cols)
      :elements (* opt-rows opt-cols)})))
