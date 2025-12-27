(ns metalmatrix.impl.float
  "Single-precision float implementation types for Metal Matrix.

   This namespace contains the AccelerateFloatMatrix deftype which wraps native
   memory segments containing matrix data. The matrix data is stored in
   column-major order (Fortran-style) as float arrays in off-heap memory
   managed by the FFM Arena API.

   Column-major storage is required for BLAS compatibility, where elements
   are stored column-by-column:
     [[a b c]     stored as: [a d g b e h c f i]
      [d e f]     (columns laid out consecutively)
      [g h i]]

   The stride (leading dimension) is typically equal to the number of rows,
   but may be larger when working with submatrices or aligned memory.

   This is the single-precision (float32) counterpart to AccelerateMatrix
   which uses double-precision (float64). Single-precision offers half the
   memory usage and potentially better performance for applications that
   don't require double precision."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign Arena MemorySegment ValueLayout ValueLayout$OfFloat)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Memory Layout Constants
;; =============================================================================

(def ^:private ^ValueLayout$OfFloat float-layout
  "The memory layout for a 32-bit float value."
  ValueLayout/JAVA_FLOAT)

(def ^:private float-size
  "Size in bytes of a float value (4 bytes)."
  (.byteSize float-layout))

;; =============================================================================
;; AccelerateFloatMatrix Type
;; =============================================================================

(deftype AccelerateFloatMatrix
         [^MemorySegment data    ; Native memory containing the matrix data
          ^long rows             ; Number of rows
          ^long cols             ; Number of columns
          ^long stride           ; Leading dimension (typically = rows for column-major)
          ^Arena arena           ; Arena managing the memory lifecycle
          ^boolean column-major?]; Storage order flag (true for BLAS compatibility)

  clojure.lang.ILookup
  (valAt [this key]
    (.valAt this key nil))
  (valAt [_ key not-found]
    (case key
      :data data
      :rows rows
      :cols cols
      :stride stride
      :arena arena
      :column-major? column-major?
      :shape [rows cols]
      :size (* rows cols)
      not-found))

  clojure.lang.Seqable
  (seq [_]
    ;; Return data as a lazy sequence of row vectors (regardless of storage order)
    ;; For column-major storage: element at (i,j) is at index (j * stride + i)
    (when (and (pos? rows) (pos? cols))
      (for [i (range rows)]
        (vec (for [j (range cols)]
               (if column-major?
                 (.getAtIndex data float-layout (long (+ (* j stride) i)))
                 (.getAtIndex data float-layout (long (+ (* i stride) j)))))))))

  java.lang.AutoCloseable
  (close [_]
    ;; Close the arena to release native memory
    ;; Note: global arenas cannot be closed (throws UnsupportedOperationException)
    ;; but shared and confined arenas can be
    (when arena
      (try
        (.close arena)
        (catch UnsupportedOperationException _
          ;; Global arena - cannot be closed, silently ignore
          nil)))))

;; =============================================================================
;; Printing Support
;; =============================================================================

(defmethod print-method AccelerateFloatMatrix
  [^AccelerateFloatMatrix m ^java.io.Writer w]
  (.write w (str "#AccelerateFloatMatrix["
                 (:rows m) "x" (:cols m)
                 (when (:column-major? m) " :column-major")
                 "]")))

;; =============================================================================
;; Index Calculations
;; =============================================================================

(defn- linear-index
  "Calculate the linear index for element at (row, col) in the storage array.
   For column-major: index = col * stride + row
   For row-major:    index = row * stride + col"
  ^long [^long row ^long col ^long stride column-major?]
  (if column-major?
    (+ (* col stride) row)
    (+ (* row stride) col)))

;; =============================================================================
;; Element Access
;; =============================================================================

(defn mget
  "Get the element at position (row, col) from the matrix.
   Both row and col are zero-indexed.

   Arguments:
     m   - AccelerateFloatMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: float value at the specified position (boxed Float in Clojure)"
  [^AccelerateFloatMatrix m ^long row ^long col]
  (let [data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        idx (linear-index row col stride column-major?)]
    (.getAtIndex data ^ValueLayout$OfFloat float-layout idx)))

(defn mset!
  "Set the element at position (row, col) in the matrix.
   Both row and col are zero-indexed.

   Arguments:
     m     - AccelerateFloatMatrix instance
     row   - Row index (0-based)
     col   - Column index (0-based)
     value - The float value to set

   Returns: nil"
  [^AccelerateFloatMatrix m ^long row ^long col value]
  (let [data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        idx (linear-index row col stride column-major?)
        fval (float value)]
    (.setAtIndex data ^ValueLayout$OfFloat float-layout idx fval)
    nil))

;; =============================================================================
;; Conversion Utilities
;; =============================================================================

(defn- nested-vectors->column-major-floats
  "Convert nested vectors (row-major input) to a flat column-major float array.
   This is the standard transformation for BLAS compatibility.

   Input:  [[a b c] [d e f] [g h i]]  (row-major nested vectors)
   Output: [a d g b e h c f i]        (column-major flat array)

   Arguments:
     data - Nested vectors of numbers

   Returns: [float-array rows cols] where float-array is column-major"
  [data]
  (let [rows (count data)
        cols (if (pos? rows) (count (first data)) 0)
        arr (float-array (* rows cols))]
    ;; Fill column by column
    (dotimes [j cols]
      (dotimes [i rows]
        (aset arr
              (+ (* j rows) i)           ; column-major index
              (float (nth (nth data i) j)))))
    [arr rows cols]))

(defn- nested-vectors->row-major-floats
  "Convert nested vectors to a flat row-major float array.

   Input:  [[a b c] [d e f] [g h i]]  (row-major nested vectors)
   Output: [a b c d e f g h i]        (row-major flat array)

   Arguments:
     data - Nested vectors of numbers

   Returns: [float-array rows cols]"
  [data]
  (let [rows (count data)
        cols (if (pos? rows) (count (first data)) 0)
        arr (float-array (* rows cols))]
    ;; Fill row by row
    (dotimes [i rows]
      (dotimes [j cols]
        (aset arr
              (+ (* i cols) j)           ; row-major index
              (float (nth (nth data i) j)))))
    [arr rows cols]))

(defn matrix->nested-vectors
  "Convert an AccelerateFloatMatrix to nested Clojure vectors (row-major).

   Arguments:
     m - AccelerateFloatMatrix instance

   Returns: Nested vectors [[row0] [row1] ...]"
  [^AccelerateFloatMatrix m]
  (vec (seq m)))

;; =============================================================================
;; Constructor Functions
;; =============================================================================

(defn ->accelerate-float-matrix
  "Create an AccelerateFloatMatrix from nested vectors of numbers.

   The input should be a sequence of rows, where each row is a sequence
   of numbers. All rows must have the same length.

   By default, creates a column-major matrix (required for BLAS operations).
   The stride is set to the number of rows (dense packing).

   Arguments:
     data - Nested vectors/sequences of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateFloatMatrix instance

   Example:
     (->accelerate-float-matrix [[1 2 3]
                                  [4 5 6]])
     ; Creates a 2x3 matrix stored in column-major order

   Memory Management:
     The returned matrix owns its arena and should be closed when done:
       (with-open [m (->accelerate-float-matrix data)]
         (mget m 0 0))

     Or use an existing arena:
       (let [arena (Arena/ofShared)]
         (try
           (let [m (->accelerate-float-matrix data :arena arena)]
             (mget m 0 0))
           (finally
             (.close arena))))"
  [data & {:keys [column-major? arena]
           :or {column-major? true}}]
  (let [own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        [arr rows cols] (if column-major?
                          (nested-vectors->column-major-floats data)
                          (nested-vectors->row-major-floats data))
        stride (if column-major? rows cols)
        segment (.allocateFrom arena ^ValueLayout$OfFloat float-layout ^floats arr)]
    (AccelerateFloatMatrix. segment rows cols stride
                            (when own-arena? arena)  ; Only store arena if we own it
                            column-major?)))

(defn zeros
  "Create an AccelerateFloatMatrix filled with zeros.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateFloatMatrix instance"
  [rows cols & {:keys [column-major? arena]
                :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        segment (ffi/allocate-floats arena n)]
    ;; Memory is zero-initialized by default in Java
    (AccelerateFloatMatrix. segment rows cols stride
                            (when own-arena? arena)
                            column-major?)))

(defn ones
  "Create an AccelerateFloatMatrix filled with ones.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateFloatMatrix instance"
  [rows cols & {:keys [column-major? arena]
                :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        arr (float-array n (float 1.0))
        segment (.allocateFrom arena ^ValueLayout$OfFloat float-layout ^floats arr)]
    (AccelerateFloatMatrix. segment rows cols stride
                            (when own-arena? arena)
                            column-major?)))

(defn identity-matrix
  "Create an identity matrix (1s on diagonal, 0s elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateFloatMatrix instance"
  [n & {:keys [column-major? arena]
        :or {column-major? true}}]
  (let [n (long n)
        m (zeros n n :column-major? column-major? :arena arena)]
    (dotimes [i n]
      (mset! m i i (float 1.0)))
    m))

(defn from-float-array
  "Create an AccelerateFloatMatrix from a flat float array.

   The array is copied into native memory; the original array is not retained.

   Arguments:
     arr     - Flat float array in the specified storage order
     rows    - Number of rows
     cols    - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order of the input array (default true)
     :stride        - Leading dimension (default: rows if column-major, cols otherwise)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateFloatMatrix instance"
  [arr rows cols & {:keys [column-major? stride arena]
                    :or {column-major? true}}]
  (let [^floats arr arr
        rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        stride (long (or stride (if column-major? rows cols)))
        segment (.allocateFrom arena ^ValueLayout$OfFloat float-layout ^floats arr)]
    (AccelerateFloatMatrix. segment rows cols stride
                            (when own-arena? arena)
                            column-major?)))
