(ns metalmatrix.impl.base
  "Base implementation types for Metal Matrix.

   This namespace contains the AccelerateMatrix deftype which wraps native
   memory segments containing matrix data. The matrix data is stored in
   column-major order (Fortran-style) as double arrays in off-heap memory
   managed by the FFM Arena API.

   Column-major storage is required for BLAS compatibility, where elements
   are stored column-by-column:
     [[a b c]     stored as: [a d g b e h c f i]
      [d e f]     (columns laid out consecutively)
      [g h i]]

   The stride (leading dimension) is typically equal to the number of rows,
   but may be larger when working with submatrices or aligned memory."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign Arena MemorySegment ValueLayout ValueLayout$OfDouble)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Memory Layout Constants
;; =============================================================================

(def ^:private ^ValueLayout$OfDouble double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(def ^:private double-size
  "Size in bytes of a double value (8 bytes)."
  (.byteSize double-layout))

;; =============================================================================
;; AccelerateMatrix Type
;; =============================================================================

(deftype AccelerateMatrix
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
                 (.getAtIndex data double-layout (long (+ (* j stride) i)))
                 (.getAtIndex data double-layout (long (+ (* i stride) j)))))))))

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

(defmethod print-method AccelerateMatrix
  [^AccelerateMatrix m ^java.io.Writer w]
  (.write w (str "#AccelerateMatrix["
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
     m   - AccelerateMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double value at the specified position"
  ^double [^AccelerateMatrix m ^long row ^long col]
  (let [data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        idx (linear-index row col stride column-major?)]
    (.getAtIndex data ^ValueLayout$OfDouble double-layout idx)))

(defn mset!
  "Set the element at position (row, col) in the matrix.
   Both row and col are zero-indexed.

   Arguments:
     m     - AccelerateMatrix instance
     row   - Row index (0-based)
     col   - Column index (0-based)
     value - The double value to set

   Returns: nil"
  [^AccelerateMatrix m ^long row ^long col ^double value]
  (let [data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        idx (linear-index row col stride column-major?)]
    (.setAtIndex data ^ValueLayout$OfDouble double-layout idx value)
    nil))

;; =============================================================================
;; Conversion Utilities
;; =============================================================================

(defn- nested-vectors->column-major-doubles
  "Convert nested vectors (row-major input) to a flat column-major double array.
   This is the standard transformation for BLAS compatibility.

   Input:  [[a b c] [d e f] [g h i]]  (row-major nested vectors)
   Output: [a d g b e h c f i]        (column-major flat array)

   Arguments:
     data - Nested vectors of numbers

   Returns: [double-array rows cols] where double-array is column-major"
  [data]
  (let [rows (count data)
        cols (if (pos? rows) (count (first data)) 0)
        arr (double-array (* rows cols))]
    ;; Fill column by column
    (dotimes [j cols]
      (dotimes [i rows]
        (aset arr
              (+ (* j rows) i)           ; column-major index
              (double (nth (nth data i) j)))))
    [arr rows cols]))

(defn- nested-vectors->row-major-doubles
  "Convert nested vectors to a flat row-major double array.

   Input:  [[a b c] [d e f] [g h i]]  (row-major nested vectors)
   Output: [a b c d e f g h i]        (row-major flat array)

   Arguments:
     data - Nested vectors of numbers

   Returns: [double-array rows cols]"
  [data]
  (let [rows (count data)
        cols (if (pos? rows) (count (first data)) 0)
        arr (double-array (* rows cols))]
    ;; Fill row by row
    (dotimes [i rows]
      (dotimes [j cols]
        (aset arr
              (+ (* i cols) j)           ; row-major index
              (double (nth (nth data i) j)))))
    [arr rows cols]))

(defn matrix->nested-vectors
  "Convert an AccelerateMatrix to nested Clojure vectors (row-major).

   Arguments:
     m - AccelerateMatrix instance

   Returns: Nested vectors [[row0] [row1] ...]"
  [^AccelerateMatrix m]
  (vec (seq m)))

;; =============================================================================
;; Constructor Functions
;; =============================================================================

(defn ->accelerate-matrix
  "Create an AccelerateMatrix from nested vectors of numbers.

   The input should be a sequence of rows, where each row is a sequence
   of numbers. All rows must have the same length.

   By default, creates a column-major matrix (required for BLAS operations).
   The stride is set to the number of rows (dense packing).

   Arguments:
     data - Nested vectors/sequences of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateMatrix instance

   Example:
     (->accelerate-matrix [[1 2 3]
                           [4 5 6]])
     ; Creates a 2x3 matrix stored in column-major order

   Memory Management:
     The returned matrix owns its arena and should be closed when done:
       (with-open [m (->accelerate-matrix data)]
         (mget m 0 0))

     Or use an existing arena:
       (let [arena (Arena/ofShared)]
         (try
           (let [m (->accelerate-matrix data :arena arena)]
             (mget m 0 0))
           (finally
             (.close arena))))"
  [data & {:keys [column-major? arena]
           :or {column-major? true}}]
  (let [own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        [arr rows cols] (if column-major?
                          (nested-vectors->column-major-doubles data)
                          (nested-vectors->row-major-doubles data))
        stride (if column-major? rows cols)
        segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
    (AccelerateMatrix. segment rows cols stride
                       (when own-arena? arena)  ; Only store arena if we own it
                       column-major?)))

(defn zeros
  "Create an AccelerateMatrix filled with zeros.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateMatrix instance"
  [rows cols & {:keys [column-major? arena]
                :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        segment (ffi/allocate-doubles arena n)]
    ;; Memory is zero-initialized by default in Java
    (AccelerateMatrix. segment rows cols stride
                       (when own-arena? arena)
                       column-major?)))

(defn ones
  "Create an AccelerateMatrix filled with ones.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateMatrix instance"
  [rows cols & {:keys [column-major? arena]
                :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        arr (double-array n 1.0)
        segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
    (AccelerateMatrix. segment rows cols stride
                       (when own-arena? arena)
                       column-major?)))

(defn identity-matrix
  "Create an identity matrix (1s on diagonal, 0s elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateMatrix instance"
  [n & {:keys [column-major? arena]
        :or {column-major? true}}]
  (let [n (long n)
        m (zeros n n :column-major? column-major? :arena arena)]
    (dotimes [i n]
      (mset! m i i 1.0))
    m))

(defn from-double-array
  "Create an AccelerateMatrix from a flat double array.

   The array is copied into native memory; the original array is not retained.

   Arguments:
     arr     - Flat double array in the specified storage order
     rows    - Number of rows
     cols    - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order of the input array (default true)
     :stride        - Leading dimension (default: rows if column-major, cols otherwise)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateMatrix instance"
  [arr rows cols & {:keys [column-major? stride arena]
                    :or {column-major? true}}]
  (let [^doubles arr arr
        rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        stride (long (or stride (if column-major? rows cols)))
        segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
    (AccelerateMatrix. segment rows cols stride
                       (when own-arena? arena)
                       column-major?)))
