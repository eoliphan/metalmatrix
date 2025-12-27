(ns metalmatrix.impl.complex
  "Complex matrix implementation for Metal Matrix using BLAS zgemm format.

   This namespace contains the AccelerateComplexMatrix deftype which wraps native
   memory segments containing complex matrix data. Complex numbers are stored in
   interleaved format where each complex number is represented by two consecutive
   doubles: [real0, imag0, real1, imag1, ...].

   This interleaved storage format is required for BLAS compatibility (zgemm, etc.)
   where complex arrays use this layout. For a matrix with n elements, the storage
   requires 2*n doubles.

   The matrix data is stored in column-major order (Fortran-style) as required by BLAS:
     [[a b c]     stored as: [re(a) im(a) re(d) im(d) re(g) im(g) re(b) im(b) ...]
      [d e f]     (columns laid out consecutively, each element as real+imag pair)
      [g h i]]

   The stride (leading dimension) is the number of logical complex elements per column
   (typically equal to rows), not the number of doubles."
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
;; AccelerateComplexMatrix Type
;; =============================================================================

(deftype AccelerateComplexMatrix
         [^MemorySegment data    ; Native memory containing interleaved real/imag doubles
          ^long rows             ; Number of rows (logical complex elements)
          ^long cols             ; Number of columns
          ^long stride           ; Leading dimension (logical complex elements, typically = rows)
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
    ;; Return data as a lazy sequence of row vectors
    ;; Each element is a vector [real imag] representing the complex number
    ;; For column-major storage: element at (i,j) is at logical index (j * stride + i)
    ;; Physical storage index: logical-index * 2 for real, logical-index * 2 + 1 for imag
    (when (and (pos? rows) (pos? cols))
      (for [i (range rows)]
        (vec (for [j (range cols)]
               (let [logical-idx (if column-major?
                                   (+ (* j stride) i)
                                   (+ (* i stride) j))
                     real-idx (* 2 logical-idx)
                     imag-idx (inc real-idx)]
                 [(.getAtIndex data double-layout (long real-idx))
                  (.getAtIndex data double-layout (long imag-idx))]))))))

  java.lang.AutoCloseable
  (close [_]
    ;; Close the arena to release native memory
    ;; Note: global arenas cannot be closed (throws UnsupportedOperationException)
    (when arena
      (try
        (.close arena)
        (catch UnsupportedOperationException _
          ;; Global arena - cannot be closed, silently ignore
          nil)))))

;; =============================================================================
;; Printing Support
;; =============================================================================

(defmethod print-method AccelerateComplexMatrix
  [^AccelerateComplexMatrix m ^java.io.Writer w]
  (.write w (str "#AccelerateComplexMatrix["
                 (:rows m) "x" (:cols m)
                 (when (:column-major? m) " :column-major")
                 "]")))

;; =============================================================================
;; Index Calculations
;; =============================================================================

(defn- linear-index
  "Calculate the logical linear index for element at (row, col) in the storage array.
   This is the index of the complex element (not the double index).
   For column-major: index = col * stride + row
   For row-major:    index = row * stride + col"
  ^long [^long row ^long col ^long stride column-major?]
  (if column-major?
    (+ (* col stride) row)
    (+ (* row stride) col)))

(defn- real-index
  "Calculate the double array index for the real part of element at (row, col).
   This is 2 * logical-index."
  ^long [^long row ^long col ^long stride column-major?]
  (* 2 (linear-index row col stride column-major?)))

(defn- imag-index
  "Calculate the double array index for the imaginary part of element at (row, col).
   This is 2 * logical-index + 1."
  ^long [^long row ^long col ^long stride column-major?]
  (inc (real-index row col stride column-major?)))

;; =============================================================================
;; Element Access
;; =============================================================================

(defn mget-real
  "Get the real part of the complex element at position (row, col).
   Both row and col are zero-indexed.

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double value (real part)"
  ^double [^AccelerateComplexMatrix m ^long row ^long col]
  (let [data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        idx (real-index row col stride column-major?)]
    (.getAtIndex data ^ValueLayout$OfDouble double-layout idx)))

(defn mget-imag
  "Get the imaginary part of the complex element at position (row, col).
   Both row and col are zero-indexed.

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double value (imaginary part)"
  ^double [^AccelerateComplexMatrix m ^long row ^long col]
  (let [data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        idx (imag-index row col stride column-major?)]
    (.getAtIndex data ^ValueLayout$OfDouble double-layout idx)))

(defn mget
  "Get the complex element at position (row, col) as a [real imag] vector.
   Both row and col are zero-indexed.

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: [real imag] vector"
  [^AccelerateComplexMatrix m ^long row ^long col]
  [(mget-real m row col) (mget-imag m row col)])

(defn mset!
  "Set the complex element at position (row, col) in the matrix.
   Both row and col are zero-indexed.

   Arguments:
     m    - AccelerateComplexMatrix instance
     row  - Row index (0-based)
     col  - Column index (0-based)
     real - The real part of the complex value
     imag - The imaginary part of the complex value

   Returns: nil"
  [^AccelerateComplexMatrix m row col real imag]
  (let [row (long row)
        col (long col)
        real (double real)
        imag (double imag)
        data ^MemorySegment (.-data m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        real-idx (real-index row col stride column-major?)
        imag-idx (inc real-idx)]
    (.setAtIndex data ^ValueLayout$OfDouble double-layout real-idx real)
    (.setAtIndex data ^ValueLayout$OfDouble double-layout imag-idx imag)
    nil))

(defn mset-from-pair!
  "Set the complex element at position (row, col) from a [real imag] pair.
   Convenience function that accepts a vector or sequence.

   Arguments:
     m         - AccelerateComplexMatrix instance
     row       - Row index (0-based)
     col       - Column index (0-based)
     complex   - A [real imag] vector or {:real r :imag i} map

   Returns: nil"
  [^AccelerateComplexMatrix m ^long row ^long col complex]
  (let [[real imag] (if (map? complex)
                      [(:real complex) (:imag complex)]
                      complex)]
    (mset! m row col (double real) (double imag))))

;; =============================================================================
;; Conversion Utilities
;; =============================================================================

(defn- parse-complex-element
  "Parse a complex element which can be:
   - [real imag] vector
   - {:real r :imag i} map
   - A single number (treated as real with imag=0)
   Returns [real imag] as doubles."
  [elem]
  (cond
    (vector? elem) [(double (first elem)) (double (second elem))]
    (map? elem) [(double (:real elem 0)) (double (:imag elem 0))]
    (number? elem) [(double elem) 0.0]
    :else (throw (ex-info "Invalid complex element format" {:element elem}))))

(defn- nested-complex-vectors->column-major-doubles
  "Convert nested vectors of complex numbers (row-major input) to a flat
   column-major double array with interleaved real/imag values.

   Input:  [[[r00 i00] [r01 i01]] [[r10 i10] [r11 i11]]]  (2x2 matrix of complex)
   Output: [r00 i00 r10 i10 r01 i01 r11 i11]  (column-major interleaved)

   Arguments:
     data - Nested vectors of complex numbers

   Returns: [double-array rows cols] where double-array is column-major interleaved"
  [data]
  (let [rows (count data)
        cols (if (pos? rows) (count (first data)) 0)
        n (* rows cols)
        arr (double-array (* 2 n))]
    ;; Fill column by column, each element as real+imag pair
    (dotimes [j cols]
      (dotimes [i rows]
        (let [[real imag] (parse-complex-element (nth (nth data i) j))
              logical-idx (+ (* j rows) i)
              real-idx (int (* 2 logical-idx))
              imag-idx (int (inc real-idx))]
          (aset arr real-idx ^double real)
          (aset arr imag-idx ^double imag))))
    [arr rows cols]))

(defn- nested-complex-vectors->row-major-doubles
  "Convert nested vectors of complex numbers to a flat row-major double array
   with interleaved real/imag values.

   Input:  [[[r00 i00] [r01 i01]] [[r10 i10] [r11 i11]]]  (2x2 matrix of complex)
   Output: [r00 i00 r01 i01 r10 i10 r11 i11]  (row-major interleaved)

   Arguments:
     data - Nested vectors of complex numbers

   Returns: [double-array rows cols]"
  [data]
  (let [rows (count data)
        cols (if (pos? rows) (count (first data)) 0)
        n (* rows cols)
        arr (double-array (* 2 n))]
    ;; Fill row by row
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[real imag] (parse-complex-element (nth (nth data i) j))
              logical-idx (+ (* i cols) j)
              real-idx (int (* 2 logical-idx))
              imag-idx (int (inc real-idx))]
          (aset arr real-idx ^double real)
          (aset arr imag-idx ^double imag))))
    [arr rows cols]))

(defn matrix->nested-vectors
  "Convert an AccelerateComplexMatrix to nested Clojure vectors (row-major).
   Each element is represented as a [real imag] vector.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: Nested vectors [[row0] [row1] ...] where each element is [real imag]"
  [^AccelerateComplexMatrix m]
  (vec (seq m)))

(defn matrix->nested-maps
  "Convert an AccelerateComplexMatrix to nested Clojure vectors (row-major).
   Each element is represented as a {:real r :imag i} map.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: Nested vectors [[row0] [row1] ...] where each element is {:real r :imag i}"
  [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (vec (for [i (range rows)]
           (vec (for [j (range cols)]
                  (let [[r i] (mget m i j)]
                    {:real r :imag i})))))))

;; =============================================================================
;; Constructor Functions
;; =============================================================================

(defn ->accelerate-complex-matrix
  "Create an AccelerateComplexMatrix from nested vectors of complex numbers.

   The input should be a sequence of rows, where each row is a sequence
   of complex numbers. Each complex number can be:
   - [real imag] vector
   - {:real r :imag i} map
   - A single number (treated as real with imag=0)

   All rows must have the same length.

   By default, creates a column-major matrix (required for BLAS operations).
   The stride is set to the number of rows (dense packing).

   Arguments:
     data - Nested vectors/sequences of complex numbers

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance

   Example:
     (->accelerate-complex-matrix [[[1 2] [3 4]]
                                   [[5 6] [7 8]]])
     ; Creates a 2x2 complex matrix with (1+2i), (3+4i), (5+6i), (7+8i)

   Memory Management:
     The returned matrix owns its arena and should be closed when done:
       (with-open [m (->accelerate-complex-matrix data)]
         (mget m 0 0))"
  [data & {:keys [column-major? arena]
           :or {column-major? true}}]
  (let [own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        [arr rows cols] (if column-major?
                          (nested-complex-vectors->column-major-doubles data)
                          (nested-complex-vectors->row-major-doubles data))
        stride (if column-major? rows cols)
        segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
    (AccelerateComplexMatrix. segment rows cols stride
                              (when own-arena? arena)
                              column-major?)))

(defn zeros
  "Create an AccelerateComplexMatrix filled with zeros (0+0i).

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [rows cols & {:keys [column-major? arena]
                :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        ;; Allocate 2*n doubles for n complex numbers
        segment (ffi/allocate-doubles arena (* 2 n))]
    ;; Memory is zero-initialized by default in Java
    (AccelerateComplexMatrix. segment rows cols stride
                              (when own-arena? arena)
                              column-major?)))

(defn ones
  "Create an AccelerateComplexMatrix filled with ones (1+0i).

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [rows cols & {:keys [column-major? arena]
                :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        ;; Create array with 1.0 for real parts, 0.0 for imag parts
        arr (double-array (* 2 n))]
    (dotimes [i n]
      (aset arr (* 2 i) 1.0))  ; Only set real parts to 1
    (let [segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
      (AccelerateComplexMatrix. segment rows cols stride
                                (when own-arena? arena)
                                column-major?))))

(defn complex-ones
  "Create an AccelerateComplexMatrix filled with a specific complex value.

   Arguments:
     rows - Number of rows
     cols - Number of columns
     real - Real part of the fill value
     imag - Imaginary part of the fill value

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [rows cols real imag & {:keys [column-major? arena]
                          :or {column-major? true}}]
  (let [rows (long rows)
        cols (long cols)
        real (double real)
        imag (double imag)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        n (* rows cols)
        stride (if column-major? rows cols)
        arr (double-array (* 2 n))]
    (dotimes [i n]
      (aset arr (int (* 2 i)) real)
      (aset arr (int (inc (* 2 i))) imag))
    (let [segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
      (AccelerateComplexMatrix. segment rows cols stride
                                (when own-arena? arena)
                                column-major?))))

(defn identity-matrix
  "Create a complex identity matrix (1+0i on diagonal, 0+0i elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [n & {:keys [column-major? arena]
        :or {column-major? true}}]
  (let [n (long n)
        m (zeros n n :column-major? column-major? :arena arena)]
    (dotimes [i n]
      (mset! m i i 1.0 0.0))
    m))

(defn from-double-array
  "Create an AccelerateComplexMatrix from a flat interleaved double array.

   The array should contain interleaved real/imag values:
   [r0 i0 r1 i1 r2 i2 ...] for complex numbers (r0+i0*i), (r1+i1*i), ...

   The array is copied into native memory; the original array is not retained.

   Arguments:
     arr     - Flat double array with interleaved real/imag values
     rows    - Number of rows
     cols    - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order of the input array (default true)
     :stride        - Leading dimension in logical complex elements
                      (default: rows if column-major, cols otherwise)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [arr rows cols & {:keys [column-major? stride arena]
                    :or {column-major? true}}]
  (let [^doubles arr arr
        rows (long rows)
        cols (long cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        stride (long (or stride (if column-major? rows cols)))
        segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
    (AccelerateComplexMatrix. segment rows cols stride
                              (when own-arena? arena)
                              column-major?)))

(defn from-real-matrix
  "Create an AccelerateComplexMatrix from a matrix of real values.
   All imaginary parts will be set to 0.

   Arguments:
     data - Nested vectors of real numbers

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [data & {:keys [column-major? arena]
           :or {column-major? true}}]
  ;; Convert each element to [real 0] format
  (let [complex-data (mapv (fn [row]
                             (mapv (fn [elem] [(double elem) 0.0]) row))
                           data)]
    (->accelerate-complex-matrix complex-data
                                 :column-major? column-major?
                                 :arena arena)))

(defn from-real-imag-matrices
  "Create an AccelerateComplexMatrix from separate real and imaginary matrices.

   Arguments:
     real-data - Nested vectors of real parts
     imag-data - Nested vectors of imaginary parts

   Options (keyword arguments):
     :column-major? - Storage order (default true)
     :arena         - Arena for memory management (default: creates a shared arena)

   Returns: AccelerateComplexMatrix instance"
  [real-data imag-data & {:keys [column-major? arena]
                          :or {column-major? true}}]
  (let [rows (count real-data)
        cols (if (pos? rows) (count (first real-data)) 0)
        complex-data (vec (for [i (range rows)]
                            (vec (for [j (range cols)]
                                   [(double (nth (nth real-data i) j))
                                    (double (nth (nth imag-data i) j))]))))]
    (->accelerate-complex-matrix complex-data
                                 :column-major? column-major?
                                 :arena arena)))

;; =============================================================================
;; Utility Functions
;; =============================================================================

(defn conjugate!
  "Conjugate all elements of the complex matrix in place (negate imaginary parts).

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: m (the same matrix, modified)"
  [^AccelerateComplexMatrix m]
  (let [data ^MemorySegment (.-data m)
        n (* (.-rows m) (.-cols m))]
    (dotimes [i n]
      (let [imag-idx (inc (* 2 i))
            imag (.getAtIndex data ^ValueLayout$OfDouble double-layout (long imag-idx))]
        (.setAtIndex data ^ValueLayout$OfDouble double-layout (long imag-idx) (- imag))))
    m))

(defn copy
  "Create a copy of the complex matrix.

   Arguments:
     m - AccelerateComplexMatrix instance

   Options (keyword arguments):
     :arena - Arena for the new matrix (default: creates a shared arena)

   Returns: New AccelerateComplexMatrix with copied data"
  [^AccelerateComplexMatrix m & {:keys [arena]}]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        n (* rows cols)
        own-arena? (nil? arena)
        ^Arena arena (or arena (Arena/ofShared))
        ;; Copy the data
        old-data ^MemorySegment (.-data m)
        arr (double-array (* 2 n))]
    (dotimes [i (* 2 n)]
      (aset arr i (.getAtIndex old-data ^ValueLayout$OfDouble double-layout (long i))))
    (let [segment (.allocateFrom arena ^ValueLayout$OfDouble double-layout ^doubles arr)]
      (AccelerateComplexMatrix. segment rows cols stride
                                (when own-arena? arena)
                                column-major?))))

(defn magnitude
  "Calculate the magnitude (absolute value) of a complex element at (row, col).
   |z| = sqrt(real^2 + imag^2)

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double (magnitude)"
  ^double [^AccelerateComplexMatrix m ^long row ^long col]
  (let [real (mget-real m row col)
        imag (mget-imag m row col)]
    (Math/sqrt (+ (* real real) (* imag imag)))))

(defn phase
  "Calculate the phase (argument) of a complex element at (row, col).
   arg(z) = atan2(imag, real)

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double (phase in radians)"
  ^double [^AccelerateComplexMatrix m ^long row ^long col]
  (let [real (mget-real m row col)
        imag (mget-imag m row col)]
    (Math/atan2 imag real)))
