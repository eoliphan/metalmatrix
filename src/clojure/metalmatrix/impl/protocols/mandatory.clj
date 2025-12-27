(ns metalmatrix.impl.protocols.mandatory
  "Mandatory protocol implementations for core.matrix compatibility.

   This namespace implements the required protocols that every core.matrix
   implementation must provide:

   - PImplementation: Implementation metadata and canonical object creation
   - PDimensionInfo: Shape, dimensionality, and element count queries
   - PIndexedAccess: Element access by index
   - PIndexedSetting: Immutable element setting (returns new matrix)
   - PIndexedSettingMutable: Mutable element setting (modifies in place)
   - PMatrixCloning: Clone matrices with independent memory
   - PTypeInfo: Element type information (always Double/TYPE)

   These protocols form the foundation that other optional protocols build upon."
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn- scalar->matrix
  "Convert a scalar value to a 1x1 AccelerateMatrix."
  [x]
  (base/->accelerate-matrix [[(double x)]]))

(defn- vector->matrix
  "Convert a 1D sequence to a column vector (n x 1 matrix)."
  [data]
  (let [elements (vec data)]
    (base/->accelerate-matrix (mapv vector elements))))

(defn- nested-seq->matrix
  "Convert nested sequences (2D data) to an AccelerateMatrix."
  [data]
  (base/->accelerate-matrix data))

(defn- array-1d?
  "Check if data is a 1D array/sequence (not nested)."
  [data]
  (and (sequential? data)
       (not (empty? data))
       (not (sequential? (first data)))))

(defn- array-2d?
  "Check if data is a 2D nested sequence."
  [data]
  (and (sequential? data)
       (not (empty? data))
       (sequential? (first data))))

(defn- java-array?
  "Check if x is a Java primitive array."
  [x]
  (and (some? x)
       (.isArray (class x))))

(defn- java-array->seq
  "Convert a Java array to a Clojure sequence."
  [arr]
  (seq arr))

;; =============================================================================
;; PImplementation Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PImplementation

  (implementation-key [m]
    ;; Returns the keyword identifier for this implementation
    :accelerate)

  (meta-info [m]
    ;; Returns metadata about this implementation
    {:doc "Apple Accelerate backend for core.matrix"})

  (construct-matrix [m data]
    ;; Create an AccelerateMatrix from the given data
    ;; Handles: AccelerateMatrix, scalars, 1D sequences, 2D sequences, Java arrays
    (cond
      ;; Already an AccelerateMatrix - clone it
      (instance? AccelerateMatrix data)
      (let [rows (:rows data)
            cols (:cols data)]
        (base/->accelerate-matrix (base/matrix->nested-vectors data)))

      ;; Scalar value - create 1x1 matrix
      (number? data)
      (scalar->matrix data)

      ;; Java primitive array (1D)
      (java-array? data)
      (let [elements (java-array->seq data)]
        (if (and (not (empty? elements))
                 (java-array? (first elements)))
          ;; 2D Java array
          (nested-seq->matrix (map java-array->seq elements))
          ;; 1D Java array -> column vector
          (vector->matrix elements)))

      ;; Empty sequence
      (and (sequential? data) (empty? data))
      (base/zeros 0 0)

      ;; 2D nested sequence
      (array-2d? data)
      (nested-seq->matrix data)

      ;; 1D sequence -> column vector
      (array-1d? data)
      (vector->matrix data)

      ;; Fallback - try to coerce to seq and construct
      :else
      (let [s (seq data)]
        (if (sequential? (first s))
          (nested-seq->matrix s)
          (vector->matrix s)))))

  (new-vector [m length]
    ;; Create a zero-filled column vector of the given length
    ;; Returns an n x 1 matrix (column vector convention)
    (base/zeros (long length) 1))

  (new-matrix [m rows columns]
    ;; Create a zero-filled matrix with the given dimensions
    (base/zeros (long rows) (long columns)))

  (new-matrix-nd [m shape]
    ;; Create a matrix with the given shape (dimensions)
    ;; Supports 0D (scalar), 1D (vector), 2D (matrix)
    ;; Returns nil for 3+ dimensions (not supported)
    (let [dims (vec shape)
          ndims (count dims)]
      (case ndims
        0 (base/zeros 1 1)  ; 0D scalar represented as 1x1 matrix
        1 (base/zeros (long (first dims)) 1)  ; 1D column vector
        2 (base/zeros (long (first dims)) (long (second dims)))  ; 2D matrix
        nil)))  ; 3+ dimensions not supported

  (supports-dimensionality? [m dimensions]
    ;; Returns true for 0, 1, 2 dimensions; false for 3+
    (contains? #{0 1 2} dimensions)))

;; =============================================================================
;; PDimensionInfo Protocol
;; =============================================================================

(defn- compute-dimensionality
  "Compute the logical dimensionality of an AccelerateMatrix.
   - 0 for 1x1 (scalar-like)
   - 1 for Nx1 or 1xN (vector)
   - 2 for MxN where M>1 and N>1 (matrix)"
  ^long [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (cond
      ;; 1x1 is a scalar (0D)
      (and (== rows 1) (== cols 1)) 0
      ;; Either dimension is 1 -> vector (1D)
      (or (== rows 1) (== cols 1)) 1
      ;; Both dimensions > 1 -> matrix (2D)
      :else 2)))

(defn- compute-shape
  "Compute the shape vector based on logical dimensionality.
   - [] for 0D (scalar)
   - [n] for 1D (vector)
   - [rows cols] for 2D (matrix)"
  [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        dim (compute-dimensionality m)]
    (case dim
      0 []
      1 (if (> rows 1) [rows] [cols])
      2 [rows cols])))

(extend-type AccelerateMatrix
  mp/PDimensionInfo

  (dimensionality [m]
    ;; Return dimension count: 0, 1, or 2
    (compute-dimensionality m))

  (get-shape [m]
    ;; Return shape vector based on logical dimensionality
    (compute-shape m))

  (is-scalar? [m]
    ;; True if dimensionality = 0 (1x1 matrix)
    (== 0 (compute-dimensionality m)))

  (is-vector? [m]
    ;; True if dimensionality = 1 (column or row vector)
    (== 1 (compute-dimensionality m)))

  (dimension-count [m dimension-number]
    ;; Return size of given dimension
    ;; dimension 0 = rows, dimension 1 = cols
    (let [dim (long dimension-number)]
      (case dim
        0 (.-rows m)
        1 (.-cols m)
        (throw (IndexOutOfBoundsException.
                (str "Dimension " dim " out of bounds for 2D matrix")))))))

;; =============================================================================
;; PIndexedAccess Protocol
;; =============================================================================

(defn- check-bounds-1d
  "Check if index is within bounds for 1D access (vector).
   Throws IndexOutOfBoundsException if out of bounds."
  [^AccelerateMatrix m ^long idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        size (if (== rows 1) cols rows)]
    (when (or (< idx 0) (>= idx size))
      (throw (IndexOutOfBoundsException.
              (str "Index " idx " out of bounds for vector of size " size))))))

(defn- check-bounds-2d
  "Check if (row, col) is within bounds for 2D access.
   Throws IndexOutOfBoundsException if out of bounds."
  [^AccelerateMatrix m ^long row ^long col]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (or (< row 0) (>= row rows))
      (throw (IndexOutOfBoundsException.
              (str "Row " row " out of bounds for matrix with " rows " rows"))))
    (when (or (< col 0) (>= col cols))
      (throw (IndexOutOfBoundsException.
              (str "Column " col " out of bounds for matrix with " cols " columns"))))))

(extend-type AccelerateMatrix
  mp/PIndexedAccess

  (get-1d [m idx]
    ;; Get element at index for 1D access (vectors)
    ;; For column vector (Nx1): index maps to row
    ;; For row vector (1xN): index maps to column
    (let [idx (long idx)
          rows (.-rows m)
          cols (.-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        ;; Row vector: index maps to column
        (base/mget m 0 idx)
        ;; Column vector: index maps to row
        (base/mget m idx 0))))

  (get-2d [m row col]
    ;; Get element at (row, col) for 2D access
    ;; Uses mget which handles column-major storage
    (let [row (long row)
          col (long col)]
      (check-bounds-2d m row col)
      (base/mget m row col)))

  (get-nd [m indexes]
    ;; Generalized access with index vector
    ;; [] for scalar (0D), [i] for vector (1D), [i j] for matrix (2D)
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        ;; 0D: scalar - return the single element
        0 (base/mget m 0 0)
        ;; 1D: vector - use get-1d logic
        1 (mp/get-1d m (first indexes))
        ;; 2D: matrix - use get-2d logic
        2 (mp/get-2d m (first indexes) (second indexes))
        ;; 3+D: not supported
        (throw (IllegalArgumentException.
                (str "AccelerateMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; Helper Functions for PIndexedSetting
;; =============================================================================

(defn- clone-matrix
  "Create an independent copy of an AccelerateMatrix with its own memory arena.
   This is a simple clone implementation for use by PIndexedSetting.
   Note: PMatrixCloning protocol provides the official mp/clone implementation."
  [^AccelerateMatrix m]
  (base/->accelerate-matrix (base/matrix->nested-vectors m)))

;; =============================================================================
;; PIndexedSetting Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PIndexedSetting

  (set-1d [m idx v]
    ;; Return a NEW matrix with the value set at index (immutable operation)
    ;; For column vector (Nx1): index maps to row
    ;; For row vector (1xN): index maps to column
    (let [idx (long idx)
          v (double v)
          new-m (clone-matrix m)
          rows (.-rows new-m)
          cols (.-cols new-m)]
      (check-bounds-1d new-m idx)
      (if (== rows 1)
        ;; Row vector: index maps to column
        (base/mset! new-m 0 idx v)
        ;; Column vector: index maps to row
        (base/mset! new-m idx 0 v))
      new-m))

  (set-2d [m row col v]
    ;; Return a NEW matrix with the value set at (row, col) (immutable operation)
    (let [row (long row)
          col (long col)
          v (double v)
          new-m (clone-matrix m)]
      (check-bounds-2d new-m row col)
      (base/mset! new-m row col v)
      new-m))

  (set-nd [m indexes v]
    ;; Generalized set with index vector (immutable operation)
    ;; [] for scalar (0D), [i] for vector (1D), [i j] for matrix (2D)
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        ;; 0D: scalar - set the single element
        0 (mp/set-2d m 0 0 v)
        ;; 1D: vector - use set-1d logic
        1 (mp/set-1d m (first indexes) v)
        ;; 2D: matrix - use set-2d logic
        2 (mp/set-2d m (first indexes) (second indexes) v)
        ;; 3+D: not supported
        (throw (IllegalArgumentException.
                (str "AccelerateMatrix does not support " ndims "-dimensional indexing"))))))

  (is-mutable? [m]
    ;; AccelerateMatrix supports mutation (via PIndexedSettingMutable)
    true))

;; =============================================================================
;; PIndexedSettingMutable Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PIndexedSettingMutable

  (set-1d! [m idx v]
    ;; Mutate the matrix in place (mutable operation)
    ;; For column vector (Nx1): index maps to row
    ;; For row vector (1xN): index maps to column
    ;; Returns the same matrix instance for chaining
    (let [idx (long idx)
          v (double v)
          rows (.-rows m)
          cols (.-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        ;; Row vector: index maps to column
        (base/mset! m 0 idx v)
        ;; Column vector: index maps to row
        (base/mset! m idx 0 v))
      m))

  (set-2d! [m row col v]
    ;; Mutate the matrix in place (mutable operation)
    ;; Returns the same matrix instance for chaining
    (let [row (long row)
          col (long col)
          v (double v)]
      (check-bounds-2d m row col)
      (base/mset! m row col v)
      m))

  (set-nd! [m indexes v]
    ;; Generalized mutable set with index vector
    ;; [] for scalar (0D), [i] for vector (1D), [i j] for matrix (2D)
    ;; Returns the same matrix instance for chaining
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        ;; 0D: scalar - set the single element
        0 (mp/set-2d! m 0 0 v)
        ;; 1D: vector - use set-1d! logic
        1 (mp/set-1d! m (first indexes) v)
        ;; 2D: matrix - use set-2d! logic
        2 (mp/set-2d! m (first indexes) (second indexes) v)
        ;; 3+D: not supported
        (throw (IllegalArgumentException.
                (str "AccelerateMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PMatrixCloning Protocol
;; =============================================================================

(def ^:private ^ValueLayout double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(defn- clone-matrix-native
  "Create an independent copy of an AccelerateMatrix with its own memory arena.
   Uses direct MemorySegment copy for O(n) native memory copying."
  ^AccelerateMatrix [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        src-data ^MemorySegment (.-data m)
        byte-size (.byteSize src-data)
        ;; Create a new arena for the clone (independent lifecycle)
        new-arena (Arena/ofShared)
        ;; Allocate new memory segment in the new arena
        new-data (.allocate new-arena byte-size (.byteAlignment double-layout))]
    ;; Copy the raw bytes from source to destination
    (MemorySegment/copy src-data 0 new-data 0 byte-size)
    ;; Create and return the new AccelerateMatrix with its own arena
    (AccelerateMatrix. new-data rows cols stride new-arena column-major?)))

(extend-type AccelerateMatrix
  mp/PMatrixCloning

  (clone [m]
    ;; Create a fully independent copy with its own memory arena
    ;; Uses native memory copy for efficiency
    (clone-matrix-native m)))

;; =============================================================================
;; PTypeInfo Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PTypeInfo

  (element-type [m]
    ;; AccelerateMatrix always stores double-precision floating point values
    Double/TYPE))

;; =============================================================================
;; PConversion Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PConversion

  (convert-to-nested-vectors [m]
    ;; Convert to nested Clojure vectors based on dimensionality:
    ;; - 0D (scalar, 1x1): return the scalar value itself
    ;; - 1D (vector, Nx1 or 1xN): return flat vector [v0 v1 v2 ...]
    ;; - 2D (matrix, MxN): return nested vectors [[row0] [row1] ...]
    ;;
    ;; The nesting depth equals the dimensionality.
    (let [dim (compute-dimensionality m)]
      (case dim
        ;; 0D scalar: return the single value
        0 (base/mget m 0 0)
        ;; 1D vector: return flat vector of values
        1 (let [rows (.-rows m)
                cols (.-cols m)]
            (if (== rows 1)
              ;; Row vector (1 x N)
              (vec (first (seq m)))
              ;; Column vector (N x 1)
              (mapv first (seq m))))
        ;; 2D matrix: return nested vectors [[row0] [row1] ...]
        2 (base/matrix->nested-vectors m)))))
