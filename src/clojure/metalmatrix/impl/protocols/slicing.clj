(ns metalmatrix.impl.protocols.slicing
  "Matrix slicing protocol implementations for core.matrix compatibility.

   This namespace implements protocols for matrix slicing operations:

   - PMatrixSlices: Get rows, columns, and major slices
   - PSubVector: Extract contiguous subvectors from vectors
   - PSubMatrix: Extract rectangular submatrices

   Implementation notes:
   - AccelerateMatrix uses column-major storage by default
   - For column-major storage:
     - Column access is contiguous in memory (efficient)
     - Row access requires strided access
   - All slice operations return copies (not views) for simplicity
   - For 2D matrices, get-major-slice returns the row at that index
   - Vectors can be either row vectors (1xN) or column vectors (Nx1)"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout)))

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(def ^:private ^ValueLayout double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(defn- get-row-elements
  "Extract all elements from a row as a vector of doubles.
   For column-major storage, elements are at positions: col * rows + row
   For row-major storage, elements are at positions: row * cols + col"
  [^AccelerateMatrix m ^long row-idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        data ^MemorySegment (.-data m)]
    (vec (for [j (range cols)]
           (let [idx (if column-major?
                       (+ (* j stride) row-idx)    ; col-major: j * rows + i
                       (+ (* row-idx stride) j))]  ; row-major: i * cols + j
             (.getAtIndex data double-layout idx))))))

(defn- get-column-elements
  "Extract all elements from a column as a vector of doubles.
   For column-major storage, elements are contiguous: col * rows + 0..rows-1
   For row-major storage, elements are at positions: row * cols + col (strided)"
  [^AccelerateMatrix m ^long col-idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        data ^MemorySegment (.-data m)]
    (vec (for [i (range rows)]
           (let [idx (if column-major?
                       (+ (* col-idx stride) i)    ; col-major: j * rows + i
                       (+ (* i stride) col-idx))]  ; row-major: i * cols + j
             (.getAtIndex data double-layout idx))))))

;; =============================================================================
;; PMatrixSlices Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixSlices

  (get-row [m i]
    ;; Return the i-th row of the matrix as a row vector (1xN matrix).
    ;;
    ;; For a matrix M with dims [rows, cols], get-row(i) returns a 1xN matrix
    ;; containing elements M[i, 0], M[i, 1], ..., M[i, cols-1].
    ;;
    ;; Implementation creates a copy (not a view) since row access in column-major
    ;; storage requires strided memory access.
    (let [rows (.-rows m)
          cols (.-cols m)
          i (long i)]
      (when (or (< i 0) (>= i rows))
        (throw (IndexOutOfBoundsException.
                (str "Row index " i " out of bounds for matrix with " rows " rows"))))
      ;; Extract row elements and create a new row vector
      (let [row-elements (get-row-elements m i)]
        (base/->accelerate-matrix [row-elements]))))

  (get-column [m j]
    ;; Return the j-th column of the matrix as a column vector (Nx1 matrix).
    ;;
    ;; For a matrix M with dims [rows, cols], get-column(j) returns an Nx1 matrix
    ;; containing elements M[0, j], M[1, j], ..., M[rows-1, j].
    ;;
    ;; For column-major storage, column access is contiguous in memory.
    ;; We still create a copy for consistency with get-row behavior.
    (let [rows (.-rows m)
          cols (.-cols m)
          j (long j)]
      (when (or (< j 0) (>= j cols))
        (throw (IndexOutOfBoundsException.
                (str "Column index " j " out of bounds for matrix with " cols " columns"))))
      ;; Extract column elements and create a new column vector
      (let [col-elements (get-column-elements m j)]
        ;; Return as column vector (each element is a row)
        (base/->accelerate-matrix (mapv vector col-elements)))))

  (get-major-slice [m i]
    ;; Return the i-th major slice of the matrix.
    ;;
    ;; For 2D matrices, the major slice is the row at index i.
    ;; This is consistent with core.matrix semantics where slicing along the
    ;; first dimension returns sub-arrays along subsequent dimensions.
    ;;
    ;; For a 2D matrix, get-major-slice(i) is equivalent to get-row(i).
    (let [rows (.-rows m)
          i (long i)]
      (when (or (< i 0) (>= i rows))
        (throw (IndexOutOfBoundsException.
                (str "Slice index " i " out of bounds for matrix with " rows " rows"))))
      ;; For 2D matrices, major slice is the row at that index
      ;; Return as row vector (1xN matrix)
      (let [row-elements (get-row-elements m i)]
        (base/->accelerate-matrix [row-elements])))))

;; =============================================================================
;; PSubVector Protocol Implementation
;; =============================================================================

(defn- get-vector-elements
  "Extract all elements from a vector (row or column) as a sequence of doubles.
   Handles both row vectors (1xN) and column vectors (Nx1)."
  [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        data ^MemorySegment (.-data m)
        is-row-vector? (== rows 1)
        is-col-vector? (== cols 1)
        n (if is-row-vector? cols rows)]
    (when-not (or is-row-vector? is-col-vector?)
      (throw (IllegalArgumentException.
              (str "subvector requires a vector (1xN or Nx1), got shape [" rows " " cols "]"))))
    (vec (for [i (range n)]
           (let [idx (cond
                       ;; Row vector (1xN): elements at positions depending on storage order
                       is-row-vector? (if column-major?
                                        (* i stride)      ; col-major: each col is i * stride
                                        i)                ; row-major: contiguous
                       ;; Column vector (Nx1): elements at positions depending on storage order
                       :else (if column-major?
                               i                          ; col-major: contiguous in first column
                               (* i stride)))]            ; row-major: each row is i * stride
             (.getAtIndex data double-layout idx))))))

(extend-type AccelerateMatrix
  mp/PSubVector

  (subvector [m start length]
    ;; Extract a contiguous subvector from a vector.
    ;;
    ;; Parameters:
    ;;   m      - source vector (must be 1xN or Nx1 matrix)
    ;;   start  - starting index (0-based)
    ;;   length - number of elements to extract
    ;;
    ;; Returns:
    ;;   A new vector containing elements from start to start+length-1.
    ;;   Row vectors (1xN) return row vectors, column vectors (Nx1) return column vectors.
    ;;
    ;; Implementation creates a copy (not a view) for simplicity.
    (let [rows (.-rows m)
          cols (.-cols m)
          is-row-vector? (== rows 1)
          is-col-vector? (== cols 1)
          n (if is-row-vector? cols rows)
          start (long start)
          length (long length)
          end (+ start length)]
      ;; Validate that m is a vector
      (when-not (or is-row-vector? is-col-vector?)
        (throw (IllegalArgumentException.
                (str "subvector requires a vector (1xN or Nx1), got shape [" rows " " cols "]"))))
      ;; Validate bounds
      (when (< start 0)
        (throw (IndexOutOfBoundsException.
                (str "Start index " start " cannot be negative"))))
      (when (< length 0)
        (throw (IllegalArgumentException.
                (str "Length " length " cannot be negative"))))
      (when (> end n)
        (throw (IndexOutOfBoundsException.
                (str "Subvector from " start " with length " length
                     " exceeds vector bounds (size " n ")"))))
      ;; Extract the subvector elements
      (let [all-elements (get-vector-elements m)
            sub-elements (subvec all-elements start end)]
        ;; Create result with same orientation as input
        (if is-row-vector?
          ;; Row vector: return as 1xN (single row with N columns)
          (base/->accelerate-matrix [sub-elements])
          ;; Column vector: return as Nx1 (N rows with 1 column each)
          (base/->accelerate-matrix (mapv vector sub-elements)))))))

;; =============================================================================
;; PSubMatrix Protocol Implementation
;; =============================================================================

(defn- extract-submatrix-elements
  "Extract elements from a rectangular subregion of a matrix.
   Returns a vector of vectors (row-major 2D representation).

   Parameters:
     m         - source AccelerateMatrix
     row-start - starting row index (0-based)
     row-count - number of rows to extract
     col-start - starting column index (0-based)
     col-count - number of columns to extract

   For column-major storage: element at (i,j) is at index j * stride + i
   For row-major storage: element at (i,j) is at index i * stride + j"
  [^AccelerateMatrix m row-start row-count col-start col-count]
  (let [row-start (long row-start)
        row-count (long row-count)
        col-start (long col-start)
        col-count (long col-count)
        stride (.-stride m)
        column-major? (.-column-major? m)
        data ^MemorySegment (.-data m)]
    (vec
     (for [i (range row-count)]
       (vec
        (for [j (range col-count)]
          (let [src-row (+ row-start i)
                src-col (+ col-start j)
                idx (if column-major?
                      (+ (* src-col stride) src-row)    ; col-major: j * rows + i
                      (+ (* src-row stride) src-col))]  ; row-major: i * cols + j
            (.getAtIndex data double-layout idx))))))))

(extend-type AccelerateMatrix
  mp/PSubMatrix

  (submatrix [m dim-ranges]
    ;; Extract a rectangular submatrix from the source matrix.
    ;;
    ;; Parameters:
    ;;   m          - source matrix
    ;;   dim-ranges - sequence of [start length] pairs, one per dimension
    ;;                For 2D matrices: [[row-start row-length] [col-start col-length]]
    ;;                A nil pair means take the whole dimension.
    ;;
    ;; Returns:
    ;;   A new AccelerateMatrix containing the extracted submatrix.
    ;;   This is a copy (not a view) for simplicity.
    ;;
    ;; Example:
    ;;   (submatrix [[1 2 3] [4 5 6] [7 8 9]] [[1 2] [1 2]])
    ;;   => [[5 6] [8 9]]
    (let [rows (.-rows m)
          cols (.-cols m)
          ;; Parse dimension ranges, defaulting nil to full range
          [row-range col-range] dim-ranges
          [row-start row-count] (if (nil? row-range)
                                  [0 rows]
                                  [(long (first row-range)) (long (second row-range))])
          [col-start col-count] (if (nil? col-range)
                                  [0 cols]
                                  [(long (first col-range)) (long (second col-range))])
          row-end (+ row-start row-count)
          col-end (+ col-start col-count)]
      ;; Validate bounds
      (when (< row-start 0)
        (throw (IndexOutOfBoundsException.
                (str "Row start index " row-start " cannot be negative"))))
      (when (< col-start 0)
        (throw (IndexOutOfBoundsException.
                (str "Column start index " col-start " cannot be negative"))))
      (when (< row-count 0)
        (throw (IllegalArgumentException.
                (str "Row count " row-count " cannot be negative"))))
      (when (< col-count 0)
        (throw (IllegalArgumentException.
                (str "Column count " col-count " cannot be negative"))))
      (when (> row-end rows)
        (throw (IndexOutOfBoundsException.
                (str "Submatrix row range [" row-start ", " row-end
                     ") exceeds matrix bounds (rows=" rows ")"))))
      (when (> col-end cols)
        (throw (IndexOutOfBoundsException.
                (str "Submatrix column range [" col-start ", " col-end
                     ") exceeds matrix bounds (cols=" cols ")"))))
      ;; Extract the submatrix elements and create a new matrix
      (let [sub-elements (extract-submatrix-elements m row-start row-count col-start col-count)]
        (base/->accelerate-matrix sub-elements)))))
