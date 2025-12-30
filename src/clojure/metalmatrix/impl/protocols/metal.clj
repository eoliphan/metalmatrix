(ns metalmatrix.impl.protocols.metal
  "core.matrix protocol implementations for MetalMatrix (GPU-backed).

   This namespace implements the core.matrix protocols for MetalMatrix type,
   enabling interoperability with the core.matrix ecosystem while leveraging
   Metal Performance Shaders (MPS) for GPU-accelerated operations.

   Key protocols implemented:
   - PImplementation: implementation-key returns :metal
   - PDimensionInfo: dimensionality, get-shape, is-vector?, dimension-count
   - PIndexedAccess: mget (get-1d, get-2d, get-nd)
   - PIndexedSetting: mset (immutable)
   - PIndexedSettingMutable: mset! (in-place)
   - PMatrixCloning: clone
   - PTypeInfo: element-type returns Float/TYPE
   - PConversion: convert-to-nested-vectors
   - PMatrixMultiply: matrix-multiply using MPS GEMM, element-multiply
   - PMatrixAdd: matrix-add, matrix-sub
   - PMatrixScaling: scale, pre-scale
   - PSummable: element-sum
   - PTranspose: transpose
   - PNegation: negate

   Precision note:
   MetalMatrix uses float32 precision (Metal limitation).
   When converting from Clojure doubles, precision loss may occur."
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.metal :as metal]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.metal.memory :as mem]
            [metalmatrix.dispatch :as dispatch])
  (:import [metalmatrix.impl.metal MetalMatrix]
           [mm.metal MetalDevice MPSMatrix]
           [java.lang.foreign MemorySegment]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Forward Declarations
;; =============================================================================

(declare metal-mmul)
(declare metal-add)
(declare metal-scale)
(declare clone-metal-matrix)
(declare to-metal-matrix)

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn- scalar->metal-matrix
  "Convert a scalar value to a 1x1 MetalMatrix."
  [x]
  (metal/->metal-matrix [[(double x)]]))

(defn- vector->metal-matrix
  "Convert a 1D sequence to a column vector (n x 1 MetalMatrix)."
  [data]
  (let [elements (vec data)]
    (metal/->metal-matrix (mapv vector elements))))

(defn- nested-seq->metal-matrix
  "Convert nested sequences (2D data) to a MetalMatrix."
  [data]
  (metal/->metal-matrix data))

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

(defn- to-metal-matrix
  "Convert value to MetalMatrix if it isn't already.
   Handles: MetalMatrix (identity), scalars, nested vectors, Java arrays."
  [x]
  (cond
    ;; Already a MetalMatrix
    (instance? MetalMatrix x) x

    ;; Scalar - create 1x1 matrix
    (number? x) (scalar->metal-matrix x)

    ;; Java primitive array (1D)
    (java-array? x)
    (let [elements (java-array->seq x)]
      (if (and (not (empty? elements))
               (java-array? (first elements)))
        ;; 2D Java array
        (nested-seq->metal-matrix (map java-array->seq elements))
        ;; 1D Java array -> column vector
        (vector->metal-matrix elements)))

    ;; Empty sequence
    (and (sequential? x) (empty? x))
    (metal/zeros 0 0)

    ;; 2D nested sequence
    (array-2d? x)
    (nested-seq->metal-matrix x)

    ;; 1D sequence -> column vector
    (array-1d? x)
    (vector->metal-matrix x)

    ;; Fallback - try to coerce to seq and construct
    :else
    (let [s (seq x)]
      (if (sequential? (first s))
        (nested-seq->metal-matrix s)
        (vector->metal-matrix s)))))

(defn- clone-metal-matrix
  "Create an independent copy of a MetalMatrix."
  ^MetalMatrix [^MetalMatrix m]
  (metal/->metal-matrix (metal/matrix->nested-vectors m)
                        :device (.-device m)))

(defn- ensure-compatible-shapes
  "Check that two MetalMatrix have the same shape for element-wise operations.
   Uses original (non-padded) dimensions for comparison."
  [^MetalMatrix a ^MetalMatrix b]
  ;; Use original dimensions for logical shape comparison
  (let [a-rows (.-orig-rows a)
        a-cols (.-orig-cols a)
        b-rows (.-orig-rows b)
        b-cols (.-orig-cols b)]
    (when-not (and (== a-rows b-rows) (== a-cols b-cols))
      (throw (IllegalArgumentException.
              (str "Matrix shapes do not match: [" a-rows " " a-cols "] vs ["
                   b-rows " " b-cols "]"))))))

(defn- ensure-multiply-compatible-shapes
  "Check that matrices A and B are compatible for multiplication (A * B).
   Uses original (non-padded) dimensions for compatibility check."
  [^MetalMatrix a ^MetalMatrix b]
  ;; Use original dimensions for logical shape comparison
  (let [a-cols (.-orig-cols a)
        b-rows (.-orig-rows b)]
    (when-not (== a-cols b-rows)
      (throw (IllegalArgumentException.
              (str "Matrix dimensions incompatible for multiplication: "
                   "A is [" (.-orig-rows a) " " a-cols "], "
                   "B is [" b-rows " " (.-orig-cols b) "]. "
                   "A's columns (" a-cols ") must equal B's rows (" b-rows ")"))))))

;; =============================================================================
;; GPU Operations
;; =============================================================================

(defn- metal-mmul
  "Perform matrix multiplication using MPS GEMM on GPU.
   Uses original dimensions for result sizing; MPS uses padded buffers.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix a ^MetalMatrix b]
  (let [device (.-device a)
        queue (dispatch/get-queue)
        ;; Use original dimensions for logical result sizing
        a-rows (.-orig-rows a)
        a-cols (.-orig-cols a)
        b-cols (.-orig-cols b)
        ;; Create result matrix (will be padded automatically)
        c (metal/zeros a-rows b-cols :device device)
        ;; Create MPS matrix views
        mps-a (metal/get-mps-matrix a)
        mps-b (metal/get-mps-matrix b)
        mps-c (metal/get-mps-matrix c)]
    ;; Execute GPU GEMM
    (mps/gpu-gemm! device queue mps-a mps-b mps-c)
    ;; Invalidate CPU cache on result since GPU wrote to it
    (reset! (.-cache-atom ^MetalMatrix c) nil)
    c))

(defn- metal-add-cpu
  "Perform element-wise addition using CPU fallback.
   MPS doesn't have direct element-wise add - requires custom shader.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix a ^MetalMatrix b]
  (let [a-data (metal/matrix->nested-vectors a)
        b-data (metal/matrix->nested-vectors b)
        result (vec (map (fn [row-a row-b]
                           (vec (map + row-a row-b)))
                         a-data b-data))]
    (metal/->metal-matrix result :device (.-device a))))

(defn- metal-sub-cpu
  "Perform element-wise subtraction using CPU fallback.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix a ^MetalMatrix b]
  (let [a-data (metal/matrix->nested-vectors a)
        b-data (metal/matrix->nested-vectors b)
        result (vec (map (fn [row-a row-b]
                           (vec (map - row-a row-b)))
                         a-data b-data))]
    (metal/->metal-matrix result :device (.-device a))))

(defn- metal-scale-cpu
  "Scale matrix by scalar using CPU fallback.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix m ^double scalar]
  (let [data (metal/matrix->nested-vectors m)
        result (vec (map (fn [row]
                           (vec (map #(* % scalar) row)))
                         data))]
    (metal/->metal-matrix result :device (.-device m))))

(defn- metal-element-multiply-cpu
  "Element-wise multiplication using CPU fallback.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix a ^MetalMatrix b]
  (let [a-data (metal/matrix->nested-vectors a)
        b-data (metal/matrix->nested-vectors b)
        result (vec (map (fn [row-a row-b]
                           (vec (map * row-a row-b)))
                         a-data b-data))]
    (metal/->metal-matrix result :device (.-device a))))

(defn- metal-negate-cpu
  "Negate all elements using CPU fallback.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix m]
  (metal-scale-cpu m -1.0))

(defn- metal-transpose-cpu
  "Transpose matrix using CPU fallback.
   Returns a new MetalMatrix with the result."
  ^MetalMatrix [^MetalMatrix m]
  (let [data (metal/matrix->nested-vectors m)
        rows (count data)
        cols (count (first data))
        result (vec (for [j (range cols)]
                      (vec (for [i (range rows)]
                             (get-in data [i j])))))]
    (metal/->metal-matrix result :device (.-device m))))

(defn- metal-element-sum-cpu
  "Sum all elements using CPU.
   Returns the sum as a double."
  ^double [^MetalMatrix m]
  (let [data (metal/matrix->nested-vectors m)]
    (reduce + 0.0 (flatten data))))

;; =============================================================================
;; Dimension Helpers
;; =============================================================================

(defn- compute-dimensionality
  "Compute the logical dimensionality of a MetalMatrix.
   Uses original (non-padded) dimensions.
   - 0 for 1x1 (scalar-like)
   - 1 for Nx1 or 1xN (vector)
   - 2 for MxN where M>1 and N>1 (matrix)"
  ^long [^MetalMatrix m]
  ;; Use original dimensions, not padded dimensions
  (let [rows (.-orig-rows m)
        cols (.-orig-cols m)]
    (cond
      (and (== rows 1) (== cols 1)) 0
      (or (== rows 1) (== cols 1)) 1
      :else 2)))

(defn- compute-shape
  "Compute the shape vector based on logical dimensionality.
   Uses original (non-padded) dimensions."
  [^MetalMatrix m]
  ;; Use original dimensions, not padded dimensions
  (let [rows (.-orig-rows m)
        cols (.-orig-cols m)
        dim (compute-dimensionality m)]
    (case dim
      0 []
      1 (if (> rows 1) [rows] [cols])
      2 [rows cols])))

;; =============================================================================
;; Bounds Checking
;; =============================================================================

(defn- check-bounds-1d
  "Check if index is within bounds for 1D access (vector).
   Uses original (non-padded) dimensions."
  [^MetalMatrix m ^long idx]
  ;; Use original dimensions for bounds checking
  (let [rows (.-orig-rows m)
        cols (.-orig-cols m)
        size (if (== rows 1) cols rows)]
    (when (or (< idx 0) (>= idx size))
      (throw (IndexOutOfBoundsException.
              (str "Index " idx " out of bounds for vector of size " size))))))

(defn- check-bounds-2d
  "Check if (row, col) is within bounds for 2D access.
   Uses original (non-padded) dimensions."
  [^MetalMatrix m ^long row ^long col]
  ;; Use original dimensions for bounds checking
  (let [rows (.-orig-rows m)
        cols (.-orig-cols m)]
    (when (or (< row 0) (>= row rows))
      (throw (IndexOutOfBoundsException.
              (str "Row " row " out of bounds for matrix with " rows " rows"))))
    (when (or (< col 0) (>= col cols))
      (throw (IndexOutOfBoundsException.
              (str "Column " col " out of bounds for matrix with " cols " columns"))))))

;; =============================================================================
;; PImplementation Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PImplementation

  (implementation-key [m]
    :metal)

  (meta-info [m]
    {:doc "Metal GPU backend for core.matrix"
     :device-name (when-let [dev (.-device m)]
                    (try (MetalDevice/getDeviceName dev)
                         (catch Exception _ "Unknown")))})

  (construct-matrix [m data]
    (cond
      ;; Already a MetalMatrix - clone it
      (instance? MetalMatrix data)
      (clone-metal-matrix data)

      ;; Scalar value - create 1x1 matrix
      (number? data)
      (scalar->metal-matrix data)

      ;; Java primitive array (1D)
      (java-array? data)
      (let [elements (java-array->seq data)]
        (if (and (not (empty? elements))
                 (java-array? (first elements)))
          (nested-seq->metal-matrix (map java-array->seq elements))
          (vector->metal-matrix elements)))

      ;; Empty sequence
      (and (sequential? data) (empty? data))
      (metal/zeros 0 0)

      ;; 2D nested sequence
      (array-2d? data)
      (nested-seq->metal-matrix data)

      ;; 1D sequence -> column vector
      (array-1d? data)
      (vector->metal-matrix data)

      ;; Fallback
      :else
      (let [s (seq data)]
        (if (sequential? (first s))
          (nested-seq->metal-matrix s)
          (vector->metal-matrix s)))))

  (new-vector [m length]
    (metal/zeros (long length) 1))

  (new-matrix [m rows columns]
    (metal/zeros (long rows) (long columns)))

  (new-matrix-nd [m shape]
    (let [dims (vec shape)
          ndims (count dims)]
      (case ndims
        0 (metal/zeros 1 1)
        1 (metal/zeros (long (first dims)) 1)
        2 (metal/zeros (long (first dims)) (long (second dims)))
        nil)))

  (supports-dimensionality? [m dimensions]
    (contains? #{0 1 2} dimensions)))

;; =============================================================================
;; PDimensionInfo Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PDimensionInfo

  (dimensionality [m]
    (compute-dimensionality m))

  (get-shape [m]
    (compute-shape m))

  (is-scalar? [m]
    (== 0 (compute-dimensionality m)))

  (is-vector? [m]
    (== 1 (compute-dimensionality m)))

  (dimension-count [m dimension-number]
    ;; Use original dimensions for logical size
    (let [dim (long dimension-number)]
      (case dim
        0 (.-orig-rows m)
        1 (.-orig-cols m)
        (throw (IndexOutOfBoundsException.
                (str "Dimension " dim " out of bounds for 2D matrix")))))))

;; =============================================================================
;; PIndexedAccess Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PIndexedAccess

  (get-1d [m idx]
    ;; Use original dimensions for 1D access logic
    (let [idx (long idx)
          rows (.-orig-rows m)
          cols (.-orig-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        (metal/mget m 0 idx)
        (metal/mget m idx 0))))

  (get-2d [m row col]
    (let [row (long row)
          col (long col)]
      (check-bounds-2d m row col)
      (metal/mget m row col)))

  (get-nd [m indexes]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (metal/mget m 0 0)
        1 (mp/get-1d m (first indexes))
        2 (mp/get-2d m (first indexes) (second indexes))
        (throw (IllegalArgumentException.
                (str "MetalMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PIndexedSetting Protocol (Immutable)
;; =============================================================================

(extend-type MetalMatrix
  mp/PIndexedSetting

  (set-1d [m idx v]
    ;; Use original dimensions for 1D access logic
    (let [idx (long idx)
          v (double v)
          new-m (clone-metal-matrix m)
          rows (.-orig-rows new-m)
          cols (.-orig-cols new-m)]
      (check-bounds-1d new-m idx)
      (if (== rows 1)
        (metal/mset! new-m 0 idx v)
        (metal/mset! new-m idx 0 v))
      new-m))

  (set-2d [m row col v]
    (let [row (long row)
          col (long col)
          v (double v)
          new-m (clone-metal-matrix m)]
      (check-bounds-2d new-m row col)
      (metal/mset! new-m row col v)
      new-m))

  (set-nd [m indexes v]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (mp/set-2d m 0 0 v)
        1 (mp/set-1d m (first indexes) v)
        2 (mp/set-2d m (first indexes) (second indexes) v)
        (throw (IllegalArgumentException.
                (str "MetalMatrix does not support " ndims "-dimensional indexing"))))))

  (is-mutable? [m]
    true))

;; =============================================================================
;; PIndexedSettingMutable Protocol (In-place)
;; =============================================================================

(extend-type MetalMatrix
  mp/PIndexedSettingMutable

  (set-1d! [m idx v]
    ;; Use original dimensions for 1D access logic
    (let [idx (long idx)
          v (double v)
          rows (.-orig-rows m)
          cols (.-orig-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        (metal/mset! m 0 idx v)
        (metal/mset! m idx 0 v))
      m))

  (set-2d! [m row col v]
    (let [row (long row)
          col (long col)
          v (double v)]
      (check-bounds-2d m row col)
      (metal/mset! m row col v)
      m))

  (set-nd! [m indexes v]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (mp/set-2d! m 0 0 v)
        1 (mp/set-1d! m (first indexes) v)
        2 (mp/set-2d! m (first indexes) (second indexes) v)
        (throw (IllegalArgumentException.
                (str "MetalMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PMatrixCloning Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixCloning

  (clone [m]
    (clone-metal-matrix m)))

;; =============================================================================
;; PTypeInfo Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PTypeInfo

  (element-type [m]
    ;; MetalMatrix uses float32 precision
    Float/TYPE))

;; =============================================================================
;; PConversion Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PConversion

  (convert-to-nested-vectors [m]
    (let [dim (compute-dimensionality m)]
      (case dim
        ;; 0D scalar: return the single value
        0 (metal/mget m 0 0)
        ;; 1D vector: return flat vector of values
        ;; Use original dimensions for logical structure
        1 (let [rows (.-orig-rows m)
                cols (.-orig-cols m)]
            (if (== rows 1)
              ;; Row vector (1 x N)
              (vec (first (seq m)))
              ;; Column vector (N x 1)
              (mapv first (seq m))))
        ;; 2D matrix: return nested vectors
        2 (metal/matrix->nested-vectors m)))))

;; =============================================================================
;; PMatrixMultiply Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixMultiply

  (element-multiply [a b]
    (cond
      ;; MetalMatrix * MetalMatrix
      (instance? MetalMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (metal-element-multiply-cpu a b))

      ;; MetalMatrix * Scalar
      (number? b)
      (metal-scale-cpu a (double b))

      ;; MetalMatrix * other (try to convert)
      :else
      (let [b-metal (to-metal-matrix b)]
        (mp/element-multiply a b-metal))))

  (matrix-multiply [a b]
    (cond
      ;; MetalMatrix * MetalMatrix - use MPS GEMM
      (instance? MetalMatrix b)
      (do
        (ensure-multiply-compatible-shapes a b)
        (metal-mmul a b))

      ;; MetalMatrix * Scalar - delegate to scale
      (number? b)
      (mp/scale a (double b))

      ;; MetalMatrix * other (try to convert)
      :else
      (let [b-metal (to-metal-matrix b)]
        (mp/matrix-multiply a b-metal)))))

;; =============================================================================
;; PMatrixAdd Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixAdd

  (matrix-add [a b]
    (cond
      ;; MetalMatrix + MetalMatrix
      (instance? MetalMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (metal-add-cpu a b))

      ;; MetalMatrix + Scalar (broadcast)
      (number? b)
      (let [data (metal/matrix->nested-vectors a)
            scalar (double b)
            result (vec (map (fn [row]
                               (vec (map #(+ % scalar) row)))
                             data))]
        (metal/->metal-matrix result :device (.-device a)))

      ;; MetalMatrix + other (try to convert)
      :else
      (let [b-metal (to-metal-matrix b)]
        (mp/matrix-add a b-metal))))

  (matrix-sub [a b]
    (cond
      ;; MetalMatrix - MetalMatrix
      (instance? MetalMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (metal-sub-cpu a b))

      ;; MetalMatrix - Scalar
      (number? b)
      (let [data (metal/matrix->nested-vectors a)
            scalar (double b)
            result (vec (map (fn [row]
                               (vec (map #(- % scalar) row)))
                             data))]
        (metal/->metal-matrix result :device (.-device a)))

      ;; MetalMatrix - other (try to convert)
      :else
      (let [b-metal (to-metal-matrix b)]
        (mp/matrix-sub a b-metal)))))

;; =============================================================================
;; PMatrixAddMutable Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixAddMutable

  (matrix-add! [m a]
    (cond
      ;; MetalMatrix + MetalMatrix in place
      (instance? MetalMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (let [result (metal-add-cpu m a)
              result-data (metal/matrix->nested-vectors result)
              ;; Use original dimensions for iteration
              rows (.-orig-rows m)
              cols (.-orig-cols m)]
          ;; Write result back to m
          (doseq [r (range rows)
                  c (range cols)]
            (metal/mset! m r c (get-in result-data [r c])))
          m))

      ;; MetalMatrix + Scalar in place
      (number? a)
      ;; Use original dimensions for iteration
      (let [scalar (double a)
            rows (.-orig-rows m)
            cols (.-orig-cols m)]
        (doseq [r (range rows)
                c (range cols)]
          (metal/mset! m r c (+ (metal/mget m r c) scalar)))
        m)

      ;; MetalMatrix + other
      :else
      (mp/matrix-add! m (to-metal-matrix a))))

  (matrix-sub! [m a]
    (cond
      ;; MetalMatrix - MetalMatrix in place
      (instance? MetalMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (let [result (metal-sub-cpu m a)
              result-data (metal/matrix->nested-vectors result)
              ;; Use original dimensions for iteration
              rows (.-orig-rows m)
              cols (.-orig-cols m)]
          (doseq [r (range rows)
                  c (range cols)]
            (metal/mset! m r c (get-in result-data [r c])))
          m))

      ;; MetalMatrix - Scalar in place
      (number? a)
      ;; Use original dimensions for iteration
      (let [scalar (double a)
            rows (.-orig-rows m)
            cols (.-orig-cols m)]
        (doseq [r (range rows)
                c (range cols)]
          (metal/mset! m r c (- (metal/mget m r c) scalar)))
        m)

      ;; MetalMatrix - other
      :else
      (mp/matrix-sub! m (to-metal-matrix a)))))

;; =============================================================================
;; PMatrixScaling Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixScaling

  (scale [m a]
    (metal-scale-cpu m (double a)))

  (pre-scale [m a]
    ;; Scalar multiplication is commutative
    (mp/scale m a)))

;; =============================================================================
;; PMatrixMutableScaling Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixMutableScaling

  (scale! [m a]
    (let [scalar (double a)
          rows (.-orig-rows m)
          cols (.-orig-cols m)]
      (doseq [r (range rows)
              c (range cols)]
        (metal/mset! m r c (* (metal/mget m r c) scalar)))
      m)))

;; =============================================================================
;; PSummable Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PSummable

  (element-sum [m]
    (metal-element-sum-cpu m)))

;; =============================================================================
;; PTranspose Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PTranspose

  (transpose [m]
    (metal-transpose-cpu m)))

;; =============================================================================
;; PNegation Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PNegation

  (negate [m]
    (metal-negate-cpu m)))

;; =============================================================================
;; PMatrixDivide Protocol (Element-wise)
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixDivide

  (element-divide
    ([m]
     ;; Unary: compute reciprocal of each element (1 / m)
     (let [data (metal/matrix->nested-vectors m)
           result (vec (map (fn [row]
                              (vec (map #(/ 1.0 %) row)))
                            data))]
       (metal/->metal-matrix result :device (.-device m))))

    ([a b]
     (cond
       ;; MetalMatrix / MetalMatrix
       (instance? MetalMatrix b)
       (do
         (ensure-compatible-shapes a b)
         (let [a-data (metal/matrix->nested-vectors a)
               b-data (metal/matrix->nested-vectors b)
               result (vec (map (fn [row-a row-b]
                                  (vec (map / row-a row-b)))
                                a-data b-data))]
           (metal/->metal-matrix result :device (.-device a))))

       ;; MetalMatrix / Scalar
       (number? b)
       (metal-scale-cpu a (/ 1.0 (double b)))

       ;; MetalMatrix / other
       :else
       (mp/element-divide a (to-metal-matrix b))))))

;; =============================================================================
;; PMatrixProducts Protocol (inner/outer product)
;; =============================================================================

(defn- is-vector?
  "Check if a MetalMatrix is a vector (row or column)."
  [^MetalMatrix m]
  (or (== 1 (.-orig-rows m))
      (== 1 (.-orig-cols m))))

(defn- vector-length
  "Get the length of a vector (row or column)."
  ^long [^MetalMatrix m]
  (* (.-orig-rows m) (.-orig-cols m)))

(extend-type MetalMatrix
  mp/PMatrixProducts

  (inner-product [a b]
    (cond
      (instance? MetalMatrix b)
      (do
        (let [a-len (vector-length a)
              b-len (vector-length b)]
          (when-not (== a-len b-len)
            (throw (IllegalArgumentException.
                    (str "Inner product requires arrays with same number of elements: "
                         a-len " vs " b-len)))))
        ;; Compute dot product
        (let [a-data (flatten (metal/matrix->nested-vectors a))
              b-data (flatten (metal/matrix->nested-vectors b))]
          (reduce + 0.0 (map * a-data b-data))))

      (number? b)
      (* (metal-element-sum-cpu a) (double b))

      :else
      (mp/inner-product a (to-metal-matrix b))))

  (outer-product [a b]
    (cond
      (instance? MetalMatrix b)
      (let [a-data (vec (flatten (metal/matrix->nested-vectors a)))
            b-data (vec (flatten (metal/matrix->nested-vectors b)))
            m (count a-data)
            n (count b-data)
            result (vec (for [i (range m)]
                          (vec (for [j (range n)]
                                 (* (nth a-data i) (nth b-data j))))))]
        (metal/->metal-matrix result :device (.-device a)))

      (number? b)
      (mp/scale a (double b))

      :else
      (mp/outer-product a (to-metal-matrix b)))))

;; =============================================================================
;; PMatrixEquality Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PMatrixEquality

  (matrix-equals [a b]
    (cond
      (instance? MetalMatrix b)
      (let [^MetalMatrix bm b]
        (and (== (.-orig-rows a) (.-orig-rows bm))
             (== (.-orig-cols a) (.-orig-cols bm))
             (= (metal/matrix->nested-vectors a)
                (metal/matrix->nested-vectors bm))))

      :else
      (let [b-data (mp/convert-to-nested-vectors b)
            a-data (mp/convert-to-nested-vectors a)]
        (= a-data b-data)))))

;; =============================================================================
;; PDoubleArrayOutput Protocol
;; =============================================================================

(extend-type MetalMatrix
  mp/PDoubleArrayOutput

  (to-double-array [m]
    (double-array (flatten (metal/matrix->nested-vectors m))))

  (as-double-array [m]
    ;; Cannot return mutable view of GPU memory as double array
    nil))

;; =============================================================================
;; PZeroDimensionAccess Protocol (for 0D/scalar access)
;; =============================================================================

(extend-type MetalMatrix
  mp/PZeroDimensionAccess

  (get-0d [m]
    (metal/mget m 0 0))

  (set-0d! [m value]
    (metal/mset! m 0 0 (double value))
    m))

;; =============================================================================
;; Number Support for MetalMatrix operations
;; =============================================================================
;; Extend Number to handle MetalMatrix on the right side of operations

(extend-type Number
  mp/PMatrixScaling
  (scale [a b]
    (if (instance? MetalMatrix b)
      (mp/scale b (double a))
      (* (double a) (double b))))
  (pre-scale [a b]
    (mp/scale a b)))
