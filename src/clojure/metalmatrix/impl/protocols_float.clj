(ns metalmatrix.impl.protocols-float
  "Protocol implementations for AccelerateFloatMatrix (single-precision).

   This namespace extends all core.matrix protocols for AccelerateFloatMatrix,
   providing single-precision (float32) support for the Accelerate backend.

   Phase 1 Protocols (core.matrix basics):
   - PImplementation - implementation-key returns :accelerate-float
   - PDimensionInfo - shape, dimensionality queries
   - PIndexedAccess - element access
   - PIndexedSetting / PIndexedSettingMutable - element mutation
   - PMatrixCloning - clone with independent memory
   - PTypeInfo - element-type returns Float/TYPE
   - PConversion - convert to nested vectors

   Phase 2 Protocols (arithmetic operations):
   - PMatrixMultiply / PMatrixAdd / PMatrixScaling - arithmetic using sgemm/sgemv
   - PTranspose - transpose
   - PNegation - negate
   - PMatrixEquality - equality with float tolerance
   - PSummable - element-sum
   - PMatrixProducts - inner/outer product

   Phase 3 Protocols (linear algebra):
   - PLUDecomposition, PQRDecomposition, PCholeskyDecomposition
   - PSVDDecomposition, PEigenDecomposition
   - PSolveLinear, PLeastSquares
   - PMatrixOps - trace, determinant, inverse
   - PNorm - matrix norms

   Type Coercion:
   - Implements PCoercion for cross-type operations
   - float -> double is widening (promoted to double for mixed operations)
   - float -> complex is widening (promoted to complex for mixed operations)"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.impl.base :as double-base]
            [metalmatrix.impl.complex :as complex-base]
            [metalmatrix.native.lapack-float :as lapack])
  (:import (metalmatrix.impl.float AccelerateFloatMatrix)
           (metalmatrix.impl.base AccelerateMatrix)
           (metalmatrix.impl.complex AccelerateComplexMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout ValueLayout$OfFloat)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Memory Layout Constants
;; =============================================================================

(def ^:private ^ValueLayout$OfFloat float-layout
  "The memory layout for a 32-bit float value."
  ValueLayout/JAVA_FLOAT)

(def ^:private ^ValueLayout int-layout
  "The memory layout for a 32-bit int value."
  ValueLayout/JAVA_INT)

;; =============================================================================
;; CBLAS Constants
;; =============================================================================

(def ^:private ^:const CblasColMajor (int 102))
(def ^:private ^:const CblasNoTrans (int 111))
(def ^:private ^:const CblasTrans (int 112))

;; =============================================================================
;; Internal Helper Functions
;; =============================================================================

(defn- scalar->matrix
  "Convert a scalar value to a 1x1 AccelerateFloatMatrix."
  [x]
  (float-base/->accelerate-float-matrix [[(float x)]]))

(defn- vector->matrix
  "Convert a 1D sequence to a column vector (n x 1 matrix)."
  [data]
  (let [elements (vec data)]
    (float-base/->accelerate-float-matrix (mapv vector elements))))

(defn- nested-seq->matrix
  "Convert nested sequences (2D data) to an AccelerateFloatMatrix."
  [data]
  (float-base/->accelerate-float-matrix data))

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

(defn- compute-dimensionality
  "Compute the logical dimensionality of an AccelerateFloatMatrix.
   - 0 for 1x1 (scalar-like)
   - 1 for Nx1 or 1xN (vector)
   - 2 for MxN where M>1 and N>1 (matrix)"
  ^long [^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (cond
      (and (== rows 1) (== cols 1)) 0
      (or (== rows 1) (== cols 1)) 1
      :else 2)))

(defn- compute-shape
  "Compute the shape vector based on logical dimensionality."
  [^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        dim (compute-dimensionality m)]
    (case dim
      0 []
      1 (if (> rows 1) [rows] [cols])
      2 [rows cols])))

(defn- check-bounds-1d
  "Check if index is within bounds for 1D access."
  [^AccelerateFloatMatrix m ^long idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        size (if (== rows 1) cols rows)]
    (when (or (< idx 0) (>= idx size))
      (throw (IndexOutOfBoundsException.
              (str "Index " idx " out of bounds for vector of size " size))))))

(defn- check-bounds-2d
  "Check if (row, col) is within bounds for 2D access."
  [^AccelerateFloatMatrix m ^long row ^long col]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (or (< row 0) (>= row rows))
      (throw (IndexOutOfBoundsException.
              (str "Row " row " out of bounds for matrix with " rows " rows"))))
    (when (or (< col 0) (>= col cols))
      (throw (IndexOutOfBoundsException.
              (str "Column " col " out of bounds for matrix with " cols " columns"))))))

(defn- clone-matrix-simple
  "Create an independent copy of an AccelerateFloatMatrix."
  [^AccelerateFloatMatrix m]
  (float-base/->accelerate-float-matrix (float-base/matrix->nested-vectors m)))

(defn- clone-matrix-native
  "Create an independent copy using native memory copy."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        src-data ^MemorySegment (.-data m)
        byte-size (.byteSize src-data)
        new-arena (Arena/ofShared)
        new-data (.allocate new-arena byte-size (.byteAlignment float-layout))]
    (MemorySegment/copy src-data 0 new-data 0 byte-size)
    (AccelerateFloatMatrix. new-data rows cols stride new-arena column-major?)))

(defn- matrix-element-count
  "Return the total number of elements in a matrix."
  ^long [^AccelerateFloatMatrix m]
  (* (.-rows m) (.-cols m)))

(defn- ensure-compatible-shapes
  "Check that two matrices have the same shape."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [a-rows (.-rows a)
        a-cols (.-cols a)
        b-rows (.-rows b)
        b-cols (.-cols b)]
    (when-not (and (== a-rows b-rows) (== a-cols b-cols))
      (throw (IllegalArgumentException.
              (str "Matrix shapes do not match: [" a-rows " " a-cols "] vs ["
                   b-rows " " b-cols "]"))))))

(defn- ensure-multiply-compatible-shapes
  "Check that matrices A and B are compatible for multiplication."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [a-cols (.-cols a)
        b-rows (.-rows b)]
    (when-not (== a-cols b-rows)
      (throw (IllegalArgumentException.
              (str "Matrix dimensions incompatible for multiplication: "
                   "A is [" (.-rows a) " " a-cols "], "
                   "B is [" b-rows " " (.-cols b) "]. "
                   "A's columns (" a-cols ") must equal B's rows (" b-rows ")"))))))

(defn- to-accelerate-float-matrix
  "Convert value to AccelerateFloatMatrix if it isn't already.
   Note: For AccelerateMatrix (double) and AccelerateComplexMatrix, this is a
   narrowing conversion that may lose precision. For mixed-type operations,
   prefer promoting to the wider type instead."
  [x]
  (cond
    (instance? AccelerateFloatMatrix x) x
    (number? x) (float-base/->accelerate-float-matrix [[(float x)]])
    ;; Narrowing from double - loses precision
    (instance? AccelerateMatrix x)
    (let [m ^AccelerateMatrix x
          rows (.-rows m)
          cols (.-cols m)
          data (vec (for [i (range rows)]
                      (vec (for [j (range cols)]
                             (float (double-base/mget m i j))))))]
      (float-base/->accelerate-float-matrix data))
    ;; Narrowing from complex - loses imaginary part and precision
    (instance? AccelerateComplexMatrix x)
    (let [m ^AccelerateComplexMatrix x
          rows (.-rows m)
          cols (.-cols m)
          data (vec (for [i (range rows)]
                      (vec (for [j (range cols)]
                             (float (complex-base/mget-real m i j))))))]
      (float-base/->accelerate-float-matrix data))
    :else (float-base/->accelerate-float-matrix x)))

;; =============================================================================
;; Cross-Type Operation Helpers
;; =============================================================================

(defn- requires-type-promotion?
  "Check if the second operand requires promoting the operation to a wider type.
   Returns true if b is AccelerateMatrix (double) or AccelerateComplexMatrix."
  [b]
  (or (instance? AccelerateMatrix b)
      (instance? AccelerateComplexMatrix b)))

;; =============================================================================
;; PImplementation Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PImplementation

  (implementation-key [m]
    :accelerate-float)

  (meta-info [m]
    {:doc "Apple Accelerate backend for core.matrix (single-precision float)"})

  (construct-matrix [m data]
    (cond
      (instance? AccelerateFloatMatrix data)
      (float-base/->accelerate-float-matrix (float-base/matrix->nested-vectors data))

      (number? data)
      (scalar->matrix data)

      (java-array? data)
      (let [elements (java-array->seq data)]
        (if (and (not (empty? elements))
                 (java-array? (first elements)))
          (nested-seq->matrix (map java-array->seq elements))
          (vector->matrix elements)))

      (and (sequential? data) (empty? data))
      (float-base/zeros 0 0)

      (array-2d? data)
      (nested-seq->matrix data)

      (array-1d? data)
      (vector->matrix data)

      :else
      (let [s (seq data)]
        (if (sequential? (first s))
          (nested-seq->matrix s)
          (vector->matrix s)))))

  (new-vector [m length]
    (float-base/zeros (long length) 1))

  (new-matrix [m rows columns]
    (float-base/zeros (long rows) (long columns)))

  (new-matrix-nd [m shape]
    (let [dims (vec shape)
          ndims (count dims)]
      (case ndims
        0 (float-base/zeros 1 1)
        1 (float-base/zeros (long (first dims)) 1)
        2 (float-base/zeros (long (first dims)) (long (second dims)))
        nil)))

  (supports-dimensionality? [m dimensions]
    (contains? #{0 1 2} dimensions)))

;; =============================================================================
;; PDimensionInfo Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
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
    (let [dim (long dimension-number)]
      (case dim
        0 (.-rows m)
        1 (.-cols m)
        (throw (IndexOutOfBoundsException.
                (str "Dimension " dim " out of bounds for 2D matrix")))))))

;; =============================================================================
;; PIndexedAccess Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PIndexedAccess

  (get-1d [m idx]
    (let [idx (long idx)
          rows (.-rows m)
          cols (.-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        (float-base/mget m 0 idx)
        (float-base/mget m idx 0))))

  (get-2d [m row col]
    (let [row (long row)
          col (long col)]
      (check-bounds-2d m row col)
      (float-base/mget m row col)))

  (get-nd [m indexes]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (float-base/mget m 0 0)
        1 (mp/get-1d m (first indexes))
        2 (mp/get-2d m (first indexes) (second indexes))
        (throw (IllegalArgumentException.
                (str "AccelerateFloatMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PIndexedSetting Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PIndexedSetting

  (set-1d [m idx v]
    (let [idx (long idx)
          v (float v)
          new-m (clone-matrix-simple m)
          rows (.-rows new-m)
          cols (.-cols new-m)]
      (check-bounds-1d new-m idx)
      (if (== rows 1)
        (float-base/mset! new-m 0 idx v)
        (float-base/mset! new-m idx 0 v))
      new-m))

  (set-2d [m row col v]
    (let [row (long row)
          col (long col)
          v (float v)
          new-m (clone-matrix-simple m)]
      (check-bounds-2d new-m row col)
      (float-base/mset! new-m row col v)
      new-m))

  (set-nd [m indexes v]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (mp/set-2d m 0 0 v)
        1 (mp/set-1d m (first indexes) v)
        2 (mp/set-2d m (first indexes) (second indexes) v)
        (throw (IllegalArgumentException.
                (str "AccelerateFloatMatrix does not support " ndims "-dimensional indexing"))))))

  (is-mutable? [m]
    true))

;; =============================================================================
;; PIndexedSettingMutable Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PIndexedSettingMutable

  (set-1d! [m idx v]
    (let [idx (long idx)
          v (float v)
          rows (.-rows m)
          cols (.-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        (float-base/mset! m 0 idx v)
        (float-base/mset! m idx 0 v))
      m))

  (set-2d! [m row col v]
    (let [row (long row)
          col (long col)
          v (float v)]
      (check-bounds-2d m row col)
      (float-base/mset! m row col v)
      m))

  (set-nd! [m indexes v]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (mp/set-2d! m 0 0 v)
        1 (mp/set-1d! m (first indexes) v)
        2 (mp/set-2d! m (first indexes) (second indexes) v)
        (throw (IllegalArgumentException.
                (str "AccelerateFloatMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PMatrixCloning Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMatrixCloning

  (clone [m]
    (clone-matrix-native m)))

;; =============================================================================
;; PTypeInfo Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PTypeInfo

  (element-type [m]
    Float/TYPE))

;; =============================================================================
;; PConversion Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PConversion

  (convert-to-nested-vectors [m]
    (let [dim (compute-dimensionality m)]
      (case dim
        0 (float-base/mget m 0 0)
        1 (let [rows (.-rows m)
                cols (.-cols m)]
            (if (== rows 1)
              (vec (first (seq m)))
              (mapv first (seq m))))
        2 (float-base/matrix->nested-vectors m)))))

;; =============================================================================
;; BLAS Operations Helpers
;; =============================================================================

(defn- add-matrices!
  "Add matrix a to matrix b in place: b = a + b using cblas_saxpy."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [n (int (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callSaxpy n (float 1.0) a-data 1 b-data 1))
  b)

(defn- subtract-from-matrix!
  "Subtract matrix b from matrix a in place: a = a - b."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [n (int (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callSaxpy n (float -1.0) b-data 1 a-data 1))
  a)

(defn- scale-matrix!
  "Scale all elements of a matrix in-place by a scalar using cblas_sscal."
  [^AccelerateFloatMatrix m alpha]
  (let [n (int (matrix-element-count m))
        data ^MemorySegment (.-data m)
        alpha-f (float alpha)]
    (MethodHandles/callSscal n alpha-f data 1))
  m)

(defn- add-scalar-to-matrix
  "Add a scalar value to every element of the matrix."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix m scalar]
  (let [result (clone-matrix-native m)
        n (matrix-element-count m)
        data ^MemorySegment (.-data result)
        scalar-f (float scalar)]
    (dotimes [i n]
      (.setAtIndex data float-layout i
                   (+ (.getAtIndex data float-layout i) scalar-f)))
    result))

(defn- subtract-scalar-from-matrix
  "Subtract a scalar value from every element of the matrix."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix m scalar]
  (add-scalar-to-matrix m (- (float scalar))))

(defn- subtract-matrix-from-scalar
  "Subtract every element of the matrix from a scalar value."
  ^AccelerateFloatMatrix [scalar ^AccelerateFloatMatrix m]
  (let [result (clone-matrix-native m)
        n (matrix-element-count m)
        data ^MemorySegment (.-data result)
        scalar-f (float scalar)]
    (dotimes [i n]
      (.setAtIndex data float-layout i
                   (- scalar-f (.getAtIndex data float-layout i))))
    result))

(defn- multiply-matrix-by-scalar
  "Multiply every element of the matrix by a scalar value."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix m scalar]
  (let [result (clone-matrix-native m)]
    (scale-matrix! result (float scalar))))

(defn- matrix-multiply-native!
  "Perform matrix multiplication C = A * B using cblas_sgemm."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b ^AccelerateFloatMatrix c]
  (let [m (int (.-rows a))
        n (int (.-cols b))
        k (int (.-cols a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        c-data ^MemorySegment (.-data c)
        lda (int (.-stride a))
        ldb (int (.-stride b))
        ldc (int (.-stride c))]
    (MethodHandles/callSgemm CblasColMajor CblasNoTrans CblasNoTrans
                             m n k
                             (float 1.0) a-data lda
                             b-data ldb
                             (float 0.0) c-data ldc))
  c)

;; =============================================================================
;; PMatrixAdd Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMatrixAdd

  (matrix-add [a b]
    (cond
      ;; Same type - use float arithmetic
      (instance? AccelerateFloatMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (let [result (clone-matrix-native b)]
          (add-matrices! a result)))

      ;; Scalar - broadcast to all elements
      (number? b)
      (add-scalar-to-matrix a (float b))

      ;; Cross-type: float + double -> double (promote float to double)
      (instance? AccelerateMatrix b)
      (let [a-promoted (double-base/->accelerate-matrix (float-base/matrix->nested-vectors a))]
        (mp/matrix-add a-promoted b))

      ;; Cross-type: float + complex -> complex (promote float to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (float-base/matrix->nested-vectors a))]
        (mp/matrix-add a-promoted b))

      ;; Other types - try to convert to float
      :else
      (let [b-matrix (to-accelerate-float-matrix b)]
        (mp/matrix-add a b-matrix))))

  (matrix-sub [a b]
    (cond
      ;; Same type - use float arithmetic
      (instance? AccelerateFloatMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (let [result (clone-matrix-native a)]
          (subtract-from-matrix! result b)))

      ;; Scalar - subtract from all elements
      (number? b)
      (subtract-scalar-from-matrix a (float b))

      ;; Cross-type: float - double -> double (promote float to double)
      (instance? AccelerateMatrix b)
      (let [a-promoted (double-base/->accelerate-matrix (float-base/matrix->nested-vectors a))]
        (mp/matrix-sub a-promoted b))

      ;; Cross-type: float - complex -> complex (promote float to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (float-base/matrix->nested-vectors a))]
        (mp/matrix-sub a-promoted b))

      ;; Other types - try to convert to float
      :else
      (let [b-matrix (to-accelerate-float-matrix b)]
        (mp/matrix-sub a b-matrix)))))

;; =============================================================================
;; PMatrixAddMutable Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMatrixAddMutable

  (matrix-add! [m a]
    (cond
      (instance? AccelerateFloatMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (add-matrices! a m))

      (number? a)
      (let [n (matrix-element-count m)
            data ^MemorySegment (.-data m)
            scalar (float a)]
        (dotimes [i n]
          (.setAtIndex data float-layout i
                       (+ (.getAtIndex data float-layout i) scalar)))
        m)

      :else
      (let [a-matrix (to-accelerate-float-matrix a)]
        (mp/matrix-add! m a-matrix))))

  (matrix-sub! [m a]
    (cond
      (instance? AccelerateFloatMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (subtract-from-matrix! m a))

      (number? a)
      (let [n (matrix-element-count m)
            data ^MemorySegment (.-data m)
            scalar (float a)]
        (dotimes [i n]
          (.setAtIndex data float-layout i
                       (- (.getAtIndex data float-layout i) scalar)))
        m)

      :else
      (let [a-matrix (to-accelerate-float-matrix a)]
        (mp/matrix-sub! m a-matrix)))))

;; =============================================================================
;; PMatrixScaling Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMatrixScaling

  (scale [m a]
    (let [result (clone-matrix-native m)]
      (scale-matrix! result (float a))))

  (pre-scale [m a]
    (mp/scale m a)))

;; =============================================================================
;; PMatrixMutableScaling Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMatrixMutableScaling

  (scale! [m a]
    (scale-matrix! m (float a))))

;; =============================================================================
;; PMatrixMultiply Protocol
;; =============================================================================

(defn- element-multiply-matrices!
  "Element-wise multiply matrices."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b ^AccelerateFloatMatrix c]
  (let [n (long (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        c-data ^MemorySegment (.-data c)]
    ;; No vDSP float version available, do element-wise
    (dotimes [i n]
      (.setAtIndex c-data float-layout i
                   (* (.getAtIndex a-data float-layout i)
                      (.getAtIndex b-data float-layout i)))))
  c)

(extend-type AccelerateFloatMatrix
  mp/PMatrixMultiply

  (element-multiply [a b]
    (cond
      ;; Same type - use float arithmetic
      (instance? AccelerateFloatMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (let [result (clone-matrix-native a)]
          (element-multiply-matrices! a b result)))

      ;; Scalar - broadcast to all elements
      (number? b)
      (multiply-matrix-by-scalar a (float b))

      ;; Cross-type: float * double -> double (promote float to double)
      (instance? AccelerateMatrix b)
      (let [a-promoted (double-base/->accelerate-matrix (float-base/matrix->nested-vectors a))]
        (mp/element-multiply a-promoted b))

      ;; Cross-type: float * complex -> complex (promote float to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (float-base/matrix->nested-vectors a))]
        (mp/element-multiply a-promoted b))

      ;; Other types - try to convert to float
      :else
      (let [b-matrix (to-accelerate-float-matrix b)]
        (mp/element-multiply a b-matrix))))

  (matrix-multiply [a b]
    (cond
      ;; Same type - use float BLAS
      (instance? AccelerateFloatMatrix b)
      (do
        (ensure-multiply-compatible-shapes a b)
        (let [m (.-rows a)
              n (.-cols b)
              result (float-base/zeros m n :column-major? true)]
          (matrix-multiply-native! a b result)))

      ;; Scalar - delegate to scale
      (number? b)
      (mp/scale a (float b))

      ;; Cross-type: float @ double -> double (promote float to double)
      (instance? AccelerateMatrix b)
      (let [a-promoted (double-base/->accelerate-matrix (float-base/matrix->nested-vectors a))]
        (mp/matrix-multiply a-promoted b))

      ;; Cross-type: float @ complex -> complex (promote float to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (float-base/matrix->nested-vectors a))]
        (mp/matrix-multiply a-promoted b))

      ;; Other types - try to convert to float
      :else
      (let [b-matrix (to-accelerate-float-matrix b)]
        (mp/matrix-multiply a b-matrix)))))

;; =============================================================================
;; PMatrixDivide Protocol
;; =============================================================================

(defn- element-divide-matrices!
  "Element-wise divide matrix a by matrix b."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b ^AccelerateFloatMatrix c]
  (let [n (long (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        c-data ^MemorySegment (.-data c)]
    (dotimes [i n]
      (.setAtIndex c-data float-layout i
                   (/ (.getAtIndex a-data float-layout i)
                      (.getAtIndex b-data float-layout i)))))
  c)

(defn- divide-matrix-by-scalar
  "Divide every element of the matrix by a scalar value."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix m scalar]
  (let [result (clone-matrix-native m)]
    (scale-matrix! result (/ (float 1.0) (float scalar)))))

(defn- divide-scalar-by-matrix
  "Divide a scalar value by every element of the matrix."
  ^AccelerateFloatMatrix [scalar ^AccelerateFloatMatrix m]
  (let [result (clone-matrix-native m)
        n (matrix-element-count m)
        data ^MemorySegment (.-data result)
        scalar-f (float scalar)]
    (dotimes [i n]
      (.setAtIndex data float-layout i
                   (/ scalar-f (.getAtIndex data float-layout i))))
    result))

(extend-type AccelerateFloatMatrix
  mp/PMatrixDivide

  (element-divide
    ([m]
     (divide-scalar-by-matrix (float 1.0) m))
    ([a b]
     (cond
       (instance? AccelerateFloatMatrix b)
       (do
         (ensure-compatible-shapes a b)
         (let [result (clone-matrix-native a)]
           (element-divide-matrices! a b result)))

       (number? b)
       (divide-matrix-by-scalar a (float b))

       :else
       (let [b-matrix (to-accelerate-float-matrix b)]
         (mp/element-divide a b-matrix))))))

;; =============================================================================
;; PMatrixProducts Protocol
;; =============================================================================

(defn- vector-length
  "Get the length of a vector (row or column)."
  ^long [^AccelerateFloatMatrix m]
  (* (.-rows m) (.-cols m)))

(defn- inner-product-native
  "Compute the inner product (dot product) using cblas_sdot."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [n (int (vector-length a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callSdot n a-data 1 b-data 1)))

(defn- outer-product-native
  "Compute the outer product using cblas_sger."
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix x ^AccelerateFloatMatrix y]
  (let [m (int (vector-length x))
        n (int (vector-length y))
        result (float-base/zeros m n :column-major? true)
        x-data ^MemorySegment (.-data x)
        y-data ^MemorySegment (.-data y)
        result-data ^MemorySegment (.-data result)
        lda (int m)]
    ;; cblas_sger is not directly available, do element-wise
    (dotimes [i m]
      (let [xi (.getAtIndex x-data float-layout i)]
        (dotimes [j n]
          (let [yj (.getAtIndex y-data float-layout j)
                idx (+ i (* j m))]
            (.setAtIndex result-data float-layout idx (* xi yj))))))
    result))

(extend-type AccelerateFloatMatrix
  mp/PMatrixProducts

  (inner-product [a b]
    (cond
      (instance? AccelerateFloatMatrix b)
      (do
        (let [a-len (vector-length a)
              b-len (vector-length b)]
          (when-not (== a-len b-len)
            (throw (IllegalArgumentException.
                    (str "Inner product requires arrays with same number of elements: "
                         a-len " vs " b-len)))))
        (double (inner-product-native a b)))

      (number? b)
      (let [n (vector-length a)
            data ^MemorySegment (.-data a)
            sum (loop [i 0 acc (float 0.0)]
                  (if (< i n)
                    (recur (inc i) (+ acc (.getAtIndex data float-layout i)))
                    acc))]
        (* (double sum) (double b)))

      :else
      (mp/inner-product a (to-accelerate-float-matrix b))))

  (outer-product [a b]
    (cond
      (instance? AccelerateFloatMatrix b)
      (outer-product-native a b)

      (number? b)
      (mp/scale a (float b))

      :else
      (mp/outer-product a (to-accelerate-float-matrix b)))))

;; =============================================================================
;; PTranspose Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PTranspose

  (transpose [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (cond
        (and (== rows 1) (== cols 1))
        (float-base/->accelerate-float-matrix [[(float-base/mget m 0 0)]])

        (== rows 1)
        (let [elements (vec (for [j (range cols)]
                              [(float-base/mget m 0 j)]))]
          (float-base/->accelerate-float-matrix elements))

        (== cols 1)
        (let [elements [(vec (for [i (range rows)]
                               (float-base/mget m i 0)))]]
          (float-base/->accelerate-float-matrix elements))

        :else
        (let [transposed-data (vec (for [i (range cols)]
                                     (vec (for [j (range rows)]
                                            (float-base/mget m j i)))))]
          (float-base/->accelerate-float-matrix transposed-data))))))

;; =============================================================================
;; PReshaping Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PReshaping

  (reshape [m shape]
    (let [old-rows (.-rows m)
          old-cols (.-cols m)
          old-size (* old-rows old-cols)
          new-shape (vec shape)
          new-size (apply * new-shape)]
      (when (not= old-size new-size)
        (throw (ex-info "Cannot reshape: element count mismatch"
                        {:old-shape [old-rows old-cols]
                         :new-shape new-shape})))
      (cond
        (= 1 (count new-shape))
        (let [n (first new-shape)
              elements [(vec (for [i (range old-rows)
                                   j (range old-cols)]
                               (float-base/mget m i j)))]]
          (float-base/->accelerate-float-matrix elements))

        (= 2 (count new-shape))
        (let [[new-rows new-cols] new-shape
              flat-elements (for [i (range old-rows)
                                  j (range old-cols)]
                              (float-base/mget m i j))
              new-data (vec (for [i (range new-rows)]
                              (vec (take new-cols
                                         (drop (* i new-cols) flat-elements)))))]
          (float-base/->accelerate-float-matrix new-data))

        :else
        (throw (ex-info "Reshape to dimensions > 2 not yet supported"
                        {:new-shape new-shape}))))))

;; =============================================================================
;; PNegation Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PNegation

  (negate [m]
    (let [result (clone-matrix-native m)]
      (scale-matrix! result (float -1.0)))))

;; =============================================================================
;; PMatrixEquality Protocol
;; =============================================================================

(def ^:private ^:const float-epsilon 1e-5)

(defn- shapes-match?
  "Check if two matrices have the same shape."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (and (== (.-rows a) (.-rows b))
       (== (.-cols a) (.-cols b))))

(defn- elements-equal?
  "Check if all elements are approximately equal within float tolerance."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)]
    (loop [i 0]
      (if (>= i rows)
        true
        (let [row-equal? (loop [j 0]
                           (if (>= j cols)
                             true
                             (let [diff (Math/abs (- (float-base/mget a i j)
                                                     (float-base/mget b i j)))]
                               (if (<= diff float-epsilon)
                                 (recur (inc j))
                                 false))))]
          (if row-equal?
            (recur (inc i))
            false))))))

(defn- coerce-to-float-matrix
  "Attempt to coerce a value to AccelerateFloatMatrix."
  [x]
  (cond
    (instance? AccelerateFloatMatrix x) x
    (and (sequential? x) (every? sequential? x))
    (try
      (float-base/->accelerate-float-matrix (vec (map vec x)))
      (catch Exception _ nil))
    (sequential? x)
    (try
      (float-base/->accelerate-float-matrix [(vec x)])
      (catch Exception _ nil))
    :else nil))

(extend-type AccelerateFloatMatrix
  mp/PMatrixEquality
  (matrix-equals [a b]
    (if (instance? AccelerateFloatMatrix b)
      (and (shapes-match? a b)
           (elements-equal? a b))
      (if-let [b-matrix (coerce-to-float-matrix b)]
        (try
          (and (shapes-match? a b-matrix)
               (elements-equal? a b-matrix))
          (finally
            (.close b-matrix)))
        false))))

;; =============================================================================
;; PMatrixEqualityEpsilon Protocol
;; =============================================================================

(defn- elements-equal-epsilon?
  "Check if all elements are equal within epsilon tolerance."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b ^double eps]
  (let [rows (.-rows a)
        cols (.-cols a)]
    (loop [i 0]
      (if (>= i rows)
        true
        (let [row-equal? (loop [j 0]
                           (if (>= j cols)
                             true
                             (let [diff (Math/abs (- (double (float-base/mget a i j))
                                                     (double (float-base/mget b i j))))]
                               (if (<= diff eps)
                                 (recur (inc j))
                                 false))))]
          (if row-equal?
            (recur (inc i))
            false))))))

(extend-type AccelerateFloatMatrix
  mp/PMatrixEqualityEpsilon
  (matrix-equals-epsilon [a b eps]
    (let [eps (double eps)]
      (if (instance? AccelerateFloatMatrix b)
        (and (shapes-match? a b)
             (elements-equal-epsilon? a b eps))
        (if-let [b-matrix (coerce-to-float-matrix b)]
          (try
            (and (shapes-match? a b-matrix)
                 (elements-equal-epsilon? a b-matrix eps))
            (finally
              (.close b-matrix)))
          false)))))

;; =============================================================================
;; PSummable Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PSummable
  (element-sum [m]
    (let [rows (.-rows m)
          cols (.-cols m)
          n (long (* rows cols))
          data ^MemorySegment (.-data m)]
      ;; Fallback to manual sum for floats
      (double
       (reduce + (float 0.0) (for [i (range n)]
                               (.getAtIndex data float-layout i)))))))

;; =============================================================================
;; PElementMinMax Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PElementMinMax
  (element-min [m]
    (let [rows (.-rows m)
          cols (.-cols m)
          data ^MemorySegment (.-data m)]
      (double
       (reduce min (for [i (range rows)
                         j (range cols)]
                     (float-base/mget m i j))))))
  (element-max [m]
    (let [rows (.-rows m)
          cols (.-cols m)
          data ^MemorySegment (.-data m)]
      (double
       (reduce max (for [i (range rows)
                         j (range cols)]
                     (float-base/mget m i j)))))))

;; =============================================================================
;; PFunctionalOperations Protocol
;; =============================================================================

(defn- element-seq-impl
  "Return a lazy sequence of all elements in row-major order."
  [^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (and (pos? rows) (pos? cols))
      (for [i (range rows)
            j (range cols)]
        (float-base/mget m i j)))))

(defn- element-map-impl
  "Apply function f to each element, returning a new matrix."
  ^AccelerateFloatMatrix [f ^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        column-major? (.-column-major? m)
        result (float-base/zeros rows cols :column-major? column-major?)
        result-data ^MemorySegment (.-data result)
        result-stride (.-stride result)
        result-column-major? (.-column-major? result)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [val (float-base/mget m i j)
              new-val (float (f val))
              idx (if result-column-major?
                    (+ (* j result-stride) i)
                    (+ (* i result-stride) j))]
          (.setAtIndex result-data float-layout idx new-val))))
    result))

(extend-type AccelerateFloatMatrix
  mp/PFunctionalOperations

  (element-seq [m]
    (element-seq-impl m))

  (element-map [m f]
    (element-map-impl f m))

  (element-map! [m f]
    (let [rows (.-rows m)
          cols (.-cols m)
          data ^MemorySegment (.-data m)
          stride (.-stride m)
          column-major? (.-column-major? m)]
      (dotimes [i rows]
        (dotimes [j cols]
          (let [idx (if column-major?
                      (+ (* j stride) i)
                      (+ (* i stride) j))
                val (.getAtIndex data float-layout idx)
                new-val (float (f val))]
            (.setAtIndex data float-layout idx new-val))))
      m))

  (element-reduce
    ([m f]
     (let [elements (element-seq-impl m)]
       (if (empty? elements)
         (f)
         (reduce f elements))))
    ([m f init]
     (reduce f init (element-seq-impl m)))))

;; =============================================================================
;; PMathsFunctions Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMathsFunctions

  (abs [m]
    (element-map-impl #(Math/abs (float %)) m))

  (acos [m]
    (element-map-impl #(Math/acos (double %)) m))

  (asin [m]
    (element-map-impl #(Math/asin (double %)) m))

  (atan [m]
    (element-map-impl #(Math/atan (double %)) m))

  (cbrt [m]
    (element-map-impl #(Math/cbrt (double %)) m))

  (ceil [m]
    (element-map-impl #(Math/ceil (double %)) m))

  (cos [m]
    (element-map-impl #(Math/cos (double %)) m))

  (cosh [m]
    (element-map-impl #(Math/cosh (double %)) m))

  (exp [m]
    (element-map-impl #(Math/exp (double %)) m))

  (floor [m]
    (element-map-impl #(Math/floor (double %)) m))

  (log [m]
    (element-map-impl #(Math/log (double %)) m))

  (log10 [m]
    (element-map-impl #(Math/log10 (double %)) m))

  (round [m]
    (element-map-impl #(float (Math/round (float %))) m))

  (signum [m]
    (element-map-impl #(Math/signum (float %)) m))

  (sin [m]
    (element-map-impl #(Math/sin (double %)) m))

  (sinh [m]
    (element-map-impl #(Math/sinh (double %)) m))

  (sqrt [m]
    (element-map-impl #(Math/sqrt (double %)) m))

  (tan [m]
    (element-map-impl #(Math/tan (double %)) m))

  (tanh [m]
    (element-map-impl #(Math/tanh (double %)) m))

  (to-degrees [m]
    (element-map-impl #(Math/toDegrees (double %)) m))

  (to-radians [m]
    (element-map-impl #(Math/toRadians (double %)) m)))

;; =============================================================================
;; PExponent Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PExponent

  (element-pow [m exponent]
    (if (number? exponent)
      (element-map-impl #(Math/pow (double %) (double exponent)) m)
      (let [rows (.-rows m)
            cols (.-cols m)
            column-major? (.-column-major? m)
            exp-matrix ^AccelerateFloatMatrix exponent
            result (float-base/zeros rows cols :column-major? column-major?)
            result-data ^MemorySegment (.-data result)
            result-stride (.-stride result)
            result-column-major? (.-column-major? result)]
        (dotimes [i rows]
          (dotimes [j cols]
            (let [base-val (double (float-base/mget m i j))
                  exp-val (double (float-base/mget exp-matrix i j))
                  new-val (float (Math/pow base-val exp-val))
                  idx (if result-column-major?
                        (+ (* j result-stride) i)
                        (+ (* i result-stride) j))]
              (.setAtIndex result-data float-layout idx new-val))))
        result))))

;; =============================================================================
;; PVectorOps Protocol
;; =============================================================================

(defn- vector-norm
  "Compute the Euclidean norm using cblas_snrm2."
  [^AccelerateFloatMatrix v]
  (let [n (int (matrix-element-count v))
        data ^MemorySegment (.-data v)]
    (MethodHandles/callSnrm2 n data 1)))

(defn- vector-dot-product
  "Compute the dot product using cblas_sdot."
  [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [n (int (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callSdot n a-data 1 b-data 1)))

(extend-type AccelerateFloatMatrix
  mp/PVectorOps

  (vector-dot [a b]
    (cond
      (instance? AccelerateFloatMatrix b)
      (do
        (let [a-len (matrix-element-count a)
              b-len (matrix-element-count b)]
          (when-not (== a-len b-len)
            (throw (IllegalArgumentException.
                    (str "Dot product requires vectors with same number of elements: "
                         a-len " vs " b-len)))))
        (double (vector-dot-product a b)))

      (number? b)
      (let [n (matrix-element-count a)
            data ^MemorySegment (.-data a)
            scalar (float b)]
        (* (double scalar)
           (double
            (loop [i 0 sum (float 0.0)]
              (if (< i n)
                (recur (inc i) (+ sum (.getAtIndex data float-layout i)))
                sum)))))

      :else
      (mp/vector-dot a (to-accelerate-float-matrix b))))

  (length [v]
    (double (vector-norm v)))

  (length-squared [v]
    (double (vector-dot-product v v)))

  (normalise [v]
    (let [len (vector-norm v)]
      (if (zero? len)
        (clone-matrix-native v)
        (let [result (clone-matrix-native v)]
          (scale-matrix! result (/ (float 1.0) len)))))))

;; =============================================================================
;; PVectorDistance Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PVectorDistance

  (distance [a b]
    (cond
      (instance? AccelerateFloatMatrix b)
      (let [diff (mp/matrix-sub a b)]
        (try
          (double (vector-norm diff))
          (finally
            (.close ^AccelerateFloatMatrix diff))))

      :else
      (let [b-matrix (to-accelerate-float-matrix b)]
        (try
          (mp/distance a b-matrix)
          (finally
            (.close ^AccelerateFloatMatrix b-matrix)))))))

;; =============================================================================
;; PVectorCross Protocol
;; =============================================================================

(defn- validate-3d-vector
  ^long [^AccelerateFloatMatrix v msg]
  (let [n (matrix-element-count v)]
    (when-not (== n 3)
      (throw (IllegalArgumentException.
              (str msg " requires 3D vectors, got " n " elements"))))
    n))

(defn- cross-product-3d
  ^AccelerateFloatMatrix [^AccelerateFloatMatrix a ^AccelerateFloatMatrix b]
  (let [a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        a1 (.getAtIndex a-data float-layout 0)
        a2 (.getAtIndex a-data float-layout 1)
        a3 (.getAtIndex a-data float-layout 2)
        b1 (.getAtIndex b-data float-layout 0)
        b2 (.getAtIndex b-data float-layout 1)
        b3 (.getAtIndex b-data float-layout 2)
        r1 (- (* a2 b3) (* a3 b2))
        r2 (- (* a3 b1) (* a1 b3))
        r3 (- (* a1 b2) (* a2 b1))
        result-arena (Arena/ofShared)
        result-data (.allocate result-arena (* 3 (.byteSize float-layout)) (.byteAlignment float-layout))]
    (.setAtIndex result-data float-layout 0 r1)
    (.setAtIndex result-data float-layout 1 r2)
    (.setAtIndex result-data float-layout 2 r3)
    (AccelerateFloatMatrix. result-data 1 3 1 result-arena true)))

(extend-type AccelerateFloatMatrix
  mp/PVectorCross

  (cross-product [a b]
    (validate-3d-vector a "Cross product")
    (cond
      (instance? AccelerateFloatMatrix b)
      (do
        (validate-3d-vector b "Cross product")
        (cross-product-3d a b))

      :else
      (let [b-matrix (to-accelerate-float-matrix b)]
        (try
          (mp/cross-product a b-matrix)
          (finally
            (.close ^AccelerateFloatMatrix b-matrix))))))

  (cross-product! [a b]
    (validate-3d-vector a "Cross product")
    (let [result (cond
                   (instance? AccelerateFloatMatrix b)
                   (do
                     (validate-3d-vector b "Cross product")
                     (cross-product-3d a b))

                   :else
                   (let [b-matrix (to-accelerate-float-matrix b)]
                     (try
                       (cross-product-3d a b-matrix)
                       (finally
                         (.close ^AccelerateFloatMatrix b-matrix)))))
          a-data ^MemorySegment (.-data a)
          result-data ^MemorySegment (.-data result)]
      (try
        (.setAtIndex a-data float-layout 0 (.getAtIndex result-data float-layout 0))
        (.setAtIndex a-data float-layout 1 (.getAtIndex result-data float-layout 1))
        (.setAtIndex a-data float-layout 2 (.getAtIndex result-data float-layout 2))
        (finally
          (.close ^AccelerateFloatMatrix result)))
      a)))

;; =============================================================================
;; PMatrixSlices Protocol
;; =============================================================================

(defn- get-row-elements-float
  [^AccelerateFloatMatrix m ^long row-idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        data ^MemorySegment (.-data m)]
    (vec (for [j (range cols)]
           (let [idx (if column-major?
                       (+ (* j stride) row-idx)
                       (+ (* row-idx stride) j))]
             (.getAtIndex data float-layout idx))))))

(defn- get-column-elements-float
  [^AccelerateFloatMatrix m ^long col-idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        data ^MemorySegment (.-data m)]
    (vec (for [i (range rows)]
           (let [idx (if column-major?
                       (+ (* col-idx stride) i)
                       (+ (* i stride) col-idx))]
             (.getAtIndex data float-layout idx))))))

(extend-type AccelerateFloatMatrix
  mp/PMatrixSlices

  (get-row [m i]
    (let [rows (.-rows m)
          cols (.-cols m)
          i (long i)]
      (when (or (< i 0) (>= i rows))
        (throw (IndexOutOfBoundsException.
                (str "Row index " i " out of bounds for matrix with " rows " rows"))))
      (let [row-elements (get-row-elements-float m i)]
        (float-base/->accelerate-float-matrix [row-elements]))))

  (get-column [m j]
    (let [rows (.-rows m)
          cols (.-cols m)
          j (long j)]
      (when (or (< j 0) (>= j cols))
        (throw (IndexOutOfBoundsException.
                (str "Column index " j " out of bounds for matrix with " cols " columns"))))
      (let [col-elements (get-column-elements-float m j)]
        (float-base/->accelerate-float-matrix (mapv vector col-elements)))))

  (get-major-slice [m i]
    (let [rows (.-rows m)
          i (long i)]
      (when (or (< i 0) (>= i rows))
        (throw (IndexOutOfBoundsException.
                (str "Slice index " i " out of bounds for matrix with " rows " rows"))))
      (let [row-elements (get-row-elements-float m i)]
        (float-base/->accelerate-float-matrix [row-elements])))))

;; =============================================================================
;; PSubVector Protocol
;; =============================================================================

(defn- get-vector-elements-float
  [^AccelerateFloatMatrix m]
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
                       is-row-vector? (if column-major?
                                        (* i stride)
                                        i)
                       :else (if column-major?
                               i
                               (* i stride)))]
             (.getAtIndex data float-layout idx))))))

(extend-type AccelerateFloatMatrix
  mp/PSubVector

  (subvector [m start length]
    (let [rows (.-rows m)
          cols (.-cols m)
          is-row-vector? (== rows 1)
          is-col-vector? (== cols 1)
          n (if is-row-vector? cols rows)
          start (long start)
          length (long length)
          end (+ start length)]
      (when-not (or is-row-vector? is-col-vector?)
        (throw (IllegalArgumentException.
                (str "subvector requires a vector (1xN or Nx1), got shape [" rows " " cols "]"))))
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
      (let [all-elements (get-vector-elements-float m)
            sub-elements (subvec all-elements start end)]
        (if is-row-vector?
          (float-base/->accelerate-float-matrix [sub-elements])
          (float-base/->accelerate-float-matrix (mapv vector sub-elements)))))))

;; =============================================================================
;; PSubMatrix Protocol
;; =============================================================================

(defn- extract-submatrix-elements-float
  [^AccelerateFloatMatrix m row-start row-count col-start col-count]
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
                      (+ (* src-col stride) src-row)
                      (+ (* src-row stride) src-col))]
            (.getAtIndex data float-layout idx))))))))

(extend-type AccelerateFloatMatrix
  mp/PSubMatrix

  (submatrix [m dim-ranges]
    (let [rows (.-rows m)
          cols (.-cols m)
          [row-range col-range] dim-ranges
          [row-start row-count] (if (nil? row-range)
                                  [0 rows]
                                  [(long (first row-range)) (long (second row-range))])
          [col-start col-count] (if (nil? col-range)
                                  [0 cols]
                                  [(long (first col-range)) (long (second col-range))])
          row-end (+ row-start row-count)
          col-end (+ col-start col-count)]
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
      (let [sub-elements (extract-submatrix-elements-float m row-start row-count col-start col-count)]
        (float-base/->accelerate-float-matrix sub-elements)))))

;; =============================================================================
;; Phase 3: Linear Algebra Protocols
;; =============================================================================

;; =============================================================================
;; PLUDecomposition Protocol
;; =============================================================================

(defn- extract-L-float
  "Extract the lower triangular matrix L from packed LU result."
  ^floats [^floats lu-packed ^long n]
  (let [result (float-array (* n n))]
    (dotimes [j n]
      (dotimes [i n]
        (let [idx (+ (* j n) i)]
          (aset result idx
                (float (cond
                         (== i j) 1.0
                         (> i j) (aget lu-packed idx)
                         :else 0.0))))))
    result))

(defn- extract-U-float
  "Extract the upper triangular matrix U from packed LU result."
  ^floats [^floats lu-packed ^long n]
  (let [result (float-array (* n n))]
    (dotimes [j n]
      (dotimes [i n]
        (let [idx (+ (* j n) i)]
          (aset result idx
                (if (<= i j)
                  (aget lu-packed idx)
                  (float 0.0))))))
    result))

(defn- ipiv->permutation-matrix-float
  "Convert LAPACK's IPIV pivot indices to a permutation matrix P."
  ^floats [^ints ipiv ^long n]
  (let [row-perm (int-array n)]
    (dotimes [i n]
      (aset row-perm i (int i)))
    (dotimes [i n]
      (let [pivot-idx (dec (aget ipiv i))]
        (when (not= i pivot-idx)
          (let [temp (aget row-perm i)]
            (aset row-perm i (aget row-perm pivot-idx))
            (aset row-perm pivot-idx temp)))))
    (let [result (float-array (* n n))]
      (dotimes [i n]
        (let [orig-row (aget row-perm i)]
          (aset result (+ (* orig-row n) i) (float 1.0))))
      result)))

(defn- filter-return-keys
  [result options]
  (if-let [return-keys (:return options)]
    (select-keys result return-keys)
    result))

(extend-type AccelerateFloatMatrix
  mp/PLUDecomposition
  (lu [m options]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "LU decomposition requires a square matrix"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (float-array (* n n))]
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr
                  (+ (* j n) i)
                  (float (float-base/mget m i j)))))
        (let [result (lapack/lu-factorize data-arr n)
              lu-packed (:lu result)
              ipiv (:ipiv result)
              info (:info result)
              singular? (:singular? result)]
          (when (neg? info)
            (throw (ex-info "LAPACK sgetrf failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))
          (let [l-arr (extract-L-float lu-packed n)
                u-arr (extract-U-float lu-packed n)
                p-arr (ipiv->permutation-matrix-float ipiv n)
                L (float-base/from-float-array l-arr n n)
                U (float-base/from-float-array u-arr n n)
                P (float-base/from-float-array p-arr n n)
                full-result {:L L
                             :U U
                             :P P
                             :singular? singular?}]
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PQRDecomposition Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PQRDecomposition
  (qr [m options]
    (let [rows (.-rows m)
          cols (.-cols m)
          min-dim (min rows cols)]
      (let [data-arr (float-array (* rows cols))]
        (dotimes [j cols]
          (dotimes [i rows]
            (aset data-arr
                  (+ (* j rows) i)
                  (float (float-base/mget m i j)))))
        (let [{:keys [Q R tau info]} (lapack/qr-factorize data-arr rows cols)]
          (when (neg? info)
            (throw (ex-info "LAPACK QR factorization failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))
          (when-not (zero? info)
            (throw (ex-info "LAPACK QR factorization failed"
                            {:info info})))
          (let [Q-mat (float-base/from-float-array Q rows min-dim)
                R-mat (float-base/from-float-array R min-dim cols)
                full-result {:Q Q-mat
                             :R R-mat}]
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PCholeskyDecomposition Protocol
;; =============================================================================

(defn- is-symmetric-float?
  [m ^double epsilon]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (== rows cols)
      (every? true?
              (for [i (range rows)
                    j (range i rows)]
                (let [aij (float-base/mget m i j)
                      aji (float-base/mget m j i)]
                  (<= (Math/abs (- aij aji)) epsilon)))))))

(extend-type AccelerateFloatMatrix
  mp/PCholeskyDecomposition
  (cholesky [m options]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Cholesky decomposition requires a square matrix"
                        {:rows rows :cols cols})))
      (when-not (is-symmetric-float? m 1e-5)
        (throw (ex-info "Cholesky decomposition requires a symmetric matrix"
                        {:message "Matrix is not symmetric within tolerance 1e-5"})))
      (let [n rows
            data-arr (float-array (* n n))]
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr
                  (+ (* j n) i)
                  (float (float-base/mget m i j)))))
        (let [{:keys [L info]} (lapack/cholesky-factorize data-arr n)]
          (when (neg? info)
            (throw (ex-info "LAPACK spotrf failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))
          (when (pos? info)
            (throw (ex-info "Matrix is not positive definite"
                            {:info info
                             :leading-minor info
                             :message (str "The leading minor of order " info
                                           " is not positive definite")})))
          (let [L-mat (float-base/from-float-array L n n)
                full-result {:L L-mat}]
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PSVDDecomposition Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PSVDDecomposition
  (svd [m options]
    (let [rows (.-rows m)
          cols (.-cols m)
          min-dim (min rows cols)]
      (let [data-arr (float-array (* rows cols))]
        (dotimes [j cols]
          (dotimes [i rows]
            (aset data-arr
                  (+ (* j rows) i)
                  (float (float-base/mget m i j)))))
        (let [{:keys [U S VT u-rows u-cols vt-rows vt-cols info]}
              (lapack/svd data-arr rows cols)]
          (when (neg? info)
            (throw (ex-info "LAPACK sgesdd failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))
          (when (pos? info)
            (throw (ex-info "SVD did not converge"
                            {:info info
                             :message (str "SBDSDC did not converge, updating process failed")})))
          (let [U-mat (float-base/from-float-array U u-rows u-cols)
                S-vec S
                VT-mat (float-base/from-float-array VT vt-rows vt-cols)
                full-result {:U U-mat
                             :S S-vec
                             :VT VT-mat}]
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PSolveLinear Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PSolveLinear
  (solve [a b]
    (let [rows (.-rows a)
          cols (.-cols a)]
      (when-not (== rows cols)
        (throw (ex-info "solve requires a square matrix"
                        {:rows rows :cols cols})))
      (let [n rows
            a-arr (float-array (* n n))
            b-arr (cond
                    (instance? AccelerateFloatMatrix b)
                    (let [b-m ^AccelerateFloatMatrix b
                          b-rows (.-rows b-m)
                          arr (float-array b-rows)]
                      (dotimes [i b-rows]
                        (aset arr i (float (float-base/mget b-m i 0))))
                      arr)
                    (sequential? b)
                    (float-array (map float b))
                    :else
                    (throw (ex-info "b must be a vector or AccelerateFloatMatrix"
                                    {:type (type b)})))]
        (dotimes [j n]
          (dotimes [i n]
            (aset a-arr
                  (+ (* j n) i)
                  (float (float-base/mget a i j)))))
        (let [result (lapack/linear-solve a-arr b-arr n)]
          (if (zero? (:info result))
            (let [x-arr (:x result)]
              (float-base/from-float-array x-arr n 1))
            (throw (ex-info "Matrix is singular"
                            {:info (:info result)}))))))))

;; =============================================================================
;; PLeastSquares Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PLeastSquares
  (least-squares [a b]
    (let [m (.-rows a)
          n (.-cols a)
          a-arr (float-array (* m n))
          b-arr (cond
                  (instance? AccelerateFloatMatrix b)
                  (let [b-m ^AccelerateFloatMatrix b
                        b-rows (.-rows b-m)
                        arr (float-array b-rows)]
                    (dotimes [i b-rows]
                      (aset arr i (float (float-base/mget b-m i 0))))
                    arr)
                  (sequential? b)
                  (float-array (map float b))
                  :else
                  (throw (ex-info "b must be a vector or AccelerateFloatMatrix"
                                  {:type (type b)})))]
      (dotimes [j n]
        (dotimes [i m]
          (aset a-arr
                (+ (* j m) i)
                (float (float-base/mget a i j)))))
      (let [result (lapack/least-squares a-arr b-arr m n)]
        (if (zero? (:info result))
          (let [x-arr (:x result)
                x-len (if (>= m n) n m)]
            (float-base/from-float-array x-arr x-len 1))
          (throw (ex-info "Least squares failed"
                          {:info (:info result)})))))))

;; =============================================================================
;; PMatrixOps Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PMatrixOps
  (trace [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for trace operation"
                        {:rows rows :cols cols})))
      (double
       (loop [i 0
              sum (float 0.0)]
         (if (>= i rows)
           sum
           (recur (inc i) (+ sum (float-base/mget m i i))))))))

  (determinant [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for determinant"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (float-array (* n n))]
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr (+ (* j n) i) (float (float-base/mget m i j)))))
        (let [result (lapack/lu-factorize data-arr n)
              lu (:lu result)
              ipiv (:ipiv result)
              info (:info result)]
          (if (pos? info)
            0.0
            (let [sign (loop [i 0 s 1]
                         (if (>= i n)
                           s
                           (recur (inc i)
                                  (if (not= (inc i) (aget ipiv i)) (- s) s))))
                  diag-prod (loop [i 0 prod (float 1.0)]
                              (if (>= i n)
                                prod
                                (recur (inc i)
                                       (* prod (aget ^floats lu (+ (* i n) i))))))]
              (double (* sign diag-prod))))))))

  (inverse [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for inverse"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (float-array (* n n))]
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr (+ (* j n) i) (float (float-base/mget m i j)))))
        (let [result (lapack/matrix-inverse data-arr n)]
          (if (nil? (:inv result))
            (throw (ex-info "Matrix is singular"
                            {:info (:info result)}))
            (float-base/from-float-array (:inv result) n n)))))))

;; =============================================================================
;; PNorm Protocol
;; =============================================================================

(extend-type AccelerateFloatMatrix
  mp/PNorm
  (norm [m p]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (cond
        ;; Vector norm
        (or (== rows 1) (== cols 1))
        (let [n (max rows cols)
              data ^MemorySegment (.-data m)]
          (cond
            (= p 1)
            (double
             (reduce + (for [i (range n)]
                         (Math/abs (.getAtIndex data float-layout i)))))

            (= p 2)
            (double (vector-norm m))

            (= p Double/POSITIVE_INFINITY)
            (double
             (reduce max (for [i (range n)]
                           (Math/abs (.getAtIndex data float-layout i)))))

            :else
            (let [sum (reduce + (for [i (range n)]
                                  (Math/pow (Math/abs (.getAtIndex data float-layout i)) p)))]
              (Math/pow sum (/ 1.0 p)))))

        ;; Matrix norm
        :else
        (let [data-arr (float-array (* rows cols))]
          (dotimes [j cols]
            (dotimes [i rows]
              (aset data-arr (+ (* j rows) i) (float (float-base/mget m i j)))))
          (cond
            (= p 1)
            (double (lapack/matrix-norm data-arr rows cols :one))

            (= p 2)
            (double (lapack/matrix-norm data-arr rows cols :fro))

            (= p Double/POSITIVE_INFINITY)
            (double (lapack/matrix-norm data-arr rows cols :inf))

            :else
            (double (lapack/matrix-norm data-arr rows cols :fro))))))))
