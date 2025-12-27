(ns metalmatrix.impl.protocols-complex
  "Protocol implementations for AccelerateComplexMatrix.

   This namespace extends all core.matrix protocols for AccelerateComplexMatrix,
   providing double-precision complex number support for the Accelerate backend.

   Complex numbers are represented as [real imag] pairs, stored as interleaved
   doubles in memory for BLAS compatibility (zgemm, zgemv, etc.).

   Phase 1 Protocols (core.matrix basics):
   - PImplementation - implementation-key returns :accelerate-complex
   - PDimensionInfo - shape, dimensionality queries
   - PIndexedAccess - element access (returns [real imag] pairs)
   - PIndexedSetting / PIndexedSettingMutable - element mutation
   - PMatrixCloning - clone with independent memory
   - PTypeInfo - element-type returns a custom complex type marker
   - PConversion - convert to nested vectors

   Phase 2 Protocols (arithmetic operations):
   - PMatrixMultiply / PMatrixAdd / PMatrixScaling - arithmetic using zgemm
   - PTranspose - transpose (NOT conjugate transpose)
   - PNegation - negate
   - PMatrixEquality - equality with complex tolerance
   - PSummable - element-sum returning complex
   - PMatrixProducts - inner/outer product using zdotc

   Phase 3 Protocols (linear algebra):
   - PLUDecomposition, PQRDecomposition, PSVDDecomposition
   - PEigenDecomposition (zgeev for general, zheev for Hermitian)
   - PSolveLinear, PLeastSquares
   - PMatrixOps - trace, determinant, inverse

   Type Coercion:
   - Implements PCoercion for cross-type operations
   - complex is the widest type in the hierarchy: float -> double -> complex
   - float and double matrices are promoted to complex when operating with complex"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.complex :as complex-base]
            [metalmatrix.impl.base :as double-base]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.native.blas-complex :as blas]
            [metalmatrix.native.lapack-complex :as lapack])
  (:import (metalmatrix.impl.complex AccelerateComplexMatrix)
           (metalmatrix.impl.base AccelerateMatrix)
           (metalmatrix.impl.float AccelerateFloatMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout ValueLayout$OfDouble)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Memory Layout Constants
;; =============================================================================

(def ^:private ^ValueLayout$OfDouble double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

;; =============================================================================
;; Complex Number Arithmetic Helpers
;; =============================================================================

(defn- complex-add
  "Add two complex numbers represented as [real imag] pairs."
  [[r1 i1] [r2 i2]]
  [(+ (double r1) (double r2))
   (+ (double i1) (double i2))])

(defn- complex-sub
  "Subtract two complex numbers."
  [[r1 i1] [r2 i2]]
  [(- (double r1) (double r2))
   (- (double i1) (double i2))])

(defn- complex-mul
  "Multiply two complex numbers."
  [[r1 i1] [r2 i2]]
  (let [r1 (double r1) i1 (double i1)
        r2 (double r2) i2 (double i2)]
    [(- (* r1 r2) (* i1 i2))
     (+ (* r1 i2) (* i1 r2))]))

(defn- complex-div
  "Divide two complex numbers."
  [[r1 i1] [r2 i2]]
  (let [r1 (double r1) i1 (double i1)
        r2 (double r2) i2 (double i2)
        denom (+ (* r2 r2) (* i2 i2))]
    [(/ (+ (* r1 r2) (* i1 i2)) denom)
     (/ (- (* i1 r2) (* r1 i2)) denom)]))

(defn- complex-conj
  "Conjugate a complex number."
  [[r i]]
  [r (- (double i))])

(defn- complex-magnitude
  "Magnitude of a complex number."
  ^double [[r i]]
  (Math/sqrt (+ (* (double r) (double r)) (* (double i) (double i)))))

(defn- complex-magnitude-sq
  "Squared magnitude of a complex number."
  ^double [[r i]]
  (+ (* (double r) (double r)) (* (double i) (double i))))

(defn- complex-negate
  "Negate a complex number."
  [[r i]]
  [(- (double r)) (- (double i))])

(defn- complex-scale
  "Scale a complex number by a real scalar."
  [[r i] alpha]
  (let [alpha (double alpha)]
    [(* r alpha) (* i alpha)]))

(defn- complex-equals?
  "Check if two complex numbers are approximately equal."
  [[r1 i1] [r2 i2] ^double epsilon]
  (and (<= (Math/abs (- (double r1) (double r2))) epsilon)
       (<= (Math/abs (- (double i1) (double i2))) epsilon)))

(defn- real->complex
  "Convert a real number to complex [real 0]."
  [x]
  (if (vector? x)
    x
    [(double x) 0.0]))

;; =============================================================================
;; Internal Helper Functions
;; =============================================================================

(defn- scalar->matrix
  "Convert a scalar value to a 1x1 AccelerateComplexMatrix."
  [x]
  (let [[r i] (real->complex x)]
    (complex-base/->accelerate-complex-matrix [[[r i]]])))

(defn- vector->matrix
  "Convert a 1D sequence of complex values to a column vector (n x 1 matrix)."
  [data]
  (let [elements (mapv (fn [elem] [(real->complex elem)]) data)]
    (complex-base/->accelerate-complex-matrix elements)))

(defn- nested-seq->matrix
  "Convert nested sequences of complex values to an AccelerateComplexMatrix."
  [data]
  (complex-base/->accelerate-complex-matrix data))

(defn- array-1d?
  "Check if data is a 1D array/sequence (not nested with 2D structure)."
  [data]
  (and (sequential? data)
       (not (empty? data))
       (let [first-elem (first data)]
         ;; A [real imag] pair is not 2D data
         (not (and (sequential? first-elem)
                   (not (empty? first-elem))
                   (sequential? (first first-elem)))))))

(defn- array-2d?
  "Check if data is a 2D nested sequence of complex values."
  [data]
  (and (sequential? data)
       (not (empty? data))
       (let [first-elem (first data)]
         (and (sequential? first-elem)
              (not (empty? first-elem))
              (sequential? (first first-elem))))))

(defn- compute-dimensionality
  "Compute the logical dimensionality of an AccelerateComplexMatrix."
  ^long [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (cond
      (and (== rows 1) (== cols 1)) 0
      (or (== rows 1) (== cols 1)) 1
      :else 2)))

(defn- compute-shape
  "Compute the shape vector based on logical dimensionality."
  [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        dim (compute-dimensionality m)]
    (case dim
      0 []
      1 (if (> rows 1) [rows] [cols])
      2 [rows cols])))

(defn- check-bounds-1d
  "Check if index is within bounds for 1D access."
  [^AccelerateComplexMatrix m ^long idx]
  (let [rows (.-rows m)
        cols (.-cols m)
        size (if (== rows 1) cols rows)]
    (when (or (< idx 0) (>= idx size))
      (throw (IndexOutOfBoundsException.
              (str "Index " idx " out of bounds for vector of size " size))))))

(defn- check-bounds-2d
  "Check if (row, col) is within bounds for 2D access."
  [^AccelerateComplexMatrix m ^long row ^long col]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (or (< row 0) (>= row rows))
      (throw (IndexOutOfBoundsException.
              (str "Row " row " out of bounds for matrix with " rows " rows"))))
    (when (or (< col 0) (>= col cols))
      (throw (IndexOutOfBoundsException.
              (str "Column " col " out of bounds for matrix with " cols " columns"))))))

(defn- clone-matrix
  "Create an independent copy of an AccelerateComplexMatrix."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix m]
  (complex-base/copy m))

(defn- matrix-element-count
  "Return the total number of elements in a matrix."
  ^long [^AccelerateComplexMatrix m]
  (* (.-rows m) (.-cols m)))

(defn- ensure-compatible-shapes
  "Check that two matrices have the same shape."
  [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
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
  [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [a-cols (.-cols a)
        b-rows (.-rows b)]
    (when-not (== a-cols b-rows)
      (throw (IllegalArgumentException.
              (str "Matrix dimensions incompatible for multiplication: "
                   "A is [" (.-rows a) " " a-cols "], "
                   "B is [" b-rows " " (.-cols b) "]. "
                   "A's columns (" a-cols ") must equal B's rows (" b-rows ")"))))))

(defn- to-accelerate-complex-matrix
  "Convert value to AccelerateComplexMatrix if it isn't already.
   This is a widening conversion for float and double types - no precision loss."
  [x]
  (cond
    ;; Same type - no conversion needed
    (instance? AccelerateComplexMatrix x) x

    ;; Scalar - create 1x1 complex matrix
    (number? x) (scalar->matrix x)

    ;; Complex pair [real imag] - create 1x1 complex matrix
    (and (vector? x) (= 2 (count x)) (number? (first x)) (number? (second x)))
    (scalar->matrix x)

    ;; Widening from double - each element becomes [real, 0.0]
    (instance? AccelerateMatrix x)
    (let [m ^AccelerateMatrix x
          rows (.-rows m)
          cols (.-cols m)]
      (complex-base/from-real-matrix (double-base/matrix->nested-vectors m)))

    ;; Widening from float - each element becomes [real, 0.0]
    (instance? AccelerateFloatMatrix x)
    (let [m ^AccelerateFloatMatrix x
          rows (.-rows m)
          cols (.-cols m)]
      (complex-base/from-real-matrix (float-base/matrix->nested-vectors m)))

    ;; Other types - try to convert as complex data
    :else (complex-base/->accelerate-complex-matrix x)))

(defn- matrix->interleaved-doubles
  "Convert an AccelerateComplexMatrix to an interleaved double array (column-major)."
  ^doubles [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        n (* rows cols)
        arr (double-array (* 2 n))]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [[r im] (complex-base/mget m i j)
              logical-idx (+ (* j rows) i)
              real-idx (* 2 logical-idx)]
          (aset arr real-idx r)
          (aset arr (inc real-idx) im))))
    arr))

(defn- interleaved-doubles->matrix
  "Create an AccelerateComplexMatrix from interleaved doubles (column-major)."
  ^AccelerateComplexMatrix [^doubles arr ^long rows ^long cols]
  (complex-base/from-double-array arr rows cols))

;; =============================================================================
;; Complex Type Marker
;; =============================================================================

(def complex-type
  "A marker type for complex numbers. Used in element-type."
  ::complex-double)

;; =============================================================================
;; PImplementation Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PImplementation

  (implementation-key [m]
    :accelerate-complex)

  (meta-info [m]
    {:doc "Apple Accelerate backend for core.matrix (double-precision complex)"})

  (construct-matrix [m data]
    (cond
      (instance? AccelerateComplexMatrix data)
      (clone-matrix data)

      (number? data)
      (scalar->matrix data)

      (and (vector? data) (= 2 (count data))
           (number? (first data)) (number? (second data)))
      (scalar->matrix data)

      (and (sequential? data) (empty? data))
      (complex-base/zeros 0 0)

      (array-2d? data)
      (nested-seq->matrix data)

      (array-1d? data)
      (vector->matrix data)

      :else
      (let [s (seq data)]
        (if (and (sequential? (first s))
                 (sequential? (first (first s))))
          (nested-seq->matrix s)
          (vector->matrix s)))))

  (new-vector [m length]
    (complex-base/zeros (long length) 1))

  (new-matrix [m rows columns]
    (complex-base/zeros (long rows) (long columns)))

  (new-matrix-nd [m shape]
    (let [dims (vec shape)
          ndims (count dims)]
      (case ndims
        0 (complex-base/zeros 1 1)
        1 (complex-base/zeros (long (first dims)) 1)
        2 (complex-base/zeros (long (first dims)) (long (second dims)))
        nil)))

  (supports-dimensionality? [m dimensions]
    (contains? #{0 1 2} dimensions)))

;; =============================================================================
;; PDimensionInfo Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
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

(extend-type AccelerateComplexMatrix
  mp/PIndexedAccess

  (get-1d [m idx]
    (let [idx (long idx)
          rows (.-rows m)
          cols (.-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        (complex-base/mget m 0 idx)
        (complex-base/mget m idx 0))))

  (get-2d [m row col]
    (let [row (long row)
          col (long col)]
      (check-bounds-2d m row col)
      (complex-base/mget m row col)))

  (get-nd [m indexes]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (complex-base/mget m 0 0)
        1 (mp/get-1d m (first indexes))
        2 (mp/get-2d m (first indexes) (second indexes))
        (throw (IllegalArgumentException.
                (str "AccelerateComplexMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PIndexedSetting Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PIndexedSetting

  (set-1d [m idx v]
    (let [idx (long idx)
          [r i] (real->complex v)
          new-m (clone-matrix m)
          rows (.-rows new-m)
          cols (.-cols new-m)]
      (check-bounds-1d new-m idx)
      (if (== rows 1)
        (complex-base/mset! new-m 0 idx r i)
        (complex-base/mset! new-m idx 0 r i))
      new-m))

  (set-2d [m row col v]
    (let [row (long row)
          col (long col)
          [r i] (real->complex v)
          new-m (clone-matrix m)]
      (check-bounds-2d new-m row col)
      (complex-base/mset! new-m row col r i)
      new-m))

  (set-nd [m indexes v]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (mp/set-2d m 0 0 v)
        1 (mp/set-1d m (first indexes) v)
        2 (mp/set-2d m (first indexes) (second indexes) v)
        (throw (IllegalArgumentException.
                (str "AccelerateComplexMatrix does not support " ndims "-dimensional indexing"))))))

  (is-mutable? [m]
    true))

;; =============================================================================
;; PIndexedSettingMutable Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PIndexedSettingMutable

  (set-1d! [m idx v]
    (let [idx (long idx)
          [r i] (real->complex v)
          rows (.-rows m)
          cols (.-cols m)]
      (check-bounds-1d m idx)
      (if (== rows 1)
        (complex-base/mset! m 0 idx r i)
        (complex-base/mset! m idx 0 r i))
      m))

  (set-2d! [m row col v]
    (let [row (long row)
          col (long col)
          [r i] (real->complex v)]
      (check-bounds-2d m row col)
      (complex-base/mset! m row col r i)
      m))

  (set-nd! [m indexes v]
    (let [indexes (vec indexes)
          ndims (count indexes)]
      (case ndims
        0 (mp/set-2d! m 0 0 v)
        1 (mp/set-1d! m (first indexes) v)
        2 (mp/set-2d! m (first indexes) (second indexes) v)
        (throw (IllegalArgumentException.
                (str "AccelerateComplexMatrix does not support " ndims "-dimensional indexing")))))))

;; =============================================================================
;; PMatrixCloning Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PMatrixCloning

  (clone [m]
    (clone-matrix m)))

;; =============================================================================
;; PTypeInfo Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PTypeInfo

  (element-type [m]
    complex-type))

;; =============================================================================
;; PConversion Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PConversion

  (convert-to-nested-vectors [m]
    (let [dim (compute-dimensionality m)]
      (case dim
        0 (complex-base/mget m 0 0)
        1 (let [rows (.-rows m)
                cols (.-cols m)]
            (if (== rows 1)
              (vec (first (seq m)))
              (mapv first (seq m))))
        2 (complex-base/matrix->nested-vectors m)))))

;; =============================================================================
;; Phase 2: Arithmetic Operations
;; =============================================================================

;; =============================================================================
;; PMatrixAdd Protocol
;; =============================================================================

(defn- add-matrices
  "Add two complex matrices element-wise using zaxpy."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)
        n (* rows cols)
        a-arr (matrix->interleaved-doubles a)
        b-arr (matrix->interleaved-doubles b)
        ;; y = 1.0 * x + y using zaxpy
        result-arr (double-array (* 2 n))]
    ;; Copy b to result
    (System/arraycopy b-arr 0 result-arr 0 (* 2 n))
    ;; Add a to result: result = 1.0 * a + result
    (blas/zaxpy! [1.0 0.0] (vec (map (fn [i] [(aget a-arr (* 2 i)) (aget a-arr (inc (* 2 i)))]) (range n))) result-arr)
    (interleaved-doubles->matrix result-arr rows cols)))

(defn- subtract-matrices
  "Subtract matrix b from matrix a using zaxpy."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)
        n (* rows cols)
        a-arr (matrix->interleaved-doubles a)
        b-arr (matrix->interleaved-doubles b)
        result-arr (double-array (* 2 n))]
    ;; Copy a to result
    (System/arraycopy a-arr 0 result-arr 0 (* 2 n))
    ;; Subtract b from result: result = -1.0 * b + result
    (blas/zaxpy! [-1.0 0.0] (vec (map (fn [i] [(aget b-arr (* 2 i)) (aget b-arr (inc (* 2 i)))]) (range n))) result-arr)
    (interleaved-doubles->matrix result-arr rows cols)))

(defn- add-scalar-to-matrix
  "Add a complex scalar to every element of the matrix."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix m scalar]
  (let [rows (.-rows m)
        cols (.-cols m)
        [sr si] (real->complex scalar)
        result (clone-matrix m)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[r im] (complex-base/mget m i j)]
          (complex-base/mset! result i j (+ r sr) (+ im si)))))
    result))

(extend-type AccelerateComplexMatrix
  mp/PMatrixAdd

  (matrix-add [a b]
    (cond
      (instance? AccelerateComplexMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (add-matrices a b))

      (or (number? b) (and (vector? b) (= 2 (count b))))
      (add-scalar-to-matrix a b)

      :else
      (let [b-matrix (to-accelerate-complex-matrix b)]
        (mp/matrix-add a b-matrix))))

  (matrix-sub [a b]
    (cond
      (instance? AccelerateComplexMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (subtract-matrices a b))

      (or (number? b) (and (vector? b) (= 2 (count b))))
      (let [[r i] (real->complex b)]
        (add-scalar-to-matrix a [(- r) (- i)]))

      :else
      (let [b-matrix (to-accelerate-complex-matrix b)]
        (mp/matrix-sub a b-matrix)))))

;; =============================================================================
;; PMatrixAddMutable Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PMatrixAddMutable

  (matrix-add! [m a]
    (cond
      (instance? AccelerateComplexMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (let [rows (.-rows m)
              cols (.-cols m)]
          (dotimes [i rows]
            (dotimes [j cols]
              (let [[mr mi] (complex-base/mget m i j)
                    [ar ai] (complex-base/mget a i j)]
                (complex-base/mset! m i j (+ mr ar) (+ mi ai)))))
          m))

      (or (number? a) (and (vector? a) (= 2 (count a))))
      (let [rows (.-rows m)
            cols (.-cols m)
            [sr si] (real->complex a)]
        (dotimes [i rows]
          (dotimes [j cols]
            (let [[r im] (complex-base/mget m i j)]
              (complex-base/mset! m i j (+ r sr) (+ im si)))))
        m)

      :else
      (let [a-matrix (to-accelerate-complex-matrix a)]
        (mp/matrix-add! m a-matrix))))

  (matrix-sub! [m a]
    (cond
      (instance? AccelerateComplexMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (let [rows (.-rows m)
              cols (.-cols m)]
          (dotimes [i rows]
            (dotimes [j cols]
              (let [[mr mi] (complex-base/mget m i j)
                    [ar ai] (complex-base/mget a i j)]
                (complex-base/mset! m i j (- mr ar) (- mi ai)))))
          m))

      (or (number? a) (and (vector? a) (= 2 (count a))))
      (let [rows (.-rows m)
            cols (.-cols m)
            [sr si] (real->complex a)]
        (dotimes [i rows]
          (dotimes [j cols]
            (let [[r im] (complex-base/mget m i j)]
              (complex-base/mset! m i j (- r sr) (- im si)))))
        m)

      :else
      (let [a-matrix (to-accelerate-complex-matrix a)]
        (mp/matrix-sub! m a-matrix)))))

;; =============================================================================
;; PMatrixScaling Protocol
;; =============================================================================

(defn- scale-matrix
  "Scale all elements of a matrix by a complex scalar using zscal."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix m alpha]
  (let [rows (.-rows m)
        cols (.-cols m)
        n (* rows cols)
        arr (matrix->interleaved-doubles m)
        [ar ai] (real->complex alpha)]
    (blas/zscal! [ar ai] arr)
    (interleaved-doubles->matrix arr rows cols)))

(extend-type AccelerateComplexMatrix
  mp/PMatrixScaling

  (scale [m a]
    (scale-matrix m a))

  (pre-scale [m a]
    (scale-matrix m a)))

;; =============================================================================
;; PMatrixMutableScaling Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PMatrixMutableScaling

  (scale! [m a]
    (let [rows (.-rows m)
          cols (.-cols m)
          [ar ai] (real->complex a)]
      (dotimes [i rows]
        (dotimes [j cols]
          (let [[mr mi] (complex-base/mget m i j)
                [nr ni] (complex-mul [mr mi] [ar ai])]
            (complex-base/mset! m i j nr ni))))
      m)))

;; =============================================================================
;; PMatrixMultiply Protocol
;; =============================================================================

(defn- element-multiply-matrices
  "Element-wise multiply two complex matrices."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)
        result (complex-base/zeros rows cols)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[ar ai] (complex-base/mget a i j)
              [br bi] (complex-base/mget b i j)
              [rr ri] (complex-mul [ar ai] [br bi])]
          (complex-base/mset! result i j rr ri))))
    result))

(defn- matrix-multiply-complex
  "Matrix multiplication C = A * B for complex matrices.
   Uses manual computation (zgemm would require proper FFI setup)."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [m (.-rows a)
        k (.-cols a)
        n (.-cols b)
        result (complex-base/zeros m n)]
    ;; C[i,j] = sum over l of A[i,l] * B[l,j]
    (dotimes [i m]
      (dotimes [j n]
        (let [sum (loop [l 0 sum-r 0.0 sum-i 0.0]
                    (if (< l k)
                      (let [[ar ai] (complex-base/mget a i l)
                            [br bi] (complex-base/mget b l j)
                            [pr pi] (complex-mul [ar ai] [br bi])]
                        (recur (inc l) (+ sum-r pr) (+ sum-i pi)))
                      [sum-r sum-i]))]
          (complex-base/mset! result i j (first sum) (second sum)))))
    result))

(extend-type AccelerateComplexMatrix
  mp/PMatrixMultiply

  (element-multiply [a b]
    (cond
      (instance? AccelerateComplexMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (element-multiply-matrices a b))

      (or (number? b) (and (vector? b) (= 2 (count b))))
      (scale-matrix a b)

      :else
      (let [b-matrix (to-accelerate-complex-matrix b)]
        (mp/element-multiply a b-matrix))))

  (matrix-multiply [a b]
    (cond
      (instance? AccelerateComplexMatrix b)
      (do
        (ensure-multiply-compatible-shapes a b)
        (matrix-multiply-complex a b))

      (or (number? b) (and (vector? b) (= 2 (count b))))
      (scale-matrix a b)

      :else
      (let [b-matrix (to-accelerate-complex-matrix b)]
        (mp/matrix-multiply a b-matrix)))))

;; =============================================================================
;; PMatrixDivide Protocol
;; =============================================================================

(defn- element-divide-matrices
  "Element-wise divide matrix a by matrix b."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)
        result (complex-base/zeros rows cols)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[ar ai] (complex-base/mget a i j)
              [br bi] (complex-base/mget b i j)
              [rr ri] (complex-div [ar ai] [br bi])]
          (complex-base/mset! result i j rr ri))))
    result))

(defn- divide-matrix-by-scalar
  "Divide every element of the matrix by a complex scalar."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix m scalar]
  (let [rows (.-rows m)
        cols (.-cols m)
        [sr si] (real->complex scalar)
        result (complex-base/zeros rows cols)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[mr mi] (complex-base/mget m i j)
              [rr ri] (complex-div [mr mi] [sr si])]
          (complex-base/mset! result i j rr ri))))
    result))

(defn- divide-scalar-by-matrix
  "Divide a complex scalar by every element of the matrix."
  ^AccelerateComplexMatrix [scalar ^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        [sr si] (real->complex scalar)
        result (complex-base/zeros rows cols)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[mr mi] (complex-base/mget m i j)
              [rr ri] (complex-div [sr si] [mr mi])]
          (complex-base/mset! result i j rr ri))))
    result))

(extend-type AccelerateComplexMatrix
  mp/PMatrixDivide

  (element-divide
    ([m]
     (divide-scalar-by-matrix [1.0 0.0] m))
    ([a b]
     (cond
       (instance? AccelerateComplexMatrix b)
       (do
         (ensure-compatible-shapes a b)
         (element-divide-matrices a b))

       (or (number? b) (and (vector? b) (= 2 (count b))))
       (divide-matrix-by-scalar a b)

       :else
       (let [b-matrix (to-accelerate-complex-matrix b)]
         (mp/element-divide a b-matrix))))))

;; =============================================================================
;; PMatrixProducts Protocol
;; =============================================================================

(defn- inner-product-complex
  "Compute the conjugated inner product (Hermitian inner product) using zdotc."
  [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [n (matrix-element-count a)
        a-data (for [i (range (.-rows a))
                     j (range (.-cols a))]
                 (complex-base/mget a i j))
        b-data (for [i (range (.-rows b))
                     j (range (.-cols b))]
                 (complex-base/mget b i j))]
    (blas/zdotc (vec a-data) (vec b-data))))

(defn- outer-product-complex
  "Compute the outer product of two complex vectors."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix x ^AccelerateComplexMatrix y]
  (let [m (matrix-element-count x)
        n (matrix-element-count y)
        result (complex-base/zeros m n)
        x-data (vec (for [i (range (.-rows x))
                          j (range (.-cols x))]
                      (complex-base/mget x i j)))
        y-data (vec (for [i (range (.-rows y))
                          j (range (.-cols y))]
                      (complex-base/mget y i j)))]
    (dotimes [i m]
      (dotimes [j n]
        (let [[xr xi] (nth x-data i)
              [yr yi] (nth y-data j)
              [rr ri] (complex-mul [xr xi] [yr yi])]
          (complex-base/mset! result i j rr ri))))
    result))

(extend-type AccelerateComplexMatrix
  mp/PMatrixProducts

  (inner-product [a b]
    (cond
      (instance? AccelerateComplexMatrix b)
      (do
        (let [a-len (matrix-element-count a)
              b-len (matrix-element-count b)]
          (when-not (== a-len b-len)
            (throw (IllegalArgumentException.
                    (str "Inner product requires arrays with same number of elements: "
                         a-len " vs " b-len)))))
        (inner-product-complex a b))

      (or (number? b) (and (vector? b) (= 2 (count b))))
      (let [[br bi] (real->complex b)
            sum (loop [i 0
                       j 0
                       sum-r 0.0
                       sum-i 0.0]
                  (if (< i (.-rows a))
                    (if (< j (.-cols a))
                      (let [[ar ai] (complex-base/mget a i j)]
                        (recur i (inc j) (+ sum-r ar) (+ sum-i ai)))
                      (recur (inc i) 0 sum-r sum-i))
                    [sum-r sum-i]))]
        (complex-mul sum [br bi]))

      :else
      (mp/inner-product a (to-accelerate-complex-matrix b))))

  (outer-product [a b]
    (cond
      (instance? AccelerateComplexMatrix b)
      (outer-product-complex a b)

      (or (number? b) (and (vector? b) (= 2 (count b))))
      (scale-matrix a b)

      :else
      (mp/outer-product a (to-accelerate-complex-matrix b)))))

;; =============================================================================
;; PTranspose Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PTranspose

  (transpose [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (cond
        (and (== rows 1) (== cols 1))
        (let [[r i] (complex-base/mget m 0 0)]
          (complex-base/->accelerate-complex-matrix [[[(double r) (double i)]]]))

        (== rows 1)
        (let [elements (vec (for [j (range cols)]
                              [(complex-base/mget m 0 j)]))]
          (complex-base/->accelerate-complex-matrix elements))

        (== cols 1)
        (let [elements [(vec (for [i (range rows)]
                               (complex-base/mget m i 0)))]]
          (complex-base/->accelerate-complex-matrix elements))

        :else
        (let [transposed-data (vec (for [i (range cols)]
                                     (vec (for [j (range rows)]
                                            (complex-base/mget m j i)))))]
          (complex-base/->accelerate-complex-matrix transposed-data))))))

;; =============================================================================
;; PNegation Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PNegation

  (negate [m]
    (scale-matrix m [-1.0 0.0])))

;; =============================================================================
;; PMatrixEquality Protocol
;; =============================================================================

(def ^:private ^:const complex-epsilon 1e-10)

(defn- shapes-match?
  "Check if two matrices have the same shape."
  [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (and (== (.-rows a) (.-rows b))
       (== (.-cols a) (.-cols b))))

(defn- elements-equal?
  "Check if all complex elements are approximately equal."
  [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)]
    (loop [i 0]
      (if (>= i rows)
        true
        (let [row-equal? (loop [j 0]
                           (if (>= j cols)
                             true
                             (let [[ar ai] (complex-base/mget a i j)
                                   [br bi] (complex-base/mget b i j)]
                               (if (complex-equals? [ar ai] [br bi] complex-epsilon)
                                 (recur (inc j))
                                 false))))]
          (if row-equal?
            (recur (inc i))
            false))))))

(defn- coerce-to-complex-matrix
  "Attempt to coerce a value to AccelerateComplexMatrix."
  [x]
  (cond
    (instance? AccelerateComplexMatrix x) x
    :else
    (try
      (to-accelerate-complex-matrix x)
      (catch Exception _ nil))))

(extend-type AccelerateComplexMatrix
  mp/PMatrixEquality
  (matrix-equals [a b]
    (if (instance? AccelerateComplexMatrix b)
      (and (shapes-match? a b)
           (elements-equal? a b))
      (if-let [b-matrix (coerce-to-complex-matrix b)]
        (try
          (and (shapes-match? a b-matrix)
               (elements-equal? a b-matrix))
          (finally
            (.close ^AccelerateComplexMatrix b-matrix)))
        false))))

;; =============================================================================
;; PMatrixEqualityEpsilon Protocol
;; =============================================================================

(defn- elements-equal-epsilon?
  "Check if all complex elements are equal within epsilon tolerance."
  [^AccelerateComplexMatrix a ^AccelerateComplexMatrix b ^double eps]
  (let [rows (.-rows a)
        cols (.-cols a)]
    (loop [i 0]
      (if (>= i rows)
        true
        (let [row-equal? (loop [j 0]
                           (if (>= j cols)
                             true
                             (let [[ar ai] (complex-base/mget a i j)
                                   [br bi] (complex-base/mget b i j)]
                               (if (complex-equals? [ar ai] [br bi] eps)
                                 (recur (inc j))
                                 false))))]
          (if row-equal?
            (recur (inc i))
            false))))))

(extend-type AccelerateComplexMatrix
  mp/PMatrixEqualityEpsilon
  (matrix-equals-epsilon [a b eps]
    (let [eps (double eps)]
      (if (instance? AccelerateComplexMatrix b)
        (and (shapes-match? a b)
             (elements-equal-epsilon? a b eps))
        (if-let [b-matrix (coerce-to-complex-matrix b)]
          (try
            (and (shapes-match? a b-matrix)
                 (elements-equal-epsilon? a b-matrix eps))
            (finally
              (.close ^AccelerateComplexMatrix b-matrix)))
          false)))))

;; =============================================================================
;; PSummable Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PSummable
  (element-sum [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (loop [i 0 j 0 sum-r 0.0 sum-i 0.0]
        (if (< i rows)
          (if (< j cols)
            (let [[r im] (complex-base/mget m i j)]
              (recur i (inc j) (+ sum-r r) (+ sum-i im)))
            (recur (inc i) 0 sum-r sum-i))
          [sum-r sum-i])))))

;; =============================================================================
;; PFunctionalOperations Protocol
;; =============================================================================

(defn- element-seq-impl
  "Return a lazy sequence of all complex elements in row-major order."
  [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (and (pos? rows) (pos? cols))
      (for [i (range rows)
            j (range cols)]
        (complex-base/mget m i j)))))

(defn- element-map-impl
  "Apply function f to each complex element, returning a new matrix."
  ^AccelerateComplexMatrix [f ^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (complex-base/zeros rows cols)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [val (complex-base/mget m i j)
              new-val (f val)
              [nr ni] (real->complex new-val)]
          (complex-base/mset! result i j nr ni))))
    result))

(extend-type AccelerateComplexMatrix
  mp/PFunctionalOperations

  (element-seq [m]
    (element-seq-impl m))

  (element-map [m f]
    (element-map-impl f m))

  (element-map! [m f]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (dotimes [i rows]
        (dotimes [j cols]
          (let [val (complex-base/mget m i j)
                new-val (f val)
                [nr ni] (real->complex new-val)]
            (complex-base/mset! m i j nr ni))))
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
;; PMatrixSlices Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PMatrixSlices

  (get-row [m i]
    (let [rows (.-rows m)
          cols (.-cols m)
          i (long i)]
      (when (or (< i 0) (>= i rows))
        (throw (IndexOutOfBoundsException.
                (str "Row index " i " out of bounds for matrix with " rows " rows"))))
      (let [row-elements (vec (for [j (range cols)]
                                (complex-base/mget m i j)))]
        (complex-base/->accelerate-complex-matrix [row-elements]))))

  (get-column [m j]
    (let [rows (.-rows m)
          cols (.-cols m)
          j (long j)]
      (when (or (< j 0) (>= j cols))
        (throw (IndexOutOfBoundsException.
                (str "Column index " j " out of bounds for matrix with " cols " columns"))))
      (let [col-elements (vec (for [i (range rows)]
                                [(complex-base/mget m i j)]))]
        (complex-base/->accelerate-complex-matrix col-elements))))

  (get-major-slice [m i]
    (mp/get-row m i)))

;; =============================================================================
;; PSubVector Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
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
      (let [elements (if is-row-vector?
                       [(vec (for [j (range start end)]
                               (complex-base/mget m 0 j)))]
                       (vec (for [i (range start end)]
                              [(complex-base/mget m i 0)])))]
        (complex-base/->accelerate-complex-matrix elements)))))

;; =============================================================================
;; PSubMatrix Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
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
        (throw (IndexOutOfBoundsException. (str "Row start index " row-start " cannot be negative"))))
      (when (< col-start 0)
        (throw (IndexOutOfBoundsException. (str "Column start index " col-start " cannot be negative"))))
      (when (< row-count 0)
        (throw (IllegalArgumentException. (str "Row count " row-count " cannot be negative"))))
      (when (< col-count 0)
        (throw (IllegalArgumentException. (str "Column count " col-count " cannot be negative"))))
      (when (> row-end rows)
        (throw (IndexOutOfBoundsException.
                (str "Submatrix row range [" row-start ", " row-end ") exceeds matrix bounds (rows=" rows ")"))))
      (when (> col-end cols)
        (throw (IndexOutOfBoundsException.
                (str "Submatrix column range [" col-start ", " col-end ") exceeds matrix bounds (cols=" cols ")"))))
      (let [sub-elements (vec (for [i (range row-count)]
                                (vec (for [j (range col-count)]
                                       (complex-base/mget m (+ row-start i) (+ col-start j))))))]
        (complex-base/->accelerate-complex-matrix sub-elements)))))

;; =============================================================================
;; Phase 3: Linear Algebra Protocols
;; =============================================================================

;; =============================================================================
;; PLUDecomposition Protocol
;; =============================================================================

(defn- extract-L-complex
  "Extract the lower triangular matrix L from packed LU result (complex)."
  [^doubles lu-packed ^long n]
  (let [result (double-array (* 2 n n))]
    (dotimes [j n]
      (dotimes [i n]
        (let [src-idx (* 2 (+ (* j n) i))
              dst-idx (* 2 (+ (* j n) i))]
          (cond
            (== i j)
            (do
              (aset result dst-idx 1.0)
              (aset result (inc dst-idx) 0.0))
            (> i j)
            (do
              (aset result dst-idx (aget lu-packed src-idx))
              (aset result (inc dst-idx) (aget lu-packed (inc src-idx))))
            :else
            (do
              (aset result dst-idx 0.0)
              (aset result (inc dst-idx) 0.0))))))
    result))

(defn- extract-U-complex
  "Extract the upper triangular matrix U from packed LU result (complex)."
  [^doubles lu-packed ^long n]
  (let [result (double-array (* 2 n n))]
    (dotimes [j n]
      (dotimes [i n]
        (let [src-idx (* 2 (+ (* j n) i))
              dst-idx (* 2 (+ (* j n) i))]
          (if (<= i j)
            (do
              (aset result dst-idx (aget lu-packed src-idx))
              (aset result (inc dst-idx) (aget lu-packed (inc src-idx))))
            (do
              (aset result dst-idx 0.0)
              (aset result (inc dst-idx) 0.0))))))
    result))

(defn- ipiv->permutation-matrix-complex
  "Convert LAPACK's IPIV pivot indices to a complex permutation matrix P."
  [^ints ipiv ^long n]
  (let [row-perm (int-array n)]
    (dotimes [i n]
      (aset row-perm i (int i)))
    (dotimes [i n]
      (let [pivot-idx (dec (aget ipiv i))]
        (when (not= i pivot-idx)
          (let [temp (aget row-perm i)]
            (aset row-perm i (aget row-perm pivot-idx))
            (aset row-perm pivot-idx temp)))))
    (let [result (double-array (* 2 n n))]
      (dotimes [i n]
        (let [orig-row (aget row-perm i)
              idx (* 2 (+ (* orig-row n) i))]
          (aset result idx 1.0)
          (aset result (inc idx) 0.0)))
      result)))

(defn- filter-return-keys
  [result options]
  (if-let [return-keys (:return options)]
    (select-keys result return-keys)
    result))

(extend-type AccelerateComplexMatrix
  mp/PLUDecomposition
  (lu [m options]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "LU decomposition requires a square matrix"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (matrix->interleaved-doubles m)
            result (lapack/lu-factorize data-arr n)
            lu-packed (:lu result)
            ipiv (:ipiv result)
            info (:info result)
            singular? (:singular? result)]
        (when (neg? info)
          (throw (ex-info "LAPACK zgetrf failed: invalid argument"
                          {:info info :argument (Math/abs info)})))
        (let [l-arr (extract-L-complex lu-packed n)
              u-arr (extract-U-complex lu-packed n)
              p-arr (ipiv->permutation-matrix-complex ipiv n)
              L (interleaved-doubles->matrix l-arr n n)
              U (interleaved-doubles->matrix u-arr n n)
              P (interleaved-doubles->matrix p-arr n n)
              full-result {:L L :U U :P P :singular? singular?}]
          (filter-return-keys full-result options))))))

;; =============================================================================
;; PQRDecomposition Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PQRDecomposition
  (qr [m options]
    (let [rows (.-rows m)
          cols (.-cols m)
          min-dim (min rows cols)
          data-arr (matrix->interleaved-doubles m)
          {:keys [Q R info]} (lapack/qr-factorize data-arr rows cols)]
      (when (neg? info)
        (throw (ex-info "LAPACK QR factorization failed: invalid argument"
                        {:info info :argument (Math/abs info)})))
      (when-not (zero? info)
        (throw (ex-info "LAPACK QR factorization failed"
                        {:info info})))
      (let [Q-mat (interleaved-doubles->matrix Q rows min-dim)
            R-mat (interleaved-doubles->matrix R min-dim cols)
            full-result {:Q Q-mat :R R-mat}]
        (filter-return-keys full-result options)))))

;; =============================================================================
;; PSVDDecomposition Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PSVDDecomposition
  (svd [m options]
    (let [rows (.-rows m)
          cols (.-cols m)
          min-dim (min rows cols)
          data-arr (matrix->interleaved-doubles m)
          {:keys [U S VT u-rows u-cols vt-rows vt-cols info]}
          (lapack/svd data-arr rows cols)]
      (when (neg? info)
        (throw (ex-info "LAPACK zgesdd failed: invalid argument"
                        {:info info :argument (Math/abs info)})))
      (when (pos? info)
        (throw (ex-info "SVD did not converge"
                        {:info info :message "ZBDSDC did not converge"})))
      (let [U-mat (interleaved-doubles->matrix U u-rows u-cols)
            ;; S contains real singular values, return as-is
            S-vec S
            VT-mat (interleaved-doubles->matrix VT vt-rows vt-cols)
            full-result {:U U-mat :S S-vec :VT VT-mat}]
        (filter-return-keys full-result options)))))

;; =============================================================================
;; PEigenDecomposition Protocol
;; Not in core.matrix but we can add our own
;; =============================================================================

;; =============================================================================
;; PSolveLinear Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PSolveLinear
  (solve [a b]
    (let [rows (.-rows a)
          cols (.-cols a)]
      (when-not (== rows cols)
        (throw (ex-info "solve requires a square matrix"
                        {:rows rows :cols cols})))
      (let [n rows
            a-arr (matrix->interleaved-doubles a)
            b-arr (cond
                    (instance? AccelerateComplexMatrix b)
                    (let [b-m ^AccelerateComplexMatrix b
                          b-rows (.-rows b-m)
                          arr (double-array (* 2 b-rows))]
                      (dotimes [i b-rows]
                        (let [[r im] (complex-base/mget b-m i 0)]
                          (aset arr (* 2 i) r)
                          (aset arr (inc (* 2 i)) im)))
                      arr)

                    (sequential? b)
                    (let [b-seq (vec b)
                          arr (double-array (* 2 (count b-seq)))]
                      (doseq [[i elem] (map-indexed vector b-seq)]
                        (let [[r im] (real->complex elem)]
                          (aset arr (* 2 i) r)
                          (aset arr (inc (* 2 i)) im)))
                      arr)

                    :else
                    (throw (ex-info "b must be a vector or AccelerateComplexMatrix"
                                    {:type (type b)})))
            result (lapack/linear-solve a-arr b-arr n)]
        (if (zero? (:info result))
          (let [x-pairs (:x result)
                x-arr (double-array (* 2 n))]
            (doseq [[i [r im]] (map-indexed vector x-pairs)]
              (aset x-arr (* 2 i) r)
              (aset x-arr (inc (* 2 i)) im))
            (interleaved-doubles->matrix x-arr n 1))
          (throw (ex-info "Matrix is singular"
                          {:info (:info result)})))))))

;; =============================================================================
;; PLeastSquares Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PLeastSquares
  (least-squares [a b]
    (let [rows (.-rows a)
          cols (.-cols a)
          a-arr (matrix->interleaved-doubles a)
          b-arr (cond
                  (instance? AccelerateComplexMatrix b)
                  (let [b-m ^AccelerateComplexMatrix b
                        b-rows (.-rows b-m)
                        arr (double-array (* 2 b-rows))]
                    (dotimes [i b-rows]
                      (let [[r im] (complex-base/mget b-m i 0)]
                        (aset arr (* 2 i) r)
                        (aset arr (inc (* 2 i)) im)))
                    arr)

                  (sequential? b)
                  (let [b-seq (vec b)
                        arr (double-array (* 2 (count b-seq)))]
                    (doseq [[i elem] (map-indexed vector b-seq)]
                      (let [[r im] (real->complex elem)]
                        (aset arr (* 2 i) r)
                        (aset arr (inc (* 2 i)) im)))
                    arr)

                  :else
                  (throw (ex-info "b must be a vector or AccelerateComplexMatrix"
                                  {:type (type b)})))
          result (lapack/least-squares a-arr b-arr rows cols)]
      (if (zero? (:info result))
        (let [x-pairs (:x result)
              x-len (if (>= rows cols) cols rows)
              x-arr (double-array (* 2 x-len))]
          (doseq [[i [r im]] (map-indexed vector (take x-len x-pairs))]
            (aset x-arr (* 2 i) r)
            (aset x-arr (inc (* 2 i)) im))
          (interleaved-doubles->matrix x-arr x-len 1))
        (throw (ex-info "Least squares failed"
                        {:info (:info result)}))))))

;; =============================================================================
;; PMatrixOps Protocol
;; =============================================================================

(extend-type AccelerateComplexMatrix
  mp/PMatrixOps
  (trace [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for trace operation"
                        {:rows rows :cols cols})))
      (loop [i 0 sum-r 0.0 sum-i 0.0]
        (if (>= i rows)
          [sum-r sum-i]
          (let [[r im] (complex-base/mget m i i)]
            (recur (inc i) (+ sum-r r) (+ sum-i im)))))))

  (determinant [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for determinant"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (matrix->interleaved-doubles m)
            result (lapack/lu-factorize data-arr n)
            lu (:lu result)
            ipiv (:ipiv result)
            info (:info result)]
        (if (pos? info)
          [0.0 0.0]  ; Singular matrix
          (let [;; Count sign changes from pivoting
                sign (loop [i 0 s 1]
                       (if (>= i n)
                         s
                         (recur (inc i)
                                (if (not= (inc i) (aget ^ints ipiv i)) (- s) s))))
                ;; Multiply diagonal elements
                diag-prod (loop [i 0 prod-r 1.0 prod-i 0.0]
                            (if (>= i n)
                              [prod-r prod-i]
                              (let [idx (* 2 (+ (* i n) i))
                                    dr (aget ^doubles lu idx)
                                    di (aget ^doubles lu (inc idx))
                                    [nr ni] (complex-mul [prod-r prod-i] [dr di])]
                                (recur (inc i) nr ni))))]
            (complex-scale diag-prod sign))))))

  (inverse [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for inverse"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (matrix->interleaved-doubles m)
            result (lapack/matrix-inverse data-arr n)]
        (if (nil? (:inv result))
          (throw (ex-info "Matrix is singular"
                          {:info (:info result)}))
          (interleaved-doubles->matrix (:inv result) n n))))))

;; =============================================================================
;; Complex-Specific Operations (Extensions)
;; =============================================================================

(defn conjugate-transpose
  "Compute the conjugate transpose (Hermitian transpose) of a complex matrix.
   This is A^H where A^H[i,j] = conj(A[j,i])."
  ^AccelerateComplexMatrix [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (complex-base/zeros cols rows)]
    (dotimes [i rows]
      (dotimes [j cols]
        (let [[r im] (complex-base/mget m i j)]
          (complex-base/mset! result j i r (- im)))))
    result))

(defn hermitian?
  "Check if a matrix is Hermitian (equal to its conjugate transpose)."
  [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (== rows cols)
      (every? true?
              (for [i (range rows)
                    j (range i rows)]
                (let [[aij-r aij-i] (complex-base/mget m i j)
                      [aji-r aji-i] (complex-base/mget m j i)]
                  (and (<= (Math/abs (- aij-r aji-r)) complex-epsilon)
                       (<= (Math/abs (+ aij-i aji-i)) complex-epsilon))))))))

(defn eigenvalue-decomposition
  "Compute eigenvalue decomposition of a complex matrix.
   For general matrices, uses zgeev.
   For Hermitian matrices, uses zheev (more efficient, returns real eigenvalues).

   Returns:
     {:eigenvalues ... :eigenvectors ...}"
  [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when-not (== rows cols)
      (throw (ex-info "Eigenvalue decomposition requires a square matrix"
                      {:rows rows :cols cols})))
    (let [n rows
          data-arr (matrix->interleaved-doubles m)]
      (if (hermitian? m)
        ;; Use zheev for Hermitian matrices - eigenvalues are real
        (let [result (lapack/hermitian-eigenvalue data-arr n)]
          {:eigenvalues (:eigenvalues result)  ; Real eigenvalues
           :eigenvectors (when (:eigenvectors result)
                           (interleaved-doubles->matrix (:eigenvectors result) n n))
           :hermitian? true
           :info (:info result)})
        ;; Use zgeev for general complex matrices
        (let [result (lapack/eigenvalue-decomposition data-arr n)]
          {:eigenvalues (:eigenvalues result)  ; Complex eigenvalues as [[r i] ...]
           :eigenvectors (when (:eigenvectors result)
                           (interleaved-doubles->matrix (:eigenvectors result) n n))
           :hermitian? false
           :info (:info result)})))))
