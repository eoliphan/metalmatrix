(ns metalmatrix.impl.protocols.arithmetic
  "Arithmetic protocol implementations for core.matrix compatibility.

   This namespace implements element-wise matrix arithmetic operations
   using Apple Accelerate framework via optimized BLAS functions.

   PMatrixAdd (immutable operations):
   - matrix-add: Add two matrices element-wise, returning a new matrix
   - matrix-sub: Subtract matrices element-wise, returning a new matrix
   Uses BLAS daxpy function (y = alpha*x + y).

   PMatrixAddMutable (in-place operations):
   - matrix-add!: Add to matrix in-place, modifying the first argument
   - matrix-sub!: Subtract from matrix in-place, modifying the first argument

   PMatrixScaling (immutable scaling):
   - scale: Scale matrix by scalar, returning a new matrix
   - pre-scale: Scalar * matrix (same as scale, for commutativity)
   Uses BLAS dscal function (x = alpha*x).

   PMatrixMutableScaling (in-place scaling):
   - scale!: Scale matrix in-place, modifying and returning the matrix
   Uses BLAS dscal function (x = alpha*x).

   For broadcasting (scalar + matrix), the scalar is broadcast across
   all elements of the matrix.

   Cross-Type Coercion:
   - double + float -> double (widening float to double)
   - double + complex -> complex (widening double to complex)
   Type hierarchy: float -> double -> complex"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.impl.complex :as complex-base]
            [metalmatrix.native.ffi :as ffi])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (metalmatrix.impl.float AccelerateFloatMatrix)
           (metalmatrix.impl.complex AccelerateComplexMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(def ^:private ^ValueLayout double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(defn- ensure-compatible-shapes
  "Check that two matrices have the same shape for element-wise operations.
   Throws IllegalArgumentException if shapes don't match."
  [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [a-rows (.-rows a)
        a-cols (.-cols a)
        b-rows (.-rows b)
        b-cols (.-cols b)]
    (when-not (and (== a-rows b-rows) (== a-cols b-cols))
      (throw (IllegalArgumentException.
              (str "Matrix shapes do not match: [" a-rows " " a-cols "] vs ["
                   b-rows " " b-cols "]"))))))

(defn- matrix-element-count
  "Return the total number of elements in a matrix."
  ^long [^AccelerateMatrix m]
  (* (.-rows m) (.-cols m)))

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

(defn- add-matrices!
  "Add matrix a to matrix b in place: b = a + b (b is modified).
   Uses cblas_daxpy with alpha=1.0: y = 1.0*x + y.
   Both matrices must have the same shape and be stored contiguously."
  [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [n (int (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callDaxpy n 1.0 a-data 1 b-data 1))
  b)

(defn- subtract-from-matrix!
  "Subtract matrix b from matrix a in place: a = a - b (a is modified).
   Uses cblas_daxpy with alpha=-1.0: y = -1.0*x + y (where y=a, x=b).
   Both matrices must have the same shape and be stored contiguously."
  [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [n (int (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    ;; a = -1.0 * b + a
    (MethodHandles/callDaxpy n -1.0 b-data 1 a-data 1))
  a)

(defn- add-scalar-to-matrix
  "Add a scalar value to every element of the matrix.
   Returns a new matrix with the result."
  ^AccelerateMatrix [^AccelerateMatrix m ^double scalar]
  (let [result (clone-matrix-native m)
        n (matrix-element-count m)
        data ^MemorySegment (.-data result)]
    ;; Add scalar to each element
    (dotimes [i n]
      (.setAtIndex data double-layout i
                   (+ (.getAtIndex data double-layout i) scalar)))
    result))

(defn- subtract-scalar-from-matrix
  "Subtract a scalar value from every element of the matrix.
   Returns a new matrix with the result."
  ^AccelerateMatrix [^AccelerateMatrix m ^double scalar]
  (add-scalar-to-matrix m (- scalar)))

(defn- subtract-matrix-from-scalar
  "Subtract every element of the matrix from a scalar value: scalar - matrix.
   Returns a new matrix with the result."
  ^AccelerateMatrix [^double scalar ^AccelerateMatrix m]
  (let [result (clone-matrix-native m)
        n (matrix-element-count m)
        data ^MemorySegment (.-data result)]
    ;; Negate each element and add scalar: result[i] = scalar - m[i]
    (dotimes [i n]
      (.setAtIndex data double-layout i
                   (- scalar (.getAtIndex data double-layout i))))
    result))

(defn- to-accelerate-matrix
  "Convert value to AccelerateMatrix if it isn't already.
   Handles: AccelerateMatrix (identity), AccelerateFloatMatrix (widening),
   scalars, and nested vectors."
  [x]
  (cond
    ;; Same type - no conversion needed
    (instance? AccelerateMatrix x) x

    ;; Scalar - create 1x1 matrix
    (number? x) (base/->accelerate-matrix [[(double x)]])

    ;; Widening from float - promote to double
    (instance? AccelerateFloatMatrix x)
    (let [m ^AccelerateFloatMatrix x
          rows (.-rows m)
          cols (.-cols m)
          data (vec (for [i (range rows)]
                      (vec (for [j (range cols)]
                             (double (float-base/mget m i j))))))]
      (base/->accelerate-matrix data))

    ;; AccelerateComplexMatrix - cannot narrow (would lose imaginary part)
    ;; Return nil to signal the caller should promote to complex instead
    (instance? AccelerateComplexMatrix x)
    nil

    ;; Other types - try to convert as nested vectors
    :else (base/->accelerate-matrix x)))

(defn- scale-matrix!
  "Scale all elements of a matrix in-place by a scalar value.
   Uses cblas_dscal: x = alpha * x
   Returns the modified matrix."
  [^AccelerateMatrix m ^double alpha]
  (let [n (int (matrix-element-count m))
        data ^MemorySegment (.-data m)]
    (MethodHandles/callDscal n alpha data 1))
  m)

;; =============================================================================
;; PMatrixAdd Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixAdd

  (matrix-add [a b]
    ;; Add matrix a and b element-wise, returning a new matrix.
    ;; Handles: matrix+matrix, matrix+scalar, scalar+matrix (via protocols)
    (cond
      ;; Same type - use double BLAS
      (instance? AccelerateMatrix b)
      (do
        (ensure-compatible-shapes a b)
        ;; Clone b and add a to it
        (let [result (clone-matrix-native b)]
          (add-matrices! a result)))

      ;; Matrix + Scalar case (broadcast scalar to all elements)
      (number? b)
      (add-scalar-to-matrix a (double b))

      ;; Cross-type: double + float -> double (widen float to double)
      (instance? AccelerateFloatMatrix b)
      (let [b-promoted (to-accelerate-matrix b)]
        (mp/matrix-add a b-promoted))

      ;; Cross-type: double + complex -> complex (promote double to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))]
        (mp/matrix-add a-promoted b))

      ;; Matrix + other (try to convert to matrix)
      :else
      (if-let [b-matrix (to-accelerate-matrix b)]
        (mp/matrix-add a b-matrix)
        ;; If conversion failed (e.g., complex), try promoting a to complex
        (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))
              b-complex (complex-base/->accelerate-complex-matrix b)]
          (mp/matrix-add a-promoted b-complex)))))

  (matrix-sub [a b]
    ;; Subtract matrix b from matrix a element-wise, returning a new matrix.
    ;; Handles: matrix-matrix, matrix-scalar, scalar-matrix (via protocols)
    (cond
      ;; Same type - use double BLAS
      (instance? AccelerateMatrix b)
      (do
        (ensure-compatible-shapes a b)
        ;; Clone a and subtract b from it
        (let [result (clone-matrix-native a)]
          (subtract-from-matrix! result b)))

      ;; Matrix - Scalar case (subtract scalar from all elements)
      (number? b)
      (subtract-scalar-from-matrix a (double b))

      ;; Cross-type: double - float -> double (widen float to double)
      (instance? AccelerateFloatMatrix b)
      (let [b-promoted (to-accelerate-matrix b)]
        (mp/matrix-sub a b-promoted))

      ;; Cross-type: double - complex -> complex (promote double to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))]
        (mp/matrix-sub a-promoted b))

      ;; Matrix - other (try to convert to matrix)
      :else
      (if-let [b-matrix (to-accelerate-matrix b)]
        (mp/matrix-sub a b-matrix)
        ;; If conversion failed (e.g., complex), try promoting a to complex
        (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))
              b-complex (complex-base/->accelerate-complex-matrix b)]
          (mp/matrix-sub a-promoted b-complex))))))

;; =============================================================================
;; PMatrixAddMutable Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixAddMutable

  (matrix-add! [m a]
    ;; Add 'a' to matrix 'm' in-place, returning 'm'.
    ;; Uses cblas_daxpy: y = alpha*x + y, with alpha=1.0, x=a, y=m
    (cond
      ;; Matrix + Matrix case (in-place)
      (instance? AccelerateMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (add-matrices! a m))

      ;; Matrix + Scalar case (in-place)
      (number? a)
      (let [n (matrix-element-count m)
            data ^MemorySegment (.-data m)
            scalar (double a)]
        (dotimes [i n]
          (.setAtIndex data double-layout i
                       (+ (.getAtIndex data double-layout i) scalar)))
        m)

      ;; Matrix + other (try to convert to matrix)
      :else
      (let [a-matrix (to-accelerate-matrix a)]
        (mp/matrix-add! m a-matrix))))

  (matrix-sub! [m a]
    ;; Subtract 'a' from matrix 'm' in-place, returning 'm'.
    ;; Uses cblas_daxpy: y = alpha*x + y, with alpha=-1.0, x=a, y=m
    (cond
      ;; Matrix - Matrix case (in-place)
      (instance? AccelerateMatrix a)
      (do
        (ensure-compatible-shapes m a)
        (subtract-from-matrix! m a))

      ;; Matrix - Scalar case (in-place)
      (number? a)
      (let [n (matrix-element-count m)
            data ^MemorySegment (.-data m)
            scalar (double a)]
        (dotimes [i n]
          (.setAtIndex data double-layout i
                       (- (.getAtIndex data double-layout i) scalar)))
        m)

      ;; Matrix - other (try to convert to matrix)
      :else
      (let [a-matrix (to-accelerate-matrix a)]
        (mp/matrix-sub! m a-matrix)))))

;; =============================================================================
;; PMatrixScaling Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixScaling

  (scale [m a]
    ;; Scale matrix m by scalar a, returning a new matrix.
    ;; Uses cblas_dscal: x = alpha * x on a clone of the matrix.
    (let [result (clone-matrix-native m)]
      (scale-matrix! result (double a))))

  (pre-scale [m a]
    ;; Pre-scale: a * m (scalar * matrix).
    ;; Since scalar multiplication is commutative, this is the same as scale.
    (mp/scale m a)))

;; =============================================================================
;; PMatrixMutableScaling Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixMutableScaling

  (scale! [m a]
    ;; Scale matrix m by scalar a in-place, returning the modified matrix.
    ;; Uses cblas_dscal: x = alpha * x directly on the matrix data.
    (scale-matrix! m (double a))))

;; =============================================================================
;; Number + AccelerateMatrix Support
;; =============================================================================
;; To support scalar + matrix where the scalar is on the left side,
;; we extend Number to handle AccelerateMatrix on the right side.

(extend-type Number
  mp/PMatrixAdd

  (matrix-add [a b]
    (cond
      ;; Scalar + Matrix case
      (instance? AccelerateMatrix b)
      (add-scalar-to-matrix b (double a))

      ;; Scalar + Scalar case (let the default implementation handle it)
      (number? b)
      (+ (double a) (double b))

      ;; Scalar + other (try to convert)
      :else
      (let [b-matrix (to-accelerate-matrix b)]
        (if (instance? AccelerateMatrix b-matrix)
          (add-scalar-to-matrix b-matrix (double a))
          (+ (double a) (double b))))))

  (matrix-sub [a b]
    (cond
      ;; Scalar - Matrix case
      (instance? AccelerateMatrix b)
      (subtract-matrix-from-scalar (double a) b)

      ;; Scalar - Scalar case (let the default implementation handle it)
      (number? b)
      (- (double a) (double b))

      ;; Scalar - other (try to convert)
      :else
      (let [b-matrix (to-accelerate-matrix b)]
        (if (instance? AccelerateMatrix b-matrix)
          (subtract-matrix-from-scalar (double a) b-matrix)
          (- (double a) (double b)))))))

;; =============================================================================
;; PMatrixMultiply Protocol Implementation (Element-wise)
;; =============================================================================
;; NOTE: Despite the name, element-multiply is element-wise multiplication,
;; not matrix multiplication. Matrix multiply is handled separately.

(defn- element-multiply-matrices!
  "Element-wise multiply matrix a by matrix b, storing result in c.
   Uses vDSP_vmulD: C[i] = A[i] * B[i]
   All matrices must have the same shape and be stored contiguously."
  [^AccelerateMatrix a ^AccelerateMatrix b ^AccelerateMatrix c]
  (let [n (long (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        c-data ^MemorySegment (.-data c)]
    (MethodHandles/callVmulD a-data b-data c-data n))
  c)

(defn- multiply-matrix-by-scalar
  "Multiply every element of the matrix by a scalar value.
   Returns a new matrix with the result.
   Note: This is the same as scale, but provided for element-multiply API."
  ^AccelerateMatrix [^AccelerateMatrix m ^double scalar]
  (let [result (clone-matrix-native m)]
    (scale-matrix! result scalar)))

;; =============================================================================
;; Matrix Multiplication Helpers (cblas_dgemm)
;; =============================================================================

;; CBLAS constants
(def ^:private ^:const CblasColMajor (int 102))
(def ^:private ^:const CblasNoTrans (int 111))

(defn- ensure-multiply-compatible-shapes
  "Check that matrices A and B are compatible for multiplication (A * B).
   A must be (M x K) and B must be (K x N).
   Throws IllegalArgumentException if dimensions don't match."
  [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [a-cols (.-cols a)
        b-rows (.-rows b)]
    (when-not (== a-cols b-rows)
      (throw (IllegalArgumentException.
              (str "Matrix dimensions incompatible for multiplication: "
                   "A is [" (.-rows a) " " a-cols "], "
                   "B is [" b-rows " " (.-cols b) "]. "
                   "A's columns (" a-cols ") must equal B's rows (" b-rows ")"))))))

(defn- matrix-multiply-native!
  "Perform matrix multiplication C = A * B using cblas_dgemm.
   A is (M x K), B is (K x N), C is (M x N).
   C must be pre-allocated with the correct dimensions.
   Modifies C in place and returns it.

   For column-major storage with cblas_dgemm:
   - Order = CblasColMajor (102)
   - TransA = CblasNoTrans (111)
   - TransB = CblasNoTrans (111)
   - M = rows of C (= rows of A)
   - N = cols of C (= cols of B)
   - K = cols of A (= rows of B)
   - lda = stride of A (leading dimension)
   - ldb = stride of B (leading dimension)
   - ldc = stride of C (leading dimension)"
  ^AccelerateMatrix [^AccelerateMatrix a ^AccelerateMatrix b ^AccelerateMatrix c]
  (let [m (int (.-rows a))         ; rows of result (rows of A)
        n (int (.-cols b))         ; cols of result (cols of B)
        k (int (.-cols a))         ; inner dimension (cols of A = rows of B)
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        c-data ^MemorySegment (.-data c)
        lda (int (.-stride a))
        ldb (int (.-stride b))
        ldc (int (.-stride c))]
    ;; C = 1.0 * A * B + 0.0 * C
    (MethodHandles/callDgemm CblasColMajor CblasNoTrans CblasNoTrans
                             m n k
                             1.0 a-data lda
                             b-data ldb
                             0.0 c-data ldc))
  c)

(extend-type AccelerateMatrix
  mp/PMatrixMultiply

  (element-multiply [a b]
    ;; Element-wise multiplication of a and b, returning a new matrix.
    ;; Handles: matrix*matrix, matrix*scalar
    (cond
      ;; Same type - use double BLAS
      (instance? AccelerateMatrix b)
      (do
        (ensure-compatible-shapes a b)
        (let [result (clone-matrix-native a)]
          (element-multiply-matrices! a b result)))

      ;; Matrix * Scalar case (broadcast scalar to all elements)
      (number? b)
      (multiply-matrix-by-scalar a (double b))

      ;; Cross-type: double * float -> double (widen float to double)
      (instance? AccelerateFloatMatrix b)
      (let [b-promoted (to-accelerate-matrix b)]
        (mp/element-multiply a b-promoted))

      ;; Cross-type: double * complex -> complex (promote double to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))]
        (mp/element-multiply a-promoted b))

      ;; Matrix * other (try to convert to matrix)
      :else
      (if-let [b-matrix (to-accelerate-matrix b)]
        (mp/element-multiply a b-matrix)
        (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))]
          (mp/element-multiply a-promoted (complex-base/->accelerate-complex-matrix b))))))

  (matrix-multiply [a b]
    ;; True matrix multiplication A * B using cblas_dgemm
    ;; Returns a new matrix C = A * B
    (cond
      ;; Same type - use double BLAS
      (instance? AccelerateMatrix b)
      (do
        (ensure-multiply-compatible-shapes a b)
        (let [m (.-rows a)
              n (.-cols b)
              ;; Create result matrix with column-major storage
              result (base/zeros m n :column-major? true)]
          (matrix-multiply-native! a b result)))

      ;; Matrix * Scalar case - delegate to PMatrixScaling
      (number? b)
      (mp/scale a (double b))

      ;; Cross-type: double @ float -> double (widen float to double)
      (instance? AccelerateFloatMatrix b)
      (let [b-promoted (to-accelerate-matrix b)]
        (mp/matrix-multiply a b-promoted))

      ;; Cross-type: double @ complex -> complex (promote double to complex)
      (instance? AccelerateComplexMatrix b)
      (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))]
        (mp/matrix-multiply a-promoted b))

      ;; Matrix * other (try to convert to matrix)
      :else
      (if-let [b-matrix (to-accelerate-matrix b)]
        (mp/matrix-multiply a b-matrix)
        (let [a-promoted (complex-base/from-real-matrix (base/matrix->nested-vectors a))]
          (mp/matrix-multiply a-promoted (complex-base/->accelerate-complex-matrix b)))))))

;; =============================================================================
;; PMatrixDivide Protocol Implementation (Element-wise)
;; =============================================================================

(defn- element-divide-matrices!
  "Element-wise divide matrix a by matrix b, storing result in c.
   Uses vDSP_vdivD: C[i] = A[i] / B[i]
   All matrices must have the same shape and be stored contiguously.
   Division by zero produces Inf or NaN as per IEEE 754."
  [^AccelerateMatrix a ^AccelerateMatrix b ^AccelerateMatrix c]
  (let [n (long (matrix-element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        c-data ^MemorySegment (.-data c)]
    (MethodHandles/callVdivD a-data b-data c-data n))
  c)

(defn- divide-matrix-by-scalar
  "Divide every element of the matrix by a scalar value.
   Returns a new matrix with the result."
  ^AccelerateMatrix [^AccelerateMatrix m ^double scalar]
  ;; Use scale with 1/scalar (more efficient than element-wise loop)
  (let [result (clone-matrix-native m)]
    (scale-matrix! result (/ 1.0 scalar))))

(defn- divide-scalar-by-matrix
  "Divide a scalar value by every element of the matrix: scalar / matrix.
   Returns a new matrix with the result."
  ^AccelerateMatrix [^double scalar ^AccelerateMatrix m]
  (let [result (clone-matrix-native m)
        n (matrix-element-count m)
        data ^MemorySegment (.-data result)]
    (dotimes [i n]
      (.setAtIndex data double-layout i
                   (/ scalar (.getAtIndex data double-layout i))))
    result))

(extend-type AccelerateMatrix
  mp/PMatrixDivide

  (element-divide
    ;; Unary: compute reciprocal of each element (1 / m)
    ([m]
     (divide-scalar-by-matrix 1.0 m))
    ;; Binary: element-wise division of a by b
    ([a b]
     ;; Element-wise division of a by b, returning a new matrix.
     ;; Handles: matrix/matrix, matrix/scalar
     (cond
       ;; Matrix / Matrix case (element-wise)
       (instance? AccelerateMatrix b)
       (do
         (ensure-compatible-shapes a b)
         (let [result (clone-matrix-native a)]
           (element-divide-matrices! a b result)))

       ;; Matrix / Scalar case (divide all elements by scalar)
       (number? b)
       (divide-matrix-by-scalar a (double b))

       ;; Matrix / other (try to convert to matrix)
       :else
       (let [b-matrix (to-accelerate-matrix b)]
         (mp/element-divide a b-matrix))))))

;; =============================================================================
;; Number / AccelerateMatrix Support
;; =============================================================================
;; To support scalar / matrix where the scalar is on the left side,
;; we extend Number to handle AccelerateMatrix on the right side.

(extend-type Number
  mp/PMatrixDivide

  (element-divide
    ;; Unary: 1 / scalar - not meaningful for scalar, return reciprocal
    ([a]
     (/ 1.0 (double a)))
    ;; Binary: scalar / b
    ([a b]
     (cond
       ;; Scalar / Matrix case
       (instance? AccelerateMatrix b)
       (divide-scalar-by-matrix (double a) b)

       ;; Scalar / Scalar case
       (number? b)
       (/ (double a) (double b))

       ;; Scalar / other (try to convert)
       :else
       (let [b-matrix (to-accelerate-matrix b)]
         (if (instance? AccelerateMatrix b-matrix)
           (divide-scalar-by-matrix (double a) b-matrix)
           (/ (double a) (double b))))))))

;; =============================================================================
;; Number * AccelerateMatrix Support for PMatrixMultiply
;; =============================================================================

(extend-type Number
  mp/PMatrixMultiply

  (element-multiply [a b]
    ;; Scalar * element (element-wise)
    (cond
      (instance? AccelerateMatrix b)
      (multiply-matrix-by-scalar b (double a))

      (number? b)
      (* (double a) (double b))

      :else
      (let [b-matrix (to-accelerate-matrix b)]
        (if (instance? AccelerateMatrix b-matrix)
          (multiply-matrix-by-scalar b-matrix (double a))
          (* (double a) (double b))))))

  (matrix-multiply [a b]
    ;; Scalar * matrix multiplication
    ;; For scalar * matrix, we just scale the matrix
    (cond
      (instance? AccelerateMatrix b)
      (mp/scale b (double a))

      (number? b)
      (* (double a) (double b))

      :else
      (let [b-matrix (to-accelerate-matrix b)]
        (if (instance? AccelerateMatrix b-matrix)
          (mp/scale b-matrix (double a))
          (* (double a) (double b)))))))

;; =============================================================================
;; PMatrixProducts Protocol Implementation (inner/outer product)
;; =============================================================================

(defn- is-vector?
  "Check if a matrix is a vector (either row vector [1,n] or column vector [n,1])."
  [^AccelerateMatrix m]
  (or (== 1 (.-rows m))
      (== 1 (.-cols m))))

(defn- vector-length
  "Get the length of a vector (row or column)."
  ^long [^AccelerateMatrix m]
  (* (.-rows m) (.-cols m)))

(defn- inner-product-native
  "Compute the inner product (dot product) of two vectors using cblas_ddot.
   Both vectors must have the same number of elements.
   Returns a scalar (double)."
  ^double [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [n (int (vector-length a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callDdot n a-data 1 b-data 1)))

(defn- outer-product-native
  "Compute the outer product of two vectors using cblas_dger.
   For column vector x (m x 1) and row vector y (1 x n):
   Result is an m x n matrix where result[i,j] = x[i] * y[j].

   cblas_dger computes: A = alpha * x * y^T + A
   We start with a zero matrix A and use alpha=1.0 to compute x * y^T."
  ^AccelerateMatrix [^AccelerateMatrix x ^AccelerateMatrix y]
  (let [m (int (vector-length x))       ; length of x vector (rows of result)
        n (int (vector-length y))       ; length of y vector (cols of result)
        ;; Create a zero matrix for the result (column-major for BLAS)
        result (base/zeros m n :column-major? true)
        x-data ^MemorySegment (.-data x)
        y-data ^MemorySegment (.-data y)
        result-data ^MemorySegment (.-data result)
        lda (int m)]                    ; leading dimension = number of rows for col-major
    ;; cblas_dger: A = alpha * x * y^T + A
    ;; With A starting at zero, this gives us x * y^T
    (MethodHandles/callDger CblasColMajor m n 1.0 x-data 1 y-data 1 result-data lda)
    result))

(extend-type AccelerateMatrix
  mp/PMatrixProducts

  (inner-product [a b]
    ;; Compute the inner product (dot product) of two arrays.
    ;; For vectors, this is the scalar sum of element-wise products.
    ;; For matrices, computes trace(A^T * B).
    (cond
      ;; Both are AccelerateMatrix
      (instance? AccelerateMatrix b)
      (do
        ;; Ensure both have the same number of elements
        (let [a-len (vector-length a)
              b-len (vector-length b)]
          (when-not (== a-len b-len)
            (throw (IllegalArgumentException.
                    (str "Inner product requires arrays with same number of elements: "
                         a-len " vs " b-len)))))
        (inner-product-native a b))

      ;; Scalar case - inner product with scalar is element sum * scalar
      (number? b)
      (let [n (vector-length a)
            data ^MemorySegment (.-data a)
            sum (loop [i 0 acc 0.0]
                  (if (< i n)
                    (recur (inc i) (+ acc (.getAtIndex data double-layout i)))
                    acc))]
        (* sum (double b)))

      ;; Convert other to AccelerateMatrix
      :else
      (mp/inner-product a (to-accelerate-matrix b))))

  (outer-product [a b]
    ;; Compute the outer product of two arrays.
    ;; For vectors x (length m) and y (length n), produces an m x n matrix.
    (cond
      ;; Both are AccelerateMatrix
      (instance? AccelerateMatrix b)
      (outer-product-native a b)

      ;; Scalar case - scale the matrix
      (number? b)
      (mp/scale a (double b))

      ;; Convert other to AccelerateMatrix
      :else
      (mp/outer-product a (to-accelerate-matrix b)))))
