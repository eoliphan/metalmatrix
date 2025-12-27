(ns metalmatrix.impl.coercion
  "Cross-type coercion for Metal Matrix types.

   This namespace provides automatic type promotion and explicit conversion
   functions for the three matrix types:
   - AccelerateFloatMatrix  (float32)
   - AccelerateMatrix       (double64)
   - AccelerateComplexMatrix (complex double)

   Coercion Hierarchy (widening conversions):
   - float -> double (exact, no precision loss)
   - float -> complex (exact, becomes real part with 0 imaginary)
   - double -> complex (exact, becomes real part with 0 imaginary)

   The `coerce-param` function in PCoercion converts the second argument
   to match the first argument's type when possible. For mixed operations,
   the result type follows the hierarchy:
   - float + double -> double
   - double + complex -> complex
   - float + complex -> complex

   Explicit conversion functions are provided:
   - `to-float` - convert any matrix to float (with precision loss warning for double->float)
   - `to-double` - convert any matrix to double
   - `to-complex` - convert any matrix to complex"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.impl.complex :as complex-base])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (metalmatrix.impl.float AccelerateFloatMatrix)
           (metalmatrix.impl.complex AccelerateComplexMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout ValueLayout$OfDouble ValueLayout$OfFloat)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Memory Layout Constants
;; =============================================================================

(def ^:private ^ValueLayout$OfDouble double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(def ^:private ^ValueLayout$OfFloat float-layout
  "The memory layout for a 32-bit float value."
  ValueLayout/JAVA_FLOAT)

;; =============================================================================
;; Type Hierarchy
;; =============================================================================

(def ^:const type-hierarchy
  "Type hierarchy for automatic promotion.
   Lower numbers are narrower types that promote to higher numbers."
  {:float 0
   :double 1
   :complex 2})

(defn matrix-element-type
  "Get the element type keyword for a matrix."
  [m]
  (cond
    (instance? AccelerateFloatMatrix m) :float
    (instance? AccelerateMatrix m) :double
    (instance? AccelerateComplexMatrix m) :complex
    :else (throw (IllegalArgumentException.
                  (str "Unknown matrix type: " (type m))))))

(defn wider-type
  "Return the wider of two types according to the promotion hierarchy."
  [type-a type-b]
  (let [rank-a (get type-hierarchy type-a)
        rank-b (get type-hierarchy type-b)]
    (when (or (nil? rank-a) (nil? rank-b))
      (throw (IllegalArgumentException.
              (str "Unknown type(s): " type-a ", " type-b))))
    (if (>= rank-a rank-b) type-a type-b)))

;; =============================================================================
;; Conversion: Float -> Double
;; =============================================================================

(defn float->double
  "Convert an AccelerateFloatMatrix to an AccelerateMatrix (double precision).
   This is an exact widening conversion with no precision loss.

   Arguments:
     m - AccelerateFloatMatrix instance

   Returns: AccelerateMatrix with the same values"
  ^AccelerateMatrix [^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (base/zeros rows cols :column-major? true)
        result-data ^MemorySegment (.-data ^AccelerateMatrix result)
        src-data ^MemorySegment (.-data m)
        src-stride (.-stride m)
        src-column-major? (.-column-major? m)]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [src-idx (if src-column-major?
                        (+ (* j src-stride) i)
                        (+ (* i src-stride) j))
              dst-idx (+ (* j rows) i)  ; result is always column-major
              val (double (.getAtIndex src-data float-layout src-idx))]
          (.setAtIndex result-data double-layout dst-idx val))))
    result))

;; =============================================================================
;; Conversion: Double -> Float (with precision warning)
;; =============================================================================

(defn double->float
  "Convert an AccelerateMatrix to an AccelerateFloatMatrix (single precision).
   WARNING: This is a narrowing conversion that may lose precision.

   Arguments:
     m - AccelerateMatrix instance

   Returns: AccelerateFloatMatrix with potentially reduced precision"
  ^AccelerateFloatMatrix [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (float-base/zeros rows cols :column-major? true)
        result-data ^MemorySegment (.-data ^AccelerateFloatMatrix result)
        src-data ^MemorySegment (.-data m)
        src-stride (.-stride m)
        src-column-major? (.-column-major? m)]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [src-idx (if src-column-major?
                        (+ (* j src-stride) i)
                        (+ (* i src-stride) j))
              dst-idx (+ (* j rows) i)
              val (float (.getAtIndex src-data double-layout src-idx))]
          (.setAtIndex result-data float-layout dst-idx val))))
    result))

;; =============================================================================
;; Conversion: Float -> Complex
;; =============================================================================

(defn float->complex
  "Convert an AccelerateFloatMatrix to an AccelerateComplexMatrix.
   Each float element becomes the real part with imaginary = 0.

   Arguments:
     m - AccelerateFloatMatrix instance

   Returns: AccelerateComplexMatrix with each element as [value, 0.0]"
  ^AccelerateComplexMatrix [^AccelerateFloatMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (complex-base/zeros rows cols :column-major? true)
        src-data ^MemorySegment (.-data m)
        src-stride (.-stride m)
        src-column-major? (.-column-major? m)]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [src-idx (if src-column-major?
                        (+ (* j src-stride) i)
                        (+ (* i src-stride) j))
              real-val (double (.getAtIndex src-data float-layout src-idx))]
          (complex-base/mset! result i j real-val 0.0))))
    result))

;; =============================================================================
;; Conversion: Double -> Complex
;; =============================================================================

(defn double->complex
  "Convert an AccelerateMatrix to an AccelerateComplexMatrix.
   Each double element becomes the real part with imaginary = 0.

   Arguments:
     m - AccelerateMatrix instance

   Returns: AccelerateComplexMatrix with each element as [value, 0.0]"
  ^AccelerateComplexMatrix [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (complex-base/zeros rows cols :column-major? true)
        src-data ^MemorySegment (.-data m)
        src-stride (.-stride m)
        src-column-major? (.-column-major? m)]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [src-idx (if src-column-major?
                        (+ (* j src-stride) i)
                        (+ (* i src-stride) j))
              real-val (.getAtIndex src-data double-layout src-idx)]
          (complex-base/mset! result i j real-val 0.0))))
    result))

;; =============================================================================
;; Conversion: Complex -> Double (extracts real part)
;; =============================================================================

(defn complex->double
  "Convert an AccelerateComplexMatrix to an AccelerateMatrix.
   WARNING: This discards the imaginary part, keeping only the real part.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: AccelerateMatrix containing only the real parts"
  ^AccelerateMatrix [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (base/zeros rows cols :column-major? true)
        result-data ^MemorySegment (.-data ^AccelerateMatrix result)]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [dst-idx (+ (* j rows) i)
              real-val (complex-base/mget-real m i j)]
          (.setAtIndex result-data double-layout dst-idx real-val))))
    result))

;; =============================================================================
;; Conversion: Complex -> Float (extracts real part with precision loss)
;; =============================================================================

(defn complex->float
  "Convert an AccelerateComplexMatrix to an AccelerateFloatMatrix.
   WARNING: This discards the imaginary part AND may lose precision.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: AccelerateFloatMatrix containing only the real parts"
  ^AccelerateFloatMatrix [^AccelerateComplexMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        result (float-base/zeros rows cols :column-major? true)
        result-data ^MemorySegment (.-data ^AccelerateFloatMatrix result)]
    (dotimes [j cols]
      (dotimes [i rows]
        (let [dst-idx (+ (* j rows) i)
              real-val (float (complex-base/mget-real m i j))]
          (.setAtIndex result-data float-layout dst-idx real-val))))
    result))

;; =============================================================================
;; Public Conversion API
;; =============================================================================

(defn to-float
  "Convert any supported matrix to AccelerateFloatMatrix (single precision).
   WARNING: Narrowing conversion from double or complex may lose precision.
            Complex conversion discards imaginary parts.

   Arguments:
     m - Any supported matrix type (float, double, or complex)

   Returns: AccelerateFloatMatrix"
  ^AccelerateFloatMatrix [m]
  (cond
    (instance? AccelerateFloatMatrix m)
    (float-base/->accelerate-float-matrix (float-base/matrix->nested-vectors m))

    (instance? AccelerateMatrix m)
    (double->float m)

    (instance? AccelerateComplexMatrix m)
    (complex->float m)

    :else
    (throw (IllegalArgumentException.
            (str "Cannot convert " (type m) " to float matrix")))))

(defn to-double
  "Convert any supported matrix to AccelerateMatrix (double precision).
   Float -> double is exact. Complex -> double discards imaginary parts.

   Arguments:
     m - Any supported matrix type (float, double, or complex)

   Returns: AccelerateMatrix"
  ^AccelerateMatrix [m]
  (cond
    (instance? AccelerateMatrix m)
    (base/->accelerate-matrix (base/matrix->nested-vectors m))

    (instance? AccelerateFloatMatrix m)
    (float->double m)

    (instance? AccelerateComplexMatrix m)
    (complex->double m)

    :else
    (throw (IllegalArgumentException.
            (str "Cannot convert " (type m) " to double matrix")))))

(defn to-complex
  "Convert any supported matrix to AccelerateComplexMatrix.
   Float and double values become real parts with imaginary = 0.

   Arguments:
     m - Any supported matrix type (float, double, or complex)

   Returns: AccelerateComplexMatrix"
  ^AccelerateComplexMatrix [m]
  (cond
    (instance? AccelerateComplexMatrix m)
    (complex-base/copy m)

    (instance? AccelerateMatrix m)
    (double->complex m)

    (instance? AccelerateFloatMatrix m)
    (float->complex m)

    :else
    (throw (IllegalArgumentException.
            (str "Cannot convert " (type m) " to complex matrix")))))

;; =============================================================================
;; Automatic Coercion for Mixed Operations
;; =============================================================================

(defn coerce-pair
  "Coerce two matrices to a common type for binary operations.
   Returns [coerced-a coerced-b result-type] where both matrices
   are converted to the wider type according to the hierarchy.

   The result type is the wider of the two input types:
   - float + double -> double
   - double + complex -> complex
   - float + complex -> complex

   Arguments:
     a - First matrix
     b - Second matrix

   Returns: [coerced-a coerced-b result-type-keyword]"
  [a b]
  (let [type-a (matrix-element-type a)
        type-b (matrix-element-type b)
        target (wider-type type-a type-b)]
    (case target
      :float [(to-float a) (to-float b) :float]
      :double [(to-double a) (to-double b) :double]
      :complex [(to-complex a) (to-complex b) :complex])))

;; =============================================================================
;; PCoercion Protocol Definition
;; =============================================================================
;; Note: This protocol is defined here but extended in the individual
;; protocol files (protocols_float.clj, protocols/arithmetic.clj, protocols_complex.clj)
;; to avoid circular dependencies.

(defprotocol PCoercion
  "Protocol for type coercion in mixed-type operations.

   The coerce-param function converts the second argument to match
   the first argument's type when possible (widening conversions only).

   For narrowing conversions (e.g., double->float), returns nil to indicate
   that the operands should be promoted to the wider type instead."
  (coerce-param [m param]
    "Coerce param to match m's type if possible.
     Returns nil if param is a wider type than m.
     Returns param unchanged if same type or if param can be widened to m's type."))

;; =============================================================================
;; PCoercion Implementations
;; =============================================================================

;; AccelerateFloatMatrix can only coerce scalars and other float matrices
;; Double and complex matrices cannot be narrowed, so returns nil
(extend-type AccelerateFloatMatrix
  PCoercion
  (coerce-param [m param]
    (cond
      ;; Same type - no conversion needed
      (instance? AccelerateFloatMatrix param)
      param

      ;; Cannot narrow double or complex - signal that we should promote instead
      (instance? AccelerateMatrix param)
      nil

      (instance? AccelerateComplexMatrix param)
      nil

      ;; Scalar coercion
      (number? param)
      (float-base/->accelerate-float-matrix [[(float param)]])

      ;; Nested vector coercion
      (sequential? param)
      (float-base/->accelerate-float-matrix param)

      :else
      (throw (IllegalArgumentException.
              (str "Cannot coerce " (type param) " to float matrix"))))))

;; AccelerateMatrix can coerce float matrices (widening) but not complex (narrowing)
(extend-type AccelerateMatrix
  PCoercion
  (coerce-param [m param]
    (cond
      ;; Same type - no conversion needed
      (instance? AccelerateMatrix param)
      param

      ;; Widen float to double
      (instance? AccelerateFloatMatrix param)
      (float->double param)

      ;; Cannot narrow complex - signal that we should promote instead
      (instance? AccelerateComplexMatrix param)
      nil

      ;; Scalar coercion
      (number? param)
      (base/->accelerate-matrix [[(double param)]])

      ;; Nested vector coercion
      (sequential? param)
      (base/->accelerate-matrix param)

      :else
      (throw (IllegalArgumentException.
              (str "Cannot coerce " (type param) " to double matrix"))))))

;; AccelerateComplexMatrix can coerce all matrix types (it's the widest type)
(extend-type AccelerateComplexMatrix
  PCoercion
  (coerce-param [m param]
    (cond
      ;; Same type - no conversion needed
      (instance? AccelerateComplexMatrix param)
      param

      ;; Widen double to complex
      (instance? AccelerateMatrix param)
      (double->complex param)

      ;; Widen float to complex
      (instance? AccelerateFloatMatrix param)
      (float->complex param)

      ;; Scalar coercion
      (number? param)
      (complex-base/->accelerate-complex-matrix [[[(double param) 0.0]]])

      ;; Complex pair [real imag]
      (and (vector? param) (= 2 (count param)) (number? (first param)))
      (complex-base/->accelerate-complex-matrix [[[param]]])

      ;; Nested vector coercion
      (sequential? param)
      (complex-base/->accelerate-complex-matrix param)

      :else
      (throw (IllegalArgumentException.
              (str "Cannot coerce " (type param) " to complex matrix"))))))

;; =============================================================================
;; Mixed Operation Helpers
;; =============================================================================

(defn perform-with-coercion
  "Perform a binary operation with automatic type coercion.
   If coercion fails (due to narrowing), promotes both to the wider type.

   Arguments:
     op - A function that takes two matrices of the same type
     a  - First matrix
     b  - Second matrix

   Returns: Result of (op coerced-a coerced-b)"
  [op a b]
  (if-let [coerced-b (coerce-param a b)]
    ;; a is wider or same type, use a's type
    (op a coerced-b)
    ;; b is wider, coerce a to b's type
    (let [coerced-a (coerce-param b a)]
      (if coerced-a
        (op coerced-a b)
        ;; Both failed? Use explicit coercion to widest type
        (let [[ca cb _] (coerce-pair a b)]
          (op ca cb))))))
