(ns metalmatrix.impl.protocols.functional
  "Functional operations protocol implementations for core.matrix compatibility.

   This namespace implements functional operations on AccelerateMatrix:

   PFunctionalOperations:
   - element-seq: Return a lazy sequence of all elements in row-major logical order
   - element-map: Apply function to each element, return new matrix with results
   - element-reduce: Reduce over all elements with a binary function

   PMathsFunctions:
   - sqrt, sin, cos, tan, exp, log, pow, abs - element-wise math functions
   - Uses Apple Accelerate vForce for vectorized performance

   These operations are implemented in Clojure for flexibility and composability,
   as they involve arbitrary user-provided functions that cannot be delegated to
   the Accelerate framework's vectorized operations."
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(def ^:private ^ValueLayout double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(defn- element-seq-impl
  "Return a lazy sequence of all elements in the matrix in row-major logical order.

   For a 2x3 matrix [[a b c] [d e f]], returns the sequence (a b c d e f).
   This is the natural reading order for humans (left-to-right, top-to-bottom).

   The implementation iterates rows first, then columns within each row,
   regardless of the underlying storage order (column-major or row-major)."
  [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (and (pos? rows) (pos? cols))
      ;; Lazy sequence in row-major order: row 0 elements, then row 1 elements, etc.
      (for [i (range rows)
            j (range cols)]
        (base/mget m i j)))))

(defn- element-map-impl
  "Apply function f to each element of the matrix, returning a new matrix with results.

   The function f should accept a single double argument and return a double.
   The resulting matrix has the same shape as the input matrix.

   Elements are processed in row-major order, though the result is stored
   in column-major format for BLAS compatibility."
  ^AccelerateMatrix [f ^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        column-major? (.-column-major? m)
        ;; Create a new result matrix with its own arena
        result (base/zeros rows cols :column-major? column-major?)
        result-data ^MemorySegment (.-data result)
        result-stride (.-stride result)
        result-column-major? (.-column-major? result)]
    ;; Apply f to each element and store in result
    (dotimes [i rows]
      (dotimes [j cols]
        (let [val (base/mget m i j)
              new-val (double (f val))
              idx (if result-column-major?
                    (+ (* j result-stride) i)
                    (+ (* i result-stride) j))]
          (.setAtIndex result-data double-layout idx new-val))))
    result))

(defn- element-reduce-impl
  "Reduce over all elements of the matrix with a binary function f.

   With two arguments (f, m): reduces elements using f, starting with first element.
   With three arguments (f, init, m): reduces using init as the initial value.

   Elements are processed in row-major order for consistency with element-seq."
  ([f ^AccelerateMatrix m]
   (let [elements (element-seq-impl m)]
     (if (empty? elements)
       (f) ; zero-arity call for empty collection
       (reduce f elements))))
  ([f init ^AccelerateMatrix m]
   (reduce f init (element-seq-impl m))))

;; =============================================================================
;; PFunctionalOperations Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PFunctionalOperations

  (element-seq [m]
    ;; Return a lazy sequence of all elements in row-major logical order
    (element-seq-impl m))

  (element-map [m f]
    ;; Apply function f to each element, return new matrix with results
    (element-map-impl f m))

  (element-map! [m f]
    ;; Apply function f to each element, modifying the matrix in-place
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
                val (.getAtIndex data double-layout idx)
                new-val (double (f val))]
            (.setAtIndex data double-layout idx new-val))))
      m))

  (element-reduce
    ;; Reduce over all elements with function f
    ([m f]
     (element-reduce-impl f m))
    ;; Reduce over all elements with function f and initial value init
    ([m f init]
     (element-reduce-impl f init m))))

;; =============================================================================
;; PMathsFunctions Helpers - vForce Operations
;; =============================================================================

(def ^:private ^ValueLayout int-layout
  "The memory layout for a 32-bit int value."
  ValueLayout/JAVA_INT)

(defn- apply-vforce-unary
  "Apply a vForce unary operation (like vvsqrt, vvsin, etc.) to a matrix.

   vForce functions operate on flat arrays, so we:
   1. Allocate result memory
   2. Create count pointer (vForce takes count by pointer)
   3. Call the vForce function
   4. Return new AccelerateMatrix with same shape

   Arguments:
     vforce-fn - Java method handle wrapper function (e.g., MethodHandles/callVvsqrt)
     m         - Input AccelerateMatrix

   Returns: New AccelerateMatrix with the function applied element-wise"
  ^AccelerateMatrix [vforce-fn ^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        n (int (* rows cols))
        column-major? (.-column-major? m)
        src-data ^MemorySegment (.-data m)
        ;; Create result matrix with its own arena
        result (base/zeros rows cols :column-major? column-major?)
        result-data ^MemorySegment (.-data result)
        result-arena ^Arena (.-arena result)]
    ;; Allocate count pointer in the result's arena
    (let [count-seg (.allocate result-arena int-layout)]
      (.set count-seg int-layout 0 n)
      ;; Call vForce function
      (try
        (vforce-fn result-data src-data count-seg)
        (catch Throwable t
          (.close result)
          (throw (ex-info "vForce operation failed" {:cause t} t)))))
    result))

(defn- apply-vforce-pow
  "Apply vvpow operation for element-wise power.

   Arguments:
     m         - Base matrix
     exponent  - Either a scalar or an AccelerateMatrix

   Returns: New AccelerateMatrix with base^exponent computed element-wise"
  ^AccelerateMatrix [^AccelerateMatrix m exponent]
  (let [rows (.-rows m)
        cols (.-cols m)
        n (int (* rows cols))
        column-major? (.-column-major? m)
        base-data ^MemorySegment (.-data m)
        ;; Create result matrix with its own arena
        result (base/zeros rows cols :column-major? column-major?)
        result-data ^MemorySegment (.-data result)
        result-arena ^Arena (.-arena result)]
    ;; Allocate count pointer
    (let [count-seg (.allocate result-arena int-layout)]
      (.set count-seg int-layout 0 n)
      ;; Handle scalar or matrix exponent
      (if (number? exponent)
        ;; Scalar exponent - create array of repeated values
        (let [exp-arr (double-array n (double exponent))
              exp-seg (.allocateFrom result-arena double-layout ^doubles exp-arr)]
          (try
            (MethodHandles/callVvpow result-data base-data exp-seg count-seg)
            (catch Throwable t
              (.close result)
              (throw (ex-info "vvpow operation failed" {:cause t} t)))))
        ;; Matrix exponent - use its data directly
        (let [exp-data ^MemorySegment (.-data ^AccelerateMatrix exponent)]
          (try
            (MethodHandles/callVvpow result-data base-data exp-data count-seg)
            (catch Throwable t
              (.close result)
              (throw (ex-info "vvpow operation failed" {:cause t} t)))))))
    result))

;; Fallback implementations using element-map with Java Math functions
;; Used if vForce operations are not available or for unsupported operations

(defn- fallback-sqrt ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/sqrt (double %)) m))

(defn- fallback-sin ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/sin (double %)) m))

(defn- fallback-cos ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/cos (double %)) m))

(defn- fallback-tan ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/tan (double %)) m))

(defn- fallback-exp ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/exp (double %)) m))

(defn- fallback-log ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/log (double %)) m))

(defn- fallback-abs ^AccelerateMatrix [^AccelerateMatrix m]
  (element-map-impl #(Math/abs (double %)) m))

(defn- fallback-pow ^AccelerateMatrix [^AccelerateMatrix m exponent]
  (if (number? exponent)
    (element-map-impl #(Math/pow (double %) (double exponent)) m)
    ;; Matrix exponent - zip through elements
    (let [rows (.-rows m)
          cols (.-cols m)
          column-major? (.-column-major? m)
          exp-matrix ^AccelerateMatrix exponent
          result (base/zeros rows cols :column-major? column-major?)
          result-data ^MemorySegment (.-data result)
          result-stride (.-stride result)
          result-column-major? (.-column-major? result)]
      (dotimes [i rows]
        (dotimes [j cols]
          (let [base-val (base/mget m i j)
                exp-val (base/mget exp-matrix i j)
                new-val (Math/pow base-val exp-val)
                idx (if result-column-major?
                      (+ (* j result-stride) i)
                      (+ (* i result-stride) j))]
            (.setAtIndex result-data double-layout idx new-val))))
      result)))

;; =============================================================================
;; PMathsFunctions Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMathsFunctions

  (abs [m]
    ;; Element-wise absolute value using vForce vvfabs
    (try
      (apply-vforce-unary MethodHandles/callVvfabs m)
      (catch Exception _
        (fallback-abs m))))

  (acos [m]
    ;; Element-wise arccosine - no vForce function, use fallback
    (element-map-impl #(Math/acos (double %)) m))

  (asin [m]
    ;; Element-wise arcsine - no vForce function, use fallback
    (element-map-impl #(Math/asin (double %)) m))

  (atan [m]
    ;; Element-wise arctangent - no vForce function, use fallback
    (element-map-impl #(Math/atan (double %)) m))

  (cbrt [m]
    ;; Element-wise cube root - no vForce function, use fallback
    (element-map-impl #(Math/cbrt (double %)) m))

  (ceil [m]
    ;; Element-wise ceiling - no vForce function, use fallback
    (element-map-impl #(Math/ceil (double %)) m))

  (cos [m]
    ;; Element-wise cosine using vForce vvcos
    (try
      (apply-vforce-unary MethodHandles/callVvcos m)
      (catch Exception _
        (fallback-cos m))))

  (cosh [m]
    ;; Element-wise hyperbolic cosine - no vForce function, use fallback
    (element-map-impl #(Math/cosh (double %)) m))

  (exp [m]
    ;; Element-wise exponential using vForce vvexp
    (try
      (apply-vforce-unary MethodHandles/callVvexp m)
      (catch Exception _
        (fallback-exp m))))

  (floor [m]
    ;; Element-wise floor - no vForce function, use fallback
    (element-map-impl #(Math/floor (double %)) m))

  (log [m]
    ;; Element-wise natural logarithm using vForce vvlog
    (try
      (apply-vforce-unary MethodHandles/callVvlog m)
      (catch Exception _
        (fallback-log m))))

  (log10 [m]
    ;; Element-wise base-10 logarithm - no vForce function, use fallback
    (element-map-impl #(Math/log10 (double %)) m))

  (round [m]
    ;; Element-wise rounding - no vForce function, use fallback
    (element-map-impl #(double (Math/round (double %))) m))

  (signum [m]
    ;; Element-wise signum - no vForce function, use fallback
    (element-map-impl #(Math/signum (double %)) m))

  (sin [m]
    ;; Element-wise sine using vForce vvsin
    (try
      (apply-vforce-unary MethodHandles/callVvsin m)
      (catch Exception _
        (fallback-sin m))))

  (sinh [m]
    ;; Element-wise hyperbolic sine - no vForce function, use fallback
    (element-map-impl #(Math/sinh (double %)) m))

  (sqrt [m]
    ;; Element-wise square root using vForce vvsqrt
    (try
      (apply-vforce-unary MethodHandles/callVvsqrt m)
      (catch Exception _
        (fallback-sqrt m))))

  (tan [m]
    ;; Element-wise tangent using vForce vvtan
    (try
      (apply-vforce-unary MethodHandles/callVvtan m)
      (catch Exception _
        (fallback-tan m))))

  (tanh [m]
    ;; Element-wise hyperbolic tangent - no vForce function, use fallback
    (element-map-impl #(Math/tanh (double %)) m))

  (to-degrees [m]
    ;; Convert radians to degrees
    (element-map-impl #(Math/toDegrees (double %)) m))

  (to-radians [m]
    ;; Convert degrees to radians
    (element-map-impl #(Math/toRadians (double %)) m)))

;; =============================================================================
;; PMathsFunctionsMutable Protocol Implementation
;; =============================================================================

;; Note: We implement only the immutable versions above for safety.
;; Mutable versions could be added if needed for performance.

;; =============================================================================
;; PExponent Protocol Implementation (for pow operation)
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PExponent

  (element-pow [m exponent]
    ;; Element-wise power using vForce vvpow
    (try
      (apply-vforce-pow m exponent)
      (catch Exception _
        (fallback-pow m exponent)))))
