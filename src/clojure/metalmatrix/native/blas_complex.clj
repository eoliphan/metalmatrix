(ns metalmatrix.native.blas-complex
  "Clojure wrappers for double-precision complex (z-prefix) CBLAS functions
   via Apple Accelerate framework.

   Complex numbers are represented as interleaved [real, imag] pairs in memory.
   Input/output can be sequences of [real imag] vectors or maps {:real r :imag i}.

   All functions handle memory allocation/deallocation automatically using confined arenas."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign MemorySegment)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- complex-count
  "Get the number of complex numbers in a collection.
   Each complex number is [real imag] or {:real r :imag i}."
  ^long [x]
  (count x))

(defn- ensure-complex-seq
  "Normalize complex input to a sequence of [real imag] vectors.
   Accepts:
     - Sequence of [real imag] vectors
     - Sequence of {:real r :imag i} maps
     - Raw interleaved double array (will be interpreted as complex pairs)"
  [x]
  (cond
    ;; Already a sequence of pairs/maps
    (and (sequential? x) (or (empty? x)
                             (let [first-elem (first x)]
                               (or (sequential? first-elem) (map? first-elem)))))
    (mapv (fn [c]
            (if (map? c)
              [(:real c) (:imag c)]
              c))
          x)

    ;; Raw double array - interpret as interleaved
    (instance? (Class/forName "[D") x)
    (let [arr ^doubles x
          n (quot (alength arr) 2)]
      (mapv (fn [i]
              [(aget arr (* 2 i))
               (aget arr (inc (* 2 i)))])
            (range n)))

    :else
    (throw (IllegalArgumentException.
            "Expected sequence of [real imag] or {:real r :imag i}, or double array"))))

(defn- segment->complex-result
  "Read a complex result (2 doubles) from a memory segment."
  [^MemorySegment segment]
  [(ffi/segment-get-double segment 0)
   (ffi/segment-get-double segment 1)])

(defn- segment->complex-array
  "Read n complex numbers from a memory segment, returning seq of [real imag]."
  [^MemorySegment segment ^long n]
  (mapv (fn [i]
          [(ffi/segment-get-double segment (* 2 i))
           (ffi/segment-get-double segment (inc (* 2 i)))])
        (range n)))

(defn- copy-complex-segment-to-array!
  "Copy complex values from a segment to an interleaved double array."
  [^MemorySegment segment ^doubles arr]
  (let [n (quot (alength arr) 2)]
    (dotimes [i n]
      (aset arr (* 2 i) (ffi/segment-get-double segment (* 2 i)))
      (aset arr (inc (* 2 i)) (ffi/segment-get-double segment (inc (* 2 i))))))
  arr)

;; =============================================================================
;; Complex Scalar Helpers
;; =============================================================================

(defn complex-scalar->segment
  "Create a memory segment containing a complex scalar from [real imag] or {:real r :imag i}."
  ^MemorySegment [arena scalar]
  (let [[r i] (if (map? scalar)
                [(:real scalar) (:imag scalar)]
                scalar)]
    (ffi/doubles->segment arena [(double r) (double i)])))

;; =============================================================================
;; BLAS Level 1 Functions - Dot Products
;; =============================================================================

(defn zdotu
  "Compute the unconjugated complex dot product: result = x . y = sum(x_i * y_i)

   Arguments:
     x    - Complex vector as seq of [real imag] or {:real r :imag i}
     y    - Complex vector as seq of [real imag] or {:real r :imag i}

   With explicit increments:
     x    - Complex vector
     incx - Stride for x (default 1)
     y    - Complex vector
     incy - Stride for y (default 1)

   Returns: [real imag] - the complex dot product

   Example:
     (zdotu [[1.0 0.0] [0.0 1.0]] [[1.0 0.0] [0.0 1.0]])
     ; => [-1.0 0.0] (because i * i = -1)"
  ([x y]
   (zdotu x 1 y 1))
  ([x incx y incy]
   (let [x-seq (ensure-complex-seq x)
         y-seq (ensure-complex-seq y)
         n (min (quot (complex-count x-seq) (long incx))
                (quot (complex-count y-seq) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/complex-doubles->segment arena x-seq)
             seg-y (ffi/complex-doubles->segment arena y-seq)
             seg-result (ffi/allocate-complex-doubles arena 1)]
         (MethodHandles/callZdotuSub (int n) seg-x (int incx) seg-y (int incy) seg-result)
         (segment->complex-result seg-result))))))

(defn zdotc
  "Compute the conjugated complex dot product: result = x^H . y = sum(conj(x_i) * y_i)

   This is the Hermitian inner product commonly used in physics and engineering.

   Arguments:
     x    - Complex vector as seq of [real imag] or {:real r :imag i} (conjugated)
     y    - Complex vector as seq of [real imag] or {:real r :imag i}

   With explicit increments:
     x    - Complex vector
     incx - Stride for x (default 1)
     y    - Complex vector
     incy - Stride for y (default 1)

   Returns: [real imag] - the complex dot product

   Example:
     (zdotc [[1.0 0.0] [0.0 1.0]] [[1.0 0.0] [0.0 1.0]])
     ; => [1.0 0.0] (because conj(i) * i = -i * i = 1)"
  ([x y]
   (zdotc x 1 y 1))
  ([x incx y incy]
   (let [x-seq (ensure-complex-seq x)
         y-seq (ensure-complex-seq y)
         n (min (quot (complex-count x-seq) (long incx))
                (quot (complex-count y-seq) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/complex-doubles->segment arena x-seq)
             seg-y (ffi/complex-doubles->segment arena y-seq)
             seg-result (ffi/allocate-complex-doubles arena 1)]
         (MethodHandles/callZdotcSub (int n) seg-x (int incx) seg-y (int incy) seg-result)
         (segment->complex-result seg-result))))))

;; =============================================================================
;; BLAS Level 1 Functions - Norms
;; =============================================================================

(defn dznrm2
  "Compute the Euclidean (L2) norm of a complex vector: ||x||_2 = sqrt(sum(|x_i|^2))

   Arguments:
     x    - Complex vector as seq of [real imag]

   With explicit increment:
     x    - Complex vector
     incx - Stride for x (default 1)

   Returns: double - the Euclidean norm

   Example:
     (dznrm2 [[3.0 4.0]])  ; => 5.0 (magnitude of 3+4i)"
  (^double [x]
   (dznrm2 x 1))
  (^double [x incx]
   (let [x-seq (ensure-complex-seq x)
         n (quot (complex-count x-seq) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/complex-doubles->segment arena x-seq)]
         (MethodHandles/callDznrm2 (int n) seg-x (int incx)))))))

(defn dzasum
  "Compute the sum of absolute values: sum(|Re(x_i)| + |Im(x_i)|)

   Note: This is NOT the sum of complex magnitudes, but the sum of
   absolute real parts plus absolute imaginary parts.

   Arguments:
     x    - Complex vector as seq of [real imag]

   With explicit increment:
     x    - Complex vector
     incx - Stride for x (default 1)

   Returns: double - the sum of absolute values

   Example:
     (dzasum [[3.0 -4.0] [-1.0 2.0]])  ; => 3 + 4 + 1 + 2 = 10.0"
  (^double [x]
   (dzasum x 1))
  (^double [x incx]
   (let [x-seq (ensure-complex-seq x)
         n (quot (complex-count x-seq) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/complex-doubles->segment arena x-seq)]
         (MethodHandles/callDzasum (int n) seg-x (int incx)))))))

;; =============================================================================
;; BLAS Level 1 Functions - Scaling
;; =============================================================================

(defn zscal!
  "Scale a complex vector in place by a complex scalar: x = alpha * x

   This is a mutating operation - the input array is modified.

   Arguments:
     alpha - Complex scalar as [real imag] or {:real r :imag i}
     x     - Complex vector (as interleaved double array for in-place mutation)

   With explicit increment:
     alpha - Complex scalar
     x     - Complex vector
     incx  - Stride for x (default 1)

   Returns: the modified double array x

   Example:
     (def x (double-array [1.0 0.0, 0.0 1.0]))  ; [1+0i, 0+1i]
     (zscal! [0.0 1.0] x)  ; multiply by i
     ; x is now [0.0 1.0, -1.0 0.0] = [0+1i, -1+0i]"
  (^doubles [alpha x]
   (zscal! alpha x 1))
  (^doubles [alpha x incx]
   (let [arr-x (if (instance? (Class/forName "[D") x) x (double-array x))
         n (quot (quot (alength ^doubles arr-x) 2) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-alpha (complex-scalar->segment arena alpha)
             seg-x (ffi/doubles->segment arena arr-x)]
         (MethodHandles/callZscal (int n) seg-alpha seg-x (int incx))
         (copy-complex-segment-to-array! seg-x arr-x)))
     arr-x)))

(defn zscal
  "Scale a complex vector by a complex scalar, returning a new vector.

   Non-mutating version of zscal! - returns a new sequence of [real imag].

   Arguments:
     alpha - Complex scalar as [real imag] or {:real r :imag i}
     x     - Complex vector as seq of [real imag]

   Returns: vector of [real imag] pairs - the scaled vector

   Example:
     (zscal [0.0 1.0] [[1.0 0.0] [0.0 1.0]])  ; multiply by i
     ; => [[0.0 1.0] [-1.0 0.0]]"
  [alpha x]
  (let [x-seq (ensure-complex-seq x)
        n (complex-count x-seq)
        arr (double-array (* 2 n))]
    ;; Copy input to array
    (doseq [[i [r im]] (map-indexed vector x-seq)]
      (aset arr (* 2 i) (double r))
      (aset arr (inc (* 2 i)) (double im)))
    ;; Scale in place
    (zscal! alpha arr)
    ;; Convert back to seq of pairs
    (mapv (fn [i]
            [(aget arr (* 2 i))
             (aget arr (inc (* 2 i)))])
          (range n))))

(defn zdscal!
  "Scale a complex vector in place by a real scalar: x = alpha * x

   This is a mutating operation - the input array is modified.

   Arguments:
     alpha - Real scalar (double)
     x     - Complex vector (as interleaved double array for in-place mutation)

   With explicit increment:
     alpha - Real scalar
     x     - Complex vector
     incx  - Stride for x (default 1)

   Returns: the modified double array x

   Example:
     (def x (double-array [1.0 2.0, 3.0 4.0]))  ; [1+2i, 3+4i]
     (zdscal! 2.0 x)
     ; x is now [2.0 4.0, 6.0 8.0] = [2+4i, 6+8i]"
  (^doubles [alpha x]
   (zdscal! alpha x 1))
  (^doubles [alpha x incx]
   (let [arr-x (if (instance? (Class/forName "[D") x) x (double-array x))
         n (quot (quot (alength ^doubles arr-x) 2) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/doubles->segment arena arr-x)]
         (MethodHandles/callZdscal (int n) (double alpha) seg-x (int incx))
         (copy-complex-segment-to-array! seg-x arr-x)))
     arr-x)))

(defn zdscal
  "Scale a complex vector by a real scalar, returning a new vector.

   Non-mutating version of zdscal! - returns a new sequence of [real imag].

   Arguments:
     alpha - Real scalar (double)
     x     - Complex vector as seq of [real imag]

   Returns: vector of [real imag] pairs - the scaled vector

   Example:
     (zdscal 2.0 [[1.0 2.0] [3.0 4.0]])
     ; => [[2.0 4.0] [6.0 8.0]]"
  [alpha x]
  (let [x-seq (ensure-complex-seq x)
        n (complex-count x-seq)
        arr (double-array (* 2 n))]
    ;; Copy input to array
    (doseq [[i [r im]] (map-indexed vector x-seq)]
      (aset arr (* 2 i) (double r))
      (aset arr (inc (* 2 i)) (double im)))
    ;; Scale in place
    (zdscal! alpha arr)
    ;; Convert back to seq of pairs
    (mapv (fn [i]
            [(aget arr (* 2 i))
             (aget arr (inc (* 2 i)))])
          (range n))))

;; =============================================================================
;; BLAS Level 1 Functions - Copy
;; =============================================================================

(defn zcopy!
  "Copy complex vector x to vector y: y = x

   This is a mutating operation - y is modified.

   Arguments:
     x - Source complex vector as seq of [real imag]
     y - Destination complex vector (must be interleaved double array for mutation)

   With explicit increments:
     x    - Source complex vector
     incx - Stride for x (default 1)
     y    - Destination complex vector
     incy - Stride for y (default 1)

   Returns: the modified double array y

   Example:
     (def y (double-array 4))
     (zcopy! [[1.0 2.0] [3.0 4.0]] y)
     ; y is now [1.0 2.0 3.0 4.0]"
  (^doubles [x y]
   (zcopy! x 1 y 1))
  (^doubles [x incx y incy]
   (let [x-seq (ensure-complex-seq x)
         arr-y (if (instance? (Class/forName "[D") y) y (double-array y))
         n (min (quot (complex-count x-seq) (long incx))
                (quot (quot (alength ^doubles arr-y) 2) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/complex-doubles->segment arena x-seq)
             seg-y (ffi/doubles->segment arena arr-y)]
         (MethodHandles/callZcopy (int n) seg-x (int incx) seg-y (int incy))
         (copy-complex-segment-to-array! seg-y arr-y)))
     arr-y)))

(defn zcopy
  "Copy a complex vector, returning a new vector.

   Non-mutating version - allocates and returns a new vector of [real imag] pairs.

   Arguments:
     x - Source complex vector as seq of [real imag]

   Returns: vector of [real imag] pairs - a copy of x

   Example:
     (zcopy [[1.0 2.0] [3.0 4.0]])
     ; => [[1.0 2.0] [3.0 4.0]]"
  [x]
  (let [x-seq (ensure-complex-seq x)
        n (complex-count x-seq)
        arr-y (double-array (* 2 n))]
    (zcopy! x-seq arr-y)
    (mapv (fn [i]
            [(aget arr-y (* 2 i))
             (aget arr-y (inc (* 2 i)))])
          (range n))))

;; =============================================================================
;; BLAS Level 1 Functions - AXPY
;; =============================================================================

(defn zaxpy!
  "Compute y = alpha * x + y in place for complex vectors.

   This is a mutating operation - y is modified.

   Arguments:
     alpha - Complex scalar as [real imag]
     x     - Input complex vector as seq of [real imag]
     y     - Input/output complex vector (must be interleaved double array)

   With explicit increments:
     alpha - Complex scalar
     x     - Input complex vector
     incx  - Stride for x (default 1)
     y     - Input/output complex vector
     incy  - Stride for y (default 1)

   Returns: the modified double array y

   Example:
     (def y (double-array [1.0 0.0, 0.0 1.0]))  ; [1+0i, 0+1i]
     (zaxpy! [2.0 0.0] [[1.0 0.0] [0.0 1.0]] y)
     ; y is now [3.0 0.0, 0.0 3.0] = [3+0i, 0+3i]"
  (^doubles [alpha x y]
   (zaxpy! alpha x 1 y 1))
  (^doubles [alpha x incx y incy]
   (let [x-seq (ensure-complex-seq x)
         arr-y (if (instance? (Class/forName "[D") y) y (double-array y))
         n (min (quot (complex-count x-seq) (long incx))
                (quot (quot (alength ^doubles arr-y) 2) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-alpha (complex-scalar->segment arena alpha)
             seg-x (ffi/complex-doubles->segment arena x-seq)
             seg-y (ffi/doubles->segment arena arr-y)]
         (MethodHandles/callZaxpy (int n) seg-alpha seg-x (int incx) seg-y (int incy))
         (copy-complex-segment-to-array! seg-y arr-y)))
     arr-y)))

(defn zaxpy
  "Compute alpha * x + y for complex vectors, returning a new vector.

   Non-mutating version - allocates and returns a new vector of [real imag] pairs.

   Arguments:
     alpha - Complex scalar as [real imag]
     x     - First input complex vector as seq of [real imag]
     y     - Second input complex vector as seq of [real imag]

   Returns: vector of [real imag] pairs - the result alpha * x + y

   Example:
     (zaxpy [2.0 0.0] [[1.0 0.0]] [[1.0 0.0]])
     ; => [[3.0 0.0]]  (2*(1+0i) + (1+0i) = 3+0i)"
  [alpha x y]
  (let [y-seq (ensure-complex-seq y)
        n (complex-count y-seq)
        arr-y (double-array (* 2 n))]
    ;; Copy y to output array
    (doseq [[i [r im]] (map-indexed vector y-seq)]
      (aset arr-y (* 2 i) (double r))
      (aset arr-y (inc (* 2 i)) (double im)))
    ;; Compute in place
    (zaxpy! alpha x arr-y)
    ;; Convert back
    (mapv (fn [i]
            [(aget arr-y (* 2 i))
             (aget arr-y (inc (* 2 i)))])
          (range n))))

;; =============================================================================
;; Convenience Aliases
;; =============================================================================

(defn dot
  "Alias for zdotc - compute conjugated (Hermitian) dot product of two complex vectors.
   This is the standard inner product for complex vector spaces."
  ([x y]
   (zdotc x y))
  ([x incx y incy]
   (zdotc x incx y incy)))

(defn dot-unconj
  "Alias for zdotu - compute unconjugated dot product of two complex vectors."
  ([x y]
   (zdotu x y))
  ([x incx y incy]
   (zdotu x incx y incy)))

(defn norm
  "Alias for dznrm2 - compute Euclidean norm of a complex vector."
  (^double [x]
   (dznrm2 x))
  (^double [x incx]
   (dznrm2 x incx)))

(defn scale
  "Alias for zscal - scale a complex vector by a complex scalar (non-mutating)."
  [alpha x]
  (zscal alpha x))

(defn scale!
  "Alias for zscal! - scale a complex vector in place by a complex scalar."
  (^doubles [alpha x]
   (zscal! alpha x))
  (^doubles [alpha x incx]
   (zscal! alpha x incx)))

(defn scale-real
  "Alias for zdscal - scale a complex vector by a real scalar (non-mutating)."
  [alpha x]
  (zdscal alpha x))

(defn scale-real!
  "Alias for zdscal! - scale a complex vector in place by a real scalar."
  (^doubles [alpha x]
   (zdscal! alpha x))
  (^doubles [alpha x incx]
   (zdscal! alpha x incx)))

(defn axpy
  "Alias for zaxpy - compute alpha*x + y for complex vectors (non-mutating)."
  [alpha x y]
  (zaxpy alpha x y))

(defn axpy!
  "Alias for zaxpy! - compute y = alpha*x + y in place for complex vectors."
  (^doubles [alpha x y]
   (zaxpy! alpha x y))
  (^doubles [alpha x incx y incy]
   (zaxpy! alpha x incx y incy)))

(defn copy
  "Alias for zcopy - copy a complex vector (non-mutating)."
  [x]
  (zcopy x))

(defn copy!
  "Alias for zcopy! - copy complex vector x to y in place."
  (^doubles [x y]
   (zcopy! x y))
  (^doubles [x incx y incy]
   (zcopy! x incx y incy)))
