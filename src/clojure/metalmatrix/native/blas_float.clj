(ns metalmatrix.native.blas-float
  "Clojure wrappers for single-precision (float) CBLAS functions via Apple Accelerate framework.

   Provides high-level Clojure interfaces for common BLAS Level 1 operations
   using the Java FFM API and cached MethodHandles.

   All functions accept Clojure vectors or float arrays as input and handle
   memory allocation/deallocation automatically using confined arenas.

   This is the single-precision (float/32-bit) counterpart to metalmatrix.native.blas
   which uses double-precision (64-bit)."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign MemorySegment)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- ensure-float-array
  "Coerce input to a float array. Accepts vectors, seqs, or float arrays."
  ^floats [x]
  (if (instance? (Class/forName "[F") x)
    x
    (float-array x)))

(defn- vector-length
  "Get the length of a vector (float array or collection)."
  ^long [x]
  (if (instance? (Class/forName "[F") x)
    (alength ^floats x)
    (count x)))

;; =============================================================================
;; BLAS Level 1 Functions
;; =============================================================================

(defn sdot
  "Compute the dot product of two single-precision vectors: result = x . y

   Arguments:
     x    - First vector (Clojure vector or float array)
     y    - Second vector (Clojure vector or float array)

   With explicit increments:
     x     - First vector
     incx  - Stride for x (default 1)
     y     - Second vector
     incy  - Stride for y (default 1)

   Returns: float - the dot product (boxed, since Clojure doesn't support primitive float returns)

   Example:
     (sdot [1.0 2.0 3.0] [4.0 5.0 6.0])  ; => 32.0
     (sdot [1.0 2.0 3.0 4.0] 2 [1.0 2.0] 1)  ; uses every 2nd element of x"
  ([x y]
   (sdot x 1 y 1))
  ([x incx y incy]
   (let [arr-x (ensure-float-array x)
         arr-y (ensure-float-array y)
         n (min (quot (alength arr-x) (long incx))
                (quot (alength arr-y) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/floats->segment arena arr-x)
             seg-y (ffi/floats->segment arena arr-y)]
         (MethodHandles/callSdot (int n) seg-x (int incx) seg-y (int incy)))))))

(defn snrm2
  "Compute the Euclidean (L2) norm of a single-precision vector: result = ||x||_2 = sqrt(sum(x_i^2))

   Arguments:
     x    - Input vector (Clojure vector or float array)

   With explicit increment:
     x    - Input vector
     incx - Stride for x (default 1)

   Returns: float - the Euclidean norm (boxed, since Clojure doesn't support primitive float returns)

   Example:
     (snrm2 [3.0 4.0])  ; => 5.0"
  ([x]
   (snrm2 x 1))
  ([x incx]
   (let [arr-x (ensure-float-array x)
         n (quot (alength arr-x) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/floats->segment arena arr-x)]
         (MethodHandles/callSnrm2 (int n) seg-x (int incx)))))))

(defn sscal!
  "Scale a single-precision vector in place: x = alpha * x

   This is a mutating operation - the input array is modified.

   Arguments:
     alpha - Scalar multiplier
     x     - Vector to scale (must be a float array for mutation)

   With explicit increment:
     alpha - Scalar multiplier
     x     - Vector to scale
     incx  - Stride for x (default 1)

   Returns: the modified float array x

   Example:
     (def x (float-array [1.0 2.0 3.0]))
     (sscal! 2.0 x)  ; x is now [2.0 4.0 6.0]"
  (^floats [alpha x]
   (sscal! alpha x 1))
  (^floats [alpha x incx]
   (let [arr-x (ensure-float-array x)
         n (quot (alength arr-x) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/floats->segment arena arr-x)]
         (MethodHandles/callSscal (int n) (float alpha) seg-x (int incx))
         ;; Copy results back to the array
         (let [result (ffi/segment->float-array seg-x)]
           (System/arraycopy result 0 arr-x 0 (alength arr-x)))))
     arr-x)))

(defn sscal
  "Scale a single-precision vector, returning a new vector: result = alpha * x

   Non-mutating version of sscal! - returns a new float array.

   Arguments:
     alpha - Scalar multiplier
     x     - Vector to scale (Clojure vector or float array)

   Returns: float[] - a new scaled vector

   Example:
     (sscal 2.0 [1.0 2.0 3.0])  ; => [2.0 4.0 6.0]"
  ^floats [alpha x]
  (let [arr-x (float-array (ensure-float-array x))]
    (sscal! alpha arr-x)))

(defn scopy!
  "Copy single-precision vector x to vector y: y = x

   This is a mutating operation - y is modified.

   Arguments:
     x - Source vector (Clojure vector or float array)
     y - Destination vector (must be float array for mutation)

   With explicit increments:
     x    - Source vector
     incx - Stride for x (default 1)
     y    - Destination vector
     incy - Stride for y (default 1)

   Returns: the modified float array y

   Example:
     (def y (float-array 3))
     (scopy! [1.0 2.0 3.0] y)  ; y is now [1.0 2.0 3.0]"
  (^floats [x y]
   (scopy! x 1 y 1))
  (^floats [x incx y incy]
   (let [arr-x (ensure-float-array x)
         arr-y (ensure-float-array y)
         n (min (quot (alength arr-x) (long incx))
                (quot (alength arr-y) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/floats->segment arena arr-x)
             seg-y (ffi/floats->segment arena arr-y)]
         (MethodHandles/callScopy (int n) seg-x (int incx) seg-y (int incy))
         ;; Copy results back to the array
         (let [result (ffi/segment->float-array seg-y)]
           (System/arraycopy result 0 arr-y 0 (alength arr-y)))))
     arr-y)))

(defn scopy
  "Copy a single-precision vector, returning a new vector.

   Non-mutating version - allocates and returns a new float array.

   Arguments:
     x - Source vector (Clojure vector or float array)

   Returns: float[] - a new copy of x

   Example:
     (scopy [1.0 2.0 3.0])  ; => [1.0 2.0 3.0] (as float array)"
  ^floats [x]
  (let [arr-x (ensure-float-array x)
        arr-y (float-array (alength arr-x))]
    (scopy! arr-x arr-y)))

(defn saxpy!
  "Compute y = alpha * x + y in place (single-precision).

   This is a mutating operation - y is modified.

   Arguments:
     alpha - Scalar multiplier for x
     x     - Input vector (Clojure vector or float array)
     y     - Input/output vector (must be float array for mutation)

   With explicit increments:
     alpha - Scalar multiplier for x
     x     - Input vector
     incx  - Stride for x (default 1)
     y     - Input/output vector
     incy  - Stride for y (default 1)

   Returns: the modified float array y

   Example:
     (def y (float-array [1.0 2.0 3.0]))
     (saxpy! 2.0 [1.0 1.0 1.0] y)  ; y is now [3.0 4.0 5.0]"
  (^floats [alpha x y]
   (saxpy! alpha x 1 y 1))
  (^floats [alpha x incx y incy]
   (let [arr-x (ensure-float-array x)
         arr-y (ensure-float-array y)
         n (min (quot (alength arr-x) (long incx))
                (quot (alength arr-y) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/floats->segment arena arr-x)
             seg-y (ffi/floats->segment arena arr-y)]
         (MethodHandles/callSaxpy (int n) (float alpha) seg-x (int incx) seg-y (int incy))
         ;; Copy results back to the array
         (let [result (ffi/segment->float-array seg-y)]
           (System/arraycopy result 0 arr-y 0 (alength arr-y)))))
     arr-y)))

(defn saxpy
  "Compute alpha * x + y, returning a new single-precision vector.

   Non-mutating version - allocates and returns a new float array.

   Arguments:
     alpha - Scalar multiplier for x
     x     - First input vector (Clojure vector or float array)
     y     - Second input vector (Clojure vector or float array)

   Returns: float[] - a new vector containing alpha * x + y

   Example:
     (saxpy 2.0 [1.0 1.0 1.0] [1.0 2.0 3.0])  ; => [3.0 4.0 5.0]"
  ^floats [alpha x y]
  (let [arr-y (float-array (ensure-float-array y))]
    (saxpy! alpha x arr-y)))

;; =============================================================================
;; Convenience Functions (Aliases)
;; =============================================================================

(defn dot
  "Alias for sdot - compute dot product of two single-precision vectors."
  ([x y]
   (sdot x y))
  ([x incx y incy]
   (sdot x incx y incy)))

(defn norm
  "Alias for snrm2 - compute Euclidean norm of a single-precision vector."
  ([x]
   (snrm2 x))
  ([x incx]
   (snrm2 x incx)))

(defn scale
  "Alias for sscal - scale a single-precision vector (non-mutating)."
  ^floats [alpha x]
  (sscal alpha x))

(defn scale!
  "Alias for sscal! - scale a single-precision vector in place."
  (^floats [alpha x]
   (sscal! alpha x))
  (^floats [alpha x incx]
   (sscal! alpha x incx)))

(defn axpy
  "Alias for saxpy - compute alpha*x + y (non-mutating)."
  ^floats [alpha x y]
  (saxpy alpha x y))

(defn axpy!
  "Alias for saxpy! - compute y = alpha*x + y in place."
  (^floats [alpha x y]
   (saxpy! alpha x y))
  (^floats [alpha x incx y incy]
   (saxpy! alpha x incx y incy)))

(defn copy
  "Alias for scopy - copy a single-precision vector (non-mutating)."
  ^floats [x]
  (scopy x))

(defn copy!
  "Alias for scopy! - copy vector x to y in place."
  (^floats [x y]
   (scopy! x y))
  (^floats [x incx y incy]
   (scopy! x incx y incy)))
