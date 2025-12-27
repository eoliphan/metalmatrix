(ns metalmatrix.native.blas
  "Clojure wrappers for CBLAS functions via Apple Accelerate framework.

   Provides high-level Clojure interfaces for common BLAS Level 1 operations
   using the Java FFM API and cached MethodHandles.

   All functions accept Clojure vectors or double arrays as input and handle
   memory allocation/deallocation automatically using confined arenas."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign MemorySegment)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- ensure-double-array
  "Coerce input to a double array. Accepts vectors, seqs, or double arrays."
  ^doubles [x]
  (if (instance? (Class/forName "[D") x)
    x
    (double-array x)))

(defn- vector-length
  "Get the length of a vector (double array or collection)."
  ^long [x]
  (if (instance? (Class/forName "[D") x)
    (alength ^doubles x)
    (count x)))

;; =============================================================================
;; BLAS Level 1 Functions
;; =============================================================================

(defn ddot
  "Compute the dot product of two vectors: result = x . y

   Arguments:
     x    - First vector (Clojure vector or double array)
     y    - Second vector (Clojure vector or double array)

   With explicit increments:
     x     - First vector
     incx  - Stride for x (default 1)
     y     - Second vector
     incy  - Stride for y (default 1)

   Returns: double - the dot product

   Example:
     (ddot [1.0 2.0 3.0] [4.0 5.0 6.0])  ; => 32.0
     (ddot [1.0 2.0 3.0 4.0] 2 [1.0 2.0] 1)  ; uses every 2nd element of x"
  (^double [x y]
   (ddot x 1 y 1))
  (^double [x incx y incy]
   (let [arr-x (ensure-double-array x)
         arr-y (ensure-double-array y)
         n (min (quot (alength arr-x) (long incx))
                (quot (alength arr-y) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/doubles->segment arena arr-x)
             seg-y (ffi/doubles->segment arena arr-y)]
         (MethodHandles/callDdot (int n) seg-x (int incx) seg-y (int incy)))))))

(defn dnrm2
  "Compute the Euclidean (L2) norm of a vector: result = ||x||_2 = sqrt(sum(x_i^2))

   Arguments:
     x    - Input vector (Clojure vector or double array)

   With explicit increment:
     x    - Input vector
     incx - Stride for x (default 1)

   Returns: double - the Euclidean norm

   Example:
     (dnrm2 [3.0 4.0])  ; => 5.0"
  (^double [x]
   (dnrm2 x 1))
  (^double [x incx]
   (let [arr-x (ensure-double-array x)
         n (quot (alength arr-x) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/doubles->segment arena arr-x)]
         (MethodHandles/callDnrm2 (int n) seg-x (int incx)))))))

(defn dscal!
  "Scale a vector in place: x = alpha * x

   This is a mutating operation - the input array is modified.

   Arguments:
     alpha - Scalar multiplier
     x     - Vector to scale (must be a double array for mutation)

   With explicit increment:
     alpha - Scalar multiplier
     x     - Vector to scale
     incx  - Stride for x (default 1)

   Returns: the modified double array x

   Example:
     (def x (double-array [1.0 2.0 3.0]))
     (dscal! 2.0 x)  ; x is now [2.0 4.0 6.0]"
  (^doubles [alpha x]
   (dscal! alpha x 1))
  (^doubles [alpha x incx]
   (let [arr-x (ensure-double-array x)
         n (quot (alength arr-x) (long incx))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/doubles->segment arena arr-x)]
         (MethodHandles/callDscal (int n) (double alpha) seg-x (int incx))
         ;; Copy results back to the array
         (let [result (ffi/segment->double-array seg-x)]
           (System/arraycopy result 0 arr-x 0 (alength arr-x)))))
     arr-x)))

(defn dscal
  "Scale a vector, returning a new vector: result = alpha * x

   Non-mutating version of dscal! - returns a new double array.

   Arguments:
     alpha - Scalar multiplier
     x     - Vector to scale (Clojure vector or double array)

   Returns: double[] - a new scaled vector

   Example:
     (dscal 2.0 [1.0 2.0 3.0])  ; => [2.0 4.0 6.0]"
  ^doubles [alpha x]
  (let [arr-x (double-array (ensure-double-array x))]
    (dscal! alpha arr-x)))

(defn dcopy!
  "Copy vector x to vector y: y = x

   This is a mutating operation - y is modified.

   Arguments:
     x - Source vector (Clojure vector or double array)
     y - Destination vector (must be double array for mutation)

   With explicit increments:
     x    - Source vector
     incx - Stride for x (default 1)
     y    - Destination vector
     incy - Stride for y (default 1)

   Returns: the modified double array y

   Example:
     (def y (double-array 3))
     (dcopy! [1.0 2.0 3.0] y)  ; y is now [1.0 2.0 3.0]"
  (^doubles [x y]
   (dcopy! x 1 y 1))
  (^doubles [x incx y incy]
   (let [arr-x (ensure-double-array x)
         arr-y (ensure-double-array y)
         n (min (quot (alength arr-x) (long incx))
                (quot (alength arr-y) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/doubles->segment arena arr-x)
             seg-y (ffi/doubles->segment arena arr-y)]
         (MethodHandles/callDcopy (int n) seg-x (int incx) seg-y (int incy))
         ;; Copy results back to the array
         (let [result (ffi/segment->double-array seg-y)]
           (System/arraycopy result 0 arr-y 0 (alength arr-y)))))
     arr-y)))

(defn dcopy
  "Copy a vector, returning a new vector.

   Non-mutating version - allocates and returns a new double array.

   Arguments:
     x - Source vector (Clojure vector or double array)

   Returns: double[] - a new copy of x

   Example:
     (dcopy [1.0 2.0 3.0])  ; => [1.0 2.0 3.0] (as double array)"
  ^doubles [x]
  (let [arr-x (ensure-double-array x)
        arr-y (double-array (alength arr-x))]
    (dcopy! arr-x arr-y)))

(defn daxpy!
  "Compute y = alpha * x + y in place.

   This is a mutating operation - y is modified.

   Arguments:
     alpha - Scalar multiplier for x
     x     - Input vector (Clojure vector or double array)
     y     - Input/output vector (must be double array for mutation)

   With explicit increments:
     alpha - Scalar multiplier for x
     x     - Input vector
     incx  - Stride for x (default 1)
     y     - Input/output vector
     incy  - Stride for y (default 1)

   Returns: the modified double array y

   Example:
     (def y (double-array [1.0 2.0 3.0]))
     (daxpy! 2.0 [1.0 1.0 1.0] y)  ; y is now [3.0 4.0 5.0]"
  (^doubles [alpha x y]
   (daxpy! alpha x 1 y 1))
  (^doubles [alpha x incx y incy]
   (let [arr-x (ensure-double-array x)
         arr-y (ensure-double-array y)
         n (min (quot (alength arr-x) (long incx))
                (quot (alength arr-y) (long incy)))]
     (ffi/with-arena [arena]
       (let [seg-x (ffi/doubles->segment arena arr-x)
             seg-y (ffi/doubles->segment arena arr-y)]
         (MethodHandles/callDaxpy (int n) (double alpha) seg-x (int incx) seg-y (int incy))
         ;; Copy results back to the array
         (let [result (ffi/segment->double-array seg-y)]
           (System/arraycopy result 0 arr-y 0 (alength arr-y)))))
     arr-y)))

(defn daxpy
  "Compute alpha * x + y, returning a new vector.

   Non-mutating version - allocates and returns a new double array.

   Arguments:
     alpha - Scalar multiplier for x
     x     - First input vector (Clojure vector or double array)
     y     - Second input vector (Clojure vector or double array)

   Returns: double[] - a new vector containing alpha * x + y

   Example:
     (daxpy 2.0 [1.0 1.0 1.0] [1.0 2.0 3.0])  ; => [3.0 4.0 5.0]"
  ^doubles [alpha x y]
  (let [arr-y (double-array (ensure-double-array y))]
    (daxpy! alpha x arr-y)))

;; =============================================================================
;; Convenience Functions
;; =============================================================================

(defn dot
  "Alias for ddot - compute dot product of two vectors."
  (^double [x y]
   (ddot x y))
  (^double [x incx y incy]
   (ddot x incx y incy)))

(defn norm
  "Alias for dnrm2 - compute Euclidean norm of a vector."
  (^double [x]
   (dnrm2 x))
  (^double [x incx]
   (dnrm2 x incx)))

(defn scale
  "Alias for dscal - scale a vector (non-mutating)."
  ^doubles [alpha x]
  (dscal alpha x))

(defn scale!
  "Alias for dscal! - scale a vector in place."
  (^doubles [alpha x]
   (dscal! alpha x))
  (^doubles [alpha x incx]
   (dscal! alpha x incx)))

(defn axpy
  "Alias for daxpy - compute alpha*x + y (non-mutating)."
  ^doubles [alpha x y]
  (daxpy alpha x y))

(defn axpy!
  "Alias for daxpy! - compute y = alpha*x + y in place."
  (^doubles [alpha x y]
   (daxpy! alpha x y))
  (^doubles [alpha x incx y incy]
   (daxpy! alpha x incx y incy)))

(defn copy
  "Alias for dcopy - copy a vector (non-mutating)."
  ^doubles [x]
  (dcopy x))

(defn copy!
  "Alias for dcopy! - copy vector x to y in place."
  (^doubles [x y]
   (dcopy! x y))
  (^doubles [x incx y incy]
   (dcopy! x incx y incy)))
