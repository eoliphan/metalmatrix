(ns metalmatrix.core-float
  "Main public API for Metal Matrix single-precision (float) implementation.

   This namespace provides the entry point for using the :accelerate-float implementation
   of core.matrix backed by Apple's Accelerate framework for high-performance
   BLAS operations on OSX using single-precision (float32) arithmetic.

   Requiring this namespace will register the :accelerate-float implementation with
   core.matrix, making it available via:

     (set-current-implementation :accelerate-float)

   The implementation uses Java 21's Foreign Function & Memory (FFM) API to
   call native Accelerate functions without JNI overhead.

   Usage:
     (require '[metalmatrix.core-float])
     (require '[clojure.core.matrix :refer [set-current-implementation matrix shape mget]])
     (set-current-implementation :accelerate-float)
     (def m (matrix [[1 2] [3 4]]))
     (shape m)  ; => [2 2]
     (mget m 0 0)  ; => 1.0

   Comparison with :accelerate (double):
   - :accelerate       - 64-bit double precision, more accurate
   - :accelerate-float - 32-bit single precision, half the memory, potentially faster"
  (:require
   ;; Float protocol implementations
   [metalmatrix.impl.protocols-float]
   ;; Base float types and constructors
   [metalmatrix.impl.float :as float-base]
   ;; core.matrix implementation registry
   [clojure.core.matrix.implementations :as imp]))

;; =============================================================================
;; Implementation Registration
;; =============================================================================

;; Register the :accelerate-float implementation with core.matrix.
;; This allows users to call (set-current-implementation :accelerate-float) after
;; requiring this namespace.
;;
;; The registration requires a canonical matrix instance - we use a simple 2x2
;; matrix which can serve as the prototype for constructing other matrices.

(def ^:private canonical-float-matrix
  "A canonical AccelerateFloatMatrix instance used for implementation registration.
   This is a 2x2 matrix that serves as the prototype for core.matrix operations."
  (float-base/->accelerate-float-matrix [[1 2] [3 4]]))

(imp/register-implementation canonical-float-matrix)

;; =============================================================================
;; Public Convenience Functions
;; =============================================================================

(defn accelerate-float-matrix
  "Create an AccelerateFloatMatrix from nested vectors of numbers.

   This is a convenience wrapper around the base constructor that provides
   a public API entry point for creating accelerate-backed float matrices directly.

   Arguments:
     data - Nested vectors/sequences of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)

   Returns: AccelerateFloatMatrix instance

   Example:
     (accelerate-float-matrix [[1 2 3]
                                [4 5 6]])
     ; Creates a 2x3 matrix stored in column-major order"
  [data & {:keys [column-major?]
           :or {column-major? true}}]
  (float-base/->accelerate-float-matrix data :column-major? column-major?))

(defn zeros
  "Create an AccelerateFloatMatrix filled with zeros.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateFloatMatrix instance"
  [rows cols & {:keys [column-major?]
                :or {column-major? true}}]
  (float-base/zeros rows cols :column-major? column-major?))

(defn ones
  "Create an AccelerateFloatMatrix filled with ones.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateFloatMatrix instance"
  [rows cols & {:keys [column-major?]
                :or {column-major? true}}]
  (float-base/ones rows cols :column-major? column-major?))

(defn identity-matrix
  "Create an identity matrix (1s on diagonal, 0s elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateFloatMatrix instance"
  [n & {:keys [column-major?]
        :or {column-major? true}}]
  (float-base/identity-matrix n :column-major? column-major?))

;; =============================================================================
;; Info and Diagnostics
;; =============================================================================

(defn implementation-info
  "Return information about the accelerate-float implementation."
  []
  {:implementation :accelerate-float
   :description "Apple Accelerate backend for core.matrix (single-precision float)"
   :supported-dimensions #{0 1 2}
   :element-type Float/TYPE
   :storage :column-major
   :precision :single})
