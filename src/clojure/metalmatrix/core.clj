(ns metalmatrix.core
  "Main public API for Metal Matrix.

   This namespace provides the entry point for using the :accelerate implementation
   of core.matrix backed by Apple's Accelerate framework for high-performance
   BLAS operations on OSX.

   Requiring this namespace will register the :accelerate implementation with
   core.matrix, making it available via:

     (set-current-implementation :accelerate)

   The implementation uses Java 21's Foreign Function & Memory (FFM) API to
   call native Accelerate functions without JNI overhead.

   Usage:
     (require '[metalmatrix.core])
     (require '[clojure.core.matrix :refer [set-current-implementation matrix shape mget]])
     (set-current-implementation :accelerate)
     (def m (matrix [[1 2] [3 4]]))
     (shape m)  ; => [2 2]
     (mget m 0 0)  ; => 1.0"
  (:require
   ;; Core protocol implementations - these must be loaded to extend AccelerateMatrix
   [metalmatrix.impl.protocols.mandatory]
   ;; Arithmetic protocol implementations (matrix-add, matrix-sub, matrix-multiply)
   [metalmatrix.impl.protocols.arithmetic]
   ;; BLAS protocol implementations (gemm!, gemv!)
   [metalmatrix.impl.protocols.blas]
   ;; Vector operations (length, normalise, vector-dot)
   [metalmatrix.impl.protocols.vector-ops]
   ;; Structure operations (transpose, reshape)
   [metalmatrix.impl.protocols.structure]
   ;; Slicing operations (get-row, get-column, get-major-slice)
   [metalmatrix.impl.protocols.slicing]
   ;; Functional operations (element-seq, element-map, element-reduce)
   [metalmatrix.impl.protocols.functional]
   ;; Equality operations (matrix-equals, matrix-equals-epsilon)
   [metalmatrix.impl.protocols.equality]
   ;; Linear algebra operations (LU, QR, SVD, Cholesky, Eigen decompositions)
   [metalmatrix.impl.protocols.linear-algebra]
   ;; Matrix operations (trace, determinant, inverse)
   [metalmatrix.impl.protocols.matrix-ops]
   ;; Base types and constructors
   [metalmatrix.impl.base :as base]
   ;; core.matrix implementation registry
   [clojure.core.matrix.implementations :as imp]))

;; =============================================================================
;; Implementation Registration
;; =============================================================================

;; Register the :accelerate implementation with core.matrix.
;; This allows users to call (set-current-implementation :accelerate) after
;; requiring this namespace.
;;
;; The registration requires a canonical matrix instance - we use a simple 2x2
;; matrix which can serve as the prototype for constructing other matrices.

(def ^:private canonical-matrix
  "A canonical AccelerateMatrix instance used for implementation registration.
   This is a 2x2 matrix that serves as the prototype for core.matrix operations."
  (base/->accelerate-matrix [[1 2] [3 4]]))

(imp/register-implementation canonical-matrix)

;; =============================================================================
;; Public Convenience Functions
;; =============================================================================

(defn accelerate-matrix
  "Create an AccelerateMatrix from nested vectors of numbers.

   This is a convenience wrapper around the base constructor that provides
   a public API entry point for creating accelerate-backed matrices directly.

   Arguments:
     data - Nested vectors/sequences of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)

   Returns: AccelerateMatrix instance

   Example:
     (accelerate-matrix [[1 2 3]
                         [4 5 6]])
     ; Creates a 2x3 matrix stored in column-major order"
  [data & {:keys [column-major?]
           :or {column-major? true}}]
  (base/->accelerate-matrix data :column-major? column-major?))

(defn zeros
  "Create an AccelerateMatrix filled with zeros.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateMatrix instance"
  [rows cols & {:keys [column-major?]
                :or {column-major? true}}]
  (base/zeros rows cols :column-major? column-major?))

(defn ones
  "Create an AccelerateMatrix filled with ones.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateMatrix instance"
  [rows cols & {:keys [column-major?]
                :or {column-major? true}}]
  (base/ones rows cols :column-major? column-major?))

(defn identity-matrix
  "Create an identity matrix (1s on diagonal, 0s elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateMatrix instance"
  [n & {:keys [column-major?]
        :or {column-major? true}}]
  (base/identity-matrix n :column-major? column-major?))

;; =============================================================================
;; Info and Diagnostics
;; =============================================================================

(defn implementation-info
  "Return information about the accelerate implementation."
  []
  {:implementation :accelerate
   :description "Apple Accelerate backend for core.matrix"
   :supported-dimensions #{0 1 2}
   :element-type Double/TYPE
   :storage :column-major})
