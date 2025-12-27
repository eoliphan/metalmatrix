(ns metalmatrix.core-complex
  "Main public API for Metal Matrix complex number support.

   This namespace provides the entry point for using the :accelerate-complex
   implementation of core.matrix backed by Apple's Accelerate framework for
   high-performance complex BLAS/LAPACK operations on OSX.

   Requiring this namespace will register the :accelerate-complex implementation
   with core.matrix, making it available via:

     (set-current-implementation :accelerate-complex)

   Complex numbers are represented as [real imag] pairs throughout the API.
   The implementation uses Java 21's Foreign Function & Memory (FFM) API to
   call native Accelerate functions (zgemm, zgesv, zgeev, etc.).

   Usage:
     (require '[metalmatrix.core-complex])
     (require '[clojure.core.matrix :refer [set-current-implementation matrix shape mget]])
     (set-current-implementation :accelerate-complex)
     (def m (matrix [[[[1 0] [2 0]] [[3 0] [4 0]]]]))  ; 2x2 complex matrix
     (shape m)  ; => [2 2]
     (mget m 0 0)  ; => [1.0 0.0]"
  (:require
   ;; Protocol implementations for AccelerateComplexMatrix
   [metalmatrix.impl.protocols-complex]
   ;; Base complex type and constructors
   [metalmatrix.impl.complex :as complex-base]
   ;; core.matrix implementation registry
   [clojure.core.matrix.implementations :as imp]))

;; =============================================================================
;; Implementation Registration
;; =============================================================================

;; Register the :accelerate-complex implementation with core.matrix.
;; This allows users to call (set-current-implementation :accelerate-complex)
;; after requiring this namespace.
;;
;; The registration requires a canonical matrix instance - we use a simple 2x2
;; complex matrix which can serve as the prototype for constructing other matrices.

(def ^:private canonical-matrix
  "A canonical AccelerateComplexMatrix instance used for implementation registration.
   This is a 2x2 complex matrix that serves as the prototype for core.matrix operations."
  (complex-base/->accelerate-complex-matrix [[[1.0 0.0] [2.0 0.0]]
                                             [[3.0 0.0] [4.0 0.0]]]))

(imp/register-implementation canonical-matrix)

;; =============================================================================
;; Public Convenience Functions
;; =============================================================================

(defn complex-matrix
  "Create an AccelerateComplexMatrix from nested vectors of complex numbers.

   This is a convenience wrapper around the base constructor that provides
   a public API entry point for creating complex matrices directly.

   Complex numbers can be specified as:
   - [real imag] vectors
   - {:real r :imag i} maps
   - Single numbers (treated as real with imag=0)

   Arguments:
     data - Nested vectors/sequences of complex numbers

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)

   Returns: AccelerateComplexMatrix instance

   Example:
     (complex-matrix [[[1 2] [3 4]]    ; (1+2i) (3+4i)
                      [[5 6] [7 8]]])  ; (5+6i) (7+8i)
     ; Creates a 2x2 complex matrix"
  [data & {:keys [column-major?]
           :or {column-major? true}}]
  (complex-base/->accelerate-complex-matrix data :column-major? column-major?))

(defn complex
  "Create a single complex number as a 1x1 matrix.

   Arguments:
     real - Real part
     imag - Imaginary part (default 0)

   Returns: 1x1 AccelerateComplexMatrix"
  ([real]
   (complex-base/->accelerate-complex-matrix [[[(double real) 0.0]]]))
  ([real imag]
   (complex-base/->accelerate-complex-matrix [[[(double real) (double imag)]]])))

(defn complex-from-real
  "Create a complex matrix from a matrix of real values.
   All imaginary parts will be set to 0.

   Arguments:
     data - Nested vectors of real numbers

   Returns: AccelerateComplexMatrix instance

   Example:
     (complex-from-real [[1 2] [3 4]])
     ; Creates a 2x2 complex matrix with (1+0i), (2+0i), (3+0i), (4+0i)"
  [data & {:keys [column-major?]
           :or {column-major? true}}]
  (complex-base/from-real-matrix data :column-major? column-major?))

(defn complex-from-parts
  "Create a complex matrix from separate real and imaginary matrices.

   Arguments:
     real-data - Nested vectors of real parts
     imag-data - Nested vectors of imaginary parts

   Returns: AccelerateComplexMatrix instance

   Example:
     (complex-from-parts [[1 2] [3 4]]  ; Real parts
                         [[0 1] [0 0]]) ; Imaginary parts
     ; Creates (1+0i), (2+1i), (3+0i), (4+0i)"
  [real-data imag-data & {:keys [column-major?]
                          :or {column-major? true}}]
  (complex-base/from-real-imag-matrices real-data imag-data :column-major? column-major?))

(defn zeros
  "Create an AccelerateComplexMatrix filled with zeros (0+0i).

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateComplexMatrix instance"
  [rows cols & {:keys [column-major?]
                :or {column-major? true}}]
  (complex-base/zeros rows cols :column-major? column-major?))

(defn ones
  "Create an AccelerateComplexMatrix filled with ones (1+0i).

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateComplexMatrix instance"
  [rows cols & {:keys [column-major?]
                :or {column-major? true}}]
  (complex-base/ones rows cols :column-major? column-major?))

(defn fill
  "Create an AccelerateComplexMatrix filled with a specific complex value.

   Arguments:
     rows - Number of rows
     cols - Number of columns
     real - Real part of the fill value
     imag - Imaginary part of the fill value

   Returns: AccelerateComplexMatrix instance"
  [rows cols real imag & {:keys [column-major?]
                          :or {column-major? true}}]
  (complex-base/complex-ones rows cols real imag :column-major? column-major?))

(defn identity-matrix
  "Create a complex identity matrix (1+0i on diagonal, 0+0i elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :column-major? - Storage order (default true)

   Returns: AccelerateComplexMatrix instance"
  [n & {:keys [column-major?]
        :or {column-major? true}}]
  (complex-base/identity-matrix n :column-major? column-major?))

;; =============================================================================
;; Complex Number Operations
;; =============================================================================

(defn conjugate
  "Conjugate a complex matrix (negate all imaginary parts).

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: New conjugated matrix"
  [m]
  (let [result (complex-base/copy m)]
    (complex-base/conjugate! result)))

(defn conjugate-transpose
  "Compute the conjugate transpose (Hermitian transpose) of a complex matrix.
   This is A^H where A^H[i,j] = conj(A[j,i]).

   Also known as the adjoint or Hermitian adjoint.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: AccelerateComplexMatrix (cols x rows)"
  [m]
  (metalmatrix.impl.protocols-complex/conjugate-transpose m))

(defn hermitian?
  "Check if a matrix is Hermitian (equal to its conjugate transpose).

   A Hermitian matrix satisfies A = A^H, meaning:
   - All diagonal elements are real
   - A[i,j] = conj(A[j,i]) for all i,j

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: boolean"
  [m]
  (metalmatrix.impl.protocols-complex/hermitian? m))

;; =============================================================================
;; Element Access
;; =============================================================================

(defn get-element
  "Get the complex element at position (row, col) as [real imag].

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: [real imag] vector"
  [m row col]
  (complex-base/mget m row col))

(defn get-real
  "Get the real part of the element at position (row, col).

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double"
  ^double [m row col]
  (complex-base/mget-real m row col))

(defn get-imag
  "Get the imaginary part of the element at position (row, col).

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double"
  ^double [m row col]
  (complex-base/mget-imag m row col))

(defn set-element!
  "Set the complex element at position (row, col).

   Arguments:
     m    - AccelerateComplexMatrix instance
     row  - Row index (0-based)
     col  - Column index (0-based)
     real - Real part
     imag - Imaginary part

   Returns: nil"
  [m row col real imag]
  (complex-base/mset! m row col real imag))

(defn magnitude
  "Calculate the magnitude (absolute value) of a complex element.
   |z| = sqrt(real^2 + imag^2)

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double"
  ^double [m row col]
  (complex-base/magnitude m row col))

(defn phase
  "Calculate the phase (argument) of a complex element.
   arg(z) = atan2(imag, real)

   Arguments:
     m   - AccelerateComplexMatrix instance
     row - Row index (0-based)
     col - Column index (0-based)

   Returns: double (radians)"
  ^double [m row col]
  (complex-base/phase m row col))

;; =============================================================================
;; Eigenvalue Decomposition
;; =============================================================================

(defn eigen
  "Compute eigenvalue decomposition of a complex matrix.

   For Hermitian matrices (A = A^H), uses the more efficient zheev
   which produces real eigenvalues.

   For general complex matrices, uses zgeev which produces complex
   eigenvalues.

   Arguments:
     m - Square AccelerateComplexMatrix instance

   Returns:
     {:eigenvalues ...     ; Real (for Hermitian) or complex [[r i]...] eigenvalues
      :eigenvectors ...    ; AccelerateComplexMatrix of eigenvectors
      :hermitian? ...      ; true if Hermitian algorithm was used
      :info ...}           ; LAPACK info code"
  [m]
  (metalmatrix.impl.protocols-complex/eigenvalue-decomposition m))

;; =============================================================================
;; Conversion
;; =============================================================================

(defn to-nested-vectors
  "Convert an AccelerateComplexMatrix to nested Clojure vectors.
   Each element is represented as a [real imag] vector.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: Nested vectors [[row0] [row1] ...]"
  [m]
  (complex-base/matrix->nested-vectors m))

(defn to-nested-maps
  "Convert an AccelerateComplexMatrix to nested vectors with map elements.
   Each element is represented as {:real r :imag i}.

   Arguments:
     m - AccelerateComplexMatrix instance

   Returns: Nested vectors [[row0] [row1] ...]"
  [m]
  (complex-base/matrix->nested-maps m))

;; =============================================================================
;; Info and Diagnostics
;; =============================================================================

(defn implementation-info
  "Return information about the accelerate-complex implementation."
  []
  {:implementation :accelerate-complex
   :description "Apple Accelerate backend for core.matrix (double-precision complex)"
   :supported-dimensions #{0 1 2}
   :element-type :complex-double
   :storage :column-major
   :blas-functions [:zgemm :zgemv :zscal :zaxpy :zdotc :zdotu :dznrm2]
   :lapack-functions [:zgetrf :zgetri :zgeqrf :zungqr :zgesdd :zgeev :zheev :zgesv :zgels]})
