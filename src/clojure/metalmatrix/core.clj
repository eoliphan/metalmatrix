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

   This namespace also provides type-dispatched matrix construction that supports
   multiple element types:
     - :double  - 64-bit double precision (default, :accelerate backend)
     - :float   - 32-bit single precision (:accelerate-float backend)
     - :complex - Complex double precision (:accelerate-complex backend)
     - :auto    - Automatically detect type from input data

   Usage:
     (require '[metalmatrix.core :as mm])
     (mm/matrix [[1 2] [3 4]])                    ; double matrix (default)
     (mm/matrix [[1 2] [3 4]] :type :float)       ; float matrix
     (mm/matrix [[[1 0] [2 0]]] :type :complex)   ; complex matrix
     (mm/matrix [[1 2] [3 4]] :type :auto)        ; auto-detect type

   For core.matrix integration:
     (require '[clojure.core.matrix :refer [set-current-implementation]])
     (set-current-implementation :accelerate)     ; double precision
     (set-current-implementation :accelerate-float)   ; single precision
     (set-current-implementation :accelerate-complex) ; complex numbers"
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
   ;; Cross-type coercion (float -> double -> complex)
   [metalmatrix.impl.coercion :as coerce]
   ;; Automatic type detection for :auto type parameter
   [metalmatrix.impl.type-detection :as type-detect]
   ;; Base types and constructors for double precision
   [metalmatrix.impl.base :as base]
   ;; Float implementation
   [metalmatrix.impl.float :as float-base]
   ;; Complex implementation
   [metalmatrix.impl.complex :as complex-base]
   ;; Float protocol implementations (for registration)
   [metalmatrix.impl.protocols-float]
   ;; Complex protocol implementations (for registration)
   [metalmatrix.impl.protocols-complex]
   ;; core.matrix implementation registry
   [clojure.core.matrix.implementations :as imp]))

;; =============================================================================
;; Implementation Registration
;; =============================================================================

;; Register all three implementations with core.matrix.
;; This allows users to call (set-current-implementation :accelerate),
;; (set-current-implementation :accelerate-float), or
;; (set-current-implementation :accelerate-complex) after requiring this namespace.
;;
;; Each registration requires a canonical matrix instance - we use simple 2x2
;; matrices which serve as prototypes for constructing other matrices.

(def ^:private canonical-double-matrix
  "A canonical AccelerateMatrix instance used for implementation registration.
   This is a 2x2 matrix that serves as the prototype for core.matrix operations."
  (base/->accelerate-matrix [[1 2] [3 4]]))

(def ^:private canonical-float-matrix
  "A canonical AccelerateFloatMatrix instance used for implementation registration.
   This is a 2x2 matrix that serves as the prototype for core.matrix operations."
  (float-base/->accelerate-float-matrix [[1 2] [3 4]]))

(def ^:private canonical-complex-matrix
  "A canonical AccelerateComplexMatrix instance used for implementation registration.
   This is a 2x2 complex matrix that serves as the prototype for core.matrix operations."
  (complex-base/->accelerate-complex-matrix [[[1.0 0.0] [2.0 0.0]]
                                             [[3.0 0.0] [4.0 0.0]]]))

;; Register all three implementations
(imp/register-implementation canonical-double-matrix)
(imp/register-implementation canonical-float-matrix)
(imp/register-implementation canonical-complex-matrix)

;; =============================================================================
;; Internal Construction Helpers
;; =============================================================================

(defn- construct-double-matrix
  "Internal helper to construct a double-precision matrix."
  [data]
  (base/->accelerate-matrix data))

(defn- construct-float-matrix
  "Internal helper to construct a single-precision float matrix."
  [data]
  (float-base/->accelerate-float-matrix data))

(defn- construct-complex-matrix
  "Internal helper to construct a complex matrix."
  [data]
  (complex-base/->accelerate-complex-matrix data))

;; =============================================================================
;; Type-Dispatched Matrix Construction
;; =============================================================================

(defn matrix
  "Create a matrix from nested data.

   Arguments:
     data - Nested vectors/sequences of numbers

   Options:
     :type - Element type: :double (default), :float, :complex, or :auto

   Returns: Matrix of the specified type

   For :double and :float types, data should be nested vectors of numbers:
     [[1 2] [3 4]]

   For :complex type, each element should be a [real imag] pair:
     [[[1 0] [2 0]] [[3 0] [4 0]]]  ; represents [[1+0i 2+0i] [3+0i 4+0i]]

   For :auto type, the element type is detected from the data:
     - If any element is complex (vector pair, map, or Complex record) -> :complex
     - If all elements are java.lang.Float instances -> :float
     - Otherwise (integers, longs, doubles) -> :double

   Examples:
     (matrix [[1 2] [3 4]])                              ; double matrix (default)
     (matrix [[1 2] [3 4]] :type :double)                ; explicit double
     (matrix [[1 2] [3 4]] :type :float)                 ; float matrix
     (matrix [[[1 0] [0 1]] [[0 1] [1 0]]] :type :complex)  ; complex matrix
     (matrix [[1 2] [3 4]] :type :auto)                  ; auto-detect (double)
     (matrix [[[1 0] [2 0]]] :type :auto)                ; auto-detect (complex)"
  ([data] (matrix data :type :double))
  ([data & {:keys [type] :or {type :double}}]
   (let [actual-type (if (= type :auto)
                       (type-detect/detect-data-type data)
                       type)]
     (case actual-type
       :double (construct-double-matrix data)
       :float (construct-float-matrix data)
       :complex (construct-complex-matrix data)
       (throw (IllegalArgumentException. (str "Unknown matrix type: " actual-type ". Supported types: :double, :float, :complex, :auto")))))))

;; =============================================================================
;; Type-Dispatched Factory Functions
;; =============================================================================

(defn zeros
  "Create a matrix filled with zeros.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :type - Element type: :double (default), :float, or :complex
     :column-major? - Storage order (default true)

   Returns: Matrix of the specified type filled with zeros

   Examples:
     (zeros 3 3)                    ; 3x3 double zeros
     (zeros 3 3 :type :float)       ; 3x3 float zeros
     (zeros 2 2 :type :complex)     ; 2x2 complex zeros (0+0i)"
  [rows cols & {:keys [type column-major?]
                :or {type :double column-major? true}}]
  (case type
    :double (base/zeros rows cols :column-major? column-major?)
    :float (float-base/zeros rows cols :column-major? column-major?)
    :complex (complex-base/zeros rows cols :column-major? column-major?)
    (throw (IllegalArgumentException. (str "Unknown matrix type: " type ". Supported types: :double, :float, :complex")))))

(defn ones
  "Create a matrix filled with ones.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :type - Element type: :double (default), :float, or :complex
     :column-major? - Storage order (default true)

   Returns: Matrix of the specified type filled with ones
            (For complex: 1+0i)

   Examples:
     (ones 3 3)                    ; 3x3 double ones
     (ones 3 3 :type :float)       ; 3x3 float ones
     (ones 2 2 :type :complex)     ; 2x2 complex ones (1+0i)"
  [rows cols & {:keys [type column-major?]
                :or {type :double column-major? true}}]
  (case type
    :double (base/ones rows cols :column-major? column-major?)
    :float (float-base/ones rows cols :column-major? column-major?)
    :complex (complex-base/ones rows cols :column-major? column-major?)
    (throw (IllegalArgumentException. (str "Unknown matrix type: " type ". Supported types: :double, :float, :complex")))))

(defn identity-matrix
  "Create an identity matrix (1s on diagonal, 0s elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :type - Element type: :double (default), :float, or :complex
     :column-major? - Storage order (default true)

   Returns: n x n identity matrix of the specified type
            (For complex: 1+0i on diagonal, 0+0i elsewhere)

   Examples:
     (identity-matrix 3)                    ; 3x3 double identity
     (identity-matrix 3 :type :float)       ; 3x3 float identity
     (identity-matrix 2 :type :complex)     ; 2x2 complex identity"
  [n & {:keys [type column-major?]
        :or {type :double column-major? true}}]
  (case type
    :double (base/identity-matrix n :column-major? column-major?)
    :float (float-base/identity-matrix n :column-major? column-major?)
    :complex (complex-base/identity-matrix n :column-major? column-major?)
    (throw (IllegalArgumentException. (str "Unknown matrix type: " type ". Supported types: :double, :float, :complex")))))

(def eye
  "Alias for identity-matrix.

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :type - Element type: :double (default), :float, or :complex
     :column-major? - Storage order (default true)

   Returns: n x n identity matrix

   Examples:
     (eye 3)                    ; 3x3 double identity
     (eye 3 :type :float)       ; 3x3 float identity"
  identity-matrix)

;; =============================================================================
;; Type-Specific Direct Constructors
;; =============================================================================

(defn accelerate-matrix
  "Create an AccelerateMatrix (double precision) from nested vectors of numbers.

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

(defn accelerate-float-matrix
  "Create an AccelerateFloatMatrix (single precision) from nested vectors of numbers.

   This is a convenience wrapper around the float constructor that provides
   a public API entry point for creating accelerate-backed float matrices directly.

   Arguments:
     data - Nested vectors/sequences of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :column-major? - Storage order (default true for BLAS compatibility)

   Returns: AccelerateFloatMatrix instance

   Example:
     (accelerate-float-matrix [[1 2 3]
                               [4 5 6]])
     ; Creates a 2x3 float matrix stored in column-major order"
  [data & {:keys [column-major?]
           :or {column-major? true}}]
  (float-base/->accelerate-float-matrix data :column-major? column-major?))

(defn accelerate-complex-matrix
  "Create an AccelerateComplexMatrix from nested vectors of complex numbers.

   This is a convenience wrapper around the complex constructor that provides
   a public API entry point for creating accelerate-backed complex matrices directly.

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
     (accelerate-complex-matrix [[[1 2] [3 4]]    ; (1+2i) (3+4i)
                                 [[5 6] [7 8]]]) ; (5+6i) (7+8i)
     ; Creates a 2x2 complex matrix"
  [data & {:keys [column-major?]
           :or {column-major? true}}]
  (complex-base/->accelerate-complex-matrix data :column-major? column-major?))

;; =============================================================================
;; Info and Diagnostics
;; =============================================================================

(defn implementation-info
  "Return information about all accelerate implementations."
  ([]
   {:accelerate {:implementation :accelerate
                 :description "Apple Accelerate backend for core.matrix (double precision)"
                 :supported-dimensions #{0 1 2}
                 :element-type Double/TYPE
                 :storage :column-major}
    :accelerate-float {:implementation :accelerate-float
                       :description "Apple Accelerate backend for core.matrix (single-precision float)"
                       :supported-dimensions #{0 1 2}
                       :element-type Float/TYPE
                       :storage :column-major}
    :accelerate-complex {:implementation :accelerate-complex
                         :description "Apple Accelerate backend for core.matrix (double-precision complex)"
                         :supported-dimensions #{0 1 2}
                         :element-type :complex-double
                         :storage :column-major}})
  ([type]
   (case type
     :double (:accelerate (implementation-info))
     :float (:accelerate-float (implementation-info))
     :complex (:accelerate-complex (implementation-info))
     (throw (IllegalArgumentException. (str "Unknown type: " type))))))

;; =============================================================================
;; Type Coercion API
;; =============================================================================

(def to-float
  "Convert any supported matrix to AccelerateFloatMatrix (single precision).
   WARNING: Narrowing conversion from double or complex may lose precision.
            Complex conversion discards imaginary parts.

   Arguments:
     m - Any supported matrix type (float, double, or complex)

   Returns: AccelerateFloatMatrix

   Examples:
     (to-float double-matrix)   ; narrowing, may lose precision
     (to-float complex-matrix)  ; loses imaginary parts AND may lose precision"
  coerce/to-float)

(def to-double
  "Convert any supported matrix to AccelerateMatrix (double precision).
   Float -> double is exact. Complex -> double discards imaginary parts.

   Arguments:
     m - Any supported matrix type (float, double, or complex)

   Returns: AccelerateMatrix

   Examples:
     (to-double float-matrix)   ; widening, no precision loss
     (to-double complex-matrix) ; loses imaginary parts"
  coerce/to-double)

(def to-complex
  "Convert any supported matrix to AccelerateComplexMatrix.
   Float and double values become real parts with imaginary = 0.

   Arguments:
     m - Any supported matrix type (float, double, or complex)

   Returns: AccelerateComplexMatrix

   Examples:
     (to-complex float-matrix)  ; each element becomes [value, 0.0]
     (to-complex double-matrix) ; each element becomes [value, 0.0]"
  coerce/to-complex)

(def matrix-element-type
  "Get the element type keyword for a matrix.

   Arguments:
     m - Any supported matrix type

   Returns: :float, :double, or :complex

   Examples:
     (matrix-element-type float-matrix)   ; => :float
     (matrix-element-type double-matrix)  ; => :double
     (matrix-element-type complex-matrix) ; => :complex"
  coerce/matrix-element-type)

;; =============================================================================
;; Type Detection API
;; =============================================================================

(def detect-element-type
  "Detect the type of a single element.

   Detection Rules:
   1. If element is a complex representation -> :complex
   2. If element is a java.lang.Float instance -> :float
   3. Otherwise (integers, longs, doubles) -> :double

   Arguments:
     element - A single matrix element value

   Returns: :complex, :float, or :double

   Examples:
     (detect-element-type 1)                  ; => :double (integer)
     (detect-element-type 1.0)                ; => :double (double)
     (detect-element-type (float 1.0))        ; => :float (Float instance)
     (detect-element-type [1 2])              ; => :complex (vector form)
     (detect-element-type {:real 1 :imag 2})  ; => :complex (map form)"
  type-detect/detect-element-type)

(def detect-data-type
  "Detect the type for nested matrix data.

   Scans all elements and returns the widest type needed.
   Uses type widening rules:
   - If any element is complex -> :complex
   - Else if all elements are Float instances -> :float
   - Otherwise -> :double

   Arguments:
     data - Nested vectors/sequences of matrix data

   Returns: :complex, :float, or :double

   Examples:
     ;; Double data (default)
     (detect-data-type [[1 2] [3 4]])         ; => :double (integers)
     (detect-data-type [[1.0 2.0] [3.0 4.0]]) ; => :double (doubles)

     ;; Float data (requires all Float instances)
     (detect-data-type [[(float 1) (float 2)]
                        [(float 3) (float 4)]]) ; => :float

     ;; Complex data (any complex element triggers this)
     (detect-data-type [[[1 0] [2 0]]
                        [[3 0] [4 0]]])         ; => :complex

     ;; Mixed data uses widest type
     (detect-data-type [[(float 1) 2.0]])       ; => :double (float + double)"
  type-detect/detect-data-type)

(def complex-element?
  "Returns true if element is a complex number representation.

   An element is considered complex if:
   - It's a 2-element vector where both elements are numbers: [1 2] -> 1+2i
   - It's a map with :real and :imag keys: {:real 1 :imag 2}
   - It's an instance of metalmatrix.complex/Complex

   Arguments:
     element - Any value to check

   Returns: boolean

   Examples:
     (complex-element? [1 2])                ; => true (vector form)
     (complex-element? {:real 1 :imag 2})    ; => true (map form)
     (complex-element? (complex 1 2))        ; => true (Complex record)
     (complex-element? 1.0)                  ; => false
     (complex-element? [1 2 3])              ; => false (wrong length)"
  type-detect/complex-element?)
