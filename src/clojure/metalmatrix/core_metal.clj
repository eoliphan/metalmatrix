(ns metalmatrix.core-metal
  "GPU-accelerated matrix implementation using Apple Metal.

   This namespace provides the entry point for using the :metal implementation
   of core.matrix backed by Metal Performance Shaders (MPS) for high-performance
   GPU-accelerated matrix operations on macOS.

   Requiring this namespace will register the :metal implementation with
   core.matrix, making it available via:

     (set-current-implementation :metal)

   The implementation uses Java 21's Foreign Function & Memory (FFM) API to
   call native Metal functions, leveraging MPS for optimized matrix operations.

   Key characteristics:
     - GPU-accelerated GEMM via MPS
     - Float32 precision (Metal limitation - no float64 support)
     - Automatic threshold-based dispatch (GPU for large matrices)
     - Row-major storage (MPS convention)
     - 256-byte row alignment for optimal performance

   Usage:
     (require '[metalmatrix.core-metal])
     (require '[clojure.core.matrix :as m])
     (require '[clojure.core.matrix.operators :as ops])

     ;; Set Metal as default implementation
     (m/set-current-implementation :metal)

     ;; Create matrices - they will be GPU-resident
     (def a (m/matrix [[1 2 3] [4 5 6]]))
     (def b (m/matrix [[7 8] [9 10] [11 12]]))

     ;; Operations use MPS when beneficial
     (m/mmul a b)  ; GPU-accelerated matrix multiply

   For CPU-only operations, use:
     (require '[metalmatrix.core])
     (m/set-current-implementation :accelerate)

   See also:
     - metalmatrix.core for CPU Accelerate implementation
     - metalmatrix.impl.metal for MetalMatrix type details
     - metalmatrix.transfer for CPU/GPU data transfer utilities"
  (:require
   ;; Metal matrix type and constructors
   [metalmatrix.impl.metal :as metal]
   ;; Protocol implementations for MetalMatrix
   [metalmatrix.impl.protocols.metal]
   ;; Dispatch utilities
   [metalmatrix.dispatch :as dispatch]
   ;; MPS operations
   [metalmatrix.metal.mps :as mps]
   ;; Transfer utilities
   [metalmatrix.transfer :as transfer]
   ;; core.matrix implementation registry
   [clojure.core.matrix.implementations :as imp])
  (:import [mm.metal MetalDevice]))

;; =============================================================================
;; Implementation Registration
;; =============================================================================

(def ^:private canonical-metal-matrix
  "A canonical MetalMatrix instance used for implementation registration.
   This is a 2x2 matrix that serves as the prototype for core.matrix operations."
  (when (MetalDevice/isMetalAvailable)
    (metal/->metal-matrix [[1 2] [3 4]])))

;; Register the :metal implementation if Metal is available
(when canonical-metal-matrix
  (imp/register-implementation canonical-metal-matrix))

;; =============================================================================
;; Availability Check
;; =============================================================================

(defn metal-available?
  "Returns true if Metal GPU is available on this system.

   Metal requires:
   - macOS 10.14 (Mojave) or later
   - A Metal-capable GPU (any Mac from 2012 or later)
   - Java 21+ with FFM support

   Example:
     (when (metal-available?)
       (m/set-current-implementation :metal))"
  []
  (MetalDevice/isMetalAvailable))

(defn device-info
  "Returns information about the Metal device, or nil if not available.

   Returns map with:
     :name - Device name (e.g., 'Apple M4 Max')
     :max-buffer-length - Maximum buffer size in bytes
     :recommended-max-working-set - Recommended memory usage limit

   Example:
     (device-info)
     ;; => {:name \"Apple M4 Max\"
     ;;     :max-buffer-length 17179869184
     ;;     :recommended-max-working-set 68719476736}"
  []
  (when (metal-available?)
    (let [device (MetalDevice/getDefaultDevice)]
      {:name (MetalDevice/getDeviceName device)
       :max-buffer-length (MetalDevice/getMaxBufferLength device)
       :recommended-max-working-set (MetalDevice/getRecommendedMaxWorkingSetSize device)})))

;; =============================================================================
;; Public API - Matrix Construction
;; =============================================================================

(defn matrix
  "Create a MetalMatrix from nested vectors of numbers.

   The data will be transferred to GPU memory in float32 format.

   Arguments:
     data - Nested vectors/sequences of numbers, e.g., [[1 2 3] [4 5 6]]

   Options (keyword arguments):
     :align? - Whether to pad dimensions for optimal MPS performance (default true)
     :use-pool? - Whether to use buffer pooling (default false)

   Returns: MetalMatrix instance (GPU-resident)

   Example:
     (matrix [[1 2 3]
              [4 5 6]])
     ; => #MetalMatrix[2x3 :gpu]

   Note: Data is converted from float64 to float32, which may lose precision."
  [data & {:keys [align? use-pool?]
           :or {align? true use-pool? false}}]
  (if (metal-available?)
    (metal/->metal-matrix data :align? align? :use-pool? use-pool?)
    (throw (ex-info "Metal not available. Use metalmatrix.core for CPU operations."
                    {:cause :metal-not-available}))))

(defn zeros
  "Create a MetalMatrix filled with zeros.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :align? - Whether to pad dimensions for optimal MPS performance (default true)
     :use-pool? - Whether to use buffer pooling (default false)

   Returns: MetalMatrix filled with zeros

   Example:
     (zeros 3 4)
     ; => #MetalMatrix[3x4 :gpu]"
  [rows cols & {:keys [align? use-pool?]
                :or {align? true use-pool? false}}]
  (if (metal-available?)
    (metal/zeros rows cols :align? align? :use-pool? use-pool?)
    (throw (ex-info "Metal not available. Use metalmatrix.core for CPU operations."
                    {:cause :metal-not-available}))))

(defn ones
  "Create a MetalMatrix filled with ones.

   Arguments:
     rows - Number of rows
     cols - Number of columns

   Options (keyword arguments):
     :align? - Whether to pad dimensions for optimal MPS performance (default true)
     :use-pool? - Whether to use buffer pooling (default false)

   Returns: MetalMatrix filled with 1.0

   Example:
     (ones 2 3)
     ; => #MetalMatrix[2x3 :gpu]"
  [rows cols & {:keys [align? use-pool?]
                :or {align? true use-pool? false}}]
  (if (metal-available?)
    (metal/ones rows cols :align? align? :use-pool? use-pool?)
    (throw (ex-info "Metal not available. Use metalmatrix.core for CPU operations."
                    {:cause :metal-not-available}))))

(defn identity-matrix
  "Create an identity matrix (1s on diagonal, 0s elsewhere).

   Arguments:
     n - Size of the square matrix (n x n)

   Options (keyword arguments):
     :align? - Whether to pad dimensions for optimal MPS performance (default true)
     :use-pool? - Whether to use buffer pooling (default false)

   Returns: n x n identity matrix

   Example:
     (identity-matrix 3)
     ; => #MetalMatrix[3x3 :gpu]"
  [n & {:keys [align? use-pool?]
        :or {align? true use-pool? false}}]
  (if (metal-available?)
    (metal/identity-matrix n :align? align? :use-pool? use-pool?)
    (throw (ex-info "Metal not available. Use metalmatrix.core for CPU operations."
                    {:cause :metal-not-available}))))

(def eye
  "Alias for identity-matrix."
  identity-matrix)

;; =============================================================================
;; Transfer Utilities
;; =============================================================================

(def to-metal
  "Transfer a matrix to GPU memory.

   Converts any matrix (AccelerateMatrix, nested vectors, etc.) to MetalMatrix.
   Data is converted from float64 to float32.

   Arguments:
     m - Source matrix (any core.matrix implementation)

   Returns: MetalMatrix (GPU-resident)

   Example:
     (require '[metalmatrix.core :as cpu])
     (def cpu-matrix (cpu/matrix [[1 2] [3 4]]))
     (def gpu-matrix (to-metal cpu-matrix))"
  transfer/to-metal)

(def to-cpu
  "Transfer a matrix from GPU to CPU memory.

   Converts MetalMatrix to AccelerateMatrix (float64).

   Arguments:
     m - MetalMatrix

   Returns: AccelerateMatrix (CPU-resident)

   Example:
     (def gpu-result (m/mmul gpu-a gpu-b))
     (def cpu-result (to-cpu gpu-result))"
  transfer/to-cpu)

;; =============================================================================
;; Dispatch Configuration
;; =============================================================================

(def set-gpu-threshold!
  "Set the element count threshold for GPU dispatch.

   Matrices with element count >= threshold will use GPU.
   Smaller matrices will fall back to CPU.

   Default is 10000 elements (~100x100 matrix).

   Arguments:
     n - Element count threshold

   Example:
     (set-gpu-threshold! 50000)  ; Only use GPU for ~224x224+ matrices"
  dispatch/set-gpu-threshold!)

(defmacro with-backend
  "Execute code with a forced backend (:gpu or :cpu).

   Useful for testing or forcing specific behavior.

   Example:
     (with-backend :gpu
       (m/mmul a b))  ; Force GPU even for small matrices"
  [backend & body]
  `(dispatch/with-backend ~backend ~@body))

;; =============================================================================
;; Implementation Info
;; =============================================================================

(defn implementation-info
  "Return information about the Metal implementation.

   Returns map with:
     :implementation - :metal
     :description - Human-readable description
     :element-type - Float/TYPE (float32)
     :storage - :row-major
     :metal-available - true/false
     :device-info - Device details if available"
  []
  {:implementation :metal
   :description "Metal GPU backend for core.matrix (float32 via MPS)"
   :supported-dimensions #{0 1 2}
   :element-type Float/TYPE
   :storage :row-major
   :metal-available (metal-available?)
   :device-info (device-info)})
