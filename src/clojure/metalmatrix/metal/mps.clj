(ns metalmatrix.metal.mps
  "Metal Performance Shaders matrix operations.

   Provides Clojure-friendly wrappers around MPS matrix and vector types:
   - Matrix descriptors for defining matrix dimensions and layout
   - MPS matrices backed by Metal buffers
   - MPS vectors backed by Metal buffers
   - Utility functions for size calculations and alignment

   Memory Layout Notes:
   - MPS uses row-major storage (unlike BLAS column-major)
   - rowBytes should be 256-byte aligned for best performance
   - For double precision, use Float32 and store 2 floats per double

   Example:
     (let [device (MetalDevice/getDefaultDevice)
           buffer (memory/create-shared-buffer device (matrix-buffer-size 100 100 float32))
           desc (matrix-descriptor 100 100)
           matrix (create-mps-matrix device buffer desc)]
       ;; Use matrix with MPS operations...
       (mps-rows matrix)    ; => 100
       (mps-cols matrix))   ; => 100"
  (:require [metalmatrix.metal.memory :as memory])
  (:import [mm.metal MPSMatrix MetalDevice]
           [java.lang.foreign MemorySegment]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Data Type Constants
;; =============================================================================

(def float32
  "MPS 32-bit floating point data type."
  MPSMatrix/MPSDataTypeFloat32)

(def float16
  "MPS 16-bit floating point data type (half precision)."
  MPSMatrix/MPSDataTypeFloat16)

(def int32
  "MPS 32-bit signed integer data type."
  MPSMatrix/MPSDataTypeInt32)

(def int16
  "MPS 16-bit signed integer data type."
  MPSMatrix/MPSDataTypeInt16)

(def int8
  "MPS 8-bit signed integer data type."
  MPSMatrix/MPSDataTypeInt8)

(def uint32
  "MPS 32-bit unsigned integer data type."
  MPSMatrix/MPSDataTypeUInt32)

(def uint16
  "MPS 16-bit unsigned integer data type."
  MPSMatrix/MPSDataTypeUInt16)

(def uint8
  "MPS 8-bit unsigned integer data type."
  MPSMatrix/MPSDataTypeUInt8)

(def data-type-sizes
  "Map of data type constants to their sizes in bytes."
  {float32 4
   float16 2
   int32   4
   int16   2
   int8    1
   uint32  4
   uint16  2
   uint8   1})

;; =============================================================================
;; Utility Functions
;; =============================================================================

(defn data-type-size
  "Get the size in bytes of an MPS data type.

   Arguments:
     data-type - An MPS data type constant (e.g., float32, int32)

   Returns: Size in bytes (long)"
  ^long [data-type]
  (MPSMatrix/getDataTypeSize (int data-type)))

(defn align-to-256
  "Align a byte count to 256 bytes (optimal for MPS operations).

   MPS matrix rowBytes should typically be 256-byte aligned for best
   GPU performance.

   Arguments:
     bytes - Number of bytes to align

   Returns: Aligned byte count (long)"
  ^long [bytes]
  (MPSMatrix/alignTo256 (long bytes)))

(defn matrix-buffer-size
  "Calculate the minimum buffer size needed for an MPS matrix.

   Takes into account 256-byte alignment of rowBytes.

   Arguments:
     rows      - Number of rows
     cols      - Number of columns
     data-type - MPS data type (default: float32)

   Returns: Required buffer size in bytes (long)

   Example:
     (matrix-buffer-size 100 100 float32)  ; => aligned size"
  (^long [rows cols]
   (matrix-buffer-size rows cols float32))
  (^long [rows cols data-type]
   (MPSMatrix/calculateMatrixBufferSize (long rows) (long cols) (int data-type))))

(defn calculate-row-bytes
  "Calculate the aligned rowBytes for a matrix.

   Arguments:
     cols      - Number of columns
     data-type - MPS data type (default: float32)

   Returns: Aligned rowBytes value (long)"
  (^long [cols]
   (calculate-row-bytes cols float32))
  (^long [cols data-type]
   (let [element-size (data-type-size data-type)]
     (align-to-256 (* (long cols) element-size)))))

;; =============================================================================
;; Matrix Descriptor
;; =============================================================================

(defn matrix-descriptor
  "Create an MPS matrix descriptor.

   The descriptor defines the dimensions and memory layout of a matrix.
   rowBytes is automatically calculated with 256-byte alignment if not specified.

   Arguments:
     rows      - Number of rows in the matrix
     cols      - Number of columns in the matrix
     opts      - Optional map with:
                 :data-type  - MPS data type (default: float32)
                 :row-bytes  - Bytes per row (default: auto-calculated)

   Returns: MemorySegment pointing to the MPSMatrixDescriptor

   Example:
     (matrix-descriptor 100 100)
     (matrix-descriptor 100 100 {:data-type float16})
     (matrix-descriptor 100 100 {:row-bytes 512})"
  (^MemorySegment [rows cols]
   (matrix-descriptor rows cols {}))
  (^MemorySegment [rows cols opts]
   (let [data-type (get opts :data-type float32)
         row-bytes (or (:row-bytes opts)
                       (calculate-row-bytes cols data-type))]
     (MPSMatrix/createMatrixDescriptor
      (long rows)
      (long cols)
      (long row-bytes)
      (int data-type)))))

;; =============================================================================
;; Matrix Creation
;; =============================================================================

(defn create-mps-matrix
  "Create an MPS matrix from a Metal buffer and descriptor.

   The buffer must be large enough to hold all matrix data:
   buffer.length >= rows * rowBytes

   Arguments:
     device     - The Metal device (from MetalDevice/getDefaultDevice)
     buffer     - The MTLBuffer backing the matrix data
     descriptor - The MPSMatrixDescriptor defining the matrix layout

   Returns: MemorySegment pointing to the MPSMatrix

   Example:
     (let [desc (matrix-descriptor 100 100)
           buf (memory/create-shared-buffer device (matrix-buffer-size 100 100))
           matrix (create-mps-matrix device buf desc)]
       matrix)"
  ^MemorySegment [device buffer descriptor]
  (MPSMatrix/createMatrix device buffer descriptor))

(defn buffer->mps-matrix
  "Create MPS matrix directly from a buffer with auto-generated descriptor.

   Convenience function that creates both descriptor and matrix.

   Arguments:
     device    - The Metal device
     buffer    - The MTLBuffer to use for matrix storage
     rows      - Number of matrix rows
     cols      - Number of matrix columns
     opts      - Optional map with:
                 :data-type  - MPS data type (default: float32)
                 :row-bytes  - Bytes per row (default: auto-calculated)

   Returns: MemorySegment pointing to the MPSMatrix

   Example:
     (let [buf (memory/create-shared-buffer device 4096)
           matrix (buffer->mps-matrix device buf 10 10)]
       matrix)"
  (^MemorySegment [device buffer rows cols]
   (buffer->mps-matrix device buffer rows cols {}))
  (^MemorySegment [device buffer rows cols opts]
   (let [descriptor (matrix-descriptor rows cols opts)]
     (create-mps-matrix device buffer descriptor))))

(defn create-matrix-with-buffer
  "Create an MPS matrix with a new shared buffer of appropriate size.

   Convenience function that allocates buffer and creates matrix in one step.

   Arguments:
     device    - The Metal device
     rows      - Number of matrix rows
     cols      - Number of matrix columns
     opts      - Optional map with:
                 :data-type    - MPS data type (default: float32)
                 :storage-mode - :shared, :managed, or :private (default: :shared)

   Returns: Map with :matrix (MPSMatrix) and :buffer (MTLBuffer)

   Example:
     (let [{:keys [matrix buffer]} (create-matrix-with-buffer device 100 100)]
       (memory/copy-floats-to-gpu buffer [1.0 2.0 3.0])
       matrix)"
  ([device rows cols]
   (create-matrix-with-buffer device rows cols {}))
  ([device rows cols opts]
   (let [data-type (get opts :data-type float32)
         storage-mode (get opts :storage-mode :shared)
         buffer-size (matrix-buffer-size rows cols data-type)
         buffer (memory/create-buffer device buffer-size storage-mode)
         descriptor (matrix-descriptor rows cols {:data-type data-type})
         matrix (create-mps-matrix device buffer descriptor)]
     {:matrix matrix
      :buffer buffer})))

;; =============================================================================
;; Matrix Accessors
;; =============================================================================

(defn mps-buffer
  "Get the underlying MTLBuffer from an MPS matrix.

   Arguments:
     matrix - The MPSMatrix

   Returns: MemorySegment pointing to the MTLBuffer"
  ^MemorySegment [matrix]
  (MPSMatrix/getMatrixBuffer matrix))

(defn mps-rows
  "Get the number of rows in an MPS matrix.

   Arguments:
     matrix - The MPSMatrix

   Returns: Number of rows (long)"
  ^long [matrix]
  (MPSMatrix/getMatrixRows matrix))

(defn mps-cols
  "Get the number of columns in an MPS matrix.

   Arguments:
     matrix - The MPSMatrix

   Returns: Number of columns (long)"
  ^long [matrix]
  (MPSMatrix/getMatrixColumns matrix))

(defn mps-row-bytes
  "Get the row stride in bytes of an MPS matrix.

   Arguments:
     matrix - The MPSMatrix

   Returns: Number of bytes per row (long)"
  ^long [matrix]
  (MPSMatrix/getMatrixRowBytes matrix))

(defn mps-shape
  "Get the shape of an MPS matrix as [rows cols].

   Arguments:
     matrix - The MPSMatrix

   Returns: Vector [rows cols]"
  [matrix]
  [(mps-rows matrix) (mps-cols matrix)])

;; =============================================================================
;; Vector Descriptor
;; =============================================================================

(defn vector-descriptor
  "Create an MPS vector descriptor.

   Arguments:
     length    - Number of elements in the vector
     data-type - MPS data type (default: float32)

   Returns: MemorySegment pointing to the MPSVectorDescriptor

   Example:
     (vector-descriptor 1000)
     (vector-descriptor 1000 float16)"
  (^MemorySegment [length]
   (vector-descriptor length float32))
  (^MemorySegment [length data-type]
   (MPSMatrix/createVectorDescriptor (long length) (int data-type))))

;; =============================================================================
;; Vector Creation
;; =============================================================================

(defn create-mps-vector
  "Create an MPS vector from a Metal buffer and descriptor.

   Arguments:
     device     - The Metal device
     buffer     - The MTLBuffer backing the vector data
     descriptor - The MPSVectorDescriptor defining the vector layout

   Returns: MemorySegment pointing to the MPSVector

   Example:
     (let [desc (vector-descriptor 100)
           buf (memory/create-shared-buffer device 400)
           vec (create-mps-vector device buf desc)]
       vec)"
  ^MemorySegment [device buffer descriptor]
  (MPSMatrix/createVector device buffer descriptor))

(defn buffer->mps-vector
  "Create MPS vector directly from a buffer with auto-generated descriptor.

   Convenience function that creates both descriptor and vector.

   Arguments:
     device    - The Metal device
     buffer    - The MTLBuffer to use for vector storage
     length    - Number of vector elements
     data-type - MPS data type (default: float32)

   Returns: MemorySegment pointing to the MPSVector

   Example:
     (let [buf (memory/create-shared-buffer device 400)
           vec (buffer->mps-vector device buf 100)]
       vec)"
  (^MemorySegment [device buffer length]
   (buffer->mps-vector device buffer length float32))
  (^MemorySegment [device buffer length data-type]
   (let [descriptor (vector-descriptor length data-type)]
     (create-mps-vector device buffer descriptor))))

(defn create-vector-with-buffer
  "Create an MPS vector with a new shared buffer of appropriate size.

   Convenience function that allocates buffer and creates vector in one step.

   Arguments:
     device    - The Metal device
     length    - Number of vector elements
     opts      - Optional map with:
                 :data-type    - MPS data type (default: float32)
                 :storage-mode - :shared, :managed, or :private (default: :shared)

   Returns: Map with :vector (MPSVector) and :buffer (MTLBuffer)

   Example:
     (let [{:keys [vector buffer]} (create-vector-with-buffer device 1000)]
       (memory/copy-floats-to-gpu buffer [1.0 2.0 3.0])
       vector)"
  ([device length]
   (create-vector-with-buffer device length {}))
  ([device length opts]
   (let [data-type (get opts :data-type float32)
         storage-mode (get opts :storage-mode :shared)
         element-size (data-type-size data-type)
         buffer-size (* (long length) element-size)
         buffer (memory/create-buffer device buffer-size storage-mode)
         descriptor (vector-descriptor length data-type)
         vector (create-mps-vector device buffer descriptor)]
     {:vector vector
      :buffer buffer})))

;; =============================================================================
;; Macros
;; =============================================================================

(defmacro with-mps-matrix
  "Execute body with an MPS matrix bound, providing access to matrix and buffer.

   Binds both the MPS matrix and its underlying buffer for convenient access.

   Arguments:
     binding - [name-map-binding matrix-creation-expr]
               where matrix-creation-expr returns a map with :matrix and :buffer
     body    - Forms to execute with matrix bound

   Returns: Result of body

   Example:
     (with-mps-matrix [{:keys [matrix buffer]} (create-matrix-with-buffer device 10 10)]
       (memory/copy-floats-to-gpu buffer data)
       (mps-rows matrix))"
  [[binding expr] & body]
  `(let [~binding ~expr]
     ~@body))

;; =============================================================================
;; Matrix Multiplication
;; =============================================================================

(defn create-matrix-multiply
  "Create an MPSMatrixMultiplication kernel.

   Computes: C = alpha * op(A) * op(B) + beta * C
   where op(X) is X or X^T depending on transpose flags.

   For A (M x K) * B (K x N) = C (M x N):
     - result-rows = M
     - result-cols = N
     - inner-dim = K

   Arguments:
     device      - The Metal device
     result-rows - Number of rows in result matrix C (M)
     result-cols - Number of columns in result matrix C (N)
     inner-dim   - Inner dimension K (columns of A, rows of B)
     opts        - Optional map with:
                   :transpose-left  - Transpose A before multiply (default false)
                   :transpose-right - Transpose B before multiply (default false)
                   :alpha           - Scalar multiplier for product (default 1.0)
                   :beta            - Accumulation factor for C (default 0.0)

   Returns: MemorySegment pointing to MPSMatrixMultiplication kernel

   Example:
     ;; For 2x3 * 3x4 = 2x4 matrix multiply
     (create-matrix-multiply device 2 4 3)"
  (^MemorySegment [device result-rows result-cols inner-dim]
   (create-matrix-multiply device result-rows result-cols inner-dim {}))
  (^MemorySegment [device result-rows result-cols inner-dim opts]
   (let [transpose-left (boolean (get opts :transpose-left false))
         transpose-right (boolean (get opts :transpose-right false))
         alpha (double (get opts :alpha 1.0))
         beta (double (get opts :beta 0.0))]
     (MPSMatrix/createMatrixMultiplication
      device
      transpose-left
      transpose-right
      (long result-rows)
      (long result-cols)
      (long inner-dim)
      alpha
      beta))))

(defn encode-matrix-multiply!
  "Encode matrix multiplication to a command buffer.

   Does not execute the multiplication - call commit! and wait-until-completed!
   on the command buffer after encoding.

   Arguments:
     kernel        - The MPSMatrixMultiplication kernel
     cmd-buffer    - The MTLCommandBuffer to encode into
     left-matrix   - Left input MPSMatrix (A)
     right-matrix  - Right input MPSMatrix (B)
     result-matrix - Result MPSMatrix (C)

   Returns: nil

   Example:
     (encode-matrix-multiply! kernel cmd-buf mat-a mat-b mat-c)"
  [kernel cmd-buffer left-matrix right-matrix result-matrix]
  (MPSMatrix/encodeMatrixMultiplication
   kernel
   cmd-buffer
   left-matrix
   right-matrix
   result-matrix)
  nil)

(defn gpu-gemm!
  "Execute GPU matrix multiply: C = alpha * A * B + beta * C

   Synchronous operation - waits for GPU completion before returning.

   For A (M x K) * B (K x N) = C (M x N):
     - A must have M rows, K columns
     - B must have K rows, N columns
     - C must have M rows, N columns

   Arguments:
     device  - The Metal device
     queue   - The command queue
     A       - Left MPSMatrix
     B       - Right MPSMatrix
     C       - Result MPSMatrix (modified in place)
     opts    - Optional keyword arguments:
               :alpha        - Product scalar (default 1.0)
               :beta         - Accumulation scalar (default 0.0)
               :transpose-a  - Transpose A (default false)
               :transpose-b  - Transpose B (default false)

   Returns: The result matrix C

   Example:
     (gpu-gemm! device queue mat-a mat-b mat-c :alpha 2.0)"
  [device queue A B C & {:keys [alpha beta transpose-a transpose-b]
                         :or {alpha 1.0 beta 0.0
                              transpose-a false transpose-b false}}]
  (let [;; Get dimensions from matrices
        m (mps-rows C)
        n (mps-cols C)
        ;; Inner dimension K comes from A's cols or B's rows
        k (if transpose-a (mps-rows A) (mps-cols A))
        ;; Create multiplication kernel
        kernel (create-matrix-multiply
                device m n k
                {:alpha alpha
                 :beta beta
                 :transpose-left transpose-a
                 :transpose-right transpose-b})
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-matrix-multiply! kernel cmd-buf A B C)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    C))

(defn- flatten-to-floats
  "Flatten nested vectors to a float array."
  ^floats [data]
  (float-array (flatten data)))

(defn- unflatten-floats
  "Unflatten float array to nested vectors based on dimensions."
  [^floats arr rows cols row-bytes]
  (let [floats-per-row (/ row-bytes 4)]
    (vec
     (for [r (range rows)]
       (vec
        (for [c (range cols)]
          (aget arr (+ c (* r floats-per-row)))))))))

(defn matrix-multiply
  "Multiply two matrices on GPU.

   Takes nested vectors, returns nested vectors.
   Handles all buffer/matrix creation internally.

   Uses float32 precision.

   Arguments:
     device  - The Metal device
     queue   - The command queue
     a-data  - Matrix A as nested vectors [[row1] [row2] ...]
     b-data  - Matrix B as nested vectors

   Returns: Result matrix as nested vectors

   Example:
     (matrix-multiply device queue
                      [[1 2] [3 4]]
                      [[5 6] [7 8]])
     ;; => [[19.0 22.0] [43.0 50.0]]"
  [device queue a-data b-data]
  (let [;; Get dimensions
        a-rows (count a-data)
        a-cols (count (first a-data))
        b-rows (count b-data)
        b-cols (count (first b-data))
        c-rows a-rows
        c-cols b-cols

        _ (when-not (= a-cols b-rows)
            (throw (ex-info "Matrix dimensions incompatible for multiplication"
                            {:a-cols a-cols :b-rows b-rows})))

        ;; Calculate buffer sizes with alignment
        a-row-bytes (calculate-row-bytes a-cols)
        b-row-bytes (calculate-row-bytes b-cols)
        c-row-bytes (calculate-row-bytes c-cols)

        a-buf-size (* a-rows a-row-bytes)
        b-buf-size (* b-rows b-row-bytes)
        c-buf-size (* c-rows c-row-bytes)

        ;; Create buffers
        a-buffer (memory/create-shared-buffer device a-buf-size)
        b-buffer (memory/create-shared-buffer device b-buf-size)
        c-buffer (memory/create-shared-buffer device c-buf-size)

        ;; Prepare data with row padding for alignment
        a-flat (flatten-to-floats a-data)
        b-flat (flatten-to-floats b-data)

        ;; Copy data to GPU - need to handle row padding
        a-padded (float-array (* a-rows (/ a-row-bytes 4)))
        b-padded (float-array (* b-rows (/ b-row-bytes 4)))
        floats-per-a-row (/ a-row-bytes 4)
        floats-per-b-row (/ b-row-bytes 4)]

    ;; Copy A with padding
    (doseq [r (range a-rows)]
      (System/arraycopy a-flat (* r a-cols)
                        a-padded (* r floats-per-a-row)
                        a-cols))

    ;; Copy B with padding
    (doseq [r (range b-rows)]
      (System/arraycopy b-flat (* r b-cols)
                        b-padded (* r floats-per-b-row)
                        b-cols))

    (memory/copy-floats-to-gpu a-buffer a-padded)
    (memory/copy-floats-to-gpu b-buffer b-padded)

    ;; Create MPS matrices
    (let [a-desc (matrix-descriptor a-rows a-cols {:row-bytes a-row-bytes})
          b-desc (matrix-descriptor b-rows b-cols {:row-bytes b-row-bytes})
          c-desc (matrix-descriptor c-rows c-cols {:row-bytes c-row-bytes})

          mat-a (create-mps-matrix device a-buffer a-desc)
          mat-b (create-mps-matrix device b-buffer b-desc)
          mat-c (create-mps-matrix device c-buffer c-desc)]

      ;; Execute multiplication
      (gpu-gemm! device queue mat-a mat-b mat-c)

      ;; Read back result
      (let [c-padded (memory/copy-floats-from-gpu c-buffer (* c-rows (/ c-row-bytes 4)))]
        (unflatten-floats c-padded c-rows c-cols c-row-bytes)))))

;; =============================================================================
;; Matrix-Vector Multiplication (GEMV)
;; =============================================================================

(defn create-matrix-vector-multiply
  "Create an MPSMatrixVectorMultiplication kernel.

   Computes: y = alpha * op(A) * x + beta * y
   where op(A) is A or A^T depending on transpose flag.

   For matrix A (rows x cols):
     - Non-transposed: x has 'cols' elements, y has 'rows' elements
     - Transposed: x has 'rows' elements, y has 'cols' elements

   Arguments:
     device - The Metal device
     rows   - Number of rows in the matrix A
     cols   - Number of columns in the matrix A
     opts   - Optional keyword arguments:
              :transpose - Transpose A before multiply (default false)
              :alpha     - Scalar multiplier for product (default 1.0)
              :beta      - Accumulation factor for y (default 0.0)

   Returns: MemorySegment pointing to MPSMatrixVectorMultiplication kernel

   Example:
     (create-matrix-vector-multiply device 100 50)
     (create-matrix-vector-multiply device 100 50 :transpose true :alpha 2.0)"
  [device rows cols & {:keys [transpose alpha beta]
                       :or {transpose false alpha 1.0 beta 0.0}}]
  (MPSMatrix/createMatrixVectorMultiplication
   device
   (boolean transpose)
   (long rows)
   (long cols)
   (double alpha)
   (double beta)))

(defn encode-matrix-vector-multiply!
  "Encode matrix-vector multiplication to a command buffer.

   Does not execute the multiplication - call commit! and wait-until-completed!
   on the command buffer after encoding.

   Arguments:
     kernel      - The MPSMatrixVectorMultiplication kernel
     cmd-buffer  - The MTLCommandBuffer to encode into
     matrix      - Input MPSMatrix (A)
     input-vec   - Input MPSVector (x)
     result-vec  - Result MPSVector (y)

   Returns: nil

   Example:
     (encode-matrix-vector-multiply! kernel cmd-buf matrix vec-x vec-y)"
  [kernel cmd-buffer matrix input-vec result-vec]
  (MPSMatrix/encodeMatrixVectorMultiplication
   kernel
   cmd-buffer
   matrix
   input-vec
   result-vec)
  nil)

(defn gpu-gemv!
  "Execute GPU matrix-vector multiply: y = alpha * A * x + beta * y

   Synchronous operation - waits for GPU completion before returning.

   For matrix A (rows x cols):
     - x must have 'cols' elements
     - y must have 'rows' elements

   Arguments:
     device  - The Metal device
     queue   - The command queue
     matrix  - Input MPSMatrix (A)
     input-vector - Input MPSVector (x)
     opts    - Optional keyword arguments:
               :result     - Result MPSVector (y), or nil to create new
               :alpha      - Product scalar (default 1.0)
               :beta       - Accumulation scalar (default 0.0)
               :transpose  - Transpose A (default false)

   Returns: Map with :vector (result vector) and :buffer (underlying MTLBuffer)

   Example:
     (gpu-gemv! device queue matrix vector :alpha 2.0)"
  [device queue matrix input-vector & {:keys [result alpha beta transpose]
                                       :or {alpha 1.0 beta 0.0 transpose false}}]
  (let [mat-rows (mps-rows matrix)
        mat-cols (mps-cols matrix)
        ;; Result size depends on transpose
        ;; For non-transpose: y = A * x where y is mat-rows, x is mat-cols
        ;; For transpose: y = A^T * x where y is mat-cols, x is mat-rows
        result-len (if transpose mat-cols mat-rows)
        ;; Create result vector if not provided
        {:keys [vector buffer] :as result-resources}
        (if result
          {:vector result :buffer (MPSMatrix/getMatrixBuffer result)}
          (create-vector-with-buffer device result-len))
        ;; Create kernel
        ;; For transpose mode, MPS expects the transposed dimensions
        ;; (i.e., swap rows and cols when transpose is true)
        kernel-rows (if transpose mat-cols mat-rows)
        kernel-cols (if transpose mat-rows mat-cols)
        kernel (create-matrix-vector-multiply
                device kernel-rows kernel-cols
                :transpose transpose
                :alpha alpha
                :beta beta)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-matrix-vector-multiply! kernel cmd-buf matrix input-vector vector)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    result-resources))

;; =============================================================================
;; SoftMax
;; =============================================================================

(defn create-softmax
  "Create an MPSMatrixSoftMax kernel for row-wise softmax.

   Computes softmax(x_i) = exp(x_i) / sum(exp(x_j)) for each row.

   Arguments:
     device - The Metal device

   Returns: MemorySegment pointing to MPSMatrixSoftMax kernel

   Example:
     (create-softmax device)"
  [device]
  (MPSMatrix/createSoftMax device))

(defn encode-softmax!
  "Encode softmax operation to a command buffer.

   Does not execute the operation - call commit! and wait-until-completed!
   on the command buffer after encoding.

   Arguments:
     kernel        - The MPSMatrixSoftMax kernel
     cmd-buffer    - The MTLCommandBuffer to encode into
     input-matrix  - Input MPSMatrix
     result-matrix - Result MPSMatrix

   Returns: nil

   Example:
     (encode-softmax! kernel cmd-buf input-mat result-mat)"
  [kernel cmd-buffer input-matrix result-matrix]
  (MPSMatrix/encodeSoftMax
   kernel
   cmd-buffer
   input-matrix
   result-matrix)
  nil)

(defn gpu-softmax!
  "Apply row-wise softmax on GPU.

   Computes softmax(x_i) = exp(x_i) / sum(exp(x_j)) for each row.
   Synchronous operation - waits for GPU completion before returning.

   Arguments:
     device       - The Metal device
     queue        - The command queue
     input-matrix - Input MPSMatrix

   Returns: Map with :matrix (result MPSMatrix) and :buffer (underlying MTLBuffer)

   Example:
     (let [result (gpu-softmax! device queue input-mat)]
       (memory/copy-floats-from-gpu (:buffer result) n))"
  [device queue input-matrix]
  (let [rows (mps-rows input-matrix)
        cols (mps-cols input-matrix)
        ;; Create result matrix
        {:keys [matrix buffer]} (create-matrix-with-buffer device rows cols)
        ;; Create kernel
        kernel (create-softmax device)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-softmax! kernel cmd-buf input-matrix matrix)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    {:matrix matrix :buffer buffer}))

;; =============================================================================
;; Find Top-K
;; =============================================================================

(defn create-find-top-k
  "Create an MPSMatrixFindTopK kernel.

   Finds the K largest elements in each row of the input matrix.

   Arguments:
     device - The Metal device
     k      - Number of top values to find per row

   Returns: MemorySegment pointing to MPSMatrixFindTopK kernel

   Example:
     (create-find-top-k device 5)"
  [device k]
  (MPSMatrix/createFindTopK device (long k)))

(defn encode-find-top-k!
  "Encode find top-K operation to a command buffer.

   Does not execute the operation - call commit! and wait-until-completed!
   on the command buffer after encoding.

   Arguments:
     kernel              - The MPSMatrixFindTopK kernel
     cmd-buffer          - The MTLCommandBuffer to encode into
     input-matrix        - Input MPSMatrix to search
     result-index-matrix - MPSMatrix to store indices (Int32 type)
     result-value-matrix - MPSMatrix to store values

   Returns: nil

   Example:
     (encode-find-top-k! kernel cmd-buf input-mat idx-mat val-mat)"
  [kernel cmd-buffer input-matrix result-index-matrix result-value-matrix]
  (MPSMatrix/encodeFindTopK
   kernel
   cmd-buffer
   input-matrix
   result-index-matrix
   result-value-matrix)
  nil)

(defn gpu-find-top-k!
  "Find top K elements per row on GPU.

   Returns the K largest elements and their indices for each row.
   Synchronous operation - waits for GPU completion before returning.

   Arguments:
     device       - The Metal device
     queue        - The command queue
     input-matrix - Input MPSMatrix to search
     k            - Number of top values to find per row

   Returns: Map with:
     :indices - {:matrix MPSMatrix :buffer MTLBuffer} for indices (Int32)
     :values  - {:matrix MPSMatrix :buffer MTLBuffer} for values (Float32)

   Example:
     (let [result (gpu-find-top-k! device queue input-mat 3)]
       {:top-indices (memory/copy-ints-from-gpu (get-in result [:indices :buffer]) (* rows k))
        :top-values (memory/copy-floats-from-gpu (get-in result [:values :buffer]) (* rows k))})"
  [device queue input-matrix k]
  (let [rows (mps-rows input-matrix)
        ;; Create result matrices - indices use Int32, values use Float32
        {:keys [matrix buffer] :as idx-resources}
        (create-matrix-with-buffer device rows k {:data-type int32})
        {:keys [matrix buffer] :as val-resources}
        (create-matrix-with-buffer device rows k {:data-type float32})
        ;; Create kernel
        kernel (create-find-top-k device k)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-find-top-k! kernel cmd-buf input-matrix
                        (:matrix idx-resources)
                        (:matrix val-resources))
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    {:indices idx-resources
     :values val-resources}))

;; =============================================================================
;; MPS Class Availability
;; =============================================================================

(defn mps-class-available?
  "Check if an MPS Objective-C class is available at runtime.

   This is useful for checking MPS decomposition class availability
   since they may not be present on all macOS versions.

   Arguments:
     class-name - Name of the Objective-C class to check (string)

   Returns: true if the class exists, false otherwise

   Example:
     (mps-class-available? \"MPSMatrixDecompositionLU\")
     (mps-class-available? \"MPSMatrixMultiplication\")"
  [^String class-name]
  (MPSMatrix/isClassAvailable class-name))

(defn mps-decompositions-available?
  "Check if MPS matrix decomposition classes are available.

   Returns true if MPSMatrixDecompositionLU (and related classes) exist.

   Returns: true if decompositions are available, false otherwise"
  []
  (mps-class-available? "MPSMatrixDecompositionLU"))

;; =============================================================================
;; Decomposition Status Constants
;; =============================================================================

(def decomposition-status-success
  "Decomposition completed successfully."
  MPSMatrix/MPSMatrixDecompositionStatusSuccess)

(def decomposition-status-singular
  "Matrix is singular (for LU decomposition)."
  MPSMatrix/MPSMatrixDecompositionStatusSingular)

(def decomposition-status-non-positive-definite
  "Matrix is not positive definite (for Cholesky decomposition)."
  MPSMatrix/MPSMatrixDecompositionStatusNonPositiveDefinite)

;; =============================================================================
;; LU Decomposition
;; =============================================================================

(defn create-lu-decomposition
  "Create an MPSMatrixDecompositionLU kernel for LU factorization.

   Performs LU decomposition with partial pivoting: PA = LU
   where:
     - P is a permutation matrix (stored as pivot indices)
     - L is lower triangular with unit diagonal
     - U is upper triangular

   Arguments:
     device  - The Metal device
     rows    - Number of rows in the matrix
     columns - Number of columns in the matrix

   Returns: MemorySegment pointing to MPSMatrixDecompositionLU kernel

   Example:
     (create-lu-decomposition device 100 100)"
  ^MemorySegment [device rows columns]
  (MPSMatrix/createLUDecomposition device (long rows) (long columns)))

(defn encode-lu-decomposition!
  "Encode LU decomposition to a command buffer.

   The decomposition computes: PA = LU where:
   - The result matrix stores L (below diagonal) and U (on and above diagonal)
   - pivot-indices stores the row permutation

   Arguments:
     kernel         - The MPSMatrixDecompositionLU kernel
     cmd-buffer     - The MTLCommandBuffer to encode into
     source-matrix  - Input MPSMatrix (A) to decompose
     result-matrix  - Output MPSMatrix for L and U
     pivot-indices  - MPSMatrix (row vector) for storing pivot indices (UInt32 type)
     status-buffer  - MTLBuffer to store decomposition status (Int32 type)

   Returns: nil

   Example:
     (encode-lu-decomposition! kernel cmd-buf src-mat result-mat pivots status)"
  [kernel cmd-buffer source-matrix result-matrix pivot-indices status-buffer]
  (MPSMatrix/encodeLUDecomposition
   kernel
   cmd-buffer
   source-matrix
   result-matrix
   pivot-indices
   status-buffer)
  nil)

(defn gpu-lu!
  "Perform GPU LU decomposition: PA = LU

   Synchronous operation - waits for GPU completion before returning.

   For matrix A (n x n):
     - Result contains L (below diagonal) and U (on and above diagonal)
     - Pivot indices store the row permutation

   Arguments:
     device        - The Metal device
     queue         - The command queue
     source-matrix - Input MPSMatrix (A) to decompose

   Returns: Map with:
     :lu      - {:matrix MPSMatrix :buffer MTLBuffer} containing L and U
     :pivots  - {:matrix MPSMatrix :buffer MTLBuffer} containing pivot indices (UInt32)
     :status  - MTLBuffer containing status code (0 = success, -1 = singular)

   Example:
     (let [{:keys [lu pivots status]} (gpu-lu! device queue matrix)]
       (when (zero? (first (memory/copy-ints-from-gpu status 1)))
         ;; Decomposition succeeded
         ...))"
  [device queue source-matrix]
  (let [rows (mps-rows source-matrix)
        cols (mps-cols source-matrix)
        n (min rows cols)
        ;; Create result matrix for LU
        {:keys [matrix buffer] :as lu-resources}
        (create-matrix-with-buffer device rows cols)
        ;; Create pivot indices matrix (1 x n row vector of UInt32)
        {:keys [matrix buffer] :as pivot-resources}
        (create-matrix-with-buffer device 1 n {:data-type uint32})
        ;; Create status buffer (single Int32)
        status-buffer (memory/create-shared-buffer device 4)
        ;; Create kernel
        kernel (create-lu-decomposition device rows cols)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-lu-decomposition! kernel cmd-buf source-matrix
                              (:matrix lu-resources)
                              (:matrix pivot-resources)
                              status-buffer)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    {:lu lu-resources
     :pivots pivot-resources
     :status status-buffer}))

;; =============================================================================
;; Cholesky Decomposition
;; =============================================================================

(defn create-cholesky-decomposition
  "Create an MPSMatrixDecompositionCholesky kernel for Cholesky factorization.

   Performs Cholesky decomposition:
     - A = L * L^T (if lower=true) where L is lower triangular
     - A = U^T * U (if lower=false) where U is upper triangular

   The input matrix must be symmetric positive definite.

   Arguments:
     device - The Metal device
     order  - The dimension N of the square matrix A (NxN)
     opts   - Optional keyword arguments:
              :lower - If true, compute L; if false, compute U (default true)

   Returns: MemorySegment pointing to MPSMatrixDecompositionCholesky kernel

   Example:
     (create-cholesky-decomposition device 100)
     (create-cholesky-decomposition device 100 :lower false)"
  [device order & {:keys [lower] :or {lower true}}]
  (MPSMatrix/createCholeskyDecomposition device (boolean lower) (long order)))

(defn encode-cholesky-decomposition!
  "Encode Cholesky decomposition to a command buffer.

   Arguments:
     kernel        - The MPSMatrixDecompositionCholesky kernel
     cmd-buffer    - The MTLCommandBuffer to encode into
     source-matrix - Input MPSMatrix (A, symmetric positive definite)
     result-matrix - Output MPSMatrix for L or U
     status-buffer - MTLBuffer to store decomposition status (Int32 type)

   Returns: nil

   Example:
     (encode-cholesky-decomposition! kernel cmd-buf src-mat result-mat status)"
  [kernel cmd-buffer source-matrix result-matrix status-buffer]
  (MPSMatrix/encodeCholeskyDecomposition
   kernel
   cmd-buffer
   source-matrix
   result-matrix
   status-buffer)
  nil)

(defn gpu-cholesky!
  "Perform GPU Cholesky decomposition: A = L * L^T or A = U^T * U

   Synchronous operation - waits for GPU completion before returning.

   The input matrix must be symmetric positive definite.

   Arguments:
     device        - The Metal device
     queue         - The command queue
     source-matrix - Input MPSMatrix (A, symmetric positive definite)
     opts          - Optional keyword arguments:
                     :lower - If true, compute L; if false, compute U (default true)

   Returns: Map with:
     :factor - {:matrix MPSMatrix :buffer MTLBuffer} containing L or U
     :status - MTLBuffer containing status code (0 = success, -1 = not positive definite)

   Example:
     (let [{:keys [factor status]} (gpu-cholesky! device queue matrix)]
       (when (zero? (first (memory/copy-ints-from-gpu status 1)))
         ;; Decomposition succeeded
         ...))"
  [device queue source-matrix & {:keys [lower] :or {lower true}}]
  (let [n (mps-rows source-matrix)
        ;; Create result matrix for factor
        {:keys [matrix buffer] :as factor-resources}
        (create-matrix-with-buffer device n n)
        ;; Create status buffer (single Int32)
        status-buffer (memory/create-shared-buffer device 4)
        ;; Create kernel
        kernel (create-cholesky-decomposition device n :lower lower)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-cholesky-decomposition! kernel cmd-buf source-matrix
                                    (:matrix factor-resources)
                                    status-buffer)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    {:factor factor-resources
     :status status-buffer}))

;; =============================================================================
;; Triangular Solve
;; =============================================================================

(defn create-solve-triangular
  "Create an MPSMatrixSolveTriangular kernel for solving triangular systems.

   Solves either AX = alpha*B or XA = alpha*B where A is triangular.

   Arguments:
     device    - The Metal device
     order     - The dimension N of the square matrix A (NxN)
     nrhs      - Number of right-hand sides (columns in B and X)
     opts      - Optional keyword arguments:
                 :right     - If true, solve XA=B; if false, solve AX=B (default false)
                 :upper     - If true, A is upper triangular (default false)
                 :transpose - If true, use A^T (default false)
                 :unit      - If true, A has unit diagonal (default false)
                 :alpha     - Scalar multiplier for B (default 1.0)

   Returns: MemorySegment pointing to MPSMatrixSolveTriangular kernel

   Example:
     (create-solve-triangular device 100 1)
     (create-solve-triangular device 100 5 :upper true :alpha 2.0)"
  [device order nrhs & {:keys [right upper transpose unit alpha]
                        :or {right false upper false transpose false unit false alpha 1.0}}]
  (MPSMatrix/createSolveTriangular
   device
   (boolean right)
   (boolean upper)
   (boolean transpose)
   (boolean unit)
   (long order)
   (long nrhs)
   (double alpha)))

(defn encode-solve-triangular!
  "Encode triangular solve to a command buffer.

   Arguments:
     kernel          - The MPSMatrixSolveTriangular kernel
     cmd-buffer      - The MTLCommandBuffer to encode into
     source-matrix   - Triangular MPSMatrix (A)
     rhs-matrix      - Right-hand side MPSMatrix (B)
     solution-matrix - Output MPSMatrix (X)

   Returns: nil

   Example:
     (encode-solve-triangular! kernel cmd-buf tri-mat rhs-mat sol-mat)"
  [kernel cmd-buffer source-matrix rhs-matrix solution-matrix]
  (MPSMatrix/encodeSolveTriangular
   kernel
   cmd-buffer
   source-matrix
   rhs-matrix
   solution-matrix)
  nil)

(defn gpu-solve-triangular!
  "Solve triangular system on GPU: AX = B or XA = B

   Synchronous operation - waits for GPU completion before returning.

   Arguments:
     device        - The Metal device
     queue         - The command queue
     source-matrix - Triangular MPSMatrix (A)
     rhs-matrix    - Right-hand side MPSMatrix (B)
     opts          - Optional keyword arguments:
                     :right     - If true, solve XA=B; if false, solve AX=B (default false)
                     :upper     - If true, A is upper triangular (default false)
                     :transpose - If true, use A^T (default false)
                     :unit      - If true, A has unit diagonal (default false)
                     :alpha     - Scalar multiplier for B (default 1.0)

   Returns: Map with :matrix (result MPSMatrix) and :buffer (underlying MTLBuffer)

   Example:
     (gpu-solve-triangular! device queue lower-tri-mat rhs-mat)"
  [device queue source-matrix rhs-matrix & {:keys [right upper transpose unit alpha]
                                            :or {right false upper false transpose false
                                                 unit false alpha 1.0}}]
  (let [n (mps-rows source-matrix)
        nrhs (mps-cols rhs-matrix)
        ;; Result has same dimensions as B
        sol-rows (mps-rows rhs-matrix)
        sol-cols (mps-cols rhs-matrix)
        ;; Create result matrix
        {:keys [matrix buffer] :as sol-resources}
        (create-matrix-with-buffer device sol-rows sol-cols)
        ;; Create kernel
        kernel (create-solve-triangular device n nrhs
                                        :right right
                                        :upper upper
                                        :transpose transpose
                                        :unit unit
                                        :alpha alpha)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-solve-triangular! kernel cmd-buf source-matrix rhs-matrix matrix)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    sol-resources))

;; =============================================================================
;; LU Solve
;; =============================================================================

(defn create-solve-lu
  "Create an MPSMatrixSolveLU kernel for solving systems using LU factorization.

   Solves AX = B (or A^T X = B if transpose=true) using precomputed LU factors.

   Arguments:
     device    - The Metal device
     order     - The dimension N of the square matrix A (NxN)
     nrhs      - Number of right-hand sides (columns in B and X)
     opts      - Optional keyword arguments:
                 :transpose - If true, solve A^T X = B (default false)

   Returns: MemorySegment pointing to MPSMatrixSolveLU kernel

   Example:
     (create-solve-lu device 100 1)
     (create-solve-lu device 100 5 :transpose true)"
  [device order nrhs & {:keys [transpose] :or {transpose false}}]
  (MPSMatrix/createSolveLU
   device
   (boolean transpose)
   (long order)
   (long nrhs)))

(defn encode-solve-lu!
  "Encode LU solve to a command buffer.

   Arguments:
     kernel          - The MPSMatrixSolveLU kernel
     cmd-buffer      - The MTLCommandBuffer to encode into
     lu-factor       - MPSMatrix containing LU factors (from LU decomposition)
     rhs-matrix      - Right-hand side MPSMatrix (B)
     pivot-indices   - MPSMatrix containing pivot indices (from LU decomposition)
     solution-matrix - Output MPSMatrix (X)

   Returns: nil

   Example:
     (encode-solve-lu! kernel cmd-buf lu-mat rhs-mat pivots sol-mat)"
  [kernel cmd-buffer lu-factor rhs-matrix pivot-indices solution-matrix]
  (MPSMatrix/encodeSolveLU
   kernel
   cmd-buffer
   lu-factor
   rhs-matrix
   pivot-indices
   solution-matrix)
  nil)

(defn gpu-solve-lu!
  "Solve linear system using LU factorization on GPU: AX = B

   Synchronous operation - waits for GPU completion before returning.
   Uses precomputed LU factors and pivot indices from gpu-lu!

   Arguments:
     device        - The Metal device
     queue         - The command queue
     lu-factor     - MPSMatrix containing LU factors (from gpu-lu!)
     pivot-indices - MPSMatrix containing pivot indices (from gpu-lu!)
     rhs-matrix    - Right-hand side MPSMatrix (B)
     opts          - Optional keyword arguments:
                     :transpose - If true, solve A^T X = B (default false)

   Returns: Map with :matrix (result MPSMatrix) and :buffer (underlying MTLBuffer)

   Example:
     (let [{:keys [lu pivots]} (gpu-lu! device queue A)]
       (gpu-solve-lu! device queue (:matrix lu) (:matrix pivots) B))"
  [device queue lu-factor pivot-indices rhs-matrix & {:keys [transpose] :or {transpose false}}]
  (let [n (mps-rows lu-factor)
        nrhs (mps-cols rhs-matrix)
        ;; Create result matrix
        {:keys [matrix buffer] :as sol-resources}
        (create-matrix-with-buffer device n nrhs)
        ;; Create kernel
        kernel (create-solve-lu device n nrhs :transpose transpose)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-solve-lu! kernel cmd-buf lu-factor rhs-matrix pivot-indices matrix)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    sol-resources))

;; =============================================================================
;; Cholesky Solve
;; =============================================================================

(defn create-solve-cholesky
  "Create an MPSMatrixSolveCholesky kernel for solving systems using Cholesky factorization.

   Solves AX = B using precomputed Cholesky factor (L or U).

   Arguments:
     device - The Metal device
     order  - The dimension N of the square matrix A (NxN)
     nrhs   - Number of right-hand sides (columns in B and X)
     opts   - Optional keyword arguments:
              :upper - If true, factor is U (A = U^T * U);
                       if false, factor is L (A = L * L^T) (default false)

   Returns: MemorySegment pointing to MPSMatrixSolveCholesky kernel

   Example:
     (create-solve-cholesky device 100 1)
     (create-solve-cholesky device 100 5 :upper true)"
  [device order nrhs & {:keys [upper] :or {upper false}}]
  (MPSMatrix/createSolveCholesky
   device
   (boolean upper)
   (long order)
   (long nrhs)))

(defn encode-solve-cholesky!
  "Encode Cholesky solve to a command buffer.

   Arguments:
     kernel          - The MPSMatrixSolveCholesky kernel
     cmd-buffer      - The MTLCommandBuffer to encode into
     chol-factor     - MPSMatrix containing Cholesky factor L or U
     rhs-matrix      - Right-hand side MPSMatrix (B)
     solution-matrix - Output MPSMatrix (X)

   Returns: nil

   Example:
     (encode-solve-cholesky! kernel cmd-buf chol-mat rhs-mat sol-mat)"
  [kernel cmd-buffer chol-factor rhs-matrix solution-matrix]
  (MPSMatrix/encodeSolveCholesky
   kernel
   cmd-buffer
   chol-factor
   rhs-matrix
   solution-matrix)
  nil)

(defn gpu-solve-cholesky!
  "Solve linear system using Cholesky factorization on GPU: AX = B

   Synchronous operation - waits for GPU completion before returning.
   Uses precomputed Cholesky factor from gpu-cholesky!

   Arguments:
     device      - The Metal device
     queue       - The command queue
     chol-factor - MPSMatrix containing Cholesky factor (from gpu-cholesky!)
     rhs-matrix  - Right-hand side MPSMatrix (B)
     opts        - Optional keyword arguments:
                   :upper - If true, factor is U; if false, factor is L (default false)

   Returns: Map with :matrix (result MPSMatrix) and :buffer (underlying MTLBuffer)

   Example:
     (let [{:keys [factor]} (gpu-cholesky! device queue A)]
       (gpu-solve-cholesky! device queue (:matrix factor) B))"
  [device queue chol-factor rhs-matrix & {:keys [upper] :or {upper false}}]
  (let [n (mps-rows chol-factor)
        nrhs (mps-cols rhs-matrix)
        ;; Create result matrix
        {:keys [matrix buffer] :as sol-resources}
        (create-matrix-with-buffer device n nrhs)
        ;; Create kernel
        kernel (create-solve-cholesky device n nrhs :upper upper)
        ;; Create and execute command buffer
        cmd-buf (MetalDevice/createCommandBuffer queue)]
    (encode-solve-cholesky! kernel cmd-buf chol-factor rhs-matrix matrix)
    (MetalDevice/commitCommandBuffer cmd-buf)
    (MetalDevice/waitUntilCompleted cmd-buf)
    sol-resources))
