(ns metalmatrix.metal.shaders
  "Custom Metal shader loading and execution.

   Provides Clojure-friendly wrappers for loading compiled Metal shader libraries
   and creating compute pipelines for custom kernel execution.

   Key Features:
   - Load compiled .metallib files at runtime
   - Retrieve kernel functions by name
   - Create compute pipelines for GPU execution
   - Automatic caching of libraries and pipelines
   - Thread-safe lazy initialization

   Usage:
     ;; Get a cached pipeline for a kernel
     (let [device (MetalDevice/getDefaultDevice)
           pipeline (get-pipeline device \"matrix_add\")]
       ;; Use pipeline in compute command encoder...)

   Kernel Names (from matrix_ops.metallib):
     Float32 kernels: matrix_add, matrix_sub, matrix_mul_elementwise,
                      matrix_div, matrix_scale, matrix_add_scalar,
                      matrix_negate, matrix_abs, matrix_sqrt, matrix_exp,
                      matrix_log, matrix_pow, matrix_clamp
     Float16 kernels: *_half variants of the above"
  (:require [clojure.java.io :as io])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment ValueLayout]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Constants
;; =============================================================================

(def ^:private shader-lib-resource "metal/matrix_ops.metallib")

;; =============================================================================
;; Kernel Names
;; =============================================================================

(def float32-kernels
  "Set of all float32 (single precision) kernel names."
  #{"matrix_add"
    "matrix_sub"
    "matrix_mul_elementwise"
    "matrix_div"
    "matrix_scale"
    "matrix_add_scalar"
    "matrix_negate"
    "matrix_abs"
    "matrix_sqrt"
    "matrix_exp"
    "matrix_log"
    "matrix_pow"
    "matrix_clamp"})

(def float16-kernels
  "Set of all float16 (half precision) kernel names."
  #{"matrix_add_half"
    "matrix_sub_half"
    "matrix_mul_elementwise_half"
    "matrix_div_half"
    "matrix_scale_half"
    "matrix_add_scalar_half"
    "matrix_negate_half"
    "matrix_abs_half"
    "matrix_sqrt_half"
    "matrix_exp_half"
    "matrix_log_half"
    "matrix_pow_half"
    "matrix_clamp_half"})

(def all-kernel-names
  "Set of all available kernel names in matrix_ops.metallib."
  (into float32-kernels float16-kernels))

;; =============================================================================
;; Cache State
;; =============================================================================

;; Cached loaded Metal library. Atom holding the MemorySegment.
(defonce ^:private loaded-library (atom nil))

;; Cached compute pipelines. Atom holding map of kernel-name -> pipeline.
(defonce ^:private pipelines (atom {}))

;; =============================================================================
;; Library Loading
;; =============================================================================

(defn- get-shader-lib-path
  "Get the absolute file path to the compiled shader library.
   Looks for the library in classpath resources.

   Returns: Absolute path string to the .metallib file

   Throws: ExceptionInfo if resource not found"
  []
  (if-let [resource (io/resource shader-lib-resource)]
    (.getPath resource)
    (throw (ex-info "Metal shader library not found on classpath"
                    {:resource shader-lib-resource
                     :hint "Run scripts/compile-metal.sh to compile shaders"}))))

(defn load-shader-library
  "Load the compiled Metal shader library.

   Returns the library MemorySegment, caching for reuse.
   Thread-safe: multiple callers will get the same cached library.

   Arguments:
     device - The Metal device (MemorySegment)

   Returns: MemorySegment pointing to the MTLLibrary

   Throws: ExceptionInfo if library cannot be loaded"
  ^MemorySegment [device]
  (or @loaded-library
      (let [path (get-shader-lib-path)
            lib (MetalDevice/loadLibraryFromFile device path)]
        (if (and lib (not (.equals lib MemorySegment/NULL)))
          (do
            (reset! loaded-library lib)
            lib)
          (throw (ex-info "Failed to load Metal shader library"
                          {:path path}))))))

(defn reset-library-cache!
  "Clear the cached library. Useful for development/testing.
   Next call to load-shader-library will reload from disk."
  []
  (reset! loaded-library nil)
  (reset! pipelines {}))

;; =============================================================================
;; Function Retrieval
;; =============================================================================

(defn get-kernel
  "Get a compute function from the shader library by name.

   Arguments:
     library     - The MTLLibrary (MemorySegment)
     kernel-name - Name of the kernel function (String)

   Returns: MemorySegment pointing to the MTLFunction

   Throws: ExceptionInfo if function not found"
  ^MemorySegment [library kernel-name]
  (let [func (MetalDevice/getFunction library kernel-name)]
    (if (and func (not (.equals func MemorySegment/NULL)))
      func
      (throw (ex-info "Kernel function not found in library"
                      {:kernel-name kernel-name
                       :available-kernels all-kernel-names})))))

;; =============================================================================
;; Pipeline Creation
;; =============================================================================

(defn create-pipeline
  "Create a compute pipeline for a kernel function.

   The pipeline encapsulates the compiled kernel and is required
   for dispatching compute commands.

   Arguments:
     device   - The Metal device (MemorySegment)
     function - The MTLFunction (MemorySegment from get-kernel)

   Returns: MemorySegment pointing to the MTLComputePipelineState

   Throws: ExceptionInfo if pipeline creation fails"
  ^MemorySegment [device function]
  (let [pipeline (MetalDevice/createComputePipeline device function)]
    (if (and pipeline (not (.equals pipeline MemorySegment/NULL)))
      pipeline
      (throw (ex-info "Failed to create compute pipeline" {})))))

(defn get-pipeline
  "Get or create a compute pipeline for the named kernel.

   Caches pipelines for reuse - the same pipeline object will be
   returned for repeated calls with the same kernel name.

   Arguments:
     device      - The Metal device (MemorySegment)
     kernel-name - Name of the kernel function (String)

   Returns: MemorySegment pointing to the MTLComputePipelineState

   Example:
     (let [pipeline (get-pipeline device \"matrix_add\")]
       ;; Use pipeline with compute encoder...)"
  ^MemorySegment [device kernel-name]
  (or (get @pipelines kernel-name)
      (let [lib (load-shader-library device)
            func (get-kernel lib kernel-name)
            pipeline (create-pipeline device func)]
        (swap! pipelines assoc kernel-name pipeline)
        pipeline)))

;; =============================================================================
;; Pipeline Properties
;; =============================================================================

(defn max-threads-per-threadgroup
  "Get the maximum total threads per threadgroup for a pipeline.

   This is a hardware-dependent limit that affects how compute
   threads can be organized.

   Arguments:
     pipeline - The MTLComputePipelineState (MemorySegment)

   Returns: Maximum threads as long"
  ^long [pipeline]
  (MetalDevice/getMaxTotalThreadsPerThreadgroup pipeline))

(defn thread-execution-width
  "Get the SIMD width for a pipeline (typically 32 on Apple Silicon).

   This is the number of threads that execute in lockstep and is
   useful for optimizing threadgroup sizes.

   Arguments:
     pipeline - The MTLComputePipelineState (MemorySegment)

   Returns: Thread execution width as long"
  ^long [pipeline]
  (MetalDevice/getThreadExecutionWidth pipeline))

;; =============================================================================
;; Compute Dispatch Helpers
;; =============================================================================

(defn create-compute-encoder
  "Create a compute command encoder from a command buffer.

   Arguments:
     cmd-buffer - The MTLCommandBuffer (MemorySegment)

   Returns: MemorySegment pointing to the MTLComputeCommandEncoder"
  ^MemorySegment [cmd-buffer]
  (MetalDevice/createComputeCommandEncoder cmd-buffer))

(defn set-pipeline!
  "Set the compute pipeline state on an encoder.

   Arguments:
     encoder  - The MTLComputeCommandEncoder (MemorySegment)
     pipeline - The MTLComputePipelineState (MemorySegment)"
  [encoder pipeline]
  (MetalDevice/setComputePipelineState encoder pipeline))

(defn set-buffer!
  "Bind a buffer to a compute shader buffer index.

   The index should match the buffer(N) annotation in the Metal shader.

   Arguments:
     encoder - The MTLComputeCommandEncoder (MemorySegment)
     buffer  - The MTLBuffer (MemorySegment)
     offset  - Byte offset into the buffer (long)
     index   - Buffer index (long, matches shader binding)"
  [encoder buffer offset index]
  (MetalDevice/setBuffer encoder buffer (long offset) (long index)))

(defn dispatch-1d!
  "Dispatch a 1D compute grid with automatic threadgroup sizing.

   Uses the pipeline's execution width to determine optimal threadgroup size.
   Suitable for element-wise operations on 1D data.

   Arguments:
     encoder       - The MTLComputeCommandEncoder (MemorySegment)
     pipeline      - The MTLComputePipelineState (MemorySegment)
     element-count - Number of elements to process (long)"
  [encoder pipeline element-count]
  (MetalDevice/dispatch1D encoder pipeline (long element-count)))

(defn dispatch-threads!
  "Dispatch a compute grid with explicit grid and threadgroup sizes.

   For more control over compute dispatch. Use when you need 2D/3D grids
   or specific threadgroup configurations.

   Arguments:
     encoder         - The MTLComputeCommandEncoder (MemorySegment)
     grid-size       - Vector of [width height depth] for grid
     threadgroup-size - Vector of [width height depth] for threadgroup"
  [encoder [grid-x grid-y grid-z] [tg-x tg-y tg-z]]
  (MetalDevice/dispatchThreads encoder
                               (long grid-x) (long grid-y) (long grid-z)
                               (long tg-x) (long tg-y) (long tg-z)))

(defn end-encoding!
  "End encoding on a compute command encoder.

   Must be called when done encoding compute commands, before committing
   the command buffer.

   Arguments:
     encoder - The MTLComputeCommandEncoder (MemorySegment)"
  [encoder]
  (MetalDevice/endEncoding encoder))

;; =============================================================================
;; Thread Group Sizing
;; =============================================================================

(defn optimal-thread-groups
  "Calculate optimal thread group configuration for n elements.

   Returns a map with:
     :threads-per-group  - Number of threads per threadgroup (aligned to execution width)
     :thread-groups-per-grid - Number of threadgroups needed

   Arguments:
     pipeline - The MTLComputePipelineState (MemorySegment)
     n        - Number of elements to process

   Note: Metal's dispatch1D already handles this internally, but this function
   is useful for understanding the configuration or custom dispatch scenarios."
  [pipeline n]
  (let [max-threads (max-threads-per-threadgroup pipeline)
        exec-width (thread-execution-width pipeline)
        ;; Align to execution width for best efficiency, but cap at max-threads
        threads-per-group (min n max-threads)
        ;; Round up to nearest exec-width for optimal SIMD utilization
        aligned-threads (if (<= threads-per-group exec-width)
                          threads-per-group
                          (* exec-width (long (Math/ceil (/ threads-per-group (double exec-width))))))
        ;; Recalculate to ensure we don't exceed max-threads
        threads-per-group' (min aligned-threads max-threads)
        thread-groups (long (Math/ceil (/ n (double threads-per-group'))))]
    {:threads-per-group threads-per-group'
     :thread-groups-per-grid thread-groups}))

;; =============================================================================
;; High-Level Kernel Dispatch
;; =============================================================================

(defn run-kernel!
  "Execute a kernel on GPU buffers.

   Handles the full dispatch flow:
   1. Get/create compute pipeline for the kernel
   2. Create command buffer and encoder
   3. Set pipeline and buffers
   4. Dispatch with optimal thread sizing
   5. End encoding, commit, and wait for completion

   Arguments:
     kernel-name - Kernel function name (String, one of all-kernel-names)
     device      - Metal device (MemorySegment)
     queue       - Command queue (MemorySegment)
     buffers     - Vector of buffer MemorySegments (order matches shader binding indices)
     n           - Number of elements to process

   Returns: true on success

   Throws: ExceptionInfo on failure (kernel not found, dispatch error, etc.)"
  [kernel-name device queue buffers n]
  (let [pipeline (get-pipeline device kernel-name)
        cmd-buffer (MetalDevice/createCommandBuffer queue)
        encoder (create-compute-encoder cmd-buffer)]
    ;; Set pipeline state
    (set-pipeline! encoder pipeline)
    ;; Bind buffers in order (index 0, 1, 2, ...)
    (doseq [[idx buffer] (map-indexed vector buffers)]
      (set-buffer! encoder buffer 0 idx))
    ;; Dispatch compute threads
    (dispatch-1d! encoder pipeline n)
    ;; End encoding and execute
    (end-encoding! encoder)
    (MetalDevice/commitCommandBuffer cmd-buffer)
    (MetalDevice/waitUntilCompleted cmd-buffer)
    ;; Verify completion
    (let [status (MetalDevice/getCommandBufferStatus cmd-buffer)]
      (when-not (= status MetalDevice/MTLCommandBufferStatusCompleted)
        (throw (ex-info "Kernel execution failed"
                        {:kernel kernel-name
                         :status status
                         :expected MetalDevice/MTLCommandBufferStatusCompleted}))))
    true))

;; =============================================================================
;; Scalar Buffer Helpers
;; =============================================================================

(defn- create-scalar-buffer
  "Create a small buffer containing a single float value.
   Used for kernels that take scalar parameters (e.g., matrix_scale)."
  ^MemorySegment [device value]
  (let [buffer (MetalDevice/createSharedBuffer device 4)  ; 4 bytes for a float
        contents (MetalDevice/getBufferContents buffer)
        reinterpreted (.reinterpret contents 4)]
    (.set reinterpreted ValueLayout/JAVA_FLOAT 0 (float value))
    buffer))

;; =============================================================================
;; Convenience Functions for Common Operations
;; =============================================================================

(defn gpu-add!
  "Element-wise addition: C = A + B

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Input buffer B (MemorySegment)
     c      - Output buffer C (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b c n]
  (run-kernel! "matrix_add" device queue [a b c] n))

(defn gpu-sub!
  "Element-wise subtraction: C = A - B

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Input buffer B (MemorySegment)
     c      - Output buffer C (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b c n]
  (run-kernel! "matrix_sub" device queue [a b c] n))

(defn gpu-mul!
  "Element-wise multiplication (Hadamard product): C = A * B

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Input buffer B (MemorySegment)
     c      - Output buffer C (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b c n]
  (run-kernel! "matrix_mul_elementwise" device queue [a b c] n))

(defn gpu-div!
  "Element-wise division: C = A / B

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Input buffer B (MemorySegment)
     c      - Output buffer C (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b c n]
  (run-kernel! "matrix_div" device queue [a b c] n))

(defn gpu-scale!
  "Scalar multiplication: B = alpha * A

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     alpha  - Scalar multiplier (number, will be converted to float)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b alpha n]
  (let [scalar-buffer (create-scalar-buffer device (float alpha))]
    (run-kernel! "matrix_scale" device queue [a b scalar-buffer] n)))

(defn gpu-add-scalar!
  "Add scalar to all elements: B = A + alpha

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     alpha  - Scalar to add (number, will be converted to float)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b alpha n]
  (let [scalar-buffer (create-scalar-buffer device (float alpha))]
    (run-kernel! "matrix_add_scalar" device queue [a b scalar-buffer] n)))

(defn gpu-negate!
  "Negate: B = -A

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b n]
  (run-kernel! "matrix_negate" device queue [a b] n))

(defn gpu-abs!
  "Absolute value: B = |A|

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b n]
  (run-kernel! "matrix_abs" device queue [a b] n))

(defn gpu-sqrt!
  "Square root: B = sqrt(A)

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b n]
  (run-kernel! "matrix_sqrt" device queue [a b] n))

(defn gpu-exp!
  "Exponential: B = exp(A)

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b n]
  (run-kernel! "matrix_exp" device queue [a b] n))

(defn gpu-log!
  "Natural log: B = ln(A)

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Input buffer A (MemorySegment)
     b      - Output buffer B (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b n]
  (run-kernel! "matrix_log" device queue [a b] n))

(defn gpu-pow!
  "Element-wise power: C = A^B

   Arguments:
     device - Metal device (MemorySegment)
     queue  - Command queue (MemorySegment)
     a      - Base buffer A (MemorySegment)
     b      - Exponent buffer B (MemorySegment)
     c      - Output buffer C (MemorySegment)
     n      - Number of elements to process

   Returns: true on success"
  [device queue a b c n]
  (run-kernel! "matrix_pow" device queue [a b c] n))

(defn gpu-clamp!
  "Clamp values: B = clamp(A, min, max)

   Arguments:
     device  - Metal device (MemorySegment)
     queue   - Command queue (MemorySegment)
     a       - Input buffer A (MemorySegment)
     b       - Output buffer B (MemorySegment)
     min-val - Minimum value (number, will be converted to float)
     max-val - Maximum value (number, will be converted to float)
     n       - Number of elements to process

   Returns: true on success"
  [device queue a b min-val max-val n]
  (let [min-buffer (create-scalar-buffer device (float min-val))
        max-buffer (create-scalar-buffer device (float max-val))]
    (run-kernel! "matrix_clamp" device queue [a b min-buffer max-buffer] n)))
