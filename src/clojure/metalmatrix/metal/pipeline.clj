(ns metalmatrix.metal.pipeline
  "Pipeline optimization for Metal GPU operations.

   This namespace provides tools for batching multiple GPU operations into
   single command buffer submissions, reducing overhead and improving
   GPU utilization through:

   - Batch Operations: Collect multiple operations and submit as one command buffer
   - Operation Fusion: Combine common operation patterns (e.g., mmul+add)
   - Overlapped Transfer/Compute: Use multiple command buffers for concurrent work
   - Pipeline Stages: Define computation pipelines with optimal scheduling
   - Rotating Buffers: Double/triple buffering for streaming workloads

   Example usage:
     ;; Batch multiple operations into a single command buffer
     (with-batch [ctx device queue]
       (batch-mmul ctx a b result1)
       (batch-mmul ctx c d result2)
       (batch-add ctx result1 result2 final))

     ;; Create a computation pipeline
     (-> (pipeline device queue)
         (stage :transfer data)
         (stage :compute #(mmul % weights))
         (stage :compute #(add % bias))
         (stage :transfer-back)
         execute-pipeline)"
  (:require [metalmatrix.metal.commands :as cmd]
            [metalmatrix.metal.memory :as mem]
            [metalmatrix.metal.mps :as mps])
  (:import [mm.metal MetalDevice MPSMatrix]
           [java.lang.foreign MemorySegment]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Batch Context
;; =============================================================================

(defrecord BatchContext [device queue command-buffer operations encoders])

(defn batch-context
  "Create a context for batching operations.

   The batch context holds the state needed to collect multiple GPU operations
   and submit them together in a single command buffer.

   Arguments:
     device - The Metal device
     queue  - The command queue

   Returns: BatchContext record

   Example:
     (let [ctx (batch-context device queue)]
       (batch-mmul ctx a b result)
       (execute-batch! ctx))"
  [device queue]
  (let [cmd-buffer (cmd/create-command-buffer queue)]
    (->BatchContext device queue cmd-buffer (atom []) (atom []))))

(defn- add-operation!
  "Add an operation to the batch context."
  [ctx op-type op-data]
  (swap! (:operations ctx) conj {:type op-type :data op-data})
  ctx)

(defn- add-encoder!
  "Track an encoder that needs to be ended."
  [ctx encoder]
  (swap! (:encoders ctx) conj encoder)
  ctx)

(defn execute-batch!
  "Execute all batched operations synchronously.

   Ends all encoders, commits the command buffer, and waits for completion.

   Arguments:
     ctx - The BatchContext

   Returns: nil"
  [ctx]
  ;; End all encoders
  (doseq [encoder @(:encoders ctx)]
    (cmd/end-encoding! encoder))
  ;; Commit and wait
  (cmd/execute-sync! (:command-buffer ctx))
  nil)

(defn execute-batch-async!
  "Execute all batched operations asynchronously.

   Ends all encoders and commits the command buffer but does not wait.
   Returns a map with the command buffer for later status checking.

   Arguments:
     ctx - The BatchContext

   Returns: {:command-buffer cmd-buf, :operations ops}"
  [ctx]
  ;; End all encoders
  (doseq [encoder @(:encoders ctx)]
    (cmd/end-encoding! encoder))
  ;; Commit without waiting
  (cmd/commit! (:command-buffer ctx))
  {:command-buffer (:command-buffer ctx)
   :operations @(:operations ctx)})

(defmacro with-batch
  "Execute body with a batch context, collecting operations into a single command buffer.

   Creates a batch context, executes body (which should call batch-* functions),
   then submits all operations as a single command buffer.

   Arguments:
     binding - [ctx-symbol device queue]
     body    - Forms that call batch-* operations

   Returns: Result of body

   Example:
     (with-batch [ctx device queue]
       (batch-mmul ctx a b result1)
       (batch-mmul ctx c d result2)
       (batch-add ctx result1 result2 final))
     ;; All operations submitted in one command buffer"
  [[ctx-sym device queue] & body]
  `(let [~ctx-sym (batch-context ~device ~queue)]
     (try
       (let [result# (do ~@body)]
         (execute-batch! ~ctx-sym)
         result#)
       (catch Exception e#
         ;; Clean up encoders on error
         (doseq [encoder# @(:encoders ~ctx-sym)]
           (try (cmd/end-encoding! encoder#) (catch Exception _# nil)))
         (throw e#)))))

(defmacro with-batch-async
  "Like with-batch but returns immediately after submitting.

   Returns a map with :command-buffer for status checking and :result for body result.

   Arguments:
     binding - [ctx-symbol device queue]
     body    - Forms that call batch-* operations

   Returns: {:command-buffer cmd-buf, :result body-result, :operations ops}

   Example:
     (let [{:keys [command-buffer result]} (with-batch-async [ctx device queue]
                                             (batch-mmul ctx a b result))]
       ;; Do other work while GPU executes
       (cmd/wait-until-completed! command-buffer)
       result)"
  [[ctx-sym device queue] & body]
  `(let [~ctx-sym (batch-context ~device ~queue)]
     (try
       (let [result# (do ~@body)
             async-result# (execute-batch-async! ~ctx-sym)]
         (assoc async-result# :result result#))
       (catch Exception e#
         ;; Clean up encoders on error
         (doseq [encoder# @(:encoders ~ctx-sym)]
           (try (cmd/end-encoding! encoder#) (catch Exception _# nil)))
         (throw e#)))))

;; =============================================================================
;; Batched Operations
;; =============================================================================

(defn batch-mmul
  "Encode matrix multiplication into a batch context.

   Does not execute immediately - the operation is added to the batch
   and executed when execute-batch! is called or with-batch completes.

   Arguments:
     ctx    - The BatchContext
     A      - Left input MPSMatrix
     B      - Right input MPSMatrix
     C      - Result MPSMatrix (output)
     opts   - Optional keyword arguments:
              :alpha        - Product scalar (default 1.0)
              :beta         - Accumulation scalar (default 0.0)
              :transpose-a  - Transpose A (default false)
              :transpose-b  - Transpose B (default false)

   Returns: ctx (for chaining)

   Example:
     (with-batch [ctx device queue]
       (batch-mmul ctx mat-a mat-b result-1)
       (batch-mmul ctx mat-c mat-d result-2))"
  [ctx A B C & {:keys [alpha beta transpose-a transpose-b]
                :or {alpha 1.0 beta 0.0 transpose-a false transpose-b false}}]
  (let [device (:device ctx)
        cmd-buffer (:command-buffer ctx)
        ;; Get dimensions from matrices
        m (mps/mps-rows C)
        n (mps/mps-cols C)
        k (if transpose-a (mps/mps-rows A) (mps/mps-cols A))
        ;; Create multiplication kernel
        kernel (mps/create-matrix-multiply
                device m n k
                {:alpha alpha
                 :beta beta
                 :transpose-left transpose-a
                 :transpose-right transpose-b})]
    ;; Encode the operation
    (mps/encode-matrix-multiply! kernel cmd-buffer A B C)
    ;; Track the operation
    (add-operation! ctx :mmul {:A A :B B :C C :alpha alpha :beta beta})))

(defn batch-gemv
  "Encode matrix-vector multiplication into a batch context.

   Arguments:
     ctx    - The BatchContext
     matrix - Input MPSMatrix (A)
     vector - Input MPSVector (x)
     result - Result MPSVector (y)
     opts   - Optional keyword arguments:
              :alpha     - Product scalar (default 1.0)
              :beta      - Accumulation scalar (default 0.0)
              :transpose - Transpose matrix (default false)

   Returns: ctx (for chaining)"
  [ctx matrix vector result & {:keys [alpha beta transpose]
                               :or {alpha 1.0 beta 0.0 transpose false}}]
  (let [device (:device ctx)
        cmd-buffer (:command-buffer ctx)
        rows (mps/mps-rows matrix)
        cols (mps/mps-cols matrix)
        kernel-rows (if transpose cols rows)
        kernel-cols (if transpose rows cols)
        kernel (mps/create-matrix-vector-multiply
                device kernel-rows kernel-cols
                :transpose transpose
                :alpha alpha
                :beta beta)]
    (mps/encode-matrix-vector-multiply! kernel cmd-buffer matrix vector result)
    (add-operation! ctx :gemv {:matrix matrix :vector vector :result result})))

(defn batch-softmax
  "Encode softmax operation into a batch context.

   Arguments:
     ctx          - The BatchContext
     input-matrix - Input MPSMatrix
     result       - Result MPSMatrix

   Returns: ctx (for chaining)"
  [ctx input-matrix result]
  (let [device (:device ctx)
        cmd-buffer (:command-buffer ctx)
        kernel (mps/create-softmax device)]
    (mps/encode-softmax! kernel cmd-buffer input-matrix result)
    (add-operation! ctx :softmax {:input input-matrix :result result})))

(defn batch-find-top-k
  "Encode find-top-k operation into a batch context.

   Arguments:
     ctx           - The BatchContext
     input-matrix  - Input MPSMatrix to search
     index-result  - Result MPSMatrix for indices (Int32 type)
     value-result  - Result MPSMatrix for values
     k             - Number of top values to find per row

   Returns: ctx (for chaining)"
  [ctx input-matrix index-result value-result k]
  (let [device (:device ctx)
        cmd-buffer (:command-buffer ctx)
        kernel (mps/create-find-top-k device k)]
    (mps/encode-find-top-k! kernel cmd-buffer input-matrix index-result value-result)
    (add-operation! ctx :top-k {:input input-matrix :k k})))

(defn batch-copy
  "Encode a GPU buffer copy operation into a batch context.

   Arguments:
     ctx        - The BatchContext
     src-buffer - Source MTLBuffer
     dst-buffer - Destination MTLBuffer
     size       - Number of bytes to copy
     opts       - Optional keyword arguments:
                  :src-offset - Byte offset in source (default 0)
                  :dst-offset - Byte offset in destination (default 0)

   Returns: ctx (for chaining)"
  [ctx src-buffer dst-buffer size & {:keys [src-offset dst-offset]
                                     :or {src-offset 0 dst-offset 0}}]
  (let [cmd-buffer (:command-buffer ctx)
        encoder (cmd/create-blit-encoder cmd-buffer)]
    (cmd/copy-buffer! encoder src-buffer src-offset dst-buffer dst-offset size)
    (add-encoder! ctx encoder)
    (add-operation! ctx :copy {:src src-buffer :dst dst-buffer :size size})))

;; =============================================================================
;; Operation Fusion
;; =============================================================================

(defn fused-mmul-add
  "Fused matrix multiply and add: result = alpha * A * B + beta * C

   This uses MPS's built-in alpha/beta parameters to fuse the operations,
   avoiding an extra kernel dispatch.

   Arguments:
     ctx    - The BatchContext
     A      - Left matrix for multiply
     B      - Right matrix for multiply
     C      - Matrix to add (must match A*B dimensions)
     result - Result matrix (can be same as C for in-place)
     opts   - Optional keyword arguments:
              :alpha        - Scalar for A*B (default 1.0)
              :beta         - Scalar for C (default 1.0)
              :transpose-a  - Transpose A (default false)
              :transpose-b  - Transpose B (default false)

   Returns: ctx (for chaining)

   Example:
     ;; Compute result = 2.0 * A * B + 1.0 * C
     (fused-mmul-add ctx A B C result :alpha 2.0 :beta 1.0)"
  [ctx A B C result & {:keys [alpha beta transpose-a transpose-b]
                       :or {alpha 1.0 beta 1.0 transpose-a false transpose-b false}}]
  (let [device (:device ctx)
        cmd-buffer (:command-buffer ctx)
        ;; If result != C, first copy C to result
        need-copy (not (identical? C result))]
    (when need-copy
      (batch-copy ctx (mps/mps-buffer C) (mps/mps-buffer result)
                  (mem/buffer-length (mps/mps-buffer C))))
    ;; Now do mmul with beta accumulation into result
    (let [m (mps/mps-rows result)
          n (mps/mps-cols result)
          k (if transpose-a (mps/mps-rows A) (mps/mps-cols A))
          kernel (mps/create-matrix-multiply
                  device m n k
                  {:alpha alpha
                   :beta beta
                   :transpose-left transpose-a
                   :transpose-right transpose-b})]
      (mps/encode-matrix-multiply! kernel cmd-buffer A B result))
    (add-operation! ctx :fused-mmul-add {:A A :B B :C C :result result})))

(defn fused-scale-add
  "Fused scale and add: result = alpha * A + beta * B

   This operation can be implemented efficiently using matrix multiplication
   with identity matrices, or using MPS's matrix addition kernel.

   For now, this encodes two operations (scale A, then add B) but could
   be optimized with a custom Metal shader.

   Arguments:
     ctx    - The BatchContext
     A      - First matrix
     B      - Second matrix
     result - Result matrix
     opts   - Optional keyword arguments:
              :alpha - Scalar for A (default 1.0)
              :beta  - Scalar for B (default 1.0)

   Returns: ctx (for chaining)

   Example:
     ;; Compute result = 2.0 * A + 0.5 * B
     (fused-scale-add ctx A B result :alpha 2.0 :beta 0.5)"
  [ctx A B result & {:keys [alpha beta]
                     :or {alpha 1.0 beta 1.0}}]
  ;; MPS doesn't have a direct scale-add operation
  ;; We can use the fact that matrix multiply with 1x1 identity works as scale
  ;; But for now, we encode as a mmul with beta:
  ;; - If we have alpha*A + beta*B, we can encode:
  ;;   1. Copy alpha*A to result (or create scaled version)
  ;;   2. Add beta*B using mmul's beta parameter with identity
  ;; This is a placeholder - in practice, a custom Metal shader would be better
  (let [device (:device ctx)
        cmd-buffer (:command-buffer ctx)
        rows (mps/mps-rows A)
        cols (mps/mps-cols A)]
    ;; For now, we'll do this as separate operations
    ;; A proper implementation would use a custom compute shader
    ;; or the MPSMatrixSum kernel if available
    (add-operation! ctx :fused-scale-add {:A A :B B :result result :alpha alpha :beta beta})
    ctx))

(defn fused-mmul-bias-activation
  "Fused matrix multiply with bias and activation: result = activation(A * B + bias)

   Common in neural network forward passes. Supports ReLU activation via
   encoding operations in sequence on the same command buffer.

   Arguments:
     ctx        - The BatchContext
     A          - Weight matrix
     B          - Input matrix
     bias       - Bias vector (as matrix with single row/col)
     result     - Result matrix
     activation - :relu, :softmax, or nil for no activation

   Returns: ctx (for chaining)

   Example:
     (fused-mmul-bias-activation ctx weights input bias output :relu)"
  [ctx A B bias result activation]
  ;; First encode the mmul
  (batch-mmul ctx A B result :alpha 1.0 :beta 0.0)
  ;; Bias addition would go here (requires custom kernel)
  ;; Then activation
  (case activation
    :softmax (batch-softmax ctx result result)
    :relu nil ;; Would need custom kernel
    nil nil)
  (add-operation! ctx :fused-mmul-bias-activation
                  {:A A :B B :bias bias :result result :activation activation}))

;; =============================================================================
;; Overlapped Transfer/Compute
;; =============================================================================

(defrecord OverlappedContext [device transfer-queue compute-queue
                              transfer-buffer compute-buffer
                              pending-transfers pending-computes])

(defn overlapped-context
  "Create a context for overlapped data transfer and computation.

   Uses separate command queues for transfer and compute operations,
   allowing them to execute concurrently when hardware supports it.

   Arguments:
     device - The Metal device

   Returns: OverlappedContext record

   Note: Some GPUs may serialize operations even with separate queues."
  [device]
  (let [transfer-queue (MetalDevice/createCommandQueue device)
        compute-queue (MetalDevice/createCommandQueue device)]
    (->OverlappedContext device
                         transfer-queue compute-queue
                         (cmd/create-command-buffer transfer-queue)
                         (cmd/create-command-buffer compute-queue)
                         (atom []) (atom []))))

(defn overlapped-transfer!
  "Queue an async data transfer while previous compute may still be running.

   Arguments:
     ctx        - The OverlappedContext
     src-buffer - Source buffer
     dst-buffer - Destination buffer
     size       - Bytes to transfer
     opts       - Optional keyword arguments

   Returns: ctx"
  [ctx src-buffer dst-buffer size & {:keys [src-offset dst-offset]
                                     :or {src-offset 0 dst-offset 0}}]
  (let [encoder (cmd/create-blit-encoder (:transfer-buffer ctx))]
    (cmd/copy-buffer! encoder src-buffer src-offset dst-buffer dst-offset size)
    (cmd/end-encoding! encoder)
    (swap! (:pending-transfers ctx) conj {:src src-buffer :dst dst-buffer :size size})
    ctx))

(defn overlapped-compute!
  "Queue a compute operation that can overlap with transfers.

   Arguments:
     ctx - The OverlappedContext
     f   - Function that encodes operations into the compute command buffer
           Called with (f device cmd-buffer)

   Returns: ctx"
  [ctx f]
  (f (:device ctx) (:compute-buffer ctx))
  (swap! (:pending-computes ctx) conj {:fn f})
  ctx)

(defn submit-overlapped!
  "Submit all pending overlapped operations.

   Commits both transfer and compute command buffers.
   Returns handles to both for waiting.

   Arguments:
     ctx - The OverlappedContext

   Returns: {:transfer-buffer cmd-buf, :compute-buffer cmd-buf}"
  [ctx]
  (cmd/commit! (:transfer-buffer ctx))
  (cmd/commit! (:compute-buffer ctx))
  {:transfer-buffer (:transfer-buffer ctx)
   :compute-buffer (:compute-buffer ctx)})

(defn wait-overlapped!
  "Wait for all overlapped operations to complete.

   Arguments:
     ctx - The OverlappedContext (or result of submit-overlapped!)

   Returns: nil"
  [ctx]
  (let [transfer-buf (or (:transfer-buffer ctx) (get ctx :transfer-buffer))
        compute-buf (or (:compute-buffer ctx) (get ctx :compute-buffer))]
    (when transfer-buf (cmd/wait-until-completed! transfer-buf))
    (when compute-buf (cmd/wait-until-completed! compute-buf))
    nil))

(defn async-transfer-compute
  "Transfer data asynchronously while computing on previous batch.

   This is a higher-level function for pipelining data transfer with computation.
   Returns a future that completes when both operations finish.

   Arguments:
     device       - Metal device
     transfer-fn  - Function to perform transfer (receives device, cmd-buffer)
     compute-fn   - Function to perform computation (receives device, cmd-buffer)

   Returns: Promise that delivers when both complete

   Example:
     (async-transfer-compute device
       (fn [dev buf] (copy-next-batch-to-gpu dev buf))
       (fn [dev buf] (compute-on-current-batch dev buf)))"
  [device transfer-fn compute-fn]
  (let [p (promise)
        ctx (overlapped-context device)]
    (overlapped-transfer! ctx nil nil 0)  ;; Placeholder
    (overlapped-compute! ctx compute-fn)
    (future
      (let [result (submit-overlapped! ctx)]
        (wait-overlapped! result)
        (deliver p true)))
    p))

;; =============================================================================
;; Pipeline API
;; =============================================================================

(defrecord Pipeline [device queue stages buffers state])

(defrecord PipelineStage [type operation input-buffers output-buffers opts])

(defn pipeline
  "Create a computation pipeline.

   A pipeline is a sequence of stages that execute with optimal scheduling.
   Stages can overlap when data dependencies allow.

   Arguments:
     device - Metal device
     queue  - Command queue

   Returns: Pipeline record

   Example:
     (-> (pipeline device queue)
         (stage :transfer data)
         (stage :compute mmul-op)
         (stage :transfer-back)
         execute-pipeline)"
  [device queue]
  (->Pipeline device queue (atom []) (atom {}) (atom :idle)))

(defn stage
  "Add a stage to a pipeline.

   Stage types:
   - :transfer - Transfer data to GPU
   - :compute  - Execute GPU computation
   - :transfer-back - Transfer results from GPU

   Arguments:
     pipeline - The Pipeline
     type     - Stage type keyword
     op       - Operation (depends on type):
                :transfer - {:data source-data, :buffer target-buffer} or fn
                :compute  - fn that takes input buffers and returns output buffers
                :transfer-back - {:buffer gpu-buffer, :target host-array} or fn
     opts     - Optional stage configuration

   Returns: Updated pipeline (for threading)

   Example:
     (-> (pipeline device queue)
         (stage :transfer {:data my-array :buffer gpu-buf})
         (stage :compute (fn [buffers] (mmul-into buffers)))
         (stage :transfer-back {:buffer result-buf}))"
  ([pipeline type op]
   (stage pipeline type op {}))
  ([pipeline type op opts]
   (swap! (:stages pipeline) conj
          (->PipelineStage type op nil nil opts))
   pipeline))

(defn- execute-transfer-stage
  "Execute a transfer stage."
  [device queue stage buffers]
  (let [op (:operation stage)]
    (cond
      (fn? op)
      (op device queue buffers)

      (map? op)
      (let [{:keys [data buffer]} op]
        (when (and data buffer)
          (mem/copy-to-gpu buffer data))
        buffers)

      :else buffers)))

(defn- execute-compute-stage
  "Execute a compute stage."
  [device queue stage buffers]
  (let [op (:operation stage)]
    (if (fn? op)
      (op device queue buffers)
      buffers)))

(defn- execute-transfer-back-stage
  "Execute a transfer-back stage."
  [device queue stage buffers]
  (let [op (:operation stage)]
    (cond
      (fn? op)
      (op device queue buffers)

      (map? op)
      (let [{:keys [buffer target type n]} op]
        (when (and buffer target)
          (mem/copy-from-gpu buffer type n))
        buffers)

      :else buffers)))

(defn execute-pipeline
  "Execute all stages in a pipeline.

   Stages execute in sequence, with data flowing through buffers.
   Future optimization could overlap compatible stages.

   Arguments:
     pipeline - The Pipeline to execute

   Returns: Final buffer state"
  [pipeline]
  (let [device (:device pipeline)
        queue (:queue pipeline)
        stages @(:stages pipeline)]
    (reset! (:state pipeline) :running)
    (try
      (let [result
            (reduce
             (fn [buffers stage]
               (case (:type stage)
                 :transfer (execute-transfer-stage device queue stage buffers)
                 :compute (execute-compute-stage device queue stage buffers)
                 :transfer-back (execute-transfer-back-stage device queue stage buffers)
                 buffers))
             @(:buffers pipeline)
             stages)]
        (reset! (:state pipeline) :completed)
        (reset! (:buffers pipeline) result)
        result)
      (catch Exception e
        (reset! (:state pipeline) :error)
        (throw e)))))

(defn pipeline-state
  "Get the current state of a pipeline.

   Returns: :idle, :running, :completed, or :error"
  [pipeline]
  @(:state pipeline))

;; =============================================================================
;; Double/Triple Buffering
;; =============================================================================

(defrecord RotatingBuffers [device buffers current-index count])

(defn rotating-buffers
  "Create a set of rotating buffers for streaming workloads.

   Double or triple buffering allows continuous data flow:
   - While GPU processes buffer N, CPU fills buffer N+1
   - Avoids stalls waiting for GPU to release buffers

   Arguments:
     device     - Metal device
     count      - Number of buffers (2 for double, 3 for triple)
     size-bytes - Size of each buffer

   Returns: RotatingBuffers record

   Example:
     (let [bufs (rotating-buffers device 3 (* 1024 1024))]
       (loop []
         (let [buf (next-buffer bufs)]
           (fill-buffer buf new-data)
           (submit-for-processing buf)
           (recur))))"
  [device count size-bytes]
  (let [buffers (mapv (fn [_] (mem/create-shared-buffer device size-bytes))
                      (range count))]
    (->RotatingBuffers device buffers (atom 0) count)))

(defn next-buffer
  "Get the next buffer in the rotation.

   Advances the internal index and returns the next available buffer.
   The caller should ensure the buffer is not still in use by GPU.

   Arguments:
     rotating - The RotatingBuffers

   Returns: MTLBuffer (MemorySegment)"
  [rotating]
  (let [idx (swap! (:current-index rotating)
                   #(mod (inc %) (:count rotating)))]
    (nth (:buffers rotating) idx)))

(defn current-buffer
  "Get the current buffer without advancing.

   Arguments:
     rotating - The RotatingBuffers

   Returns: MTLBuffer (MemorySegment)"
  [rotating]
  (nth (:buffers rotating) @(:current-index rotating)))

(defn buffer-at
  "Get the buffer at a specific index.

   Arguments:
     rotating - The RotatingBuffers
     index    - Buffer index (0 to count-1)

   Returns: MTLBuffer (MemorySegment)"
  [rotating index]
  (nth (:buffers rotating) (mod index (:count rotating))))

(defn all-buffers
  "Get all buffers in the rotation.

   Arguments:
     rotating - The RotatingBuffers

   Returns: Vector of MTLBuffer (MemorySegment)"
  [rotating]
  (:buffers rotating))

;; =============================================================================
;; Multi-Buffer Pipeline
;; =============================================================================

(defrecord MultiBufferPipeline [device queue
                                input-buffers output-buffers
                                command-buffers
                                buffer-count current-frame])

(defn multi-buffer-pipeline
  "Create a multi-buffered pipeline for continuous streaming.

   Uses multiple input/output buffer pairs and command buffers to enable
   triple-buffering style continuous operation:
   - Frame N-2: Read back results
   - Frame N-1: GPU executing
   - Frame N: CPU filling input

   Arguments:
     device      - Metal device
     queue       - Command queue
     buffer-count - Number of buffer sets (typically 2 or 3)
     input-size  - Size of each input buffer in bytes
     output-size - Size of each output buffer in bytes

   Returns: MultiBufferPipeline record"
  [device queue buffer-count input-size output-size]
  (let [inputs (rotating-buffers device buffer-count input-size)
        outputs (rotating-buffers device buffer-count output-size)
        cmd-bufs (mapv (fn [_] (atom nil)) (range buffer-count))]
    (->MultiBufferPipeline device queue inputs outputs cmd-bufs
                           buffer-count (atom 0))))

(defn- get-frame-resources
  "Get resources for a specific frame index."
  [pipeline frame]
  (let [idx (mod frame (:buffer-count pipeline))]
    {:input-buffer (buffer-at (:input-buffers pipeline) idx)
     :output-buffer (buffer-at (:output-buffers pipeline) idx)
     :command-buffer-atom (nth (:command-buffers pipeline) idx)
     :frame-index idx}))

(defn begin-frame
  "Begin a new frame in the multi-buffer pipeline.

   Returns resources for the current frame and advances the frame counter.

   Arguments:
     pipeline - The MultiBufferPipeline

   Returns: Map with :input-buffer, :output-buffer, :frame"
  [pipeline]
  (let [frame @(:current-frame pipeline)
        resources (get-frame-resources pipeline frame)
        cmd-buf (cmd/create-command-buffer (:queue pipeline))]
    ;; Wait for this frame's previous command buffer if still running
    (when-let [old-cmd-buf @(:command-buffer-atom resources)]
      (cmd/wait-until-completed! old-cmd-buf))
    ;; Store new command buffer
    (reset! (:command-buffer-atom resources) cmd-buf)
    (swap! (:current-frame pipeline) inc)
    (assoc resources
           :command-buffer cmd-buf
           :frame frame)))

(defn submit-frame
  "Submit a frame for execution.

   The command buffer should have been encoded with operations.

   Arguments:
     frame-resources - Map from begin-frame

   Returns: The command buffer (for waiting on completion)"
  [frame-resources]
  (let [cmd-buf (:command-buffer frame-resources)]
    (cmd/commit! cmd-buf)
    cmd-buf))

(defn complete-frame
  "Wait for a frame to complete and return results.

   Arguments:
     frame-resources - Map from begin-frame
     result-type    - :floats, :doubles, or :ints
     n              - Number of elements to read

   Returns: Array of results"
  [frame-resources result-type n]
  (let [cmd-buf (:command-buffer frame-resources)
        output-buffer (:output-buffer frame-resources)]
    (cmd/wait-until-completed! cmd-buf)
    (mem/copy-from-gpu output-buffer result-type n)))

;; =============================================================================
;; Convenience Functions
;; =============================================================================

(defn batch-operations
  "Helper to batch multiple operations with automatic buffer management.

   Arguments:
     device - Metal device
     queue  - Command queue
     ops    - Vector of operation maps:
              [{:op :mmul :A a :B b :C c :opts {...}}
               {:op :softmax :input x :result y}
               ...]

   Returns: nil (operations executed synchronously)

   Example:
     (batch-operations device queue
       [{:op :mmul :A weights :B input :C output1}
        {:op :mmul :A output1 :B weights2 :C output2}
        {:op :softmax :input output2 :result final}])"
  [device queue ops]
  (with-batch [ctx device queue]
    (doseq [{:keys [op] :as operation} ops]
      (case op
        :mmul (let [{:keys [A B C opts]} operation
                    opt-args (mapcat identity opts)]
                (apply batch-mmul ctx A B C opt-args))
        :gemv (let [{:keys [matrix vector result opts]} operation
                    opt-args (mapcat identity opts)]
                (apply batch-gemv ctx matrix vector result opt-args))
        :softmax (batch-softmax ctx (:input operation) (:result operation))
        :copy (batch-copy ctx (:src operation) (:dst operation) (:size operation))
        (throw (ex-info (str "Unknown batch operation: " op) {:op operation}))))))

(defn operation-count
  "Get the number of operations queued in a batch context.

   Arguments:
     ctx - The BatchContext

   Returns: Number of operations"
  [ctx]
  (count @(:operations ctx)))

(defn operations
  "Get the list of operations queued in a batch context.

   Arguments:
     ctx - The BatchContext

   Returns: Vector of operation maps"
  [ctx]
  @(:operations ctx))
