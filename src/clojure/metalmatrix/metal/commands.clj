(ns metalmatrix.metal.commands
  "Command buffer management for Metal GPU command submission.

   Provides Clojure-friendly wrappers around Metal command buffer operations:
   - Command buffer creation and submission
   - Synchronous execution with wait
   - Blit encoder for GPU-to-GPU memory operations
   - Higher-level helpers for common patterns

   Command Buffer Lifecycle:
   1. Create command buffer from command queue
   2. Create command encoder(s) and encode commands
   3. End encoding on encoder(s)
   4. Commit command buffer
   5. Optionally wait for completion

   Example:
     (with-command-buffer [cmd-buf queue]
       (with-blit-encoder [encoder cmd-buf]
         (copy-buffer! encoder src-buf 0 dst-buf 0 1024)))"
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Command Buffer Status Constants
;; =============================================================================

(def status-not-enqueued
  "Command buffer is not enqueued yet."
  MetalDevice/MTLCommandBufferStatusNotEnqueued)

(def status-enqueued
  "Command buffer is enqueued."
  MetalDevice/MTLCommandBufferStatusEnqueued)

(def status-committed
  "Command buffer is committed for execution."
  MetalDevice/MTLCommandBufferStatusCommitted)

(def status-scheduled
  "Command buffer is scheduled for execution."
  MetalDevice/MTLCommandBufferStatusScheduled)

(def status-completed
  "Command buffer has completed execution successfully."
  MetalDevice/MTLCommandBufferStatusCompleted)

(def status-error
  "Command buffer has failed with an error."
  MetalDevice/MTLCommandBufferStatusError)

(def status-names
  "Map of status codes to human-readable names."
  {status-not-enqueued :not-enqueued
   status-enqueued     :enqueued
   status-committed    :committed
   status-scheduled    :scheduled
   status-completed    :completed
   status-error        :error})

;; =============================================================================
;; Core Command Buffer Functions
;; =============================================================================

(defn create-command-buffer
  "Create a new command buffer from a command queue.

   Command buffers are used to encode GPU commands before submission.
   Once created, encode commands using encoders, then commit for execution.

   Arguments:
     command-queue - The MTLCommandQueue (from MetalDevice/createCommandQueue)

   Returns: MemorySegment pointing to the new MTLCommandBuffer

   Example:
     (let [queue (MetalDevice/createCommandQueue device)
           cmd-buf (create-command-buffer queue)]
       ...)"
  ^MemorySegment [command-queue]
  (MetalDevice/createCommandBuffer command-queue))

(defn commit!
  "Submit the command buffer to the GPU for execution.

   After committing, no more commands can be encoded into this buffer.
   The command buffer is enqueued for execution on the GPU.

   Arguments:
     cmd-buffer - The MTLCommandBuffer to commit

   Returns: nil

   Example:
     (commit! cmd-buffer)"
  [cmd-buffer]
  (MetalDevice/commitCommandBuffer cmd-buffer)
  nil)

(defn wait-until-completed!
  "Block until the command buffer has finished executing.

   This is a synchronous wait - the calling thread is blocked until
   the GPU finishes all commands in the buffer.

   Arguments:
     cmd-buffer - The MTLCommandBuffer to wait on

   Returns: nil

   Example:
     (wait-until-completed! cmd-buffer)"
  [cmd-buffer]
  (MetalDevice/waitUntilCompleted cmd-buffer)
  nil)

(defn execute-sync!
  "Commit and wait for completion (convenience function).

   Combines commit! and wait-until-completed! for synchronous execution.
   Use this when you need to ensure GPU work is done before proceeding.

   Arguments:
     cmd-buffer - The MTLCommandBuffer to execute

   Returns: nil

   Example:
     (execute-sync! cmd-buffer)"
  [cmd-buffer]
  (commit! cmd-buffer)
  (wait-until-completed! cmd-buffer))

(defn status
  "Get the current status of a command buffer.

   Returns an integer status code. Use status-names to get a keyword.

   Arguments:
     cmd-buffer - The MTLCommandBuffer

   Returns: int - one of the status-* constants

   Example:
     (status cmd-buffer) ;=> 4 (completed)"
  ^long [cmd-buffer]
  (MetalDevice/getCommandBufferStatus cmd-buffer))

(defn status-keyword
  "Get the current status of a command buffer as a keyword.

   Arguments:
     cmd-buffer - The MTLCommandBuffer

   Returns: keyword - :not-enqueued, :enqueued, :committed, :scheduled, :completed, or :error

   Example:
     (status-keyword cmd-buffer) ;=> :completed"
  [cmd-buffer]
  (get status-names (status cmd-buffer) :unknown))

(defn completed?
  "Check if a command buffer has completed execution.

   Arguments:
     cmd-buffer - The MTLCommandBuffer

   Returns: boolean

   Example:
     (when (completed? cmd-buffer)
       (println \"GPU work done!\"))"
  [cmd-buffer]
  (= (status cmd-buffer) status-completed))

(defn error?
  "Check if a command buffer failed with an error.

   Arguments:
     cmd-buffer - The MTLCommandBuffer

   Returns: boolean"
  [cmd-buffer]
  (= (status cmd-buffer) status-error))

;; =============================================================================
;; Blit Encoder Functions
;; =============================================================================

(defn create-blit-encoder
  "Create a blit command encoder from a command buffer.

   Blit encoders are used for memory operations like:
   - Copying between buffers
   - Filling buffers
   - Generating mipmaps

   Remember to call end-encoding! when done encoding commands.

   Arguments:
     cmd-buffer - The MTLCommandBuffer

   Returns: MemorySegment pointing to the MTLBlitCommandEncoder

   Example:
     (let [encoder (create-blit-encoder cmd-buffer)]
       (copy-buffer! encoder src 0 dst 0 1024)
       (end-encoding! encoder))"
  ^MemorySegment [cmd-buffer]
  (MetalDevice/createBlitCommandEncoder cmd-buffer))

(defn end-encoding!
  "End encoding on a command encoder.

   Must be called when done encoding commands. After this call,
   no more commands can be encoded on this encoder.

   Arguments:
     encoder - The command encoder (MTLBlitCommandEncoder, etc.)

   Returns: nil"
  [encoder]
  (MetalDevice/endEncoding encoder)
  nil)

(defn copy-buffer!
  "Encode a buffer-to-buffer copy operation.

   Encodes a GPU-side copy from source buffer to destination buffer.
   The copy happens asynchronously when the command buffer executes.

   Arguments:
     encoder    - The MTLBlitCommandEncoder
     src-buffer - Source MTLBuffer
     src-offset - Byte offset in source buffer
     dst-buffer - Destination MTLBuffer
     dst-offset - Byte offset in destination buffer
     size       - Number of bytes to copy

   Returns: nil

   Example:
     (copy-buffer! encoder src-buf 0 dst-buf 0 (* 1000 8))"
  [encoder src-buffer src-offset dst-buffer dst-offset size]
  (MetalDevice/copyFromBuffer
   encoder
   src-buffer (long src-offset)
   dst-buffer (long dst-offset)
   (long size))
  nil)

(defmacro with-blit-encoder
  "Execute body with a blit command encoder, auto-ending when done.

   Creates a blit encoder, binds it to the given symbol, executes
   body, then automatically calls end-encoding!.

   Arguments:
     binding    - [symbol cmd-buffer]
     body       - Forms to execute with encoder bound

   Returns: Result of body

   Example:
     (with-blit-encoder [encoder cmd-buf]
       (copy-buffer! encoder src 0 dst 0 1024))"
  [[sym cmd-buffer] & body]
  `(let [~sym (create-blit-encoder ~cmd-buffer)]
     (try
       ~@body
       (finally
         (end-encoding! ~sym)))))

;; =============================================================================
;; Higher-Level Helpers
;; =============================================================================

(defmacro with-command-buffer
  "Execute body with a fresh command buffer, auto-commit and wait.

   Creates a command buffer from the queue, binds it to the symbol,
   executes body, then automatically commits and waits for completion.

   Arguments:
     binding - [symbol command-queue]
     body    - Forms to execute with command buffer bound

   Returns: Result of body

   Example:
     (with-command-buffer [cmd-buf queue]
       (with-blit-encoder [encoder cmd-buf]
         (copy-buffer! encoder src 0 dst 0 1024)))"
  [[sym queue] & body]
  `(let [~sym (create-command-buffer ~queue)]
     (let [result# (do ~@body)]
       (execute-sync! ~sym)
       result#)))

(defn gpu-copy!
  "Copy data between GPU buffers using blit encoder.

   High-level convenience function that:
   1. Creates a command buffer
   2. Creates a blit encoder
   3. Encodes the copy
   4. Commits and waits for completion

   Arguments:
     queue      - The MTLCommandQueue
     src-buffer - Source MTLBuffer
     dst-buffer - Destination MTLBuffer
     size       - Number of bytes to copy
     opts       - Optional map with :src-offset and :dst-offset (default: 0)

   Returns: nil

   Example:
     (gpu-copy! queue src-buf dst-buf 1024)
     (gpu-copy! queue src-buf dst-buf 512 {:src-offset 64 :dst-offset 128})"
  ([queue src-buffer dst-buffer size]
   (gpu-copy! queue src-buffer dst-buffer size {}))
  ([queue src-buffer dst-buffer size opts]
   (let [src-offset (long (get opts :src-offset 0))
         dst-offset (long (get opts :dst-offset 0))]
     (with-command-buffer [cmd-buf queue]
       (with-blit-encoder [encoder cmd-buf]
         (copy-buffer! encoder src-buffer src-offset dst-buffer dst-offset size))))))

(defn gpu-copy-full!
  "Copy entire source buffer to destination buffer.

   Convenience function that copies all bytes from source to destination.
   Both buffers should be the same size or destination should be larger.

   Arguments:
     queue      - The MTLCommandQueue
     src-buffer - Source MTLBuffer
     dst-buffer - Destination MTLBuffer

   Returns: nil"
  [queue src-buffer dst-buffer]
  (let [size (MetalDevice/getBufferLength src-buffer)]
    (gpu-copy! queue src-buffer dst-buffer size)))
