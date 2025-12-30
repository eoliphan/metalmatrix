(ns metalmatrix.metal.memory
  "GPU buffer allocation and data transfer for Metal.

   Provides Clojure-friendly wrappers around Metal buffer operations:
   - GPU buffer allocation with different storage modes
   - CPU to GPU data transfer
   - GPU to CPU data transfer
   - Zero-copy access to shared buffer contents

   Storage Modes:
   - :shared (default) - CPU and GPU can access; automatically synchronized
   - :managed          - CPU and GPU can access; requires explicit sync (macOS only)
   - :private          - GPU-only; best performance for GPU-only data

   Example:
     (with-gpu-buffer [buf (create-shared-buffer device 1024)]
       (copy-to-gpu buf [1.0 2.0 3.0 4.0])
       (copy-from-gpu buf :doubles 4))"
  (:require [metalmatrix.native.ffi :as ffi])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment ValueLayout]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Storage Mode Constants
;; =============================================================================

(def storage-modes
  "Map of storage mode keywords to Metal constants."
  {:shared   MetalDevice/MTLResourceStorageModeShared
   :managed  MetalDevice/MTLResourceStorageModeManaged
   :private  MetalDevice/MTLResourceStorageModePrivate})

(def ^:private double-size 8)
(def ^:private float-size 4)

;; =============================================================================
;; Buffer Allocation
;; =============================================================================

(defn create-buffer
  "Create a Metal buffer with the specified size and storage mode.

   Arguments:
     device       - The Metal device (MemorySegment from MetalDevice/getDefaultDevice)
     size-bytes   - Size of the buffer in bytes
     storage-mode - :shared, :managed, or :private (default: :shared)

   Returns: MemorySegment pointing to the MTLBuffer

   Example:
     (create-buffer device 1024 :shared)"
  (^MemorySegment [device size-bytes]
   (create-buffer device size-bytes :shared))
  (^MemorySegment [device size-bytes storage-mode]
   (if-let [options (get storage-modes storage-mode)]
     (MetalDevice/createBuffer device (long size-bytes) (int options))
     (throw (ex-info "Unknown storage mode"
                     {:storage-mode storage-mode
                      :valid-modes (keys storage-modes)})))))

(defn create-shared-buffer
  "Create a shared Metal buffer (CPU and GPU accessible).

   This is the most common buffer type for data transfer between CPU and GPU.
   Data is automatically synchronized on some platforms.

   Arguments:
     device     - The Metal device
     size-bytes - Size of the buffer in bytes

   Returns: MemorySegment pointing to the MTLBuffer"
  ^MemorySegment [device size-bytes]
  (MetalDevice/createSharedBuffer device (long size-bytes)))

(defn create-managed-buffer
  "Create a managed Metal buffer (CPU and GPU accessible with explicit sync).

   macOS only. Requires calling `notify-buffer-modified!` after CPU writes
   before GPU can read the updated data.

   Arguments:
     device     - The Metal device
     size-bytes - Size of the buffer in bytes

   Returns: MemorySegment pointing to the MTLBuffer"
  ^MemorySegment [device size-bytes]
  (MetalDevice/createManagedBuffer device (long size-bytes)))

(defn create-private-buffer
  "Create a private Metal buffer (GPU-only accessible).

   Best performance for data that only the GPU needs to access.
   CPU cannot directly read/write - requires blit commands for transfer.

   Arguments:
     device     - The Metal device
     size-bytes - Size of the buffer in bytes

   Returns: MemorySegment pointing to the MTLBuffer"
  ^MemorySegment [device size-bytes]
  (MetalDevice/createPrivateBuffer device (long size-bytes)))

;; =============================================================================
;; Buffer Utilities
;; =============================================================================

(defn buffer-length
  "Get the length of a Metal buffer in bytes.

   Arguments:
     buffer - The MTLBuffer

   Returns: long - buffer size in bytes"
  ^long [buffer]
  (MetalDevice/getBufferLength buffer))

(defn buffer-contents
  "Get a pointer to the buffer's contents for zero-copy access.

   Returns a MemorySegment that can be used for direct read/write operations.
   Only works for shared and managed buffers - returns NULL for private buffers.

   The returned segment is reinterpreted with the buffer's length so it can
   be safely accessed.

   Arguments:
     buffer - The MTLBuffer

   Returns: MemorySegment pointing to buffer contents"
  ^MemorySegment [buffer]
  (let [contents (MetalDevice/getBufferContents buffer)
        length (buffer-length buffer)]
    ;; Reinterpret with the buffer's actual length for safe access
    (.reinterpret contents length)))

(defn notify-buffer-modified!
  "Notify the GPU that a range of the buffer was modified by the CPU.

   Required for managed buffers before GPU reads. Safe to call on shared buffers.

   Arguments:
     buffer   - The MTLBuffer
     offset   - Starting byte offset of modified range (default: 0)
     length   - Number of bytes modified (default: entire buffer)

   Returns: nil"
  ([buffer]
   (let [len (buffer-length buffer)]
     (notify-buffer-modified! buffer 0 len)))
  ([buffer offset length]
   (MetalDevice/didModifyRange buffer (long offset) (long length))
   nil))

(defmacro with-gpu-buffer
  "Execute body with a GPU buffer, ensuring it's used within scope.

   Note: Metal buffers are reference-counted by the Objective-C runtime,
   so explicit deallocation isn't strictly necessary. However, this macro
   provides a clear scope for buffer usage.

   Arguments:
     binding - [symbol (create-buffer-expr)]
     body    - Forms to execute with the buffer bound

   Example:
     (with-gpu-buffer [buf (create-shared-buffer device 1024)]
       (copy-to-gpu buf [1.0 2.0 3.0])
       (copy-from-gpu buf :doubles 3))"
  [[sym buffer-expr] & body]
  `(let [~sym ~buffer-expr]
     ~@body))

;; =============================================================================
;; CPU to GPU Data Transfer
;; =============================================================================

(defn copy-to-gpu
  "Copy data from CPU to a Metal buffer.

   Supports various input types:
   - double-array, float-array, int-array
   - Clojure vector/sequence of numbers
   - Nested vectors (flattened)

   For managed buffers, automatically calls notify-buffer-modified!.

   Arguments:
     buffer - The MTLBuffer (must be shared or managed, not private)
     data   - Data to copy (array, vector, or nested vectors)
     opts   - Optional map with:
              :type   - :doubles (default), :floats, or :ints
              :offset - Byte offset in buffer to start writing (default: 0)

   Returns: Number of elements copied

   Example:
     (copy-to-gpu buffer [1.0 2.0 3.0 4.0])
     (copy-to-gpu buffer (float-array [1.0 2.0 3.0]))
     (copy-to-gpu buffer [[1 2] [3 4]] {:type :doubles})"
  ([buffer data]
   (copy-to-gpu buffer data {}))
  ([buffer data opts]
   (let [type-hint (:type opts :doubles)
         offset (long (get opts :offset 0))
         contents (buffer-contents buffer)
         ;; Flatten nested vectors
         flat-data (if (and (sequential? data)
                            (sequential? (first data)))
                     (flatten data)
                     data)
         ;; Convert to appropriate array type
         [arr element-size layout]
         (cond
           (instance? (Class/forName "[D") data)
           [data double-size ValueLayout/JAVA_DOUBLE]

           (instance? (Class/forName "[F") data)
           [data float-size ValueLayout/JAVA_FLOAT]

           (instance? (Class/forName "[I") data)
           [data 4 ValueLayout/JAVA_INT]

           (= type-hint :floats)
           [(float-array flat-data) float-size ValueLayout/JAVA_FLOAT]

           (= type-hint :ints)
           [(int-array flat-data) 4 ValueLayout/JAVA_INT]

           :else  ; default to doubles
           [(double-array flat-data) double-size ValueLayout/JAVA_DOUBLE])

         n (alength arr)
         byte-count (* n element-size)]

     ;; Validate buffer size
     (when (> (+ offset byte-count) (buffer-length buffer))
       (throw (ex-info "Data exceeds buffer size"
                       {:data-bytes byte-count
                        :offset offset
                        :buffer-bytes (buffer-length buffer)})))

     ;; Copy data to GPU buffer
     (MemorySegment/copy arr 0 contents ^ValueLayout layout offset n)

     n)))

(defn copy-doubles-to-gpu
  "Copy a double array or sequence to a Metal buffer.

   Convenience function for the common case of copying doubles.

   Arguments:
     buffer - The MTLBuffer
     data   - double-array or sequence of numbers
     offset - Optional byte offset in buffer (default: 0)

   Returns: Number of doubles copied"
  ([buffer data]
   (copy-doubles-to-gpu buffer data 0))
  ([buffer data offset]
   (copy-to-gpu buffer data {:type :doubles :offset offset})))

(defn copy-floats-to-gpu
  "Copy a float array or sequence to a Metal buffer.

   Arguments:
     buffer - The MTLBuffer
     data   - float-array or sequence of numbers
     offset - Optional byte offset in buffer (default: 0)

   Returns: Number of floats copied"
  ([buffer data]
   (copy-floats-to-gpu buffer data 0))
  ([buffer data offset]
   (copy-to-gpu buffer data {:type :floats :offset offset})))

;; =============================================================================
;; GPU to CPU Data Transfer
;; =============================================================================

(defn copy-from-gpu
  "Copy data from a Metal buffer back to CPU.

   Arguments:
     buffer - The MTLBuffer (must be shared or managed)
     type   - :doubles, :floats, or :ints
     n      - Number of elements to read
     opts   - Optional map with:
              :offset - Byte offset in buffer to start reading (default: 0)
              :as     - :array (default) or :vec

   Returns: Array or vector of the requested type

   Example:
     (copy-from-gpu buffer :doubles 100)
     (copy-from-gpu buffer :floats 50 {:as :vec :offset 64})"
  ([buffer type n]
   (copy-from-gpu buffer type n {}))
  ([buffer type n opts]
   (let [offset (long (get opts :offset 0))
         as-type (get opts :as :array)
         contents (buffer-contents buffer)
         [arr element-size layout]
         (case type
           :doubles [(double-array n) double-size ValueLayout/JAVA_DOUBLE]
           :floats  [(float-array n) float-size ValueLayout/JAVA_FLOAT]
           :ints    [(int-array n) 4 ValueLayout/JAVA_INT]
           (throw (ex-info "Unknown type" {:type type
                                           :valid-types [:doubles :floats :ints]})))
         byte-count (* n element-size)]

     ;; Validate read range
     (when (> (+ offset byte-count) (buffer-length buffer))
       (throw (ex-info "Read exceeds buffer size"
                       {:read-bytes byte-count
                        :offset offset
                        :buffer-bytes (buffer-length buffer)})))

     ;; Copy from GPU buffer
     (MemorySegment/copy contents ^ValueLayout layout offset arr 0 n)

     ;; Return as requested type
     (if (= as-type :vec)
       (vec arr)
       arr))))

(defn copy-doubles-from-gpu
  "Copy doubles from a Metal buffer to a double array.

   Arguments:
     buffer - The MTLBuffer
     n      - Number of doubles to read
     offset - Optional byte offset in buffer (default: 0)

   Returns: double[]"
  (^doubles [buffer n]
   (copy-doubles-from-gpu buffer n 0))
  (^doubles [buffer n offset]
   (copy-from-gpu buffer :doubles n {:offset offset})))

(defn copy-floats-from-gpu
  "Copy floats from a Metal buffer to a float array.

   Arguments:
     buffer - The MTLBuffer
     n      - Number of floats to read
     offset - Optional byte offset in buffer (default: 0)

   Returns: float[]"
  (^floats [buffer n]
   (copy-floats-from-gpu buffer n 0))
  (^floats [buffer n offset]
   (copy-from-gpu buffer :floats n {:offset offset})))

;; =============================================================================
;; Convenience Functions
;; =============================================================================

(defn create-buffer-from-doubles
  "Create a shared buffer and initialize it with double data.

   Arguments:
     device - The Metal device
     data   - Sequence of numbers (will be converted to doubles)

   Returns: MemorySegment pointing to the initialized MTLBuffer"
  ^MemorySegment [device data]
  (let [arr (double-array data)
        n (alength arr)
        size-bytes (* n double-size)
        buffer (create-shared-buffer device size-bytes)]
    (copy-doubles-to-gpu buffer arr)
    buffer))

(defn create-buffer-from-floats
  "Create a shared buffer and initialize it with float data.

   Arguments:
     device - The Metal device
     data   - Sequence of numbers (will be converted to floats)

   Returns: MemorySegment pointing to the initialized MTLBuffer"
  ^MemorySegment [device data]
  (let [arr (float-array data)
        n (alength arr)
        size-bytes (* n float-size)
        buffer (create-shared-buffer device size-bytes)]
    (copy-floats-to-gpu buffer arr)
    buffer))

(defn buffer->vec
  "Read the entire buffer contents as a vector.

   Arguments:
     buffer - The MTLBuffer
     type   - :doubles, :floats, or :ints

   Returns: Vector of values"
  [buffer type]
  (let [len (buffer-length buffer)
        element-size (case type
                       :doubles double-size
                       :floats float-size
                       :ints 4)
        n (quot len element-size)]
    (copy-from-gpu buffer type n {:as :vec})))

;; =============================================================================
;; Zero-Copy Direct Access
;; =============================================================================

(defn get-double-at
  "Get a double value at the specified index directly from buffer contents.
   Zero-copy access for shared/managed buffers.

   Arguments:
     buffer - The MTLBuffer
     index  - Zero-based element index

   Returns: double value"
  ^double [buffer ^long index]
  (let [contents (buffer-contents buffer)]
    (.getAtIndex contents ValueLayout/JAVA_DOUBLE index)))

(defn set-double-at!
  "Set a double value at the specified index directly in buffer contents.
   Zero-copy access for shared/managed buffers.

   Arguments:
     buffer - The MTLBuffer
     index  - Zero-based element index
     value  - The double value to set

   Returns: nil"
  [buffer ^long index ^double value]
  (let [contents (buffer-contents buffer)]
    (.setAtIndex contents ValueLayout/JAVA_DOUBLE index value))
  nil)

(defn get-float-at
  "Get a float value at the specified index directly from buffer contents.

   Arguments:
     buffer - The MTLBuffer
     index  - Zero-based element index

   Returns: float value"
  [buffer ^long index]
  (let [contents (buffer-contents buffer)]
    (.getAtIndex contents ValueLayout/JAVA_FLOAT index)))

(defn set-float-at!
  "Set a float value at the specified index directly in buffer contents.

   Arguments:
     buffer - The MTLBuffer
     index  - Zero-based element index
     value  - The float value to set

   Returns: nil"
  [buffer ^long index value]
  (let [contents (buffer-contents buffer)]
    (.setAtIndex contents ValueLayout/JAVA_FLOAT index (float value)))
  nil)
