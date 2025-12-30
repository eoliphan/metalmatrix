(ns metalmatrix.metal.pool
  "GPU buffer pool for Metal buffers.

   Creating GPU buffers is expensive; reusing them improves performance.
   This namespace provides a thread-safe buffer pool with:
   - Size bucketing to reduce fragmentation
   - Automatic cleanup of old buffers
   - Pool statistics for monitoring
   - Scoped buffer usage via with-pooled-buffer macro

   Pool Configuration:
   - *max-pool-size-bytes* - Maximum total memory to pool (default 512MB)
   - *max-buffers-per-size* - Maximum buffers per size bucket (default 8)
   - *buffer-ttl-ms* - Time-to-live for unused buffers (default 60000ms)

   Usage:
     (init-pool!)
     (with-pooled-buffer [buf device 4096]
       (do-something buf))

   The pool uses power-of-2 bucketing to minimize fragmentation:
   - Request 1000 bytes -> allocate 1024 bytes bucket
   - Request 5000 bytes -> allocate 8192 bytes bucket"
  (:require [metalmatrix.metal.memory :as mem])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]
           [java.util.concurrent ScheduledExecutorService
            ScheduledThreadPoolExecutor
            TimeUnit]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Pool Configuration
;; =============================================================================

(def ^:dynamic *max-pool-size-bytes*
  "Maximum total memory to pool (default 512MB).
   Buffers beyond this limit are not pooled and let GC'd."
  (* 512 1024 1024))

(def ^:dynamic *max-buffers-per-size*
  "Maximum number of buffers per size bucket (default 8)."
  8)

(def ^:dynamic *buffer-ttl-ms*
  "Time-to-live for unused buffers in milliseconds (default 60 seconds).
   Buffers older than this are eligible for cleanup."
  60000)

(def ^:private ^:const min-bucket-size
  "Minimum size bucket in bytes (4KB page size)."
  4096)

;; =============================================================================
;; Size Bucketing
;; =============================================================================

(defn next-power-of-2
  "Find the next power of 2 >= n."
  ^long [^long n]
  (if (<= n 0)
    1
    (let [n (dec n)
          n (bit-or n (bit-shift-right n 1))
          n (bit-or n (bit-shift-right n 2))
          n (bit-or n (bit-shift-right n 4))
          n (bit-or n (bit-shift-right n 8))
          n (bit-or n (bit-shift-right n 16))
          n (bit-or n (bit-shift-right n 32))]
      (inc n))))

(defn size-to-bucket
  "Round a size up to the nearest bucket size.
   Uses power-of-2 bucketing with minimum of 4096 bytes."
  ^long [^long size-bytes]
  (max min-bucket-size (next-power-of-2 size-bytes)))

;; =============================================================================
;; Buffer Entry
;; =============================================================================

(defn- make-buffer-entry
  "Create a buffer entry with metadata for pool management."
  [buffer size-bytes storage-mode]
  {:buffer buffer
   :size-bytes size-bytes
   :storage-mode storage-mode
   :created-at (System/currentTimeMillis)
   :last-used-at (atom (System/currentTimeMillis))})

(defn- touch-buffer!
  "Update the last-used timestamp of a buffer entry."
  [entry]
  (reset! (:last-used-at entry) (System/currentTimeMillis))
  entry)

(defn- buffer-expired?
  "Check if a buffer entry has expired based on TTL."
  [entry ^long ttl-ms]
  (let [last-used @(:last-used-at entry)
        now (System/currentTimeMillis)]
    (> (- now last-used) ttl-ms)))

;; =============================================================================
;; Buffer Pool State
;; =============================================================================

(def ^:private pool-state
  "Global buffer pool state.
   Structure: {:buckets {size-bucket [buffer-entry ...]}
               :total-bytes long
               :stats {...}}"
  (atom {:buckets {}
         :total-bytes 0
         :stats {:hits 0
                 :misses 0
                 :evictions 0
                 :releases 0}}))

(def ^:dynamic *buffer-pool*
  "Dynamic var holding the buffer pool.
   Defaults to the global pool-state atom.
   Can be bound to a different atom for testing."
  pool-state)

;; =============================================================================
;; Pool Initialization
;; =============================================================================

(defn init-pool!
  "Initialize (or reset) the buffer pool.
   Returns the pool atom."
  []
  (reset! *buffer-pool*
          {:buckets {}
           :total-bytes 0
           :stats {:hits 0
                   :misses 0
                   :evictions 0
                   :releases 0}})
  *buffer-pool*)

(defn clear-pool!
  "Release all pooled buffers and clear the pool.
   Note: Metal buffers are reference-counted, so they will be
   released when no longer referenced."
  []
  (swap! *buffer-pool*
         (fn [state]
           {:buckets {}
            :total-bytes 0
            :stats (assoc (:stats state)
                          :evictions
                          (+ (get-in state [:stats :evictions] 0)
                             (reduce + (map count (vals (:buckets state))))))}))
  nil)

;; =============================================================================
;; Pool Statistics
;; =============================================================================

(defn pool-stats
  "Return statistics about pool usage.

   Returns a map with:
   - :total-bytes - Total memory currently pooled
   - :bucket-count - Number of active size buckets
   - :buffer-count - Total number of buffered buffers
   - :buffers-by-size - Map of bucket-size to buffer count
   - :memory-by-size - Map of bucket-size to memory used
   - :hit-rate - Cache hit rate (0.0 to 1.0)
   - :hits - Number of cache hits
   - :misses - Number of cache misses
   - :evictions - Number of buffers evicted
   - :releases - Number of buffers released back to pool"
  []
  (let [{:keys [buckets total-bytes stats]} @*buffer-pool*
        hits (:hits stats 0)
        misses (:misses stats 0)
        total (+ hits misses)
        hit-rate (if (pos? total) (double (/ hits total)) 0.0)]
    {:total-bytes total-bytes
     :bucket-count (count buckets)
     :buffer-count (reduce + (map count (vals buckets)))
     :buffers-by-size (into {} (map (fn [[k v]] [k (count v)]) buckets))
     :memory-by-size (into {} (map (fn [[k v]] [k (* k (count v))]) buckets))
     :hit-rate hit-rate
     :hits hits
     :misses misses
     :evictions (:evictions stats 0)
     :releases (:releases stats 0)}))

;; =============================================================================
;; Buffer Acquisition
;; =============================================================================

(defn- try-acquire-from-bucket
  "Try to acquire a buffer from a specific bucket.
   Returns [buffer-entry new-bucket] or nil if bucket is empty."
  [bucket storage-mode]
  (when-let [matching-entries
             (seq (filter #(= (:storage-mode %) storage-mode) bucket))]
    (let [entry (first matching-entries)
          remaining (vec (remove #(identical? % entry) bucket))]
      [(touch-buffer! entry) remaining])))

(defn acquire-buffer
  "Get a buffer from pool or create a new one.

   Arguments:
     device       - The Metal device (MemorySegment)
     size-bytes   - Required size in bytes
     storage-mode - :shared, :managed, or :private (default :shared)

   Returns: MemorySegment pointing to MTLBuffer

   The returned buffer may be larger than requested due to bucketing.
   Callers should use only the requested size-bytes.

   Example:
     (acquire-buffer device 4096)
     (acquire-buffer device 1024 :shared)"
  (^MemorySegment [device size-bytes]
   (acquire-buffer device size-bytes :shared))
  (^MemorySegment [device size-bytes storage-mode]
   (let [bucket-size (size-to-bucket size-bytes)
         result (atom nil)]
     ;; Try to get from pool
     (swap! *buffer-pool*
            (fn [{:keys [buckets total-bytes stats] :as state}]
              (if-let [bucket (get buckets bucket-size)]
                (if-let [[entry remaining] (try-acquire-from-bucket bucket storage-mode)]
                  ;; Found a match - use it
                  (do
                    (reset! result (:buffer entry))
                    (-> state
                        (assoc-in [:buckets bucket-size] remaining)
                        (update :total-bytes - bucket-size)
                        (update-in [:stats :hits] (fnil inc 0))))
                  ;; No matching storage mode
                  (update-in state [:stats :misses] (fnil inc 0)))
                ;; Bucket doesn't exist
                (update-in state [:stats :misses] (fnil inc 0)))))
     ;; Return cached buffer or create new one
     (or @result
         (mem/create-buffer device bucket-size storage-mode)))))

;; =============================================================================
;; Buffer Release
;; =============================================================================

(defn- can-add-to-pool?
  "Check if a buffer can be added to the pool without exceeding limits."
  [bucket-size state]
  (let [bucket (get-in state [:buckets bucket-size] [])
        total-bytes (:total-bytes state)]
    (and (< (count bucket) *max-buffers-per-size*)
         (< (+ total-bytes bucket-size) *max-pool-size-bytes*))))

(defn release-buffer
  "Return a buffer to the pool for reuse.

   Arguments:
     buffer       - The MTLBuffer to release
     storage-mode - :shared, :managed, or :private (default :shared)

   If the pool is at capacity, the buffer is not pooled and will be GC'd.
   Returns true if buffer was added to pool, false otherwise.

   Example:
     (release-buffer buf)
     (release-buffer buf :managed)"
  ([buffer]
   (release-buffer buffer :shared))
  ([buffer storage-mode]
   (let [size-bytes (mem/buffer-length buffer)
         bucket-size (size-to-bucket size-bytes)
         added (atom false)]
     (swap! *buffer-pool*
            (fn [state]
              (if (can-add-to-pool? bucket-size state)
                (let [entry (make-buffer-entry buffer size-bytes storage-mode)]
                  (reset! added true)
                  (-> state
                      (update-in [:buckets bucket-size] (fnil conj []) entry)
                      (update :total-bytes + bucket-size)
                      (update-in [:stats :releases] (fnil inc 0))))
                state)))
     @added)))

;; =============================================================================
;; Scoped Buffer Usage
;; =============================================================================

(defmacro with-pooled-buffer
  "Execute body with a pooled buffer, automatically releasing it when done.

   The buffer is acquired from the pool (or created if none available),
   and released back to the pool after the body executes.

   Arguments:
     binding - [sym device size-bytes] or [sym device size-bytes storage-mode]
     body    - Forms to execute with the buffer bound

   Returns: Result of body

   Example:
     (with-pooled-buffer [buf device 4096]
       (copy-to-gpu buf [1.0 2.0 3.0]))

     (with-pooled-buffer [buf device 1024 :managed]
       (do-something-with-buffer buf))"
  [[sym device size-bytes & [storage-mode]] & body]
  `(let [device# ~device
         storage-mode# ~(or storage-mode :shared)
         ~sym (acquire-buffer device# ~size-bytes storage-mode#)]
     (try
       ~@body
       (finally
         (release-buffer ~sym storage-mode#)))))

;; =============================================================================
;; Automatic Cleanup
;; =============================================================================

;; Cleanup executor service (created lazily).
(defonce ^:private cleanup-executor (atom nil))

(defn- cleanup-expired-buffers!
  "Remove expired buffers from the pool."
  []
  (let [ttl *buffer-ttl-ms*
        removed-count (atom 0)]
    (swap! *buffer-pool*
           (fn [state]
             (let [new-buckets
                   (into {}
                         (for [[bucket-size entries] (:buckets state)]
                           (let [active (filterv #(not (buffer-expired? % ttl)) entries)
                                 removed (- (count entries) (count active))]
                             (swap! removed-count + removed)
                             [bucket-size active])))
                   ;; Remove empty buckets
                   new-buckets (into {} (filter (fn [[_ v]] (seq v)) new-buckets))
                   removed-bytes (* @removed-count (reduce + 0 (keys new-buckets)))]
               (-> state
                   (assoc :buckets new-buckets)
                   (update :total-bytes - (min removed-bytes (:total-bytes state)))
                   (update-in [:stats :evictions] + @removed-count)))))
    @removed-count))

(defn start-cleanup-thread!
  "Start the background cleanup thread.

   The thread periodically removes buffers that haven't been used
   within the TTL period.

   Arguments (optional):
     interval-ms - Cleanup check interval in milliseconds (default: 30000)

   Returns: The ScheduledExecutorService"
  ([]
   (start-cleanup-thread! 30000))
  ([interval-ms]
   (when-let [existing @cleanup-executor]
     (.shutdown ^ScheduledExecutorService existing))
   (let [executor (ScheduledThreadPoolExecutor. 1)]
     (.setRemoveOnCancelPolicy executor true)
     (.scheduleWithFixedDelay
      executor
      (fn []
        (try
          (cleanup-expired-buffers!)
          (catch Exception e
            (println "Buffer pool cleanup error:" (.getMessage e)))))
      interval-ms
      interval-ms
      TimeUnit/MILLISECONDS)
     (reset! cleanup-executor executor)
     executor)))

(defn stop-cleanup-thread!
  "Stop the background cleanup thread."
  []
  (when-let [executor @cleanup-executor]
    (.shutdown ^ScheduledExecutorService executor)
    (reset! cleanup-executor nil))
  nil)

(defn cleanup-thread-running?
  "Check if the cleanup thread is currently running."
  []
  (when-let [^ScheduledExecutorService executor @cleanup-executor]
    (not (.isShutdown executor))))

;; =============================================================================
;; Utility Functions
;; =============================================================================

(defn estimate-pool-memory
  "Estimate the memory required for a given number of buffers at a size.
   Useful for planning pool configuration."
  [buffer-count size-bytes]
  (* buffer-count (size-to-bucket size-bytes)))

(defn recommended-pool-config
  "Get recommended pool configuration based on available memory.

   Arguments:
     available-bytes - Available GPU memory in bytes (optional)

   Returns: Map with recommended :max-pool-size-bytes and :max-buffers-per-size"
  ([]
   ;; Default: 512MB pool
   {:max-pool-size-bytes (* 512 1024 1024)
    :max-buffers-per-size 8
    :buffer-ttl-ms 60000})
  ([available-bytes]
   ;; Use up to 25% of available memory for pooling
   (let [pool-size (quot available-bytes 4)]
     {:max-pool-size-bytes pool-size
      :max-buffers-per-size (max 4 (min 16 (quot pool-size (* 64 1024 1024))))
      :buffer-ttl-ms (if (> available-bytes (* 4 1024 1024 1024))
                       120000  ; 2 min for large memory
                       60000)})))

(defn configure-pool!
  "Configure pool parameters.

   Arguments (keyword arguments):
     :max-pool-size-bytes  - Maximum total memory to pool
     :max-buffers-per-size - Maximum buffers per size bucket
     :buffer-ttl-ms        - Time-to-live for unused buffers

   Returns: Map of current configuration"
  [& {:keys [max-pool-size-bytes max-buffers-per-size buffer-ttl-ms]}]
  (when max-pool-size-bytes
    (alter-var-root #'*max-pool-size-bytes* (constantly max-pool-size-bytes)))
  (when max-buffers-per-size
    (alter-var-root #'*max-buffers-per-size* (constantly max-buffers-per-size)))
  (when buffer-ttl-ms
    (alter-var-root #'*buffer-ttl-ms* (constantly buffer-ttl-ms)))
  {:max-pool-size-bytes *max-pool-size-bytes*
   :max-buffers-per-size *max-buffers-per-size*
   :buffer-ttl-ms *buffer-ttl-ms*})

;; =============================================================================
;; Integration with MetalMatrix
;; =============================================================================

(defn acquire-matrix-buffer
  "Acquire a buffer suitable for a MetalMatrix.

   Arguments:
     device    - The Metal device
     rows      - Number of matrix rows
     cols      - Number of matrix columns
     row-bytes - Bytes per row (including alignment padding)

   Returns: MemorySegment pointing to MTLBuffer"
  ^MemorySegment [device rows cols row-bytes]
  (let [buffer-size (* (long rows) (long row-bytes))]
    (acquire-buffer device buffer-size :shared)))

(defn release-matrix-buffer
  "Release a MetalMatrix buffer back to the pool.

   Arguments:
     buffer - The MTLBuffer to release

   Returns: true if added to pool, false otherwise"
  [buffer]
  (release-buffer buffer :shared))
