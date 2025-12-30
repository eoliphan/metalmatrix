# Metal GPU Troubleshooting Guide

This guide provides comprehensive solutions for common issues when using MetalMatrix GPU acceleration.

## Table of Contents

1. [Metal Not Available](#a-metal-not-available)
2. [JVM Configuration Issues](#b-jvm-configuration-issues)
3. [Device/Queue Nil](#c-devicequeue-nil)
4. [Out of GPU Memory](#d-out-of-gpu-memory)
5. [Precision Issues](#e-precision-issues)
6. [Performance Slower Than Expected](#f-performance-slower-than-expected)
7. [Fallback Behavior](#g-fallback-behavior)
8. [Buffer Pool Issues](#h-buffer-pool-issues)
9. [Concurrency Issues](#i-concurrency-issues)
10. [Shader Compilation Errors](#j-shader-compilation-errors)
11. [Diagnostic Tools](#diagnostic-tools)
12. [Logging and Debugging](#logging-and-debugging)
13. [Environment Checks](#environment-checks)
14. [Reporting Issues](#reporting-issues)

---

## A. Metal Not Available

### Symptoms

```clojure
(require '[metalmatrix.dispatch :as dispatch])

(dispatch/metal-available?)
;; => false
```

Operations that should use GPU silently fall back to CPU.

### Causes

1. **Non-macOS System**: Metal is Apple-only technology
2. **Old macOS Version**: Requires macOS 10.14 (Mojave) or later
3. **No Metal GPU**: Very old Macs without Metal support
4. **JVM Native Access Disabled**: Missing required JVM flags

### Solutions

#### Check System Requirements

```clojure
;; 1. Verify Metal availability
(dispatch/metal-available?)

;; 2. Get detailed device info (nil if Metal unavailable)
(dispatch/get-device-info)
;; Should return something like:
;; => {:name "Apple M1 Pro"
;;     :max-buffer-length 17179869184
;;     :recommended-max-working-set 22906675200}
```

#### Verify macOS Version

From Terminal:
```bash
sw_vers -productVersion
# Should be 10.14 or later
```

#### Check Metal Support

From Terminal:
```bash
system_profiler SPDisplaysDataType | grep Metal
# Should show "Metal Support: Metal 3" or similar
```

#### Fallback to CPU

If Metal is unavailable, operations automatically fall back to CPU:

```clojure
;; Force CPU backend explicitly
(dispatch/with-backend :cpu
  (dispatch/auto-mmul a b))
```

### Programmatic Availability Check

```clojure
(defn check-metal-setup []
  (let [available? (dispatch/metal-available?)
        device (when available? (dispatch/get-device))
        queue (when device (dispatch/get-queue))]
    {:metal-available? available?
     :device-ok? (some? device)
     :queue-ok? (some? queue)
     :ready? (and available? device queue)
     :device-info (when device (dispatch/get-device-info))}))

;; Usage
(check-metal-setup)
;; => {:metal-available? true
;;     :device-ok? true
;;     :queue-ok? true
;;     :ready? true
;;     :device-info {...}}
```

---

## B. JVM Configuration Issues

### Symptoms

- `UnsupportedOperationException` when calling Metal functions
- `IllegalAccessError` related to foreign memory
- Warning about native access being restricted

### Causes

MetalMatrix uses Java 21's Foreign Function & Memory (FFM) API, which requires special JVM flags.

### Solutions

#### Required JVM Flags

```bash
--enable-native-access=ALL-UNNAMED
--enable-preview
```

#### For deps.edn (Clojure CLI)

```clojure
{:aliases
 {:dev {:jvm-opts ["--enable-native-access=ALL-UNNAMED"
                   "--enable-preview"]}
  :test {:jvm-opts ["--enable-native-access=ALL-UNNAMED"
                    "--enable-preview"]}}}
```

Run with:
```bash
clj -A:dev
```

#### For project.clj (Leiningen)

```clojure
(defproject myproject "1.0.0"
  :jvm-opts ["--enable-native-access=ALL-UNNAMED"
             "--enable-preview"])
```

#### For Command Line

```bash
java --enable-native-access=ALL-UNNAMED --enable-preview -jar myapp.jar
```

#### For IntelliJ IDEA / Cursive

1. Edit Run Configuration
2. Add to VM Options:
   ```
   --enable-native-access=ALL-UNNAMED --enable-preview
   ```

### Check Java Version

```bash
java -version
# Must be Java 21 or later
```

```clojure
;; In REPL
(System/getProperty "java.version")
;; => "21.0.1" or later
```

---

## C. Device/Queue Nil

### Symptoms

```clojure
(dispatch/get-device)
;; => nil

(dispatch/get-queue)
;; => nil
```

Operations fail with nil pointer errors or silently fall back to CPU.

### Causes

1. Metal available but device initialization failed
2. GPU driver issues
3. Resource exhaustion
4. System under heavy GPU load

### Solutions

#### Reset and Retry

```clojure
;; Clear cached device/queue
(dispatch/reset-metal-cache!)

;; Try getting device again
(dispatch/get-device)
```

#### Check System Logs

Open Console.app on macOS and filter for:
- "Metal"
- "GPU"
- "MTL"

Look for errors like:
- `MTLCreateSystemDefaultDevice returned nil`
- `Failed to create command queue`

#### Verify GPU Resources

```clojure
;; Check if pool is consuming too much memory
(require '[metalmatrix.metal.pool :as pool])
(pool/pool-stats)

;; Clear pool if needed
(pool/clear-pool!)
```

#### System-Level Checks

```bash
# Check GPU status
system_profiler SPDisplaysDataType

# Check for GPU process issues
sudo powermetrics --samplers gpu_power -n 1
```

### Diagnostic Function

```clojure
(defn diagnose-metal-init []
  (println "Checking Metal initialization...")

  ;; Reset to clean state
  (dispatch/reset-metal-cache!)

  (let [available? (dispatch/metal-available?)]
    (println "Metal available:" available?)

    (when available?
      (let [device (dispatch/get-device)]
        (println "Device:" (if device "OK" "FAILED"))

        (when device
          (let [queue (dispatch/get-queue)]
            (println "Queue:" (if queue "OK" "FAILED"))

            (when-let [info (dispatch/get-device-info)]
              (println "Device name:" (:name info))
              (println "Max buffer:" (/ (:max-buffer-length info) 1024 1024 1024) "GB"))))))))

(diagnose-metal-init)
```

---

## D. Out of GPU Memory

### Symptoms

- Buffer allocation returns nil
- Matrix creation fails silently
- System becomes sluggish
- Console.app shows GPU memory warnings

### Causes

1. Creating very large matrices
2. Too many allocations without cleanup
3. Memory leak from unreleased buffers
4. Buffer pool growing unbounded

### Solutions

#### Check Matrix Sizes

```clojure
;; Calculate memory requirements
(defn matrix-memory-bytes [rows cols]
  (* rows cols 4))  ; float32 = 4 bytes

(defn matrix-memory-mb [rows cols]
  (/ (matrix-memory-bytes rows cols) 1024.0 1024.0))

;; Example
(matrix-memory-mb 4096 4096)
;; => 64.0 MB per matrix
```

#### Use Buffer Pool

```clojure
(require '[metalmatrix.metal.pool :as pool])

;; Create matrices with pooling
(require '[metalmatrix.impl.metal :as metal])
(metal/zeros 1000 1000 :use-pool? true)

;; Check pool status
(pool/pool-stats)
;; => {:total-bytes 123456
;;     :buffer-count 12
;;     :hit-rate 0.95
;;     ...}
```

#### Enable Automatic Cleanup

```clojure
;; Start background cleanup thread
(pool/start-cleanup-thread! 30000)  ; Every 30 seconds

;; Manually trigger cleanup
(pool/clear-pool!)
```

#### Reduce Matrix Sizes

```clojure
;; Process data in batches instead of all at once
(defn batch-process [large-data batch-size process-fn]
  (into []
    (comp
      (partition-all batch-size)
      (map process-fn))
    large-data))
```

#### Monitor GPU Memory

```clojure
(defn gpu-memory-report []
  (let [stats (pool/pool-stats)
        device-info (dispatch/get-device-info)]
    {:pool-bytes (:total-bytes stats)
     :pool-buffers (:buffer-count stats)
     :max-buffer-length (:max-buffer-length device-info)
     :recommended-working-set (:recommended-max-working-set device-info)}))

(gpu-memory-report)
```

#### Check for Leaks

```clojure
;; Periodically check if buffer count grows
(defn watch-for-leaks [interval-ms iterations]
  (dotimes [i iterations]
    (println "Iteration" i ": buffer-count ="
             (:buffer-count (pool/pool-stats)))
    (Thread/sleep interval-ms)))

(watch-for-leaks 5000 10)  ; Check every 5s, 10 times
```

---

## E. Precision Issues

### Symptoms

- GPU results differ from CPU by more than expected
- NaN or Inf values appear in results
- Numerical instability in iterative algorithms
- Values clipped or rounded unexpectedly

### Causes

1. **Float32 vs Float64**: Metal uses float32; AccelerateMatrix uses float64
2. **Accumulated Error**: Multiple operations compound precision loss
3. **Values Outside Range**: Numbers exceeding float32 range (~3.4e38)
4. **Denormalized Numbers**: Very small numbers (< 1.17e-38)

### Solutions

#### Enable Precision Warnings

```clojure
(require '[metalmatrix.transfer :as transfer])

;; Enable warnings
(binding [transfer/*warn-on-precision-loss* true]
  (transfer/to-metal [[1e308 2e-308]]))
;; Prints: "Warning: Precision loss for value 1.0E308..."
```

#### Strict Mode (Throw on Precision Loss)

```clojure
(binding [transfer/*error-on-precision-loss* true]
  (transfer/to-metal [[1e308]]))
;; Throws: ExceptionInfo "Precision loss..."
```

#### Check for Precision Loss Before Transfer

```clojure
(defn safe-for-gpu? [data]
  (let [flat (flatten data)
        float-max 3.4028235E38
        float-min 1.17549435E-38]
    (every? #(let [v (abs %)]
               (or (zero? v)
                   (and (<= v float-max)
                        (>= v float-min))))
            flat)))

(safe-for-gpu? [[1.0 2.0] [3.0 4.0]])
;; => true

(safe-for-gpu? [[1e308]])
;; => false
```

#### Use CPU for High Precision

```clojure
;; Force CPU for precision-critical operations
(dispatch/with-backend :cpu
  (dispatch/auto-mmul a b))
```

#### Tolerance in Comparisons

```clojure
(defn approx= [a b tolerance]
  (< (abs (- a b)) tolerance))

;; For float32, use tolerance around 1e-5 to 1e-6
(defn gpu-results-match? [gpu-result cpu-result]
  (let [tolerance 1e-5]
    (every? true?
      (map #(approx= %1 %2 tolerance)
           (flatten gpu-result)
           (flatten cpu-result)))))
```

#### Scale Data Appropriately

```clojure
;; Normalize data before GPU operations
(defn normalize-for-gpu [matrix]
  (let [max-val (apply max (flatten matrix))
        scale-factor (if (> max-val 1e30)
                       (/ max-val 1e10)
                       1.0)]
    {:data (vec (for [row matrix]
                  (vec (for [v row] (/ v scale-factor)))))
     :scale scale-factor}))
```

---

## F. Performance Slower Than Expected

### Symptoms

- GPU operations take longer than CPU
- No speedup for large matrices
- High latency on operations

### Causes

1. **Small Matrices**: Transfer overhead exceeds computation savings
2. **Too Much Transfer**: CPU-GPU-CPU round trips
3. **Suboptimal Alignment**: Matrices not aligned to GPU optimal boundaries
4. **Not Using Batching**: Individual operations instead of batched

### Solutions

#### Check Dispatch Decisions

```clojure
;; See what backend would be chosen
(dispatch/dispatch-info 100 100 :gemm)
;; => {:elements 10000
;;     :operation :gemm
;;     :effective-threshold 5000
;;     :selected-backend :gpu
;;     :metal-available true
;;     ...}
```

#### Understand Crossover Points

| Operation | GPU Faster When |
|-----------|----------------|
| GEMM (matrix multiply) | > ~5,000 elements |
| Element-wise (add, scale) | > ~10,000 elements |
| Complex ops (decomposition) | > ~100,000 elements |

```clojure
;; Adjust threshold for your workload
(dispatch/set-gpu-threshold! 20000)

;; Or temporarily change
(dispatch/with-threshold 5000
  (dispatch/auto-mmul a b))
```

#### Keep Data on GPU

```clojure
;; Bad: Transfer on each operation
(let [result1 (dispatch/auto-mmul a b)        ; CPU->GPU->CPU
      result2 (dispatch/auto-mmul result1 c)] ; CPU->GPU->CPU
  result2)

;; Good: Keep on GPU
(require '[metalmatrix.impl.metal :as metal])
(require '[metalmatrix.transfer :as transfer])

(let [a-gpu (transfer/to-metal a)
      b-gpu (transfer/to-metal b)
      c-gpu (transfer/to-metal c)
      ;; Chain operations on GPU
      result1 (clojure.core.matrix/mmul a-gpu b-gpu)
      result2 (clojure.core.matrix/mmul result1 c-gpu)]
  (transfer/to-cpu result2))  ; Single transfer back
```

#### Use Batching

```clojure
(require '[metalmatrix.metal.pipeline :as pipe])

;; Batch multiple operations
(pipe/with-batch ctx device queue
  (pipe/batch-mmul ctx a b c)
  (pipe/batch-mmul ctx d e f)
  (pipe/batch-softmax ctx result output))
```

#### Verify Alignment

```clojure
(require '[metalmatrix.metal.alignment :as align])

;; Check if dimensions benefit from alignment
(align/dimensions-info 127 127)
;; => {:needs-padding? true
;;     :penalty 0.02
;;     ...}

;; Create with alignment
(metal/->metal-matrix data :align? true)  ; default
```

#### Measure Both Backends

```clojure
(defn compare-backends [a b]
  (let [cpu-time (time (dispatch/with-backend :cpu
                         (dispatch/auto-mmul a b)))
        gpu-time (time (dispatch/with-backend :gpu
                         (dispatch/auto-mmul a b)))]
    {:cpu-ms cpu-time
     :gpu-ms gpu-time
     :speedup (/ cpu-time gpu-time)}))
```

---

## G. Fallback Behavior

### How Automatic Fallback Works

When a GPU operation fails or is unavailable, MetalMatrix automatically falls back to CPU:

```clojure
;; GPU operation attempts:
;; 1. Check if Metal is available
;; 2. Check if matrix size exceeds threshold
;; 3. Try GPU operation
;; 4. On failure, fall back to CPU
```

### Enable Fallback Logging

```clojure
(binding [dispatch/*log-fallback* true]
  (dispatch/auto-mmul a b))
;; If fallback occurs, prints:
;; "Warning: :mmul falling back to CPU: <reason>"
```

### Force Specific Backend

```clojure
;; Force GPU (throws if unavailable)
(dispatch/with-backend :gpu
  (dispatch/auto-mmul a b))

;; Force CPU
(dispatch/with-backend :cpu
  (dispatch/auto-mmul a b))

;; Auto (default)
(dispatch/with-backend :auto
  (dispatch/auto-mmul a b))
```

### Debugging Dispatch Decisions

```clojure
;; Before operation, check what will happen
(dispatch/operation-will-transfer? m1 m2 :mmul)
;; => {:will-transfer true
;;     :reason "matrices on different devices"
;;     :m1-location :cpu
;;     :m2-location :gpu}

;; Get dispatch info
(dispatch/auto-mmul-info a b)
;; => {:operation :mmul
;;     :a-shape [100 200]
;;     :b-shape [200 50]
;;     :selected-backend :gpu
;;     :threshold 5000
;;     ...}
```

### Implement Custom Fallback

```clojure
(defn safe-gpu-mmul [a b]
  (try
    (dispatch/with-backend :gpu
      (dispatch/auto-mmul a b))
    (catch Exception e
      (println "GPU failed, using CPU:" (.getMessage e))
      (dispatch/with-backend :cpu
        (dispatch/auto-mmul a b)))))
```

---

## H. Buffer Pool Issues

### Pool Not Returning Buffers

#### Symptoms
- Pool stats show high buffer count
- `hit-rate` is low despite repeated operations

#### Diagnosis

```clojure
(pool/pool-stats)
;; Check hit-rate, should be > 0.8 for good reuse
```

#### Solutions

```clojure
;; Ensure using pooled creation
(metal/zeros 100 100 :use-pool? true)

;; Buffers auto-return when matrices are garbage collected
;; Force GC to return buffers
(System/gc)
(Thread/sleep 100)
(pool/pool-stats)
```

### High Memory Usage from Pool

#### Symptoms
- `:total-bytes` in pool-stats very high
- System memory pressure

#### Solutions

```clojure
;; Reduce pool limits
(pool/configure-pool!
  :max-pool-size-bytes (* 128 1024 1024)  ; 128MB max
  :max-buffers-per-size 4)

;; Clear pool
(pool/clear-pool!)

;; Force cleanup of expired buffers
(pool/start-cleanup-thread! 10000)  ; More frequent
```

### Cleanup Not Working

#### Symptoms
- Buffer count grows continuously
- Memory not reclaimed

#### Diagnosis

```clojure
;; Check if cleanup thread is running
(pool/cleanup-thread-running?)
;; => true/false

;; Check buffer TTL
pool/*buffer-ttl-ms*
;; => 30000 (30 seconds default)
```

#### Solutions

```clojure
;; Start cleanup thread if not running
(pool/start-cleanup-thread! 30000)

;; Reduce TTL for faster cleanup
(pool/configure-pool! :buffer-ttl-ms 10000)

;; Manual cleanup
(pool/clear-pool!)
```

### Pool Statistics Explained

```clojure
(pool/pool-stats)
;; => {:total-bytes 1234567      ; Total memory in pool
;;     :bucket-count 8           ; Number of size buckets
;;     :buffer-count 24          ; Total buffers pooled
;;     :buffers-by-size {4096 3, 8192 5, ...}  ; Per-bucket counts
;;     :memory-by-size {4096 12288, ...}       ; Per-bucket memory
;;     :hit-rate 0.95            ; Cache hit rate (0-1)
;;     :hits 950                 ; Successful pool acquisitions
;;     :misses 50                ; New buffer allocations
;;     :evictions 10             ; Buffers removed by cleanup
;;     :releases 900}            ; Buffers returned to pool
```

---

## I. Concurrency Issues

### Thread Safety Considerations

MetalMatrix is designed for multi-threaded use with these caveats:

1. **Device/Queue**: Cached globally, thread-safe to access
2. **Command Queue**: Shared queue, operations serialized
3. **Buffer Pool**: Thread-safe with atomic operations
4. **Individual Matrices**: Not thread-safe for mutation

### Command Queue Contention

#### Symptoms
- Slow performance under concurrent load
- Operations appear to serialize

#### Solutions

```clojure
;; For truly parallel GPU work, use async operations
(let [futures [(dispatch/async-mmul a1 b1)
               (dispatch/async-mmul a2 b2)
               (dispatch/async-mmul a3 b3)]]
  (dispatch/await-all futures))
```

### Async Operations Not Completing

#### Symptoms
- Futures never return
- `deref` hangs

#### Diagnosis

```clojure
;; Check if GPU has pending work
(dispatch/gpu-busy?)
;; => true (operations pending)

;; Force sync
(dispatch/sync!)
```

#### Solutions

```clojure
;; Use timeout when dereferencing
(deref gpu-future 5000 :timeout)

;; Force synchronization
(dispatch/sync!)
```

### Thread-Safe Pattern

```clojure
;; Good: Each thread works with its own matrices
(defn thread-safe-compute [data]
  (let [local-matrix (transfer/to-metal data)]
    ;; Process locally
    (clojure.core.matrix/mmul local-matrix local-matrix)))

;; Bad: Shared mutable matrix
(def shared-matrix (atom nil))

(defn unsafe-compute []
  ;; Don't mutate shared matrices concurrently
  (swap! shared-matrix #(clojure.core.matrix/add % 1)))
```

---

## J. Shader Compilation Errors

### Missing .metallib File

#### Symptoms

```clojure
(require '[metalmatrix.metal.shaders :as shaders])
(shaders/load-shader-library device)
;; Throws: "Shader library not found at resources/metal/matrix_ops.metallib"
```

#### Solutions

```bash
# Compile shaders
cd /path/to/metalmatrix
./scripts/compile-metal.sh

# Or manually:
xcrun -sdk macosx metal -c src/metal/matrix_ops.metal -o matrix_ops.air
xcrun -sdk macosx metallib matrix_ops.air -o resources/metal/matrix_ops.metallib
```

### Shader Loading Failures

#### Symptoms

```clojure
(shaders/load-shader-library device)
;; Returns nil or throws exception
```

#### Diagnosis

```clojure
;; Check if library file exists
(require '[clojure.java.io :as io])
(io/resource "metal/matrix_ops.metallib")
;; Should return URL, not nil
```

#### Solutions

```clojure
;; Reset library cache
(shaders/reset-library-cache!)

;; Try loading again
(shaders/load-shader-library device)
```

### Recompile Shaders

If you've modified Metal shader source:

```bash
# From project root
./scripts/compile-metal.sh

# Verify compilation
ls -la resources/metal/matrix_ops.metallib
```

### Verify Shader Functions

```clojure
;; List available kernels
shaders/all-kernel-names
;; => #{"matrix_add_float" "matrix_scale_float" ...}

;; Try getting a specific kernel
(let [lib (shaders/load-shader-library device)]
  (shaders/get-kernel lib "matrix_add_float"))
```

---

## Diagnostic Tools

### metal-available?

Checks if Metal framework is accessible:

```clojure
(dispatch/metal-available?)
;; => true/false
```

### get-device-info

Returns GPU device information:

```clojure
(dispatch/get-device-info)
;; => {:name "Apple M1 Pro"
;;     :max-buffer-length 17179869184
;;     :recommended-max-working-set 22906675200}
```

### pool-stats

Returns buffer pool statistics:

```clojure
(pool/pool-stats)
;; => {:total-bytes ...
;;     :buffer-count ...
;;     :hit-rate ...}
```

### transfer-info

Analyzes what a transfer would involve:

```clojure
(transfer/transfer-info matrix :metal)
;; => {:source-location :cpu
;;     :destination :metal
;;     :needs-transfer true
;;     :precision-change true
;;     :bytes-to-transfer 40000}
```

### operation-will-transfer?

Predicts if operation will require data transfer:

```clojure
(dispatch/operation-will-transfer? m1 m2 :mmul)
;; => {:will-transfer true/false
;;     :reason "..."
;;     :m1-location :cpu/:gpu
;;     :m2-location :cpu/:gpu}
```

### dispatch-info

Returns detailed dispatch decision info:

```clojure
(dispatch/dispatch-info 100 100 :gemm)
;; => {:elements 10000
;;     :operation :gemm
;;     :effective-threshold 5000
;;     :selected-backend :gpu
;;     :forced-backend nil
;;     :metal-available true
;;     :has-device true
;;     :has-queue true}
```

### backend-stats

Returns overall backend statistics:

```clojure
(dispatch/backend-stats)
;; => {:metal-available true
;;     :current-threshold 10000
;;     :device-name "Apple M1 Pro"
;;     ...}
```

---

## Logging and Debugging

### Enable Verbose Logging

```clojure
;; Enable fallback logging
(alter-var-root #'dispatch/*log-fallback* (constantly true))

;; Enable precision warnings
(alter-var-root #'transfer/*warn-on-precision-loss* (constantly true))
```

### Trace GPU Operations

```clojure
(defn trace-gpu-op [op-name op-fn & args]
  (println "Starting GPU operation:" op-name)
  (let [start (System/nanoTime)
        result (apply op-fn args)
        elapsed-ms (/ (- (System/nanoTime) start) 1e6)]
    (println "Completed" op-name "in" elapsed-ms "ms")
    result))

;; Usage
(trace-gpu-op :mmul dispatch/auto-mmul a b)
```

### System Console Logs

1. Open Console.app
2. Filter for: `Metal`, `GPU`, `MTL`
3. Look for error messages from:
   - `com.apple.Metal`
   - `MetalDevice`
   - `MTLCommandBuffer`

### Debug Function Decorator

```clojure
(defmacro with-gpu-debug [& body]
  `(binding [dispatch/*log-fallback* true
             transfer/*warn-on-precision-loss* true]
     (let [start# (System/nanoTime)
           device-before# (some? (dispatch/get-device))
           pool-before# (:buffer-count (pool/pool-stats))]
       (try
         (let [result# (do ~@body)]
           (println "GPU Debug Report:")
           (println "  Device available:" device-before#)
           (println "  Pool buffers before:" pool-before#)
           (println "  Pool buffers after:" (:buffer-count (pool/pool-stats)))
           (println "  Elapsed ms:" (/ (- (System/nanoTime) start#) 1e6))
           result#)
         (catch Exception e#
           (println "GPU operation failed:" (.getMessage e#))
           (throw e#))))))

;; Usage
(with-gpu-debug
  (dispatch/auto-mmul large-a large-b))
```

---

## Environment Checks

### Pre-Flight Checklist

```clojure
(defn metal-preflight-check []
  (println "=== MetalMatrix Pre-Flight Check ===\n")

  ;; 1. Java version
  (let [java-version (System/getProperty "java.version")]
    (println "1. Java Version:" java-version)
    (println "   Status:" (if (>= (parse-long (first (clojure.string/split java-version #"\."))) 21)
                            "OK" "FAIL - Requires Java 21+")))

  ;; 2. Metal availability
  (let [available? (dispatch/metal-available?)]
    (println "\n2. Metal Available:" available?)
    (println "   Status:" (if available? "OK" "FAIL")))

  ;; 3. Device
  (let [device (dispatch/get-device)]
    (println "\n3. Metal Device:" (if device "Initialized" "nil"))
    (println "   Status:" (if device "OK" "FAIL")))

  ;; 4. Queue
  (let [queue (dispatch/get-queue)]
    (println "\n4. Command Queue:" (if queue "Initialized" "nil"))
    (println "   Status:" (if queue "OK" "FAIL")))

  ;; 5. Device info
  (when-let [info (dispatch/get-device-info)]
    (println "\n5. Device Info:")
    (println "   Name:" (:name info))
    (println "   Max Buffer:" (format "%.2f GB" (/ (:max-buffer-length info) 1024.0 1024.0 1024.0)))
    (println "   Working Set:" (format "%.2f GB" (/ (:recommended-max-working-set info) 1024.0 1024.0 1024.0))))

  ;; 6. Shader library
  (println "\n6. Shader Library:")
  (try
    (let [lib (shaders/load-shader-library (dispatch/get-device))]
      (println "   Status:" (if lib "OK" "FAIL")))
    (catch Exception e
      (println "   Status: FAIL -" (.getMessage e))))

  ;; 7. Pool status
  (let [stats (pool/pool-stats)]
    (println "\n7. Buffer Pool:")
    (println "   Total Bytes:" (:total-bytes stats))
    (println "   Buffer Count:" (:buffer-count stats))
    (println "   Hit Rate:" (format "%.2f%%" (* 100 (:hit-rate stats)))))

  (println "\n=== Check Complete ==="))

(metal-preflight-check)
```

### System Requirements Script

```bash
#!/bin/bash
echo "=== MetalMatrix System Check ==="

# macOS version
echo -n "macOS Version: "
sw_vers -productVersion

# Metal support
echo -n "Metal Support: "
system_profiler SPDisplaysDataType 2>/dev/null | grep -q "Metal" && echo "Yes" || echo "No"

# Java version
echo -n "Java Version: "
java -version 2>&1 | head -1

# Shader library
echo -n "Shader Library: "
if [ -f "resources/metal/matrix_ops.metallib" ]; then
    echo "Found"
else
    echo "Missing"
fi

echo "=== Check Complete ==="
```

### Health Check Function

```clojure
(defn metal-health-check
  "Returns :healthy, :degraded, or :failed with details"
  []
  (let [checks {:metal-available (dispatch/metal-available?)
                :device-ok (some? (dispatch/get-device))
                :queue-ok (some? (dispatch/get-queue))
                :shader-ok (try
                             (some? (shaders/load-shader-library
                                      (dispatch/get-device)))
                             (catch Exception _ false))
                :pool-ok (try
                           (pool/pool-stats)
                           true
                           (catch Exception _ false))}
        all-pass? (every? true? (vals checks))
        any-pass? (some true? (vals checks))]
    {:status (cond all-pass? :healthy
                   any-pass? :degraded
                   :else :failed)
     :checks checks}))

(metal-health-check)
;; => {:status :healthy
;;     :checks {:metal-available true
;;              :device-ok true
;;              :queue-ok true
;;              :shader-ok true
;;              :pool-ok true}}
```

---

## Reporting Issues

### What Information to Include

When reporting an issue, include:

1. **Environment Info**
   ```clojure
   (defn environment-report []
     {:os (System/getProperty "os.name")
      :os-version (System/getProperty "os.version")
      :java-version (System/getProperty "java.version")
      :java-vendor (System/getProperty "java.vendor")
      :metal-available (dispatch/metal-available?)
      :device-info (dispatch/get-device-info)
      :pool-stats (pool/pool-stats)})

   (environment-report)
   ```

2. **Error Message and Stack Trace**
   ```clojure
   (try
     ;; Your failing code
     (catch Exception e
       (println "Error:" (.getMessage e))
       (.printStackTrace e)))
   ```

3. **Minimal Reproduction Code**
   ```clojure
   ;; Minimal example that reproduces the issue
   (require '[metalmatrix.dispatch :as dispatch])
   (dispatch/auto-mmul [[1 2] [3 4]] [[5 6] [7 8]])
   ```

4. **Expected vs Actual Behavior**

### Create Minimal Reproduction

```clojure
;; Template for bug report
(ns bug-report
  (:require [metalmatrix.dispatch :as dispatch]
            [metalmatrix.impl.metal :as metal]
            [metalmatrix.transfer :as transfer]))

;; 1. Setup
(def device (dispatch/get-device))
(def queue (dispatch/get-queue))

;; 2. Input data
(def input-a [[1.0 2.0] [3.0 4.0]])
(def input-b [[5.0 6.0] [7.0 8.0]])

;; 3. Expected result
(def expected [[19.0 22.0] [43.0 50.0]])

;; 4. Actual result
(def actual (dispatch/auto-mmul input-a input-b))

;; 5. Comparison
(println "Expected:" expected)
(println "Actual:" actual)
(println "Match:" (= expected actual))
```

### Issue Template

```markdown
## Environment
- macOS version:
- Java version:
- MetalMatrix version/commit:
- GPU:

## Description
[Clear description of the issue]

## Steps to Reproduce
1.
2.
3.

## Expected Behavior
[What you expected to happen]

## Actual Behavior
[What actually happened]

## Error Output
```
[Paste error messages and stack traces here]
```

## Minimal Reproduction
```clojure
;; Paste minimal code that reproduces the issue
```

## Additional Context
[Any other relevant information]
```
