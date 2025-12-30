(ns metalmatrix.metal.shaders-test
  "Tests for Metal shader loading, compute pipeline creation, and kernel dispatch.

   Tests loading compiled Metal shader libraries, retrieving kernel functions,
   creating compute pipelines, and executing GPU kernels.
   All tests skip gracefully if Metal is not available."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.metal.shaders :as shaders]
            [metalmatrix.metal.memory :as memory]
            [clojure.java.io :as io])
  (:import [mm.metal MetalDevice]
           [java.lang.foreign MemorySegment]))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(def ^:dynamic *device* nil)
(def ^:dynamic *queue* nil)

(defn with-metal-device
  "Test fixture that creates a Metal device and command queue for tests.
   Skips tests if Metal is not available."
  [f]
  (if (MetalDevice/isMetalAvailable)
    (let [device (MetalDevice/getDefaultDevice)
          queue (MetalDevice/createCommandQueue device)]
      (binding [*device* device
                *queue* queue]
        ;; Reset caches before each test run
        (shaders/reset-library-cache!)
        (f)))
    (do
      (println "SKIPPING shader tests - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Kernel Name Constants Tests
;; =============================================================================

(deftest kernel-name-sets-test
  (testing "Float32 kernel names are defined"
    (is (= 13 (count shaders/float32-kernels))
        "Should have 13 float32 kernels")
    (is (contains? shaders/float32-kernels "matrix_add"))
    (is (contains? shaders/float32-kernels "matrix_sub"))
    (is (contains? shaders/float32-kernels "matrix_mul_elementwise"))
    (is (contains? shaders/float32-kernels "matrix_div"))
    (is (contains? shaders/float32-kernels "matrix_scale"))
    (is (contains? shaders/float32-kernels "matrix_add_scalar"))
    (is (contains? shaders/float32-kernels "matrix_negate"))
    (is (contains? shaders/float32-kernels "matrix_abs"))
    (is (contains? shaders/float32-kernels "matrix_sqrt"))
    (is (contains? shaders/float32-kernels "matrix_exp"))
    (is (contains? shaders/float32-kernels "matrix_log"))
    (is (contains? shaders/float32-kernels "matrix_pow"))
    (is (contains? shaders/float32-kernels "matrix_clamp")))

  (testing "Float16 kernel names are defined"
    (is (= 13 (count shaders/float16-kernels))
        "Should have 13 float16 kernels")
    (is (contains? shaders/float16-kernels "matrix_add_half"))
    (is (contains? shaders/float16-kernels "matrix_sub_half"))
    (is (contains? shaders/float16-kernels "matrix_clamp_half")))

  (testing "All kernels combined"
    (is (= 26 (count shaders/all-kernel-names))
        "Should have 26 total kernels")))

;; =============================================================================
;; Resource Loading Tests
;; =============================================================================

(deftest shader-resource-exists-test
  (testing "Compiled metallib resource exists on classpath"
    (let [resource (io/resource "metal/matrix_ops.metallib")]
      (is (some? resource) "metallib resource should be on classpath")
      (when resource
        (is (string? (.getPath resource)))))))

;; =============================================================================
;; Library Loading Tests
;; =============================================================================

(deftest load-shader-library-test
  (when *device*
    (testing "Load shader library successfully"
      (let [lib (shaders/load-shader-library *device*)]
        (is (some? lib) "Should return a library")
        (is (instance? MemorySegment lib))
        (is (not (.equals lib MemorySegment/NULL))
            "Library should not be NULL")))

    (testing "Library is cached"
      (let [lib1 (shaders/load-shader-library *device*)
            lib2 (shaders/load-shader-library *device*)]
        (is (identical? lib1 lib2)
            "Same library instance should be returned")))))

(deftest reset-library-cache-test
  (when *device*
    (testing "Cache reset allows reloading"
      (let [lib1 (shaders/load-shader-library *device*)]
        (shaders/reset-library-cache!)
        (let [lib2 (shaders/load-shader-library *device*)]
          (is (some? lib2))
          ;; Note: lib1 and lib2 may or may not be identical after reload
          ;; depending on OS memory management
          )))))

;; =============================================================================
;; Kernel Function Retrieval Tests
;; =============================================================================

(deftest get-kernel-test
  (when *device*
    (let [lib (shaders/load-shader-library *device*)]
      (testing "Get a valid kernel function"
        (let [func (shaders/get-kernel lib "matrix_add")]
          (is (some? func) "Should return a function")
          (is (instance? MemorySegment func))
          (is (not (.equals func MemorySegment/NULL))
              "Function should not be NULL")))

      (testing "Get kernel with invalid name throws"
        (is (thrown-with-msg? clojure.lang.ExceptionInfo
                              #"Kernel function not found"
                              (shaders/get-kernel lib "nonexistent_kernel")))))))

(deftest get-all-kernels-test
  (when *device*
    (let [lib (shaders/load-shader-library *device*)]
      (testing "All 26 kernels can be retrieved"
        (doseq [kernel-name shaders/all-kernel-names]
          (let [func (shaders/get-kernel lib kernel-name)]
            (is (some? func)
                (str "Kernel " kernel-name " should exist"))
            (is (not (.equals func MemorySegment/NULL))
                (str "Kernel " kernel-name " should not be NULL"))))))))

;; =============================================================================
;; Pipeline Creation Tests
;; =============================================================================

(deftest create-pipeline-test
  (when *device*
    (let [lib (shaders/load-shader-library *device*)
          func (shaders/get-kernel lib "matrix_add")]
      (testing "Create compute pipeline from function"
        (let [pipeline (shaders/create-pipeline *device* func)]
          (is (some? pipeline) "Should return a pipeline")
          (is (instance? MemorySegment pipeline))
          (is (not (.equals pipeline MemorySegment/NULL))
              "Pipeline should not be NULL"))))))

(deftest get-pipeline-cached-test
  (when *device*
    (testing "get-pipeline returns cached pipeline"
      (let [pipeline1 (shaders/get-pipeline *device* "matrix_add")
            pipeline2 (shaders/get-pipeline *device* "matrix_add")]
        (is (identical? pipeline1 pipeline2)
            "Same pipeline instance should be returned")))

    (testing "get-pipeline works for different kernels"
      (let [add-pipeline (shaders/get-pipeline *device* "matrix_add")
            sub-pipeline (shaders/get-pipeline *device* "matrix_sub")]
        (is (not (identical? add-pipeline sub-pipeline))
            "Different kernels should have different pipelines")))))

;; =============================================================================
;; Pipeline Properties Tests
;; =============================================================================

(deftest pipeline-properties-test
  (when *device*
    (let [pipeline (shaders/get-pipeline *device* "matrix_add")]
      (testing "max-threads-per-threadgroup is reasonable"
        (let [max-threads (shaders/max-threads-per-threadgroup pipeline)]
          (is (pos? max-threads) "Should be positive")
          (is (<= 64 max-threads) "Should be at least 64")
          (is (<= max-threads 1024) "Should not exceed 1024")))

      (testing "thread-execution-width is reasonable"
        (let [width (shaders/thread-execution-width pipeline)]
          (is (pos? width) "Should be positive")
          ;; Apple Silicon typically uses 32
          (is (#{8 16 32 64} width)
              "Should be a typical SIMD width"))))))

;; =============================================================================
;; Compute Encoder Tests
;; =============================================================================

(deftest compute-encoder-test
  (when *device*
    (let [cmd-queue (MetalDevice/createCommandQueue *device*)
          cmd-buffer (MetalDevice/createCommandBuffer cmd-queue)]
      (testing "Create compute command encoder"
        (let [encoder (shaders/create-compute-encoder cmd-buffer)]
          (is (some? encoder) "Should return an encoder")
          (is (instance? MemorySegment encoder))
          (is (not (.equals encoder MemorySegment/NULL))
              "Encoder should not be NULL")
          ;; Clean up
          (shaders/end-encoding! encoder))))))

(deftest set-pipeline-test
  (when *device*
    (let [cmd-queue (MetalDevice/createCommandQueue *device*)
          cmd-buffer (MetalDevice/createCommandBuffer cmd-queue)
          encoder (shaders/create-compute-encoder cmd-buffer)
          pipeline (shaders/get-pipeline *device* "matrix_add")]
      (testing "Set pipeline on encoder does not throw"
        (is (nil? (shaders/set-pipeline! encoder pipeline))
            "set-pipeline! should return nil"))
      (shaders/end-encoding! encoder))))

(deftest set-buffer-test
  (when *device*
    (let [cmd-queue (MetalDevice/createCommandQueue *device*)
          cmd-buffer (MetalDevice/createCommandBuffer cmd-queue)
          encoder (shaders/create-compute-encoder cmd-buffer)
          pipeline (shaders/get-pipeline *device* "matrix_add")
          buffer (memory/create-shared-buffer *device* 1024)]
      (testing "Set buffer on encoder does not throw"
        (shaders/set-pipeline! encoder pipeline)
        (is (nil? (shaders/set-buffer! encoder buffer 0 0))
            "set-buffer! should return nil"))
      (shaders/end-encoding! encoder))))

;; =============================================================================
;; Integration Test: Full Dispatch Flow
;; =============================================================================

(deftest full-dispatch-flow-test
  (when *device*
    (let [element-count 1024
          float-bytes (* element-count 4)
          ;; Create buffers
          buffer-a (memory/create-shared-buffer *device* float-bytes)
          buffer-b (memory/create-shared-buffer *device* float-bytes)
          buffer-c (memory/create-shared-buffer *device* float-bytes)
          ;; Get pipeline
          pipeline (shaders/get-pipeline *device* "matrix_add")
          ;; Create command infrastructure
          cmd-queue (MetalDevice/createCommandQueue *device*)
          cmd-buffer (MetalDevice/createCommandBuffer cmd-queue)
          encoder (shaders/create-compute-encoder cmd-buffer)]

      (testing "Full dispatch flow completes without error"
        ;; Set up encoder
        (shaders/set-pipeline! encoder pipeline)
        (shaders/set-buffer! encoder buffer-a 0 0)
        (shaders/set-buffer! encoder buffer-b 0 1)
        (shaders/set-buffer! encoder buffer-c 0 2)

        ;; Dispatch
        (is (nil? (shaders/dispatch-1d! encoder pipeline element-count))
            "dispatch-1d! should return nil")

        ;; End encoding
        (shaders/end-encoding! encoder)

        ;; Commit and wait
        (MetalDevice/commitCommandBuffer cmd-buffer)
        (MetalDevice/waitUntilCompleted cmd-buffer)

        ;; Check status
        (let [status (MetalDevice/getCommandBufferStatus cmd-buffer)]
          (is (= MetalDevice/MTLCommandBufferStatusCompleted status)
              "Command buffer should complete successfully"))))))

;; =============================================================================
;; Thread Group Sizing Tests
;; =============================================================================

(deftest optimal-thread-groups-test
  (when *device*
    (let [pipeline (shaders/get-pipeline *device* "matrix_add")]
      (testing "optimal-thread-groups returns valid configuration"
        (let [result (shaders/optimal-thread-groups pipeline 1024)]
          (is (map? result))
          (is (contains? result :threads-per-group))
          (is (contains? result :thread-groups-per-grid))
          (is (pos? (:threads-per-group result)))
          (is (pos? (:thread-groups-per-grid result)))))

      (testing "Configuration covers all elements"
        (doseq [n [1 17 64 65 128 256 1000 1024 10000]]
          (let [{:keys [threads-per-group thread-groups-per-grid]}
                (shaders/optimal-thread-groups pipeline n)]
            (is (>= (* threads-per-group thread-groups-per-grid) n)
                (format "Thread config should cover all %d elements" n))))))))

;; =============================================================================
;; High-Level Kernel Dispatch Tests
;; =============================================================================

(defn- create-test-buffers
  "Create input and output buffers for testing with given data."
  [n & input-data-seqs]
  (let [float-bytes (* n 4)]
    (into
     [(memory/create-shared-buffer *device* float-bytes)]  ; output buffer
     (for [data input-data-seqs]
       (memory/create-buffer-from-floats *device* data)))))

(defn- get-gpu-results
  "Read float results from a GPU buffer."
  [buffer n]
  (memory/copy-floats-from-gpu buffer n))

(defn- floats-equal?
  "Compare float arrays with tolerance for floating point errors."
  [expected actual tolerance]
  (and (= (count expected) (count actual))
       (every? true?
               (map (fn [e a]
                      (< (Math/abs (- (double e) (double a))) tolerance))
                    expected actual))))

;; =============================================================================
;; GPU Add Tests
;; =============================================================================

(deftest gpu-add-test
  (when (and *device* *queue*)
    (testing "gpu-add! with aligned size (64 elements)"
      (let [n 64
            a-data (float-array (range n))
            b-data (float-array (repeat n 1.0))
            expected (float-array (map #(+ % 1.0) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-add! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "gpu-add! with non-aligned size (17 elements)"
      (let [n 17
            a-data (float-array (repeat n 2.5))
            b-data (float-array (repeat n 3.5))
            expected (float-array (repeat n 6.0))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-add! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "gpu-add! with large non-aligned size (1000 elements)"
      (let [n 1000
            a-data (float-array (repeatedly n #(rand)))
            b-data (float-array (repeatedly n #(rand)))
            expected (float-array (map + (seq a-data) (seq b-data)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-add! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "gpu-add! with single element"
      (let [n 1
            a-data (float-array [5.0])
            b-data (float-array [3.0])
            expected (float-array [8.0])
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-add! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; GPU Sub Tests
;; =============================================================================

(deftest gpu-sub-test
  (when (and *device* *queue*)
    (testing "gpu-sub! computes A - B correctly"
      (let [n 64
            a-data (float-array (range n))
            b-data (float-array (repeat n 10.0))
            expected (float-array (map #(- % 10.0) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-sub! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "gpu-sub! with non-aligned size (129 elements)"
      (let [n 129
            a-data (float-array (repeat n 100.0))
            b-data (float-array (range n))
            expected (float-array (map #(- 100.0 %) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-sub! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; GPU Mul Tests
;; =============================================================================

(deftest gpu-mul-test
  (when (and *device* *queue*)
    (testing "gpu-mul! computes element-wise multiplication"
      (let [n 256
            a-data (float-array (range n))
            b-data (float-array (repeat n 2.0))
            expected (float-array (map #(* % 2.0) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-mul! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "gpu-mul! with non-aligned size (65 elements)"
      (let [n 65
            a-data (float-array (repeat n 3.0))
            b-data (float-array (repeat n 4.0))
            expected (float-array (repeat n 12.0))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-mul! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; GPU Div Tests
;; =============================================================================

(deftest gpu-div-test
  (when (and *device* *queue*)
    (testing "gpu-div! computes element-wise division"
      (let [n 128
            a-data (float-array (map #(float (* % 10)) (range 1 (inc n))))
            b-data (float-array (repeat n 2.0))
            expected (float-array (map #(float (* % 5)) (range 1 (inc n))))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-div! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-4)))))))

;; =============================================================================
;; GPU Scale Tests
;; =============================================================================

(deftest gpu-scale-test
  (when (and *device* *queue*)
    (testing "gpu-scale! multiplies by scalar"
      (let [n 1024
            alpha 3.5
            a-data (float-array (range n))
            expected (float-array (map #(* % alpha) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-scale! *device* *queue* buf-a buf-b alpha n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-4)))))

    (testing "gpu-scale! with zero scalar"
      (let [n 64
            alpha 0.0
            a-data (float-array (range n))
            expected (float-array (repeat n 0.0))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-scale! *device* *queue* buf-a buf-b alpha n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "gpu-scale! with negative scalar"
      (let [n 17
            alpha -2.0
            a-data (float-array (repeat n 5.0))
            expected (float-array (repeat n -10.0))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-scale! *device* *queue* buf-a buf-b alpha n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; GPU Negate Tests
;; =============================================================================

(deftest gpu-negate-test
  (when (and *device* *queue*)
    (testing "gpu-negate! negates all elements"
      (let [n 256
            a-data (float-array (range -50 50))
            expected (float-array (map - (range -50 50)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-negate! *device* *queue* buf-a buf-b (count a-data))))
        (let [result (get-gpu-results buf-b (count a-data))]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; GPU Sqrt Tests
;; =============================================================================

(deftest gpu-sqrt-test
  (when (and *device* *queue*)
    (testing "gpu-sqrt! computes square roots"
      (let [n 64
            a-data (float-array (map #(* % %) (range n)))  ; 0, 1, 4, 9, 16, ...
            expected (float-array (range n))               ; 0, 1, 2, 3, 4, ...
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-sqrt! *device* *queue* buf-a buf-b n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-4)))))))

;; =============================================================================
;; GPU Exp Tests
;; =============================================================================

(deftest gpu-exp-test
  (when (and *device* *queue*)
    (testing "gpu-exp! computes exponentials"
      ;; Note: Using smaller values to avoid float precision issues
      ;; GPU float32 exp(x) diverges from double-precision Math/exp for larger x
      (let [n 5
            a-data (float-array (range n))
            expected (float-array (map #(float (Math/exp %)) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-exp! *device* *queue* buf-a buf-b n)))
        (let [result (get-gpu-results buf-b n)]
          ;; Looser tolerance for exponentials due to float32 precision limits
          (is (floats-equal? expected result 1e-2)))))))

;; =============================================================================
;; GPU Log Tests
;; =============================================================================

(deftest gpu-log-test
  (when (and *device* *queue*)
    (testing "gpu-log! computes natural logarithms"
      (let [n 10
            a-data (float-array (map #(Math/exp %) (range n)))
            expected (float-array (range n))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-log! *device* *queue* buf-a buf-b n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-3)))))))

;; =============================================================================
;; GPU Abs Tests
;; =============================================================================

(deftest gpu-abs-test
  (when (and *device* *queue*)
    (testing "gpu-abs! computes absolute values"
      (let [n 100
            a-data (float-array (range -50 50))
            expected (float-array (map #(Math/abs %) (range -50 50)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-abs! *device* *queue* buf-a buf-b n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; GPU Add-Scalar Tests
;; =============================================================================

(deftest gpu-add-scalar-test
  (when (and *device* *queue*)
    (testing "gpu-add-scalar! adds scalar to all elements"
      (let [n 128
            alpha 42.0
            a-data (float-array (range n))
            expected (float-array (map #(+ % alpha) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-add-scalar! *device* *queue* buf-a buf-b alpha n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-4)))))))

;; =============================================================================
;; GPU Pow Tests
;; =============================================================================

(deftest gpu-pow-test
  (when (and *device* *queue*)
    (testing "gpu-pow! computes element-wise powers"
      (let [n 10
            a-data (float-array (repeat n 2.0))
            b-data (float-array (range n))  ; 2^0, 2^1, 2^2, ...
            expected (float-array (map #(Math/pow 2.0 %) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-pow! *device* *queue* buf-a buf-b buf-c n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-3)))))))

;; =============================================================================
;; GPU Clamp Tests
;; =============================================================================

(deftest gpu-clamp-test
  (when (and *device* *queue*)
    (testing "gpu-clamp! clamps values to range"
      (let [n 100
            min-val 10.0
            max-val 90.0
            a-data (float-array (range n))
            expected (float-array (map #(min max-val (max min-val %)) (range n)))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/gpu-clamp! *device* *queue* buf-a buf-b min-val max-val n)))
        (let [result (get-gpu-results buf-b n)]
          (is (floats-equal? expected result 1e-5)))))))

;; =============================================================================
;; run-kernel! Tests
;; =============================================================================

(deftest run-kernel-test
  (when (and *device* *queue*)
    (testing "run-kernel! executes arbitrary kernel"
      (let [n 64
            a-data (float-array (repeat n 5.0))
            b-data (float-array (repeat n 3.0))
            expected (float-array (repeat n 8.0))
            buf-a (memory/create-buffer-from-floats *device* a-data)
            buf-b (memory/create-buffer-from-floats *device* b-data)
            buf-c (memory/create-shared-buffer *device* (* n 4))]
        (is (true? (shaders/run-kernel! "matrix_add" *device* *queue* [buf-a buf-b buf-c] n)))
        (let [result (get-gpu-results buf-c n)]
          (is (floats-equal? expected result 1e-5)))))

    (testing "run-kernel! throws for unknown kernel"
      (let [buf (memory/create-shared-buffer *device* 64)]
        (is (thrown-with-msg? clojure.lang.ExceptionInfo
                              #"Kernel function not found"
                              (shaders/run-kernel! "nonexistent_kernel" *device* *queue* [buf] 16)))))))
