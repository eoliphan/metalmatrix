(ns metalmatrix.dispatch-test
  "Tests for hybrid CPU/GPU dispatch logic.

   Tests verify:
   - Metal availability detection
   - Threshold-based backend selection
   - Operation-specific thresholds
   - with-backend and with-threshold macros
   - Device/queue caching
   - Fallback to CPU when GPU unavailable"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.dispatch :as dispatch])
  (:import [mm.metal MetalDevice]))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(defn reset-dispatch-state
  "Test fixture that resets dispatch state before each test."
  [f]
  (dispatch/reset-metal-cache!)
  (binding [dispatch/*gpu-threshold* 10000
            dispatch/*force-backend* nil]
    (f)))

(use-fixtures :each reset-dispatch-state)

;; =============================================================================
;; Metal Availability Tests
;; =============================================================================

(deftest metal-availability-test
  (testing "metal-available? returns a boolean"
    (let [available (dispatch/metal-available?)]
      (is (boolean? available)
          "metal-available? should return a boolean")))

  (testing "metal-available? result is consistent"
    (let [first-check (dispatch/metal-available?)
          second-check (dispatch/metal-available?)]
      (is (= first-check second-check)
          "metal-available? should return consistent results"))))

(deftest device-caching-test
  (testing "get-device returns nil when Metal unavailable or cached device"
    (let [device (dispatch/get-device)]
      (if (dispatch/metal-available?)
        (do
          (is (some? device)
              "get-device should return a device when Metal is available")
          ;; Second call should return the same cached device
          (is (identical? device (dispatch/get-device))
              "get-device should return cached device on subsequent calls"))
        (is (nil? device)
            "get-device should return nil when Metal is unavailable"))))

  (testing "get-queue returns nil when Metal unavailable or cached queue"
    (let [queue (dispatch/get-queue)]
      (if (dispatch/metal-available?)
        (do
          (is (some? queue)
              "get-queue should return a queue when Metal is available")
          ;; Second call should return the same cached queue
          (is (identical? queue (dispatch/get-queue))
              "get-queue should return cached queue on subsequent calls"))
        (is (nil? queue)
            "get-queue should return nil when Metal is unavailable")))))

(deftest reset-cache-test
  (testing "reset-metal-cache! clears all cached state"
    ;; Populate cache first
    (dispatch/metal-available?)
    (dispatch/get-device)
    (dispatch/get-queue)

    ;; Reset
    (dispatch/reset-metal-cache!)

    ;; Verify cache is cleared by checking that availability is re-checked
    ;; We can't directly test the atoms, but we can verify the function still works
    (is (boolean? (dispatch/metal-available?))
        "metal-available? should still work after cache reset")))

(deftest device-info-test
  (testing "get-device-info returns correct structure"
    (let [info (dispatch/get-device-info)]
      (if (dispatch/metal-available?)
        (do
          (is (map? info)
              "get-device-info should return a map")
          (is (contains? info :name)
              "Device info should contain :name")
          (is (contains? info :max-buffer-length)
              "Device info should contain :max-buffer-length")
          (is (contains? info :recommended-max-working-set)
              "Device info should contain :recommended-max-working-set")
          (is (string? (:name info))
              "Device name should be a string")
          (is (pos? (:max-buffer-length info))
              "Max buffer length should be positive"))
        (is (nil? info)
            "get-device-info should return nil when Metal unavailable")))))

;; =============================================================================
;; Threshold Configuration Tests
;; =============================================================================

(deftest threshold-configuration-test
  (testing "get-gpu-threshold returns current threshold"
    (is (= 10000 (dispatch/get-gpu-threshold))
        "Default threshold should be 10000"))

  (testing "set-gpu-threshold! API works"
    ;; Note: We're inside a dynamic binding from the fixture.
    ;; set-gpu-threshold! uses alter-var-root which changes the root value,
    ;; but the current thread's dynamic binding shadows it.
    ;; We verify the API works without error and returns the new value.
    (let [result (dispatch/set-gpu-threshold! 50000)]
      (is (= 50000 result)
          "set-gpu-threshold! should return the new value"))

    ;; Reset for other tests
    (dispatch/set-gpu-threshold! 10000)))

(deftest effective-threshold-test
  (testing "effective-threshold applies operation multipliers"
    ;; GEMM has 0.5 multiplier
    (is (= 5000 (dispatch/effective-threshold :gemm))
        "GEMM threshold should be half of default")

    ;; Default operations have 1.0 multiplier
    (is (= 10000 (dispatch/effective-threshold :add))
        "Add threshold should equal default")

    ;; Scale has 1.2 multiplier
    (is (= 12000 (dispatch/effective-threshold :scale))
        "Scale threshold should be 1.2x default")

    ;; Unknown operations use default
    (is (= 10000 (dispatch/effective-threshold :unknown))
        "Unknown operations should use default threshold")))

;; =============================================================================
;; Backend Selection Tests
;; =============================================================================

(deftest choose-backend-size-based-test
  (testing "choose-backend selects CPU for small matrices"
    (binding [dispatch/*force-backend* nil]
      ;; 50x50 = 2500 elements, below threshold
      (is (= :cpu (dispatch/choose-backend 50 50))
          "Small matrix should use CPU")))

  (testing "choose-backend selects GPU for large matrices when available"
    (binding [dispatch/*force-backend* nil]
      ;; 200x200 = 40000 elements, above threshold
      (let [backend (dispatch/choose-backend 200 200)]
        (if (dispatch/metal-available?)
          (is (= :gpu backend)
              "Large matrix should use GPU when Metal available")
          (is (= :cpu backend)
              "Large matrix should use CPU when Metal unavailable")))))

  (testing "choose-backend respects operation-specific thresholds"
    (binding [dispatch/*force-backend* nil]
      ;; 100x60 = 6000 elements
      ;; Above GEMM threshold (5000) but below default (10000)
      (let [gemm-backend (dispatch/choose-backend 100 60 :gemm)
            add-backend (dispatch/choose-backend 100 60 :add)]
        (if (dispatch/metal-available?)
          (do
            (is (= :gpu gemm-backend)
                "GEMM should use GPU at lower threshold")
            (is (= :cpu add-backend)
                "Add should use CPU below default threshold"))
          (do
            (is (= :cpu gemm-backend)
                "GEMM should use CPU when Metal unavailable")
            (is (= :cpu add-backend)
                "Add should use CPU when Metal unavailable")))))))

(deftest choose-backend-forced-test
  (testing "choose-backend respects *force-backend* :cpu"
    (binding [dispatch/*force-backend* :cpu]
      (is (= :cpu (dispatch/choose-backend 1000 1000))
          "Forced :cpu should override size-based selection")))

  (testing "choose-backend respects *force-backend* :gpu"
    (binding [dispatch/*force-backend* :gpu]
      (is (= :gpu (dispatch/choose-backend 10 10))
          "Forced :gpu should override size-based selection"))))

(deftest choose-backend-for-matrices-test
  (testing "choose-backend-for-matrices uses largest matrix"
    (binding [dispatch/*force-backend* nil]
      ;; Two matrices: 50x50 (2500) and 200x200 (40000)
      ;; Should use the larger one for decision
      (let [dims [[50 50] [200 200]]
            backend (dispatch/choose-backend-for-matrices dims :gemm)]
        (if (dispatch/metal-available?)
          (is (= :gpu backend)
              "Should use GPU based on largest matrix")
          (is (= :cpu backend)
              "Should use CPU when Metal unavailable"))))))

;; =============================================================================
;; Macro Tests
;; =============================================================================

(deftest with-backend-macro-test
  (testing "with-backend sets forced backend within scope"
    (is (= :cpu
           (dispatch/with-backend :cpu
             (dispatch/choose-backend 1000 1000)))
        "with-backend :cpu should force CPU selection")

    (is (= :gpu
           (dispatch/with-backend :gpu
             (dispatch/choose-backend 10 10)))
        "with-backend :gpu should force GPU selection"))

  (testing "with-backend restores original state after body"
    (is (nil? dispatch/*force-backend*)
        "*force-backend* should be nil before test")

    (dispatch/with-backend :cpu
      (is (= :cpu dispatch/*force-backend*)
          "*force-backend* should be :cpu inside with-backend"))

    (is (nil? dispatch/*force-backend*)
        "*force-backend* should be nil after with-backend")))

(deftest with-threshold-macro-test
  (testing "with-threshold sets threshold within scope"
    (is (= :cpu
           (dispatch/with-threshold 100000
             (dispatch/choose-backend 200 200)))
        "High threshold should force CPU for medium matrices"))

  (testing "with-threshold restores original state after body"
    (is (= 10000 dispatch/*gpu-threshold*)
        "*gpu-threshold* should be default before test")

    (dispatch/with-threshold 50000
      (is (= 50000 dispatch/*gpu-threshold*)
          "*gpu-threshold* should be 50000 inside with-threshold"))

    (is (= 10000 dispatch/*gpu-threshold*)
        "*gpu-threshold* should be restored after with-threshold")))

;; =============================================================================
;; Dispatch Info Tests
;; =============================================================================

(deftest dispatch-info-test
  (testing "dispatch-info returns complete information"
    (let [info (dispatch/dispatch-info 100 100 :gemm)]
      (is (map? info)
          "dispatch-info should return a map")
      (is (= 10000 (:elements info))
          "Elements should be rows * cols")
      (is (= :gemm (:operation info))
          "Operation should be :gemm")
      (is (= 5000 (:effective-threshold info))
          "Effective threshold should reflect operation multiplier")
      (is (contains? #{:cpu :gpu} (:selected-backend info))
          "Selected backend should be :cpu or :gpu")
      (is (contains? info :metal-available)
          "Should include Metal availability")
      (is (contains? info :has-device)
          "Should include device status")
      (is (contains? info :has-queue)
          "Should include queue status"))))

(deftest backend-stats-test
  (testing "backend-stats returns configuration information"
    (let [stats (dispatch/backend-stats)]
      (is (map? stats)
          "backend-stats should return a map")
      (is (= 10000 (:gpu-threshold stats))
          "Should include gpu-threshold")
      (is (nil? (:forced-backend stats))
          "Forced backend should be nil by default")
      (is (boolean? (:metal-available stats))
          "Should include Metal availability")
      (is (map? (:operation-thresholds stats))
          "Should include operation thresholds"))))

;; =============================================================================
;; Dispatched Operations Tests (Stubs)
;; =============================================================================

(deftest dispatch-gemm-stub-test
  (testing "dispatch-gemm returns dispatch information"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (dispatch/dispatch-gemm a b)]
      (is (map? result)
          "dispatch-gemm should return a map")
      (is (contains? #{:cpu :gpu} (:backend result))
          "Should indicate selected backend")
      (is (= :gemm (:operation result))
          "Operation should be :gemm")
      (is (= {:a [2 2] :b [2 2] :result [2 2]} (:dimensions result))
          "Should report matrix dimensions"))))

(deftest dispatch-add-stub-test
  (testing "dispatch-add returns dispatch information"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (dispatch/dispatch-add a b)]
      (is (map? result)
          "dispatch-add should return a map")
      (is (= :add (:operation result))
          "Operation should be :add")
      (is (= [2 2] (:dimensions result))
          "Should report matrix dimensions"))))

(deftest dispatch-scale-stub-test
  (testing "dispatch-scale returns dispatch information"
    (let [a [[1 2] [3 4]]
          result (dispatch/dispatch-scale a 2.0)]
      (is (map? result)
          "dispatch-scale should return a map")
      (is (= :scale (:operation result))
          "Operation should be :scale")
      (is (= 2.0 (:scalar result))
          "Should include scalar value"))))

;; =============================================================================
;; Batch Dispatch Tests
;; =============================================================================

(deftest batch-dispatch-test
  (testing "batch-dispatch considers total elements"
    (let [operations [{:op :add :dims [[50 50]] :args []}
                      {:op :add :dims [[50 50]] :args []}
                      {:op :add :dims [[50 50]] :args []}]]
      ;; 3 * 2500 = 7500 total elements
      ;; Batch threshold is 5000 (half of default)
      (let [result (dispatch/batch-dispatch operations)]
        (is (map? result)
            "batch-dispatch should return a map")
        (is (= 3 (:count result))
            "Should count operations")
        (is (= 7500 (:total-elements result))
            "Should sum total elements")
        (if (dispatch/metal-available?)
          (is (= :gpu (:backend result))
              "Batch should use GPU when total exceeds batch threshold")
          (is (= :cpu (:backend result))
              "Batch should use CPU when Metal unavailable")))))

  (testing "batch-dispatch respects forced backend"
    (binding [dispatch/*force-backend* :cpu]
      (let [operations [{:op :add :dims [[100 100]] :args []}]
            result (dispatch/batch-dispatch operations)]
        (is (= :cpu (:backend result))
            "Forced :cpu should override batch dispatch logic")))))

;; =============================================================================
;; Edge Cases
;; =============================================================================

(deftest edge-cases-test
  (testing "choose-backend handles single-element matrices"
    (is (= :cpu (dispatch/choose-backend 1 1))
        "1x1 matrix should use CPU"))

  (testing "choose-backend handles vectors"
    (is (= :cpu (dispatch/choose-backend 1 100))
        "Row vector should use CPU")
    (is (= :cpu (dispatch/choose-backend 100 1))
        "Column vector should use CPU"))

  (testing "choose-backend handles exact threshold"
    ;; Exactly at threshold (10000 elements)
    (let [backend (dispatch/choose-backend 100 100)]
      ;; At threshold, we use CPU (< not <=)
      (if (dispatch/metal-available?)
        (is (= :gpu backend)
            "Exactly at threshold should use GPU (>= threshold)")
        (is (= :cpu backend)
            "Should use CPU when Metal unavailable"))))

  (testing "choose-backend handles just below threshold"
    ;; 99x100 = 9900 elements, just below 10000
    (is (= :cpu (dispatch/choose-backend 99 100))
        "Just below threshold should use CPU")))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest dispatch-integration-test
  (testing "Full dispatch workflow"
    ;; Reset to clean state
    (dispatch/reset-metal-cache!)

    ;; Check system capabilities
    (let [stats (dispatch/backend-stats)]
      (is (map? stats))
      (println "Dispatch system stats:" (select-keys stats [:gpu-threshold :metal-available])))

    ;; Simulate operation dispatch
    (let [small-matrix-info (dispatch/dispatch-info 50 50 :add)
          large-matrix-info (dispatch/dispatch-info 200 200 :gemm)]

      (is (= :cpu (:selected-backend small-matrix-info))
          "Small matrices should dispatch to CPU")

      (if (dispatch/metal-available?)
        (is (= :gpu (:selected-backend large-matrix-info))
            "Large matrices should dispatch to GPU when available")
        (is (= :cpu (:selected-backend large-matrix-info))
            "Large matrices should dispatch to CPU when GPU unavailable"))

      (println "Small matrix dispatch:" (:selected-backend small-matrix-info))
      (println "Large matrix dispatch:" (:selected-backend large-matrix-info)))))

(deftest fallback-to-cpu-test
  (testing "System gracefully falls back to CPU when Metal unavailable"
    ;; Even if we force :gpu, choose-backend should validate Metal availability
    ;; when actually performing operations (not in the stub implementations)
    (let [info (dispatch/dispatch-info 200 200)]
      (is (or (and (dispatch/metal-available?) (= :gpu (:selected-backend info)))
              (and (not (dispatch/metal-available?)) (= :cpu (:selected-backend info))))
          "Dispatch should match Metal availability"))))

;; =============================================================================
;; Transparent Dispatch Operation Tests
;; =============================================================================

(deftest auto-mmul-small-matrix-test
  (testing "auto-mmul with small matrices uses CPU"
    ;; Small matrices (below threshold) should use CPU
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (dispatch/auto-mmul a b)]
      (is (vector? result)
          "Result should be a vector")
      (is (= 2 (count result))
          "Result should have 2 rows")
      (is (= 2 (count (first result)))
          "Result should have 2 columns")
      ;; Expected: [[1*5+2*7  1*6+2*8]  = [[19 22]
      ;;            [3*5+4*7  3*6+4*8]]    [43 50]]
      (is (== 19 (get-in result [0 0]))
          "Result [0,0] should be 19")
      (is (== 22 (get-in result [0 1]))
          "Result [0,1] should be 22")
      (is (== 43 (get-in result [1 0]))
          "Result [1,0] should be 43")
      (is (== 50 (get-in result [1 1]))
          "Result [1,1] should be 50"))))

(deftest auto-mmul-info-test
  (testing "auto-mmul-info returns dispatch information"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          info (dispatch/auto-mmul-info a b)]
      (is (map? info)
          "Info should be a map")
      (is (= :mmul (:operation info))
          "Operation should be :mmul")
      (is (= [2 2] (:a-shape info))
          "A shape should be [2 2]")
      (is (= [2 2] (:b-shape info))
          "B shape should be [2 2]")
      (is (= [2 2] (:result-shape info))
          "Result shape should be [2 2]")
      (is (= :cpu (:selected-backend info))
          "Small matrix should select CPU backend"))))

(deftest auto-mmul-large-matrix-dispatch-test
  (testing "auto-mmul with large matrices selects GPU when available"
    ;; Create matrices above GEMM threshold (5000 elements for GEMM)
    ;; 100x100 = 10000 elements, above GEMM threshold of 5000
    (let [rows 100
          cols 100
          info (dispatch/auto-mmul-info
                (vec (repeat rows (vec (repeat cols 1.0))))
                (vec (repeat cols (vec (repeat rows 1.0)))))]
      (if (dispatch/metal-available?)
        (is (= :gpu (:selected-backend info))
            "Large matrix should select GPU when Metal available")
        (is (= :cpu (:selected-backend info))
            "Large matrix should select CPU when Metal unavailable")))))

(deftest auto-add-test
  (testing "auto-add performs element-wise addition"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (dispatch/auto-add a b)]
      (is (vector? result)
          "Result should be a vector")
      (is (= [[6 8] [10 12]] result)
          "Result should be element-wise sum"))))

(deftest auto-scale-test
  (testing "auto-scale performs scalar multiplication"
    (let [a [[1 2] [3 4]]
          result (dispatch/auto-scale a 2.0)]
      (is (vector? result)
          "Result should be a vector")
      (is (= [[2.0 4.0] [6.0 8.0]] result)
          "Result should be scaled by 2"))))

(deftest auto-sub-test
  (testing "auto-sub performs element-wise subtraction"
    (let [a [[5 6] [7 8]]
          b [[1 2] [3 4]]
          result (dispatch/auto-sub a b)]
      (is (vector? result)
          "Result should be a vector")
      (is (= [[4 4] [4 4]] result)
          "Result should be element-wise difference"))))

(deftest auto-transpose-test
  (testing "auto-transpose transposes the matrix"
    (let [a [[1 2 3] [4 5 6]]
          result (dispatch/auto-transpose a)]
      (is (vector? result)
          "Result should be a vector")
      (is (= 3 (count result))
          "Transposed matrix should have 3 rows")
      (is (= 2 (count (first result)))
          "Transposed matrix should have 2 columns")
      (is (= [[1 4] [2 5] [3 6]] result)
          "Matrix should be transposed correctly"))))

(deftest with-backend-forced-cpu-test
  (testing "with-backend :cpu forces CPU path"
    (dispatch/with-backend :cpu
      (let [info (dispatch/auto-mmul-info
                  (vec (repeat 100 (vec (repeat 100 1.0))))
                  (vec (repeat 100 (vec (repeat 100 1.0)))))]
        (is (= :cpu (:selected-backend info))
            "Forced :cpu should override GPU selection")))))

(deftest with-backend-forced-gpu-test
  (testing "with-backend :gpu forces GPU path"
    (dispatch/with-backend :gpu
      (let [info (dispatch/auto-mmul-info [[1 2] [3 4]] [[5 6] [7 8]])]
        (is (= :gpu (:selected-backend info))
            "Forced :gpu should override CPU selection")))))

(deftest gpu-fallback-test
  (testing "GPU operations fall back to CPU on failure"
    ;; GPU add is not implemented, so it should fall back to CPU
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]]
      ;; Force GPU but expect fallback since gpu-add throws
      (dispatch/with-backend :gpu
        (let [result (dispatch/auto-add a b)]
          (is (= [[6 8] [10 12]] result)
              "Should fall back to CPU and produce correct result"))))))

(deftest gpu-scale-fallback-test
  (testing "GPU scale falls back to CPU"
    (let [a [[1 2] [3 4]]]
      (dispatch/with-backend :gpu
        (let [result (dispatch/auto-scale a 3.0)]
          (is (= [[3.0 6.0] [9.0 12.0]] result)
              "Should fall back to CPU and produce correct result"))))))

(deftest gpu-mmul-correctness-test
  (testing "GPU and CPU mmul produce same results"
    ;; Test that both backends produce the same result
    (let [a [[1 2 3] [4 5 6]]
          b [[7 8] [9 10] [11 12]]
          cpu-result (dispatch/with-backend :cpu
                       (dispatch/auto-mmul a b))
          gpu-result (if (dispatch/metal-available?)
                       (dispatch/with-backend :gpu
                         (dispatch/auto-mmul a b))
                       ;; If no Metal, skip GPU comparison
                       cpu-result)]
      ;; Expected: [[1*7+2*9+3*11  1*8+2*10+3*12]  = [[58  64]
      ;;            [4*7+5*9+6*11  4*8+5*10+6*12]]    [139 154]]
      (is (== 58 (get-in cpu-result [0 0]))
          "CPU result [0,0] should be 58")
      (is (== 64 (get-in cpu-result [0 1]))
          "CPU result [0,1] should be 64")
      (is (== 139 (get-in cpu-result [1 0]))
          "CPU result [1,0] should be 139")
      (is (== 154 (get-in cpu-result [1 1]))
          "CPU result [1,1] should be 154")
      ;; Compare GPU result if available
      (when (dispatch/metal-available?)
        ;; Allow small floating-point differences
        (doseq [i (range 2)
                j (range 2)]
          (is (< (Math/abs (- (double (get-in gpu-result [i j]))
                              (double (get-in cpu-result [i j]))))
                 0.0001)
              (str "GPU and CPU results should match at [" i "," j "]")))))))

(deftest rectangular-matrix-test
  (testing "auto-mmul works with rectangular matrices"
    (let [a [[1 2 3]]         ; 1x3
          b [[4] [5] [6]]     ; 3x1
          result (dispatch/auto-mmul a b)]
      ;; Expected: [[1*4+2*5+3*6]] = [[32]]
      (is (= 1 (count result))
          "Result should have 1 row")
      (is (= 1 (count (first result)))
          "Result should have 1 column")
      (is (== 32 (get-in result [0 0]))
          "Result should be 32"))))

(deftest identity-matrix-mmul-test
  (testing "auto-mmul with identity matrix"
    (let [a [[1 2] [3 4]]
          identity [[1 0] [0 1]]
          result (dispatch/auto-mmul a identity)]
      (is (== 1 (get-in result [0 0]))
          "A * I should equal A")
      (is (== 2 (get-in result [0 1]))
          "A * I should equal A")
      (is (== 3 (get-in result [1 0]))
          "A * I should equal A")
      (is (== 4 (get-in result [1 1]))
          "A * I should equal A"))))

(deftest log-fallback-binding-test
  (testing "*log-fallback* binding works"
    (is (false? dispatch/*log-fallback*)
        "Default should be false")
    (binding [dispatch/*log-fallback* true]
      (is (true? dispatch/*log-fallback*)
          "Should be bindable to true"))))

;; =============================================================================
;; Async Operations Tests
;; =============================================================================

(deftest async-mmul-returns-future-test
  (testing "async-mmul returns a future-like object"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (dispatch/async-mmul a b)]
      ;; Should be deref-able (implements IDeref)
      (is (instance? clojure.lang.IDeref result)
          "async-mmul should return a deref-able object")
      ;; Should support realized? check (implements IPending)
      (is (or (instance? clojure.lang.IPending result)
              (future? result))
          "async-mmul should return an IPending or future"))))

(deftest async-mmul-correct-result-test
  (testing "dereferencing async-mmul future gives correct result"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result @(dispatch/async-mmul a b)]
      (is (vector? result)
          "Result should be a vector")
      (is (= 2 (count result))
          "Result should have 2 rows")
      (is (= 2 (count (first result)))
          "Result should have 2 columns")
      ;; Expected: [[1*5+2*7  1*6+2*8]  = [[19 22]
      ;;            [3*5+4*7  3*6+4*8]]    [43 50]]
      (is (== 19 (get-in result [0 0]))
          "Result [0,0] should be 19")
      (is (== 22 (get-in result [0 1]))
          "Result [0,1] should be 22")
      (is (== 43 (get-in result [1 0]))
          "Result [1,0] should be 43")
      (is (== 50 (get-in result [1 1]))
          "Result [1,1] should be 50"))))

(deftest async-add-returns-future-test
  (testing "async-add returns a future-like object"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (dispatch/async-add a b)]
      (is (instance? clojure.lang.IDeref result)
          "async-add should return a deref-able object"))))

(deftest async-add-correct-result-test
  (testing "dereferencing async-add future gives correct result"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result @(dispatch/async-add a b)]
      (is (= [[6 8] [10 12]] result)
          "Result should be element-wise sum"))))

(deftest async-scale-returns-future-test
  (testing "async-scale returns a future-like object"
    (let [a [[1 2] [3 4]]
          result (dispatch/async-scale a 2.0)]
      (is (instance? clojure.lang.IDeref result)
          "async-scale should return a deref-able object"))))

(deftest async-scale-correct-result-test
  (testing "dereferencing async-scale future gives correct result"
    (let [a [[1 2] [3 4]]
          result @(dispatch/async-scale a 2.0)]
      (is (= [[2.0 4.0] [6.0 8.0]] result)
          "Result should be scaled by 2"))))

(deftest multiple-async-operations-parallel-test
  (testing "multiple async operations can run in parallel"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          ;; Start multiple async operations
          f1 (dispatch/async-mmul a b)
          f2 (dispatch/async-add a b)
          f3 (dispatch/async-scale a 3.0)
          ;; All should be deref-able
          r1 @f1
          r2 @f2
          r3 @f3]
      ;; Verify results
      (is (== 19 (get-in r1 [0 0]))
          "mmul result should be correct")
      (is (= [[6 8] [10 12]] r2)
          "add result should be correct")
      (is (= [[3.0 6.0] [9.0 12.0]] r3)
          "scale result should be correct"))))

(deftest await-all-test
  (testing "await-all collects all results"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          futures [(dispatch/async-mmul a b)
                   (dispatch/async-add a b)
                   (dispatch/async-scale a 2.0)]
          results (dispatch/await-all futures)]
      (is (= 3 (count results))
          "Should have 3 results")
      (is (vector? (first results))
          "First result should be a vector (mmul)")
      (is (= [[6 8] [10 12]] (second results))
          "Second result should be add result")
      (is (= [[2.0 4.0] [6.0 8.0]] (nth results 2))
          "Third result should be scale result"))))

(deftest async-batch-test
  (testing "async-batch returns vector of futures"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          futures (dispatch/async-batch
                   [:mmul a b]
                   [:add a b]
                   [:scale a 2.0])]
      (is (vector? futures)
          "async-batch should return a vector")
      (is (= 3 (count futures))
          "Should have 3 futures")
      (is (every? #(instance? clojure.lang.IDeref %) futures)
          "All elements should be deref-able"))))

(deftest async-batch-correct-results-test
  (testing "async-batch futures yield correct results"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          [r1 r2 r3] (dispatch/async-batch
                      [:mmul a b]
                      [:add a b]
                      [:scale a 2.0])]
      (is (== 19 (get-in @r1 [0 0]))
          "mmul result should be correct")
      (is (= [[6 8] [10 12]] @r2)
          "add result should be correct")
      (is (= [[2.0 4.0] [6.0 8.0]] @r3)
          "scale result should be correct"))))

(deftest async-mmul-forced-gpu-test
  (testing "forced GPU path works asynchronously"
    (dispatch/with-backend :gpu
      (let [a [[1 2] [3 4]]
            b [[5 6] [7 8]]
            result (dispatch/async-mmul a b)]
        ;; Should be deref-able regardless of GPU availability
        (is (instance? clojure.lang.IDeref result)
            "Should return deref-able even with forced GPU")
        ;; Result should still be correct (falls back to CPU if GPU fails)
        (let [r @result]
          (is (== 19 (get-in r [0 0]))
              "Result should be correct even with forced GPU"))))))

(deftest gpu-busy-test
  (testing "gpu-busy? returns boolean"
    (is (boolean? (dispatch/gpu-busy?))
        "gpu-busy? should return a boolean")))

(deftest sync-test
  (testing "sync! blocks until operations complete"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          _ (dispatch/async-mmul a b)
          pending (dispatch/sync!)]
      ;; After sync!, gpu-busy? should be false
      (is (not (dispatch/gpu-busy?))
          "GPU should not be busy after sync!"))))

(deftest await-any-test
  (testing "await-any returns first completed result with index"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          futures [(dispatch/async-mmul a b)
                   (dispatch/async-add a b)]
          [idx result] (dispatch/await-any futures)]
      (is (integer? idx)
          "Index should be an integer")
      (is (or (= idx 0) (= idx 1))
          "Index should be 0 or 1")
      (is (vector? result)
          "Result should be a vector"))))

(deftest await-first-test
  (testing "await-first returns first completed result without index"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          futures [(dispatch/async-mmul a b)
                   (dispatch/async-add a b)]
          result (dispatch/await-first futures)]
      (is (vector? result)
          "Result should be a vector"))))

(deftest async-operations-with-large-matrices-test
  (testing "async operations work with larger matrices"
    (let [size 50
          a (vec (repeat size (vec (repeat size 1.0))))
          b (vec (repeat size (vec (repeat size 1.0))))
          result @(dispatch/async-mmul a b)]
      (is (= size (count result))
          "Result should have correct number of rows")
      (is (= size (count (first result)))
          "Result should have correct number of columns")
      ;; Each element should be size (1.0 * 1.0 * size)
      (is (== (double size) (get-in result [0 0]))
          "Result values should be correct"))))

(deftest async-realized-check-test
  (testing "realized? works on async results"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          f (dispatch/async-mmul a b)]
      ;; Deref to ensure it completes
      @f
      ;; After deref, should be realized
      (is (realized? f)
          "Future should be realized after deref"))))

(deftest async-batch-with-empty-input-test
  (testing "async-batch with no operations returns empty vector"
    (let [result (dispatch/async-batch)]
      (is (vector? result)
          "Should return a vector")
      (is (empty? result)
          "Should be empty"))))
