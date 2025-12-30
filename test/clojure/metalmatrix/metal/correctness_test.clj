(ns metalmatrix.metal.correctness-test
  "GPU correctness tests comparing MetalMatrix (GPU/float32) against AccelerateMatrix (CPU/double).

   Tests verify that GPU computations match CPU reference results within float32 tolerance.

   Tolerance Considerations:
   - float32 has ~7 decimal digits of precision (machine epsilon ~1.19e-7)
   - Relative error tolerance: 1e-5 for most operations
   - For matrix multiply: tolerance scales with sqrt(k) where k is inner dimension
   - For reductions over n elements: tolerance scales with sqrt(n)
   - Larger matrices accumulate more rounding errors

   Test Categories:
   - Matrix multiplication (GEMM) at various sizes
   - Element-wise operations (add, sub, mul, div, scale)
   - Reduction operations (sum, norms)
   - Linear algebra (LU, Cholesky, solve) if MPS supports them
   - Edge cases (1x1, prime dimensions, extreme values)"
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [clojure.test.check.generators :as gen]
            [clojure.test.check.properties :as prop]
            [clojure.test.check.clojure-test :refer [defspec]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as cpu]
            [metalmatrix.impl.metal :as gpu]
            [metalmatrix.dispatch :as dispatch])
  (:import [metalmatrix.impl.base AccelerateMatrix]
           [metalmatrix.impl.metal MetalMatrix]))

;; =============================================================================
;; Test Fixtures and Dynamic Vars
;; =============================================================================

(def ^:dynamic *device* nil)
(def ^:dynamic *test-report* (atom {:total 0 :max-error 0.0 :errors []}))

(defn with-metal-device
  "Fixture that creates Metal device and resets test report."
  [f]
  (if (dispatch/metal-available?)
    (binding [*device* (dispatch/get-device)
              *test-report* (atom {:total 0 :max-error 0.0 :errors []})]
      (f)
      (let [report @*test-report*]
        (when (pos? (:total report))
          (println "\n=== GPU Correctness Test Summary ===")
          (println "Total comparisons:" (:total report))
          (println "Maximum error observed:" (:max-error report))
          (when (seq (:errors report))
            (println "Top 5 highest errors:")
            (doseq [e (take 5 (reverse (sort-by :error (:errors report))))]
              (println "  " (:description e) "->" (:error e)))))))
    (do
      (println "SKIPPING GPU correctness tests - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Tolerance and Error Calculation Utilities
;; =============================================================================

;; Float32 machine epsilon is approximately 1.19e-7
;; We use relative tolerance based on this, with safety margin
(def ^:const base-relative-tolerance 1e-5)
(def ^:const base-absolute-tolerance 1e-6)

(defn tolerance-for-size
  "Calculate appropriate tolerance based on operation size.

   For matrix operations, errors accumulate. For n operations:
   - Worst case: O(n) error growth
   - Typical case: O(sqrt(n)) error growth due to random cancellation

   We use sqrt(n) * base-tolerance as a reasonable bound."
  [n]
  (let [scale-factor (Math/sqrt (max 1.0 (double n)))]
    {:relative (* base-relative-tolerance scale-factor)
     :absolute (* base-absolute-tolerance scale-factor)}))

(defn relative-error
  "Calculate relative error between expected and actual values.
   Returns 0 if both values are effectively zero."
  [^double expected ^double actual]
  (let [abs-expected (Math/abs expected)
        abs-actual (Math/abs actual)
        abs-diff (Math/abs (- expected actual))
        max-val (max abs-expected abs-actual)]
    (if (< max-val 1e-10)
      0.0
      (/ abs-diff max-val))))

(defn absolute-error
  "Calculate absolute error between expected and actual values."
  [^double expected ^double actual]
  (Math/abs (- expected actual)))

(defn max-error
  "Find maximum element-wise error between two matrices (nested vectors)."
  [expected actual]
  (let [flat-exp (flatten expected)
        flat-act (flatten actual)]
    (if (= (count flat-exp) (count flat-act))
      (reduce max 0.0 (map #(absolute-error (double %1) (double %2))
                           flat-exp flat-act))
      Double/POSITIVE_INFINITY)))

(defn max-relative-error
  "Find maximum relative error between two matrices."
  [expected actual]
  (let [flat-exp (flatten expected)
        flat-act (flatten actual)]
    (if (= (count flat-exp) (count flat-act))
      (reduce max 0.0 (map #(relative-error (double %1) (double %2))
                           flat-exp flat-act))
      Double/POSITIVE_INFINITY)))

(defn values-close?
  "Check if two values are close within tolerance."
  [^double expected ^double actual {:keys [relative absolute]}]
  (let [abs-diff (Math/abs (- expected actual))
        max-val (max (Math/abs expected) (Math/abs actual))]
    (or (<= abs-diff absolute)
        (and (> max-val 0) (<= (/ abs-diff max-val) relative)))))

(defn matrices-close?
  "Check if two matrices are element-wise close within tolerance."
  [expected actual tolerance]
  (let [exp-flat (flatten expected)
        act-flat (flatten actual)]
    (and (= (count exp-flat) (count act-flat))
         (every? true? (map #(values-close? (double %1) (double %2) tolerance)
                            exp-flat act-flat)))))

(defn record-comparison!
  "Record a comparison result for the test report."
  [description expected actual]
  (when *test-report*
    (let [error (max-relative-error expected actual)]
      (swap! *test-report*
             (fn [r]
               (-> r
                   (update :total inc)
                   (update :max-error max error)
                   (update :errors #(conj % {:description description
                                             :error error}))))))))

;; =============================================================================
;; Matrix Creation Utilities
;; =============================================================================

(defn cpu-matrix
  "Create AccelerateMatrix (CPU/double) from nested vectors."
  [data]
  (cpu/->accelerate-matrix data))

(defn gpu-matrix
  "Create MetalMatrix (GPU/float32) from nested vectors."
  [data]
  (when *device*
    (gpu/->metal-matrix data :device *device*)))

(defn cpu-zeros [rows cols]
  (cpu/zeros rows cols))

(defn gpu-zeros [rows cols]
  (when *device*
    (gpu/zeros rows cols :device *device*)))

(defn cpu-identity [n]
  (cpu/identity-matrix n))

(defn gpu-identity [n]
  (when *device*
    (gpu/identity-matrix n :device *device*)))

(defn random-matrix
  "Generate a random matrix as nested vectors."
  [rows cols & {:keys [min-val max-val] :or {min-val -10.0 max-val 10.0}}]
  (vec (for [_ (range rows)]
         (vec (for [_ (range cols)]
                (+ min-val (* (rand) (- max-val min-val))))))))

(defn random-positive-definite
  "Generate a random positive definite matrix A = B^T * B + eps*I."
  [n & {:keys [epsilon] :or {epsilon 0.01}}]
  (let [b (random-matrix n n :min-val -1.0 :max-val 1.0)
        bt (apply mapv vector b)] ; transpose
    (vec (for [i (range n)]
           (vec (for [j (range n)]
                  (+ (reduce + (map * (nth bt i) (nth b j)))
                     (if (= i j) epsilon 0.0))))))))

(defn ill-conditioned-matrix
  "Generate an ill-conditioned matrix (high condition number).
   Uses a diagonal matrix with exponentially decaying singular values."
  [n]
  (vec (for [i (range n)]
         (vec (for [j (range n)]
                (if (= i j)
                  (Math/pow 10 (- i))  ; 1, 0.1, 0.01, ...
                  0.0))))))

;; =============================================================================
;; Result Comparison Helper
;; =============================================================================

(defn compare-results
  "Compare GPU result to CPU reference and assert correctness.

   Parameters:
   - description: String describing the test case
   - cpu-result: Expected result (from AccelerateMatrix, as nested vectors)
   - gpu-result: Actual result (from MetalMatrix, as nested vectors)
   - tolerance: Map with :relative and :absolute tolerance values

   Returns true if results match within tolerance."
  [description cpu-result gpu-result tolerance]
  (let [cpu-vec (if (instance? AccelerateMatrix cpu-result)
                  (cpu/matrix->nested-vectors cpu-result)
                  cpu-result)
        gpu-vec (if (instance? MetalMatrix gpu-result)
                  (gpu/matrix->nested-vectors gpu-result)
                  gpu-result)]
    (record-comparison! description cpu-vec gpu-vec)
    (is (matrices-close? cpu-vec gpu-vec tolerance)
        (str description ": max error " (max-relative-error cpu-vec gpu-vec)
             " exceeds tolerance " (:relative tolerance)))))

(defmacro when-metal
  "Execute body only if Metal is available."
  [& body]
  `(when (dispatch/metal-available?)
     ~@body))

;; =============================================================================
;; Matrix Multiplication Tests (GEMM)
;; =============================================================================

(deftest gemm-square-sizes-test
  (when-metal
   (testing "Matrix multiplication at various square sizes"
     (doseq [n [1 2 4 8 16 32 64 128 256 512]]
       (testing (str n "x" n " GEMM")
         (let [a-data (random-matrix n n)
               b-data (random-matrix n n)
               cpu-a (cpu-matrix a-data)
               cpu-b (cpu-matrix b-data)
               gpu-a (gpu-matrix a-data)
               gpu-b (gpu-matrix b-data)
               cpu-result (mp/matrix-multiply cpu-a cpu-b)
               gpu-result (mp/matrix-multiply gpu-a gpu-b)
               ;; Tolerance scales with inner dimension (n multiplications per element)
               tolerance (tolerance-for-size n)]
           (compare-results (str "GEMM " n "x" n)
                            cpu-result gpu-result tolerance)))))))

(deftest gemm-large-size-test
  (when-metal
   (testing "Large matrix multiplication (1000x1000)"
     (let [n 1000
           a-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           b-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size n)]
       (compare-results "GEMM 1000x1000" cpu-result gpu-result tolerance)))))

(deftest gemm-non-square-test
  (when-metal
   (testing "Non-square matrix multiplication"
     ;; 10x20 * 20x30 = 10x30
     (let [[m k n] [10 20 30]
           a-data (random-matrix m k)
           b-data (random-matrix k n)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size k)]
       (compare-results "GEMM 10x20 * 20x30" cpu-result gpu-result tolerance))

     ;; Tall * Wide: 100x10 * 10x100
     (let [[m k n] [100 10 100]
           a-data (random-matrix m k)
           b-data (random-matrix k n)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size k)]
       (compare-results "GEMM tall*wide 100x10 * 10x100" cpu-result gpu-result tolerance))

     ;; Wide * Tall: 10x100 * 100x10
     (let [[m k n] [10 100 10]
           a-data (random-matrix m k)
           b-data (random-matrix k n)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size k)]
       (compare-results "GEMM wide*tall 10x100 * 100x10" cpu-result gpu-result tolerance)))))

(deftest gemm-vector-products-test
  (when-metal
   (testing "Vector dot product as matrix multiply (1xN * Nx1)"
     (let [n 100
           a-data (random-matrix 1 n)
           b-data (random-matrix n 1)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size n)]
       (compare-results "Dot product as 1xN * Nx1" cpu-result gpu-result tolerance)))

   (testing "Outer product as matrix multiply (Nx1 * 1xM)"
     (let [[n m] [50 60]
           a-data (random-matrix n 1)
           b-data (random-matrix 1 m)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           ;; Outer product has only 1 multiplication per element
           tolerance (tolerance-for-size 1)]
       (compare-results "Outer product as Nx1 * 1xM" cpu-result gpu-result tolerance)))))

(deftest gemm-special-matrices-test
  (when-metal
   (testing "Multiplication with zeros matrix"
     (let [n 32
           a-data (random-matrix n n)
           z-data (vec (repeat n (vec (repeat n 0.0))))
           cpu-a (cpu-matrix a-data)
           cpu-z (cpu-matrix z-data)
           gpu-a (gpu-matrix a-data)
           gpu-z (gpu-matrix z-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-z)
           gpu-result (mp/matrix-multiply gpu-a gpu-z)
           tolerance (tolerance-for-size n)]
       (compare-results "A * zeros" cpu-result gpu-result tolerance)))

   (testing "Multiplication with ones matrix"
     (let [n 32
           ones-data (vec (repeat n (vec (repeat n 1.0))))
           cpu-ones (cpu-matrix ones-data)
           gpu-ones (gpu-matrix ones-data)
           cpu-result (mp/matrix-multiply cpu-ones cpu-ones)
           gpu-result (mp/matrix-multiply gpu-ones gpu-ones)
           ;; Each element is sum of n 1's, should be exactly n
           tolerance (tolerance-for-size n)]
       (compare-results "ones * ones" cpu-result gpu-result tolerance)))

   (testing "Multiplication with identity matrix"
     (let [n 64
           a-data (random-matrix n n)
           i-data (vec (for [i (range n)]
                         (vec (for [j (range n)]
                                (if (= i j) 1.0 0.0)))))
           cpu-a (cpu-matrix a-data)
           cpu-i (cpu-matrix i-data)
           gpu-a (gpu-matrix a-data)
           gpu-i (gpu-matrix i-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-i)
           gpu-result (mp/matrix-multiply gpu-a gpu-i)
           tolerance (tolerance-for-size n)]
       (compare-results "A * I" cpu-result gpu-result tolerance)))))

(deftest gemm-ill-conditioned-test
  (when-metal
   (testing "Multiplication with ill-conditioned matrix"
     (let [n 16
           a-data (ill-conditioned-matrix n)
           b-data (random-matrix n n)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           ;; Ill-conditioned matrices may have larger errors
           tolerance {:relative (* 10 (:relative (tolerance-for-size n)))
                      :absolute (* 10 (:absolute (tolerance-for-size n)))}]
       (compare-results "Ill-conditioned * B" cpu-result gpu-result tolerance)))))

;; =============================================================================
;; Element-wise Operation Tests
;; =============================================================================

(deftest element-add-test
  (when-metal
   (testing "Element-wise addition at various sizes"
     (doseq [n [1 4 16 64 256]]
       (let [a-data (random-matrix n n)
             b-data (random-matrix n n)
             cpu-a (cpu-matrix a-data)
             cpu-b (cpu-matrix b-data)
             gpu-a (gpu-matrix a-data)
             gpu-b (gpu-matrix b-data)
             cpu-result (mp/matrix-add cpu-a cpu-b)
             gpu-result (mp/matrix-add gpu-a gpu-b)
             ;; Addition is single operation per element
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Add " n "x" n) cpu-result gpu-result tolerance))))))

(deftest element-subtract-test
  (when-metal
   (testing "Element-wise subtraction at various sizes"
     (doseq [n [1 4 16 64 256]]
       (let [a-data (random-matrix n n)
             b-data (random-matrix n n)
             cpu-a (cpu-matrix a-data)
             cpu-b (cpu-matrix b-data)
             gpu-a (gpu-matrix a-data)
             gpu-b (gpu-matrix b-data)
             cpu-result (mp/matrix-sub cpu-a cpu-b)
             gpu-result (mp/matrix-sub gpu-a gpu-b)
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Sub " n "x" n) cpu-result gpu-result tolerance))))))

(deftest element-multiply-test
  (when-metal
   (testing "Element-wise multiplication at various sizes"
     (doseq [n [1 4 16 64 256]]
       (let [a-data (random-matrix n n)
             b-data (random-matrix n n)
             cpu-a (cpu-matrix a-data)
             cpu-b (cpu-matrix b-data)
             gpu-a (gpu-matrix a-data)
             gpu-b (gpu-matrix b-data)
             cpu-result (mp/element-multiply cpu-a cpu-b)
             gpu-result (mp/element-multiply gpu-a gpu-b)
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Element-mul " n "x" n) cpu-result gpu-result tolerance))))))

(deftest element-divide-test
  (when-metal
   (testing "Element-wise division at various sizes"
     (doseq [n [1 4 16 64]]
       (let [a-data (random-matrix n n)
             ;; Ensure divisor is never too close to zero
             b-data (vec (for [row (random-matrix n n :min-val 0.5 :max-val 10.0)]
                           (vec (map #(if (pos? (rand-int 2)) % (- %)) row))))
             cpu-a (cpu-matrix a-data)
             cpu-b (cpu-matrix b-data)
             gpu-a (gpu-matrix a-data)
             gpu-b (gpu-matrix b-data)
             cpu-result (mp/element-divide cpu-a cpu-b)
             gpu-result (mp/element-divide gpu-a gpu-b)
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Element-div " n "x" n) cpu-result gpu-result tolerance))))))

(deftest scalar-multiply-test
  (when-metal
   (testing "Scalar multiplication (scale) at various sizes"
     (doseq [n [1 4 16 64 256]]
       (let [a-data (random-matrix n n)
             scalar 3.14159
             cpu-a (cpu-matrix a-data)
             gpu-a (gpu-matrix a-data)
             cpu-result (mp/scale cpu-a scalar)
             gpu-result (mp/scale gpu-a scalar)
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Scale " n "x" n) cpu-result gpu-result tolerance))))))

(deftest negate-test
  (when-metal
   (testing "Matrix negation at various sizes"
     (doseq [n [1 4 16 64 256]]
       (let [a-data (random-matrix n n)
             cpu-a (cpu-matrix a-data)
             gpu-a (gpu-matrix a-data)
             cpu-result (mp/negate cpu-a)
             gpu-result (mp/negate gpu-a)
             ;; Negation should be exact
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Negate " n "x" n) cpu-result gpu-result tolerance))))))

;; =============================================================================
;; Reduction Operation Tests
;; =============================================================================

(deftest element-sum-test
  (when-metal
   (testing "Element sum at various sizes"
     (doseq [n [1 4 16 64 256]]
       (let [a-data (random-matrix n n :min-val -1.0 :max-val 1.0)
             cpu-a (cpu-matrix a-data)
             gpu-a (gpu-matrix a-data)
             cpu-result (mp/element-sum cpu-a)
             gpu-result (mp/element-sum gpu-a)
             ;; Sum accumulates n*n operations
             tolerance (tolerance-for-size (* n n))]
         (is (values-close? (double cpu-result) (double gpu-result) tolerance)
             (str "Sum " n "x" n ": CPU=" cpu-result " GPU=" gpu-result)))))))

(deftest transpose-test
  (when-metal
   (testing "Matrix transpose at various sizes"
     (doseq [[rows cols] [[4 4] [10 20] [100 50] [256 128]]]
       (let [a-data (random-matrix rows cols)
             cpu-a (cpu-matrix a-data)
             gpu-a (gpu-matrix a-data)
             cpu-result (mp/transpose cpu-a)
             gpu-result (mp/transpose gpu-a)
             ;; Transpose should just rearrange data, no arithmetic
             tolerance (tolerance-for-size 1)]
         (compare-results (str "Transpose " rows "x" cols)
                          cpu-result gpu-result tolerance))))))

;; =============================================================================
;; Edge Case Tests
;; =============================================================================

(deftest one-by-one-matrix-test
  (when-metal
   (testing "1x1 matrix operations"
     (let [a-data [[42.0]]
           b-data [[7.0]]
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           tolerance (tolerance-for-size 1)]
       ;; Multiply
       (compare-results "1x1 multiply"
                        (mp/matrix-multiply cpu-a cpu-b)
                        (mp/matrix-multiply gpu-a gpu-b)
                        tolerance)
       ;; Add
       (compare-results "1x1 add"
                        (mp/matrix-add cpu-a cpu-b)
                        (mp/matrix-add gpu-a gpu-b)
                        tolerance)
       ;; Scale
       (compare-results "1x1 scale"
                        (mp/scale cpu-a 2.5)
                        (mp/scale gpu-a 2.5)
                        tolerance)))))

(deftest prime-dimension-test
  (when-metal
   (testing "Prime dimensions (7x11, 13x17)"
     (let [a-data (random-matrix 7 11)
           b-data (random-matrix 11 17)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size 11)]
       (compare-results "7x11 * 11x17" cpu-result gpu-result tolerance)))))

(deftest very-wide-matrix-test
  (when-metal
   (testing "Very wide matrix (1x10000)"
     (let [a-data (random-matrix 1 10000)
           cpu-a (cpu-matrix a-data)
           gpu-a (gpu-matrix a-data)
           cpu-result (mp/transpose cpu-a)
           gpu-result (mp/transpose gpu-a)
           tolerance (tolerance-for-size 1)]
       (compare-results "Transpose 1x10000" cpu-result gpu-result tolerance))

     ;; Row vector * Column vector = scalar
     (let [n 10000
           a-data (random-matrix 1 n :min-val -0.01 :max-val 0.01)
           b-data (random-matrix n 1 :min-val -0.01 :max-val 0.01)
           cpu-a (cpu-matrix a-data)
           cpu-b (cpu-matrix b-data)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           cpu-result (mp/matrix-multiply cpu-a cpu-b)
           gpu-result (mp/matrix-multiply gpu-a gpu-b)
           tolerance (tolerance-for-size n)]
       (compare-results "1x10000 * 10000x1" cpu-result gpu-result tolerance)))))

(deftest very-tall-matrix-test
  (when-metal
   (testing "Very tall matrix (10000x1)"
     (let [a-data (random-matrix 10000 1)
           cpu-a (cpu-matrix a-data)
           gpu-a (gpu-matrix a-data)
           cpu-result (mp/transpose cpu-a)
           gpu-result (mp/transpose gpu-a)
           tolerance (tolerance-for-size 1)]
       (compare-results "Transpose 10000x1" cpu-result gpu-result tolerance)))))

(deftest matrix-with-zeros-test
  (when-metal
   (testing "Matrix with many zeros (sparse-like)"
     (let [n 64
           ;; Create sparse-ish matrix (90% zeros)
           sparse-data (vec (for [i (range n)]
                              (vec (for [j (range n)]
                                     (if (< (rand) 0.1)
                                       (- (rand 20) 10)
                                       0.0)))))
           dense-data (random-matrix n n)
           cpu-sparse (cpu-matrix sparse-data)
           cpu-dense (cpu-matrix dense-data)
           gpu-sparse (gpu-matrix sparse-data)
           gpu-dense (gpu-matrix dense-data)
           cpu-result (mp/matrix-multiply cpu-sparse cpu-dense)
           gpu-result (mp/matrix-multiply gpu-sparse gpu-dense)
           tolerance (tolerance-for-size n)]
       (compare-results "Sparse-like * Dense" cpu-result gpu-result tolerance)))))

(deftest extreme-values-test
  (when-metal
   (testing "Small values (avoid underflow)"
     (let [n 16
           small-data (vec (for [_ (range n)]
                             (vec (for [_ (range n)]
                                    (* (rand) 1e-20)))))
           cpu-a (cpu-matrix small-data)
           gpu-a (gpu-matrix small-data)
           cpu-result (mp/scale cpu-a 1e20)
           gpu-result (mp/scale gpu-a 1e20)
           ;; Larger tolerance for extreme values
           tolerance {:relative 1e-4 :absolute 1e-3}]
       (compare-results "Very small values" cpu-result gpu-result tolerance)))

   (testing "Large values (avoid overflow)"
     (let [n 16
           ;; Values that won't overflow when multiplied together
           large-data (vec (for [_ (range n)]
                             (vec (for [_ (range n)]
                                    (* (rand) 1e4)))))
           cpu-a (cpu-matrix large-data)
           gpu-a (gpu-matrix large-data)
           cpu-result (mp/scale cpu-a 0.5)
           gpu-result (mp/scale gpu-a 0.5)
           tolerance (tolerance-for-size 1)]
       (compare-results "Large values" cpu-result gpu-result tolerance)))))

;; =============================================================================
;; Precision Analysis Tests
;; =============================================================================

(deftest precision-analysis-test
  (when-metal
   (testing "Error distribution analysis across matrix sizes"
     (let [sizes [4 8 16 32 64 128]
           results (for [n sizes]
                     (let [a-data (random-matrix n n :min-val -1.0 :max-val 1.0)
                           b-data (random-matrix n n :min-val -1.0 :max-val 1.0)
                           cpu-a (cpu-matrix a-data)
                           cpu-b (cpu-matrix b-data)
                           gpu-a (gpu-matrix a-data)
                           gpu-b (gpu-matrix b-data)
                           cpu-result (cpu/matrix->nested-vectors (mp/matrix-multiply cpu-a cpu-b))
                           gpu-result (gpu/matrix->nested-vectors (mp/matrix-multiply gpu-a gpu-b))
                           max-rel-err (max-relative-error cpu-result gpu-result)
                           max-abs-err (max-error cpu-result gpu-result)]
                       {:size n
                        :max-relative-error max-rel-err
                        :max-absolute-error max-abs-err
                        :expected-bound (* base-relative-tolerance (Math/sqrt n))}))]
       (println "\nPrecision Analysis:")
       (println "Size | Max Rel Err | Max Abs Err | Expected Bound")
       (println "-----+-------------+-------------+---------------")
       (doseq [{:keys [size max-relative-error max-absolute-error expected-bound]} results]
         (println (format "%4d | %11.2e | %11.2e | %11.2e"
                          size max-relative-error max-absolute-error expected-bound)))

       ;; Verify errors are within expected bounds (with some slack)
       (doseq [{:keys [size max-relative-error expected-bound]} results]
         (is (< max-relative-error (* 10 expected-bound))
             (str "Error for size " size " exceeds 10x expected bound")))))))

;; =============================================================================
;; Linear Algebra Tests (if MPS supports)
;; =============================================================================
;; Note: These tests are conditional on MPS linear algebra support
;; MPS provides decomposition kernels that may be available on recent macOS versions

(deftest linear-algebra-availability-test
  (when-metal
   (testing "Check what linear algebra operations are available"
     ;; This is informational - check what we can test
     (println "\n=== Linear Algebra Availability ===")
     (try
       (require '[metalmatrix.metal.mps :as mps])
       (let [lu-available? ((resolve 'mps/mps-class-available?) "MPSMatrixDecompositionLU")
             chol-available? ((resolve 'mps/mps-class-available?) "MPSMatrixDecompositionCholesky")
             solve-tri-available? ((resolve 'mps/mps-class-available?) "MPSMatrixSolveTriangular")]
         (println "LU decomposition:" (if lu-available? "AVAILABLE" "not available"))
         (println "Cholesky decomposition:" (if chol-available? "AVAILABLE" "not available"))
         (println "Triangular solve:" (if solve-tri-available? "AVAILABLE" "not available")))
       (catch Exception e
         (println "Could not check MPS availability:" (.getMessage e)))))))

;; =============================================================================
;; Property-based Tests
;; =============================================================================

(defspec gemm-commutativity-with-transpose 20
  ;; A * B = (B^T * A^T)^T
  (prop/for-all
   [n (gen/choose 2 32)]
   (if (dispatch/metal-available?)
     (let [a-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           b-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           ;; A * B
           result1 (gpu/matrix->nested-vectors (mp/matrix-multiply gpu-a gpu-b))
           ;; (B^T * A^T)^T
           bt (mp/transpose gpu-b)
           at (mp/transpose gpu-a)
           bt-at (mp/matrix-multiply bt at)
           result2 (gpu/matrix->nested-vectors (mp/transpose bt-at))
           tolerance (tolerance-for-size n)]
       (matrices-close? result1 result2 tolerance))
     true)))

(defspec add-associativity 20
  ;; (A + B) + C = A + (B + C)
  (prop/for-all
   [n (gen/choose 2 32)]
   (if (dispatch/metal-available?)
     (let [a-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           b-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           c-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           gpu-c (gpu-matrix c-data)
           result1 (gpu/matrix->nested-vectors
                    (mp/matrix-add (mp/matrix-add gpu-a gpu-b) gpu-c))
           result2 (gpu/matrix->nested-vectors
                    (mp/matrix-add gpu-a (mp/matrix-add gpu-b gpu-c)))
           tolerance (tolerance-for-size 2)]
       (matrices-close? result1 result2 tolerance))
     true)))

(defspec scale-distributivity 20
  ;; k * (A + B) = k * A + k * B
  (prop/for-all
   [n (gen/choose 2 32)]
   (if (dispatch/metal-available?)
     (let [a-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           b-data (random-matrix n n :min-val -1.0 :max-val 1.0)
           k 2.5
           gpu-a (gpu-matrix a-data)
           gpu-b (gpu-matrix b-data)
           result1 (gpu/matrix->nested-vectors
                    (mp/scale (mp/matrix-add gpu-a gpu-b) k))
           result2 (gpu/matrix->nested-vectors
                    (mp/matrix-add (mp/scale gpu-a k) (mp/scale gpu-b k)))
           tolerance (tolerance-for-size 2)]
       (matrices-close? result1 result2 tolerance))
     true)))

(defspec transpose-involution 20
  ;; (A^T)^T = A
  (prop/for-all
   [[rows cols] (gen/tuple (gen/choose 2 64) (gen/choose 2 64))]
   (if (dispatch/metal-available?)
     (let [a-data (random-matrix rows cols)
           gpu-a (gpu-matrix a-data)
           result (gpu/matrix->nested-vectors
                   (mp/transpose (mp/transpose gpu-a)))
           tolerance (tolerance-for-size 1)]
       (matrices-close? a-data result tolerance))
     true)))

(defspec identity-multiplication 20
  ;; A * I = A
  (prop/for-all
   [n (gen/choose 2 64)]
   (if (dispatch/metal-available?)
     (let [a-data (random-matrix n n)
           i-data (vec (for [i (range n)]
                         (vec (for [j (range n)]
                                (if (= i j) 1.0 0.0)))))
           gpu-a (gpu-matrix a-data)
           gpu-i (gpu-matrix i-data)
           result (gpu/matrix->nested-vectors (mp/matrix-multiply gpu-a gpu-i))
           tolerance (tolerance-for-size n)]
       (matrices-close? a-data result tolerance))
     true)))
