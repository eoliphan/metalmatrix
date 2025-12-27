(ns metalmatrix.native.blas-complex-test
  "Tests for complex CBLAS wrappers in metalmatrix.native.blas-complex.

   Verifies correctness of complex BLAS Level 1 operations using known values."
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.blas-complex :as zb]))

;; =============================================================================
;; Helper for floating-point comparison
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn complex-approx=
  "Check if two complex numbers [real imag] are approximately equal."
  ([[r1 i1] [r2 i2]] (complex-approx= [r1 i1] [r2 i2] 1e-10))
  ([[r1 i1] [r2 i2] epsilon]
   (and (approx= r1 r2 epsilon)
        (approx= i1 i2 epsilon))))

(defn vec-complex-approx=
  "Check if two vectors of complex numbers are approximately equal element-wise."
  ([a b] (vec-complex-approx= a b 1e-10))
  ([a b epsilon]
   (and (= (count a) (count b))
        (every? true? (map #(complex-approx= %1 %2 epsilon) a b)))))

;; =============================================================================
;; cblas_zdotu_sub Tests (Unconjugated Dot Product)
;; =============================================================================

(deftest zdotu-with-known-values
  (testing "Dot product of real vectors (imaginary parts zero)"
    ;; [1+0i, 2+0i] . [3+0i, 4+0i] = 3 + 8 = 11
    (is (complex-approx= [11.0 0.0] (zb/zdotu [[1.0 0.0] [2.0 0.0]]
                                              [[3.0 0.0] [4.0 0.0]]))
        "zdotu with real vectors should match real dot product"))

  (testing "Dot product with pure imaginary vectors"
    ;; [0+1i, 0+1i] . [0+1i, 0+1i] = i*i + i*i = -1 + -1 = -2
    (is (complex-approx= [-2.0 0.0] (zb/zdotu [[0.0 1.0] [0.0 1.0]]
                                              [[0.0 1.0] [0.0 1.0]]))
        "zdotu of [i, i] . [i, i] = -2"))

  (testing "Dot product with unit imaginary"
    ;; [1+0i] . [0+1i] = 1 * i = 0+1i
    (is (complex-approx= [0.0 1.0] (zb/zdotu [[1.0 0.0]] [[0.0 1.0]]))
        "1 * i = i"))

  (testing "Dot product demonstrating non-conjugation"
    ;; [0+1i] . [0+1i] = i * i = -1
    ;; This is the key difference from zdotc
    (is (complex-approx= [-1.0 0.0] (zb/zdotu [[0.0 1.0]] [[0.0 1.0]]))
        "i * i = -1 (unconjugated)"))

  (testing "General complex dot product"
    ;; [1+2i, 3+4i] . [5+6i, 7+8i]
    ;; = (1+2i)*(5+6i) + (3+4i)*(7+8i)
    ;; = (5-12 + i(6+10)) + (21-32 + i(24+28))
    ;; = (-7 + 16i) + (-11 + 52i)
    ;; = -18 + 68i
    (is (complex-approx= [-18.0 68.0] (zb/zdotu [[1.0 2.0] [3.0 4.0]]
                                                [[5.0 6.0] [7.0 8.0]]))
        "General complex dot product"))

  (testing "Dot product with zero vector"
    (is (complex-approx= [0.0 0.0] (zb/zdotu [[0.0 0.0] [0.0 0.0]]
                                             [[1.0 2.0] [3.0 4.0]]))
        "Dot product with zero vector should be 0")))

;; =============================================================================
;; cblas_zdotc_sub Tests (Conjugated Dot Product)
;; =============================================================================

(deftest zdotc-with-known-values
  (testing "Conjugated dot product with real vectors"
    ;; Same as zdotu for real vectors
    (is (complex-approx= [11.0 0.0] (zb/zdotc [[1.0 0.0] [2.0 0.0]]
                                              [[3.0 0.0] [4.0 0.0]]))
        "zdotc with real vectors equals zdotu"))

  (testing "Conjugated dot product with pure imaginary"
    ;; conj([0+1i]) . [0+1i] = (0-1i) * (0+1i) = -i * i = -(-1) = 1
    (is (complex-approx= [1.0 0.0] (zb/zdotc [[0.0 1.0]] [[0.0 1.0]]))
        "conj(i) * i = -i * i = 1 (key difference from zdotu)"))

  (testing "Hermitian inner product property"
    ;; For any vector x, x^H . x should be real and non-negative
    ;; [1+2i, 3-4i]^H . [1+2i, 3-4i]
    ;; = conj(1+2i)*(1+2i) + conj(3-4i)*(3-4i)
    ;; = (1-2i)*(1+2i) + (3+4i)*(3-4i)
    ;; = (1+4) + (9+16)
    ;; = 5 + 25 = 30
    (let [result (zb/zdotc [[1.0 2.0] [3.0 -4.0]]
                           [[1.0 2.0] [3.0 -4.0]])]
      (is (complex-approx= [30.0 0.0] result)
          "Hermitian inner product x^H . x = ||x||^2 (real)")
      (is (>= (first result) 0)
          "Hermitian inner product should be non-negative")))

  (testing "General conjugated dot product"
    ;; [1+2i, 3+4i]^H . [5+6i, 7+8i]
    ;; = conj(1+2i)*(5+6i) + conj(3+4i)*(7+8i)
    ;; = (1-2i)*(5+6i) + (3-4i)*(7+8i)
    ;; = (5+12 + i(6-10)) + (21+32 + i(24-28))
    ;; = (17 - 4i) + (53 - 4i)
    ;; = 70 - 8i
    (is (complex-approx= [70.0 -8.0] (zb/zdotc [[1.0 2.0] [3.0 4.0]]
                                               [[5.0 6.0] [7.0 8.0]]))
        "General conjugated dot product")))

;; =============================================================================
;; cblas_dznrm2 Tests
;; =============================================================================

(deftest dznrm2-with-known-values
  (testing "Norm of 3+4i"
    ;; |3+4i| = sqrt(9+16) = 5
    (is (approx= 5.0 (zb/dznrm2 [[3.0 4.0]]))
        "||3+4i|| = 5"))

  (testing "Norm of pure real"
    (is (approx= 3.0 (zb/dznrm2 [[3.0 0.0]]))
        "||3+0i|| = 3"))

  (testing "Norm of pure imaginary"
    (is (approx= 4.0 (zb/dznrm2 [[0.0 4.0]]))
        "||0+4i|| = 4"))

  (testing "Norm of zero"
    (is (approx= 0.0 (zb/dznrm2 [[0.0 0.0]]))
        "||0|| = 0"))

  (testing "Norm of multi-element vector"
    ;; ||[3+4i, 0+0i]|| = sqrt(25 + 0) = 5
    (is (approx= 5.0 (zb/dznrm2 [[3.0 4.0] [0.0 0.0]]))
        "Norm with zero element"))

  (testing "Norm squared equals Hermitian inner product"
    ;; ||x||^2 = x^H . x
    (let [x [[1.0 2.0] [3.0 -4.0]]
          norm-squared (Math/pow (zb/dznrm2 x) 2)
          [dotc-real dotc-imag] (zb/zdotc x x)]
      (is (approx= norm-squared dotc-real 1e-8)
          "||x||^2 should equal x^H . x")
      (is (approx= 0.0 dotc-imag 1e-10)
          "x^H . x should be real")))

  (testing "Norm alias 'norm'"
    (is (approx= 5.0 (zb/norm [[3.0 4.0]]))
        "norm alias should work")))

;; =============================================================================
;; cblas_dzasum Tests
;; =============================================================================

(deftest dzasum-with-known-values
  (testing "Sum of absolute values"
    ;; sum(|3| + |4|) = 7
    (is (approx= 7.0 (zb/dzasum [[3.0 4.0]]))
        "dzasum of 3+4i = |3| + |4| = 7"))

  (testing "Sum with negative values"
    ;; sum(|-3| + |-4|) = 7
    (is (approx= 7.0 (zb/dzasum [[-3.0 -4.0]]))
        "dzasum of -3-4i = |-3| + |-4| = 7"))

  (testing "Sum of multiple elements"
    ;; (|3|+|4|) + (|1|+|2|) = 7 + 3 = 10
    (is (approx= 10.0 (zb/dzasum [[3.0 -4.0] [-1.0 2.0]]))
        "dzasum of multiple elements"))

  (testing "Sum with zeros"
    (is (approx= 0.0 (zb/dzasum [[0.0 0.0]]))
        "dzasum of zero = 0")))

;; =============================================================================
;; cblas_zscal Tests
;; =============================================================================

(deftest zscal-with-known-values
  (testing "Scale by real number (as complex)"
    ;; 2 * [1+2i, 3+4i] = [2+4i, 6+8i]
    (let [result (zb/zscal [2.0 0.0] [[1.0 2.0] [3.0 4.0]])]
      (is (vec-complex-approx= [[2.0 4.0] [6.0 8.0]] result)
          "Scaling by 2+0i")))

  (testing "Scale by i (rotate 90 degrees)"
    ;; i * [1+0i, 0+1i] = [0+1i, -1+0i]
    (let [result (zb/zscal [0.0 1.0] [[1.0 0.0] [0.0 1.0]])]
      (is (vec-complex-approx= [[0.0 1.0] [-1.0 0.0]] result)
          "Multiplying by i rotates 90 degrees")))

  (testing "Scale by 0"
    (let [result (zb/zscal [0.0 0.0] [[1.0 2.0] [3.0 4.0]])]
      (is (vec-complex-approx= [[0.0 0.0] [0.0 0.0]] result)
          "Scaling by 0 gives zero vector")))

  (testing "Scale by 1 (identity)"
    (let [result (zb/zscal [1.0 0.0] [[1.0 2.0] [3.0 4.0]])]
      (is (vec-complex-approx= [[1.0 2.0] [3.0 4.0]] result)
          "Scaling by 1+0i is identity")))

  (testing "Scale alias 'scale'"
    (let [result (zb/scale [2.0 0.0] [[1.0 2.0]])]
      (is (vec-complex-approx= [[2.0 4.0]] result)
          "scale alias should work"))))

;; =============================================================================
;; cblas_zdscal Tests (Scale by Real)
;; =============================================================================

(deftest zdscal-with-known-values
  (testing "Scale by real 2.0"
    (let [result (zb/zdscal 2.0 [[1.0 2.0] [3.0 4.0]])]
      (is (vec-complex-approx= [[2.0 4.0] [6.0 8.0]] result)
          "Scaling by real 2.0")))

  (testing "Scale by -1.0"
    (let [result (zb/zdscal -1.0 [[1.0 2.0] [3.0 4.0]])]
      (is (vec-complex-approx= [[-1.0 -2.0] [-3.0 -4.0]] result)
          "Scaling by -1 negates")))

  (testing "Scale by 0.0"
    (let [result (zb/zdscal 0.0 [[1.0 2.0]])]
      (is (vec-complex-approx= [[0.0 0.0]] result)
          "Scaling by 0 gives zero")))

  (testing "Scale alias 'scale-real'"
    (let [result (zb/scale-real 2.0 [[1.0 0.0]])]
      (is (vec-complex-approx= [[2.0 0.0]] result)
          "scale-real alias should work"))))

;; =============================================================================
;; cblas_zcopy Tests
;; =============================================================================

(deftest zcopy-with-known-values
  (testing "Copy complex vector"
    (let [original [[1.0 2.0] [3.0 4.0]]
          result (zb/zcopy original)]
      (is (vec-complex-approx= original result)
          "Copy should be exact")))

  (testing "Copy empty vector"
    (let [result (zb/zcopy [])]
      (is (= [] result)
          "Copy of empty should be empty")))

  (testing "Copy alias 'copy'"
    (let [result (zb/copy [[1.0 2.0]])]
      (is (vec-complex-approx= [[1.0 2.0]] result)
          "copy alias should work"))))

;; =============================================================================
;; cblas_zaxpy Tests
;; =============================================================================

(deftest zaxpy-with-known-values
  (testing "Basic axpy with alpha = 1+0i"
    ;; (1+0i) * [1+0i] + [1+0i] = [2+0i]
    (let [result (zb/zaxpy [1.0 0.0] [[1.0 0.0]] [[1.0 0.0]])]
      (is (vec-complex-approx= [[2.0 0.0]] result)
          "1 * x + y = x + y")))

  (testing "axpy with alpha = 2+0i"
    ;; 2 * [1+1i] + [1+1i] = [3+3i]
    (let [result (zb/zaxpy [2.0 0.0] [[1.0 1.0]] [[1.0 1.0]])]
      (is (vec-complex-approx= [[3.0 3.0]] result)
          "2 * (1+i) + (1+i) = 3+3i")))

  (testing "axpy with alpha = i"
    ;; i * [1+0i] + [0+1i] = [0+i] + [0+i] = [0+2i]
    (let [result (zb/zaxpy [0.0 1.0] [[1.0 0.0]] [[0.0 1.0]])]
      (is (vec-complex-approx= [[0.0 2.0]] result)
          "i * 1 + i = 2i")))

  (testing "axpy with alpha = 0"
    (let [result (zb/zaxpy [0.0 0.0] [[1.0 2.0]] [[3.0 4.0]])]
      (is (vec-complex-approx= [[3.0 4.0]] result)
          "0 * x + y = y")))

  (testing "axpy alias 'axpy'"
    (let [result (zb/axpy [1.0 0.0] [[1.0 0.0]] [[1.0 0.0]])]
      (is (vec-complex-approx= [[2.0 0.0]] result)
          "axpy alias should work"))))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest complex-blas-integration
  (testing "Norm squared equals Hermitian inner product"
    (let [x [[1.0 2.0] [3.0 -4.0] [0.0 5.0]]
          norm-val (zb/dznrm2 x)
          [dotc-real _] (zb/zdotc x x)]
      (is (approx= (Math/pow norm-val 2) dotc-real 1e-8)
          "||x||^2 = x^H . x")))

  (testing "Scale then norm = |alpha| * norm"
    (let [x [[3.0 4.0]]
          alpha [2.0 0.0]
          original-norm (zb/dznrm2 x)
          scaled (zb/zscal alpha x)
          scaled-norm (zb/dznrm2 scaled)
          alpha-magnitude (Math/sqrt (+ 4.0 0.0))]  ; |2+0i| = 2
      (is (approx= (* alpha-magnitude original-norm) scaled-norm)
          "||alpha * x|| = |alpha| * ||x||")))

  (testing "Copy preserves norm"
    (let [x [[1.0 2.0] [3.0 4.0]]
          copy-x (zb/zcopy x)]
      (is (approx= (zb/dznrm2 x) (zb/dznrm2 copy-x))
          "Copy should preserve norm")))

  (testing "zdotu vs zdotc difference"
    ;; For vector [0+i], zdotu([i], [i]) = i*i = -1
    ;; but zdotc([i], [i]) = conj(i)*i = -i*i = 1
    (let [v [[0.0 1.0]]
          zdotu-result (zb/zdotu v v)
          zdotc-result (zb/zdotc v v)]
      (is (complex-approx= [-1.0 0.0] zdotu-result)
          "zdotu: i*i = -1")
      (is (complex-approx= [1.0 0.0] zdotc-result)
          "zdotc: conj(i)*i = 1"))))

;; =============================================================================
;; Input Format Tests
;; =============================================================================

(deftest input-format-tests
  (testing "Accept map format for complex numbers"
    (let [result (zb/zdotu [{:real 1.0 :imag 0.0}] [{:real 1.0 :imag 0.0}])]
      (is (complex-approx= [1.0 0.0] result)
          "Map format should work")))

  (testing "Mixed formats in same call"
    (let [result (zb/zdotu [[1.0 0.0]] [{:real 1.0 :imag 0.0}])]
      (is (complex-approx= [1.0 0.0] result)
          "Mixed vector and map format should work"))))
