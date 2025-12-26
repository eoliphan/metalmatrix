(ns metalmatrix.native.blas-test
  "Tests for CBLAS wrappers in metalmatrix.native.blas.

   Verifies correctness of BLAS Level 1 operations using known values."
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.blas :as blas]))

;; =============================================================================
;; Helper for floating-point comparison
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn vec-approx=
  "Check if two vectors are approximately equal element-wise."
  ([a b] (vec-approx= a b 1e-10))
  ([a b epsilon]
   (and (= (count a) (count b))
        (every? true? (map #(approx= %1 %2 epsilon) a b)))))

;; =============================================================================
;; cblas_ddot Tests
;; =============================================================================

(deftest ddot-with-known-values
  (testing "Dot product of simple vectors"
    ;; [1, 2, 3] . [4, 5, 6] = 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    (is (approx= 32.0 (blas/ddot [1.0 2.0 3.0] [4.0 5.0 6.0]))
        "ddot([1,2,3], [4,5,6]) should equal 32"))

  (testing "Dot product with zero vector"
    (is (approx= 0.0 (blas/ddot [0.0 0.0 0.0] [1.0 2.0 3.0]))
        "Dot product with zero vector should be 0"))

  (testing "Dot product with unit vectors"
    ;; [1, 0, 0] . [1, 0, 0] = 1
    (is (approx= 1.0 (blas/ddot [1.0 0.0 0.0] [1.0 0.0 0.0]))
        "Dot product of unit vector with itself should be 1"))

  (testing "Dot product with negative values"
    ;; [1, -1] . [-1, 1] = -1 + (-1) = -2
    (is (approx= -2.0 (blas/ddot [1.0 -1.0] [-1.0 1.0]))
        "Dot product with negative values"))

  (testing "Dot product with single element"
    (is (approx= 6.0 (blas/ddot [2.0] [3.0]))
        "Dot product of single elements"))

  (testing "Dot product with double arrays"
    (let [x (double-array [1.0 2.0 3.0])
          y (double-array [4.0 5.0 6.0])]
      (is (approx= 32.0 (blas/ddot x y))
          "ddot should work with double arrays")))

  (testing "Dot product alias 'dot'"
    (is (approx= 32.0 (blas/dot [1.0 2.0 3.0] [4.0 5.0 6.0]))
        "dot alias should work")))

;; =============================================================================
;; cblas_dnrm2 Tests
;; =============================================================================

(deftest dnrm2-with-known-values
  (testing "Norm of 3-4-5 triangle vector"
    ;; ||[3, 4]|| = sqrt(9 + 16) = sqrt(25) = 5
    (is (approx= 5.0 (blas/dnrm2 [3.0 4.0]))
        "dnrm2([3,4]) should equal 5"))

  (testing "Norm of zero vector"
    (is (approx= 0.0 (blas/dnrm2 [0.0 0.0 0.0]))
        "Norm of zero vector should be 0"))

  (testing "Norm of unit vector"
    (is (approx= 1.0 (blas/dnrm2 [1.0 0.0 0.0]))
        "Norm of unit vector should be 1"))

  (testing "Norm of [1, 1, 1]"
    ;; ||[1, 1, 1]|| = sqrt(3) ≈ 1.732
    (is (approx= (Math/sqrt 3.0) (blas/dnrm2 [1.0 1.0 1.0]))
        "dnrm2([1,1,1]) should equal sqrt(3)"))

  (testing "Norm with negative values"
    ;; ||[-3, 4]|| = sqrt(9 + 16) = 5
    (is (approx= 5.0 (blas/dnrm2 [-3.0 4.0]))
        "Norm with negative values should work correctly"))

  (testing "Norm of single element"
    (is (approx= 5.0 (blas/dnrm2 [5.0]))
        "Norm of single element"))

  (testing "Norm of single negative element"
    (is (approx= 5.0 (blas/dnrm2 [-5.0]))
        "Norm of single negative element (absolute value)"))

  (testing "Norm with double array"
    (let [x (double-array [3.0 4.0])]
      (is (approx= 5.0 (blas/dnrm2 x))
          "dnrm2 should work with double arrays")))

  (testing "Norm alias 'norm'"
    (is (approx= 5.0 (blas/norm [3.0 4.0]))
        "norm alias should work")))

;; =============================================================================
;; cblas_dscal Tests
;; =============================================================================

(deftest dscal-with-known-values
  (testing "Scale vector by 2"
    (let [result (blas/dscal 2.0 [1.0 2.0 3.0])]
      (is (vec-approx= [2.0 4.0 6.0] (vec result))
          "dscal(2, [1,2,3]) should equal [2,4,6]")))

  (testing "Scale vector by 0"
    (let [result (blas/dscal 0.0 [1.0 2.0 3.0])]
      (is (vec-approx= [0.0 0.0 0.0] (vec result))
          "Scaling by 0 should produce zero vector")))

  (testing "Scale vector by 1 (identity)"
    (let [result (blas/dscal 1.0 [1.0 2.0 3.0])]
      (is (vec-approx= [1.0 2.0 3.0] (vec result))
          "Scaling by 1 should not change vector")))

  (testing "Scale vector by negative"
    (let [result (blas/dscal -1.0 [1.0 2.0 3.0])]
      (is (vec-approx= [-1.0 -2.0 -3.0] (vec result))
          "Scaling by -1 should negate vector")))

  (testing "Scale alias 'scale'"
    (let [result (blas/scale 2.0 [1.0 2.0 3.0])]
      (is (vec-approx= [2.0 4.0 6.0] (vec result))
          "scale alias should work"))))

;; =============================================================================
;; cblas_dcopy Tests
;; =============================================================================

(deftest dcopy-with-known-values
  (testing "Copy vector"
    (let [result (blas/dcopy [1.0 2.0 3.0])]
      (is (vec-approx= [1.0 2.0 3.0] (vec result))
          "dcopy should create exact copy")))

  (testing "Copy empty vector"
    (let [result (blas/dcopy [])]
      (is (= 0 (alength result))
          "dcopy of empty should be empty")))

  (testing "Copy is independent"
    (let [original (double-array [1.0 2.0 3.0])
          copy (blas/dcopy original)]
      (aset original 0 99.0)
      (is (approx= 1.0 (aget copy 0))
          "Modifying original should not affect copy")))

  (testing "Copy alias 'copy'"
    (let [result (blas/copy [1.0 2.0 3.0])]
      (is (vec-approx= [1.0 2.0 3.0] (vec result))
          "copy alias should work"))))

;; =============================================================================
;; cblas_daxpy Tests
;; =============================================================================

(deftest daxpy-with-known-values
  (testing "Basic axpy: y = 2*x + y"
    ;; 2 * [1, 1, 1] + [1, 2, 3] = [2, 2, 2] + [1, 2, 3] = [3, 4, 5]
    (let [result (blas/daxpy 2.0 [1.0 1.0 1.0] [1.0 2.0 3.0])]
      (is (vec-approx= [3.0 4.0 5.0] (vec result))
          "daxpy(2, [1,1,1], [1,2,3]) should equal [3,4,5]")))

  (testing "axpy with alpha = 0 (just y)"
    (let [result (blas/daxpy 0.0 [1.0 2.0 3.0] [4.0 5.0 6.0])]
      (is (vec-approx= [4.0 5.0 6.0] (vec result))
          "daxpy with alpha=0 should return y unchanged")))

  (testing "axpy with alpha = 1 (simple addition)"
    (let [result (blas/daxpy 1.0 [1.0 2.0 3.0] [4.0 5.0 6.0])]
      (is (vec-approx= [5.0 7.0 9.0] (vec result))
          "daxpy with alpha=1 should be x + y")))

  (testing "axpy with negative alpha"
    ;; -1 * [1, 2, 3] + [4, 5, 6] = [-1, -2, -3] + [4, 5, 6] = [3, 3, 3]
    (let [result (blas/daxpy -1.0 [1.0 2.0 3.0] [4.0 5.0 6.0])]
      (is (vec-approx= [3.0 3.0 3.0] (vec result))
          "daxpy with alpha=-1 should be y - x")))

  (testing "axpy alias 'axpy'"
    (let [result (blas/axpy 2.0 [1.0 1.0 1.0] [1.0 2.0 3.0])]
      (is (vec-approx= [3.0 4.0 5.0] (vec result))
          "axpy alias should work"))))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest blas-integration
  (testing "Compute vector norm using dot product"
    ;; ||x|| = sqrt(x . x)
    (let [x [3.0 4.0]
          dot-result (blas/ddot x x)
          norm-result (blas/dnrm2 x)]
      (is (approx= (Math/sqrt dot-result) norm-result)
          "sqrt(x.x) should equal ||x||")))

  (testing "Scale then dot should be linear"
    ;; (ax . y) = a * (x . y)
    (let [x [1.0 2.0 3.0]
          y [4.0 5.0 6.0]
          alpha 2.5
          direct (* alpha (blas/ddot x y))
          scaled-x (blas/dscal alpha x)
          via-scale (blas/ddot scaled-x y)]
      (is (approx= direct via-scale)
          "Scaling should be linear with dot product"))))
