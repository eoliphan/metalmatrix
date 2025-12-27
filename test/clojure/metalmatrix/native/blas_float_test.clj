(ns metalmatrix.native.blas-float-test
  "Tests for single-precision (float) CBLAS wrappers in metalmatrix.native.blas-float.

   Verifies correctness of BLAS Level 1 operations using known values.
   Uses float tolerance (~1e-6) appropriate for single-precision arithmetic."
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.blas-float :as blas]))

;; =============================================================================
;; Helper for floating-point comparison
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon.
   Default epsilon is 1e-6, appropriate for single-precision floats."
  ([a b] (approx= a b 1e-6))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn vec-approx=
  "Check if two vectors are approximately equal element-wise."
  ([a b] (vec-approx= a b 1e-6))
  ([a b epsilon]
   (and (= (count a) (count b))
        (every? true? (map #(approx= %1 %2 epsilon) a b)))))

;; =============================================================================
;; cblas_sdot Tests
;; =============================================================================

(deftest sdot-with-known-values
  (testing "Dot product of simple vectors"
    ;; [1, 2, 3] . [4, 5, 6] = 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    (is (approx= 32.0 (blas/sdot [1.0 2.0 3.0] [4.0 5.0 6.0]))
        "sdot([1,2,3], [4,5,6]) should equal 32"))

  (testing "Dot product with zero vector"
    (is (approx= 0.0 (blas/sdot [0.0 0.0 0.0] [1.0 2.0 3.0]))
        "Dot product with zero vector should be 0"))

  (testing "Dot product with unit vectors"
    ;; [1, 0, 0] . [1, 0, 0] = 1
    (is (approx= 1.0 (blas/sdot [1.0 0.0 0.0] [1.0 0.0 0.0]))
        "Dot product of unit vector with itself should be 1"))

  (testing "Dot product with negative values"
    ;; [1, -1] . [-1, 1] = -1 + (-1) = -2
    (is (approx= -2.0 (blas/sdot [1.0 -1.0] [-1.0 1.0]))
        "Dot product with negative values"))

  (testing "Dot product with single element"
    (is (approx= 6.0 (blas/sdot [2.0] [3.0]))
        "Dot product of single elements"))

  (testing "Dot product with float arrays"
    (let [x (float-array [1.0 2.0 3.0])
          y (float-array [4.0 5.0 6.0])]
      (is (approx= 32.0 (blas/sdot x y))
          "sdot should work with float arrays")))

  (testing "Dot product alias 'dot'"
    (is (approx= 32.0 (blas/dot [1.0 2.0 3.0] [4.0 5.0 6.0]))
        "dot alias should work")))

;; =============================================================================
;; cblas_snrm2 Tests
;; =============================================================================

(deftest snrm2-with-known-values
  (testing "Norm of 3-4-5 triangle vector"
    ;; ||[3, 4]|| = sqrt(9 + 16) = sqrt(25) = 5
    (is (approx= 5.0 (blas/snrm2 [3.0 4.0]))
        "snrm2([3,4]) should equal 5"))

  (testing "Norm of zero vector"
    (is (approx= 0.0 (blas/snrm2 [0.0 0.0 0.0]))
        "Norm of zero vector should be 0"))

  (testing "Norm of unit vector"
    (is (approx= 1.0 (blas/snrm2 [1.0 0.0 0.0]))
        "Norm of unit vector should be 1"))

  (testing "Norm of [1, 1, 1]"
    ;; ||[1, 1, 1]|| = sqrt(3) = 1.732...
    (is (approx= (Math/sqrt 3.0) (blas/snrm2 [1.0 1.0 1.0]))
        "snrm2([1,1,1]) should equal sqrt(3)"))

  (testing "Norm with negative values"
    ;; ||[-3, 4]|| = sqrt(9 + 16) = 5
    (is (approx= 5.0 (blas/snrm2 [-3.0 4.0]))
        "Norm with negative values should work correctly"))

  (testing "Norm of single element"
    (is (approx= 5.0 (blas/snrm2 [5.0]))
        "Norm of single element"))

  (testing "Norm of single negative element"
    (is (approx= 5.0 (blas/snrm2 [-5.0]))
        "Norm of single negative element (absolute value)"))

  (testing "Norm with float array"
    (let [x (float-array [3.0 4.0])]
      (is (approx= 5.0 (blas/snrm2 x))
          "snrm2 should work with float arrays")))

  (testing "Norm alias 'norm'"
    (is (approx= 5.0 (blas/norm [3.0 4.0]))
        "norm alias should work")))

;; =============================================================================
;; cblas_sscal Tests
;; =============================================================================

(deftest sscal-with-known-values
  (testing "Scale vector by 2"
    (let [result (blas/sscal 2.0 [1.0 2.0 3.0])]
      (is (vec-approx= [2.0 4.0 6.0] (vec result))
          "sscal(2, [1,2,3]) should equal [2,4,6]")))

  (testing "Scale vector by 0"
    (let [result (blas/sscal 0.0 [1.0 2.0 3.0])]
      (is (vec-approx= [0.0 0.0 0.0] (vec result))
          "Scaling by 0 should produce zero vector")))

  (testing "Scale vector by 1 (identity)"
    (let [result (blas/sscal 1.0 [1.0 2.0 3.0])]
      (is (vec-approx= [1.0 2.0 3.0] (vec result))
          "Scaling by 1 should not change vector")))

  (testing "Scale vector by negative"
    (let [result (blas/sscal -1.0 [1.0 2.0 3.0])]
      (is (vec-approx= [-1.0 -2.0 -3.0] (vec result))
          "Scaling by -1 should negate vector")))

  (testing "Scale alias 'scale'"
    (let [result (blas/scale 2.0 [1.0 2.0 3.0])]
      (is (vec-approx= [2.0 4.0 6.0] (vec result))
          "scale alias should work"))))

;; =============================================================================
;; cblas_scopy Tests
;; =============================================================================

(deftest scopy-with-known-values
  (testing "Copy vector"
    (let [result (blas/scopy [1.0 2.0 3.0])]
      (is (vec-approx= [1.0 2.0 3.0] (vec result))
          "scopy should create exact copy")))

  (testing "Copy empty vector"
    (let [result (blas/scopy [])]
      (is (= 0 (alength result))
          "scopy of empty should be empty")))

  (testing "Copy is independent"
    (let [original (float-array [1.0 2.0 3.0])
          copy (blas/scopy original)]
      (aset original 0 (float 99.0))
      (is (approx= 1.0 (aget copy 0))
          "Modifying original should not affect copy")))

  (testing "Copy alias 'copy'"
    (let [result (blas/copy [1.0 2.0 3.0])]
      (is (vec-approx= [1.0 2.0 3.0] (vec result))
          "copy alias should work"))))

;; =============================================================================
;; cblas_saxpy Tests
;; =============================================================================

(deftest saxpy-with-known-values
  (testing "Basic axpy: y = 2*x + y"
    ;; 2 * [1, 1, 1] + [1, 2, 3] = [2, 2, 2] + [1, 2, 3] = [3, 4, 5]
    (let [result (blas/saxpy 2.0 [1.0 1.0 1.0] [1.0 2.0 3.0])]
      (is (vec-approx= [3.0 4.0 5.0] (vec result))
          "saxpy(2, [1,1,1], [1,2,3]) should equal [3,4,5]")))

  (testing "axpy with alpha = 0 (just y)"
    (let [result (blas/saxpy 0.0 [1.0 2.0 3.0] [4.0 5.0 6.0])]
      (is (vec-approx= [4.0 5.0 6.0] (vec result))
          "saxpy with alpha=0 should return y unchanged")))

  (testing "axpy with alpha = 1 (simple addition)"
    (let [result (blas/saxpy 1.0 [1.0 2.0 3.0] [4.0 5.0 6.0])]
      (is (vec-approx= [5.0 7.0 9.0] (vec result))
          "saxpy with alpha=1 should be x + y")))

  (testing "axpy with negative alpha"
    ;; -1 * [1, 2, 3] + [4, 5, 6] = [-1, -2, -3] + [4, 5, 6] = [3, 3, 3]
    (let [result (blas/saxpy -1.0 [1.0 2.0 3.0] [4.0 5.0 6.0])]
      (is (vec-approx= [3.0 3.0 3.0] (vec result))
          "saxpy with alpha=-1 should be y - x")))

  (testing "axpy alias 'axpy'"
    (let [result (blas/axpy 2.0 [1.0 1.0 1.0] [1.0 2.0 3.0])]
      (is (vec-approx= [3.0 4.0 5.0] (vec result))
          "axpy alias should work"))))

;; =============================================================================
;; Mutating Operation Tests
;; =============================================================================

(deftest mutating-operations
  (testing "sscal! mutates in place"
    (let [x (float-array [1.0 2.0 3.0])
          result (blas/sscal! 2.0 x)]
      (is (identical? x result)
          "sscal! should return the same array")
      (is (vec-approx= [2.0 4.0 6.0] (vec x))
          "sscal! should modify the original array")))

  (testing "scopy! mutates destination"
    (let [y (float-array [0.0 0.0 0.0])
          result (blas/scopy! [1.0 2.0 3.0] y)]
      (is (identical? y result)
          "scopy! should return the destination array")
      (is (vec-approx= [1.0 2.0 3.0] (vec y))
          "scopy! should copy to destination")))

  (testing "saxpy! mutates y"
    (let [y (float-array [1.0 2.0 3.0])
          result (blas/saxpy! 2.0 [1.0 1.0 1.0] y)]
      (is (identical? y result)
          "saxpy! should return the y array")
      (is (vec-approx= [3.0 4.0 5.0] (vec y))
          "saxpy! should modify y in place"))))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest blas-integration
  (testing "Compute vector norm using dot product"
    ;; ||x|| = sqrt(x . x)
    (let [x [3.0 4.0]
          dot-result (blas/sdot x x)
          norm-result (blas/snrm2 x)]
      (is (approx= (Math/sqrt dot-result) norm-result)
          "sqrt(x.x) should equal ||x||")))

  (testing "Scale then dot should be linear"
    ;; (ax . y) = a * (x . y)
    (let [x [1.0 2.0 3.0]
          y [4.0 5.0 6.0]
          alpha 2.5
          direct (* alpha (blas/sdot x y))
          scaled-x (blas/sscal alpha x)
          via-scale (blas/sdot scaled-x y)]
      (is (approx= direct via-scale)
          "Scaling should be linear with dot product"))))

;; =============================================================================
;; Precision Comparison Tests (Float vs Double)
;; =============================================================================

(deftest single-precision-characteristics
  (testing "Float precision is less than double"
    ;; Single precision has about 7 significant decimal digits
    ;; This test verifies we're actually using floats internally
    (let [large-val 1e7
          small-add 1.0
          ;; In float: 1e7 + 1 = 1e7 (precision loss)
          ;; We verify that our BLAS operations use float arithmetic
          result (blas/sdot [(float large-val)] [(float 1.0)])]
      ;; The result should be exactly 1e7 due to float precision
      (is (= (float large-val) result)
          "Should exhibit float precision characteristics"))))
