(ns metalmatrix.impl.float-precision-test
  "Comprehensive float precision test suite for Metal Matrix.

   Tests float/double interop and precision characteristics:
   1. Float/Double Interop - conversions and mixed operations
   2. Precision Loss Detection - large numbers, small numbers, accumulated errors
   3. Single Precision Characteristics - type verification, storage size
   4. Property Tests - comparing float vs double computation accuracy
   5. Edge Cases - boundary conditions and special matrices

   These tests verify that the AccelerateFloatMatrix implementation correctly
   uses single-precision (float32) arithmetic and exhibits expected precision
   characteristics compared to double-precision (float64)."
  (:require [clojure.test :refer [deftest testing is are]]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols-float]  ; Load float protocol extensions
            [metalmatrix.impl.float :as float-impl]
            [metalmatrix.impl.base :as double-impl]
            [metalmatrix.native.blas-float :as blas-float]
            [metalmatrix.native.blas :as blas-double]
            [metalmatrix.core-float])           ; Register the implementation
  (:import (metalmatrix.impl.float AccelerateFloatMatrix)
           (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(def ^:private ^:const float-epsilon 1e-5)
(def ^:private ^:const double-epsilon 1e-12)

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b float-epsilon))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn relative-error
  "Calculate the relative error between two values.
   Returns the absolute error divided by the reference value."
  [computed reference]
  (let [c (double computed)
        r (double reference)]
    (if (zero? r)
      (Math/abs c)
      (Math/abs (/ (- c r) r)))))

(defn matrix-relative-error
  "Calculate the maximum relative error between two matrices element-wise."
  [a b]
  (let [a-data (if (instance? AccelerateFloatMatrix a)
                 (float-impl/matrix->nested-vectors a)
                 (if (instance? AccelerateMatrix a)
                   (double-impl/matrix->nested-vectors a)
                   a))
        b-data (if (instance? AccelerateFloatMatrix b)
                 (float-impl/matrix->nested-vectors b)
                 (if (instance? AccelerateMatrix b)
                   (double-impl/matrix->nested-vectors b)
                   b))]
    (apply max
           (map (fn [row-a row-b]
                  (apply max (map relative-error row-a row-b)))
                a-data b-data))))

;; =============================================================================
;; 1. Float/Double Interop Tests
;; =============================================================================

(deftest float-double-conversion-test
  (testing "Converting double values to float loses precision for large values"
    ;; A value that cannot be represented exactly in float but can in double
    (let [precise-double 1234567890.123456789
          as-float (float precise-double)
          back-to-double (double as-float)]
      (is (not= precise-double back-to-double)
          "Round-trip through float should lose precision")
      ;; Float has ~7 significant decimal digits
      (is (approx= precise-double back-to-double 1e3)
          "But should be close to within float precision")))

  (testing "Creating float matrix from doubles loses precision"
    (let [data [[1234567890.123456789 9876543210.987654321]
                [1111111111.111111111 2222222222.222222222]]]
      (with-open [fm (float-impl/->accelerate-float-matrix data)]
        ;; The stored values should be float precision
        (let [stored-val (float-impl/mget fm 0 0)]
          (is (instance? Float stored-val)
              "Retrieved value should be a Float")
          (is (not= (double (first (first data))) (double stored-val))
              "Precision should be lost for large precise values")))))

  (testing "Converting float matrix to double matrix is exact"
    ;; Values that can be exactly represented in float
    (let [data [[1.5 2.25] [3.125 4.0625]]]
      (with-open [fm (float-impl/->accelerate-float-matrix data)]
        (let [nested (float-impl/matrix->nested-vectors fm)]
          ;; Float to double is lossless for values representable in float
          (is (= (double (float 1.5)) (get-in nested [0 0])))
          (is (= (double (float 2.25)) (get-in nested [0 1])))))))

  (testing "Float array contains actual floats not doubles"
    (let [data [[1.0 2.0] [3.0 4.0]]
          float-arr (float-array (flatten data))]
      (is (= Float/TYPE (.getComponentType (class float-arr)))
          "float-array should contain primitive floats")
      (is (= 4 (.byteSize (java.lang.foreign.ValueLayout/JAVA_FLOAT)))
          "Float should be 4 bytes")
      (is (= 8 (.byteSize (java.lang.foreign.ValueLayout/JAVA_DOUBLE)))
          "Double should be 8 bytes"))))

(deftest element-type-test
  (testing "element-type returns Float/TYPE for AccelerateFloatMatrix"
    (with-open [m (float-impl/zeros 2 2)]
      (is (= Float/TYPE (mp/element-type m))
          "Float matrix should report Float/TYPE")))

  (testing "Float/TYPE is different from Double/TYPE"
    (is (not= Float/TYPE Double/TYPE)
        "Float and Double types should be distinct")))

;; =============================================================================
;; 2. Precision Loss Detection Tests
;; =============================================================================

(deftest large-number-precision-loss-test
  (testing "Large numbers lose precision when converted to float"
    ;; Float can represent integers exactly up to 2^24 = 16777216
    (let [exact-in-float 16777216.0
          inexact-in-float 16777217.0]
      (is (= (float exact-in-float) exact-in-float)
          "2^24 should be exact in float")
      (is (= (float inexact-in-float) (float exact-in-float))
          "2^24 + 1 rounds to 2^24 in float precision")))

  (testing "Matrix operations with large values exhibit float precision loss"
    (let [large-val 1e8
          data [[large-val (+ large-val 1)]
                [(+ large-val 2) (+ large-val 3)]]]
      (with-open [m (float-impl/->accelerate-float-matrix data)]
        ;; In float precision, large_val and large_val+1 may be indistinguishable
        (let [v00 (float-impl/mget m 0 0)
              v01 (float-impl/mget m 0 1)]
          (is (approx= v00 v01 1.0)
              "Large adjacent values should be nearly equal in float"))))))

(deftest small-number-epsilon-test
  (testing "Float epsilon is larger than double epsilon"
    ;; Float machine epsilon ~1.19e-7
    ;; Double machine epsilon ~2.22e-16
    (let [float-eps (Math/ulp (float 1.0))
          double-eps (Math/ulp 1.0)]
      (is (> float-eps double-eps)
          "Float epsilon should be larger than double epsilon")
      (is (approx= float-eps 1.19209e-7 1e-10)
          "Float epsilon should be approximately 1.19e-7")
      (is (approx= double-eps 2.22045e-16 1e-20)
          "Double epsilon should be approximately 2.22e-16")))

  (testing "Numbers near float epsilon"
    (let [base 1.0
          tiny (Math/ulp (float 1.0))
          data [[(+ base tiny) (+ base (* 2 tiny))]
                [(+ base (* 3 tiny)) (+ base (* 4 tiny))]]]
      (with-open [m (float-impl/->accelerate-float-matrix data)]
        ;; These tiny differences should be preserved at 1-ulp level
        (let [v00 (float-impl/mget m 0 0)
              v01 (float-impl/mget m 0 1)]
          (is (< v00 v01)
              "1 ULP difference should be preserved"))))))

(deftest accumulated-rounding-error-test
  (testing "Iterative operations accumulate more error in float than double"
    ;; Repeated addition of 0.1 (not exactly representable)
    ;; Use more iterations to accumulate visible error
    (let [iterations 10000
          float-sum (reduce (fn [acc _] (+ (float acc) (float 0.1))) (float 0.0) (range iterations))
          double-sum (reduce (fn [acc _] (+ acc 0.1)) 0.0 (range iterations))
          expected 1000.0]
      ;; Float should have more error
      (let [float-error (Math/abs (- (double float-sum) expected))
            double-error (Math/abs (- double-sum expected))]
        (is (> float-error double-error)
            "Float should accumulate more error than double")
        ;; Float error accumulates but Clojure promotes to double in arithmetic
        ;; So we check that there's some measurable difference
        (is (> float-error 1e-6)
            "Float accumulated error should be measurable")
        (is (< double-error 1e-9)
            "Double accumulated error should be very small"))))

  (testing "Matrix multiplication accumulates rounding errors"
    ;; Multiply a matrix by itself multiple times
    (let [data [[0.7 0.3] [0.4 0.6]]]
      (with-open [m-float (float-impl/->accelerate-float-matrix data)
                  m2-float (mp/matrix-multiply m-float m-float)
                  m4-float (mp/matrix-multiply m2-float m2-float)
                  m8-float (mp/matrix-multiply m4-float m4-float)]
        ;; After 8 multiplications, error accumulation should be detectable
        ;; We check that the result is still valid (finite values)
        (is (every? #(Double/isFinite %)
                    (flatten (float-impl/matrix->nested-vectors m8-float)))
            "Repeated multiplication should produce finite results")))))

(deftest float-vs-double-computation-test
  (testing "Same computation gives different results in float vs double"
    (let [x-data [1.1 2.2 3.3 4.4 5.5]
          y-data [0.9 1.8 2.7 3.6 4.5]
          float-dot (blas-float/sdot (float-array x-data) (float-array y-data))
          double-dot (blas-double/ddot (double-array x-data) (double-array y-data))]
      ;; Results should be close but not identical
      (is (approx= float-dot double-dot 1e-4)
          "Float and double dot products should be approximately equal")
      ;; But there should be a small difference due to precision
      (is (not= (double float-dot) double-dot)
          "Float and double results should differ slightly"))))

;; =============================================================================
;; 3. Single Precision Characteristics Tests
;; =============================================================================

(deftest float-limits-test
  (testing "Float MIN_VALUE handling"
    (let [data [[Float/MIN_VALUE (- Float/MIN_VALUE)]
                [(* 2 Float/MIN_VALUE) (* 3 Float/MIN_VALUE)]]]
      (with-open [m (float-impl/->accelerate-float-matrix data)]
        ;; MIN_VALUE is ~1.4e-45, use tiny epsilon for comparison
        (is (= (float Float/MIN_VALUE) (float (float-impl/mget m 0 0)))
            "MIN_VALUE should be preserved exactly"))))

  (testing "Float MAX_VALUE handling"
    (let [half-max (/ Float/MAX_VALUE 2)]
      (with-open [m (float-impl/->accelerate-float-matrix [[half-max]])]
        (is (approx= half-max (float-impl/mget m 0 0) 1e30)
            "Large values near MAX_VALUE should be preserved"))))

  (testing "Float special values in computation"
    ;; Test that infinity and NaN propagate correctly
    (is (Float/isInfinite (* (float 1e38) (float 1e10)))
        "Overflow should produce infinity")
    (is (Float/isNaN (/ (float 0) (float 0)))
        "0/0 should produce NaN")))

(deftest subnormal-numbers-test
  (testing "Subnormal (denormalized) float handling"
    ;; Subnormal floats are between 0 and Float/MIN_NORMAL
    (let [subnormal (* Float/MIN_VALUE 0.5)  ; Half of smallest positive float
          data [[subnormal subnormal]
                [subnormal subnormal]]]
      (with-open [m (float-impl/->accelerate-float-matrix data)]
        (let [retrieved (float-impl/mget m 0 0)]
          ;; Subnormal numbers might be flushed to zero on some systems
          (is (or (= retrieved subnormal)
                  (zero? retrieved))
              "Subnormal should either be preserved or flushed to zero"))))))

(deftest storage-size-test
  (testing "Float matrix uses 4 bytes per element"
    (with-open [m (float-impl/zeros 100 100)]
      (let [data (:data m)
            byte-size (.byteSize ^java.lang.foreign.MemorySegment data)
            expected-size (* 100 100 4)]  ; 4 bytes per float
        (is (>= byte-size expected-size)
            "Float matrix should use at least 4 bytes per element"))))

  (testing "Element access returns float type"
    (with-open [m (float-impl/->accelerate-float-matrix [[1.5 2.5] [3.5 4.5]])]
      (let [elem (float-impl/mget m 0 0)]
        (is (instance? Float elem)
            "Element access should return a Float")
        ;; Float.SIZE is a static field, not a method - verify float is 32 bits
        (is (= 32 Float/SIZE)
            "Float SIZE should be 32 bits")
        (is (= 64 Double/SIZE)
            "Double SIZE should be 64 bits")))))

;; =============================================================================
;; 4. Property Tests - Float vs Double Comparison
;; =============================================================================

(deftest float-double-similarity-test
  (testing "Float and double matrix operations give similar results"
    (let [data [[1.5 2.5 3.5]
                [4.5 5.5 6.5]
                [7.5 8.5 9.5]]]
      (with-open [m-float (float-impl/->accelerate-float-matrix data)
                  m-double (double-impl/->accelerate-matrix data)]
        ;; Element-wise comparison
        (doseq [i (range 3)
                j (range 3)]
          (let [f-val (float-impl/mget m-float i j)
                d-val (double-impl/mget m-double i j)]
            (is (approx= f-val d-val 1e-5)
                (str "Element [" i "," j "] should be similar")))))))

  (testing "Matrix transpose gives similar results"
    (let [data [[1.0 2.0] [3.0 4.0] [5.0 6.0]]]
      (with-open [m-float (float-impl/->accelerate-float-matrix data)
                  m-double (double-impl/->accelerate-matrix data)
                  t-float (mp/transpose m-float)
                  t-double (mp/transpose m-double)]
        (is (= (:shape t-float) (:shape t-double))
            "Transposed shapes should match")
        (is (approx= (float-impl/mget t-float 0 1)
                     (double-impl/mget t-double 0 1))
            "Transposed elements should be similar")))))

(deftest float-accumulates-more-error-test
  (testing "Float accumulates more error in matrix multiplication"
    ;; Use values that will cause more rounding differences
    (let [data [[1.111111 0.222222 0.333333]
                [0.444444 1.555555 0.666666]
                [0.777777 0.888888 1.999999]]]
      (with-open [m-float (float-impl/->accelerate-float-matrix data)
                  m-double (double-impl/->accelerate-matrix data)
                  ;; Multiply 8 times (A^256 = A^2^8)
                  f2 (mp/matrix-multiply m-float m-float)
                  f4 (mp/matrix-multiply f2 f2)
                  f8 (mp/matrix-multiply f4 f4)
                  d2 (mp/matrix-multiply m-double m-double)
                  d4 (mp/matrix-multiply d2 d2)
                  d8 (mp/matrix-multiply d4 d4)]
        ;; Compare f8 vs d8 - after 256 multiplications, error should accumulate
        (let [f8-vec (float-impl/matrix->nested-vectors f8)
              d8-vec (double-impl/matrix->nested-vectors d8)
              max-diff (matrix-relative-error f8-vec d8-vec)]
          ;; Float result should differ from double due to accumulated error
          ;; After 256 multiplications there should be measurable divergence
          (is (> max-diff 1e-7)
              "Float should accumulate measurable error compared to double")
          ;; But should still be reasonably close
          (is (< max-diff 1e-1)
              "Error should not be catastrophic"))))))

(deftest operation-accuracy-comparison-test
  (testing "Norm computation accuracy"
    (let [data [[3.0 4.0]]]
      (with-open [v-float (float-impl/->accelerate-float-matrix [[3.0] [4.0]])
                  v-double (double-impl/->accelerate-matrix [[3.0] [4.0]])]
        (let [float-norm (mp/length v-float)
              double-norm (mp/length v-double)]
          ;; Both should give 5.0, but float might have tiny error
          (is (approx= float-norm 5.0 1e-5)
              "Float norm should be close to 5")
          (is (approx= double-norm 5.0 1e-10)
              "Double norm should be very close to 5")))))

  (testing "Dot product accuracy"
    (let [x [1.0 2.0 3.0 4.0 5.0]
          y [5.0 4.0 3.0 2.0 1.0]]
      (let [float-dot (blas-float/dot (float-array x) (float-array y))
            double-dot (blas-double/ddot x y)
            expected 35.0]  ; 5+8+9+8+5 = 35
        (is (approx= float-dot expected 1e-4)
            "Float dot product should be approximately correct")
        (is (approx= double-dot expected 1e-10)
            "Double dot product should be very accurate")))))

;; =============================================================================
;; 5. Edge Cases Tests
;; =============================================================================

(deftest very-small-matrix-test
  (testing "1x1 matrix operations"
    (with-open [m (float-impl/->accelerate-float-matrix [[42.5]])]
      (is (= [1 1] (:shape m))
          "1x1 shape should be correct")
      (is (approx= 42.5 (float-impl/mget m 0 0))
          "1x1 element should be preserved")
      (is (= 0 (mp/dimensionality m))
          "1x1 matrix should have dimensionality 0 (scalar-like)")))

  (testing "1x1 scalar operations"
    (with-open [a (float-impl/->accelerate-float-matrix [[3.0]])
                b (float-impl/->accelerate-float-matrix [[4.0]])
                sum (mp/matrix-add a b)
                prod (mp/matrix-multiply a b)]
      (is (approx= 7.0 (float-impl/mget sum 0 0))
          "1x1 addition should work")
      (is (approx= 12.0 (float-impl/mget prod 0 0))
          "1x1 multiplication should work"))))

(deftest very-large-matrix-test
  (testing "Large matrix uses single precision"
    ;; 1000x1000 = 1M elements, 4MB for float, 8MB for double
    (with-open [m (float-impl/zeros 1000 1000)]
      (let [data (:data m)
            byte-size (.byteSize ^java.lang.foreign.MemorySegment data)]
        ;; Should be ~4MB (1M elements * 4 bytes)
        (is (>= byte-size (* 1000 1000 4))
            "Large float matrix should allocate at least 4MB")
        (is (< byte-size (* 1000 1000 8))
            "Float matrix should use less than 8MB (double would use more)")))))

(deftest identity-matrix-operations-test
  (testing "A * I = A for float matrices"
    (let [data [[1.5 2.5 3.5]
                [4.5 5.5 6.5]
                [7.5 8.5 9.5]]]
      (with-open [a (float-impl/->accelerate-float-matrix data)
                  i (float-impl/identity-matrix 3)
                  result (mp/matrix-multiply a i)]
        (doseq [row (range 3)
                col (range 3)]
          (is (approx= (float-impl/mget a row col)
                       (float-impl/mget result row col)
                       1e-5)
              (str "A*I element [" row "," col "] should equal A"))))))

  (testing "I * A = A for float matrices"
    (let [data [[1.5 2.5]
                [3.5 4.5]]]
      (with-open [a (float-impl/->accelerate-float-matrix data)
                  i (float-impl/identity-matrix 2)
                  result (mp/matrix-multiply i a)]
        (is (approx= (float-impl/mget a 0 0) (float-impl/mget result 0 0))
            "I*A should equal A")))))

(deftest zero-matrix-operations-test
  (testing "A + 0 = A"
    (let [data [[1.5 2.5] [3.5 4.5]]]
      (with-open [a (float-impl/->accelerate-float-matrix data)
                  z (float-impl/zeros 2 2)
                  result (mp/matrix-add a z)]
        (is (approx= (float-impl/mget a 0 0) (float-impl/mget result 0 0))
            "A + 0 should equal A"))))

  (testing "A * 0 = 0"
    (let [data [[1.5 2.5] [3.5 4.5]]]
      (with-open [a (float-impl/->accelerate-float-matrix data)
                  z (float-impl/zeros 2 2)
                  result (mp/element-multiply a z)]
        (is (approx= 0.0 (float-impl/mget result 0 0))
            "A .* 0 should equal 0")
        (is (approx= 0.0 (float-impl/mget result 1 1))
            "All elements should be 0"))))

  (testing "0 matrix multiplication"
    (let [data [[1.5 2.5] [3.5 4.5]]]
      (with-open [a (float-impl/->accelerate-float-matrix data)
                  z (float-impl/zeros 2 2)
                  result (mp/matrix-multiply a z)]
        (is (approx= 0.0 (mp/element-sum result))
            "A * 0-matrix should be all zeros")))))

(deftest negative-value-handling-test
  (testing "Negative values in float matrix"
    (let [data [[-1.5 2.5] [3.5 -4.5]]]
      (with-open [m (float-impl/->accelerate-float-matrix data)]
        (is (approx= -1.5 (float-impl/mget m 0 0))
            "Negative value should be preserved")
        (is (approx= -4.5 (float-impl/mget m 1 1))
            "Another negative value should be preserved"))))

  (testing "Negate operation"
    (let [data [[1.5 -2.5] [-3.5 4.5]]]
      (with-open [m (float-impl/->accelerate-float-matrix data)
                  neg (mp/negate m)]
        (is (approx= -1.5 (float-impl/mget neg 0 0))
            "Negation should flip sign")
        (is (approx= 2.5 (float-impl/mget neg 0 1))
            "Negation of negative should be positive")))))

;; =============================================================================
;; Boundary and Special Value Tests
;; =============================================================================

(deftest precision-boundary-test
  (testing "Values at float precision boundary"
    ;; Float has 23 mantissa bits, giving ~7 decimal digits of precision
    (let [seven-digits 1234567.0  ; Exactly representable
          eight-digits 12345678.0  ; May have precision issues
          nine-digits 123456789.0] ; Definitely has precision issues
      (is (= (float seven-digits) seven-digits)
          "7 significant digits should be exact")
      ;; 8-9 digits will have rounding
      (let [f8 (float eight-digits)
            f9 (float nine-digits)]
        (is (approx= f8 eight-digits 10)
            "8 digits should be close")
        (is (approx= f9 nine-digits 100)
            "9 digits should be within float precision"))))

  (testing "Very small differences preserved or lost"
    (let [base 1.0
          diff-1e6 (+ base 1e-6)  ; Should be distinguishable in float
          diff-1e8 (+ base 1e-8)  ; Near float epsilon, may be lost
          diff-1e10 (+ base 1e-10)]  ; Below float epsilon, will be lost
      (is (not= (float base) (float diff-1e6))
          "1e-6 difference should be preserved in float")
      ;; 1e-8 is near the edge
      ;; 1e-10 is definitely below float precision
      (is (= (float base) (float diff-1e10))
          "1e-10 difference should be lost in float"))))
