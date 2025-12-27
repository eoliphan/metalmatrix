(ns metalmatrix.impl.coercion-test
  "Tests for cross-type coercion in Metal Matrix.

   Verifies:
   - Explicit conversion functions (to-float, to-double, to-complex)
   - Automatic coercion in mixed operations
   - Precision preservation/loss during conversions
   - Coercion hierarchy: float -> double -> complex
   - PCoercion protocol implementations"
  (:require [clojure.test :refer [deftest testing is]]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.coercion :as coerce]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.impl.complex :as complex-base]
            ;; Ensure protocol implementations are loaded
            [metalmatrix.impl.protocols.arithmetic]
            [metalmatrix.impl.protocols-float]
            [metalmatrix.impl.protocols-complex])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (metalmatrix.impl.float AccelerateFloatMatrix)
           (metalmatrix.impl.complex AccelerateComplexMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn float-approx=
  "Check if two numbers are approximately equal within float tolerance."
  [a b]
  (approx= a b 1e-5))

(defn complex-approx=
  "Check if two complex numbers [r1 i1] and [r2 i2] are approximately equal."
  ([[r1 i1] [r2 i2]] (complex-approx= r1 i1 r2 i2 1e-10))
  ([r1 i1 r2 i2 epsilon]
   (and (approx= r1 r2 epsilon)
        (approx= i1 i2 epsilon))))

;; =============================================================================
;; Type Hierarchy Tests
;; =============================================================================

(deftest type-hierarchy-test
  (testing "type-hierarchy ordering"
    (is (= 0 (get coerce/type-hierarchy :float)))
    (is (= 1 (get coerce/type-hierarchy :double)))
    (is (= 2 (get coerce/type-hierarchy :complex)))
    (is (< (get coerce/type-hierarchy :float)
           (get coerce/type-hierarchy :double)
           (get coerce/type-hierarchy :complex)))))

(deftest matrix-element-type-test
  (testing "matrix-element-type identifies matrix types correctly"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                dm (base/->accelerate-matrix [[1 2] [3 4]])
                cm (complex-base/->accelerate-complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])]
      (is (= :float (coerce/matrix-element-type fm)))
      (is (= :double (coerce/matrix-element-type dm)))
      (is (= :complex (coerce/matrix-element-type cm))))))

(deftest wider-type-test
  (testing "wider-type returns the wider type"
    (is (= :double (coerce/wider-type :float :double)))
    (is (= :double (coerce/wider-type :double :float)))
    (is (= :complex (coerce/wider-type :float :complex)))
    (is (= :complex (coerce/wider-type :complex :float)))
    (is (= :complex (coerce/wider-type :double :complex)))
    (is (= :complex (coerce/wider-type :complex :double)))
    (is (= :float (coerce/wider-type :float :float)))
    (is (= :double (coerce/wider-type :double :double)))
    (is (= :complex (coerce/wider-type :complex :complex)))))

;; =============================================================================
;; Explicit Conversion Tests: to-float
;; =============================================================================

(deftest to-float-from-float-test
  (testing "to-float from float (identity-like)"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (with-open [result (coerce/to-float fm)]
        (is (instance? AccelerateFloatMatrix result))
        (is (float-approx= 1.0 (float-base/mget result 0 0)))
        (is (float-approx= 4.0 (float-base/mget result 1 1)))))))

(deftest to-float-from-double-test
  (testing "to-float from double (narrowing conversion)"
    (with-open [dm (base/->accelerate-matrix [[1.5 2.5] [3.5 4.5]])]
      (with-open [result (coerce/to-float dm)]
        (is (instance? AccelerateFloatMatrix result))
        (is (float-approx= 1.5 (float-base/mget result 0 0)))
        (is (float-approx= 4.5 (float-base/mget result 1 1)))))))

(deftest to-float-from-complex-test
  (testing "to-float from complex (extracts real part, loses imaginary)"
    (with-open [cm (complex-base/->accelerate-complex-matrix [[[1.5 0.5] [2.5 1.5]]])]
      (with-open [result (coerce/to-float cm)]
        (is (instance? AccelerateFloatMatrix result))
        ;; Should only keep real parts
        (is (float-approx= 1.5 (float-base/mget result 0 0)))
        (is (float-approx= 2.5 (float-base/mget result 0 1)))))))

;; =============================================================================
;; Explicit Conversion Tests: to-double
;; =============================================================================

(deftest to-double-from-float-test
  (testing "to-double from float (widening conversion, no precision loss)"
    (with-open [fm (float-base/->accelerate-float-matrix [[1.5 2.5] [3.5 4.5]])]
      (with-open [result (coerce/to-double fm)]
        (is (instance? AccelerateMatrix result))
        (is (approx= 1.5 (base/mget result 0 0)))
        (is (approx= 4.5 (base/mget result 1 1)))))))

(deftest to-double-from-double-test
  (testing "to-double from double (identity-like)"
    (with-open [dm (base/->accelerate-matrix [[1 2] [3 4]])]
      (with-open [result (coerce/to-double dm)]
        (is (instance? AccelerateMatrix result))
        (is (approx= 1.0 (base/mget result 0 0)))
        (is (approx= 4.0 (base/mget result 1 1)))))))

(deftest to-double-from-complex-test
  (testing "to-double from complex (extracts real part, loses imaginary)"
    (with-open [cm (complex-base/->accelerate-complex-matrix [[[3.14 2.71] [1.41 1.73]]])]
      (with-open [result (coerce/to-double cm)]
        (is (instance? AccelerateMatrix result))
        ;; Should only keep real parts
        (is (approx= 3.14 (base/mget result 0 0)))
        (is (approx= 1.41 (base/mget result 0 1)))))))

;; =============================================================================
;; Explicit Conversion Tests: to-complex
;; =============================================================================

(deftest to-complex-from-float-test
  (testing "to-complex from float (widening, imaginary = 0)"
    (with-open [fm (float-base/->accelerate-float-matrix [[1.5 2.5] [3.5 4.5]])]
      (with-open [result (coerce/to-complex fm)]
        (is (instance? AccelerateComplexMatrix result))
        (let [[r i] (complex-base/mget result 0 0)]
          (is (approx= 1.5 r))
          (is (approx= 0.0 i)))
        (let [[r i] (complex-base/mget result 1 1)]
          (is (approx= 4.5 r))
          (is (approx= 0.0 i)))))))

(deftest to-complex-from-double-test
  (testing "to-complex from double (widening, imaginary = 0)"
    (with-open [dm (base/->accelerate-matrix [[1.5 2.5] [3.5 4.5]])]
      (with-open [result (coerce/to-complex dm)]
        (is (instance? AccelerateComplexMatrix result))
        (let [[r i] (complex-base/mget result 0 0)]
          (is (approx= 1.5 r))
          (is (approx= 0.0 i)))
        (let [[r i] (complex-base/mget result 1 1)]
          (is (approx= 4.5 r))
          (is (approx= 0.0 i)))))))

(deftest to-complex-from-complex-test
  (testing "to-complex from complex (copy)"
    (with-open [cm (complex-base/->accelerate-complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])]
      (with-open [result (coerce/to-complex cm)]
        (is (instance? AccelerateComplexMatrix result))
        (is (complex-approx= [1 2] (complex-base/mget result 0 0)))
        (is (complex-approx= [7 8] (complex-base/mget result 1 1)))))))

;; =============================================================================
;; Precision Preservation/Loss Tests
;; =============================================================================

(deftest float-to-double-preserves-precision-test
  (testing "float->double conversion preserves all float precision"
    (with-open [fm (float-base/->accelerate-float-matrix [[1.23456789 2.34567891]])]
      (with-open [result (coerce/float->double fm)]
        ;; Float only has ~7 decimal digits of precision
        ;; After widening to double, the value should match the original float
        (is (instance? AccelerateMatrix result))
        (is (approx= (float 1.23456789) (base/mget result 0 0) 1e-6))))))

(deftest double-to-float-may-lose-precision-test
  (testing "double->float conversion may lose precision"
    (let [precise-value 1.23456789012345]
      (with-open [dm (base/->accelerate-matrix [[precise-value]])]
        (with-open [result (coerce/double->float dm)]
          (is (instance? AccelerateFloatMatrix result))
          ;; Float has less precision than double
          ;; The converted value should be close but may not be exact
          (is (float-approx= precise-value (float-base/mget result 0 0))))))))

;; =============================================================================
;; PCoercion Protocol Tests
;; =============================================================================

(deftest coerce-param-float-matrix-test
  (testing "PCoercion for AccelerateFloatMatrix"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                fm2 (float-base/->accelerate-float-matrix [[5 6] [7 8]])
                dm (base/->accelerate-matrix [[1 2] [3 4]])]
      ;; Same type - should return the param unchanged
      (is (identical? fm2 (coerce/coerce-param fm fm2)))
      ;; Wider type (double) - should return nil to signal promotion needed
      (is (nil? (coerce/coerce-param fm dm)))
      ;; Scalar - should create a float matrix
      (let [result (coerce/coerce-param fm 5.0)]
        (is (instance? AccelerateFloatMatrix result))))))

(deftest coerce-param-double-matrix-test
  (testing "PCoercion for AccelerateMatrix (double)"
    (with-open [dm (base/->accelerate-matrix [[1 2] [3 4]])
                dm2 (base/->accelerate-matrix [[5 6] [7 8]])
                fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                cm (complex-base/->accelerate-complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])]
      ;; Same type - should return the param unchanged
      (is (identical? dm2 (coerce/coerce-param dm dm2)))
      ;; Narrower type (float) - should widen to double
      (let [result (coerce/coerce-param dm fm)]
        (is (instance? AccelerateMatrix result))
        (when (instance? AccelerateMatrix result)
          (.close ^AccelerateMatrix result)))
      ;; Wider type (complex) - should return nil to signal promotion needed
      (is (nil? (coerce/coerce-param dm cm)))
      ;; Scalar - should create a double matrix
      (let [result (coerce/coerce-param dm 5.0)]
        (is (instance? AccelerateMatrix result))
        (when (instance? AccelerateMatrix result)
          (.close ^AccelerateMatrix result))))))

(deftest coerce-param-complex-matrix-test
  (testing "PCoercion for AccelerateComplexMatrix"
    (with-open [cm (complex-base/->accelerate-complex-matrix [[[1 2] [3 4]]])
                cm2 (complex-base/->accelerate-complex-matrix [[[5 6] [7 8]]])
                dm (base/->accelerate-matrix [[1 2]])
                fm (float-base/->accelerate-float-matrix [[1 2]])]
      ;; Same type - should return the param unchanged
      (is (identical? cm2 (coerce/coerce-param cm cm2)))
      ;; Narrower type (double) - should widen to complex
      (let [result (coerce/coerce-param cm dm)]
        (is (instance? AccelerateComplexMatrix result))
        (when (instance? AccelerateComplexMatrix result)
          (.close ^AccelerateComplexMatrix result)))
      ;; Narrower type (float) - should widen to complex
      (let [result (coerce/coerce-param cm fm)]
        (is (instance? AccelerateComplexMatrix result))
        (when (instance? AccelerateComplexMatrix result)
          (.close ^AccelerateComplexMatrix result)))
      ;; Scalar - should create a complex matrix
      (let [result (coerce/coerce-param cm 5.0)]
        (is (instance? AccelerateComplexMatrix result))
        (when (instance? AccelerateComplexMatrix result)
          (.close ^AccelerateComplexMatrix result))))))

;; =============================================================================
;; Mixed Operation Tests: float + double -> double
;; =============================================================================

(deftest float-plus-double-equals-double-test
  (testing "float + double = double (promotes float to double)"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                dm (base/->accelerate-matrix [[10 20] [30 40]])]
      (let [result (mp/matrix-add fm dm)]
        (is (instance? AccelerateMatrix result)
            "Result should be AccelerateMatrix (double)")
        (when (instance? AccelerateMatrix result)
          (is (approx= 11.0 (base/mget result 0 0)))
          (is (approx= 44.0 (base/mget result 1 1)))
          (.close ^AccelerateMatrix result))))))

(deftest double-plus-float-equals-double-test
  (testing "double + float = double (promotes float to double)"
    (with-open [dm (base/->accelerate-matrix [[10 20] [30 40]])
                fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (let [result (mp/matrix-add dm fm)]
        (is (instance? AccelerateMatrix result)
            "Result should be AccelerateMatrix (double)")
        (when (instance? AccelerateMatrix result)
          (is (approx= 11.0 (base/mget result 0 0)))
          (is (approx= 44.0 (base/mget result 1 1)))
          (.close ^AccelerateMatrix result))))))

;; =============================================================================
;; Mixed Operation Tests: double + complex -> complex
;; =============================================================================

(deftest double-plus-complex-equals-complex-test
  (testing "double + complex = complex (promotes double to complex)"
    (with-open [dm (base/->accelerate-matrix [[10 20] [30 40]])
                cm (complex-base/->accelerate-complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])]
      (let [result (mp/matrix-add dm cm)]
        (is (instance? AccelerateComplexMatrix result)
            "Result should be AccelerateComplexMatrix")
        (when (instance? AccelerateComplexMatrix result)
          ;; (10+0i) + (1+2i) = (11+2i)
          (is (complex-approx= [11 2] (complex-base/mget result 0 0)))
          ;; (40+0i) + (7+8i) = (47+8i)
          (is (complex-approx= [47 8] (complex-base/mget result 1 1)))
          (.close ^AccelerateComplexMatrix result))))))

(deftest complex-plus-double-equals-complex-test
  (testing "complex + double = complex"
    (with-open [cm (complex-base/->accelerate-complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])
                dm (base/->accelerate-matrix [[10 20] [30 40]])]
      (let [result (mp/matrix-add cm dm)]
        (is (instance? AccelerateComplexMatrix result)
            "Result should be AccelerateComplexMatrix")
        (when (instance? AccelerateComplexMatrix result)
          (is (complex-approx= [11 2] (complex-base/mget result 0 0)))
          (is (complex-approx= [47 8] (complex-base/mget result 1 1)))
          (.close ^AccelerateComplexMatrix result))))))

;; =============================================================================
;; Mixed Operation Tests: float + complex -> complex
;; =============================================================================

(deftest float-plus-complex-equals-complex-test
  (testing "float + complex = complex (promotes float to complex)"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                cm (complex-base/->accelerate-complex-matrix [[[10 1] [20 2]] [[30 3] [40 4]]])]
      (let [result (mp/matrix-add fm cm)]
        (is (instance? AccelerateComplexMatrix result)
            "Result should be AccelerateComplexMatrix")
        (when (instance? AccelerateComplexMatrix result)
          ;; (1+0i) + (10+1i) = (11+1i)
          (is (complex-approx= [11 1] (complex-base/mget result 0 0)))
          ;; (4+0i) + (40+4i) = (44+4i)
          (is (complex-approx= [44 4] (complex-base/mget result 1 1)))
          (.close ^AccelerateComplexMatrix result))))))

;; =============================================================================
;; Mixed Operation Tests: Matrix Multiplication
;; =============================================================================

(deftest float-times-double-equals-double-test
  (testing "float @ double = double for matrix multiply"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                dm (base/->accelerate-matrix [[5 6] [7 8]])]
      (let [result (mp/matrix-multiply fm dm)]
        (is (instance? AccelerateMatrix result)
            "Result should be AccelerateMatrix (double)")
        (when (instance? AccelerateMatrix result)
          ;; [[1 2] [3 4]] @ [[5 6] [7 8]] = [[19 22] [43 50]]
          (is (approx= 19.0 (base/mget result 0 0)))
          (is (approx= 22.0 (base/mget result 0 1)))
          (is (approx= 43.0 (base/mget result 1 0)))
          (is (approx= 50.0 (base/mget result 1 1)))
          (.close ^AccelerateMatrix result))))))

(deftest double-times-complex-equals-complex-test
  (testing "double @ complex = complex for matrix multiply"
    (with-open [dm (base/->accelerate-matrix [[1 0] [0 1]])  ; Identity
                cm (complex-base/->accelerate-complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])]
      (let [result (mp/matrix-multiply dm cm)]
        (is (instance? AccelerateComplexMatrix result)
            "Result should be AccelerateComplexMatrix")
        (when (instance? AccelerateComplexMatrix result)
          ;; Identity @ cm = cm
          (is (complex-approx= [1 2] (complex-base/mget result 0 0)))
          (is (complex-approx= [7 8] (complex-base/mget result 1 1)))
          (.close ^AccelerateComplexMatrix result))))))

;; =============================================================================
;; coerce-pair Tests
;; =============================================================================

(deftest coerce-pair-test
  (testing "coerce-pair promotes both matrices to wider type"
    (with-open [fm (float-base/->accelerate-float-matrix [[1 2]])
                dm (base/->accelerate-matrix [[3 4]])]
      (let [[a b t] (coerce/coerce-pair fm dm)]
        (is (= :double t))
        (is (instance? AccelerateMatrix a))
        (is (instance? AccelerateMatrix b))
        (when (instance? AccelerateMatrix a) (.close ^AccelerateMatrix a))
        (when (instance? AccelerateMatrix b) (.close ^AccelerateMatrix b))))

    (with-open [dm (base/->accelerate-matrix [[1 2]])
                cm (complex-base/->accelerate-complex-matrix [[[3 0] [4 0]]])]
      (let [[a b t] (coerce/coerce-pair dm cm)]
        (is (= :complex t))
        (is (instance? AccelerateComplexMatrix a))
        (is (instance? AccelerateComplexMatrix b))
        (when (instance? AccelerateComplexMatrix a) (.close ^AccelerateComplexMatrix a))
        (when (instance? AccelerateComplexMatrix b) (.close ^AccelerateComplexMatrix b))))))
