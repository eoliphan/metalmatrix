(ns metalmatrix.impl.type-detection-test
  "Tests for automatic type detection functionality."
  (:require [clojure.test :refer [deftest is testing]]
            [metalmatrix.impl.type-detection :as td]
            [metalmatrix.complex :as c]
            [metalmatrix.core :as mm]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.impl.complex :as complex-base]))

;; =============================================================================
;; complex-element? Tests
;; =============================================================================

(deftest complex-element?-test
  (testing "Vector representation [real imag]"
    (is (td/complex-element? [1 2]) "2-element vector with numbers is complex")
    (is (td/complex-element? [1.0 2.0]) "2-element vector with doubles is complex")
    (is (td/complex-element? [0 0]) "Zero complex is still complex")
    (is (not (td/complex-element? [1 2 3])) "3-element vector is not complex")
    (is (not (td/complex-element? [1])) "1-element vector is not complex")
    (is (not (td/complex-element? [])) "Empty vector is not complex")
    (is (not (td/complex-element? ["a" "b"])) "Non-numeric vector is not complex"))

  (testing "Map representation {:real r :imag i}"
    (is (td/complex-element? {:real 1 :imag 2}) "Map with :real and :imag is complex")
    (is (td/complex-element? {:real 1.0 :imag 2.0}) "Map with double values is complex")
    (is (td/complex-element? {:real 0 :imag 0 :extra "ignored"}) "Extra keys are ignored")
    (is (not (td/complex-element? {:real 1})) "Missing :imag is not complex")
    (is (not (td/complex-element? {:imag 2})) "Missing :real is not complex")
    (is (not (td/complex-element? {:real "a" :imag 2})) "Non-numeric :real is not complex")
    (is (not (td/complex-element? {:real 1 :imag "b"})) "Non-numeric :imag is not complex"))

  (testing "Complex record instance"
    (is (td/complex-element? (c/complex 1 2)) "Complex record is complex")
    (is (td/complex-element? (c/complex 0 0)) "Zero Complex record is complex")
    (is (td/complex-element? c/I) "Imaginary unit is complex"))

  (testing "Non-complex elements"
    (is (not (td/complex-element? 1)) "Integer is not complex")
    (is (not (td/complex-element? 1.0)) "Double is not complex")
    (is (not (td/complex-element? (float 1.0))) "Float is not complex")
    (is (not (td/complex-element? nil)) "nil is not complex")
    (is (not (td/complex-element? "string")) "String is not complex")))

;; =============================================================================
;; detect-element-type Tests
;; =============================================================================

(deftest detect-element-type-test
  (testing "Double detection (default for numeric types)"
    (is (= :double (td/detect-element-type 1)) "Integer -> :double")
    (is (= :double (td/detect-element-type 1234567890123)) "Long -> :double")
    (is (= :double (td/detect-element-type 1.0)) "Double -> :double")
    (is (= :double (td/detect-element-type (double 3.14))) "Explicit double -> :double")
    (is (= :double (td/detect-element-type 1/2)) "Ratio -> :double")
    (is (= :double (td/detect-element-type (bigdec 1.5))) "BigDecimal -> :double"))

  (testing "Float detection"
    (is (= :float (td/detect-element-type (float 1.0))) "Float instance -> :float")
    (is (= :float (td/detect-element-type (Float/valueOf 3.14))) "Float.valueOf -> :float"))

  (testing "Complex detection"
    (is (= :complex (td/detect-element-type [1 2])) "Vector pair -> :complex")
    (is (= :complex (td/detect-element-type {:real 1 :imag 2})) "Map -> :complex")
    (is (= :complex (td/detect-element-type (c/complex 1 2))) "Complex record -> :complex")))

;; =============================================================================
;; detect-data-type Tests
;; =============================================================================

(deftest detect-data-type-double-test
  (testing "Integer data -> :double"
    (is (= :double (td/detect-data-type [[1 2] [3 4]])) "2D integer matrix")
    (is (= :double (td/detect-data-type [1 2 3 4])) "1D integer vector")
    (is (= :double (td/detect-data-type [[1]])) "Single element"))

  (testing "Long data -> :double"
    (is (= :double (td/detect-data-type [[1234567890123 2] [3 4]])) "Long values"))

  (testing "Double data -> :double"
    (is (= :double (td/detect-data-type [[1.0 2.0] [3.0 4.0]])) "2D double matrix")
    (is (= :double (td/detect-data-type [1.5 2.5 3.5])) "1D double vector"))

  (testing "Mixed integer/double -> :double"
    (is (= :double (td/detect-data-type [[1 2.0] [3 4.5]])) "Mixed int and double"))

  (testing "Empty data -> :double (default)"
    (is (= :double (td/detect-data-type [])) "Empty vector")
    (is (= :double (td/detect-data-type [[]])) "Empty nested vector")))

(deftest detect-data-type-float-test
  (testing "All Float instances -> :float"
    (is (= :float (td/detect-data-type [[(float 1) (float 2)]
                                        [(float 3) (float 4)]]))
        "2D float matrix")
    (is (= :float (td/detect-data-type [(float 1) (float 2) (float 3)]))
        "1D float vector")
    (is (= :float (td/detect-data-type [[(Float/valueOf 1.5)]]))
        "Single float element"))

  (testing "Mixed Float and Double -> :double (widening)"
    (is (= :double (td/detect-data-type [[(float 1) 2.0]])) "Float + double")
    (is (= :double (td/detect-data-type [[(float 1) (float 2)]
                                         [(float 3) 4.0]]))
        "Mostly float with one double"))

  (testing "Mixed Float and Integer -> :double (widening)"
    (is (= :double (td/detect-data-type [[(float 1) 2]])) "Float + integer")))

(deftest detect-data-type-complex-test
  (testing "Vector complex representation"
    (is (= :complex (td/detect-data-type [[[1 0] [2 0]]
                                          [[3 0] [4 0]]]))
        "2D complex matrix (vector form)")
    ;; Note: [[1 0] [2 0] [3 0]] at depth 2 is ambiguous - could be 3x2 double matrix
    ;; or 1D complex vector. We interpret depth 2 as 2D matrix of numbers.
    ;; For 1D complex vectors, wrap in an extra level: [[[1 0] [2 0] [3 0]]]
    (is (= :complex (td/detect-data-type [[[1 0] [2 0] [3 0]]]))
        "1D complex vector (wrapped to distinguish from 3x2 double matrix)"))

  (testing "Map complex representation"
    (is (= :complex (td/detect-data-type [[{:real 1 :imag 0} {:real 2 :imag 0}]
                                          [{:real 3 :imag 0} {:real 4 :imag 0}]]))
        "2D complex matrix (map form)"))

  (testing "Complex record representation"
    (is (= :complex (td/detect-data-type [[(c/complex 1 0) (c/complex 2 0)]
                                          [(c/complex 3 0) (c/complex 4 0)]]))
        "2D complex matrix (Complex record form)"))

  (testing "Mixed complex representations"
    (is (= :complex (td/detect-data-type [[[1 2] {:real 3 :imag 4}]
                                          [(c/complex 5 6) [7 8]]]))
        "Mixed vector, map, and record forms")))

(deftest detect-data-type-mixed-widening-test
  (testing "Float + Complex -> :complex (widening to widest)"
    (is (= :complex (td/detect-data-type [[(float 1) [2 3]]]))
        "Float and complex vector")
    (is (= :complex (td/detect-data-type [[(float 1) (c/complex 2 3)]]))
        "Float and Complex record"))

  (testing "Double + Complex -> :complex (widening to widest)"
    (is (= :complex (td/detect-data-type [[1.0 [2 3]]]))
        "Double and complex vector")
    (is (= :complex (td/detect-data-type [[1.0 {:real 2 :imag 3}]]))
        "Double and complex map"))

  (testing "Integer + Complex -> :complex (widening)"
    (is (= :complex (td/detect-data-type [[1 [2 3]]]))
        "Integer and complex"))

  (testing "All three types -> :complex (widest type wins)"
    (is (= :complex (td/detect-data-type [[(float 1) 2.0 [3 4]]]))
        "Float, double, and complex")))

;; =============================================================================
;; matrix function with :auto type Tests
;; =============================================================================

(deftest matrix-auto-type-double-test
  (testing "Auto-detect double matrices"
    (let [m (mm/matrix [[1 2] [3 4]] :type :auto)]
      (is (= :double (mm/matrix-element-type m)) "Integer data -> double matrix")
      (is (instance? metalmatrix.impl.base.AccelerateMatrix m)))

    (let [m (mm/matrix [[1.0 2.0] [3.0 4.0]] :type :auto)]
      (is (= :double (mm/matrix-element-type m)) "Double data -> double matrix")
      (is (instance? metalmatrix.impl.base.AccelerateMatrix m)))))

(deftest matrix-auto-type-float-test
  (testing "Auto-detect float matrices"
    (let [m (mm/matrix [[(float 1) (float 2)]
                        [(float 3) (float 4)]] :type :auto)]
      (is (= :float (mm/matrix-element-type m)) "Float data -> float matrix")
      (is (instance? metalmatrix.impl.float.AccelerateFloatMatrix m)))))

(deftest matrix-auto-type-complex-test
  (testing "Auto-detect complex matrices (vector form)"
    (let [m (mm/matrix [[[1 0] [2 0]]
                        [[3 0] [4 0]]] :type :auto)]
      (is (= :complex (mm/matrix-element-type m)) "Complex vector data -> complex matrix")
      (is (instance? metalmatrix.impl.complex.AccelerateComplexMatrix m))))

  (testing "Auto-detect complex matrices (map form)"
    (let [m (mm/matrix [[{:real 1 :imag 0} {:real 2 :imag 0}]
                        [{:real 3 :imag 0} {:real 4 :imag 0}]] :type :auto)]
      (is (= :complex (mm/matrix-element-type m)) "Complex map data -> complex matrix")
      (is (instance? metalmatrix.impl.complex.AccelerateComplexMatrix m))))

  (testing "Auto-detect complex matrices (Complex record form)"
    (let [m (mm/matrix [[(c/complex 1 0) (c/complex 2 0)]
                        [(c/complex 3 0) (c/complex 4 0)]] :type :auto)]
      (is (= :complex (mm/matrix-element-type m)) "Complex record data -> complex matrix")
      (is (instance? metalmatrix.impl.complex.AccelerateComplexMatrix m)))))

(deftest matrix-auto-type-mixed-test
  (testing "Mixed float/double -> auto-detects double"
    (let [m (mm/matrix [[(float 1) 2.0]
                        [(float 3) 4.0]] :type :auto)]
      (is (= :double (mm/matrix-element-type m)) "Mixed -> double matrix")))

  (testing "Any complex present -> auto-detects complex"
    (let [m (mm/matrix [[1.0 [2 3]]
                        [4.0 [5 6]]] :type :auto)]
      (is (= :complex (mm/matrix-element-type m)) "Mixed with complex -> complex matrix"))))

(deftest matrix-explicit-vs-auto-test
  (testing "Explicit type overrides auto-detection"
    ;; Data looks like doubles but we force float
    (let [m (mm/matrix [[1 2] [3 4]] :type :float)]
      (is (= :float (mm/matrix-element-type m)) "Explicit :float overrides"))

    ;; Data looks like doubles but we force complex
    (let [m (mm/matrix [[1 2] [3 4]] :type :complex)]
      (is (= :complex (mm/matrix-element-type m)) "Explicit :complex overrides"))

    ;; Default is :double (not :auto)
    (let [m (mm/matrix [[1 2] [3 4]])]
      (is (= :double (mm/matrix-element-type m)) "Default is :double"))))

;; =============================================================================
;; Edge Cases
;; =============================================================================

(deftest edge-cases-test
  (testing "Single element matrices"
    (is (= :double (td/detect-data-type [[1]])) "Single int")
    (is (= :float (td/detect-data-type [[(float 1)]])) "Single float")
    (is (= :complex (td/detect-data-type [[[1 2]]])) "Single complex"))

  (testing "1D vectors (not nested)"
    (is (= :double (td/detect-data-type [1 2 3])) "1D int vector")
    (is (= :float (td/detect-data-type [(float 1) (float 2)])) "1D float vector"))

  (testing "Deeply nested structures"
    ;; At depth 3, inner 2-element vectors are detected as complex
    (is (= :complex (td/detect-data-type [[[1 2] [3 4]] [[5 6] [7 8]]]))
        "Depth 3 with 2-element vectors -> complex")))

(deftest vector-ambiguity-test
  (testing "Depth determines interpretation"
    ;; [[1 2]] has depth 2 -> treated as 1x2 matrix of doubles
    (is (= :double (td/detect-data-type [[1 2]])) "[[1 2]] is 1x2 double matrix (depth 2)")
    ;; [[[1 2]]] has depth 3 -> treated as 1x1 complex matrix
    (is (= :complex (td/detect-data-type [[[1 2]]])) "[[[1 2]]] is 1x1 complex matrix (depth 3)"))

  (testing "1D vector interpretation"
    ;; [1 2] as top-level data has depth 1 -> treated as 1D double vector
    (is (= :double (td/detect-data-type [1 2]))
        "Top-level [1 2] is 1D double vector (depth 1)")))
