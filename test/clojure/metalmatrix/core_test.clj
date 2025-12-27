(ns metalmatrix.core-test
  "Tests for type-dispatched matrix construction in metalmatrix.core.

   This namespace tests the unified matrix construction API that supports
   multiple element types (:double, :float, :complex) through type dispatch."
  (:require [clojure.test :refer [deftest testing is are]]
            [metalmatrix.core :as mm]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.impl.complex :as complex-base])
  (:import [metalmatrix.impl.base AccelerateMatrix]
           [metalmatrix.impl.float AccelerateFloatMatrix]
           [metalmatrix.impl.complex AccelerateComplexMatrix]))

;; =============================================================================
;; Type-Dispatched Matrix Construction Tests
;; =============================================================================

(deftest matrix-default-type-test
  (testing "matrix without :type argument creates double matrix by default"
    (let [m (mm/matrix [[1 2] [3 4]])]
      (is (instance? AccelerateMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= 1.0 (base/mget m 0 0)))
      (is (= 4.0 (base/mget m 1 1))))))

(deftest matrix-explicit-double-test
  (testing "matrix with :type :double creates double matrix"
    (let [m (mm/matrix [[1 2 3] [4 5 6]] :type :double)]
      (is (instance? AccelerateMatrix m))
      (is (= [2 3] (:shape m)))
      (is (= 1.0 (base/mget m 0 0)))
      (is (= 6.0 (base/mget m 1 2))))))

(deftest matrix-float-type-test
  (testing "matrix with :type :float creates float matrix"
    (let [m (mm/matrix [[1 2] [3 4]] :type :float)]
      (is (instance? AccelerateFloatMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= (float 1.0) (float-base/mget m 0 0)))
      (is (= (float 4.0) (float-base/mget m 1 1))))))

(deftest matrix-complex-type-test
  (testing "matrix with :type :complex creates complex matrix"
    (let [m (mm/matrix [[[1 2] [3 4]] [[5 6] [7 8]]] :type :complex)]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= [1.0 2.0] (complex-base/mget m 0 0)))  ; 1+2i
      (is (= [7.0 8.0] (complex-base/mget m 1 1))))))  ; 7+8i

(deftest matrix-unknown-type-error-test
  (testing "matrix with unknown type throws IllegalArgumentException"
    (is (thrown-with-msg? IllegalArgumentException
                          #"Unknown matrix type: :invalid"
                          (mm/matrix [[1 2] [3 4]] :type :invalid)))
    (is (thrown-with-msg? IllegalArgumentException
                          #"Unknown matrix type: :integer"
                          (mm/matrix [[1 2] [3 4]] :type :integer)))))

;; =============================================================================
;; Zeros Factory Function Tests
;; =============================================================================

(deftest zeros-default-type-test
  (testing "zeros without :type creates double matrix"
    (let [m (mm/zeros 3 4)]
      (is (instance? AccelerateMatrix m))
      (is (= [3 4] (:shape m)))
      (is (= 0.0 (base/mget m 0 0)))
      (is (= 0.0 (base/mget m 2 3))))))

(deftest zeros-double-type-test
  (testing "zeros with :type :double creates double matrix"
    (let [m (mm/zeros 2 2 :type :double)]
      (is (instance? AccelerateMatrix m))
      (is (= 0.0 (base/mget m 0 0))))))

(deftest zeros-float-type-test
  (testing "zeros with :type :float creates float matrix"
    (let [m (mm/zeros 2 3 :type :float)]
      (is (instance? AccelerateFloatMatrix m))
      (is (= [2 3] (:shape m)))
      (is (= (float 0.0) (float-base/mget m 0 0)))
      (is (= (float 0.0) (float-base/mget m 1 2))))))

(deftest zeros-complex-type-test
  (testing "zeros with :type :complex creates complex matrix"
    (let [m (mm/zeros 2 2 :type :complex)]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= [0.0 0.0] (complex-base/mget m 0 0)))
      (is (= [0.0 0.0] (complex-base/mget m 1 1))))))

(deftest zeros-unknown-type-error-test
  (testing "zeros with unknown type throws IllegalArgumentException"
    (is (thrown-with-msg? IllegalArgumentException
                          #"Unknown matrix type"
                          (mm/zeros 2 2 :type :invalid)))))

;; =============================================================================
;; Ones Factory Function Tests
;; =============================================================================

(deftest ones-default-type-test
  (testing "ones without :type creates double matrix"
    (let [m (mm/ones 3 3)]
      (is (instance? AccelerateMatrix m))
      (is (= [3 3] (:shape m)))
      (is (= 1.0 (base/mget m 0 0)))
      (is (= 1.0 (base/mget m 2 2))))))

(deftest ones-double-type-test
  (testing "ones with :type :double creates double matrix"
    (let [m (mm/ones 2 2 :type :double)]
      (is (instance? AccelerateMatrix m))
      (is (= 1.0 (base/mget m 1 0))))))

(deftest ones-float-type-test
  (testing "ones with :type :float creates float matrix"
    (let [m (mm/ones 2 3 :type :float)]
      (is (instance? AccelerateFloatMatrix m))
      (is (= [2 3] (:shape m)))
      (is (= (float 1.0) (float-base/mget m 0 0)))
      (is (= (float 1.0) (float-base/mget m 1 2))))))

(deftest ones-complex-type-test
  (testing "ones with :type :complex creates complex matrix with (1+0i)"
    (let [m (mm/ones 2 2 :type :complex)]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= [1.0 0.0] (complex-base/mget m 0 0)))  ; 1+0i
      (is (= [1.0 0.0] (complex-base/mget m 1 1))))))

(deftest ones-unknown-type-error-test
  (testing "ones with unknown type throws IllegalArgumentException"
    (is (thrown-with-msg? IllegalArgumentException
                          #"Unknown matrix type"
                          (mm/ones 2 2 :type :unknown)))))

;; =============================================================================
;; Identity Matrix Factory Function Tests
;; =============================================================================

(deftest identity-matrix-default-type-test
  (testing "identity-matrix without :type creates double identity"
    (let [m (mm/identity-matrix 3)]
      (is (instance? AccelerateMatrix m))
      (is (= [3 3] (:shape m)))
      ;; Check diagonal elements are 1
      (is (= 1.0 (base/mget m 0 0)))
      (is (= 1.0 (base/mget m 1 1)))
      (is (= 1.0 (base/mget m 2 2)))
      ;; Check off-diagonal elements are 0
      (is (= 0.0 (base/mget m 0 1)))
      (is (= 0.0 (base/mget m 1 0)))
      (is (= 0.0 (base/mget m 0 2))))))

(deftest identity-matrix-double-type-test
  (testing "identity-matrix with :type :double creates double identity"
    (let [m (mm/identity-matrix 2 :type :double)]
      (is (instance? AccelerateMatrix m))
      (is (= 1.0 (base/mget m 0 0)))
      (is (= 1.0 (base/mget m 1 1)))
      (is (= 0.0 (base/mget m 0 1))))))

(deftest identity-matrix-float-type-test
  (testing "identity-matrix with :type :float creates float identity"
    (let [m (mm/identity-matrix 3 :type :float)]
      (is (instance? AccelerateFloatMatrix m))
      (is (= [3 3] (:shape m)))
      ;; Check diagonal
      (is (= (float 1.0) (float-base/mget m 0 0)))
      (is (= (float 1.0) (float-base/mget m 1 1)))
      (is (= (float 1.0) (float-base/mget m 2 2)))
      ;; Check off-diagonal
      (is (= (float 0.0) (float-base/mget m 0 1)))
      (is (= (float 0.0) (float-base/mget m 2 0))))))

(deftest identity-matrix-complex-type-test
  (testing "identity-matrix with :type :complex creates complex identity"
    (let [m (mm/identity-matrix 2 :type :complex)]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (:shape m)))
      ;; Diagonal: 1+0i
      (is (= [1.0 0.0] (complex-base/mget m 0 0)))
      (is (= [1.0 0.0] (complex-base/mget m 1 1)))
      ;; Off-diagonal: 0+0i
      (is (= [0.0 0.0] (complex-base/mget m 0 1)))
      (is (= [0.0 0.0] (complex-base/mget m 1 0))))))

(deftest identity-matrix-unknown-type-error-test
  (testing "identity-matrix with unknown type throws IllegalArgumentException"
    (is (thrown-with-msg? IllegalArgumentException
                          #"Unknown matrix type"
                          (mm/identity-matrix 3 :type :bigdecimal)))))

;; =============================================================================
;; Eye Alias Tests
;; =============================================================================

(deftest eye-alias-test
  (testing "eye is an alias for identity-matrix"
    (is (= mm/identity-matrix mm/eye))))

(deftest eye-double-test
  (testing "eye creates double identity matrix"
    (let [m (mm/eye 3)]
      (is (instance? AccelerateMatrix m))
      (is (= 1.0 (base/mget m 0 0)))
      (is (= 0.0 (base/mget m 0 1))))))

(deftest eye-float-test
  (testing "eye with :type :float creates float identity matrix"
    (let [m (mm/eye 2 :type :float)]
      (is (instance? AccelerateFloatMatrix m))
      (is (= (float 1.0) (float-base/mget m 0 0))))))

(deftest eye-complex-test
  (testing "eye with :type :complex creates complex identity matrix"
    (let [m (mm/eye 2 :type :complex)]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [1.0 0.0] (complex-base/mget m 0 0))))))

;; =============================================================================
;; Type-Specific Direct Constructor Tests
;; =============================================================================

(deftest accelerate-matrix-constructor-test
  (testing "accelerate-matrix creates double matrix directly"
    (let [m (mm/accelerate-matrix [[1 2] [3 4]])]
      (is (instance? AccelerateMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= 1.0 (base/mget m 0 0))))))

(deftest accelerate-float-matrix-constructor-test
  (testing "accelerate-float-matrix creates float matrix directly"
    (let [m (mm/accelerate-float-matrix [[1 2] [3 4]])]
      (is (instance? AccelerateFloatMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= (float 1.0) (float-base/mget m 0 0))))))

(deftest accelerate-complex-matrix-constructor-test
  (testing "accelerate-complex-matrix creates complex matrix directly"
    (let [m (mm/accelerate-complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (:shape m)))
      (is (= [1.0 2.0] (complex-base/mget m 0 0))))))

;; =============================================================================
;; Implementation Info Tests
;; =============================================================================

(deftest implementation-info-test
  (testing "implementation-info returns info for all types"
    (let [info (mm/implementation-info)]
      (is (contains? info :accelerate))
      (is (contains? info :accelerate-float))
      (is (contains? info :accelerate-complex))
      (is (= :accelerate (:implementation (:accelerate info))))
      (is (= :accelerate-float (:implementation (:accelerate-float info))))
      (is (= :accelerate-complex (:implementation (:accelerate-complex info)))))))

(deftest implementation-info-by-type-test
  (testing "implementation-info with type argument returns specific info"
    (is (= :accelerate (:implementation (mm/implementation-info :double))))
    (is (= :accelerate-float (:implementation (mm/implementation-info :float))))
    (is (= :accelerate-complex (:implementation (mm/implementation-info :complex))))
    (is (thrown? IllegalArgumentException
                 (mm/implementation-info :invalid)))))

;; =============================================================================
;; Column-Major Option Tests
;; =============================================================================

(deftest zeros-column-major-option-test
  (testing "zeros respects :column-major? option"
    (let [m1 (mm/zeros 2 2 :column-major? true)
          m2 (mm/zeros 2 2 :column-major? false)]
      (is (:column-major? m1))
      (is (not (:column-major? m2))))))

(deftest ones-column-major-option-test
  (testing "ones respects :column-major? option"
    (let [m1 (mm/ones 2 2 :column-major? true)
          m2 (mm/ones 2 2 :column-major? false)]
      (is (:column-major? m1))
      (is (not (:column-major? m2))))))

(deftest identity-matrix-column-major-option-test
  (testing "identity-matrix respects :column-major? option"
    (let [m1 (mm/identity-matrix 2 :column-major? true)
          m2 (mm/identity-matrix 2 :column-major? false)]
      (is (:column-major? m1))
      (is (not (:column-major? m2))))))

;; =============================================================================
;; Data Preservation Tests
;; =============================================================================

(deftest matrix-data-preservation-double-test
  (testing "double matrix preserves data correctly"
    (let [data [[1.5 2.5 3.5] [4.5 5.5 6.5]]
          m (mm/matrix data)]
      (is (= 1.5 (base/mget m 0 0)))
      (is (= 2.5 (base/mget m 0 1)))
      (is (= 3.5 (base/mget m 0 2)))
      (is (= 4.5 (base/mget m 1 0)))
      (is (= 5.5 (base/mget m 1 1)))
      (is (= 6.5 (base/mget m 1 2))))))

(deftest matrix-data-preservation-float-test
  (testing "float matrix preserves data correctly (within float precision)"
    (let [data [[1.5 2.5] [3.5 4.5]]
          m (mm/matrix data :type :float)]
      (is (== (float 1.5) (float-base/mget m 0 0)))
      (is (== (float 2.5) (float-base/mget m 0 1)))
      (is (== (float 3.5) (float-base/mget m 1 0)))
      (is (== (float 4.5) (float-base/mget m 1 1))))))

(deftest matrix-data-preservation-complex-test
  (testing "complex matrix preserves data correctly"
    (let [data [[[1.5 2.5] [3.5 4.5]] [[5.5 6.5] [7.5 8.5]]]
          m (mm/matrix data :type :complex)]
      (is (= [1.5 2.5] (complex-base/mget m 0 0)))
      (is (= [3.5 4.5] (complex-base/mget m 0 1)))
      (is (= [5.5 6.5] (complex-base/mget m 1 0)))
      (is (= [7.5 8.5] (complex-base/mget m 1 1))))))

;; =============================================================================
;; Edge Case Tests
;; =============================================================================

(deftest matrix-1x1-test
  (testing "1x1 matrices work for all types"
    (let [d (mm/matrix [[5]] :type :double)
          f (mm/matrix [[5]] :type :float)
          c (mm/matrix [[[5 3]]] :type :complex)]
      (is (= [1 1] (:shape d)))
      (is (= [1 1] (:shape f)))
      (is (= [1 1] (:shape c)))
      (is (= 5.0 (base/mget d 0 0)))
      (is (= (float 5.0) (float-base/mget f 0 0)))
      (is (= [5.0 3.0] (complex-base/mget c 0 0))))))

(deftest zeros-1x1-test
  (testing "1x1 zeros matrices work for all types"
    (let [d (mm/zeros 1 1 :type :double)
          f (mm/zeros 1 1 :type :float)
          c (mm/zeros 1 1 :type :complex)]
      (is (= 0.0 (base/mget d 0 0)))
      (is (= (float 0.0) (float-base/mget f 0 0)))
      (is (= [0.0 0.0] (complex-base/mget c 0 0))))))

(deftest identity-1x1-test
  (testing "1x1 identity matrices work for all types"
    (let [d (mm/identity-matrix 1 :type :double)
          f (mm/identity-matrix 1 :type :float)
          c (mm/identity-matrix 1 :type :complex)]
      (is (= 1.0 (base/mget d 0 0)))
      (is (= (float 1.0) (float-base/mget f 0 0)))
      (is (= [1.0 0.0] (complex-base/mget c 0 0))))))

(deftest rectangular-matrix-test
  (testing "rectangular matrices work for all types"
    (let [d (mm/zeros 3 5 :type :double)
          f (mm/ones 2 7 :type :float)
          c (mm/zeros 4 2 :type :complex)]
      (is (= [3 5] (:shape d)))
      (is (= [2 7] (:shape f)))
      (is (= [4 2] (:shape c))))))
