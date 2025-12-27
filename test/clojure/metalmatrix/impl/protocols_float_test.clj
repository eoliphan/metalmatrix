(ns metalmatrix.impl.protocols-float-test
  "Tests for protocol implementations for AccelerateFloatMatrix.

   Verifies all Phase 1-3 protocols:

   Phase 1 (core.matrix basics):
   - PImplementation, PDimensionInfo, PIndexedAccess
   - PIndexedSetting, PIndexedSettingMutable, PMatrixCloning
   - PTypeInfo, PConversion

   Phase 2 (arithmetic operations):
   - PMatrixAdd, PMatrixAddMutable, PMatrixScaling
   - PMatrixMultiply, PMatrixDivide, PMatrixProducts
   - PTranspose, PNegation, PMatrixEquality, PSummable

   Phase 3 (linear algebra):
   - PLUDecomposition, PQRDecomposition, PCholeskyDecomposition
   - PSVDDecomposition, PSolveLinear, PLeastSquares
   - PMatrixOps, PNorm"
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols-float]  ; Load protocol extensions
            [metalmatrix.impl.float :as float-base]
            [metalmatrix.core-float])           ; Register the implementation
  (:import (metalmatrix.impl.float AccelerateFloatMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(def ^:private ^:const float-epsilon 1e-4)

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b float-epsilon))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrix-approx=
  "Check if two matrices are approximately equal element-wise."
  ([a b] (matrix-approx= a b float-epsilon))
  ([a b epsilon]
   (let [a-data (if (instance? AccelerateFloatMatrix a)
                  (float-base/matrix->nested-vectors a)
                  a)
         b-data (if (instance? AccelerateFloatMatrix b)
                  (float-base/matrix->nested-vectors b)
                  b)]
     (and (= (count a-data) (count b-data))
          (every? true?
                  (map (fn [row-a row-b]
                         (and (= (count row-a) (count row-b))
                              (every? true?
                                      (map (fn [va vb]
                                             (approx= va vb epsilon))
                                           row-a row-b))))
                       a-data b-data))))))

;; =============================================================================
;; Phase 1: Core.matrix Basics Tests
;; =============================================================================

(deftest implementation-key-test
  (testing "implementation-key returns :accelerate-float"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (is (= :accelerate-float (mp/implementation-key m))))))

(deftest meta-info-test
  (testing "meta-info returns map with :doc"
    (with-open [m (float-base/zeros 2 2)]
      (let [info (mp/meta-info m)]
        (is (map? info))
        (is (contains? info :doc))
        (is (string? (:doc info)))))))

(deftest construct-matrix-test
  (testing "construct-matrix from nested vectors"
    (with-open [ref (float-base/zeros 2 2)
                m (mp/construct-matrix ref [[1 2] [3 4]])]
      (is (instance? AccelerateFloatMatrix m))
      (is (= [2 2] (:shape m)))
      (is (approx= 1.0 (float-base/mget m 0 0)))
      (is (approx= 4.0 (float-base/mget m 1 1)))))

  (testing "construct-matrix from scalar"
    (with-open [ref (float-base/zeros 2 2)
                m (mp/construct-matrix ref 42)]
      (is (= [1 1] (:shape m)))
      (is (approx= 42.0 (float-base/mget m 0 0)))))

  (testing "construct-matrix from 1D vector"
    (with-open [ref (float-base/zeros 2 2)
                m (mp/construct-matrix ref [1 2 3])]
      (is (= [3 1] (:shape m))))))

(deftest dimensionality-test
  (testing "dimensionality for various shapes"
    (with-open [scalar (float-base/->accelerate-float-matrix [[1]])
                vector (float-base/->accelerate-float-matrix [[1 2 3]])
                matrix (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (is (= 0 (mp/dimensionality scalar)))
      (is (= 1 (mp/dimensionality vector)))
      (is (= 2 (mp/dimensionality matrix))))))

(deftest get-shape-test
  (testing "get-shape returns correct shape"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2 3] [4 5 6]])]
      (is (= [2 3] (mp/get-shape m))))))

(deftest indexed-access-test
  (testing "get-2d access"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2 3] [4 5 6]])]
      (is (approx= 1.0 (mp/get-2d m 0 0)))
      (is (approx= 5.0 (mp/get-2d m 1 1)))
      (is (approx= 6.0 (mp/get-2d m 1 2)))))

  (testing "get-1d for vectors"
    (with-open [row-vec (float-base/->accelerate-float-matrix [[1 2 3]])
                col-vec (float-base/->accelerate-float-matrix [[1] [2] [3]])]
      (is (approx= 2.0 (mp/get-1d row-vec 1)))
      (is (approx= 2.0 (mp/get-1d col-vec 1))))))

(deftest indexed-setting-test
  (testing "set-2d returns new matrix"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                m2 (mp/set-2d m 0 0 99)]
      (is (approx= 99.0 (float-base/mget m2 0 0)))
      (is (approx= 1.0 (float-base/mget m 0 0)) "Original should be unchanged")))

  (testing "set-2d! modifies in place"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (mp/set-2d! m 0 0 99)
      (is (approx= 99.0 (float-base/mget m 0 0))))))

(deftest clone-test
  (testing "clone creates independent copy"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                m2 (mp/clone m)]
      (is (instance? AccelerateFloatMatrix m2))
      (is (not (identical? m m2)))
      (is (approx= (float-base/mget m 0 0) (float-base/mget m2 0 0)))
      ;; Modify clone, original should be unchanged
      (mp/set-2d! m2 0 0 99)
      (is (approx= 1.0 (float-base/mget m 0 0)))
      (is (approx= 99.0 (float-base/mget m2 0 0))))))

(deftest type-info-test
  (testing "element-type returns Float/TYPE"
    (with-open [m (float-base/zeros 2 2)]
      (is (= Float/TYPE (mp/element-type m))))))

(deftest conversion-test
  (testing "convert-to-nested-vectors"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (let [v (mp/convert-to-nested-vectors m)]
        (is (vector? v))
        (is (= 2 (count v)))
        (is (approx= 1.0 (get-in v [0 0])))
        (is (approx= 4.0 (get-in v [1 1])))))))

;; =============================================================================
;; Phase 2: Arithmetic Operations Tests
;; =============================================================================

(deftest matrix-add-test
  (testing "matrix-add two matrices"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                b (float-base/->accelerate-float-matrix [[5 6] [7 8]])
                c (mp/matrix-add a b)]
      (is (approx= 6.0 (float-base/mget c 0 0)))
      (is (approx= 8.0 (float-base/mget c 0 1)))
      (is (approx= 12.0 (float-base/mget c 1 1)))))

  (testing "matrix-add scalar"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                c (mp/matrix-add a 10)]
      (is (approx= 11.0 (float-base/mget c 0 0)))
      (is (approx= 14.0 (float-base/mget c 1 1))))))

(deftest matrix-sub-test
  (testing "matrix-sub two matrices"
    (with-open [a (float-base/->accelerate-float-matrix [[5 6] [7 8]])
                b (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                c (mp/matrix-sub a b)]
      (is (approx= 4.0 (float-base/mget c 0 0)))
      (is (approx= 4.0 (float-base/mget c 1 1))))))

(deftest matrix-scale-test
  (testing "scale matrix by scalar"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                c (mp/scale a 2.0)]
      (is (approx= 2.0 (float-base/mget c 0 0)))
      (is (approx= 8.0 (float-base/mget c 1 1)))))

  (testing "scale! modifies in place"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (mp/scale! a 2.0)
      (is (approx= 2.0 (float-base/mget a 0 0)))
      (is (approx= 8.0 (float-base/mget a 1 1))))))

(deftest matrix-multiply-test
  (testing "matrix multiplication"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                b (float-base/->accelerate-float-matrix [[5 6] [7 8]])
                c (mp/matrix-multiply a b)]
      ;; [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
      (is (approx= 19.0 (float-base/mget c 0 0)))
      (is (approx= 22.0 (float-base/mget c 0 1)))
      (is (approx= 43.0 (float-base/mget c 1 0)))
      (is (approx= 50.0 (float-base/mget c 1 1)))))

  (testing "matrix-vector multiplication"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                x (float-base/->accelerate-float-matrix [[1] [2]])
                y (mp/matrix-multiply a x)]
      ;; [[1*1+2*2], [3*1+4*2]] = [[5], [11]]
      (is (approx= 5.0 (float-base/mget y 0 0)))
      (is (approx= 11.0 (float-base/mget y 1 0))))))

(deftest element-multiply-test
  (testing "element-wise multiplication"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                b (float-base/->accelerate-float-matrix [[2 3] [4 5]])
                c (mp/element-multiply a b)]
      (is (approx= 2.0 (float-base/mget c 0 0)))
      (is (approx= 6.0 (float-base/mget c 0 1)))
      (is (approx= 20.0 (float-base/mget c 1 1))))))

(deftest element-divide-test
  (testing "element-wise division"
    (with-open [a (float-base/->accelerate-float-matrix [[4 6] [8 10]])
                b (float-base/->accelerate-float-matrix [[2 2] [2 2]])
                c (mp/element-divide a b)]
      (is (approx= 2.0 (float-base/mget c 0 0)))
      (is (approx= 3.0 (float-base/mget c 0 1)))
      (is (approx= 5.0 (float-base/mget c 1 1))))))

(deftest inner-product-test
  (testing "inner product (dot product)"
    (with-open [a (float-base/->accelerate-float-matrix [[1] [2] [3]])
                b (float-base/->accelerate-float-matrix [[4] [5] [6]])]
      ;; 1*4 + 2*5 + 3*6 = 32
      (is (approx= 32.0 (mp/inner-product a b))))))

(deftest outer-product-test
  (testing "outer product"
    (with-open [a (float-base/->accelerate-float-matrix [[1] [2]])
                b (float-base/->accelerate-float-matrix [[3] [4] [5]])
                c (mp/outer-product a b)]
      (is (= [2 3] (:shape c)))
      ;; [[1*3, 1*4, 1*5], [2*3, 2*4, 2*5]] = [[3, 4, 5], [6, 8, 10]]
      (is (approx= 3.0 (float-base/mget c 0 0)))
      (is (approx= 5.0 (float-base/mget c 0 2)))
      (is (approx= 10.0 (float-base/mget c 1 2))))))

(deftest transpose-test
  (testing "transpose matrix"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2 3] [4 5 6]])
                b (mp/transpose a)]
      (is (= [3 2] (:shape b)))
      (is (approx= 1.0 (float-base/mget b 0 0)))
      (is (approx= 4.0 (float-base/mget b 0 1)))
      (is (approx= 3.0 (float-base/mget b 2 0)))
      (is (approx= 6.0 (float-base/mget b 2 1))))))

(deftest negate-test
  (testing "negate matrix"
    (with-open [a (float-base/->accelerate-float-matrix [[1 -2] [3 -4]])
                b (mp/negate a)]
      (is (approx= -1.0 (float-base/mget b 0 0)))
      (is (approx= 2.0 (float-base/mget b 0 1)))
      (is (approx= -3.0 (float-base/mget b 1 0)))
      (is (approx= 4.0 (float-base/mget b 1 1))))))

(deftest matrix-equals-test
  (testing "matrix-equals with equal matrices"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                b (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (is (mp/matrix-equals a b))))

  (testing "matrix-equals with different matrices"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])
                b (float-base/->accelerate-float-matrix [[1 2] [3 5]])]
      (is (not (mp/matrix-equals a b))))))

(deftest element-sum-test
  (testing "element-sum"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (is (approx= 10.0 (mp/element-sum a))))))

(deftest element-min-max-test
  (testing "element-min and element-max"
    (with-open [a (float-base/->accelerate-float-matrix [[1 5] [3 2]])]
      (is (approx= 1.0 (mp/element-min a)))
      (is (approx= 5.0 (mp/element-max a))))))

;; =============================================================================
;; Phase 2: Vector Operations Tests
;; =============================================================================

(deftest vector-length-test
  (testing "vector length (L2 norm)"
    (with-open [v (float-base/->accelerate-float-matrix [[3] [4]])]
      ;; sqrt(9 + 16) = 5
      (is (approx= 5.0 (mp/length v))))))

(deftest vector-normalise-test
  (testing "normalise vector"
    (with-open [v (float-base/->accelerate-float-matrix [[3] [4]])
                n (mp/normalise v)]
      ;; [3/5, 4/5] = [0.6, 0.8]
      (is (approx= 0.6 (float-base/mget n 0 0)))
      (is (approx= 0.8 (float-base/mget n 1 0)))
      (is (approx= 1.0 (mp/length n))))))

(deftest vector-distance-test
  (testing "distance between vectors"
    (with-open [a (float-base/->accelerate-float-matrix [[0] [0]])
                b (float-base/->accelerate-float-matrix [[3] [4]])]
      (is (approx= 5.0 (mp/distance a b))))))

(deftest cross-product-test
  (testing "cross product of 3D vectors"
    (with-open [a (float-base/->accelerate-float-matrix [[1] [0] [0]])
                b (float-base/->accelerate-float-matrix [[0] [1] [0]])
                c (mp/cross-product a b)]
      ;; i x j = k
      (is (approx= 0.0 (float-base/mget c 0 0)))
      (is (approx= 0.0 (float-base/mget c 0 1)))
      (is (approx= 1.0 (float-base/mget c 0 2))))))

;; =============================================================================
;; Phase 2: Slicing Tests
;; =============================================================================

(deftest get-row-test
  (testing "get-row extracts row"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2 3] [4 5 6] [7 8 9]])
                row (mp/get-row m 1)]
      (is (= [1 3] (:shape row)))
      (is (approx= 4.0 (float-base/mget row 0 0)))
      (is (approx= 5.0 (float-base/mget row 0 1)))
      (is (approx= 6.0 (float-base/mget row 0 2))))))

(deftest get-column-test
  (testing "get-column extracts column"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2 3] [4 5 6] [7 8 9]])
                col (mp/get-column m 1)]
      (is (= [3 1] (:shape col)))
      (is (approx= 2.0 (float-base/mget col 0 0)))
      (is (approx= 5.0 (float-base/mget col 1 0)))
      (is (approx= 8.0 (float-base/mget col 2 0))))))

(deftest submatrix-test
  (testing "submatrix extraction"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2 3] [4 5 6] [7 8 9]])
                sub (mp/submatrix m [[1 2] [1 2]])]
      (is (= [2 2] (:shape sub)))
      (is (approx= 5.0 (float-base/mget sub 0 0)))
      (is (approx= 6.0 (float-base/mget sub 0 1)))
      (is (approx= 8.0 (float-base/mget sub 1 0)))
      (is (approx= 9.0 (float-base/mget sub 1 1))))))

;; =============================================================================
;; Phase 2: Functional Operations Tests
;; =============================================================================

(deftest element-seq-test
  (testing "element-seq returns elements in row-major order"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (let [elems (mp/element-seq m)]
        (is (= 4 (count elems)))
        (is (approx= 1.0 (first elems)))
        (is (approx= 4.0 (last elems)))))))

(deftest element-map-test
  (testing "element-map applies function"
    (with-open [m (float-base/->accelerate-float-matrix [[1 4] [9 16]])
                r (mp/element-map m #(Math/sqrt (double %)))]
      (is (approx= 1.0 (float-base/mget r 0 0)))
      (is (approx= 2.0 (float-base/mget r 0 1)))
      (is (approx= 3.0 (float-base/mget r 1 0)))
      (is (approx= 4.0 (float-base/mget r 1 1))))))

(deftest element-reduce-test
  (testing "element-reduce sums elements"
    (with-open [m (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      (is (approx= 10.0 (mp/element-reduce m +))))))

;; =============================================================================
;; Phase 2: Math Functions Tests
;; =============================================================================

(deftest math-functions-test
  (testing "sqrt"
    (with-open [m (float-base/->accelerate-float-matrix [[1 4] [9 16]])
                r (mp/sqrt m)]
      (is (approx= 1.0 (float-base/mget r 0 0)))
      (is (approx= 4.0 (float-base/mget r 1 1)))))

  (testing "abs"
    (with-open [m (float-base/->accelerate-float-matrix [[-1 2] [-3 4]])
                r (mp/abs m)]
      (is (approx= 1.0 (float-base/mget r 0 0)))
      (is (approx= 3.0 (float-base/mget r 1 0))))))

;; =============================================================================
;; Phase 3: Linear Algebra Tests
;; =============================================================================

(deftest lu-decomposition-test
  (testing "LU decomposition"
    (with-open [a (float-base/->accelerate-float-matrix [[4 3] [6 3]])]
      (let [result (mp/lu a {})
            L (:L result)
            U (:U result)
            P (:P result)]
        (is (some? L))
        (is (some? U))
        (is (some? P))
        ;; Verify P*A = L*U
        (with-open [PA (mp/matrix-multiply P a)
                    LU (mp/matrix-multiply L U)]
          (is (matrix-approx= PA LU 1e-3)))))))

(deftest qr-decomposition-test
  (testing "QR decomposition"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4] [5 6]])]
      (let [result (mp/qr a {})
            Q (:Q result)
            R (:R result)]
        (is (some? Q))
        (is (some? R))
        (is (= [3 2] (:shape Q)))
        (is (= [2 2] (:shape R)))
        ;; Verify A = Q*R
        (with-open [QR (mp/matrix-multiply Q R)]
          (is (matrix-approx= a QR 1e-3)))))))

(deftest cholesky-decomposition-test
  (testing "Cholesky decomposition of positive definite matrix"
    ;; Create a symmetric positive definite matrix: A = [[4 2] [2 3]]
    (with-open [a (float-base/->accelerate-float-matrix [[4 2] [2 3]])]
      (let [result (mp/cholesky a {})
            L (:L result)]
        (is (some? L))
        ;; Verify A = L * L^T
        (with-open [Lt (mp/transpose L)
                    LLt (mp/matrix-multiply L Lt)]
          (is (matrix-approx= a LLt 1e-3)))))))

(deftest svd-decomposition-test
  (testing "SVD decomposition"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4] [5 6]])]
      (let [result (mp/svd a {})
            U (:U result)
            S (:S result)
            VT (:VT result)]
        (is (some? U))
        (is (some? S))
        (is (some? VT))
        ;; S should be singular values in decreasing order
        (is (>= (aget ^floats S 0) (aget ^floats S 1)))))))

(deftest solve-test
  (testing "solve linear system A*x = b"
    (with-open [a (float-base/->accelerate-float-matrix [[3 1] [1 2]])
                b (float-base/->accelerate-float-matrix [[9] [8]])
                x (mp/solve a b)]
      ;; Solution: x = [2, 3]
      (is (approx= 2.0 (float-base/mget x 0 0) 1e-3))
      (is (approx= 3.0 (float-base/mget x 1 0) 1e-3)))))

(deftest least-squares-test
  (testing "least squares solution"
    ;; Overdetermined system: 3 equations, 2 unknowns
    (with-open [a (float-base/->accelerate-float-matrix [[1 1] [1 2] [1 3]])
                b (float-base/->accelerate-float-matrix [[1] [2] [2]])
                x (mp/least-squares a b)]
      ;; Should get a solution vector
      (is (= [2 1] (:shape x))))))

(deftest trace-test
  (testing "trace of matrix"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      ;; trace = 1 + 4 = 5
      (is (approx= 5.0 (mp/trace a))))))

(deftest determinant-test
  (testing "determinant of matrix"
    (with-open [a (float-base/->accelerate-float-matrix [[1 2] [3 4]])]
      ;; det = 1*4 - 2*3 = -2
      (is (approx= -2.0 (mp/determinant a) 1e-3)))))

(deftest inverse-test
  (testing "matrix inverse"
    (with-open [a (float-base/->accelerate-float-matrix [[4 7] [2 6]])
                a-inv (mp/inverse a)]
      ;; Verify A * A^-1 = I
      (with-open [I (mp/matrix-multiply a a-inv)]
        (is (approx= 1.0 (float-base/mget I 0 0) 1e-3))
        (is (approx= 0.0 (float-base/mget I 0 1) 1e-3))
        (is (approx= 0.0 (float-base/mget I 1 0) 1e-3))
        (is (approx= 1.0 (float-base/mget I 1 1) 1e-3))))))

(deftest norm-test
  (testing "vector L2 norm"
    (with-open [v (float-base/->accelerate-float-matrix [[3] [4]])]
      (is (approx= 5.0 (mp/norm v 2)))))

  (testing "vector L1 norm"
    (with-open [v (float-base/->accelerate-float-matrix [[-3] [4]])]
      (is (approx= 7.0 (mp/norm v 1)))))

  (testing "vector Linf norm"
    (with-open [v (float-base/->accelerate-float-matrix [[-3] [4]])]
      (is (approx= 4.0 (mp/norm v Double/POSITIVE_INFINITY))))))

;; =============================================================================
;; Integration with core.matrix API
;; =============================================================================

(deftest core-matrix-integration-test
  (testing "using core.matrix API with :accelerate-float"
    (m/set-current-implementation :accelerate-float)
    (let [a (m/matrix [[1 2] [3 4]])
          b (m/matrix [[5 6] [7 8]])]
      (try
        (is (instance? AccelerateFloatMatrix a))
        (is (= [2 2] (m/shape a)))
        (is (approx= 1.0 (m/mget a 0 0)))

        ;; Test arithmetic
        (with-open [c (m/add a b)]
          (is (approx= 6.0 (m/mget c 0 0)))
          (is (approx= 12.0 (m/mget c 1 1))))

        (with-open [d (m/mmul a b)]
          (is (approx= 19.0 (m/mget d 0 0))))

        (finally
          (.close ^AccelerateFloatMatrix a)
          (.close ^AccelerateFloatMatrix b))))))
