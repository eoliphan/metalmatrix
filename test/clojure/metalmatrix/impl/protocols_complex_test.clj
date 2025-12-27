(ns metalmatrix.impl.protocols-complex-test
  "Tests for AccelerateComplexMatrix protocol implementations.

   Tests all phases of core.matrix protocol implementations:
   - Phase 1: Basic protocols (construction, access, cloning)
   - Phase 2: Arithmetic operations (add, multiply, scale)
   - Phase 3: Linear algebra (LU, QR, SVD, solve, inverse)"
  (:require [clojure.test :refer [deftest testing is are]]
            [clojure.core.matrix :as m]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.core-complex :as mc]
            [metalmatrix.impl.complex :as complex-base]
            [metalmatrix.impl.protocols-complex :as pc])
  (:import (metalmatrix.impl.complex AccelerateComplexMatrix)))

;; =============================================================================
;; Test Helpers
;; =============================================================================

(def ^:private epsilon 1e-10)

(defn- complex-close?
  "Check if two complex numbers are approximately equal."
  [[r1 i1] [r2 i2]]
  (and (<= (Math/abs (- (double r1) (double r2))) epsilon)
       (<= (Math/abs (- (double i1) (double i2))) epsilon)))

(defn- matrix-complex-close?
  "Check if two complex matrices are approximately equal element-wise."
  [m1 m2]
  (let [rows (.-rows ^AccelerateComplexMatrix m1)
        cols (.-cols ^AccelerateComplexMatrix m1)]
    (and (== rows (.-rows ^AccelerateComplexMatrix m2))
         (== cols (.-cols ^AccelerateComplexMatrix m2))
         (every? true?
                 (for [i (range rows)
                       j (range cols)]
                   (complex-close? (complex-base/mget m1 i j)
                                   (complex-base/mget m2 i j)))))))

(defn- approx=
  "Check if two doubles are approximately equal."
  [a b]
  (<= (Math/abs (- (double a) (double b))) epsilon))

;; =============================================================================
;; Phase 1: Basic Protocol Tests
;; =============================================================================

(deftest test-implementation-protocol
  (testing "PImplementation"
    (let [m (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])]
      (is (= :accelerate-complex (mp/implementation-key m)))
      (is (map? (mp/meta-info m)))
      (is (true? (mp/supports-dimensionality? m 0)))
      (is (true? (mp/supports-dimensionality? m 1)))
      (is (true? (mp/supports-dimensionality? m 2)))
      (is (false? (mp/supports-dimensionality? m 3))))))

(deftest test-construct-matrix
  (testing "construct-matrix from nested complex vectors"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (mp/get-shape m)))
      (is (complex-close? [1 0] (mp/get-2d m 0 0)))
      (is (complex-close? [4 0] (mp/get-2d m 1 1)))))

  (testing "construct-matrix from scalar"
    (let [proto (mc/complex-matrix [[[1 0]]])
          m (mp/construct-matrix proto 5)]
      (is (= [] (mp/get-shape m)))
      (is (complex-close? [5 0] (mp/get-2d m 0 0)))))

  (testing "construct-matrix with complex scalar"
    (let [proto (mc/complex-matrix [[[1 0]]])
          m (mp/construct-matrix proto [3 4])]
      (is (complex-close? [3 4] (mp/get-2d m 0 0)))))

  (testing "new-vector"
    (let [proto (mc/complex-matrix [[[1 0]]])
          v (mp/new-vector proto 5)]
      (is (= [5] (mp/get-shape v)))
      (is (complex-close? [0 0] (mp/get-1d v 0)))))

  (testing "new-matrix"
    (let [proto (mc/complex-matrix [[[1 0]]])
          m (mp/new-matrix proto 3 4)]
      (is (= [3 4] (mp/get-shape m)))
      (is (complex-close? [0 0] (mp/get-2d m 0 0))))))

(deftest test-dimension-info
  (testing "PDimensionInfo for scalar-like 1x1"
    (let [m (mc/complex-matrix [[[1 2]]])]
      (is (= 0 (mp/dimensionality m)))
      (is (= [] (mp/get-shape m)))
      (is (true? (mp/is-scalar? m)))
      (is (false? (mp/is-vector? m)))))

  (testing "PDimensionInfo for row vector"
    (let [m (mc/complex-matrix [[[1 0] [2 0] [3 0]]])]
      (is (= 1 (mp/dimensionality m)))
      (is (= [3] (mp/get-shape m)))
      (is (false? (mp/is-scalar? m)))
      (is (true? (mp/is-vector? m)))))

  (testing "PDimensionInfo for column vector"
    (let [m (mc/complex-matrix [[[1 0]] [[2 0]] [[3 0]]])]
      (is (= 1 (mp/dimensionality m)))
      (is (= [3] (mp/get-shape m)))))

  (testing "PDimensionInfo for 2D matrix"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])]
      (is (= 2 (mp/dimensionality m)))
      (is (= [2 2] (mp/get-shape m)))
      (is (= 2 (mp/dimension-count m 0)))
      (is (= 2 (mp/dimension-count m 1))))))

(deftest test-indexed-access
  (testing "PIndexedAccess get-2d"
    (let [m (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])]
      (is (complex-close? [1 2] (mp/get-2d m 0 0)))
      (is (complex-close? [3 4] (mp/get-2d m 0 1)))
      (is (complex-close? [5 6] (mp/get-2d m 1 0)))
      (is (complex-close? [7 8] (mp/get-2d m 1 1)))))

  (testing "PIndexedAccess get-1d for row vector"
    (let [m (mc/complex-matrix [[[1 0] [2 0] [3 0]]])]
      (is (complex-close? [1 0] (mp/get-1d m 0)))
      (is (complex-close? [2 0] (mp/get-1d m 1)))
      (is (complex-close? [3 0] (mp/get-1d m 2)))))

  (testing "PIndexedAccess get-1d for column vector"
    (let [m (mc/complex-matrix [[[1 0]] [[2 0]] [[3 0]]])]
      (is (complex-close? [1 0] (mp/get-1d m 0)))
      (is (complex-close? [3 0] (mp/get-1d m 2))))))

(deftest test-indexed-setting
  (testing "PIndexedSetting set-2d (immutable)"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])
          m2 (mp/set-2d m 0 1 [10 5])]
      ;; Original unchanged
      (is (complex-close? [2 0] (mp/get-2d m 0 1)))
      ;; New matrix has change
      (is (complex-close? [10 5] (mp/get-2d m2 0 1)))))

  (testing "PIndexedSettingMutable set-2d! (mutable)"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])]
      (mp/set-2d! m 1 1 [99 -1])
      (is (complex-close? [99 -1] (mp/get-2d m 1 1))))))

(deftest test-matrix-cloning
  (testing "PMatrixCloning clone"
    (let [m (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])
          m2 (mp/clone m)]
      ;; Should be equal
      (is (matrix-complex-close? m m2))
      ;; But independent
      (mp/set-2d! m2 0 0 [100 100])
      (is (complex-close? [1 2] (mp/get-2d m 0 0)))
      (is (complex-close? [100 100] (mp/get-2d m2 0 0))))))

(deftest test-type-info
  (testing "PTypeInfo element-type"
    (let [m (mc/complex-matrix [[[1 0]]])]
      (is (= pc/complex-type (mp/element-type m))))))

(deftest test-conversion
  (testing "PConversion convert-to-nested-vectors"
    (let [m (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])
          v (mp/convert-to-nested-vectors m)]
      (is (= 2 (count v)))
      (is (= 2 (count (first v))))
      (is (complex-close? [1 2] (first (first v))))
      (is (complex-close? [7 8] (second (second v)))))))

;; =============================================================================
;; Phase 2: Arithmetic Operation Tests
;; =============================================================================

(deftest test-matrix-add
  (testing "PMatrixAdd matrix-add"
    (let [a (mc/complex-matrix [[[1 1] [2 2]] [[3 3] [4 4]]])
          b (mc/complex-matrix [[[1 -1] [1 -1]] [[1 -1] [1 -1]]])
          c (mp/matrix-add a b)]
      (is (complex-close? [2 0] (mp/get-2d c 0 0)))
      (is (complex-close? [3 1] (mp/get-2d c 0 1)))
      (is (complex-close? [4 2] (mp/get-2d c 1 0)))
      (is (complex-close? [5 3] (mp/get-2d c 1 1)))))

  (testing "PMatrixAdd matrix-sub"
    (let [a (mc/complex-matrix [[[5 5] [6 6]] [[7 7] [8 8]]])
          b (mc/complex-matrix [[[1 1] [2 2]] [[3 3] [4 4]]])
          c (mp/matrix-sub a b)]
      (is (complex-close? [4 4] (mp/get-2d c 0 0)))
      (is (complex-close? [4 4] (mp/get-2d c 1 1)))))

  (testing "PMatrixAdd with scalar"
    (let [a (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])
          b (mp/matrix-add a [1 1])]
      (is (complex-close? [2 1] (mp/get-2d b 0 0)))
      (is (complex-close? [5 1] (mp/get-2d b 1 1))))))

(deftest test-matrix-scaling
  (testing "PMatrixScaling scale by complex"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])
          ;; Scale by i (0+1i)
          scaled (mp/scale m [0 1])]
      ;; 1*i = i, 2*i = 2i, etc.
      (is (complex-close? [0 1] (mp/get-2d scaled 0 0)))
      (is (complex-close? [0 2] (mp/get-2d scaled 0 1)))
      (is (complex-close? [0 3] (mp/get-2d scaled 1 0)))
      (is (complex-close? [0 4] (mp/get-2d scaled 1 1)))))

  (testing "PMatrixScaling scale by real"
    (let [m (mc/complex-matrix [[[1 1] [2 2]] [[3 3] [4 4]]])
          scaled (mp/scale m 2)]
      (is (complex-close? [2 2] (mp/get-2d scaled 0 0)))
      (is (complex-close? [8 8] (mp/get-2d scaled 1 1))))))

(deftest test-matrix-multiply
  (testing "PMatrixMultiply element-multiply"
    (let [a (mc/complex-matrix [[[1 0] [0 1]] [[0 -1] [1 0]]])
          b (mc/complex-matrix [[[1 0] [0 1]] [[0 -1] [1 0]]])
          c (mp/element-multiply a b)]
      ;; 1*1 = 1, i*i = -1, -i*-i = -1, 1*1 = 1
      (is (complex-close? [1 0] (mp/get-2d c 0 0)))
      (is (complex-close? [-1 0] (mp/get-2d c 0 1)))
      (is (complex-close? [-1 0] (mp/get-2d c 1 0)))
      (is (complex-close? [1 0] (mp/get-2d c 1 1)))))

  (testing "PMatrixMultiply matrix-multiply"
    ;; Identity matrix multiplication
    (let [I (mc/identity-matrix 2)
          m (mc/complex-matrix [[[1 1] [2 2]] [[3 3] [4 4]]])
          result (mp/matrix-multiply I m)]
      (is (matrix-complex-close? m result))))

  (testing "PMatrixMultiply matrix-multiply 2x2"
    ;; [[1 0] [0 1]] * [[a b] [c d]] = [[a b] [c d]]
    (let [a (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])
          b (mc/complex-matrix [[[1 0] [0 0]] [[0 0] [1 0]]])
          c (mp/matrix-multiply a b)]
      ;; Result should be [[1 2] [3 4]]
      (is (complex-close? [1 0] (mp/get-2d c 0 0)))
      (is (complex-close? [2 0] (mp/get-2d c 0 1)))
      (is (complex-close? [3 0] (mp/get-2d c 1 0)))
      (is (complex-close? [4 0] (mp/get-2d c 1 1))))))

(deftest test-transpose
  (testing "PTranspose transpose"
    (let [m (mc/complex-matrix [[[1 1] [2 2] [3 3]]
                                [[4 4] [5 5] [6 6]]])
          t (mp/transpose m)]
      (is (= [3 2] (mp/get-shape t)))
      (is (complex-close? [1 1] (mp/get-2d t 0 0)))
      (is (complex-close? [4 4] (mp/get-2d t 0 1)))
      (is (complex-close? [2 2] (mp/get-2d t 1 0)))
      (is (complex-close? [3 3] (mp/get-2d t 2 0)))
      (is (complex-close? [6 6] (mp/get-2d t 2 1))))))

(deftest test-negation
  (testing "PNegation negate"
    (let [m (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])
          neg (mp/negate m)]
      (is (complex-close? [-1 -2] (mp/get-2d neg 0 0)))
      (is (complex-close? [-3 -4] (mp/get-2d neg 0 1)))
      (is (complex-close? [-5 -6] (mp/get-2d neg 1 0)))
      (is (complex-close? [-7 -8] (mp/get-2d neg 1 1))))))

(deftest test-matrix-equality
  (testing "PMatrixEquality matrix-equals"
    (let [a (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])
          b (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 8]]])
          c (mc/complex-matrix [[[1 2] [3 4]] [[5 6] [7 9]]])]
      (is (true? (mp/matrix-equals a b)))
      (is (false? (mp/matrix-equals a c)))))

  (testing "PMatrixEqualityEpsilon"
    (let [a (mc/complex-matrix [[[1 2] [3 4]]])
          b (mc/complex-matrix [[[1.0000001 2.0000001] [3.0000001 4.0000001]]])]
      (is (true? (mp/matrix-equals-epsilon a b 1e-5)))
      (is (false? (mp/matrix-equals-epsilon a b 1e-10))))))

(deftest test-summable
  (testing "PSummable element-sum"
    (let [m (mc/complex-matrix [[[1 1] [2 2]] [[3 3] [4 4]]])
          sum (mp/element-sum m)]
      (is (complex-close? [10 10] sum)))))

(deftest test-matrix-products
  (testing "PMatrixProducts inner-product"
    ;; Hermitian inner product: <x,y> = x^H * y = sum(conj(x_i) * y_i)
    (let [x (mc/complex-matrix [[[1 0]] [[0 1]]])   ; [1, i]
          y (mc/complex-matrix [[[1 0]] [[0 1]]])   ; [1, i]
          ;; conj([1,i]) . [1,i] = [1,-i] . [1,i] = 1*1 + (-i)*i = 1 + 1 = 2
          ip (mp/inner-product x y)]
      (is (complex-close? [2 0] ip))))

  (testing "PMatrixProducts outer-product"
    (let [x (mc/complex-matrix [[[1 0]] [[0 1]]])   ; [1, i] (column)
          y (mc/complex-matrix [[[1 0] [2 0]]])     ; [1, 2] (row-like)
          op (mp/outer-product x y)]
      (is (= [2 2] (mp/get-shape op)))
      ;; 1*1=1, 1*2=2, i*1=i, i*2=2i
      (is (complex-close? [1 0] (mp/get-2d op 0 0)))
      (is (complex-close? [2 0] (mp/get-2d op 0 1)))
      (is (complex-close? [0 1] (mp/get-2d op 1 0)))
      (is (complex-close? [0 2] (mp/get-2d op 1 1))))))

;; =============================================================================
;; Phase 3: Linear Algebra Tests
;; =============================================================================

(deftest test-lu-decomposition
  (testing "PLUDecomposition lu"
    (let [;; Simple 2x2 complex matrix
          m (mc/complex-matrix [[[4 0] [3 0]]
                                [[6 0] [3 0]]])
          {:keys [L U P]} (mp/lu m {})]
      (is (some? L))
      (is (some? U))
      (is (some? P))
      (is (= [2 2] (mp/get-shape L)))
      (is (= [2 2] (mp/get-shape U)))
      (is (= [2 2] (mp/get-shape P))))))

(deftest test-qr-decomposition
  (testing "PQRDecomposition qr"
    (let [;; 3x2 complex matrix
          m (mc/complex-matrix [[[1 0] [2 0]]
                                [[3 0] [4 0]]
                                [[5 0] [6 0]]])
          {:keys [Q R]} (mp/qr m {})]
      (is (some? Q))
      (is (some? R))
      ;; Q should be 3x2, R should be 2x2
      (is (= [3 2] (mp/get-shape Q)))
      (is (= [2 2] (mp/get-shape R))))))

(deftest test-svd-decomposition
  (testing "PSVDDecomposition svd"
    (let [m (mc/complex-matrix [[[1 0] [2 0]]
                                [[3 0] [4 0]]])
          {:keys [U S VT]} (mp/svd m {})]
      (is (some? U))
      (is (some? S))
      (is (some? VT))
      ;; S should be real singular values
      (is (every? number? S))
      ;; U and VT should be complex matrices
      (is (instance? AccelerateComplexMatrix U))
      (is (instance? AccelerateComplexMatrix VT)))))

(deftest test-solve-linear
  (testing "PSolveLinear solve"
    ;; Solve Ax = b where A = [[1 0] [0 1]] (identity) and b = [[1] [2]]
    ;; Solution should be x = [[1] [2]]
    (let [A (mc/identity-matrix 2)
          b (mc/complex-matrix [[[1 0]] [[2 0]]])
          x (mp/solve A b)]
      (is (complex-close? [1 0] (mp/get-2d x 0 0)))
      (is (complex-close? [2 0] (mp/get-2d x 1 0)))))

  (testing "PSolveLinear solve with non-identity"
    ;; Solve [[2 0] [0 2]] * x = [[2] [4]]
    ;; Solution should be [[1] [2]]
    (let [A (mc/complex-matrix [[[2 0] [0 0]] [[0 0] [2 0]]])
          b (mc/complex-matrix [[[2 0]] [[4 0]]])
          x (mp/solve A b)]
      (is (complex-close? [1 0] (mp/get-2d x 0 0)))
      (is (complex-close? [2 0] (mp/get-2d x 1 0))))))

(deftest test-matrix-ops
  (testing "PMatrixOps trace"
    (let [m (mc/complex-matrix [[[1 1] [2 2]]
                                [[3 3] [4 4]]])
          tr (mp/trace m)]
      ;; trace = (1+1i) + (4+4i) = (5+5i)
      (is (complex-close? [5 5] tr))))

  (testing "PMatrixOps determinant of identity"
    (let [I (mc/identity-matrix 2)
          det (mp/determinant I)]
      (is (complex-close? [1 0] det))))

  (testing "PMatrixOps determinant of 2x2"
    ;; det([[a b] [c d]]) = ad - bc
    ;; For [[1 0] [0 1]] (but all real), det = 1
    (let [m (mc/complex-matrix [[[2 0] [0 0]]
                                [[0 0] [3 0]]])
          det (mp/determinant m)]
      ;; det = 2*3 - 0*0 = 6
      (is (complex-close? [6 0] det))))

  (testing "PMatrixOps inverse of identity"
    (let [I (mc/identity-matrix 2)
          inv (mp/inverse I)]
      (is (matrix-complex-close? I inv))))

  (testing "PMatrixOps inverse of diagonal"
    ;; Inverse of [[2 0] [0 4]] is [[0.5 0] [0 0.25]]
    (let [m (mc/complex-matrix [[[2 0] [0 0]]
                                [[0 0] [4 0]]])
          inv (mp/inverse m)]
      (is (complex-close? [0.5 0] (mp/get-2d inv 0 0)))
      (is (complex-close? [0 0] (mp/get-2d inv 0 1)))
      (is (complex-close? [0 0] (mp/get-2d inv 1 0)))
      (is (complex-close? [0.25 0] (mp/get-2d inv 1 1))))))

;; =============================================================================
;; Complex-Specific Operation Tests
;; =============================================================================

(deftest test-conjugate-transpose
  (testing "conjugate-transpose"
    (let [m (mc/complex-matrix [[[1 2] [3 4]]
                                [[5 6] [7 8]]])
          h (pc/conjugate-transpose m)]
      ;; H[0,0] = conj(M[0,0]) = (1-2i)
      ;; H[0,1] = conj(M[1,0]) = (5-6i)
      ;; H[1,0] = conj(M[0,1]) = (3-4i)
      ;; H[1,1] = conj(M[1,1]) = (7-8i)
      (is (= [2 2] (mp/get-shape h)))
      (is (complex-close? [1 -2] (mp/get-2d h 0 0)))
      (is (complex-close? [5 -6] (mp/get-2d h 0 1)))
      (is (complex-close? [3 -4] (mp/get-2d h 1 0)))
      (is (complex-close? [7 -8] (mp/get-2d h 1 1))))))

(deftest test-hermitian-check
  (testing "hermitian? true for Hermitian matrix"
    ;; Hermitian: [[1 2-i] [2+i 3]]
    (let [m (mc/complex-matrix [[[1 0] [2 -1]]
                                [[2 1] [3 0]]])]
      (is (true? (pc/hermitian? m)))))

  (testing "hermitian? false for non-Hermitian matrix"
    (let [m (mc/complex-matrix [[[1 0] [2 1]]
                                [[2 1] [3 0]]])]
      (is (false? (pc/hermitian? m))))))

(deftest test-eigenvalue-decomposition
  (testing "eigenvalue decomposition of Hermitian matrix"
    ;; Hermitian matrix: eigenvalues should be real
    (let [m (mc/complex-matrix [[[2 0] [1 0]]
                                [[1 0] [2 0]]])
          result (pc/eigenvalue-decomposition m)]
      (is (= true (:hermitian? result)))
      (is (zero? (:info result)))
      ;; Eigenvalues are real for Hermitian matrices
      (is (every? number? (:eigenvalues result)))))

  (testing "eigenvalue decomposition of general complex matrix"
    (let [m (mc/complex-matrix [[[1 1] [0 0]]
                                [[0 0] [2 -1]]])
          result (pc/eigenvalue-decomposition m)]
      (is (= false (:hermitian? result)))
      (is (zero? (:info result)))
      ;; Eigenvalues are complex [r i] pairs
      (is (every? vector? (:eigenvalues result))))))

;; =============================================================================
;; Functional Operations Tests
;; =============================================================================

(deftest test-functional-operations
  (testing "element-seq"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])
          els (mp/element-seq m)]
      (is (= 4 (count els)))
      (is (complex-close? [1 0] (first els)))
      (is (complex-close? [4 0] (last els)))))

  (testing "element-map"
    (let [m (mc/complex-matrix [[[1 0] [2 0]] [[3 0] [4 0]]])
          ;; Double the real part
          result (mp/element-map m (fn [[r i]] [(* 2 r) i]))]
      (is (complex-close? [2 0] (mp/get-2d result 0 0)))
      (is (complex-close? [8 0] (mp/get-2d result 1 1)))))

  (testing "element-reduce"
    (let [m (mc/complex-matrix [[[1 1] [2 2]] [[3 3] [4 4]]])
          sum (mp/element-reduce m
                                 (fn [[r1 i1] [r2 i2]]
                                   [(+ r1 r2) (+ i1 i2)]))]
      (is (complex-close? [10 10] sum)))))

;; =============================================================================
;; Slicing Tests
;; =============================================================================

(deftest test-slicing
  (testing "get-row"
    (let [m (mc/complex-matrix [[[1 0] [2 0] [3 0]]
                                [[4 0] [5 0] [6 0]]])
          row (mp/get-row m 1)]
      (is (= [1 3] (mp/get-shape row)))
      (is (complex-close? [4 0] (mp/get-2d row 0 0)))
      (is (complex-close? [6 0] (mp/get-2d row 0 2)))))

  (testing "get-column"
    (let [m (mc/complex-matrix [[[1 0] [2 0] [3 0]]
                                [[4 0] [5 0] [6 0]]])
          col (mp/get-column m 1)]
      (is (= [2] (mp/get-shape col)))
      (is (complex-close? [2 0] (mp/get-1d col 0)))
      (is (complex-close? [5 0] (mp/get-1d col 1)))))

  (testing "subvector"
    (let [v (mc/complex-matrix [[[1 0] [2 0] [3 0] [4 0] [5 0]]])
          sub (mp/subvector v 1 3)]
      (is (= [3] (mp/get-shape sub)))
      (is (complex-close? [2 0] (mp/get-1d sub 0)))
      (is (complex-close? [4 0] (mp/get-1d sub 2)))))

  (testing "submatrix"
    (let [m (mc/complex-matrix [[[1 0] [2 0] [3 0]]
                                [[4 0] [5 0] [6 0]]
                                [[7 0] [8 0] [9 0]]])
          sub (mp/submatrix m [[0 2] [1 2]])]
      (is (= [2 2] (mp/get-shape sub)))
      (is (complex-close? [2 0] (mp/get-2d sub 0 0)))
      (is (complex-close? [6 0] (mp/get-2d sub 1 1))))))

;; =============================================================================
;; core.matrix API Integration Tests
;; =============================================================================

(deftest test-core-matrix-api
  (testing "Set implementation and use core.matrix API"
    (m/set-current-implementation :accelerate-complex)

    (let [m (m/matrix [[[1 0] [2 0]] [[3 0] [4 0]]])]
      (is (instance? AccelerateComplexMatrix m))
      (is (= [2 2] (m/shape m))))

    (let [z (m/zero-matrix 3 3)]
      (is (instance? AccelerateComplexMatrix z))
      (is (complex-close? [0 0] (m/mget z 0 0))))))
