(ns metalmatrix.impl.protocols.vector-ops-test
  "Tests for vector operations protocols in metalmatrix.impl.protocols.vector-ops.

   Verifies:
   - PVectorOps: length, length-squared, normalise, vector-dot
   - PVectorDistance: distance (Euclidean distance)
   - PVectorCross: cross-product (3D vectors only)

   Test categories:
   - Vector length: Euclidean norm (L2 norm) using cblas_dnrm2
   - Length squared: Squared length using dot product
   - Normalise: Produces unit vector with length 1.0
   - Dot product: Standard inner product using cblas_ddot
   - Distance: Euclidean distance ||a - b|| using matrix-sub and cblas_dnrm2
   - Cross product: 3D vector cross product using direct formula"
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.vector-ops]  ; Load protocol extensions
            [metalmatrix.impl.protocols.mandatory]   ; Load mandatory protocols
            [metalmatrix.impl.protocols.arithmetic]  ; Load for matrix-sub in tests
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn matrices-approx=
  "Check if two matrices have approximately equal elements."
  ([a b] (matrices-approx= a b 1e-10))
  ([a b epsilon]
   (and (= (:shape a) (:shape b))
        (every? true?
                (for [i (range (:rows a))
                      j (range (:cols a))]
                  (approx= (base/mget a i j)
                           (base/mget b i j)
                           epsilon))))))

;; =============================================================================
;; Vector Length Tests (mp/length using cblas_dnrm2)
;; =============================================================================

(deftest vector-length-basic-test
  (testing "Length of [3, 4] = 5.0 (3-4-5 Pythagorean triple)"
    (with-open [v (base/->accelerate-matrix [[3 4]])]
      (is (approx= 5.0 (mp/length v))
          "Euclidean norm of [3, 4] should be 5.0")))

  (testing "Length of column vector [3; 4] = 5.0"
    (with-open [v (base/->accelerate-matrix [[3] [4]])]
      (is (approx= 5.0 (mp/length v))
          "Euclidean norm of column [3; 4] should be 5.0")))

  (testing "Length of unit vectors"
    (with-open [e1 (base/->accelerate-matrix [[1 0 0]])
                e2 (base/->accelerate-matrix [[0 1 0]])
                e3 (base/->accelerate-matrix [[0 0 1]])]
      (is (approx= 1.0 (mp/length e1)) "Unit vector e1 should have length 1")
      (is (approx= 1.0 (mp/length e2)) "Unit vector e2 should have length 1")
      (is (approx= 1.0 (mp/length e3)) "Unit vector e3 should have length 1")))

  (testing "Length of zero vector"
    (with-open [v (base/zeros 1 3)]
      (is (approx= 0.0 (mp/length v))
          "Zero vector should have length 0")))

  (testing "Length of larger vectors"
    ;; [1, 2, 2] has length sqrt(1 + 4 + 4) = sqrt(9) = 3
    (with-open [v (base/->accelerate-matrix [[1 2 2]])]
      (is (approx= 3.0 (mp/length v))
          "Length of [1, 2, 2] should be 3.0"))))

;; =============================================================================
;; Length Squared Tests (mp/length-squared using dot product)
;; =============================================================================

(deftest length-squared-test
  (testing "Length squared of [3, 4] = 25.0"
    (with-open [v (base/->accelerate-matrix [[3 4]])]
      (is (approx= 25.0 (mp/length-squared v))
          "Length squared of [3, 4] should be 25.0")))

  (testing "Length squared equals length * length"
    (with-open [v (base/->accelerate-matrix [[1.5 2.5 3.5]])]
      (let [len (mp/length v)
            len-sq (mp/length-squared v)]
        (is (approx= (* len len) len-sq)
            "Length squared should equal length * length"))))

  (testing "Length squared of unit vector is 1.0"
    (with-open [v (base/->accelerate-matrix [[1 0 0]])]
      (is (approx= 1.0 (mp/length-squared v))
          "Unit vector length squared should be 1.0")))

  (testing "Length squared of zero vector is 0.0"
    (with-open [v (base/zeros 1 4)]
      (is (approx= 0.0 (mp/length-squared v))
          "Zero vector length squared should be 0.0"))))

;; =============================================================================
;; Normalise Tests (mp/normalise)
;; =============================================================================

(deftest normalise-produces-unit-vector-test
  (testing "Normalised vector has length 1.0"
    (with-open [v (base/->accelerate-matrix [[3 4]])
                nv (mp/normalise v)]
      (is (instance? AccelerateMatrix nv)
          "Result should be an AccelerateMatrix")
      (is (approx= 1.0 (mp/length nv))
          "Normalised vector should have length 1.0")))

  (testing "Normalise preserves direction"
    ;; [3, 4] normalised should be [0.6, 0.8]
    (with-open [v (base/->accelerate-matrix [[3 4]])
                nv (mp/normalise v)]
      (is (approx= 0.6 (base/mget nv 0 0))
          "First component should be 3/5 = 0.6")
      (is (approx= 0.8 (base/mget nv 0 1))
          "Second component should be 4/5 = 0.8")))

  (testing "Normalise of unit vector returns unit vector"
    (with-open [v (base/->accelerate-matrix [[1 0 0]])
                nv (mp/normalise v)]
      (is (approx= 1.0 (mp/length nv))
          "Normalised unit vector should have length 1.0")
      (is (approx= 1.0 (base/mget nv 0 0))
          "First component should remain 1.0")
      (is (approx= 0.0 (base/mget nv 0 1))
          "Second component should remain 0.0")))

  (testing "Normalise is immutable (doesn't modify original)"
    (with-open [v (base/->accelerate-matrix [[3 4]])
                _ (mp/normalise v)]
      (is (approx= 3.0 (base/mget v 0 0))
          "Original first component should be unchanged")
      (is (approx= 4.0 (base/mget v 0 1))
          "Original second component should be unchanged")))

  (testing "Normalise of zero vector returns zero vector"
    (with-open [v (base/zeros 1 3)
                nv (mp/normalise v)]
      (is (approx= 0.0 (mp/length nv))
          "Normalised zero vector should have length 0.0"))))

(deftest normalise-various-vectors-test
  (testing "Normalise column vector"
    (with-open [v (base/->accelerate-matrix [[3] [4]])
                nv (mp/normalise v)]
      (is (approx= 1.0 (mp/length nv))
          "Normalised column vector should have length 1.0")))

  (testing "Normalise negative components"
    (with-open [v (base/->accelerate-matrix [[-3 -4]])
                nv (mp/normalise v)]
      (is (approx= 1.0 (mp/length nv))
          "Normalised vector with negatives should have length 1.0")
      (is (approx= -0.6 (base/mget nv 0 0))
          "First component should be -3/5 = -0.6")
      (is (approx= -0.8 (base/mget nv 0 1))
          "Second component should be -4/5 = -0.8"))))

;; =============================================================================
;; Dot Product Tests (mp/vector-dot using cblas_ddot)
;; =============================================================================

(deftest dot-product-basic-test
  (testing "Dot product of [1, 2, 3] and [4, 5, 6]"
    ;; 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])]
      (is (approx= 32.0 (mp/vector-dot a b))
          "Dot product should be 32.0")))

  (testing "Dot product of column vectors"
    (with-open [a (base/->accelerate-matrix [[1] [2] [3]])
                b (base/->accelerate-matrix [[4] [5] [6]])]
      (is (approx= 32.0 (mp/vector-dot a b))
          "Dot product of column vectors should be 32.0")))

  (testing "Dot product of orthogonal vectors is zero"
    (with-open [a (base/->accelerate-matrix [[1 0 0]])
                b (base/->accelerate-matrix [[0 1 0]])]
      (is (approx= 0.0 (mp/vector-dot a b))
          "Orthogonal vectors have zero dot product")))

  (testing "Dot product with zero vector is zero"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/zeros 1 3)]
      (is (approx= 0.0 (mp/vector-dot a b))
          "Dot product with zero vector is zero"))))

(deftest dot-product-commutativity-test
  (testing "Dot product is commutative"
    (with-open [a (base/->accelerate-matrix [[1.5 2.5 3.5]])
                b (base/->accelerate-matrix [[4.5 5.5 6.5]])]
      (is (approx= (mp/vector-dot a b) (mp/vector-dot b a))
          "a . b should equal b . a"))))

(deftest dot-product-self-equals-length-squared-test
  (testing "Dot product with self equals length squared"
    (with-open [v (base/->accelerate-matrix [[3 4]])]
      (is (approx= (mp/length-squared v) (mp/vector-dot v v))
          "v . v should equal ||v||^2"))))

(deftest dot-product-error-handling-test
  (testing "Dot product with mismatched sizes throws"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[1 2]])]
      (is (thrown? IllegalArgumentException (mp/vector-dot a b))
          "Mismatched vector sizes should throw"))))

;; =============================================================================
;; Distance Tests (mp/distance using matrix-sub and cblas_dnrm2)
;; =============================================================================

(deftest distance-basic-test
  (testing "Distance between [0, 0] and [3, 4] = 5.0 (3-4-5 Pythagorean triple)"
    (with-open [a (base/->accelerate-matrix [[0 0]])
                b (base/->accelerate-matrix [[3 4]])]
      (is (approx= 5.0 (mp/distance a b))
          "Distance from origin to [3, 4] should be 5.0")))

  (testing "Distance is symmetric"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])]
      (is (approx= (mp/distance a b) (mp/distance b a))
          "distance(a, b) should equal distance(b, a)")))

  (testing "Distance from a vector to itself is zero"
    (with-open [a (base/->accelerate-matrix [[3 4 5]])]
      (is (approx= 0.0 (mp/distance a a))
          "Distance from a vector to itself should be 0.0")))

  (testing "Distance between zero vectors is zero"
    (with-open [a (base/zeros 1 3)
                b (base/zeros 1 3)]
      (is (approx= 0.0 (mp/distance a b))
          "Distance between two zero vectors should be 0.0"))))

(deftest distance-various-vectors-test
  (testing "Distance with column vectors"
    (with-open [a (base/->accelerate-matrix [[0] [0]])
                b (base/->accelerate-matrix [[3] [4]])]
      (is (approx= 5.0 (mp/distance a b))
          "Distance with column vectors should work correctly")))

  (testing "Distance with negative components"
    ;; Distance from [-3, -4] to [0, 0] should be 5.0
    (with-open [a (base/->accelerate-matrix [[-3 -4]])
                b (base/zeros 1 2)]
      (is (approx= 5.0 (mp/distance a b))
          "Distance with negative components should be 5.0")))

  (testing "Distance with unit vectors"
    ;; Distance between orthogonal unit vectors should be sqrt(2)
    (with-open [a (base/->accelerate-matrix [[1 0]])
                b (base/->accelerate-matrix [[0 1]])]
      (is (approx= (Math/sqrt 2.0) (mp/distance a b))
          "Distance between orthogonal unit vectors should be sqrt(2)")))

  (testing "Distance with larger vectors"
    ;; [1, 0, 0] to [0, 1, 0] = sqrt(2)
    (with-open [a (base/->accelerate-matrix [[1 0 0]])
                b (base/->accelerate-matrix [[0 1 0]])]
      (is (approx= (Math/sqrt 2.0) (mp/distance a b))
          "Distance in 3D should work correctly"))))

(deftest distance-equals-length-of-difference-test
  (testing "Distance equals length of difference vector"
    (with-open [a (base/->accelerate-matrix [[1.5 2.5 3.5]])
                b (base/->accelerate-matrix [[4.5 5.5 6.5]])
                diff (mp/matrix-sub a b)]
      (is (approx= (mp/distance a b) (mp/length diff))
          "distance(a, b) should equal length(a - b)"))))

;; =============================================================================
;; Cross Product Tests (mp/cross-product using direct formula)
;; =============================================================================

(deftest cross-product-unit-vectors-test
  (testing "Cross product of unit vectors: [1 0 0] x [0 1 0] = [0 0 1]"
    ;; i x j = k (right-hand rule)
    (with-open [i (base/->accelerate-matrix [[1 0 0]])
                j (base/->accelerate-matrix [[0 1 0]])
                k (mp/cross-product i j)]
      (is (instance? AccelerateMatrix k)
          "Result should be an AccelerateMatrix")
      (is (approx= 0.0 (base/mget k 0 0))
          "First component should be 0")
      (is (approx= 0.0 (base/mget k 0 1))
          "Second component should be 0")
      (is (approx= 1.0 (base/mget k 0 2))
          "Third component should be 1")))

  (testing "Cross product: [0 1 0] x [0 0 1] = [1 0 0]"
    ;; j x k = i
    (with-open [j (base/->accelerate-matrix [[0 1 0]])
                k (base/->accelerate-matrix [[0 0 1]])
                i (mp/cross-product j k)]
      (is (approx= 1.0 (base/mget i 0 0))
          "First component should be 1")
      (is (approx= 0.0 (base/mget i 0 1))
          "Second component should be 0")
      (is (approx= 0.0 (base/mget i 0 2))
          "Third component should be 0")))

  (testing "Cross product: [0 0 1] x [1 0 0] = [0 1 0]"
    ;; k x i = j
    (with-open [k (base/->accelerate-matrix [[0 0 1]])
                i (base/->accelerate-matrix [[1 0 0]])
                j (mp/cross-product k i)]
      (is (approx= 0.0 (base/mget j 0 0))
          "First component should be 0")
      (is (approx= 1.0 (base/mget j 0 1))
          "Second component should be 1")
      (is (approx= 0.0 (base/mget j 0 2))
          "Third component should be 0"))))

(deftest cross-product-anti-commutativity-test
  (testing "Cross product anti-commutativity: a x b = -(b x a)"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])
                axb (mp/cross-product a b)
                bxa (mp/cross-product b a)]
      ;; a x b should equal -(b x a) for all components
      (is (approx= (base/mget axb 0 0) (- (base/mget bxa 0 0)))
          "First component: (a x b)[0] = -(b x a)[0]")
      (is (approx= (base/mget axb 0 1) (- (base/mget bxa 0 1)))
          "Second component: (a x b)[1] = -(b x a)[1]")
      (is (approx= (base/mget axb 0 2) (- (base/mget bxa 0 2)))
          "Third component: (a x b)[2] = -(b x a)[2]")))

  (testing "Cross product anti-commutativity with negative values"
    (with-open [a (base/->accelerate-matrix [[-1.5 2.5 -3.5]])
                b (base/->accelerate-matrix [[4.5 -5.5 6.5]])
                axb (mp/cross-product a b)
                bxa (mp/cross-product b a)]
      (is (approx= (base/mget axb 0 0) (- (base/mget bxa 0 0)))
          "Anti-commutativity holds for first component")
      (is (approx= (base/mget axb 0 1) (- (base/mget bxa 0 1)))
          "Anti-commutativity holds for second component")
      (is (approx= (base/mget axb 0 2) (- (base/mget bxa 0 2)))
          "Anti-commutativity holds for third component"))))

(deftest cross-product-self-is-zero-test
  (testing "Cross product of a vector with itself is zero"
    (with-open [v (base/->accelerate-matrix [[1 2 3]])
                result (mp/cross-product v v)]
      (is (approx= 0.0 (base/mget result 0 0))
          "First component should be 0")
      (is (approx= 0.0 (base/mget result 0 1))
          "Second component should be 0")
      (is (approx= 0.0 (base/mget result 0 2))
          "Third component should be 0"))))

(deftest cross-product-parallel-vectors-is-zero-test
  (testing "Cross product of parallel vectors is zero"
    ;; [2 4 6] = 2 * [1 2 3], so they are parallel
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[2 4 6]])
                result (mp/cross-product a b)]
      (is (approx= 0.0 (base/mget result 0 0))
          "First component should be 0")
      (is (approx= 0.0 (base/mget result 0 1))
          "Second component should be 0")
      (is (approx= 0.0 (base/mget result 0 2))
          "Third component should be 0"))))

(deftest cross-product-error-handling-test
  (testing "Cross product with non-3D vector throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2]])
                b (base/->accelerate-matrix [[3 4]])]
      (is (thrown? IllegalArgumentException (mp/cross-product a b))
          "2D vectors should throw")))

  (testing "Cross product with 4D vector throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2 3 4]])
                b (base/->accelerate-matrix [[5 6 7 8]])]
      (is (thrown? IllegalArgumentException (mp/cross-product a b))
          "4D vectors should throw")))

  (testing "Cross product with mismatched dimensions throws exception"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5]])]
      (is (thrown? IllegalArgumentException (mp/cross-product a b))
          "Mismatched dimensions should throw"))))

(deftest cross-product-immutability-test
  (testing "Cross product doesn't modify original vectors"
    (with-open [a (base/->accelerate-matrix [[1 2 3]])
                b (base/->accelerate-matrix [[4 5 6]])
                _ (mp/cross-product a b)]
      ;; Check a is unchanged
      (is (approx= 1.0 (base/mget a 0 0)) "a[0] should be unchanged")
      (is (approx= 2.0 (base/mget a 0 1)) "a[1] should be unchanged")
      (is (approx= 3.0 (base/mget a 0 2)) "a[2] should be unchanged")
      ;; Check b is unchanged
      (is (approx= 4.0 (base/mget b 0 0)) "b[0] should be unchanged")
      (is (approx= 5.0 (base/mget b 0 1)) "b[1] should be unchanged")
      (is (approx= 6.0 (base/mget b 0 2)) "b[2] should be unchanged"))))

(deftest cross-product-mutable-test
  (testing "cross-product! modifies first vector in place"
    (with-open [a (base/->accelerate-matrix [[1 0 0]])
                b (base/->accelerate-matrix [[0 1 0]])]
      (let [result (mp/cross-product! a b)]
        (is (identical? a result)
            "cross-product! should return the first vector")
        (is (approx= 0.0 (base/mget a 0 0))
            "a[0] should be 0 after modification")
        (is (approx= 0.0 (base/mget a 0 1))
            "a[1] should be 0 after modification")
        (is (approx= 1.0 (base/mget a 0 2))
            "a[2] should be 1 after modification")))))
