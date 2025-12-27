(ns metalmatrix.native.lapack-complex-test
  "Tests for complex (z-prefix) LAPACK wrappers in metalmatrix.native.lapack-complex.

   Tests verify correctness of complex matrix decompositions:
   - LU factorization (P*A = L*U)
   - QR factorization (A = Q*R)
   - SVD (A = U * diag(S) * V^H)
   - Eigenvalue decomposition
   - Hermitian eigenvalue decomposition (real eigenvalues)
   - Linear solve (A*x = b)
   - Least squares
   - Matrix inverse"
  (:require [clojure.test :refer [deftest testing is]]
            [metalmatrix.native.lapack-complex :as lapack-z]))

;; =============================================================================
;; Complex Number Helpers
;; =============================================================================

(def ^:const epsilon 1e-10)
(def ^:const relaxed-epsilon 1e-8)

(defn complex
  "Create a complex number as [real imag]."
  [real imag]
  [real imag])

(defn complex-add
  "Add two complex numbers."
  [[r1 i1] [r2 i2]]
  [(+ r1 r2) (+ i1 i2)])

(defn complex-sub
  "Subtract two complex numbers."
  [[r1 i1] [r2 i2]]
  [(- r1 r2) (- i1 i2)])

(defn complex-mul
  "Multiply two complex numbers."
  [[r1 i1] [r2 i2]]
  [(- (* r1 r2) (* i1 i2))
   (+ (* r1 i2) (* i1 r2))])

(defn complex-conj
  "Conjugate a complex number."
  [[r i]]
  [r (- i)])

(defn complex-abs
  "Compute absolute value (magnitude) of a complex number."
  [[r i]]
  (Math/sqrt (+ (* r r) (* i i))))

(defn complex-approx=
  "Check if two complex numbers are approximately equal."
  ([[r1 i1] [r2 i2]] (complex-approx= [r1 i1] [r2 i2] epsilon))
  ([[r1 i1] [r2 i2] eps]
   (and (< (Math/abs (- r1 r2)) eps)
        (< (Math/abs (- i1 i2)) eps))))

(defn approx=
  "Check if two real numbers are approximately equal."
  ([a b] (approx= a b epsilon))
  ([a b eps] (< (Math/abs (- (double a) (double b))) eps)))

(defn to-interleaved
  "Convert a sequence of [real imag] pairs to interleaved double array."
  [complex-seq]
  (double-array (mapcat identity complex-seq)))

(defn from-interleaved
  "Convert interleaved double array to vector of [real imag] pairs."
  [^doubles arr]
  (let [n (quot (alength arr) 2)]
    (mapv (fn [i] [(aget arr (* 2 i)) (aget arr (inc (* 2 i)))]) (range n))))

(defn get-complex-element
  "Get complex element at row i, col j from column-major interleaved array."
  [^doubles arr ^long rows ^long i ^long j]
  (let [idx (* 2 (+ i (* j rows)))]
    [(aget arr idx) (aget arr (inc idx))]))

;; =============================================================================
;; Matrix Operations for Verification
;; =============================================================================

(defn complex-matrix-mul
  "Multiply two complex matrices A (m x k) and B (k x n) returning m x n.
   Matrices are column-major interleaved."
  [^doubles a a-rows a-cols ^doubles b b-rows b-cols]
  (let [a-rows (long a-rows)
        a-cols (long a-cols)
        b-rows (long b-rows)
        b-cols (long b-cols)
        result (double-array (* 2 a-rows b-cols))]
    (dotimes [j b-cols]
      (dotimes [i a-rows]
        (let [sum (reduce (fn [[sr si] ki]
                            (let [a-elem (get-complex-element a a-rows i ki)
                                  b-elem (get-complex-element b b-rows ki j)
                                  prod (complex-mul a-elem b-elem)]
                              [(+ sr (first prod)) (+ si (second prod))]))
                          [0.0 0.0]
                          (range a-cols))
              idx (* 2 (+ i (* j a-rows)))]
          (aset result idx (first sum))
          (aset result (inc idx) (second sum)))))
    result))

(defn complex-matrix-approx=
  "Check if two complex matrices are approximately equal."
  [^doubles a ^doubles b rows cols eps]
  (every? (fn [j]
            (every? (fn [i]
                      (complex-approx= (get-complex-element a rows i j)
                                       (get-complex-element b rows i j)
                                       eps))
                    (range rows)))
          (range cols)))

;; =============================================================================
;; LU Decomposition Tests
;; =============================================================================

(deftest zgetrf-identity-test
  (testing "LU factorization of complex identity matrix"
    ;; 2x2 identity: [[1+0i, 0], [0, 1+0i]]
    ;; Column-major interleaved: [1,0, 0,0, 0,0, 1,0]
    (let [a (double-array [1.0 0.0, 0.0 0.0, 0.0 0.0, 1.0 0.0])
          result (lapack-z/lu-factorize a 2)]
      (is (zero? (:info result)) "LU of identity should succeed")
      (is (not (:singular? result)) "Identity is not singular"))))

(deftest zgetrf-simple-test
  (testing "LU factorization of simple 2x2 complex matrix"
    ;; Matrix [[2+i, 1], [4+2i, 3+i]]
    ;; Column-major: [2,1, 4,2, 1,0, 3,1]
    (let [a (double-array [2.0 1.0, 4.0 2.0, 1.0 0.0, 3.0 1.0])
          result (lapack-z/lu-factorize a 2)]
      (is (zero? (:info result)) "LU should succeed")
      (is (not (:singular? result)) "Matrix should not be singular")
      (is (some? (:lu result)) "LU result should be returned")
      (is (some? (:ipiv result)) "Pivot indices should be returned"))))

(deftest zgetrf-singular-test
  (testing "LU of singular complex matrix"
    ;; Singular matrix: [[1+i, 2+2i], [1+i, 2+2i]] (identical rows)
    ;; Column-major: [1,1, 1,1, 2,2, 2,2]
    (let [a (double-array [1.0 1.0, 1.0 1.0, 2.0 2.0, 2.0 2.0])
          result (lapack-z/lu-factorize a 2)]
      (is (pos? (:info result)) "Singular matrix should have info > 0")
      (is (:singular? result) "Should be marked as singular"))))

;; =============================================================================
;; QR Decomposition Tests
;; =============================================================================

(deftest zgeqrf-basic-test
  (testing "QR factorization of 2x2 complex matrix"
    ;; Simple 2x2 complex matrix
    ;; [[1+0i, 2+i], [3+i, 4+2i]]
    ;; Column-major: [1,0, 3,1, 2,1, 4,2]
    (let [a (double-array [1.0 0.0, 3.0 1.0, 2.0 1.0, 4.0 2.0])
          {:keys [Q R info]} (lapack-z/qr-factorize a 2 2)]
      (is (zero? info) "QR should succeed")
      (is (some? Q) "Q should be returned")
      (is (some? R) "R should be returned"))))

(deftest zgeqrf-unitary-q-test
  (testing "Q from QR decomposition is unitary (Q^H * Q = I)"
    ;; 2x2 complex matrix
    (let [a (double-array [1.0 0.0, 3.0 1.0, 2.0 1.0, 4.0 2.0])
          {:keys [Q R info]} (lapack-z/qr-factorize a 2 2)]
      (is (zero? info))
      ;; For a unitary matrix Q: Q^H * Q = I
      ;; Check the diagonal elements of Q^H * Q are ~1
      ;; and off-diagonal are ~0
      (when Q
        (let [n 2
              ;; Compute Q^H * Q manually
              check-unitary (fn []
                              (let [qhq (double-array (* 2 n n))]
                                (dotimes [j n]
                                  (dotimes [i n]
                                    (let [sum (reduce (fn [[sr si] k]
                                                        (let [qki (get-complex-element Q n k i)
                                                              qkj (get-complex-element Q n k j)
                                                              qki-conj (complex-conj qki)
                                                              prod (complex-mul qki-conj qkj)]
                                                          [(+ sr (first prod))
                                                           (+ si (second prod))]))
                                                      [0.0 0.0]
                                                      (range n))]
                                      (aset qhq (* 2 (+ i (* j n))) (first sum))
                                      (aset qhq (inc (* 2 (+ i (* j n)))) (second sum)))))
                                ;; Check diagonal = 1+0i, off-diagonal = 0+0i
                                (and (complex-approx= (get-complex-element qhq n 0 0) [1.0 0.0] relaxed-epsilon)
                                     (complex-approx= (get-complex-element qhq n 1 1) [1.0 0.0] relaxed-epsilon)
                                     (complex-approx= (get-complex-element qhq n 0 1) [0.0 0.0] relaxed-epsilon)
                                     (complex-approx= (get-complex-element qhq n 1 0) [0.0 0.0] relaxed-epsilon))))]
          (is (check-unitary) "Q should be unitary"))))))

;; =============================================================================
;; SVD Tests
;; =============================================================================

(deftest zgesdd-basic-test
  (testing "SVD of 2x2 complex matrix"
    ;; 2x2 complex matrix
    (let [a (double-array [1.0 0.0, 3.0 1.0, 2.0 1.0, 4.0 2.0])
          {:keys [S U VT info]} (lapack-z/svd a 2 2)]
      (is (zero? info) "SVD should succeed")
      (is (some? S) "Singular values should be returned")
      (is (some? U) "U matrix should be returned")
      (is (some? VT) "VT matrix should be returned")
      ;; Singular values should be positive real numbers
      (when S
        (is (every? pos? S) "All singular values should be positive")))))

(deftest zgesdd-identity-test
  (testing "SVD of complex identity matrix"
    ;; Identity: all singular values should be 1
    (let [a (double-array [1.0 0.0, 0.0 0.0, 0.0 0.0, 1.0 0.0])
          {:keys [S info]} (lapack-z/svd a 2 2)]
      (is (zero? info))
      (is (approx= (aget S 0) 1.0 relaxed-epsilon))
      (is (approx= (aget S 1) 1.0 relaxed-epsilon)))))

;; =============================================================================
;; Eigenvalue Decomposition Tests
;; =============================================================================

(deftest zgeev-basic-test
  (testing "Eigenvalue decomposition of 2x2 complex matrix"
    ;; Diagonal matrix [[2+i, 0], [0, 3-i]]
    ;; Eigenvalues are 2+i and 3-i
    (let [a (double-array [2.0 1.0, 0.0 0.0, 0.0 0.0, 3.0 -1.0])
          {:keys [eigenvalues eigenvectors info]} (lapack-z/eigenvalue-decomposition a 2)]
      (is (zero? info) "Eigendecomposition should succeed")
      (is (= 2 (count eigenvalues)) "Should have 2 eigenvalues")
      ;; Eigenvalues should be 2+i and 3-i (order may vary)
      (let [eigs (set eigenvalues)]
        (is (or (some #(complex-approx= % [2.0 1.0] relaxed-epsilon) eigs)
                (some #(complex-approx= % [2.0 -1.0] relaxed-epsilon) eigs))
            "Should have eigenvalue 2+i or conjugate")))))

(deftest zgeev-rotation-matrix-test
  (testing "Eigenvalues of rotation matrix"
    ;; 90-degree rotation: [[0, -1], [1, 0]] has eigenvalues +/-i
    ;; Column-major: [0,0, 1,0, -1,0, 0,0]
    (let [a (double-array [0.0 0.0, 1.0 0.0, -1.0 0.0, 0.0 0.0])
          {:keys [eigenvalues info]} (lapack-z/eigenvalue-decomposition a 2)]
      (is (zero? info))
      ;; Eigenvalues should be +i and -i
      (let [real-parts (map first eigenvalues)
            imag-parts (map second eigenvalues)]
        (is (every? #(approx= % 0.0 relaxed-epsilon) real-parts)
            "Real parts should be 0")
        (is (approx= (Math/abs (first imag-parts)) 1.0 relaxed-epsilon)
            "Imaginary parts should be +/-1")))))

;; =============================================================================
;; Hermitian Eigenvalue Decomposition Tests
;; =============================================================================

(deftest zheev-basic-test
  (testing "Hermitian eigenvalue decomposition"
    ;; Hermitian matrix: A = A^H
    ;; [[2, 1+i], [1-i, 3]] is Hermitian
    ;; Column-major: [2,0, 1,-1, 1,1, 3,0]
    (let [a (double-array [2.0 0.0, 1.0 -1.0, 1.0 1.0, 3.0 0.0])
          {:keys [eigenvalues eigenvectors info]} (lapack-z/hermitian-eigenvalue a 2)]
      (is (zero? info) "Hermitian eigendecomposition should succeed")
      (is (some? eigenvalues) "Should return eigenvalues")
      ;; Eigenvalues of Hermitian matrices are ALWAYS real
      (is (every? #(Double/isFinite %) eigenvalues)
          "All eigenvalues should be finite real numbers"))))

(deftest zheev-identity-test
  (testing "Hermitian eigenvalues of identity are all 1"
    (let [a (double-array [1.0 0.0, 0.0 0.0, 0.0 0.0, 1.0 0.0])
          {:keys [eigenvalues info]} (lapack-z/hermitian-eigenvalue a 2)]
      (is (zero? info))
      (is (approx= (aget eigenvalues 0) 1.0 relaxed-epsilon))
      (is (approx= (aget eigenvalues 1) 1.0 relaxed-epsilon)))))

(deftest zheev-real-eigenvalues-test
  (testing "Hermitian matrix has real eigenvalues"
    ;; Real symmetric matrix (a special case of Hermitian)
    ;; [[1, 2], [2, 4]] - eigenvalues are 0 and 5
    (let [a (double-array [1.0 0.0, 2.0 0.0, 2.0 0.0, 4.0 0.0])
          {:keys [eigenvalues info]} (lapack-z/hermitian-eigenvalue a 2)]
      (is (zero? info))
      ;; Eigenvalues returned in ascending order
      (is (approx= (aget eigenvalues 0) 0.0 relaxed-epsilon) "First eigenvalue ~0")
      (is (approx= (aget eigenvalues 1) 5.0 relaxed-epsilon) "Second eigenvalue ~5"))))

;; =============================================================================
;; Linear Solver Tests
;; =============================================================================

(deftest zgesv-basic-test
  (testing "Complex linear solve A*x = b"
    ;; [[2, 1+i], [1-i, 2]] * [1+i, 2] = ...
    ;; Use simpler: identity * x = x
    (let [a (double-array [1.0 0.0, 0.0 0.0, 0.0 0.0, 1.0 0.0])
          b [[1.0 2.0] [3.0 4.0]]  ; x should equal b for identity
          {:keys [x info]} (lapack-z/linear-solve a b 2)]
      (is (zero? info) "Solve should succeed")
      (is (complex-approx= (first x) [1.0 2.0] relaxed-epsilon))
      (is (complex-approx= (second x) [3.0 4.0] relaxed-epsilon)))))

(deftest zgesv-simple-test
  (testing "Simple 2x2 complex linear solve"
    ;; [[2, 1], [1, 2]] * [1, 1] = [3, 3]
    ;; Real matrix with real solution
    (let [a (double-array [2.0 0.0, 1.0 0.0, 1.0 0.0, 2.0 0.0])
          b [[3.0 0.0] [3.0 0.0]]
          {:keys [x info]} (lapack-z/linear-solve a b 2)]
      (is (zero? info))
      ;; Solution should be [1, 1] (real)
      (is (approx= (first (first x)) 1.0 relaxed-epsilon))
      (is (approx= (first (second x)) 1.0 relaxed-epsilon)))))

(deftest zgesv-singular-test
  (testing "Singular matrix in linear solve"
    ;; Singular: [[1, 1], [1, 1]]
    (let [a (double-array [1.0 0.0, 1.0 0.0, 1.0 0.0, 1.0 0.0])
          b [[2.0 0.0] [2.0 0.0]]
          {:keys [info]} (lapack-z/linear-solve a b 2)]
      (is (pos? info) "Should fail for singular matrix"))))

;; =============================================================================
;; Least Squares Tests
;; =============================================================================

(deftest zgels-exact-solution-test
  (testing "Least squares with exact solution (square system)"
    ;; [[2, 0], [0, 2]] * [3, 4] = [6, 8]
    (let [a (double-array [2.0 0.0, 0.0 0.0, 0.0 0.0, 2.0 0.0])
          b [[6.0 0.0] [8.0 0.0]]
          {:keys [x info]} (lapack-z/least-squares a b 2 2)]
      (is (zero? info) "Least squares should succeed")
      ;; Solution should be [3, 4]
      (is (approx= (first (first x)) 3.0 relaxed-epsilon))
      (is (approx= (first (second x)) 4.0 relaxed-epsilon)))))

(deftest zgels-overdetermined-test
  (testing "Overdetermined complex least squares"
    ;; 3 equations, 2 unknowns
    ;; [[1, 0], [0, 1], [1, 1]] * [1, 2] = [1, 2, 3]
    ;; This has an exact solution
    (let [a (double-array [1.0 0.0, 0.0 0.0, 1.0 0.0,
                           0.0 0.0, 1.0 0.0, 1.0 0.0])
          b [[1.0 0.0] [2.0 0.0] [3.0 0.0]]
          {:keys [x info]} (lapack-z/least-squares a b 3 2)]
      (is (zero? info))
      ;; Solution should be [1, 2]
      (is (approx= (first (first x)) 1.0 relaxed-epsilon))
      (is (approx= (first (second x)) 2.0 relaxed-epsilon)))))

;; =============================================================================
;; Matrix Inverse Tests
;; =============================================================================

(deftest zgetri-identity-test
  (testing "Inverse of identity is identity"
    (let [a (double-array [1.0 0.0, 0.0 0.0, 0.0 0.0, 1.0 0.0])
          {:keys [inv inv-pairs info]} (lapack-z/matrix-inverse a 2)]
      (is (zero? info) "Inverse should succeed")
      (is (some? inv))
      ;; Inverse of identity is identity
      (is (complex-approx= (get-complex-element inv 2 0 0) [1.0 0.0] relaxed-epsilon))
      (is (complex-approx= (get-complex-element inv 2 1 1) [1.0 0.0] relaxed-epsilon))
      (is (complex-approx= (get-complex-element inv 2 0 1) [0.0 0.0] relaxed-epsilon))
      (is (complex-approx= (get-complex-element inv 2 1 0) [0.0 0.0] relaxed-epsilon)))))

(deftest zgetri-simple-test
  (testing "Inverse of simple 2x2 complex matrix"
    ;; [[2, 0], [0, 2]] has inverse [[0.5, 0], [0, 0.5]]
    (let [a (double-array [2.0 0.0, 0.0 0.0, 0.0 0.0, 2.0 0.0])
          {:keys [inv info]} (lapack-z/matrix-inverse a 2)]
      (is (zero? info))
      (is (complex-approx= (get-complex-element inv 2 0 0) [0.5 0.0] relaxed-epsilon))
      (is (complex-approx= (get-complex-element inv 2 1 1) [0.5 0.0] relaxed-epsilon)))))

(deftest zgetri-singular-test
  (testing "Inverse of singular matrix fails"
    ;; Singular: [[1, 1], [1, 1]]
    (let [a (double-array [1.0 0.0, 1.0 0.0, 1.0 0.0, 1.0 0.0])
          {:keys [info]} (lapack-z/matrix-inverse a 2)]
      (is (pos? info) "Singular matrix should have info > 0"))))

(deftest zgetri-verify-inverse-test
  (testing "A * A^(-1) = I"
    ;; [[1+i, 2], [3-i, 4+2i]]
    (let [a (double-array [1.0 1.0, 3.0 -1.0, 2.0 0.0, 4.0 2.0])
          {:keys [inv info]} (lapack-z/matrix-inverse a 2)]
      (is (zero? info))
      (when (zero? info)
        (let [product (complex-matrix-mul a 2 2 inv 2 2)]
          ;; Result should be identity
          (is (complex-approx= (get-complex-element product 2 0 0) [1.0 0.0] relaxed-epsilon)
              "A * A^-1 diagonal (0,0) should be 1")
          (is (complex-approx= (get-complex-element product 2 1 1) [1.0 0.0] relaxed-epsilon)
              "A * A^-1 diagonal (1,1) should be 1")
          (is (complex-approx= (get-complex-element product 2 0 1) [0.0 0.0] relaxed-epsilon)
              "A * A^-1 off-diagonal (0,1) should be 0")
          (is (complex-approx= (get-complex-element product 2 1 0) [0.0 0.0] relaxed-epsilon)
              "A * A^-1 off-diagonal (1,0) should be 0"))))))

;; =============================================================================
;; Integration Tests
;; =============================================================================

(deftest complex-arithmetic-sanity-test
  (testing "Complex number helper functions"
    (is (complex-approx= (complex-add [1.0 2.0] [3.0 4.0]) [4.0 6.0]))
    (is (complex-approx= (complex-mul [1.0 2.0] [3.0 4.0]) [-5.0 10.0]))
    (is (complex-approx= (complex-conj [1.0 2.0]) [1.0 -2.0]))
    (is (approx= (complex-abs [3.0 4.0]) 5.0))))

(deftest interleaved-conversion-test
  (testing "Conversion between interleaved and pair formats"
    (let [pairs [[1.0 2.0] [3.0 4.0] [5.0 6.0]]
          interleaved (to-interleaved pairs)
          back (from-interleaved interleaved)]
      (is (= (count pairs) (count back)))
      (doseq [[p b] (map vector pairs back)]
        (is (complex-approx= p b))))))
