(ns metalmatrix.generators
  "Property-based test generators for matrices using test.check.

   Provides generators for matrix shapes, double values, vectors, and
   various matrix types including square and symmetric matrices."
  (:require [clojure.test.check.generators :as gen]))

;; =============================================================================
;; Configuration constants
;; =============================================================================

(def ^:const default-min-dim 1)
(def ^:const default-max-dim 10)
(def ^:const default-max-abs-value 1e6)

;; =============================================================================
;; Shape generators
;; =============================================================================

(defn gen-dim
  "Generator for a single dimension (rows or cols).
   Returns positive integers within the specified bounds."
  ([]
   (gen-dim default-min-dim default-max-dim))
  ([min-dim max-dim]
   (gen/choose min-dim max-dim)))

(defn gen-shape
  "Generator for matrix shapes as [rows cols] pairs.

   Options:
     :min-rows, :max-rows - bounds for row count (default 1-10)
     :min-cols, :max-cols - bounds for column count (default 1-10)"
  ([]
   (gen-shape {}))
  ([{:keys [min-rows max-rows min-cols max-cols]
     :or {min-rows default-min-dim
          max-rows default-max-dim
          min-cols default-min-dim
          max-cols default-max-dim}}]
   (gen/tuple (gen/choose min-rows max-rows)
              (gen/choose min-cols max-cols))))

(defn gen-square-shape
  "Generator for square matrix shapes as [n n] pairs."
  ([]
   (gen-square-shape default-min-dim default-max-dim))
  ([min-dim max-dim]
   (gen/fmap (fn [n] [n n])
             (gen/choose min-dim max-dim))))

;; =============================================================================
;; Double value generators
;; =============================================================================

(def gen-finite-double
  "Generator for finite double values (excludes NaN and infinities).
   Includes positive, negative, and zero values."
  (gen/double* {:infinite? false :NaN? false}))

(def gen-small-double
  "Generator for small double values in range [-1.0, 1.0].
   Useful for testing numerical stability."
  (gen/double* {:infinite? false :NaN? false :min -1.0 :max 1.0}))

(def gen-positive-double
  "Generator for positive finite doubles."
  (gen/double* {:infinite? false :NaN? false :min Double/MIN_VALUE :max default-max-abs-value}))

(def gen-non-negative-double
  "Generator for non-negative finite doubles (including zero)."
  (gen/double* {:infinite? false :NaN? false :min 0.0 :max default-max-abs-value}))

(defn gen-bounded-double
  "Generator for doubles within specified bounds [min-val, max-val]."
  [min-val max-val]
  (gen/double* {:infinite? false :NaN? false :min min-val :max max-val}))

(def gen-double
  "Default double generator - produces finite doubles with a mix of:
   - Edge cases: 0.0, -0.0, very small values
   - Normal values across a wide range
   - Negative and positive values"
  (gen/frequency
   [[1 (gen/return 0.0)]
    [1 (gen/return -0.0)]
    [1 (gen/return 1.0)]
    [1 (gen/return -1.0)]
    [1 (gen/return Double/MIN_VALUE)]
    [1 (gen/return (- Double/MIN_VALUE))]
    [1 (gen/return Double/MAX_VALUE)]
    [1 (gen/return (- Double/MAX_VALUE))]
    [42 gen-finite-double]]))

(def gen-safe-double
  "Generator for 'safe' doubles that avoid extreme values.
   Useful for tests where overflow/underflow would cause issues."
  (gen/double* {:infinite? false :NaN? false :min -1e10 :max 1e10}))

;; =============================================================================
;; Double array generators
;; =============================================================================

(defn gen-double-array
  "Generator for primitive double arrays of specified size."
  ([size]
   (gen-double-array size gen-safe-double))
  ([size double-gen]
   (gen/fmap double-array
             (gen/vector double-gen size))))

(defn gen-double-array-sized
  "Generator for primitive double arrays with size in [min-size, max-size]."
  ([min-size max-size]
   (gen-double-array-sized min-size max-size gen-safe-double))
  ([min-size max-size double-gen]
   (gen/bind (gen/choose min-size max-size)
             (fn [size]
               (gen-double-array size double-gen)))))

;; =============================================================================
;; Vector generators
;; =============================================================================

(defn gen-vector-of-doubles
  "Generator for vectors (Clojure persistent vectors) of doubles.

   Options:
     :min-length, :max-length - bounds for vector length (default 1-10)
     :double-gen - generator for individual doubles (default gen-safe-double)"
  ([]
   (gen-vector-of-doubles {}))
  ([{:keys [min-length max-length double-gen]
     :or {min-length default-min-dim
          max-length default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/choose min-length max-length)
             (fn [length]
               (gen/vector double-gen length)))))

(def gen-vector
  "Default vector generator - vectors of safe doubles with length 1-10."
  (gen-vector-of-doubles))

(defn gen-unit-vector
  "Generator for unit vectors (vectors with L2 norm = 1).
   First generates a random vector, then normalizes it."
  [length]
  (gen/fmap (fn [v]
              (let [norm (Math/sqrt (reduce + (map #(* % %) v)))]
                (if (zero? norm)
                  ;; Handle zero vector edge case
                  (assoc (vec (repeat length 0.0)) 0 1.0)
                  (mapv #(/ % norm) v))))
            (gen/vector gen-safe-double length)))

;; =============================================================================
;; Matrix generators
;; =============================================================================

(defn gen-matrix-with-shape
  "Generator for a matrix (nested vectors) with the given [rows cols] shape."
  ([[rows cols]]
   (gen-matrix-with-shape [rows cols] gen-safe-double))
  ([[rows cols] double-gen]
   (gen/vector (gen/vector double-gen cols) rows)))

(defn gen-matrix
  "Generator for matrices (nested vectors of doubles) with configurable shape.

   Options:
     :min-rows, :max-rows - bounds for row count (default 1-10)
     :min-cols, :max-cols - bounds for column count (default 1-10)
     :double-gen - generator for individual doubles (default gen-safe-double)"
  ([]
   (gen-matrix {}))
  ([{:keys [min-rows max-rows min-cols max-cols double-gen]
     :or {min-rows default-min-dim
          max-rows default-max-dim
          min-cols default-min-dim
          max-cols default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen-shape {:min-rows min-rows :max-rows max-rows
                         :min-cols min-cols :max-cols max-cols})
             (fn [[rows cols]]
               (gen-matrix-with-shape [rows cols] double-gen)))))

(defn gen-square-matrix
  "Generator for square matrices with dimension n x n.

   Options:
     :min-dim, :max-dim - bounds for matrix dimension (default 1-10)
     :double-gen - generator for individual doubles (default gen-safe-double)"
  ([]
   (gen-square-matrix {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim default-min-dim
          max-dim default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/choose min-dim max-dim)
             (fn [n]
               (gen-matrix-with-shape [n n] double-gen)))))

(defn gen-symmetric-matrix
  "Generator for symmetric matrices (where A = A^T).
   Generates the upper triangle and mirrors it to the lower triangle.

   Options:
     :min-dim, :max-dim - bounds for matrix dimension (default 1-10)
     :double-gen - generator for individual doubles (default gen-safe-double)"
  ([]
   (gen-symmetric-matrix {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim default-min-dim
          max-dim default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/choose min-dim max-dim)
             (fn [n]
               ;; Generate n*(n+1)/2 values for upper triangle (including diagonal)
               (gen/fmap
                (fn [upper-values]
                  (let [;; Create matrix from upper triangle values
                        get-upper-idx (fn [i j]
                                        ;; Index into upper triangle array for position [i,j] where i <= j
                                        (+ (* i n) j (- (quot (* i (inc i)) 2))))
                        upper-arr (vec upper-values)]
                    (vec (for [i (range n)]
                           (vec (for [j (range n)]
                                  (if (<= i j)
                                    (upper-arr (get-upper-idx i j))
                                    (upper-arr (get-upper-idx j i)))))))))
                (gen/vector double-gen (quot (* n (inc n)) 2)))))))

;; =============================================================================
;; Special matrix generators
;; =============================================================================

(defn gen-identity-matrix
  "Generator for identity matrices of size n x n."
  [n]
  (gen/return
   (vec (for [i (range n)]
          (vec (for [j (range n)]
                 (if (= i j) 1.0 0.0)))))))

(defn gen-diagonal-matrix
  "Generator for diagonal matrices.

   Options:
     :min-dim, :max-dim - bounds for matrix dimension (default 1-10)
     :double-gen - generator for diagonal values (default gen-safe-double)"
  ([]
   (gen-diagonal-matrix {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim default-min-dim
          max-dim default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/choose min-dim max-dim)
             (fn [n]
               (gen/fmap
                (fn [diag-values]
                  (vec (for [i (range n)]
                         (vec (for [j (range n)]
                                (if (= i j)
                                  (nth diag-values i)
                                  0.0))))))
                (gen/vector double-gen n))))))

(defn gen-positive-definite-matrix
  "Generator for positive definite matrices (A = B^T * B where B is random).
   These matrices have all positive eigenvalues and are useful for testing
   matrix decompositions like Cholesky.

   Options:
     :min-dim, :max-dim - bounds for matrix dimension (default 1-5, smaller for perf)
     :double-gen - generator for values (default gen-small-double)"
  ([]
   (gen-positive-definite-matrix {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim 1
          max-dim 5
          double-gen gen-small-double}}]
   (gen/bind (gen/choose min-dim max-dim)
             (fn [n]
               (gen/fmap
                (fn [b]
                  ;; Compute B^T * B
                  (let [bt (apply mapv vector b)] ; transpose
                    (vec (for [i (range n)]
                           (vec (for [j (range n)]
                                  (reduce + (map * (nth bt i) (nth b j)))))))))
                (gen-matrix-with-shape [n n] double-gen))))))

(defn gen-upper-triangular-matrix
  "Generator for upper triangular matrices (zeros below diagonal).

   Options:
     :min-dim, :max-dim - bounds for matrix dimension (default 1-10)
     :double-gen - generator for values (default gen-safe-double)"
  ([]
   (gen-upper-triangular-matrix {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim default-min-dim
          max-dim default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/choose min-dim max-dim)
             (fn [n]
               ;; Generate n*(n+1)/2 values for upper triangle
               (gen/fmap
                (fn [upper-values]
                  (let [upper-arr (vec upper-values)
                        get-idx (fn [i j] (+ (* i n) j (- (quot (* i (inc i)) 2))))]
                    (vec (for [i (range n)]
                           (vec (for [j (range n)]
                                  (if (<= i j)
                                    (upper-arr (get-idx i j))
                                    0.0)))))))
                (gen/vector double-gen (quot (* n (inc n)) 2)))))))

(defn gen-lower-triangular-matrix
  "Generator for lower triangular matrices (zeros above diagonal).

   Options:
     :min-dim, :max-dim - bounds for matrix dimension (default 1-10)
     :double-gen - generator for values (default gen-safe-double)"
  ([]
   (gen-lower-triangular-matrix {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim default-min-dim
          max-dim default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/choose min-dim max-dim)
             (fn [n]
               ;; Generate n*(n+1)/2 values for lower triangle
               (gen/fmap
                (fn [lower-values]
                  (let [lower-arr (vec lower-values)
                        get-idx (fn [i j] (+ (quot (* i (inc i)) 2) j))]
                    (vec (for [i (range n)]
                           (vec (for [j (range n)]
                                  (if (>= i j)
                                    (lower-arr (get-idx i j))
                                    0.0)))))))
                (gen/vector double-gen (quot (* n (inc n)) 2)))))))

;; =============================================================================
;; Matrix pair generators (useful for binary operations)
;; =============================================================================

(defn gen-matrix-pair
  "Generator for pairs of matrices with compatible shapes for matrix multiplication.
   Returns [A B] where A is m x k and B is k x n."
  ([]
   (gen-matrix-pair {}))
  ([{:keys [min-dim max-dim double-gen]
     :or {min-dim default-min-dim
          max-dim default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen/tuple (gen/choose min-dim max-dim)
                        (gen/choose min-dim max-dim)
                        (gen/choose min-dim max-dim))
             (fn [[m k n]]
               (gen/tuple (gen-matrix-with-shape [m k] double-gen)
                          (gen-matrix-with-shape [k n] double-gen))))))

(defn gen-same-shape-matrix-pair
  "Generator for pairs of matrices with identical shapes.
   Useful for element-wise operations."
  ([]
   (gen-same-shape-matrix-pair {}))
  ([{:keys [min-rows max-rows min-cols max-cols double-gen]
     :or {min-rows default-min-dim
          max-rows default-max-dim
          min-cols default-min-dim
          max-cols default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen-shape {:min-rows min-rows :max-rows max-rows
                         :min-cols min-cols :max-cols max-cols})
             (fn [shape]
               (gen/tuple (gen-matrix-with-shape shape double-gen)
                          (gen-matrix-with-shape shape double-gen))))))

(defn gen-matrix-and-vector
  "Generator for a matrix and a compatible vector for matrix-vector multiplication.
   Returns [A v] where A is m x n and v has length n."
  ([]
   (gen-matrix-and-vector {}))
  ([{:keys [min-rows max-rows min-cols max-cols double-gen]
     :or {min-rows default-min-dim
          max-rows default-max-dim
          min-cols default-min-dim
          max-cols default-max-dim
          double-gen gen-safe-double}}]
   (gen/bind (gen-shape {:min-rows min-rows :max-rows max-rows
                         :min-cols min-cols :max-cols max-cols})
             (fn [[rows cols]]
               (gen/tuple (gen-matrix-with-shape [rows cols] double-gen)
                          (gen/vector double-gen cols))))))

;; =============================================================================
;; Convenience bindings
;; =============================================================================

(def gen-small-matrix
  "Generator for small matrices (1-4 x 1-4) useful for quick tests."
  (gen-matrix {:max-rows 4 :max-cols 4}))

(def gen-small-square-matrix
  "Generator for small square matrices (1-4 x 1-4) useful for quick tests."
  (gen-square-matrix {:max-dim 4}))
