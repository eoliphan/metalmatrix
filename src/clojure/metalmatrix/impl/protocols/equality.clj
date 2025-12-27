(ns metalmatrix.impl.protocols.equality
  "Implementation of matrix equality, summation, and min/max protocols for AccelerateMatrix.

   Provides:
   - PMatrixEquality: numerical equality comparison
   - PMatrixEqualityEpsilon: equality with tolerance
   - PSummable: element sum calculation using vDSP_sveD
   - PElementMinMax: element min/max using vDSP_minvD and vDSP_maxvD

   Both equality protocols handle shape mismatch (returns false if shapes differ)
   and compare elements numerically using == for exact equality or
   tolerance-based comparison for approximate equality."
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn- shapes-match?
  "Check if two matrices have the same shape."
  [^AccelerateMatrix a ^AccelerateMatrix b]
  (and (== (.-rows a) (.-rows b))
       (== (.-cols a) (.-cols b))))

(defn- elements-equal?
  "Check if all elements of two matrices are numerically equal using ==."
  [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [rows (.-rows a)
        cols (.-cols a)]
    (loop [i 0]
      (if (>= i rows)
        true
        (let [row-equal? (loop [j 0]
                           (if (>= j cols)
                             true
                             (if (== (base/mget a i j) (base/mget b i j))
                               (recur (inc j))
                               false)))]
          (if row-equal?
            (recur (inc i))
            false))))))

(defn- elements-equal-epsilon?
  "Check if all elements of two matrices are equal within epsilon tolerance.
   For each pair of elements ai, bi: |ai - bi| <= eps"
  [^AccelerateMatrix a ^AccelerateMatrix b ^double eps]
  (let [rows (.-rows a)
        cols (.-cols a)]
    (loop [i 0]
      (if (>= i rows)
        true
        (let [row-equal? (loop [j 0]
                           (if (>= j cols)
                             true
                             (let [diff (Math/abs (- (base/mget a i j) (base/mget b i j)))]
                               (if (<= diff eps)
                                 (recur (inc j))
                                 false))))]
          (if row-equal?
            (recur (inc i))
            false))))))

(defn- coerce-to-accelerate-matrix
  "Attempt to coerce a value to AccelerateMatrix for comparison.
   Returns nil if coercion is not possible."
  [x]
  (cond
    (instance? AccelerateMatrix x) x
    ;; Try to coerce via nested vectors if it's a sequential
    (and (sequential? x) (every? sequential? x))
    (try
      (base/->accelerate-matrix (vec (map vec x)))
      (catch Exception _ nil))
    ;; Handle 1D sequences as row vectors
    (sequential? x)
    (try
      (base/->accelerate-matrix [(vec x)])
      (catch Exception _ nil))
    :else nil))

;; =============================================================================
;; PMatrixEquality Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixEquality
  (matrix-equals [a b]
    (if (instance? AccelerateMatrix b)
      ;; Both are AccelerateMatrix - direct comparison
      (and (shapes-match? a b)
           (elements-equal? a b))
      ;; Try to coerce b to AccelerateMatrix
      (if-let [b-matrix (coerce-to-accelerate-matrix b)]
        (try
          (and (shapes-match? a b-matrix)
               (elements-equal? a b-matrix))
          (finally
            (.close b-matrix)))
        ;; Cannot coerce - not equal
        false))))

;; =============================================================================
;; PMatrixEqualityEpsilon Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixEqualityEpsilon
  (matrix-equals-epsilon [a b eps]
    (let [eps (double eps)]
      (if (instance? AccelerateMatrix b)
        ;; Both are AccelerateMatrix - direct comparison
        (and (shapes-match? a b)
             (elements-equal-epsilon? a b eps))
        ;; Try to coerce b to AccelerateMatrix
        (if-let [b-matrix (coerce-to-accelerate-matrix b)]
          (try
            (and (shapes-match? a b-matrix)
                 (elements-equal-epsilon? a b-matrix eps))
            (finally
              (.close b-matrix)))
          ;; Cannot coerce - not equal
          false)))))

;; =============================================================================
;; ValueLayout for double
;; =============================================================================

(def ^:private double-layout ValueLayout/JAVA_DOUBLE)

;; =============================================================================
;; PSummable Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PSummable
  (element-sum [m]
    (let [rows (.-rows m)
          cols (.-cols m)
          n (long (* rows cols))
          data ^MemorySegment (.-data m)
          arena ^Arena (.-arena m)]
      ;; Allocate space for the scalar result in the same arena
      (let [result-seg (.allocate arena double-layout)]
        (try
          (MethodHandles/callSveD data result-seg n)
          (.get result-seg double-layout 0)
          (catch Throwable t
            ;; Fallback to manual sum if native call fails
            (reduce + 0.0 (for [i (range rows)
                                j (range cols)]
                            (base/mget m i j)))))))))

;; =============================================================================
;; PElementMinMax Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PElementMinMax
  (element-min [m]
    (let [rows (.-rows m)
          cols (.-cols m)
          n (long (* rows cols))
          data ^MemorySegment (.-data m)
          arena ^Arena (.-arena m)]
      ;; Allocate space for the scalar result in the same arena
      (let [result-seg (.allocate arena double-layout)]
        (try
          (MethodHandles/callMinvD data result-seg n)
          (.get result-seg double-layout 0)
          (catch Throwable t
            ;; Fallback to manual min if native call fails
            (reduce min (for [i (range rows)
                              j (range cols)]
                          (base/mget m i j))))))))
  (element-max [m]
    (let [rows (.-rows m)
          cols (.-cols m)
          n (long (* rows cols))
          data ^MemorySegment (.-data m)
          arena ^Arena (.-arena m)]
      ;; Allocate space for the scalar result in the same arena
      (let [result-seg (.allocate arena double-layout)]
        (try
          (MethodHandles/callMaxvD data result-seg n)
          (.get result-seg double-layout 0)
          (catch Throwable t
            ;; Fallback to manual max if native call fails
            (reduce max (for [i (range rows)
                              j (range cols)]
                          (base/mget m i j)))))))))
