(ns metalmatrix.impl.protocols.vector-ops
  "Vector operations protocol implementations for core.matrix compatibility.

   This namespace implements vector-specific operations using Apple Accelerate
   framework via optimized BLAS functions.

   PVectorOps:
   - length: Euclidean norm (L2 norm) using cblas_dnrm2
   - length-squared: Squared length using dot product with self
   - normalise: Return unit vector: v / ||v||
   - vector-dot: Dot product using cblas_ddot

   PVectorDistance:
   - distance: Euclidean distance ||a - b|| using matrix-sub and cblas_dnrm2

   PVectorCross:
   - cross-product: Cross product of two 3D vectors (direct formula)
   - cross-product!: Cross product storing result in first vector

   Technical notes:
   - cblas_dnrm2(n, x, incx) returns sqrt(sum(x[i]^2))
   - length-squared is computed as dot(v, v) for efficiency
   - normalise clones the vector and scales by 1/length
   - distance is computed as length(a - b) for efficiency
   - cross-product uses direct formula (no BLAS equivalent)
   - These operations work on any matrix treated as a flat vector"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base]
            [metalmatrix.impl.protocols.arithmetic])  ; Load for matrix-sub
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(def ^:private ^ValueLayout double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(defn- element-count
  "Return the total number of elements in a matrix/vector."
  ^long [^AccelerateMatrix m]
  (* (.-rows m) (.-cols m)))

(defn- clone-matrix-native
  "Create an independent copy of an AccelerateMatrix with its own memory arena.
   Uses direct MemorySegment copy for O(n) native memory copying."
  ^AccelerateMatrix [^AccelerateMatrix m]
  (let [rows (.-rows m)
        cols (.-cols m)
        stride (.-stride m)
        column-major? (.-column-major? m)
        src-data ^MemorySegment (.-data m)
        byte-size (.byteSize src-data)
        ;; Create a new arena for the clone (independent lifecycle)
        new-arena (Arena/ofShared)
        ;; Allocate new memory segment in the new arena
        new-data (.allocate new-arena byte-size (.byteAlignment double-layout))]
    ;; Copy the raw bytes from source to destination
    (MemorySegment/copy src-data 0 new-data 0 byte-size)
    ;; Create and return the new AccelerateMatrix with its own arena
    (AccelerateMatrix. new-data rows cols stride new-arena column-major?)))

(defn- scale-in-place!
  "Scale all elements of a matrix/vector in-place by a scalar value.
   Uses cblas_dscal: x = alpha * x
   Returns the modified matrix."
  [^AccelerateMatrix m ^double alpha]
  (let [n (int (element-count m))
        data ^MemorySegment (.-data m)]
    (MethodHandles/callDscal n alpha data 1))
  m)

;; =============================================================================
;; BLAS Vector Operations
;; =============================================================================

(defn- vector-norm
  "Compute the Euclidean norm (L2 norm) of a vector/matrix using cblas_dnrm2.
   Returns sqrt(sum(x[i]^2))."
  ^double [^AccelerateMatrix v]
  (let [n (int (element-count v))
        data ^MemorySegment (.-data v)]
    (MethodHandles/callDnrm2 n data 1)))

(defn- vector-dot-product
  "Compute the dot product of two vectors/matrices using cblas_ddot.
   Returns sum(a[i] * b[i])."
  ^double [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [n (int (element-count a))
        a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)]
    (MethodHandles/callDdot n a-data 1 b-data 1)))

;; =============================================================================
;; PVectorOps Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PVectorOps

  (vector-dot [a b]
    ;; Compute the dot product of two vectors.
    ;; Both arrays must have the same number of elements.
    (cond
      (instance? AccelerateMatrix b)
      (do
        (let [a-len (element-count a)
              b-len (element-count b)]
          (when-not (== a-len b-len)
            (throw (IllegalArgumentException.
                    (str "Dot product requires vectors with same number of elements: "
                         a-len " vs " b-len)))))
        (vector-dot-product a b))

      ;; Scalar case - multiply all elements by scalar and sum
      (number? b)
      (let [n (element-count a)
            data ^MemorySegment (.-data a)
            scalar (double b)]
        (* scalar
           (loop [i 0 sum 0.0]
             (if (< i n)
               (recur (inc i) (+ sum (.getAtIndex data double-layout i)))
               sum))))

      :else
      (mp/vector-dot a (base/->accelerate-matrix b))))

  (length [v]
    ;; Return the Euclidean length (L2 norm) of the vector.
    ;; Uses cblas_dnrm2 which computes sqrt(sum(x[i]^2)).
    (vector-norm v))

  (length-squared [v]
    ;; Return the squared length of the vector.
    ;; Computed as dot(v, v) = sum(v[i]^2), more efficient than (length)^2
    ;; since it avoids the sqrt operation.
    (vector-dot-product v v))

  (normalise [v]
    ;; Return a unit vector in the same direction as v.
    ;; Computed as v / ||v|| using clone + scale.
    ;; Returns a zero vector if the input has zero length.
    (let [len (vector-norm v)]
      (if (zero? len)
        ;; Return a clone of the zero vector
        (clone-matrix-native v)
        ;; Clone and scale by 1/length
        (let [result (clone-matrix-native v)]
          (scale-in-place! result (/ 1.0 len)))))))

;; =============================================================================
;; PVectorDistance Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PVectorDistance

  (distance [a b]
    ;; Compute the Euclidean distance between two vectors: ||a - b||
    ;; This is the L2 norm of the difference vector.
    ;; Uses matrix-sub to compute the difference, then cblas_dnrm2 for the norm.
    (cond
      (instance? AccelerateMatrix b)
      (let [diff (mp/matrix-sub a b)]
        ;; diff is a new AccelerateMatrix from matrix-sub
        ;; Compute its norm using cblas_dnrm2
        (try
          (vector-norm diff)
          (finally
            ;; Clean up the temporary difference matrix
            (.close ^AccelerateMatrix diff))))

      ;; Convert other types to AccelerateMatrix
      :else
      (let [b-matrix (base/->accelerate-matrix b)]
        (try
          (mp/distance a b-matrix)
          (finally
            (.close ^AccelerateMatrix b-matrix)))))))

;; =============================================================================
;; PVectorCross Protocol Implementation
;; =============================================================================

(defn- validate-3d-vector
  "Validate that a matrix/vector has exactly 3 elements for cross product.
   Returns the element count if valid, throws if not."
  ^long [^AccelerateMatrix v msg]
  (let [n (element-count v)]
    (when-not (== n 3)
      (throw (IllegalArgumentException.
              (str msg " requires 3D vectors, got " n " elements"))))
    n))

(defn- cross-product-3d
  "Compute cross product of two 3D vectors using direct formula.
   Returns a new AccelerateMatrix containing the result.

   For vectors a = [a1, a2, a3] and b = [b1, b2, b3]:
   result[0] = a2*b3 - a3*b2
   result[1] = a3*b1 - a1*b3
   result[2] = a1*b2 - a2*b1"
  ^AccelerateMatrix [^AccelerateMatrix a ^AccelerateMatrix b]
  (let [a-data ^MemorySegment (.-data a)
        b-data ^MemorySegment (.-data b)
        ;; Extract components from a
        a1 (.getAtIndex a-data double-layout 0)
        a2 (.getAtIndex a-data double-layout 1)
        a3 (.getAtIndex a-data double-layout 2)
        ;; Extract components from b
        b1 (.getAtIndex b-data double-layout 0)
        b2 (.getAtIndex b-data double-layout 1)
        b3 (.getAtIndex b-data double-layout 2)
        ;; Compute cross product components
        r1 (- (* a2 b3) (* a3 b2))
        r2 (- (* a3 b1) (* a1 b3))
        r3 (- (* a1 b2) (* a2 b1))
        ;; Create result matrix (row vector with 3 elements)
        result-arena (Arena/ofShared)
        result-data (.allocate result-arena (* 3 (.byteSize double-layout)) (.byteAlignment double-layout))]
    ;; Store result components
    (.setAtIndex result-data double-layout 0 r1)
    (.setAtIndex result-data double-layout 1 r2)
    (.setAtIndex result-data double-layout 2 r3)
    ;; Return as row vector (1x3 matrix)
    (AccelerateMatrix. result-data 1 3 1 result-arena true)))

(extend-type AccelerateMatrix
  mp/PVectorCross

  (cross-product [a b]
    ;; Compute the cross product of two 3D vectors.
    ;; Returns a new vector containing a x b.
    ;; Both vectors must have exactly 3 elements.
    (validate-3d-vector a "Cross product")
    (cond
      (instance? AccelerateMatrix b)
      (do
        (validate-3d-vector b "Cross product")
        (cross-product-3d a b))

      :else
      (let [b-matrix (base/->accelerate-matrix b)]
        (try
          (mp/cross-product a b-matrix)
          (finally
            (.close ^AccelerateMatrix b-matrix))))))

  (cross-product! [a b]
    ;; Compute the cross product of two 3D vectors, storing result in a.
    ;; Both vectors must have exactly 3 elements.
    ;; Note: We must compute all components before storing since
    ;; a is being modified while also being read.
    (validate-3d-vector a "Cross product")
    (let [result (cond
                   (instance? AccelerateMatrix b)
                   (do
                     (validate-3d-vector b "Cross product")
                     (cross-product-3d a b))

                   :else
                   (let [b-matrix (base/->accelerate-matrix b)]
                     (try
                       (cross-product-3d a b-matrix)
                       (finally
                         (.close ^AccelerateMatrix b-matrix)))))
          a-data ^MemorySegment (.-data a)
          result-data ^MemorySegment (.-data result)]
      ;; Copy result back into a
      (try
        (.setAtIndex a-data double-layout 0 (.getAtIndex result-data double-layout 0))
        (.setAtIndex a-data double-layout 1 (.getAtIndex result-data double-layout 1))
        (.setAtIndex a-data double-layout 2 (.getAtIndex result-data double-layout 2))
        (finally
          (.close ^AccelerateMatrix result)))
      a)))
