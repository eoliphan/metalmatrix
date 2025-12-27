(ns metalmatrix.impl.protocols.blas
  "BLAS Level 2 and Level 3 protocol implementations for direct BLAS operations.

   This namespace provides the PBLASBase protocol which exposes the underlying
   BLAS operations with full control over parameters like alpha, beta, and
   transpose options. These are lower-level than the standard core.matrix
   protocols and are useful for advanced users who need fine-grained control.

   PBLASBase Protocol:
   - gemm! - General matrix-matrix multiply: C = alpha*op(A)*op(B) + beta*C
   - gemv! - General matrix-vector multiply: y = alpha*op(A)*x + beta*y

   All operations are mutable (indicated by !) and modify the destination
   matrix/vector in place for performance.

   Transpose options:
   - trans-a?, trans-b? for gemm! control whether A or B are transposed
   - trans? for gemv! controls whether A is transposed

   The operations use Apple Accelerate's CBLAS functions via Java FFM API
   for high-performance native execution."
  (:require [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign MemorySegment)
           (mm.ffi MethodHandles)))

;; =============================================================================
;; CBLAS Constants
;; =============================================================================

(def ^:private ^:const CblasColMajor (int 102))
(def ^:private ^:const CblasNoTrans (int 111))
(def ^:private ^:const CblasTrans (int 112))

;; =============================================================================
;; PBLASBase Protocol Definition
;; =============================================================================

(defprotocol PBLASBase
  "Protocol for direct BLAS operations with full parameter control.

   These operations are mutable (in-place) for performance and provide
   access to the underlying BLAS routines with alpha/beta scaling and
   transpose options.

   All matrices must be AccelerateMatrix instances with column-major storage."

  (gemm!
    [c a b alpha beta]
    [c a b alpha beta trans-a? trans-b?]
    "General matrix-matrix multiplication: C = alpha*op(A)*op(B) + beta*C

     Parameters:
       c        - Destination matrix (MxN), modified in place
       a        - First source matrix
       b        - Second source matrix
       alpha    - Scalar multiplier for A*B product
       beta     - Scalar multiplier for original C values
       trans-a? - If true, use A^T instead of A (optional, default false)
       trans-b? - If true, use B^T instead of B (optional, default false)

     Dimension requirements:
       - If trans-a? is false: op(A) has dimensions (M x K)
       - If trans-a? is true:  A has dimensions (K x M), op(A) = A^T has (M x K)
       - If trans-b? is false: op(B) has dimensions (K x N)
       - If trans-b? is true:  B has dimensions (N x K), op(B) = B^T has (K x N)
       - C must have dimensions (M x N)

     Returns: The modified matrix C")

  (gemv!
    [y a x alpha beta]
    [y a x alpha beta trans?]
    "General matrix-vector multiplication: y = alpha*op(A)*x + beta*y

     Parameters:
       y      - Destination vector (column or row), modified in place
       a      - Source matrix (M x N)
       x      - Source vector
       alpha  - Scalar multiplier for A*x product
       beta   - Scalar multiplier for original y values
       trans? - If true, use A^T instead of A (optional, default false)

     Dimension requirements:
       - If trans? is false: A is (M x N), x has length N, y has length M
       - If trans? is true:  A is (M x N), x has length M, y has length N

     Returns: The modified vector y"))

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- vector-length
  "Get the length of a vector (row or column matrix)."
  ^long [^AccelerateMatrix v]
  (* (.-rows v) (.-cols v)))

(defn- ensure-column-major
  "Verify that the matrix uses column-major storage."
  [^AccelerateMatrix m name]
  (when-not (.-column-major? m)
    (throw (IllegalArgumentException.
            (str name " must be column-major for BLAS operations")))))

;; =============================================================================
;; PBLASBase Implementation for AccelerateMatrix
;; =============================================================================

(extend-type AccelerateMatrix
  PBLASBase

  (gemm!
    ;; 5-arity: default to no transpose
    ([c a b alpha beta]
     (gemm! c a b alpha beta false false))

    ;; 7-arity: with transpose options
    ([c a b alpha beta trans-a? trans-b?]
     ;; Validate column-major storage
     (ensure-column-major a "Matrix A")
     (ensure-column-major b "Matrix B")
     (ensure-column-major c "Matrix C")

     (let [trans-a (int (if trans-a? CblasTrans CblasNoTrans))
           trans-b (int (if trans-b? CblasTrans CblasNoTrans))
           ;; Dimensions of op(A) and op(B)
           ;; op(A) is M x K, op(B) is K x N, C is M x N
           m (int (if trans-a?
                    (.-cols a)   ; A^T: cols of A become rows of op(A)
                    (.-rows a))) ; A: rows of A
           n (int (if trans-b?
                    (.-rows b)   ; B^T: rows of B become cols of op(B)
                    (.-cols b))) ; B: cols of B
           k (int (if trans-a?
                    (.-rows a)   ; A^T: rows of A become cols of op(A)
                    (.-cols a))) ; A: cols of A
           alpha (double alpha)
           beta (double beta)
           a-data ^MemorySegment (.-data a)
           b-data ^MemorySegment (.-data b)
           c-data ^MemorySegment (.-data c)
           lda (int (.-stride a))
           ldb (int (.-stride b))
           ldc (int (.-stride c))]

       ;; Validate dimensions
       (when-not (== m (.-rows c))
         (throw (IllegalArgumentException.
                 (str "C rows (" (.-rows c) ") must match op(A) rows (" m ")"))))
       (when-not (== n (.-cols c))
         (throw (IllegalArgumentException.
                 (str "C cols (" (.-cols c) ") must match op(B) cols (" n ")"))))
       (let [k-check (int (if trans-b?
                            (.-cols b)   ; B^T: cols of B become rows of op(B)
                            (.-rows b)))] ; B: rows of B
         (when-not (== k k-check)
           (throw (IllegalArgumentException.
                   (str "Inner dimensions don't match: op(A) cols (" k
                        ") vs op(B) rows (" k-check ")")))))

       ;; Call cblas_dgemm
       (MethodHandles/callDgemm CblasColMajor trans-a trans-b
                                m n k
                                alpha a-data lda
                                b-data ldb
                                beta c-data ldc)
       c)))

  (gemv!
    ;; 5-arity: default to no transpose
    ([y a x alpha beta]
     (gemv! y a x alpha beta false))

    ;; 6-arity: with transpose option
    ([y a x alpha beta trans?]
     ;; Validate column-major storage
     (ensure-column-major a "Matrix A")

     (let [trans (int (if trans? CblasTrans CblasNoTrans))
           ;; Matrix A dimensions
           m (int (.-rows a))
           n (int (.-cols a))
           alpha (double alpha)
           beta (double beta)
           a-data ^MemorySegment (.-data a)
           x-data ^MemorySegment (.-data x)
           y-data ^MemorySegment (.-data y)
           lda (int (.-stride a))
           incx (int 1)
           incy (int 1)
           ;; Expected dimensions
           x-len (vector-length x)
           y-len (vector-length y)
           expected-x-len (if trans? m n)
           expected-y-len (if trans? n m)]

       ;; Validate vector lengths
       (when-not (== x-len expected-x-len)
         (throw (IllegalArgumentException.
                 (str "x length (" x-len ") must be " expected-x-len
                      " (A is " m "x" n ", trans?=" trans? ")"))))
       (when-not (== y-len expected-y-len)
         (throw (IllegalArgumentException.
                 (str "y length (" y-len ") must be " expected-y-len
                      " (A is " m "x" n ", trans?=" trans? ")"))))

       ;; Call cblas_dgemv
       (MethodHandles/callDgemv CblasColMajor trans m n
                                alpha a-data lda
                                x-data incx
                                beta y-data incy)
       y))))
