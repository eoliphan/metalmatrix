(ns metalmatrix.native.lapack-float
  "Clojure wrappers for single-precision (float) LAPACK functions via Apple Accelerate framework.

   Provides high-level Clojure interfaces for LAPACK matrix operations
   using the Java FFM API and cached MethodHandles.

   LAPACK functions use Fortran calling conventions where all parameters
   are passed by reference (as pointers). The wrapper functions handle
   the memory allocation for these pointer parameters automatically.

   These are single-precision (float) versions - use metalmatrix.native.lapack
   for double-precision operations."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- ensure-float-array
  "Coerce input to a float array. Accepts vectors, seqs, or float arrays."
  ^floats [x]
  (if (instance? (Class/forName "[F") x)
    x
    (float-array x)))

;; =============================================================================
;; LU Decomposition
;; =============================================================================

(defn sgetrf!
  "Compute LU factorization with partial pivoting: P*A = L*U (single-precision)

   This is a mutating operation - the matrix A is modified in place to contain
   the L and U factors. L is stored below the diagonal (unit diagonal implied),
   and U is stored on and above the diagonal.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Matrix A as a flat float array in column-major order (modified in place)
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing L and U packed
       :ipiv   - Int array of pivot indices (1-based, Fortran convention)
       :info   - Status: 0=success, <0=invalid arg at position |info|, >0=singular matrix"
  [^long m ^long n a ^long lda]
  (let [arr-a (ensure-float-array a)
        min-mn (min m n)]
    (ffi/with-arena [arena]
      (let [seg-m    (ffi/allocate-int arena m)
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/floats->segment arena arr-a)
            seg-ipiv (ffi/allocate-ints arena min-mn)
            seg-info (ffi/allocate-int arena)]
        (MethodHandles/callSgetrf seg-m seg-n seg-a seg-lda seg-ipiv seg-info)
        (let [result-a    (ffi/segment->float-array seg-a)
              result-ipiv (ffi/segment->int-array seg-ipiv)
              result-info (ffi/segment-get-int seg-info 0)]
          (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
          {:a    arr-a
           :ipiv result-ipiv
           :info result-info})))))

(defn lu-factorize
  "High-level wrapper for LU factorization of a square matrix (single-precision).

   Arguments:
     a - Square matrix as flat float array or sequence in column-major order
     n - Matrix dimension (n x n)

   Returns:
     A map containing:
       :lu       - Float array with L and U packed
       :ipiv     - Pivot indices
       :info     - Status code
       :singular? - True if matrix is singular"
  [a ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        expected-size (* n n)]
    (when (not= (alength arr-a) expected-size)
      (throw (ex-info "Matrix size mismatch"
                      {:expected expected-size
                       :actual   (alength arr-a)
                       :n        n})))
    (let [result (sgetrf! n n arr-a n)]
      {:lu        (:a result)
       :ipiv      (:ipiv result)
       :info      (:info result)
       :singular? (pos? (:info result))})))

;; =============================================================================
;; QR Decomposition
;; =============================================================================

(defn sgeqrf!
  "Compute QR factorization: A = Q*R (single-precision)

   This is a mutating operation - the matrix A is modified in place.
   The upper triangle contains R. The elements below the diagonal,
   together with TAU, represent Q as a product of Householder reflectors.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Matrix A as a flat float array in column-major order (modified in place)
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing R (upper) and Householder vectors (lower)
       :tau    - Float array of scalar factors for Householder reflectors (length min(m,n))
       :info   - Status: 0=success, <0=invalid arg at position |info|"
  [^long m ^long n a ^long lda]
  (let [arr-a (ensure-float-array a)
        min-mn (min m n)]
    (ffi/with-arena [arena]
      (let [seg-m     (ffi/allocate-int arena m)
            seg-n     (ffi/allocate-int arena n)
            seg-lda   (ffi/allocate-int arena lda)
            seg-a     (ffi/floats->segment arena arr-a)
            seg-tau   (ffi/allocate-floats arena min-mn)
            seg-info  (ffi/allocate-int arena)
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query  (ffi/allocate-floats arena 1)]
        ;; Query optimal workspace size
        (MethodHandles/callSgeqrf seg-m seg-n seg-a seg-lda seg-tau
                                  seg-work-query seg-lwork-query seg-info)
        (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
              seg-lwork     (ffi/allocate-int arena optimal-lwork)
              seg-work      (ffi/allocate-floats arena optimal-lwork)]
          ;; Perform the actual QR factorization
          (MethodHandles/callSgeqrf seg-m seg-n seg-a seg-lda seg-tau
                                    seg-work seg-lwork seg-info)
          (let [result-a    (ffi/segment->float-array seg-a)
                result-tau  (ffi/segment->float-array seg-tau)
                result-info (ffi/segment-get-int seg-info 0)]
            (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
            {:a    arr-a
             :tau  result-tau
             :info result-info}))))))

(defn sorgqr!
  "Generate explicit Q matrix from Householder reflectors produced by sgeqrf (single-precision).

   Arguments:
     m     - Number of rows of Q to generate
     n     - Number of columns of Q to generate (n <= m)
     k     - Number of Householder reflectors (k <= n)
     a     - Matrix containing Householder vectors from sgeqrf (modified in place to Q)
     lda   - Leading dimension of A (typically m)
     tau   - Scalar factors from sgeqrf (length k)

   Returns:
     A map containing:
       :q      - The computed Q matrix (same array as input a, modified)
       :info   - Status: 0=success, <0=invalid arg at position |info|"
  [m n k a lda tau]
  (let [m (long m)
        n (long n)
        k (long k)
        lda (long lda)
        arr-a (ensure-float-array a)
        arr-tau (ensure-float-array tau)]
    (ffi/with-arena [arena]
      (let [seg-m     (ffi/allocate-int arena m)
            seg-n     (ffi/allocate-int arena n)
            seg-k     (ffi/allocate-int arena k)
            seg-lda   (ffi/allocate-int arena lda)
            seg-a     (ffi/floats->segment arena arr-a)
            seg-tau   (ffi/floats->segment arena arr-tau)
            seg-info  (ffi/allocate-int arena)
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query  (ffi/allocate-floats arena 1)]
        ;; Query optimal workspace size
        (MethodHandles/callSorgqr seg-m seg-n seg-k seg-a seg-lda seg-tau
                                  seg-work-query seg-lwork-query seg-info)
        (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
              seg-lwork     (ffi/allocate-int arena optimal-lwork)
              seg-work      (ffi/allocate-floats arena optimal-lwork)]
          ;; Generate the Q matrix
          (MethodHandles/callSorgqr seg-m seg-n seg-k seg-a seg-lda seg-tau
                                    seg-work seg-lwork seg-info)
          (let [result-q    (ffi/segment->float-array seg-a)
                result-info (ffi/segment-get-int seg-info 0)]
            (System/arraycopy result-q 0 arr-a 0 (alength arr-a))
            {:q    arr-a
             :info result-info}))))))

(defn- extract-r-float
  "Extract upper triangular R matrix from QR factorization result (single-precision)."
  ^floats [^floats a ^long m ^long n ^long lda]
  (let [min-mn (min m n)
        r-size (* min-mn n)
        r (float-array r-size)]
    (dotimes [j n]
      (dotimes [i min-mn]
        (when (<= i j)
          (aset r (+ i (* j min-mn))
                (aget a (+ i (* j lda)))))))
    r))

(defn qr-factorize
  "High-level wrapper for QR factorization of a matrix (single-precision).

   Computes the QR decomposition A = Q*R where:
   - Q is an m x min(m,n) orthogonal matrix
   - R is a min(m,n) x n upper triangular matrix

   Arguments:
     a - Matrix as flat float array or sequence in column-major order
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :Q      - Orthogonal Q matrix (m x min(m,n), column-major)
       :R      - Upper triangular R matrix (min(m,n) x n, column-major)
       :tau    - Householder scalar factors (for advanced use)
       :info   - Status: 0=success, <0=error"
  [a ^long m ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        min-mn (min m n)
        qr-result (sgeqrf! m n arr-a m)]
    (if (not (zero? (:info qr-result)))
      {:Q nil :R nil :tau (:tau qr-result) :info (:info qr-result)}
      (let [r-matrix (extract-r-float arr-a m n m)
            q-result (sorgqr! m min-mn min-mn arr-a m (:tau qr-result))]
        {:Q   (:q q-result)
         :R   r-matrix
         :tau (:tau qr-result)
         :info (:info q-result)}))))

;; =============================================================================
;; Cholesky Decomposition
;; =============================================================================

(defn spotrf!
  "Compute Cholesky factorization of a symmetric positive definite matrix (single-precision).

   For upper triangular: A = U^T * U
   For lower triangular: A = L * L^T

   Arguments:
     uplo  - 'U' for upper triangular, 'L' for lower triangular
     n     - Order of matrix A (n x n)
     a     - Matrix A as a flat float array in column-major order (modified in place)
     lda   - Leading dimension of A (typically n for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing L or U
       :info   - Status: 0=success, <0=invalid arg, >0=matrix not positive definite"
  [uplo ^long n a ^long lda]
  (let [arr-a (ensure-float-array a)]
    (ffi/with-arena [^Arena arena]
      (let [seg-uplo (.allocate arena 1 1)
            _        (.set seg-uplo ValueLayout/JAVA_BYTE 0 (byte (int uplo)))
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/floats->segment arena arr-a)
            seg-info (ffi/allocate-int arena)]
        (MethodHandles/callSpotrf seg-uplo seg-n seg-a seg-lda seg-info)
        (let [result-a    (ffi/segment->float-array seg-a)
              result-info (ffi/segment-get-int seg-info 0)]
          (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
          {:a    arr-a
           :info result-info})))))

(defn cholesky-factorize
  "High-level wrapper for Cholesky factorization (single-precision).

   Computes the Cholesky decomposition A = L * L^T (lower triangular).

   Arguments:
     a - Square symmetric positive definite matrix as flat float array in column-major order
     n - Matrix dimension (n x n)

   Returns:
     A map containing:
       :L      - Lower triangular Cholesky factor (column-major)
       :info   - Status: 0=success, <0=invalid arg, >0=not positive definite"
  [a ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        result (spotrf! \L n arr-a n)]
    (if (zero? (:info result))
      (let [l-arr (:a result)]
        (dotimes [j n]
          (dotimes [i n]
            (when (< i j)
              (aset ^floats l-arr (+ i (* j n)) (float 0.0)))))
        {:L l-arr :info 0})
      {:L nil :info (:info result)})))

;; =============================================================================
;; SVD Decomposition
;; =============================================================================

(defn sgesdd!
  "Compute SVD decomposition of an M-by-N matrix using divide-and-conquer (single-precision).

   Computes A = U * SIGMA * V^T where:
   - U is M x M (or M x min(M,N) for economy mode)
   - SIGMA is diagonal with min(M,N) singular values
   - V^T is N x N (or min(M,N) x N for economy mode)

   Arguments:
     jobz - Character specifying singular vector computation:
            'A' = all singular vectors (full U and VT)
            'S' = economy mode (first min(M,N) columns of U, rows of VT)
            'O' = overwrite A with vectors
            'N' = no singular vectors (only singular values)
     m    - Number of rows of A
     n    - Number of columns of A
     a    - Matrix A as flat float array in column-major order (destroyed)
     lda  - Leading dimension of A (typically m)

   Returns:
     A map containing:
       :S    - Singular values in decreasing order (min(m,n) floats)
       :U    - Left singular vectors (column-major)
       :VT   - Right singular vectors transposed (column-major)
       :info - Status: 0=success, <0=invalid arg, >0=did not converge"
  [jobz m n a lda]
  (let [m (long m)
        n (long n)
        lda (long lda)
        arr-a (ensure-float-array a)
        min-mn (min m n)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobz (.allocate arena 1 1)
            _ (.set seg-jobz ValueLayout/JAVA_BYTE 0 (byte (int jobz)))
            seg-m (ffi/allocate-int arena m)
            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/floats->segment arena arr-a)

            seg-s (ffi/allocate-floats arena min-mn)

            u-cols (if (= jobz \A) m min-mn)
            seg-u (ffi/allocate-floats arena (* m u-cols))
            seg-ldu (ffi/allocate-int arena m)

            vt-rows (if (= jobz \A) n min-mn)
            seg-vt (ffi/allocate-floats arena (* vt-rows n))
            seg-ldvt (ffi/allocate-int arena vt-rows)

            iwork-size (* 8 min-mn)
            seg-iwork (ffi/allocate-ints arena iwork-size)

            seg-info (ffi/allocate-int arena)

            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-floats arena 1)]

        ;; Workspace query
        (MethodHandles/callSgesdd seg-jobz seg-m seg-n seg-a seg-lda
                                  seg-s seg-u seg-ldu seg-vt seg-ldvt
                                  seg-work-query seg-lwork-query seg-iwork seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:S nil :U nil :VT nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-floats arena lwork)]

              (MethodHandles/callSgesdd seg-jobz seg-m seg-n seg-a seg-lda
                                        seg-s seg-u seg-ldu seg-vt seg-ldvt
                                        seg-work seg-lwork seg-iwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                (if (zero? result-info)
                  {:S (ffi/segment->float-array seg-s)
                   :U (ffi/segment->float-array seg-u)
                   :VT (ffi/segment->float-array seg-vt)
                   :u-rows m
                   :u-cols u-cols
                   :vt-rows vt-rows
                   :vt-cols n
                   :info result-info}
                  {:S nil :U nil :VT nil :info result-info})))))))))

(defn svd
  "High-level wrapper for SVD decomposition (single-precision).

   Computes A = U * diag(S) * V^T where S contains the singular values.

   Arguments:
     a - Matrix as flat float array in column-major order
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :U      - Left singular vectors (m x min(m,n), column-major)
       :S      - Singular values in decreasing order
       :VT     - Right singular vectors transposed (min(m,n) x n, column-major)
       :info   - Status: 0=success

   Uses economy mode ('S') to save memory."
  [a ^long m ^long n]
  (let [arr-a (float-array (ensure-float-array a))]
    (sgesdd! \S m n arr-a m)))

;; =============================================================================
;; Eigenvalue Decomposition
;; =============================================================================

(defn sgeev!
  "Compute eigenvalues and optionally eigenvectors of a general N-by-N matrix (single-precision).

   For a general (non-symmetric) matrix, eigenvalues may be complex.
   Returns real and imaginary parts separately.

   Arguments:
     jobvl - 'V' to compute left eigenvectors, 'N' to skip
     jobvr - 'V' to compute right eigenvectors, 'N' to skip
     n     - Order of matrix A (N x N)
     a     - Matrix A as flat float array in column-major order (destroyed)
     lda   - Leading dimension of A (typically n)

   Returns:
     A map containing:
       :wr   - Real parts of eigenvalues (n floats)
       :wi   - Imaginary parts of eigenvalues (n floats)
       :vl   - Left eigenvectors (n x n, column-major) if jobvl='V', else nil
       :vr   - Right eigenvectors (n x n, column-major) if jobvr='V', else nil
       :info - Status: 0=success, <0=invalid arg, >0=QR algorithm failed"
  [jobvl jobvr n a lda]
  (let [n (long n)
        lda (long lda)
        arr-a (ensure-float-array a)
        compute-vl (= jobvl \V)
        compute-vr (= jobvr \V)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobvl (.allocate arena 1 1)
            _ (.set seg-jobvl ValueLayout/JAVA_BYTE 0 (byte (int jobvl)))
            seg-jobvr (.allocate arena 1 1)
            _ (.set seg-jobvr ValueLayout/JAVA_BYTE 0 (byte (int jobvr)))

            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/floats->segment arena arr-a)

            seg-wr (ffi/allocate-floats arena n)
            seg-wi (ffi/allocate-floats arena n)

            ldvl (if compute-vl n 1)
            ldvr (if compute-vr n 1)
            seg-ldvl (ffi/allocate-int arena ldvl)
            seg-ldvr (ffi/allocate-int arena ldvr)
            seg-vl (ffi/allocate-floats arena (if compute-vl (* n n) 1))
            seg-vr (ffi/allocate-floats arena (if compute-vr (* n n) 1))

            seg-info (ffi/allocate-int arena)

            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-floats arena 1)]

        ;; Query optimal workspace size
        (MethodHandles/callSgeev seg-jobvl seg-jobvr seg-n seg-a seg-lda
                                 seg-wr seg-wi seg-vl seg-ldvl seg-vr seg-ldvr
                                 seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:wr nil :wi nil :vl nil :vr nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-floats arena lwork)
                  seg-a2 (ffi/floats->segment arena arr-a)]

              (MethodHandles/callSgeev seg-jobvl seg-jobvr seg-n seg-a2 seg-lda
                                       seg-wr seg-wi seg-vl seg-ldvl seg-vr seg-ldvr
                                       seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:wr (ffi/segment->float-array seg-wr)
                 :wi (ffi/segment->float-array seg-wi)
                 :vl (when compute-vl (ffi/segment->float-array seg-vl))
                 :vr (when compute-vr (ffi/segment->float-array seg-vr))
                 :info result-info}))))))))

(defn eigenvalue-decomposition
  "High-level wrapper for eigenvalue decomposition (single-precision).

   Computes eigenvalues and right eigenvectors of a general N-by-N matrix.
   For real matrices, eigenvalues may be complex (returned as real+imag pairs).

   Arguments:
     a - Square matrix as flat float array in column-major order
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :eigenvalues-real - Real parts of eigenvalues
       :eigenvalues-imag - Imaginary parts of eigenvalues
       :eigenvectors     - Right eigenvectors (n x n, column-major)
       :info             - Status: 0=success"
  [a ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        result (sgeev! \N \V n arr-a n)]
    {:eigenvalues-real (:wr result)
     :eigenvalues-imag (:wi result)
     :eigenvectors (:vr result)
     :info (:info result)}))

(defn ssyev!
  "Compute eigenvalues and optionally eigenvectors of a symmetric N-by-N matrix (single-precision).

   For symmetric matrices, all eigenvalues are real.
   More efficient than sgeev! for symmetric matrices.

   Arguments:
     jobz - 'V' to compute eigenvectors (stored in A), 'N' for eigenvalues only
     uplo - 'U' if upper triangle of A is stored, 'L' if lower
     n    - Order of matrix A (N x N)
     a    - Symmetric matrix as flat float array in column-major order
     lda  - Leading dimension of A (typically n)

   Returns:
     A map containing:
       :w           - Eigenvalues in ascending order (n floats)
       :eigenvectors - Eigenvectors (n x n, column-major) if jobz='V', else nil
       :info        - Status: 0=success, <0=invalid arg, >0=failed to converge"
  [jobz uplo n a lda]
  (let [n (long n)
        lda (long lda)
        arr-a (ensure-float-array a)
        compute-v (= jobz \V)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobz (.allocate arena 1 1)
            _ (.set seg-jobz ValueLayout/JAVA_BYTE 0 (byte (int jobz)))
            seg-uplo (.allocate arena 1 1)
            _ (.set seg-uplo ValueLayout/JAVA_BYTE 0 (byte (int uplo)))

            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/floats->segment arena arr-a)
            seg-w (ffi/allocate-floats arena n)

            seg-info (ffi/allocate-int arena)

            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-floats arena 1)]

        ;; Query optimal workspace size
        (MethodHandles/callSsyev seg-jobz seg-uplo seg-n seg-a seg-lda
                                 seg-w seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:w nil :eigenvectors nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-floats arena lwork)
                  seg-a2 (ffi/floats->segment arena arr-a)]

              (MethodHandles/callSsyev seg-jobz seg-uplo seg-n seg-a2 seg-lda
                                       seg-w seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:w (ffi/segment->float-array seg-w)
                 :eigenvectors (when compute-v (ffi/segment->float-array seg-a2))
                 :info result-info}))))))))

(defn symmetric-eigenvalue
  "High-level wrapper for symmetric eigenvalue decomposition (single-precision).

   Computes eigenvalues and eigenvectors of a symmetric N-by-N matrix.
   More efficient than general eigenvalue decomposition for symmetric matrices.

   Arguments:
     a - Symmetric matrix as flat float array in column-major order
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :eigenvalues  - Eigenvalues in ascending order (all real)
       :eigenvectors - Eigenvectors (n x n, column-major)
       :info         - Status: 0=success"
  [a ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        result (ssyev! \V \L n arr-a n)]
    {:eigenvalues (:w result)
     :eigenvectors (:eigenvectors result)
     :info (:info result)}))

;; =============================================================================
;; Linear Solvers
;; =============================================================================

(defn sgesv!
  "Solve the linear system A*X = B for X (single-precision).

   Uses LU decomposition with partial pivoting.
   Both A and B are modified in place.

   Arguments:
     n    - Order of matrix A (N x N)
     nrhs - Number of right-hand sides (columns in B)
     a    - Matrix A as flat float array in column-major order (destroyed)
     lda  - Leading dimension of A (typically n)
     b    - Right-hand side matrix B (n x nrhs, column-major, overwritten with X)
     ldb  - Leading dimension of B (typically n)

   Returns:
     A map containing:
       :x    - Solution matrix X (same array as b)
       :ipiv - Pivot indices
       :info - Status: 0=success, <0=invalid arg, >0=singular matrix (U(i,i)=0)"
  [n nrhs a lda b ldb]
  (let [n (long n)
        nrhs (long nrhs)
        lda (long lda)
        ldb (long ldb)
        arr-a (ensure-float-array a)
        arr-b (ensure-float-array b)]
    (ffi/with-arena [^Arena arena]
      (let [seg-n (ffi/allocate-int arena n)
            seg-nrhs (ffi/allocate-int arena nrhs)
            seg-lda (ffi/allocate-int arena lda)
            seg-ldb (ffi/allocate-int arena ldb)
            seg-a (ffi/floats->segment arena arr-a)
            seg-b (ffi/floats->segment arena arr-b)
            seg-ipiv (ffi/allocate-ints arena n)
            seg-info (ffi/allocate-int arena)]

        (MethodHandles/callSgesv seg-n seg-nrhs seg-a seg-lda seg-ipiv
                                 seg-b seg-ldb seg-info)

        (let [result-info (ffi/segment-get-int seg-info 0)]
          {:x (ffi/segment->float-array seg-b)
           :ipiv (ffi/segment->int-array seg-ipiv)
           :info result-info})))))

(defn linear-solve
  "High-level wrapper for solving A*x = b (single-precision).

   Arguments:
     a - Square coefficient matrix (n x n) as flat float array, column-major
     b - Right-hand side vector (n elements)
     n - Matrix dimension

   Returns:
     A map containing:
       :x    - Solution vector
       :info - Status: 0=success, >0=singular matrix"
  [a b ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        arr-b (float-array (ensure-float-array b))]
    (sgesv! n 1 arr-a n arr-b n)))

(defn sgels!
  "Solve overdetermined or underdetermined linear systems (single-precision).

   For M >= N (overdetermined): finds X that minimizes ||B - A*X||_2
   For M < N (underdetermined): finds minimum norm solution

   Arguments:
     trans - 'N' to solve A*X=B, 'T' to solve A^T*X=B
     m     - Number of rows of A
     n     - Number of columns of A
     nrhs  - Number of right-hand sides
     a     - Matrix A (m x n, column-major, destroyed)
     lda   - Leading dimension of A (typically m)
     b     - Right-hand side (max(m,n) x nrhs, column-major)
     ldb   - Leading dimension of B

   Returns:
     A map containing:
       :x    - Solution (first n rows if M>=N, first m rows if M<N)
       :info - Status: 0=success"
  [trans m n nrhs a lda b ldb]
  (let [m (long m)
        n (long n)
        nrhs (long nrhs)
        lda (long lda)
        ldb (long ldb)
        arr-a (ensure-float-array a)
        arr-b (ensure-float-array b)]
    (ffi/with-arena [^Arena arena]
      (let [seg-trans (.allocate arena 1 1)
            _ (.set seg-trans ValueLayout/JAVA_BYTE 0 (byte (int trans)))
            seg-m (ffi/allocate-int arena m)
            seg-n (ffi/allocate-int arena n)
            seg-nrhs (ffi/allocate-int arena nrhs)
            seg-lda (ffi/allocate-int arena lda)
            seg-ldb (ffi/allocate-int arena ldb)
            seg-a (ffi/floats->segment arena arr-a)
            seg-b (ffi/floats->segment arena arr-b)
            seg-info (ffi/allocate-int arena)

            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-floats arena 1)]

        ;; Query optimal workspace
        (MethodHandles/callSgels seg-trans seg-m seg-n seg-nrhs
                                 seg-a seg-lda seg-b seg-ldb
                                 seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:x nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-floats arena lwork)
                  seg-a2 (ffi/floats->segment arena arr-a)
                  seg-b2 (ffi/floats->segment arena arr-b)]

              (MethodHandles/callSgels seg-trans seg-m seg-n seg-nrhs
                                       seg-a2 seg-lda seg-b2 seg-ldb
                                       seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:x (ffi/segment->float-array seg-b2)
                 :info result-info}))))))))

(defn least-squares
  "High-level wrapper for least squares solution (single-precision).

   For overdetermined systems (m > n): minimizes ||b - A*x||_2
   For underdetermined systems (m < n): finds minimum norm solution

   Arguments:
     a - Coefficient matrix (m x n) as flat float array, column-major
     b - Right-hand side vector (m elements)
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :x    - Solution vector (n elements for overdetermined, m for underdetermined)
       :info - Status: 0=success"
  [a b ^long m ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        max-dim (max m n)
        arr-b (float-array max-dim)]
    (let [b-src (ensure-float-array b)]
      (System/arraycopy b-src 0 arr-b 0 (min (alength b-src) max-dim)))
    (let [result (sgels! \N m n 1 arr-a m arr-b max-dim)]
      {:x (if (>= m n)
            (let [full-x (:x result)
                  sol (float-array n)]
              (System/arraycopy full-x 0 sol 0 n)
              sol)
            (:x result))
       :info (:info result)})))

;; =============================================================================
;; Matrix Inverse
;; =============================================================================

(defn sgetri!
  "Compute the inverse of a matrix using LU factorization (single-precision).

   Requires LU factors and pivot indices from sgetrf!.

   Arguments:
     n    - Order of matrix A (N x N)
     lu   - LU factorization from sgetrf (column-major, modified in place to contain inverse)
     lda  - Leading dimension of A
     ipiv - Pivot indices from sgetrf (n ints)

   Returns:
     A map containing:
       :inv  - Inverse matrix (same array as lu)
       :info - Status: 0=success, <0=invalid arg, >0=singular"
  [n lu lda ipiv]
  (let [n (long n)
        lda (long lda)
        arr-lu (ensure-float-array lu)
        arr-ipiv (int-array ipiv)]
    (ffi/with-arena [^Arena arena]
      (let [seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-lu (ffi/floats->segment arena arr-lu)
            seg-ipiv (ffi/ints->segment arena arr-ipiv)
            seg-info (ffi/allocate-int arena)

            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-floats arena 1)]

        ;; Query optimal workspace
        (MethodHandles/callSgetri seg-n seg-lu seg-lda seg-ipiv
                                  seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:inv nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-float seg-work-query 0))
                  lwork (max optimal-lwork n)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-floats arena lwork)
                  seg-lu2 (ffi/floats->segment arena arr-lu)]

              (MethodHandles/callSgetri seg-n seg-lu2 seg-lda seg-ipiv
                                        seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:inv (ffi/segment->float-array seg-lu2)
                 :info result-info}))))))))

(defn matrix-inverse
  "Compute the inverse of a square matrix (single-precision).

   Arguments:
     a - Square matrix as flat float array, column-major
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :inv  - Inverse matrix (n x n, column-major)
       :info - Status: 0=success, >0=singular"
  [a ^long n]
  (let [arr-a (float-array (ensure-float-array a))
        lu-result (lu-factorize arr-a n)]
    (if (pos? (:info lu-result))
      {:inv nil :info (:info lu-result)}
      (sgetri! n (:lu lu-result) n (:ipiv lu-result)))))

;; =============================================================================
;; Matrix Norms
;; =============================================================================

(defn slange!
  "Compute matrix norm using LAPACK slange_ (single-precision).

   Arguments:
     norm-type - Character indicating norm type:
                 'M' or :max  - max(abs(A(i,j)))
                 '1' or :one  - 1-norm (max column sum)
                 'I' or :inf  - Infinity-norm (max row sum)
                 'F' or :fro  - Frobenius norm (sqrt of sum of squares)
     m         - Number of rows
     n         - Number of columns
     a         - Matrix as flat float array (column-major)
     lda       - Leading dimension of A (typically m)

   Returns:
     The computed norm value as a float."
  [norm-type m n a lda]
  (let [m (long m)
        n (long n)
        lda (long lda)
        arr-a (ensure-float-array a)
        norm-char (case norm-type
                    (\M :max "M" "m") \M
                    (\1 :one "1" 1)   \1
                    (\I :inf "I" "i") \I
                    (\F :fro "F" "f" \E "E" "e") \F
                    (throw (ex-info "Invalid norm type"
                                    {:norm-type norm-type
                                     :valid-types [:max :one :inf :fro]})))]
    (ffi/with-arena [arena]
      (let [seg-norm (.allocate arena 1 1)
            _        (.set seg-norm ValueLayout/JAVA_BYTE 0 (byte (int norm-char)))
            seg-m    (ffi/allocate-int arena m)
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/floats->segment arena arr-a)
            seg-work (ffi/allocate-floats arena (max 1 m))]
        (MethodHandles/callSlange seg-norm seg-m seg-n seg-a seg-lda seg-work)))))

(defn matrix-norm
  "Compute the matrix norm (single-precision).

   Arguments:
     a         - Matrix as flat float array (column-major)
     m         - Number of rows
     n         - Number of columns
     norm-type - Type of norm (optional, defaults to Frobenius):
                 :max - Maximum absolute element
                 :one or 1 - 1-norm (max column sum of absolute values)
                 :inf - Infinity-norm (max row sum of absolute values)
                 :fro or 2 - Frobenius norm (sqrt of sum of squares)

   Returns:
     The computed norm value as a float."
  ([a m n]
   (matrix-norm a m n :fro))
  ([a m n norm-type]
   (let [m (long m)
         n (long n)
         arr-a (float-array (ensure-float-array a))
         norm-key (cond
                    (= norm-type 1) :one
                    (= norm-type 2) :fro
                    (= norm-type Float/POSITIVE_INFINITY) :inf
                    :else norm-type)]
     (slange! norm-key m n arr-a m))))
