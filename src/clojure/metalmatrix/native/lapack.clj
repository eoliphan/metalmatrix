(ns metalmatrix.native.lapack
  "Clojure wrappers for LAPACK functions via Apple Accelerate framework.

   Provides high-level Clojure interfaces for LAPACK matrix operations
   using the Java FFM API and cached MethodHandles.

   LAPACK functions use Fortran calling conventions where all parameters
   are passed by reference (as pointers). The wrapper functions handle
   the memory allocation for these pointer parameters automatically."
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- ensure-double-array
  "Coerce input to a double array. Accepts vectors, seqs, or double arrays."
  ^doubles [x]
  (if (instance? (Class/forName "[D") x)
    x
    (double-array x)))

;; =============================================================================
;; LU Decomposition
;; =============================================================================

(defn dgetrf!
  "Compute LU factorization with partial pivoting: P*A = L*U

   This is a mutating operation - the matrix A is modified in place to contain
   the L and U factors. L is stored below the diagonal (unit diagonal implied),
   and U is stored on and above the diagonal.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Matrix A as a flat double array in column-major order (modified in place)
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing L and U packed
       :ipiv   - Int array of pivot indices (1-based, Fortran convention)
       :info   - Status: 0=success, <0=invalid arg at position |info|, >0=singular matrix

   The pivot indices in :ipiv indicate that row i was interchanged with row ipiv[i].
   To apply the permutation, iterate through ipiv from first to last.

   Example:
     (let [a (double-array [1.0 2.0 3.0 4.0]) ; 2x2 matrix [[1 3] [2 4]] col-major
           result (dgetrf! 2 2 a 2)]
       (:info result)) ; => 0 if successful"
  [^long m ^long n a ^long lda]
  (let [arr-a (ensure-double-array a)
        min-mn (min m n)]
    (ffi/with-arena [arena]
      (let [;; Allocate pointer parameters for LAPACK (pass by reference)
            seg-m    (ffi/allocate-int arena m)
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/doubles->segment arena arr-a)
            seg-ipiv (ffi/allocate-ints arena min-mn)
            seg-info (ffi/allocate-int arena)]
        ;; Call LAPACK dgetrf_
        (MethodHandles/callDgetrf seg-m seg-n seg-a seg-lda seg-ipiv seg-info)
        ;; Read results back
        (let [result-a    (ffi/segment->double-array seg-a)
              result-ipiv (ffi/segment->int-array seg-ipiv)
              result-info (ffi/segment-get-int seg-info 0)]
          ;; Copy results back to input array (in-place mutation)
          (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
          {:a    arr-a
           :ipiv result-ipiv
           :info result-info})))))

(defn dgetrf
  "Compute LU factorization with partial pivoting: P*A = L*U

   Non-mutating version - creates a copy of the input matrix.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Matrix A as a flat double array or sequence in column-major order
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :lu     - Double array containing L and U factors packed (new array)
       :ipiv   - Int array of pivot indices (1-based, Fortran convention)
       :info   - Status: 0=success, <0=invalid arg at position |info|, >0=singular matrix

   Example:
     (let [a [1.0 2.0 3.0 4.0] ; 2x2 matrix [[1 3] [2 4]] col-major
           result (dgetrf 2 2 a 2)]
       (when (zero? (:info result))
         (:lu result)))"
  [^long m ^long n a ^long lda]
  (let [arr-a (double-array (ensure-double-array a))
        result (dgetrf! m n arr-a lda)]
    {:lu   (:a result)
     :ipiv (:ipiv result)
     :info (:info result)}))

(defn lu-factorize!
  "High-level wrapper for LU factorization of a square matrix.

   Arguments:
     a - Square matrix as flat double array in column-major order (modified in place)
     n - Matrix dimension (n x n)

   Returns:
     A map containing:
       :a      - The modified array with L and U packed
       :ipiv   - Pivot indices
       :info   - Status code
       :singular? - True if matrix is singular

   Throws an exception if input validation fails."
  [a ^long n]
  (let [arr-a (ensure-double-array a)
        expected-size (* n n)]
    (when (not= (alength arr-a) expected-size)
      (throw (ex-info "Matrix size mismatch"
                      {:expected expected-size
                       :actual   (alength arr-a)
                       :n        n})))
    (let [result (dgetrf! n n arr-a n)]
      (assoc result :singular? (pos? (:info result))))))

(defn lu-factorize
  "High-level wrapper for LU factorization of a square matrix.

   Non-mutating version - creates a copy of the input matrix.

   Arguments:
     a - Square matrix as flat double array or sequence in column-major order
     n - Matrix dimension (n x n)

   Returns:
     A map containing:
       :lu       - New array with L and U packed
       :ipiv     - Pivot indices
       :info     - Status code
       :singular? - True if matrix is singular

   Throws an exception if input validation fails."
  [a ^long n]
  (let [arr-a (double-array (ensure-double-array a))]
    (lu-factorize! arr-a n)))

;; =============================================================================
;; QR Decomposition
;; =============================================================================

(defn dgeqrf!
  "Compute QR factorization: A = Q*R

   This is a mutating operation - the matrix A is modified in place.
   The upper triangle contains R. The elements below the diagonal,
   together with TAU, represent Q as a product of Householder reflectors.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Matrix A as a flat double array in column-major order (modified in place)
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing R (upper) and Householder vectors (lower)
       :tau    - Double array of scalar factors for Householder reflectors (length min(m,n))
       :info   - Status: 0=success, <0=invalid arg at position |info|

   Example:
     (let [a (double-array [1.0 2.0 3.0 4.0 5.0 6.0]) ; 3x2 matrix col-major
           result (dgeqrf! 3 2 a 3)]
       (:info result)) ; => 0 if successful"
  [^long m ^long n a ^long lda]
  (let [arr-a (ensure-double-array a)
        min-mn (min m n)]
    (ffi/with-arena [arena]
      (let [;; Allocate pointer parameters for LAPACK (pass by reference)
            seg-m     (ffi/allocate-int arena m)
            seg-n     (ffi/allocate-int arena n)
            seg-lda   (ffi/allocate-int arena lda)
            seg-a     (ffi/doubles->segment arena arr-a)
            seg-tau   (ffi/allocate-doubles arena min-mn)
            seg-info  (ffi/allocate-int arena)
            ;; Workspace query: call with lwork=-1 to get optimal size
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query  (ffi/allocate-doubles arena 1)]
        ;; Query optimal workspace size
        (MethodHandles/callDgeqrf seg-m seg-n seg-a seg-lda seg-tau
                                  seg-work-query seg-lwork-query seg-info)
        (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
              seg-lwork     (ffi/allocate-int arena optimal-lwork)
              seg-work      (ffi/allocate-doubles arena optimal-lwork)]
          ;; Perform the actual QR factorization
          (MethodHandles/callDgeqrf seg-m seg-n seg-a seg-lda seg-tau
                                    seg-work seg-lwork seg-info)
          ;; Read results back
          (let [result-a    (ffi/segment->double-array seg-a)
                result-tau  (ffi/segment->double-array seg-tau)
                result-info (ffi/segment-get-int seg-info 0)]
            ;; Copy results back to input array (in-place mutation)
            (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
            {:a    arr-a
             :tau  result-tau
             :info result-info}))))))

(defn dorgqr!
  "Generate explicit Q matrix from Householder reflectors produced by dgeqrf.

   This is a mutating operation - the matrix containing Householder vectors
   is replaced with the explicit Q matrix.

   Arguments:
     m     - Number of rows of Q to generate
     n     - Number of columns of Q to generate (n <= m)
     k     - Number of Householder reflectors (k <= n, typically min(m,n) from dgeqrf)
     a     - Matrix containing Householder vectors from dgeqrf (modified in place to Q)
     lda   - Leading dimension of A (typically m)
     tau   - Scalar factors from dgeqrf (length k)

   Returns:
     A map containing:
       :q      - The computed Q matrix (same array as input a, modified)
       :info   - Status: 0=success, <0=invalid arg at position |info|

   Example:
     ;; After calling dgeqrf!
     (let [result (dorgqr! m n (min m n) a lda (:tau qr-result))]
       (:q result)) ; => Orthogonal Q matrix"
  [m n k a lda tau]
  (let [m (long m)
        n (long n)
        k (long k)
        lda (long lda)
        arr-a (ensure-double-array a)
        arr-tau (ensure-double-array tau)]
    (ffi/with-arena [arena]
      (let [;; Allocate pointer parameters for LAPACK (pass by reference)
            seg-m     (ffi/allocate-int arena m)
            seg-n     (ffi/allocate-int arena n)
            seg-k     (ffi/allocate-int arena k)
            seg-lda   (ffi/allocate-int arena lda)
            seg-a     (ffi/doubles->segment arena arr-a)
            seg-tau   (ffi/doubles->segment arena arr-tau)
            seg-info  (ffi/allocate-int arena)
            ;; Workspace query: call with lwork=-1 to get optimal size
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query  (ffi/allocate-doubles arena 1)]
        ;; Query optimal workspace size
        (MethodHandles/callDorgqr seg-m seg-n seg-k seg-a seg-lda seg-tau
                                  seg-work-query seg-lwork-query seg-info)
        (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
              seg-lwork     (ffi/allocate-int arena optimal-lwork)
              seg-work      (ffi/allocate-doubles arena optimal-lwork)]
          ;; Generate the Q matrix
          (MethodHandles/callDorgqr seg-m seg-n seg-k seg-a seg-lda seg-tau
                                    seg-work seg-lwork seg-info)
          ;; Read results back
          (let [result-q    (ffi/segment->double-array seg-a)
                result-info (ffi/segment-get-int seg-info 0)]
            ;; Copy results back to input array (in-place mutation)
            (System/arraycopy result-q 0 arr-a 0 (alength arr-a))
            {:q    arr-a
             :info result-info}))))))

(defn- extract-r
  "Extract upper triangular R matrix from QR factorization result.

   The R matrix is stored in the upper triangle of the factorized A matrix.
   For an m x n matrix, R is min(m,n) x n.

   Arguments:
     a   - Factorized matrix from dgeqrf (column-major)
     m   - Number of rows of original matrix
     n   - Number of columns of original matrix
     lda - Leading dimension

   Returns:
     A new double array containing R in column-major format (size min(m,n) x n)"
  ^doubles [^doubles a ^long m ^long n ^long lda]
  (let [min-mn (min m n)
        r-size (* min-mn n)
        r (double-array r-size)]
    ;; Extract upper triangle: R[i,j] = A[i,j] for i <= j, 0 otherwise
    ;; Column-major: element (i,j) is at index i + j*lda in A, i + j*min-mn in R
    (dotimes [j n]
      (dotimes [i min-mn]
        (when (<= i j)
          (aset r (+ i (* j min-mn))
                (aget a (+ i (* j lda)))))))
    r))

(defn qr-factorize
  "High-level wrapper for QR factorization of a matrix.

   Computes the QR decomposition A = Q*R where:
   - Q is an m x min(m,n) orthogonal matrix
   - R is a min(m,n) x n upper triangular matrix

   Arguments:
     a - Matrix as flat double array or sequence in column-major order
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :Q      - Orthogonal Q matrix (m x min(m,n), column-major)
       :R      - Upper triangular R matrix (min(m,n) x n, column-major)
       :tau    - Householder scalar factors (for advanced use)
       :info   - Status: 0=success, <0=error

   Non-mutating - creates copies of input data.

   Example:
     (let [a [1.0 2.0 3.0 4.0 5.0 6.0] ; 3x2 matrix [[1 4] [2 5] [3 6]] col-major
           {:keys [Q R info]} (qr-factorize a 3 2)]
       (when (zero? info)
         ;; Q is 3x2 orthogonal, R is 2x2 upper triangular
         ;; A = Q * R
         ))"
  [a ^long m ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        min-mn (min m n)
        ;; For Q generation, we need to copy arr-a since dgeqrf! modifies it
        ;; and we need the Householder vectors for dorgqr!
        qr-result (dgeqrf! m n arr-a m)]
    (if (not (zero? (:info qr-result)))
      ;; Error in factorization
      {:Q nil :R nil :tau (:tau qr-result) :info (:info qr-result)}
      ;; Extract R first (before we overwrite arr-a with Q)
      (let [r-matrix (extract-r arr-a m n m)
            ;; Now generate Q - this will overwrite arr-a
            ;; We generate an m x min(m,n) Q matrix
            q-result (dorgqr! m min-mn min-mn arr-a m (:tau qr-result))]
        {:Q   (:q q-result)
         :R   r-matrix
         :tau (:tau qr-result)
         :info (:info q-result)}))))

;; =============================================================================
;; Cholesky Decomposition
;; =============================================================================

(defn dpotrf!
  "Compute Cholesky factorization of a symmetric positive definite matrix.

   For upper triangular: A = U^T * U
   For lower triangular: A = L * L^T

   This is a mutating operation - the matrix A is modified in place to contain
   the Cholesky factor (either L or U depending on uplo).

   Arguments:
     uplo  - 'U' for upper triangular, 'L' for lower triangular
     n     - Order of matrix A (n x n)
     a     - Matrix A as a flat double array in column-major order (modified in place)
     lda   - Leading dimension of A (typically n for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing L or U
       :info   - Status: 0=success, <0=invalid arg at position |info|,
                 >0=matrix not positive definite (leading minor of order info)

   Example:
     (let [a (double-array [4.0 2.0 2.0 5.0]) ; 2x2 SPD matrix [[4 2] [2 5]] col-major
           result (dpotrf! \\L 2 a 2)]
       (:info result)) ; => 0 if successful"
  [uplo ^long n a ^long lda]
  (let [arr-a (ensure-double-array a)]
    (ffi/with-arena [^Arena arena]
      (let [;; Allocate pointer parameters for LAPACK (pass by reference)
            ;; UPLO is a single character passed as a byte
            seg-uplo (.allocate arena 1 1)  ; 1 byte, 1-byte alignment
            _        (.set seg-uplo ValueLayout/JAVA_BYTE 0 (byte (int uplo)))
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/doubles->segment arena arr-a)
            seg-info (ffi/allocate-int arena)]
        ;; Call LAPACK dpotrf_
        (MethodHandles/callDpotrf seg-uplo seg-n seg-a seg-lda seg-info)
        ;; Read results back
        (let [result-a    (ffi/segment->double-array seg-a)
              result-info (ffi/segment-get-int seg-info 0)]
          ;; Copy results back to input array (in-place mutation)
          (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
          {:a    arr-a
           :info result-info})))))

(defn cholesky-factorize
  "High-level wrapper for Cholesky factorization of a symmetric positive definite matrix.

   Computes the Cholesky decomposition A = L * L^T (lower triangular).

   Arguments:
     a - Square symmetric positive definite matrix as flat double array in column-major order
     n - Matrix dimension (n x n)

   Returns:
     A map containing:
       :L      - Lower triangular Cholesky factor (column-major)
       :info   - Status: 0=success, <0=invalid arg, >0=not positive definite

   Non-mutating - creates a copy of input data.

   Example:
     (let [a [4.0 2.0 2.0 5.0] ; SPD matrix [[4 2] [2 5]]
           {:keys [L info]} (cholesky-factorize a 2)]
       (when (zero? info)
         ;; L * L^T = A
         ))"
  [a ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        result (dpotrf! \L n arr-a n)]
    (if (zero? (:info result))
      ;; Extract L - dpotrf stores the factor in the lower triangle
      ;; Zero out the upper triangle for clean output
      (let [l-arr (:a result)]
        (dotimes [j n]
          (dotimes [i n]
            (when (< i j)
              ;; Zero out above diagonal (column-major: idx = i + j*n)
              (aset ^doubles l-arr (+ i (* j n)) 0.0))))
        {:L l-arr :info 0})
      ;; Error case
      {:L nil :info (:info result)})))

;; =============================================================================
;; SVD Decomposition
;; =============================================================================

(defn dgesdd!
  "Compute SVD decomposition of an M-by-N matrix using divide-and-conquer.

   Computes A = U * SIGMA * V^T where:
   - U is M x M (or M x min(M,N) for economy mode)
   - SIGMA is diagonal with min(M,N) singular values
   - V^T is N x N (or min(M,N) x N for economy mode)

   This is a mutating operation - the matrix A is destroyed.

   Arguments:
     jobz - Character specifying singular vector computation:
            'A' = all singular vectors (full U and VT)
            'S' = economy mode (first min(M,N) columns of U, rows of VT)
            'O' = overwrite A with vectors
            'N' = no singular vectors (only singular values)
     m    - Number of rows of A
     n    - Number of columns of A
     a    - Matrix A as flat double array in column-major order (destroyed)
     lda  - Leading dimension of A (typically m)

   Returns:
     A map containing:
       :S    - Singular values in decreasing order (min(m,n) doubles)
       :U    - Left singular vectors (column-major)
       :VT   - Right singular vectors transposed (column-major)
       :info - Status: 0=success, <0=invalid arg, >0=did not converge"
  [jobz m n a lda]
  (let [m (long m)
        n (long n)
        lda (long lda)
        arr-a (ensure-double-array a)
        min-mn (min m n)]
    (ffi/with-arena [^Arena arena]
      (let [;; Allocate parameters
            seg-jobz (.allocate arena 1 1)
            _ (.set seg-jobz ValueLayout/JAVA_BYTE 0 (byte (int jobz)))
            seg-m (ffi/allocate-int arena m)
            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/doubles->segment arena arr-a)

            ;; Output arrays
            seg-s (ffi/allocate-doubles arena min-mn)

            ;; U dimensions: M x M for 'A', M x min(M,N) for 'S'
            u-cols (if (= jobz \A) m min-mn)
            seg-u (ffi/allocate-doubles arena (* m u-cols))
            seg-ldu (ffi/allocate-int arena m)

            ;; VT dimensions: N x N for 'A', min(M,N) x N for 'S'
            vt-rows (if (= jobz \A) n min-mn)
            seg-vt (ffi/allocate-doubles arena (* vt-rows n))
            seg-ldvt (ffi/allocate-int arena vt-rows)

            ;; Integer workspace: 8 * min(M,N)
            iwork-size (* 8 min-mn)
            seg-iwork (ffi/allocate-ints arena iwork-size)

            seg-info (ffi/allocate-int arena)

            ;; First, query optimal workspace size
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-doubles arena 1)]

        ;; Workspace query
        (MethodHandles/callDgesdd seg-jobz seg-m seg-n seg-a seg-lda
                                  seg-s seg-u seg-ldu seg-vt seg-ldvt
                                  seg-work-query seg-lwork-query seg-iwork seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            ;; Query failed
            {:S nil :U nil :VT nil :info query-info}
            ;; Allocate optimal workspace and compute SVD
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-doubles arena lwork)]

              ;; Actual SVD computation
              (MethodHandles/callDgesdd seg-jobz seg-m seg-n seg-a seg-lda
                                        seg-s seg-u seg-ldu seg-vt seg-ldvt
                                        seg-work seg-lwork seg-iwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                (if (zero? result-info)
                  {:S (ffi/segment->double-array seg-s)
                   :U (ffi/segment->double-array seg-u)
                   :VT (ffi/segment->double-array seg-vt)
                   :u-rows m
                   :u-cols u-cols
                   :vt-rows vt-rows
                   :vt-cols n
                   :info result-info}
                  {:S nil :U nil :VT nil :info result-info})))))))))

(defn svd-factorize
  "High-level wrapper for SVD decomposition.

   Computes A = U * diag(S) * V^T where S contains the singular values.

   Arguments:
     a - Matrix as flat double array in column-major order
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :U      - Left singular vectors (m x min(m,n), column-major)
       :S      - Singular values in decreasing order
       :VT     - Right singular vectors transposed (min(m,n) x n, column-major)
       :u-rows, :u-cols, :vt-rows, :vt-cols - Dimensions
       :info   - Status: 0=success

   Uses economy mode ('S') to save memory.

   Example:
     (let [{:keys [U S VT info]} (svd-factorize [1 2 3 4 5 6] 2 3)]
       ;; U is 2x2, S has 2 values, VT is 2x3
       )"
  [a ^long m ^long n]
  (let [arr-a (double-array (ensure-double-array a))]
    (dgesdd! \S m n arr-a m)))

;; =============================================================================
;; Eigenvalue Decomposition
;; =============================================================================

(defn dgeev!
  "Compute eigenvalues and optionally eigenvectors of a general N-by-N matrix.

   For a general (non-symmetric) matrix, eigenvalues may be complex.
   Returns real and imaginary parts separately.

   This is a mutating operation - the matrix A is destroyed.

   Arguments:
     jobvl - 'V' to compute left eigenvectors, 'N' to skip
     jobvr - 'V' to compute right eigenvectors, 'N' to skip
     n     - Order of matrix A (N x N)
     a     - Matrix A as flat double array in column-major order (destroyed)
     lda   - Leading dimension of A (typically n)

   Returns:
     A map containing:
       :wr   - Real parts of eigenvalues (n doubles)
       :wi   - Imaginary parts of eigenvalues (n doubles)
       :vl   - Left eigenvectors (n x n, column-major) if jobvl='V', else nil
       :vr   - Right eigenvectors (n x n, column-major) if jobvr='V', else nil
       :info - Status: 0=success, <0=invalid arg, >0=QR algorithm failed"
  [jobvl jobvr n a lda]
  (let [n (long n)
        lda (long lda)
        arr-a (ensure-double-array a)
        compute-vl (= jobvl \V)
        compute-vr (= jobvr \V)]
    (ffi/with-arena [^Arena arena]
      (let [;; Allocate character parameters
            seg-jobvl (.allocate arena 1 1)
            _ (.set seg-jobvl ValueLayout/JAVA_BYTE 0 (byte (int jobvl)))
            seg-jobvr (.allocate arena 1 1)
            _ (.set seg-jobvr ValueLayout/JAVA_BYTE 0 (byte (int jobvr)))

            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/doubles->segment arena arr-a)

            ;; Eigenvalue arrays
            seg-wr (ffi/allocate-doubles arena n)
            seg-wi (ffi/allocate-doubles arena n)

            ;; Eigenvector arrays (only allocate if needed)
            ldvl (if compute-vl n 1)
            ldvr (if compute-vr n 1)
            seg-ldvl (ffi/allocate-int arena ldvl)
            seg-ldvr (ffi/allocate-int arena ldvr)
            seg-vl (ffi/allocate-doubles arena (if compute-vl (* n n) 1))
            seg-vr (ffi/allocate-doubles arena (if compute-vr (* n n) 1))

            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-doubles arena 1)]

        ;; Query optimal workspace size
        (MethodHandles/callDgeev seg-jobvl seg-jobvr seg-n seg-a seg-lda
                                 seg-wr seg-wi seg-vl seg-ldvl seg-vr seg-ldvr
                                 seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:wr nil :wi nil :vl nil :vr nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-doubles arena lwork)
                  ;; Re-copy input since query may have modified it
                  seg-a2 (ffi/doubles->segment arena arr-a)]

              ;; Actual computation
              (MethodHandles/callDgeev seg-jobvl seg-jobvr seg-n seg-a2 seg-lda
                                       seg-wr seg-wi seg-vl seg-ldvl seg-vr seg-ldvr
                                       seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:wr (ffi/segment->double-array seg-wr)
                 :wi (ffi/segment->double-array seg-wi)
                 :vl (when compute-vl (ffi/segment->double-array seg-vl))
                 :vr (when compute-vr (ffi/segment->double-array seg-vr))
                 :info result-info}))))))))

(defn eigen-factorize
  "High-level wrapper for eigenvalue decomposition.

   Computes eigenvalues and right eigenvectors of a general N-by-N matrix.
   For real matrices, eigenvalues may be complex (returned as real+imag pairs).

   Arguments:
     a - Square matrix as flat double array in column-major order
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :eigenvalues-real - Real parts of eigenvalues
       :eigenvalues-imag - Imaginary parts of eigenvalues
       :eigenvectors     - Right eigenvectors (n x n, column-major)
       :info             - Status: 0=success

   Example:
     (let [{:keys [eigenvalues-real eigenvalues-imag eigenvectors]}
           (eigen-factorize [4 1 2 3] 2)]
       ;; eigenvalues are 5 and 2 (real for this symmetric matrix)
       )"
  [a ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        result (dgeev! \N \V n arr-a n)]
    {:eigenvalues-real (:wr result)
     :eigenvalues-imag (:wi result)
     :eigenvectors (:vr result)
     :info (:info result)}))

(defn dsyev!
  "Compute eigenvalues and optionally eigenvectors of a symmetric N-by-N matrix.

   For symmetric matrices, all eigenvalues are real.
   More efficient than dgeev! for symmetric matrices.

   This is a mutating operation - if jobz='V', A is replaced with eigenvectors.

   Arguments:
     jobz - 'V' to compute eigenvectors (stored in A), 'N' for eigenvalues only
     uplo - 'U' if upper triangle of A is stored, 'L' if lower
     n    - Order of matrix A (N x N)
     a    - Symmetric matrix as flat double array in column-major order
     lda  - Leading dimension of A (typically n)

   Returns:
     A map containing:
       :w           - Eigenvalues in ascending order (n doubles)
       :eigenvectors - Eigenvectors (n x n, column-major) if jobz='V', else nil
       :info        - Status: 0=success, <0=invalid arg, >0=failed to converge"
  [jobz uplo n a lda]
  (let [n (long n)
        lda (long lda)
        arr-a (ensure-double-array a)
        compute-v (= jobz \V)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobz (.allocate arena 1 1)
            _ (.set seg-jobz ValueLayout/JAVA_BYTE 0 (byte (int jobz)))
            seg-uplo (.allocate arena 1 1)
            _ (.set seg-uplo ValueLayout/JAVA_BYTE 0 (byte (int uplo)))

            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/doubles->segment arena arr-a)
            seg-w (ffi/allocate-doubles arena n)

            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-doubles arena 1)]

        ;; Query optimal workspace size
        (MethodHandles/callDsyev seg-jobz seg-uplo seg-n seg-a seg-lda
                                 seg-w seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:w nil :eigenvectors nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-doubles arena lwork)
                  ;; Re-copy input since query may have modified it
                  seg-a2 (ffi/doubles->segment arena arr-a)]

              ;; Actual computation
              (MethodHandles/callDsyev seg-jobz seg-uplo seg-n seg-a2 seg-lda
                                       seg-w seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:w (ffi/segment->double-array seg-w)
                 :eigenvectors (when compute-v (ffi/segment->double-array seg-a2))
                 :info result-info}))))))))

(defn symmetric-eigen-factorize
  "High-level wrapper for symmetric eigenvalue decomposition.

   Computes eigenvalues and eigenvectors of a symmetric N-by-N matrix.
   More efficient than general eigenvalue decomposition for symmetric matrices.

   Arguments:
     a - Symmetric matrix as flat double array in column-major order
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :eigenvalues  - Eigenvalues in ascending order (all real)
       :eigenvectors - Eigenvectors (n x n, column-major)
       :info         - Status: 0=success

   Example:
     (let [{:keys [eigenvalues eigenvectors]}
           (symmetric-eigen-factorize [1 2 2 4] 2)]
       ;; eigenvalues are real for symmetric matrices
       )"
  [a ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        result (dsyev! \V \L n arr-a n)]
    {:eigenvalues (:w result)
     :eigenvectors (:eigenvectors result)
     :info (:info result)}))

;; =============================================================================
;; Linear Solvers
;; =============================================================================

(defn dgesv!
  "Solve the linear system A*X = B for X.

   Uses LU decomposition with partial pivoting.
   Both A and B are modified in place.

   Arguments:
     n    - Order of matrix A (N x N)
     nrhs - Number of right-hand sides (columns in B)
     a    - Matrix A as flat double array in column-major order (destroyed)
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
        arr-a (ensure-double-array a)
        arr-b (ensure-double-array b)]
    (ffi/with-arena [^Arena arena]
      (let [seg-n (ffi/allocate-int arena n)
            seg-nrhs (ffi/allocate-int arena nrhs)
            seg-lda (ffi/allocate-int arena lda)
            seg-ldb (ffi/allocate-int arena ldb)
            seg-a (ffi/doubles->segment arena arr-a)
            seg-b (ffi/doubles->segment arena arr-b)
            seg-ipiv (ffi/allocate-ints arena n)
            seg-info (ffi/allocate-int arena)]

        (MethodHandles/callDgesv seg-n seg-nrhs seg-a seg-lda seg-ipiv
                                 seg-b seg-ldb seg-info)

        (let [result-info (ffi/segment-get-int seg-info 0)]
          {:x (ffi/segment->double-array seg-b)
           :ipiv (ffi/segment->int-array seg-ipiv)
           :info result-info})))))

(defn linear-solve
  "High-level wrapper for solving A*x = b.

   Arguments:
     a - Square coefficient matrix (n x n) as flat double array, column-major
     b - Right-hand side vector (n elements)
     n - Matrix dimension

   Returns:
     A map containing:
       :x    - Solution vector
       :info - Status: 0=success, >0=singular matrix

   Example:
     (let [{:keys [x info]} (linear-solve [3 1 1 2] [9 8] 2)]
       ;; Solves [[3 1] [1 2]] * x = [9 8]
       ;; x should be [2 3]
       )"
  [a b ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        arr-b (double-array (ensure-double-array b))]
    (dgesv! n 1 arr-a n arr-b n)))

(defn dgels!
  "Solve overdetermined or underdetermined linear systems.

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
        arr-a (ensure-double-array a)
        arr-b (ensure-double-array b)]
    (ffi/with-arena [^Arena arena]
      (let [seg-trans (.allocate arena 1 1)
            _ (.set seg-trans ValueLayout/JAVA_BYTE 0 (byte (int trans)))
            seg-m (ffi/allocate-int arena m)
            seg-n (ffi/allocate-int arena n)
            seg-nrhs (ffi/allocate-int arena nrhs)
            seg-lda (ffi/allocate-int arena lda)
            seg-ldb (ffi/allocate-int arena ldb)
            seg-a (ffi/doubles->segment arena arr-a)
            seg-b (ffi/doubles->segment arena arr-b)
            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-doubles arena 1)]

        ;; Query optimal workspace
        (MethodHandles/callDgels seg-trans seg-m seg-n seg-nrhs
                                 seg-a seg-lda seg-b seg-ldb
                                 seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:x nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-doubles arena lwork)
                  ;; Re-copy inputs
                  seg-a2 (ffi/doubles->segment arena arr-a)
                  seg-b2 (ffi/doubles->segment arena arr-b)]

              (MethodHandles/callDgels seg-trans seg-m seg-n seg-nrhs
                                       seg-a2 seg-lda seg-b2 seg-ldb
                                       seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:x (ffi/segment->double-array seg-b2)
                 :info result-info}))))))))

(defn least-squares-solve
  "High-level wrapper for least squares solution.

   For overdetermined systems (m > n): minimizes ||b - A*x||_2
   For underdetermined systems (m < n): finds minimum norm solution

   Arguments:
     a - Coefficient matrix (m x n) as flat double array, column-major
     b - Right-hand side vector (m elements)
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :x    - Solution vector (n elements for overdetermined, m for underdetermined)
       :info - Status: 0=success

   Example:
     ;; Overdetermined: 3 equations, 2 unknowns
     (let [{:keys [x info]} (least-squares-solve [1 1 1 1 2 3] [1 2 2] 3 2)]
       ;; Finds best fit for [[1 1] [1 2] [1 3]] * x ≈ [1 2 2]
       )"
  [a b ^long m ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        ;; B must have max(m,n) rows
        max-dim (max m n)
        arr-b (double-array max-dim)]
    ;; Copy b into arr-b
    (let [b-src (ensure-double-array b)]
      (System/arraycopy b-src 0 arr-b 0 (min (alength b-src) max-dim)))
    (let [result (dgels! \N m n 1 arr-a m arr-b max-dim)]
      ;; Extract solution: first n elements for overdetermined
      {:x (if (>= m n)
            (let [full-x (:x result)
                  sol (double-array n)]
              (System/arraycopy full-x 0 sol 0 n)
              sol)
            (:x result))
       :info (:info result)})))

;; =============================================================================
;; Matrix Inverse and Determinant
;; =============================================================================

(defn dgetri!
  "Compute the inverse of a matrix using LU factorization.

   Requires LU factors and pivot indices from dgetrf!.

   Arguments:
     n    - Order of matrix A (N x N)
     lu   - LU factorization from dgetrf (column-major, modified in place to contain inverse)
     lda  - Leading dimension of A
     ipiv - Pivot indices from dgetrf (n ints)

   Returns:
     A map containing:
       :inv  - Inverse matrix (same array as lu)
       :info - Status: 0=success, <0=invalid arg, >0=singular"
  [n lu lda ipiv]
  (let [n (long n)
        lda (long lda)
        arr-lu (ensure-double-array lu)
        arr-ipiv (int-array ipiv)]
    (ffi/with-arena [^Arena arena]
      (let [seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-lu (ffi/doubles->segment arena arr-lu)
            seg-ipiv (ffi/ints->segment arena arr-ipiv)
            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-doubles arena 1)]

        ;; Query optimal workspace
        (MethodHandles/callDgetri seg-n seg-lu seg-lda seg-ipiv
                                  seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:inv nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork n)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-doubles arena lwork)
                  ;; Re-copy LU since query may have modified it
                  seg-lu2 (ffi/doubles->segment arena arr-lu)]

              (MethodHandles/callDgetri seg-n seg-lu2 seg-lda seg-ipiv
                                        seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:inv (ffi/segment->double-array seg-lu2)
                 :info result-info}))))))))

(defn matrix-inverse
  "Compute the inverse of a square matrix.

   Arguments:
     a - Square matrix as flat double array, column-major
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :inv  - Inverse matrix (n x n, column-major)
       :info - Status: 0=success, >0=singular

   Example:
     (let [{:keys [inv info]} (matrix-inverse [4 2 7 6] 2)]
       ;; inv of [[4 7] [2 6]] = [[0.6 -0.7] [-0.2 0.4]]
       )"
  [a ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        lu-result (lu-factorize arr-a n)]
    (if (pos? (:info lu-result))
      ;; Singular matrix
      {:inv nil :info (:info lu-result)}
      (dgetri! n (:a lu-result) n (:ipiv lu-result)))))

(defn determinant
  "Compute the determinant of a square matrix using LU decomposition.

   For a matrix with LU decomposition P*A = L*U, the determinant is:
   det(A) = det(P) * det(L) * det(U) = det(P) * product of U diagonal elements

   Arguments:
     a - Square matrix as flat double array, column-major
     n - Matrix dimension (N x N)

   Returns:
     The determinant as a double.
     Returns 0.0 for singular matrices.

   Example:
     (determinant [1 3 2 4] 2) ; => -2.0 for [[1 2] [3 4]]
     "
  ^double [a ^long n]
  (let [arr-a (double-array (ensure-double-array a))
        lu-result (lu-factorize arr-a n)]
    (if (pos? (:info lu-result))
      ;; Singular matrix
      0.0
      ;; Compute determinant from LU factors
      (let [lu (:a lu-result)
            ipiv (:ipiv lu-result)]
        ;; Product of diagonal elements of U
        (loop [i 0
               det 1.0
               sign 1]
          (if (< i n)
            (let [;; Diagonal element U(i,i) is at index i + i*n (column-major)
                  u-ii (aget ^doubles lu (+ i (* i n)))
                  ;; Check if row i was swapped (ipiv is 1-indexed)
                  new-sign (if (not= (aget ^ints ipiv i) (inc i))
                             (- sign)
                             sign)]
              (recur (inc i) (* det u-ii) new-sign))
            (* sign det)))))))

;; =============================================================================
;; Matrix Norms
;; =============================================================================

(defn dlange!
  "Compute matrix norm using LAPACK dlange_.

   Arguments:
     norm-type - Character indicating norm type:
                 'M' or :max  - max(abs(A(i,j)))
                 '1' or :one  - 1-norm (max column sum)
                 'I' or :inf  - Infinity-norm (max row sum)
                 'F' or :fro  - Frobenius norm (sqrt of sum of squares)
     m         - Number of rows
     n         - Number of columns
     a         - Matrix as flat double array (column-major)
     lda       - Leading dimension of A (typically m)

   Returns:
     The computed norm value as a double."
  [norm-type m n a lda]
  (let [m (long m)
        n (long n)
        lda (long lda)
        arr-a (ensure-double-array a)
        norm-char (case norm-type
                    (\M :max "M" "m") \M
                    (\1 :one "1" 1)   \1
                    (\I :inf "I" "i") \I
                    (\F :fro "F" "f" \E "E" "e") \F
                    (throw (ex-info "Invalid norm type"
                                    {:norm-type norm-type
                                     :valid-types [:max :one :inf :fro]})))]
    (ffi/with-arena [arena]
      (let [;; Allocate all LAPACK parameters
            seg-norm (.allocate arena 1 1)  ; 1 byte, 1-byte alignment
            _        (.set seg-norm ValueLayout/JAVA_BYTE 0 (byte (int norm-char)))
            seg-m    (ffi/allocate-int arena m)
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/doubles->segment arena arr-a)
            ;; Work array needed for infinity norm (size m), allocate always for safety
            seg-work (ffi/allocate-doubles arena (max 1 m))]
        (MethodHandles/callDlange seg-norm seg-m seg-n seg-a seg-lda seg-work)))))

(defn matrix-norm
  "Compute the matrix norm.

   Arguments:
     a         - Matrix as flat double array (column-major)
     m         - Number of rows
     n         - Number of columns
     norm-type - Type of norm (optional, defaults to Frobenius):
                 :max - Maximum absolute element
                 :one or 1 - 1-norm (max column sum of absolute values)
                 :inf - Infinity-norm (max row sum of absolute values)
                 :fro or 2 - Frobenius norm (sqrt of sum of squares)

   Returns:
     The computed norm value as a double.

   Example:
     (matrix-norm [1 3 2 4] 2 2 :fro) ; => ~5.477 for [[1 2] [3 4]]
     (matrix-norm [1 3 2 4] 2 2 :one) ; => 6.0
     (matrix-norm [1 3 2 4] 2 2 :inf) ; => 7.0"
  (^double [a m n]
   (matrix-norm a m n :fro))
  (^double [a m n norm-type]
   (let [m (long m)
         n (long n)
         arr-a (double-array (ensure-double-array a))
         norm-key (cond
                    (= norm-type 1) :one
                    (= norm-type 2) :fro
                    (= norm-type Double/POSITIVE_INFINITY) :inf
                    :else norm-type)]
     (dlange! norm-key m n arr-a m))))

;; =============================================================================
;; Matrix Rank
;; =============================================================================

(defn matrix-rank
  "Compute the numerical rank of a matrix using SVD.

   The rank is determined by counting the number of singular values
   that are above a tolerance threshold.

   Arguments:
     a         - Matrix as flat double array (column-major)
     m         - Number of rows
     n         - Number of columns
     tolerance - Optional tolerance for considering a singular value as zero.
                 Defaults to max(m,n) * eps * max(singular-values),
                 where eps is machine epsilon (~2.2e-16).

   Returns:
     The numerical rank as a long.

   Example:
     ;; [[1 2 3] [4 5 6] [7 8 9]] is rank-deficient (rank 2)
     ;; Column-major: [1 4 7 2 5 8 3 6 9]
     (matrix-rank [1 4 7 2 5 8 3 6 9] 3 3) ; => 2"
  ([a m n]
   (matrix-rank a m n nil))
  ([a m n tolerance]
   (let [m (long m)
         n (long n)
         arr-a (double-array (ensure-double-array a))
         svd-result (svd-factorize arr-a m n)
         singular-values (:S svd-result)
         k (min m n)]
     (if (zero? k)
       0
       (let [s-max (aget ^doubles singular-values 0)  ; SVD returns sorted descending
             ;; Default tolerance: max(m,n) * eps * max(s)
             eps 2.220446049250313e-16  ; machine epsilon for double
             tol (if tolerance
                   (double tolerance)
                   (* (max m n) eps s-max))]
         ;; Count singular values above tolerance
         (loop [i 0
                rank 0]
           (if (< i k)
             (let [s-i (aget ^doubles singular-values i)]
               (if (> s-i tol)
                 (recur (inc i) (inc rank))
                 rank))
             rank)))))))
