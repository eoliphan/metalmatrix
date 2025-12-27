(ns metalmatrix.native.lapack-complex
  "Clojure wrappers for complex (z-prefix) LAPACK functions via Apple Accelerate framework.

   Provides high-level Clojure interfaces for complex matrix operations
   using the Java FFM API and cached MethodHandles.

   LAPACK functions use Fortran calling conventions where all parameters
   are passed by reference (as pointers). The wrapper functions handle
   the memory allocation for these pointer parameters automatically.

   Complex numbers are stored as interleaved doubles: [real0, imag0, real1, imag1, ...]"
  (:require [metalmatrix.native.ffi :as ffi])
  (:import (java.lang.foreign Arena MemorySegment ValueLayout)
           (mm.ffi MethodHandles)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Internal Helpers
;; =============================================================================

(defn- ensure-complex-double-array
  "Coerce input to a double array suitable for complex numbers (interleaved).
   Accepts:
   - Double arrays (assumed to be interleaved real/imag)
   - Sequences of [real imag] pairs
   - Sequences of {:real r :imag i} maps"
  ^doubles [x]
  (cond
    (instance? (Class/forName "[D") x)
    x

    (and (sequential? x) (seq x))
    (let [first-elem (first x)]
      (if (or (vector? first-elem) (map? first-elem))
        ;; Sequence of complex numbers
        (let [arr (double-array (* 2 (count x)))]
          (doseq [[i c] (map-indexed vector x)]
            (let [[real imag] (if (map? c)
                                [(:real c) (:imag c)]
                                c)]
              (aset arr (* 2 i) (double real))
              (aset arr (inc (* 2 i)) (double imag))))
          arr)
        ;; Assume it's already interleaved doubles
        (double-array x)))

    :else
    (double-array x)))

(defn- interleaved->complex-pairs
  "Convert interleaved double array to vector of [real imag] pairs."
  [^doubles arr]
  (let [n (quot (alength arr) 2)]
    (mapv (fn [i]
            [(aget arr (* 2 i))
             (aget arr (inc (* 2 i)))])
          (range n))))

;; =============================================================================
;; LU Decomposition
;; =============================================================================

(defn zgetrf!
  "Compute LU factorization with partial pivoting: P*A = L*U (complex)

   This is a mutating operation - the matrix A is modified in place to contain
   the L and U factors. L is stored below the diagonal (unit diagonal implied),
   and U is stored on and above the diagonal.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Complex matrix A as interleaved doubles (modified in place)
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing L and U packed
       :ipiv   - Int array of pivot indices (1-based, Fortran convention)
       :info   - Status: 0=success, <0=invalid arg, >0=singular matrix"
  [^long m ^long n a ^long lda]
  (let [arr-a (ensure-complex-double-array a)
        min-mn (min m n)]
    (ffi/with-arena [arena]
      (let [seg-m    (ffi/allocate-int arena m)
            seg-n    (ffi/allocate-int arena n)
            seg-lda  (ffi/allocate-int arena lda)
            seg-a    (ffi/doubles->segment arena arr-a)
            seg-ipiv (ffi/allocate-ints arena min-mn)
            seg-info (ffi/allocate-int arena)]
        (MethodHandles/callZgetrf seg-m seg-n seg-a seg-lda seg-ipiv seg-info)
        (let [result-a    (ffi/segment->double-array seg-a)
              result-ipiv (ffi/segment->int-array seg-ipiv)
              result-info (ffi/segment-get-int seg-info 0)]
          (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
          {:a    arr-a
           :ipiv result-ipiv
           :info result-info})))))

(defn lu-factorize
  "High-level wrapper for complex LU factorization of a square matrix.

   Arguments:
     a - Complex square matrix as interleaved doubles or [[real imag] ...] pairs
     n - Matrix dimension (n x n)

   Returns:
     A map containing:
       :lu       - Double array with L and U packed (interleaved complex)
       :ipiv     - Pivot indices
       :info     - Status code
       :singular? - True if matrix is singular"
  [a ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        expected-size (* 2 n n)]
    (when (not= (alength arr-a) expected-size)
      (throw (ex-info "Complex matrix size mismatch"
                      {:expected expected-size
                       :actual   (alength arr-a)
                       :n        n})))
    (let [result (zgetrf! n n arr-a n)]
      {:lu        (:a result)
       :ipiv      (:ipiv result)
       :info      (:info result)
       :singular? (pos? (:info result))})))

;; =============================================================================
;; QR Decomposition
;; =============================================================================

(defn zgeqrf!
  "Compute QR factorization: A = Q*R (complex)

   This is a mutating operation - the matrix A is modified in place.
   The upper triangle contains R. The elements below the diagonal,
   together with TAU, represent Q as a product of Householder reflectors.

   Arguments:
     m     - Number of rows of matrix A
     n     - Number of columns of matrix A
     a     - Complex matrix A as interleaved doubles (modified in place)
     lda   - Leading dimension of A (typically m for column-major)

   Returns:
     A map containing:
       :a      - The modified input array containing R (upper) and Householder vectors (lower)
       :tau    - Complex tau values (interleaved doubles)
       :info   - Status: 0=success, <0=invalid arg"
  [^long m ^long n a ^long lda]
  (let [arr-a (ensure-complex-double-array a)
        min-mn (min m n)]
    (ffi/with-arena [arena]
      (let [seg-m     (ffi/allocate-int arena m)
            seg-n     (ffi/allocate-int arena n)
            seg-lda   (ffi/allocate-int arena lda)
            seg-a     (ffi/doubles->segment arena arr-a)
            seg-tau   (ffi/allocate-complex-doubles arena min-mn)
            seg-info  (ffi/allocate-int arena)
            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query  (ffi/allocate-complex-doubles arena 1)]
        ;; Query optimal workspace size
        (MethodHandles/callZgeqrf seg-m seg-n seg-a seg-lda seg-tau
                                  seg-work-query seg-lwork-query seg-info)
        (let [;; For complex, optimal work size is in work[0].real
              optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
              seg-lwork     (ffi/allocate-int arena optimal-lwork)
              seg-work      (ffi/allocate-complex-doubles arena optimal-lwork)]
          ;; Perform the actual QR factorization
          (MethodHandles/callZgeqrf seg-m seg-n seg-a seg-lda seg-tau
                                    seg-work seg-lwork seg-info)
          (let [result-a    (ffi/segment->double-array seg-a)
                result-tau  (ffi/segment->double-array seg-tau)
                result-info (ffi/segment-get-int seg-info 0)]
            (System/arraycopy result-a 0 arr-a 0 (alength arr-a))
            {:a    arr-a
             :tau  result-tau
             :info result-info}))))))

(defn zungqr!
  "Generate explicit Q matrix from Householder reflectors produced by zgeqrf (complex).

   Note: For complex matrices, use zungqr (not zorgqr).

   Arguments:
     m     - Number of rows of Q to generate
     n     - Number of columns of Q to generate (n <= m)
     k     - Number of Householder reflectors (k <= n)
     a     - Matrix containing Householder vectors from zgeqrf (modified in place to Q)
     lda   - Leading dimension of A (typically m)
     tau   - Scalar factors from zgeqrf (complex interleaved)

   Returns:
     A map containing:
       :q      - The computed Q matrix (same array as input a, modified)
       :info   - Status: 0=success, <0=invalid arg"
  [m n k a lda tau]
  (let [m (long m)
        n (long n)
        k (long k)
        lda (long lda)
        arr-a (ensure-complex-double-array a)
        arr-tau (ensure-complex-double-array tau)]
    (ffi/with-arena [arena]
      (let [seg-m     (ffi/allocate-int arena m)
            seg-n     (ffi/allocate-int arena n)
            seg-k     (ffi/allocate-int arena k)
            seg-lda   (ffi/allocate-int arena lda)
            seg-a     (ffi/doubles->segment arena arr-a)
            seg-tau   (ffi/doubles->segment arena arr-tau)
            seg-info  (ffi/allocate-int arena)
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query  (ffi/allocate-complex-doubles arena 1)]
        ;; Query optimal workspace size
        (MethodHandles/callZungqr seg-m seg-n seg-k seg-a seg-lda seg-tau
                                  seg-work-query seg-lwork-query seg-info)
        (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
              seg-lwork     (ffi/allocate-int arena optimal-lwork)
              seg-work      (ffi/allocate-complex-doubles arena optimal-lwork)]
          (MethodHandles/callZungqr seg-m seg-n seg-k seg-a seg-lda seg-tau
                                    seg-work seg-lwork seg-info)
          (let [result-q    (ffi/segment->double-array seg-a)
                result-info (ffi/segment-get-int seg-info 0)]
            (System/arraycopy result-q 0 arr-a 0 (alength arr-a))
            {:q    arr-a
             :info result-info}))))))

(defn- extract-r-complex
  "Extract upper triangular R matrix from complex QR factorization result."
  ^doubles [^doubles a ^long m ^long n ^long lda]
  (let [min-mn (min m n)
        r-size (* 2 min-mn n)  ; Complex: 2 doubles per element
        r (double-array r-size)]
    ;; Extract upper triangle: R[i,j] = A[i,j] for i <= j, 0 otherwise
    ;; Column-major with complex: element (i,j) at index 2*(i + j*lda)
    (dotimes [j n]
      (dotimes [i min-mn]
        (when (<= i j)
          (let [src-idx (* 2 (+ i (* j lda)))
                dst-idx (* 2 (+ i (* j min-mn)))]
            (aset r dst-idx (aget a src-idx))
            (aset r (inc dst-idx) (aget a (inc src-idx)))))))
    r))

(defn qr-factorize
  "High-level wrapper for complex QR factorization of a matrix.

   Computes the QR decomposition A = Q*R where:
   - Q is an m x min(m,n) unitary matrix
   - R is a min(m,n) x n upper triangular matrix

   Arguments:
     a - Complex matrix as interleaved doubles or [[real imag] ...] pairs
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :Q      - Unitary Q matrix (m x min(m,n), column-major, interleaved)
       :R      - Upper triangular R matrix (min(m,n) x n, column-major, interleaved)
       :tau    - Householder scalar factors (for advanced use)
       :info   - Status: 0=success, <0=error"
  [a ^long m ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        min-mn (min m n)
        qr-result (zgeqrf! m n arr-a m)]
    (if (not (zero? (:info qr-result)))
      {:Q nil :R nil :tau (:tau qr-result) :info (:info qr-result)}
      (let [r-matrix (extract-r-complex arr-a m n m)
            q-result (zungqr! m min-mn min-mn arr-a m (:tau qr-result))]
        {:Q   (:q q-result)
         :R   r-matrix
         :tau (:tau qr-result)
         :info (:info q-result)}))))

;; =============================================================================
;; SVD Decomposition
;; =============================================================================

(defn zgesdd!
  "Compute SVD decomposition of a complex M-by-N matrix using divide-and-conquer.

   Computes A = U * SIGMA * V^H where:
   - U is M x M (or M x min(M,N) for economy mode) unitary complex matrix
   - SIGMA is diagonal with min(M,N) real singular values
   - V^H is N x N (or min(M,N) x N for economy mode) unitary complex matrix

   Arguments:
     jobz - Character specifying singular vector computation:
            'A' = all singular vectors (full U and VT)
            'S' = economy mode (first min(M,N) columns of U, rows of VT)
            'N' = no singular vectors (only singular values)
     m    - Number of rows of A
     n    - Number of columns of A
     a    - Complex matrix A as interleaved doubles (destroyed)
     lda  - Leading dimension of A (typically m)

   Returns:
     A map containing:
       :S    - Singular values in decreasing order (real doubles, min(m,n) values)
       :U    - Left singular vectors (complex interleaved, column-major)
       :VT   - Right singular vectors V^H (complex interleaved, column-major)
       :info - Status: 0=success, <0=invalid arg, >0=did not converge"
  [jobz m n a lda]
  (let [m (long m)
        n (long n)
        lda (long lda)
        arr-a (ensure-complex-double-array a)
        min-mn (min m n)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobz (.allocate arena 1 1)
            _ (.set seg-jobz ValueLayout/JAVA_BYTE 0 (byte (int jobz)))
            seg-m (ffi/allocate-int arena m)
            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/doubles->segment arena arr-a)

            ;; Singular values are real (not complex)
            seg-s (ffi/allocate-doubles arena min-mn)

            ;; U dimensions: M x M for 'A', M x min(M,N) for 'S'
            u-cols (if (= jobz \A) m min-mn)
            seg-u (ffi/allocate-complex-doubles arena (* m u-cols))
            seg-ldu (ffi/allocate-int arena m)

            ;; VT dimensions: N x N for 'A', min(M,N) x N for 'S'
            vt-rows (if (= jobz \A) n min-mn)
            seg-vt (ffi/allocate-complex-doubles arena (* vt-rows n))
            seg-ldvt (ffi/allocate-int arena vt-rows)

            ;; Integer workspace: 8 * min(M,N)
            iwork-size (* 8 min-mn)
            seg-iwork (ffi/allocate-ints arena iwork-size)

            ;; Real workspace for zgesdd: depends on JOBZ
            ;; For JOBZ='S': 5*min(m,n)^2 + 5*min(m,n)
            rwork-size (max 1 (+ (* 5 min-mn min-mn) (* 5 min-mn)))
            seg-rwork (ffi/allocate-doubles arena rwork-size)

            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-complex-doubles arena 1)]

        ;; Workspace query
        (MethodHandles/callZgesdd seg-jobz seg-m seg-n seg-a seg-lda
                                  seg-s seg-u seg-ldu seg-vt seg-ldvt
                                  seg-work-query seg-lwork-query seg-rwork seg-iwork seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:S nil :U nil :VT nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-complex-doubles arena lwork)]

              ;; Actual SVD computation
              (MethodHandles/callZgesdd seg-jobz seg-m seg-n seg-a seg-lda
                                        seg-s seg-u seg-ldu seg-vt seg-ldvt
                                        seg-work seg-lwork seg-rwork seg-iwork seg-info)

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

(defn svd
  "High-level wrapper for complex SVD decomposition.

   Computes A = U * diag(S) * V^H where S contains the singular values.

   Arguments:
     a - Complex matrix as interleaved doubles
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :U      - Left singular vectors (m x min(m,n), column-major, complex interleaved)
       :S      - Singular values in decreasing order (real doubles)
       :VT     - V^H (conjugate transpose of right singular vectors) (min(m,n) x n)
       :info   - Status: 0=success

   Uses economy mode ('S') to save memory."
  [a ^long m ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))]
    (zgesdd! \S m n arr-a m)))

;; =============================================================================
;; Eigenvalue Decomposition
;; =============================================================================

(defn zgeev!
  "Compute eigenvalues and optionally eigenvectors of a general complex N-by-N matrix.

   For complex matrices, eigenvalues are returned as a complex array directly
   (not split into real/imaginary parts like for real matrices).

   Arguments:
     jobvl - 'V' to compute left eigenvectors, 'N' to skip
     jobvr - 'V' to compute right eigenvectors, 'N' to skip
     n     - Order of matrix A (N x N)
     a     - Complex matrix A as interleaved doubles (destroyed)
     lda   - Leading dimension of A (typically n)

   Returns:
     A map containing:
       :w    - Complex eigenvalues (interleaved doubles)
       :vl   - Left eigenvectors (complex, n x n) if jobvl='V', else nil
       :vr   - Right eigenvectors (complex, n x n) if jobvr='V', else nil
       :info - Status: 0=success, <0=invalid arg, >0=QR algorithm failed"
  [jobvl jobvr n a lda]
  (let [n (long n)
        lda (long lda)
        arr-a (ensure-complex-double-array a)
        compute-vl (= jobvl \V)
        compute-vr (= jobvr \V)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobvl (.allocate arena 1 1)
            _ (.set seg-jobvl ValueLayout/JAVA_BYTE 0 (byte (int jobvl)))
            seg-jobvr (.allocate arena 1 1)
            _ (.set seg-jobvr ValueLayout/JAVA_BYTE 0 (byte (int jobvr)))

            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/doubles->segment arena arr-a)

            ;; Eigenvalues array (complex)
            seg-w (ffi/allocate-complex-doubles arena n)

            ;; Eigenvector arrays (complex)
            ldvl (if compute-vl n 1)
            ldvr (if compute-vr n 1)
            seg-ldvl (ffi/allocate-int arena ldvl)
            seg-ldvr (ffi/allocate-int arena ldvr)
            seg-vl (ffi/allocate-complex-doubles arena (if compute-vl (* n n) 1))
            seg-vr (ffi/allocate-complex-doubles arena (if compute-vr (* n n) 1))

            ;; Real workspace: 2*N
            seg-rwork (ffi/allocate-doubles arena (* 2 n))

            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-complex-doubles arena 1)]

        ;; Query optimal workspace size
        (MethodHandles/callZgeev seg-jobvl seg-jobvr seg-n seg-a seg-lda
                                 seg-w seg-vl seg-ldvl seg-vr seg-ldvr
                                 seg-work-query seg-lwork-query seg-rwork seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:w nil :vl nil :vr nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-complex-doubles arena lwork)
                  ;; Re-copy input since query may have modified it
                  seg-a2 (ffi/doubles->segment arena arr-a)]

              (MethodHandles/callZgeev seg-jobvl seg-jobvr seg-n seg-a2 seg-lda
                                       seg-w seg-vl seg-ldvl seg-vr seg-ldvr
                                       seg-work seg-lwork seg-rwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:w (ffi/segment->double-array seg-w)
                 :vl (when compute-vl (ffi/segment->double-array seg-vl))
                 :vr (when compute-vr (ffi/segment->double-array seg-vr))
                 :info result-info}))))))))

(defn eigenvalue-decomposition
  "High-level wrapper for complex eigenvalue decomposition.

   Computes eigenvalues and right eigenvectors of a general complex N-by-N matrix.

   Arguments:
     a - Complex square matrix as interleaved doubles
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :eigenvalues  - Complex eigenvalues as [[real imag] ...] pairs
       :eigenvectors - Right eigenvectors (n x n, column-major, complex interleaved)
       :info         - Status: 0=success"
  [a ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        result (zgeev! \N \V n arr-a n)]
    {:eigenvalues (interleaved->complex-pairs (:w result))
     :eigenvectors (:vr result)
     :info (:info result)}))

;; =============================================================================
;; Hermitian Eigenvalue Decomposition
;; =============================================================================

(defn zheev!
  "Compute eigenvalues and optionally eigenvectors of a Hermitian complex N-by-N matrix.

   For Hermitian matrices (A = A^H), all eigenvalues are real.
   More efficient than zgeev! for Hermitian matrices.

   Arguments:
     jobz - 'V' to compute eigenvectors (stored in A), 'N' for eigenvalues only
     uplo - 'U' if upper triangle of A is stored, 'L' if lower
     n    - Order of matrix A (N x N)
     a    - Hermitian matrix as complex interleaved doubles
     lda  - Leading dimension of A (typically n)

   Returns:
     A map containing:
       :w           - Real eigenvalues in ascending order (n doubles)
       :eigenvectors - Eigenvectors (n x n, complex) if jobz='V', else nil
       :info        - Status: 0=success, <0=invalid arg, >0=failed to converge"
  [jobz uplo n a lda]
  (let [n (long n)
        lda (long lda)
        arr-a (ensure-complex-double-array a)
        compute-v (= jobz \V)]
    (ffi/with-arena [^Arena arena]
      (let [seg-jobz (.allocate arena 1 1)
            _ (.set seg-jobz ValueLayout/JAVA_BYTE 0 (byte (int jobz)))
            seg-uplo (.allocate arena 1 1)
            _ (.set seg-uplo ValueLayout/JAVA_BYTE 0 (byte (int uplo)))

            seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-a (ffi/doubles->segment arena arr-a)
            ;; Eigenvalues are real for Hermitian matrices
            seg-w (ffi/allocate-doubles arena n)

            ;; Real workspace: 3*N-2
            rwork-size (max 1 (- (* 3 n) 2))
            seg-rwork (ffi/allocate-doubles arena rwork-size)

            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-complex-doubles arena 1)]

        ;; Query optimal workspace size
        (MethodHandles/callZheev seg-jobz seg-uplo seg-n seg-a seg-lda
                                 seg-w seg-work-query seg-lwork-query seg-rwork seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:w nil :eigenvectors nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-complex-doubles arena lwork)
                  ;; Re-copy input
                  seg-a2 (ffi/doubles->segment arena arr-a)]

              (MethodHandles/callZheev seg-jobz seg-uplo seg-n seg-a2 seg-lda
                                       seg-w seg-work seg-lwork seg-rwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:w (ffi/segment->double-array seg-w)
                 :eigenvectors (when compute-v (ffi/segment->double-array seg-a2))
                 :info result-info}))))))))

(defn hermitian-eigenvalue
  "High-level wrapper for Hermitian eigenvalue decomposition.

   Computes eigenvalues and eigenvectors of a Hermitian complex N-by-N matrix.
   Eigenvalues of Hermitian matrices are always real.

   Arguments:
     a - Hermitian matrix as complex interleaved doubles
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :eigenvalues  - Real eigenvalues in ascending order (all real)
       :eigenvectors - Complex eigenvectors (n x n, column-major, interleaved)
       :info         - Status: 0=success"
  [a ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        result (zheev! \V \L n arr-a n)]
    {:eigenvalues (:w result)
     :eigenvectors (:eigenvectors result)
     :info (:info result)}))

;; =============================================================================
;; Linear Solvers
;; =============================================================================

(defn zgesv!
  "Solve the complex linear system A*X = B for X.

   Uses LU decomposition with partial pivoting.
   Both A and B are modified in place.

   Arguments:
     n    - Order of matrix A (N x N)
     nrhs - Number of right-hand sides (columns in B)
     a    - Complex matrix A as interleaved doubles (destroyed)
     lda  - Leading dimension of A (typically n)
     b    - Complex right-hand side matrix B (overwritten with X)
     ldb  - Leading dimension of B (typically n)

   Returns:
     A map containing:
       :x    - Solution matrix X (same array as b, complex interleaved)
       :ipiv - Pivot indices
       :info - Status: 0=success, <0=invalid arg, >0=singular matrix"
  [n nrhs a lda b ldb]
  (let [n (long n)
        nrhs (long nrhs)
        lda (long lda)
        ldb (long ldb)
        arr-a (ensure-complex-double-array a)
        arr-b (ensure-complex-double-array b)]
    (ffi/with-arena [^Arena arena]
      (let [seg-n (ffi/allocate-int arena n)
            seg-nrhs (ffi/allocate-int arena nrhs)
            seg-lda (ffi/allocate-int arena lda)
            seg-ldb (ffi/allocate-int arena ldb)
            seg-a (ffi/doubles->segment arena arr-a)
            seg-b (ffi/doubles->segment arena arr-b)
            seg-ipiv (ffi/allocate-ints arena n)
            seg-info (ffi/allocate-int arena)]

        (MethodHandles/callZgesv seg-n seg-nrhs seg-a seg-lda seg-ipiv
                                 seg-b seg-ldb seg-info)

        (let [result-info (ffi/segment-get-int seg-info 0)]
          {:x (ffi/segment->double-array seg-b)
           :ipiv (ffi/segment->int-array seg-ipiv)
           :info result-info})))))

(defn linear-solve
  "High-level wrapper for solving complex A*x = b.

   Arguments:
     a - Complex square coefficient matrix (n x n) as interleaved doubles
     b - Complex right-hand side vector (n elements, interleaved)
     n - Matrix dimension

   Returns:
     A map containing:
       :x    - Complex solution vector as [[real imag] ...] pairs
       :info - Status: 0=success, >0=singular matrix"
  [a b ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        arr-b (double-array (ensure-complex-double-array b))
        result (zgesv! n 1 arr-a n arr-b n)]
    {:x (interleaved->complex-pairs (:x result))
     :info (:info result)}))

;; =============================================================================
;; Least Squares
;; =============================================================================

(defn zgels!
  "Solve overdetermined or underdetermined complex linear systems.

   For M >= N (overdetermined): finds X that minimizes ||B - A*X||_2
   For M < N (underdetermined): finds minimum norm solution

   Arguments:
     trans - 'N' to solve A*X=B, 'C' to solve A^H*X=B (conjugate transpose)
     m     - Number of rows of A
     n     - Number of columns of A
     nrhs  - Number of right-hand sides
     a     - Complex matrix A (m x n, destroyed)
     lda   - Leading dimension of A (typically m)
     b     - Complex right-hand side (max(m,n) x nrhs)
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
        arr-a (ensure-complex-double-array a)
        arr-b (ensure-complex-double-array b)]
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
            seg-work-query (ffi/allocate-complex-doubles arena 1)]

        ;; Query optimal workspace
        (MethodHandles/callZgels seg-trans seg-m seg-n seg-nrhs
                                 seg-a seg-lda seg-b seg-ldb
                                 seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:x nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork 1)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-complex-doubles arena lwork)
                  ;; Re-copy inputs
                  seg-a2 (ffi/doubles->segment arena arr-a)
                  seg-b2 (ffi/doubles->segment arena arr-b)]

              (MethodHandles/callZgels seg-trans seg-m seg-n seg-nrhs
                                       seg-a2 seg-lda seg-b2 seg-ldb
                                       seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:x (ffi/segment->double-array seg-b2)
                 :info result-info}))))))))

(defn least-squares
  "High-level wrapper for complex least squares solution.

   For overdetermined systems (m > n): minimizes ||b - A*x||_2
   For underdetermined systems (m < n): finds minimum norm solution

   Arguments:
     a - Complex coefficient matrix (m x n) as interleaved doubles
     b - Complex right-hand side vector (m elements, interleaved)
     m - Number of rows
     n - Number of columns

   Returns:
     A map containing:
       :x    - Solution as [[real imag] ...] pairs
       :info - Status: 0=success"
  [a b ^long m ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        max-dim (max m n)
        ;; B must have max(m,n) complex elements = 2*max(m,n) doubles
        arr-b (double-array (* 2 max-dim))]
    (let [b-src (ensure-complex-double-array b)]
      (System/arraycopy b-src 0 arr-b 0 (min (alength b-src) (alength arr-b))))
    (let [result (zgels! \N m n 1 arr-a m arr-b max-dim)]
      {:x (if (>= m n)
            (let [full-x (:x result)
                  sol (double-array (* 2 n))]
              (System/arraycopy full-x 0 sol 0 (* 2 n))
              (interleaved->complex-pairs sol))
            (interleaved->complex-pairs (:x result)))
       :info (:info result)})))

;; =============================================================================
;; Matrix Inverse
;; =============================================================================

(defn zgetri!
  "Compute the inverse of a complex matrix using LU factorization.

   Requires LU factors and pivot indices from zgetrf!.

   Arguments:
     n    - Order of matrix A (N x N)
     lu   - LU factorization from zgetrf (complex, modified in place to contain inverse)
     lda  - Leading dimension of A
     ipiv - Pivot indices from zgetrf (n ints)

   Returns:
     A map containing:
       :inv  - Inverse matrix (same array as lu, complex interleaved)
       :info - Status: 0=success, <0=invalid arg, >0=singular"
  [n lu lda ipiv]
  (let [n (long n)
        lda (long lda)
        arr-lu (ensure-complex-double-array lu)
        arr-ipiv (int-array ipiv)]
    (ffi/with-arena [^Arena arena]
      (let [seg-n (ffi/allocate-int arena n)
            seg-lda (ffi/allocate-int arena lda)
            seg-lu (ffi/doubles->segment arena arr-lu)
            seg-ipiv (ffi/ints->segment arena arr-ipiv)
            seg-info (ffi/allocate-int arena)

            ;; Workspace query
            seg-lwork-query (ffi/allocate-int arena -1)
            seg-work-query (ffi/allocate-complex-doubles arena 1)]

        ;; Query optimal workspace
        (MethodHandles/callZgetri seg-n seg-lu seg-lda seg-ipiv
                                  seg-work-query seg-lwork-query seg-info)

        (let [query-info (ffi/segment-get-int seg-info 0)]
          (if (not (zero? query-info))
            {:inv nil :info query-info}
            (let [optimal-lwork (long (ffi/segment-get-double seg-work-query 0))
                  lwork (max optimal-lwork n)
                  seg-lwork (ffi/allocate-int arena lwork)
                  seg-work (ffi/allocate-complex-doubles arena lwork)
                  ;; Re-copy LU
                  seg-lu2 (ffi/doubles->segment arena arr-lu)]

              (MethodHandles/callZgetri seg-n seg-lu2 seg-lda seg-ipiv
                                        seg-work seg-lwork seg-info)

              (let [result-info (ffi/segment-get-int seg-info 0)]
                {:inv (ffi/segment->double-array seg-lu2)
                 :info result-info}))))))))

(defn matrix-inverse
  "Compute the inverse of a complex square matrix.

   Arguments:
     a - Complex square matrix as interleaved doubles
     n - Matrix dimension (N x N)

   Returns:
     A map containing:
       :inv  - Inverse matrix (n x n, column-major, complex interleaved)
       :inv-pairs - Inverse as [[real imag] ...] pairs for each element
       :info - Status: 0=success, >0=singular"
  [a ^long n]
  (let [arr-a (double-array (ensure-complex-double-array a))
        lu-result (lu-factorize arr-a n)]
    (if (pos? (:info lu-result))
      {:inv nil :inv-pairs nil :info (:info lu-result)}
      (let [inv-result (zgetri! n (:lu lu-result) n (:ipiv lu-result))]
        {:inv (:inv inv-result)
         :inv-pairs (when (:inv inv-result)
                      (interleaved->complex-pairs (:inv inv-result)))
         :info (:info inv-result)}))))
