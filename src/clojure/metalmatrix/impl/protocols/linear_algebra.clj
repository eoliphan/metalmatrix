(ns metalmatrix.impl.protocols.linear-algebra
  "Implementation of linear algebra decomposition protocols for AccelerateMatrix.

   Provides matrix decompositions using Apple's Accelerate framework (LAPACK):

   PLUDecomposition - LU decomposition with partial pivoting (dgetrf)
     Produces P*A = L*U where L is lower triangular, U is upper triangular

   PQRDecomposition - QR decomposition (dgeqrf, dorgqr)
     Produces A = Q*R where Q is orthogonal, R is upper triangular"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base]
            [metalmatrix.native.lapack :as lapack])
  (:import (metalmatrix.impl.base AccelerateMatrix)
           (java.lang.foreign Arena ValueLayout)))

;; =============================================================================
;; Internal Helper Functions
;; =============================================================================

(defn- extract-L
  "Extract the lower triangular matrix L from packed LU result.

   L is stored below the diagonal in the packed LU array.
   L has implicit 1s on the diagonal.

   Arguments:
     lu-packed - The packed LU result from dgetrf (column-major double array)
     n         - Matrix dimension

   Returns: L as a column-major double array"
  ^doubles [^doubles lu-packed ^long n]
  (let [result (double-array (* n n))]
    (dotimes [j n]
      (dotimes [i n]
        (let [idx (+ (* j n) i)]  ; column-major index
          (aset result idx
                (cond
                  ;; Diagonal: L has implicit 1s
                  (== i j) 1.0
                  ;; Below diagonal: copy from LU
                  (> i j) (aget lu-packed idx)
                  ;; Above diagonal: zeros
                  :else 0.0)))))
    result))

(defn- extract-U
  "Extract the upper triangular matrix U from packed LU result.

   U is stored on and above the diagonal in the packed LU array.

   Arguments:
     lu-packed - The packed LU result from dgetrf (column-major double array)
     n         - Matrix dimension

   Returns: U as a column-major double array"
  ^doubles [^doubles lu-packed ^long n]
  (let [result (double-array (* n n))]
    (dotimes [j n]
      (dotimes [i n]
        (let [idx (+ (* j n) i)]  ; column-major index
          (aset result idx
                (if (<= i j)
                  ;; On or above diagonal: copy from LU
                  (aget lu-packed idx)
                  ;; Below diagonal: zeros
                  0.0)))))
    result))

(defn- ipiv->permutation-matrix
  "Convert LAPACK's IPIV pivot indices to a permutation matrix P.

   IPIV contains 1-based Fortran indices. Each entry ipiv[i] means:
   'row (i+1) was swapped with row ipiv[i]' during factorization.

   To construct P: start with identity, apply swaps in order.
   The permutation matrix P satisfies: P*A = L*U

   Arguments:
     ipiv - Int array of 1-based pivot indices from LAPACK
     n    - Matrix dimension

   Returns: P as a column-major double array"
  ^doubles [^ints ipiv ^long n]
  ;; Start with identity matrix (row-wise representation for easier swapping)
  (let [;; Create identity as array of row indices: row i maps to position i
        row-perm (int-array n)]
    ;; Initialize: row i is at position i
    (dotimes [i n]
      (aset row-perm i (int i)))

    ;; Apply row swaps from LAPACK's pivoting
    ;; LAPACK uses 1-based indexing: ipiv[i] means row i+1 was swapped with row ipiv[i]
    (dotimes [i n]
      (let [pivot-idx (dec (aget ipiv i))]  ; Convert to 0-based
        (when (not= i pivot-idx)
          ;; Swap rows i and pivot-idx in our permutation
          (let [temp (aget row-perm i)]
            (aset row-perm i (aget row-perm pivot-idx))
            (aset row-perm pivot-idx temp)))))

    ;; Build the permutation matrix from row-perm
    ;; P[i,j] = 1 if the original row j is now at row i
    (let [result (double-array (* n n))]
      (dotimes [i n]
        (let [orig-row (aget row-perm i)]
          ;; P[i, orig-row] = 1 (column-major: idx = orig-row * n + i)
          (aset result (+ (* orig-row n) i) 1.0)))
      result)))

(defn- filter-return-keys
  "Filter the result map to only include requested keys.

   Arguments:
     result  - The full result map with :L, :U, :P
     options - Options map, may contain :return with keys to include

   Returns: Filtered map with only requested keys, or full map if :return not specified"
  [result options]
  (if-let [return-keys (:return options)]
    (select-keys result return-keys)
    result))

;; =============================================================================
;; PLUDecomposition Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PLUDecomposition
  (lu [m options]
    (let [rows (.-rows m)
          cols (.-cols m)]
      ;; LU decomposition requires a square matrix
      (when-not (== rows cols)
        (throw (ex-info "LU decomposition requires a square matrix"
                        {:rows rows :cols cols})))

      ;; Extract the matrix data as column-major double array
      (let [n rows
            ;; Get data from AccelerateMatrix as column-major double array
            data-arr (double-array (* n n))]
        ;; Copy data from the matrix segment
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr
                  (+ (* j n) i)  ; column-major index
                  (base/mget m i j))))

        ;; Call LAPACK dgetrf (creates a copy, doesn't modify original)
        (let [result (lapack/lu-factorize data-arr n)
              lu-packed (:a result)  ; lu-factorize returns :a (same as lu-factorize!)
              ipiv (:ipiv result)
              info (:info result)
              singular? (:singular? result)]

          ;; Check for errors
          (when (neg? info)
            (throw (ex-info "LAPACK dgetrf failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))

          ;; Extract L, U, and P matrices
          (let [l-arr (extract-L lu-packed n)
                u-arr (extract-U lu-packed n)
                p-arr (ipiv->permutation-matrix ipiv n)

                ;; Create AccelerateMatrix instances for each result
                L (base/from-double-array l-arr n n)
                U (base/from-double-array u-arr n n)
                P (base/from-double-array p-arr n n)

                full-result {:L L
                             :U U
                             :P P
                             :singular? singular?}]

            ;; Return only requested keys if :return option specified
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PQRDecomposition Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PQRDecomposition
  (qr [m options]
    (let [rows (.-rows m)
          cols (.-cols m)
          min-dim (min rows cols)]

      ;; Extract the matrix data as column-major double array
      (let [data-arr (double-array (* rows cols))]
        ;; Copy data from the matrix segment
        (dotimes [j cols]
          (dotimes [i rows]
            (aset data-arr
                  (+ (* j rows) i)  ; column-major index
                  (base/mget m i j))))

        ;; Call LAPACK QR factorization
        (let [{:keys [Q R tau info]} (lapack/qr-factorize data-arr rows cols)]

          ;; Check for errors
          (when (neg? info)
            (throw (ex-info "LAPACK QR factorization failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))

          (when-not (zero? info)
            (throw (ex-info "LAPACK QR factorization failed"
                            {:info info})))

          ;; Create AccelerateMatrix instances for Q and R
          ;; Q is m x min(m,n), R is min(m,n) x n
          (let [Q-mat (base/from-double-array Q rows min-dim)
                R-mat (base/from-double-array R min-dim cols)

                full-result {:Q Q-mat
                             :R R-mat}]

            ;; Return only requested keys if :return option specified
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PCholeskyDecomposition Protocol Implementation
;; =============================================================================

(defn- is-symmetric?
  "Check if a matrix is symmetric within a tolerance.

   Arguments:
     m       - AccelerateMatrix to check
     epsilon - Tolerance for equality comparison

   Returns: true if matrix is symmetric, false otherwise"
  [m ^double epsilon]
  (let [rows (.-rows m)
        cols (.-cols m)]
    (when (== rows cols)
      (every? true?
              (for [i (range rows)
                    j (range i rows)]
                (let [aij (base/mget m i j)
                      aji (base/mget m j i)]
                  (<= (Math/abs (- aij aji)) epsilon)))))))

(extend-type AccelerateMatrix
  mp/PCholeskyDecomposition
  (cholesky [m options]
    (let [rows (.-rows m)
          cols (.-cols m)]
      ;; Cholesky decomposition requires a square matrix
      (when-not (== rows cols)
        (throw (ex-info "Cholesky decomposition requires a square matrix"
                        {:rows rows :cols cols})))

      ;; Check symmetry (Cholesky requires symmetric positive definite)
      (when-not (is-symmetric? m 1e-10)
        (throw (ex-info "Cholesky decomposition requires a symmetric matrix"
                        {:message "Matrix is not symmetric within tolerance 1e-10"})))

      (let [n rows
            ;; Get data from AccelerateMatrix as column-major double array
            data-arr (double-array (* n n))]
        ;; Copy data from the matrix segment
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr
                  (+ (* j n) i)  ; column-major index
                  (base/mget m i j))))

        ;; Call LAPACK cholesky-factorize
        (let [{:keys [L info]} (lapack/cholesky-factorize data-arr n)]

          ;; Check for errors
          (when (neg? info)
            (throw (ex-info "LAPACK dpotrf failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))

          ;; info > 0 means not positive definite
          (when (pos? info)
            (throw (ex-info "Matrix is not positive definite"
                            {:info info
                             :leading-minor info
                             :message (str "The leading minor of order " info
                                           " is not positive definite")})))

          ;; Create AccelerateMatrix for L
          (let [L-mat (base/from-double-array L n n)
                full-result {:L L-mat}]

            ;; Return only requested keys if :return option specified
            (filter-return-keys full-result options)))))))

;; =============================================================================
;; PSVDDecomposition Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PSVDDecomposition
  (svd [m options]
    (let [rows (.-rows m)
          cols (.-cols m)
          min-dim (min rows cols)]

      (let [;; Get data from AccelerateMatrix as column-major double array
            data-arr (double-array (* rows cols))]
        ;; Copy data from the matrix segment
        (dotimes [j cols]
          (dotimes [i rows]
            (aset data-arr
                  (+ (* j rows) i)  ; column-major index
                  (base/mget m i j))))

        ;; Call LAPACK SVD
        (let [{:keys [U S VT u-rows u-cols vt-rows vt-cols info]}
              (lapack/svd-factorize data-arr rows cols)]

          ;; Check for errors
          (when (neg? info)
            (throw (ex-info "LAPACK dgesdd failed: invalid argument"
                            {:info info
                             :argument (Math/abs info)})))

          (when (pos? info)
            (throw (ex-info "SVD did not converge"
                            {:info info
                             :message (str "DBDSDC did not converge, updating process failed")})))

          ;; Create AccelerateMatrix instances
          ;; U is m x min(m,n), S is a vector of min(m,n) values, VT is min(m,n) x n
          (let [U-mat (base/from-double-array U u-rows u-cols)
                ;; S is returned as a 1D array, wrap as column vector for consistency
                S-vec S  ;; Keep as raw double array for flexibility
                VT-mat (base/from-double-array VT vt-rows vt-cols)

                full-result {:U U-mat
                             :S S-vec
                             :VT VT-mat}]

            ;; Return only requested keys if :return option specified
            (filter-return-keys full-result options)))))))
