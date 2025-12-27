(ns metalmatrix.impl.protocols.matrix-ops
  "Implementation of PMatrixOps protocol for AccelerateMatrix.

   Provides:
   - trace: sum of diagonal elements for square matrices
   - determinant: via LU decomposition
   - inverse: via LU + dgetri"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base]
            [metalmatrix.native.lapack :as lapack])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; PMatrixOps Protocol Implementation
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PMatrixOps
  (trace [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      ;; trace is only defined for square matrices
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for trace operation"
                        {:rows rows :cols cols})))
      ;; Sum diagonal elements: trace = sum of m[i,i] for i = 0..n-1
      (loop [i 0
             sum 0.0]
        (if (>= i rows)
          sum
          (recur (inc i) (+ sum (base/mget m i i)))))))

  (determinant [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for determinant"
                        {:rows rows :cols cols})))
      ;; Convert to column-major for LAPACK
      (let [n rows
            data-arr (double-array (* n n))]
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr (+ (* j n) i) (base/mget m i j))))
        (lapack/determinant data-arr n))))

  (inverse [m]
    (let [rows (.-rows m)
          cols (.-cols m)]
      (when-not (== rows cols)
        (throw (ex-info "Matrix must be square for inverse"
                        {:rows rows :cols cols})))
      (let [n rows
            data-arr (double-array (* n n))]
        (dotimes [j n]
          (dotimes [i n]
            (aset data-arr (+ (* j n) i) (base/mget m i j))))
        (let [result (lapack/matrix-inverse data-arr n)]
          (if (nil? (:inv result))
            (throw (ex-info "Matrix is singular"
                            {:info (:info result)}))
            (base/from-double-array (:inv result) n n)))))))
