(ns metalmatrix.impl.protocols.matrix-ops
  "Implementation of PMatrixOps protocol (partial) for AccelerateMatrix.

   Provides:
   - trace: sum of diagonal elements for square matrices

   Note: determinant and inverse are deferred to Phase 3 (require LU decomposition)"
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; PMatrixOps Protocol Implementation (Partial - trace only)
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

  ;; determinant and inverse are deferred to Phase 3
  (determinant [m]
    (throw (UnsupportedOperationException.
            "determinant not yet implemented - deferred to Phase 3")))

  (inverse [m]
    (throw (UnsupportedOperationException.
            "inverse not yet implemented - deferred to Phase 3"))))
