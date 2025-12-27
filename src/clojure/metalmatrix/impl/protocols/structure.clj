(ns metalmatrix.impl.protocols.structure
  "Structure protocol implementations for core.matrix compatibility.

   This namespace implements protocols for matrix structure operations:

   - PTranspose: Matrix transposition
   - PReshaping: Reshape matrix to new dimensions

   These protocols provide operations that change the structure or view
   of matrices without modifying element values."
  (:require [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; PTranspose Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PTranspose

  (transpose [m]
    ;; Transpose the matrix by creating a new matrix with swapped dimensions.
    ;;
    ;; For a matrix M with dims [rows, cols], the transposed matrix M' has
    ;; dims [cols, rows] where M'[i,j] = M[j,i].
    ;;
    ;; We create a new matrix and copy elements with proper transposition.
    ;; This is a copy-based approach (not a view) for simplicity.
    (let [rows (.-rows m)
          cols (.-cols m)]
      (cond
        ;; Scalar (1x1) - transpose is identity
        (and (== rows 1) (== cols 1))
        (base/->accelerate-matrix [[(base/mget m 0 0)]])

        ;; Row vector (1xN) -> Column vector (Nx1)
        (== rows 1)
        (let [elements (vec (for [j (range cols)]
                              [(base/mget m 0 j)]))]
          (base/->accelerate-matrix elements))

        ;; Column vector (Nx1) -> Row vector (1xN)
        (== cols 1)
        (let [elements [(vec (for [i (range rows)]
                               (base/mget m i 0)))]]
          (base/->accelerate-matrix elements))

        ;; General 2D matrix (MxN) -> (NxM)
        ;; M'[i,j] = M[j,i]
        :else
        (let [;; Create transposed nested vectors
              transposed-data (vec (for [i (range cols)]
                                     (vec (for [j (range rows)]
                                            (base/mget m j i)))))]
          (base/->accelerate-matrix transposed-data))))))

;; =============================================================================
;; PReshaping Protocol
;; =============================================================================

(extend-type AccelerateMatrix
  mp/PReshaping

  (reshape [m shape]
    ;; Reshape the matrix to a new shape.
    ;;
    ;; The total number of elements must be preserved:
    ;; product(old-shape) = product(new-shape)
    ;;
    ;; Elements are read in row-major order from the source matrix
    ;; and written in row-major order to the destination matrix.
    ;; This preserves the logical element ordering from the user's perspective.
    ;;
    ;; For a matrix [[1 2 3] [4 5 6]] reshaped to [3 2]:
    ;; - Read elements in order: 1, 2, 3, 4, 5, 6
    ;; - Write to [3 2]: [[1 2] [3 4] [5 6]]
    (let [old-rows (.-rows m)
          old-cols (.-cols m)
          old-size (* old-rows old-cols)
          new-shape (vec shape)
          new-size (apply * new-shape)]
      ;; Validate element count
      (when (not= old-size new-size)
        (throw (ex-info "Cannot reshape: element count mismatch"
                        {:old-shape [old-rows old-cols]
                         :new-shape new-shape
                         :old-size old-size
                         :new-size new-size})))

      ;; Handle the different dimensionalities
      (cond
        ;; Reshape to 1D (flatten)
        (= 1 (count new-shape))
        (let [n (first new-shape)
              ;; Read elements in row-major order
              elements [(vec (for [i (range old-rows)
                                   j (range old-cols)]
                               (base/mget m i j)))]]
          (base/->accelerate-matrix elements))

        ;; Reshape to 2D
        (= 2 (count new-shape))
        (let [[new-rows new-cols] new-shape
              ;; Collect all elements in row-major order
              flat-elements (for [i (range old-rows)
                                  j (range old-cols)]
                              (base/mget m i j))
              ;; Reshape into new nested vectors
              new-data (vec (for [i (range new-rows)]
                              (vec (take new-cols
                                         (drop (* i new-cols) flat-elements)))))]
          (base/->accelerate-matrix new-data))

        ;; Higher dimensions not yet supported
        :else
        (throw (ex-info "Reshape to dimensions > 2 not yet supported"
                        {:new-shape new-shape}))))))
