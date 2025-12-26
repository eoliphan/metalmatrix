(ns metalmatrix.impl.base
  "Base implementation types for Metal Matrix.

   This namespace contains the AccelerateMatrix deftype which wraps native
   memory segments containing matrix data. The matrix data is stored in
   row-major order as double arrays in off-heap memory managed by the
   FFM Arena API.")

;; TODO: AccelerateMatrix deftype
;; - Fields: arena, data (MemorySegment), shape, strides
;; - Implement core.matrix protocols
;; - Handle memory lifecycle (confined vs shared arenas)
;; - Support views/slices without copying data

;; TODO: Factory functions
;; - matrix - create from nested sequences
;; - zeros, ones - create initialized matrices
;; - from-array - wrap existing Java double arrays
