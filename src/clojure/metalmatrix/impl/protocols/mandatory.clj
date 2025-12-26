(ns metalmatrix.impl.protocols.mandatory
  "Mandatory protocol implementations for core.matrix compatibility.

   This namespace implements the required protocols that every core.matrix
   implementation must provide:

   - PImplementation: Implementation metadata and canonical object creation
   - PDimensionInfo: Shape, dimensionality, and element count queries

   These protocols form the foundation that other optional protocols build upon.")

;; TODO: PImplementation
;; - implementation-key => :accelerate
;; - meta-info => {:doc \"...\" :version \"...\"}
;; - construct-matrix => create AccelerateMatrix from data
;; - new-vector, new-matrix, new-matrix-nd => allocate new matrices
;; - supports-dimensionality? => true for 1D and 2D (initially)

;; TODO: PDimensionInfo
;; - dimensionality => number of dimensions
;; - get-shape => vector of dimension sizes
;; - is-scalar? => false for matrices
;; - is-vector? => true for 1D
;; - dimension-count => size along given dimension
