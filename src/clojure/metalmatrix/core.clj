(ns metalmatrix.core
  "Main public API for Metal Matrix.

   This namespace provides the entry point for using the :accelerate implementation
   of core.matrix backed by Apple's Accelerate framework for high-performance
   BLAS operations on OSX.

   Requiring this namespace will register the :accelerate implementation with
   core.matrix, making it available via:

     (set-current-implementation :accelerate)

   The implementation uses Java 21's Foreign Function & Memory (FFM) API to
   call native Accelerate/BLAS functions without JNI overhead.")

;; TODO: Implementation registration
;; - Require impl namespaces
;; - Register :accelerate implementation with core.matrix
;; - Provide convenience functions for creating accelerate-backed matrices
