(ns metalmatrix.impl.protocols.functional-test
  "Tests for functional operations protocol in metalmatrix.impl.protocols.functional.

   Verifies:
   - PFunctionalOperations: element-seq, element-map, element-map!, element-reduce
   - PMathsFunctions: sqrt, sin, cos, tan, exp, log, abs, etc.
   - PExponent: element-pow

   Test categories:
   - Element sequence: verify correct order (row-major) and values
   - Element map: apply functions to create new matrices
   - Element map!: in-place element modification
   - Element reduce: fold/reduce operations over elements
   - Math functions: sqrt, trig, exp/log, pow, abs
   - Different matrix shapes: rectangular, square, vectors"
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [clojure.core.matrix.protocols :as mp]
            [metalmatrix.impl.protocols.functional]  ; Load protocol extensions
            [metalmatrix.impl.protocols.mandatory]   ; Load mandatory protocols
            [metalmatrix.impl.base :as base])
  (:import (metalmatrix.impl.base AccelerateMatrix)))

;; =============================================================================
;; Helper Functions
;; =============================================================================

(defn approx=
  "Check if two numbers are approximately equal within epsilon."
  ([a b] (approx= a b 1e-10))
  ([a b epsilon]
   (< (Math/abs (- (double a) (double b))) epsilon)))

(defn seq-approx=
  "Check if all elements of two sequences are approximately equal."
  ([s1 s2] (seq-approx= s1 s2 1e-10))
  ([s1 s2 epsilon]
   (and (= (count s1) (count s2))
        (every? true? (map #(approx= %1 %2 epsilon) s1 s2)))))

(defn matrix-approx=
  "Check if all elements of a matrix match expected values (given as nested vectors)."
  ([^AccelerateMatrix result expected] (matrix-approx= result expected 1e-10))
  ([^AccelerateMatrix result expected epsilon]
   (let [rows (.-rows result)
         cols (.-cols result)
         expected-rows (count expected)
         expected-cols (if (pos? expected-rows) (count (first expected)) 0)]
     (when-not (and (== rows expected-rows) (== cols expected-cols))
       (throw (ex-info "Shape mismatch"
                       {:expected-shape [expected-rows expected-cols]
                        :actual-shape [rows cols]})))
     (every? true?
             (for [i (range rows)
                   j (range cols)]
               (let [actual (base/mget result i j)
                     exp (get-in expected [i j])]
                 (approx= actual exp epsilon)))))))

;; =============================================================================
;; PFunctionalOperations: element-seq Tests
;; =============================================================================

(deftest element-seq-order-test
  (testing "Element sequence is in row-major order for 2x3 matrix"
    ;; Matrix: [[1 2 3] [4 5 6]]
    ;; Row-major order: 1, 2, 3, 4, 5, 6
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (let [elements (mp/element-seq m)]
        (is (= 6 (count elements))
            "Should have 6 elements")
        (is (seq-approx= elements [1.0 2.0 3.0 4.0 5.0 6.0])
            "Elements should be in row-major order"))))

  (testing "Element sequence for 3x3 matrix"
    ;; Matrix: [[1 2 3] [4 5 6] [7 8 9]]
    ;; Row-major order: 1, 2, 3, 4, 5, 6, 7, 8, 9
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (let [elements (mp/element-seq m)]
        (is (= 9 (count elements))
            "Should have 9 elements")
        (is (seq-approx= elements [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0])
            "Elements should be in row-major order"))))

  (testing "Element sequence for row vector"
    ;; Row vector: [[1 2 3 4 5]]
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5]])]
      (let [elements (mp/element-seq m)]
        (is (= 5 (count elements))
            "Should have 5 elements")
        (is (seq-approx= elements [1.0 2.0 3.0 4.0 5.0])
            "Elements should be in order"))))

  (testing "Element sequence for column vector"
    ;; Column vector: [[1] [2] [3] [4] [5]]
    (with-open [m (base/->accelerate-matrix [[1] [2] [3] [4] [5]])]
      (let [elements (mp/element-seq m)]
        (is (= 5 (count elements))
            "Should have 5 elements")
        (is (seq-approx= elements [1.0 2.0 3.0 4.0 5.0])
            "Elements should be in row-major order (top to bottom)"))))

  (testing "Element sequence for 1x1 matrix"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (let [elements (mp/element-seq m)]
        (is (= 1 (count elements))
            "Should have 1 element")
        (is (approx= 42.0 (first elements))
            "Single element should be 42.0"))))

  (testing "Element sequence is a sequence"
    ;; Verify that element-seq returns a proper sequence
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (let [elements (mp/element-seq m)]
        (is (seq? elements)
            "element-seq should return a sequence")
        (is (= 6 (count elements))
            "sequence should have correct count"))))

  (testing "Element sequence with floating point values"
    (with-open [m (base/->accelerate-matrix [[1.5 2.7] [3.14 4.2]])]
      (let [elements (mp/element-seq m)]
        (is (seq-approx= elements [1.5 2.7 3.14 4.2])
            "Elements should preserve floating point values"))))

  (testing "Element sequence with negative values"
    (with-open [m (base/->accelerate-matrix [[-1 2] [-3 4]])]
      (let [elements (mp/element-seq m)]
        (is (seq-approx= elements [-1.0 2.0 -3.0 4.0])
            "Elements should preserve negative values")))))

;; =============================================================================
;; PFunctionalOperations: element-map Tests
;; =============================================================================

(deftest element-map-double-test
  (testing "Element map with doubling function"
    ;; Matrix: [[1 2] [3 4]]
    ;; Doubled: [[2 4] [6 8]]
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-map m #(* 2 %))]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Result should have same shape as input")
      (is (matrix-approx= result [[2.0 4.0] [6.0 8.0]])
          "Each element should be doubled")))

  (testing "Element map with square function"
    ;; Matrix: [[1 2] [3 4]]
    ;; Squared: [[1 4] [9 16]]
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-map m #(* % %))]
      (is (matrix-approx= result [[1.0 4.0] [9.0 16.0]])
          "Each element should be squared")))

  (testing "Element map with increment function"
    ;; Matrix: [[1 2 3] [4 5 6]]
    ;; Incremented: [[2 3 4] [5 6 7]]
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                result (mp/element-map m inc)]
      (is (= [2 3] (:shape result))
          "Result should have same shape as input")
      (is (matrix-approx= result [[2.0 3.0 4.0] [5.0 6.0 7.0]])
          "Each element should be incremented")))

  (testing "Element map with abs function (negative values)"
    (with-open [m (base/->accelerate-matrix [[-1 2] [-3 -4]])
                result (mp/element-map m #(Math/abs (double %)))]
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "Each element should be absolute value")))

  (testing "Element map with identity function returns copy"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-map m identity)]
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "Elements should be unchanged")
      ;; Modify result to verify it's a copy
      (base/mset! result 0 0 99.0)
      (is (approx= 1.0 (base/mget m 0 0))
          "Original matrix should be unchanged")))

  (testing "Element map on row vector"
    (with-open [m (base/->accelerate-matrix [[1 2 3 4 5]])
                result (mp/element-map m #(* 10 %))]
      (is (= [1 5] (:shape result))
          "Result should be row vector")
      (is (seq-approx= (mp/element-seq result) [10.0 20.0 30.0 40.0 50.0])
          "Each element should be multiplied by 10")))

  (testing "Element map on column vector"
    (with-open [m (base/->accelerate-matrix [[1] [2] [3] [4] [5]])
                result (mp/element-map m #(+ 100 %))]
      (is (= [5 1] (:shape result))
          "Result should be column vector")
      (is (seq-approx= (mp/element-seq result) [101.0 102.0 103.0 104.0 105.0])
          "Each element should have 100 added")))

  (testing "Element map on 1x1 matrix"
    (with-open [m (base/->accelerate-matrix [[5]])
                result (mp/element-map m #(* 3 %))]
      (is (= [1 1] (:shape result))
          "Result should be 1x1")
      (is (approx= 15.0 (base/mget result 0 0))
          "Single element should be 15"))))

;; =============================================================================
;; PFunctionalOperations: element-map! Tests (In-place)
;; =============================================================================

(deftest element-map!-test
  (testing "Element map! modifies matrix in-place"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [result (mp/element-map! m #(* 2 %))]
        (is (identical? m result)
            "Should return the same matrix instance")
        (is (matrix-approx= m [[2.0 4.0] [6.0 8.0]])
            "Matrix should be modified in-place"))))

  (testing "Element map! with negate function"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (mp/element-map! m -)
      (is (matrix-approx= m [[-1.0 -2.0 -3.0] [-4.0 -5.0 -6.0]])
          "Each element should be negated"))))

;; =============================================================================
;; PFunctionalOperations: element-reduce Tests
;; =============================================================================

(deftest element-reduce-sum-test
  (testing "Element reduce with + gives sum of all elements"
    ;; Matrix: [[1 2] [3 4]]
    ;; Sum: 1 + 2 + 3 + 4 = 10
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [sum (mp/element-reduce m +)]
        (is (approx= 10.0 sum)
            "Sum of all elements should be 10"))))

  (testing "Element reduce with + on 3x3 matrix"
    ;; Matrix: [[1 2 3] [4 5 6] [7 8 9]]
    ;; Sum: 45
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (let [sum (mp/element-reduce m +)]
        (is (approx= 45.0 sum)
            "Sum of all elements should be 45"))))

  (testing "Element reduce with * gives product of all elements"
    ;; Matrix: [[1 2] [3 4]]
    ;; Product: 1 * 2 * 3 * 4 = 24
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [product (mp/element-reduce m *)]
        (is (approx= 24.0 product)
            "Product of all elements should be 24"))))

  (testing "Element reduce with max finds maximum element"
    ;; Matrix: [[3 8 1] [5 2 9]]
    ;; Max: 9
    (with-open [m (base/->accelerate-matrix [[3 8 1] [5 2 9]])]
      (let [max-val (mp/element-reduce m max)]
        (is (approx= 9.0 max-val)
            "Maximum element should be 9"))))

  (testing "Element reduce with min finds minimum element"
    ;; Matrix: [[3 8 1] [5 2 9]]
    ;; Min: 1
    (with-open [m (base/->accelerate-matrix [[3 8 1] [5 2 9]])]
      (let [min-val (mp/element-reduce m min)]
        (is (approx= 1.0 min-val)
            "Minimum element should be 1"))))

  (testing "Element reduce on 1x1 matrix"
    (with-open [m (base/->accelerate-matrix [[42]])]
      (let [sum (mp/element-reduce m +)]
        (is (approx= 42.0 sum)
            "Single element sum should be 42"))))

  (testing "Element reduce with initial value"
    ;; Matrix: [[1 2] [3 4]]
    ;; Sum with init 100: 100 + 1 + 2 + 3 + 4 = 110
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])]
      (let [sum (mp/element-reduce m + 100)]
        (is (approx= 110.0 sum)
            "Sum with initial value 100 should be 110"))))

  (testing "Element reduce with initial value and custom function"
    ;; Count elements: reduce (fn [acc _] (inc acc)) 0
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])]
      (let [count-result (mp/element-reduce m (fn [acc _] (inc acc)) 0)]
        (is (= 6 count-result)
            "Should count 6 elements"))))

  (testing "Element reduce with negative values"
    (with-open [m (base/->accelerate-matrix [[-1 2] [-3 4]])]
      (let [sum (mp/element-reduce m +)]
        (is (approx= 2.0 sum)
            "Sum should be -1 + 2 + -3 + 4 = 2"))))

  (testing "Element reduce on row vector"
    (with-open [m (base/->accelerate-matrix [[10 20 30 40]])]
      (let [sum (mp/element-reduce m +)]
        (is (approx= 100.0 sum)
            "Sum of row vector should be 100"))))

  (testing "Element reduce on column vector"
    (with-open [m (base/->accelerate-matrix [[10] [20] [30] [40]])]
      (let [sum (mp/element-reduce m +)]
        (is (approx= 100.0 sum)
            "Sum of column vector should be 100")))))

;; =============================================================================
;; Edge Cases and Integration Tests
;; =============================================================================

(deftest element-seq-and-reduce-consistency-test
  (testing "element-reduce with + equals sum of element-seq"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6] [7 8 9]])]
      (let [seq-sum (reduce + (mp/element-seq m))
            reduce-sum (mp/element-reduce m +)]
        (is (approx= seq-sum reduce-sum)
            "Both methods should give same sum")))))

(deftest element-map-and-seq-consistency-test
  (testing "element-map result matches mapped element-seq"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                mapped (mp/element-map m #(* 2 %))]
      (let [mapped-seq (mp/element-seq mapped)
            expected (map #(* 2 %) [1.0 2.0 3.0 4.0])]
        (is (seq-approx= mapped-seq expected)
            "Mapped matrix elements should equal mapped sequence")))))

(deftest large-matrix-functional-ops-test
  (testing "Functional operations on larger matrix"
    ;; Create a 10x10 matrix with values 1-100
    (let [data (vec (for [i (range 10)]
                      (vec (for [j (range 10)]
                             (+ 1 (* 10 i) j)))))]
      (with-open [m (base/->accelerate-matrix data)]
        (testing "element-seq has correct count"
          (is (= 100 (count (mp/element-seq m)))
              "Should have 100 elements"))
        (testing "element-reduce sum"
          ;; Sum of 1..100 = 5050
          (is (approx= 5050.0 (mp/element-reduce m +))
              "Sum should be 5050"))
        (testing "element-map"
          (with-open [doubled (mp/element-map m #(* 2 %))]
            (is (approx= 10100.0 (mp/element-reduce doubled +))
                "Sum of doubled matrix should be 10100")))))))

;; =============================================================================
;; PMathsFunctions: sqrt Tests
;; =============================================================================

(deftest sqrt-known-values-test
  (testing "Square root of perfect squares"
    ;; sqrt([[1 4] [9 16]]) = [[1 2] [3 4]]
    (with-open [m (base/->accelerate-matrix [[1 4] [9 16]])
                result (mp/sqrt m)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (= [2 2] (:shape result))
          "Result should have same shape as input")
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "sqrt of perfect squares should be exact")))

  (testing "Square root of non-perfect squares"
    ;; sqrt([[2 3] [5 8]]) - verify against Math/sqrt
    (with-open [m (base/->accelerate-matrix [[2 3] [5 8]])
                result (mp/sqrt m)]
      (is (approx= (Math/sqrt 2.0) (base/mget result 0 0))
          "sqrt(2) should match Math/sqrt")
      (is (approx= (Math/sqrt 3.0) (base/mget result 0 1))
          "sqrt(3) should match Math/sqrt")
      (is (approx= (Math/sqrt 5.0) (base/mget result 1 0))
          "sqrt(5) should match Math/sqrt")
      (is (approx= (Math/sqrt 8.0) (base/mget result 1 1))
          "sqrt(8) should match Math/sqrt")))

  (testing "Square root of 1x1 matrix"
    (with-open [m (base/->accelerate-matrix [[25]])
                result (mp/sqrt m)]
      (is (approx= 5.0 (base/mget result 0 0))
          "sqrt(25) should be 5")))

  (testing "Square root of vector"
    (with-open [m (base/->accelerate-matrix [[1 4 9 16 25]])
                result (mp/sqrt m)]
      (is (seq-approx= (mp/element-seq result) [1.0 2.0 3.0 4.0 5.0])
          "sqrt of [1,4,9,16,25] should be [1,2,3,4,5]"))))

;; =============================================================================
;; PMathsFunctions: sin/cos Tests
;; =============================================================================

(deftest sin-known-angles-test
  (testing "Sine at known angles"
    ;; sin(0) = 0, sin(π/2) = 1, sin(π) = 0, sin(3π/2) = -1
    (let [pi Math/PI
          angles [[0 (/ pi 2)] [pi (* 1.5 pi)]]]
      (with-open [m (base/->accelerate-matrix angles)
                  result (mp/sin m)]
        (is (approx= 0.0 (base/mget result 0 0) 1e-10)
            "sin(0) should be 0")
        (is (approx= 1.0 (base/mget result 0 1) 1e-10)
            "sin(π/2) should be 1")
        (is (approx= 0.0 (base/mget result 1 0) 1e-10)
            "sin(π) should be 0")
        (is (approx= -1.0 (base/mget result 1 1) 1e-10)
            "sin(3π/2) should be -1"))))

  (testing "Sine matches Math/sin"
    (with-open [m (base/->accelerate-matrix [[0.5 1.0] [1.5 2.0]])
                result (mp/sin m)]
      (is (approx= (Math/sin 0.5) (base/mget result 0 0))
          "sin(0.5) should match Math/sin")
      (is (approx= (Math/sin 1.0) (base/mget result 0 1))
          "sin(1.0) should match Math/sin")
      (is (approx= (Math/sin 1.5) (base/mget result 1 0))
          "sin(1.5) should match Math/sin")
      (is (approx= (Math/sin 2.0) (base/mget result 1 1))
          "sin(2.0) should match Math/sin"))))

(deftest cos-known-angles-test
  (testing "Cosine at known angles"
    ;; cos(0) = 1, cos(π/2) = 0, cos(π) = -1, cos(2π) = 1
    (let [pi Math/PI
          angles [[0 (/ pi 2)] [pi (* 2 pi)]]]
      (with-open [m (base/->accelerate-matrix angles)
                  result (mp/cos m)]
        (is (approx= 1.0 (base/mget result 0 0) 1e-10)
            "cos(0) should be 1")
        (is (approx= 0.0 (base/mget result 0 1) 1e-10)
            "cos(π/2) should be 0")
        (is (approx= -1.0 (base/mget result 1 0) 1e-10)
            "cos(π) should be -1")
        (is (approx= 1.0 (base/mget result 1 1) 1e-10)
            "cos(2π) should be 1"))))

  (testing "Cosine matches Math/cos"
    (with-open [m (base/->accelerate-matrix [[0.5 1.0] [1.5 2.0]])
                result (mp/cos m)]
      (is (approx= (Math/cos 0.5) (base/mget result 0 0))
          "cos(0.5) should match Math/cos")
      (is (approx= (Math/cos 1.0) (base/mget result 0 1))
          "cos(1.0) should match Math/cos")
      (is (approx= (Math/cos 1.5) (base/mget result 1 0))
          "cos(1.5) should match Math/cos")
      (is (approx= (Math/cos 2.0) (base/mget result 1 1))
          "cos(2.0) should match Math/cos"))))

(deftest tan-test
  (testing "Tangent matches Math/tan"
    (with-open [m (base/->accelerate-matrix [[0.1 0.5] [1.0 1.2]])
                result (mp/tan m)]
      (is (approx= (Math/tan 0.1) (base/mget result 0 0))
          "tan(0.1) should match Math/tan")
      (is (approx= (Math/tan 0.5) (base/mget result 0 1))
          "tan(0.5) should match Math/tan")
      (is (approx= (Math/tan 1.0) (base/mget result 1 0))
          "tan(1.0) should match Math/tan")
      (is (approx= (Math/tan 1.2) (base/mget result 1 1))
          "tan(1.2) should match Math/tan"))))

;; =============================================================================
;; PMathsFunctions: exp/log Round-Trip Tests
;; =============================================================================

(deftest exp-known-values-test
  (testing "Exponential of known values"
    ;; exp(0) = 1, exp(1) = e
    (with-open [m (base/->accelerate-matrix [[0 1] [2 -1]])
                result (mp/exp m)]
      (is (approx= 1.0 (base/mget result 0 0) 1e-10)
          "exp(0) should be 1")
      (is (approx= Math/E (base/mget result 0 1) 1e-10)
          "exp(1) should be e")
      (is (approx= (* Math/E Math/E) (base/mget result 1 0) 1e-10)
          "exp(2) should be e^2")
      (is (approx= (/ 1.0 Math/E) (base/mget result 1 1) 1e-10)
          "exp(-1) should be 1/e"))))

(deftest log-known-values-test
  (testing "Natural logarithm of known values"
    ;; log(1) = 0, log(e) = 1
    (with-open [m (base/->accelerate-matrix [[1 Math/E] [(* Math/E Math/E) 10]])
                result (mp/log m)]
      (is (approx= 0.0 (base/mget result 0 0) 1e-10)
          "log(1) should be 0")
      (is (approx= 1.0 (base/mget result 0 1) 1e-10)
          "log(e) should be 1")
      (is (approx= 2.0 (base/mget result 1 0) 1e-10)
          "log(e^2) should be 2")
      (is (approx= (Math/log 10) (base/mget result 1 1) 1e-10)
          "log(10) should match Math/log"))))

(deftest exp-log-round-trip-test
  (testing "exp(log(x)) = x for positive x"
    (with-open [m (base/->accelerate-matrix [[1 2 3] [4 5 6]])
                logged (mp/log m)
                result (mp/exp logged)]
      (is (matrix-approx= result [[1.0 2.0 3.0] [4.0 5.0 6.0]] 1e-10)
          "exp(log(x)) should equal x")))

  (testing "log(exp(x)) = x"
    (with-open [m (base/->accelerate-matrix [[0 1 -1] [2 -2 0.5]])
                exped (mp/exp m)
                result (mp/log exped)]
      (is (matrix-approx= result [[0.0 1.0 -1.0] [2.0 -2.0 0.5]] 1e-10)
          "log(exp(x)) should equal x"))))

;; =============================================================================
;; PExponent: pow Tests
;; =============================================================================

(deftest pow-scalar-exponent-test
  (testing "Power with scalar exponent"
    ;; [[1 2] [3 4]]^2 = [[1 4] [9 16]]
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-pow m 2)]
      (is (instance? AccelerateMatrix result)
          "Result should be an AccelerateMatrix")
      (is (matrix-approx= result [[1.0 4.0] [9.0 16.0]])
          "Squaring should work correctly")))

  (testing "Power with zero exponent"
    ;; x^0 = 1 for any x
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/element-pow m 0)]
      (is (matrix-approx= result [[1.0 1.0] [1.0 1.0]])
          "Any number to power 0 should be 1")))

  (testing "Power with negative exponent"
    ;; [[1 2] [4 8]]^(-1) = [[1 0.5] [0.25 0.125]]
    (with-open [m (base/->accelerate-matrix [[1 2] [4 8]])
                result (mp/element-pow m -1)]
      (is (matrix-approx= result [[1.0 0.5] [0.25 0.125]])
          "Negative exponent should give reciprocals")))

  (testing "Power with fractional exponent (square root)"
    ;; [[1 4] [9 16]]^0.5 = [[1 2] [3 4]]
    (with-open [m (base/->accelerate-matrix [[1 4] [9 16]])
                result (mp/element-pow m 0.5)]
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "Power 0.5 should give square roots"))))

(deftest pow-matrix-exponent-test
  (testing "Power with matrix exponent"
    ;; Element-wise: base[i]^exp[i]
    (with-open [base (base/->accelerate-matrix [[2 3] [4 5]])
                exp-matrix (base/->accelerate-matrix [[2 2] [0.5 -1]])
                result (mp/element-pow base exp-matrix)]
      (is (approx= 4.0 (base/mget result 0 0))
          "2^2 should be 4")
      (is (approx= 9.0 (base/mget result 0 1))
          "3^2 should be 9")
      (is (approx= 2.0 (base/mget result 1 0))
          "4^0.5 should be 2")
      (is (approx= 0.2 (base/mget result 1 1))
          "5^(-1) should be 0.2"))))

;; =============================================================================
;; PMathsFunctions: abs Tests
;; =============================================================================

(deftest abs-test
  (testing "Absolute value of positive numbers"
    (with-open [m (base/->accelerate-matrix [[1 2] [3 4]])
                result (mp/abs m)]
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "abs of positive numbers should be unchanged")))

  (testing "Absolute value of negative numbers"
    (with-open [m (base/->accelerate-matrix [[-1 -2] [-3 -4]])
                result (mp/abs m)]
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "abs of negative numbers should be positive")))

  (testing "Absolute value of mixed numbers"
    (with-open [m (base/->accelerate-matrix [[-1 2] [-3 4]])
                result (mp/abs m)]
      (is (matrix-approx= result [[1.0 2.0] [3.0 4.0]])
          "abs should make all values positive")))

  (testing "Absolute value of zero"
    (with-open [m (base/->accelerate-matrix [[0 -0.0] [0.0 -0.0]])
                result (mp/abs m)]
      (is (matrix-approx= result [[0.0 0.0] [0.0 0.0]])
          "abs of zero should be zero"))))

;; =============================================================================
;; PMathsFunctions: Other Math Functions Tests
;; =============================================================================

(deftest other-math-functions-test
  (testing "asin/acos/atan work correctly"
    (with-open [m (base/->accelerate-matrix [[0 0.5] [1.0 -0.5]])
                asin-result (mp/asin m)
                acos-result (mp/acos m)
                atan-result (mp/atan m)]
      ;; Verify against Math functions
      (is (approx= (Math/asin 0.0) (base/mget asin-result 0 0))
          "asin(0) should match Math/asin")
      (is (approx= (Math/acos 0.5) (base/mget acos-result 0 1))
          "acos(0.5) should match Math/acos")
      (is (approx= (Math/atan 1.0) (base/mget atan-result 1 0))
          "atan(1.0) should match Math/atan")))

  (testing "sinh/cosh/tanh work correctly"
    (with-open [m (base/->accelerate-matrix [[0 1] [2 -1]])
                sinh-result (mp/sinh m)
                cosh-result (mp/cosh m)
                tanh-result (mp/tanh m)]
      (is (approx= (Math/sinh 1.0) (base/mget sinh-result 0 1))
          "sinh(1) should match Math/sinh")
      (is (approx= (Math/cosh 2.0) (base/mget cosh-result 1 0))
          "cosh(2) should match Math/cosh")
      (is (approx= (Math/tanh -1.0) (base/mget tanh-result 1 1))
          "tanh(-1) should match Math/tanh")))

  (testing "floor/ceil/round work correctly"
    (with-open [m (base/->accelerate-matrix [[1.2 1.7] [2.5 -1.3]])
                floor-result (mp/floor m)
                ceil-result (mp/ceil m)
                round-result (mp/round m)]
      (is (matrix-approx= floor-result [[1.0 1.0] [2.0 -2.0]])
          "floor should round down")
      (is (matrix-approx= ceil-result [[2.0 2.0] [3.0 -1.0]])
          "ceil should round up")
      ;; Note: Math.round rounds 2.5 to 3, -1.3 to -1
      (is (approx= 3.0 (base/mget round-result 1 0))
          "round(2.5) should be 3")
      (is (approx= -1.0 (base/mget round-result 1 1))
          "round(-1.3) should be -1")))

  (testing "cbrt works correctly"
    (with-open [m (base/->accelerate-matrix [[1 8] [27 -8]])
                result (mp/cbrt m)]
      (is (approx= 1.0 (base/mget result 0 0))
          "cbrt(1) should be 1")
      (is (approx= 2.0 (base/mget result 0 1))
          "cbrt(8) should be 2")
      (is (approx= 3.0 (base/mget result 1 0))
          "cbrt(27) should be 3")
      (is (approx= -2.0 (base/mget result 1 1))
          "cbrt(-8) should be -2")))

  (testing "log10 works correctly"
    (with-open [m (base/->accelerate-matrix [[1 10] [100 1000]])
                result (mp/log10 m)]
      (is (approx= 0.0 (base/mget result 0 0))
          "log10(1) should be 0")
      (is (approx= 1.0 (base/mget result 0 1))
          "log10(10) should be 1")
      (is (approx= 2.0 (base/mget result 1 0))
          "log10(100) should be 2")
      (is (approx= 3.0 (base/mget result 1 1))
          "log10(1000) should be 3")))

  (testing "signum works correctly"
    (with-open [m (base/->accelerate-matrix [[-5 0] [3 -0.1]])
                result (mp/signum m)]
      (is (approx= -1.0 (base/mget result 0 0))
          "signum(-5) should be -1")
      (is (approx= 0.0 (base/mget result 0 1))
          "signum(0) should be 0")
      (is (approx= 1.0 (base/mget result 1 0))
          "signum(3) should be 1")
      (is (approx= -1.0 (base/mget result 1 1))
          "signum(-0.1) should be -1")))

  (testing "to-degrees/to-radians work correctly"
    (with-open [rad-m (base/->accelerate-matrix [[0 Math/PI] [(/ Math/PI 2) (* 2 Math/PI)]])
                deg-result (mp/to-degrees rad-m)]
      (is (approx= 0.0 (base/mget deg-result 0 0))
          "0 radians should be 0 degrees")
      (is (approx= 180.0 (base/mget deg-result 0 1))
          "π radians should be 180 degrees")
      (is (approx= 90.0 (base/mget deg-result 1 0))
          "π/2 radians should be 90 degrees")
      (is (approx= 360.0 (base/mget deg-result 1 1))
          "2π radians should be 360 degrees"))
    (with-open [deg-m (base/->accelerate-matrix [[0 180] [90 360]])
                rad-result (mp/to-radians deg-m)]
      (is (approx= 0.0 (base/mget rad-result 0 0))
          "0 degrees should be 0 radians")
      (is (approx= Math/PI (base/mget rad-result 0 1))
          "180 degrees should be π radians")
      (is (approx= (/ Math/PI 2) (base/mget rad-result 1 0))
          "90 degrees should be π/2 radians")
      (is (approx= (* 2 Math/PI) (base/mget rad-result 1 1))
          "360 degrees should be 2π radians"))))
