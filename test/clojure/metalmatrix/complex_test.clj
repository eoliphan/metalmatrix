(ns metalmatrix.complex-test
  (:require [clojure.test :refer [deftest testing is are use-fixtures]]
            [metalmatrix.complex :as c :refer [complex complex-from-polar
                                               real-part imag-part magnitude phase conjugate
                                               complex-add complex-sub complex-mul complex-div
                                               complex-neg complex-scale
                                               complex-sqrt complex-exp complex-log complex-pow
                                               ->vector ->map from-vector from-map
                                               complex? real? imaginary? complex-equals?
                                               ZERO ONE I -I]]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Test Helpers
;; =============================================================================

(def ^:const epsilon 1e-10)

(defn approx=
  "Check if two doubles are approximately equal."
  [^double a ^double b]
  (< (Math/abs (- a b)) epsilon))

(defn complex-approx=
  "Check if two complex numbers are approximately equal."
  [z1 z2]
  (complex-equals? z1 z2 epsilon))

;; =============================================================================
;; Constructor Tests
;; =============================================================================

(deftest complex-constructor-test
  (testing "Two-arg constructor"
    (let [z (complex 3 4)]
      (is (= 3.0 (real-part z)))
      (is (= 4.0 (imag-part z)))))

  (testing "One-arg constructor creates real number"
    (let [z (complex 5)]
      (is (= 5.0 (real-part z)))
      (is (= 0.0 (imag-part z)))))

  (testing "Constructor coerces to double"
    (let [z (complex 1 2)]
      (is (instance? Double (real-part z)))
      (is (instance? Double (imag-part z)))))

  (testing "Constructor accepts various numeric types"
    (let [z1 (complex 1 2)
          z2 (complex 1.0 2.0)
          z3 (complex (int 1) (long 2))]
      (is (complex-approx= z1 z2))
      (is (complex-approx= z1 z3)))))

(deftest complex-from-polar-test
  (testing "Polar form: magnitude 1, angle 0 -> 1+0i"
    (let [z (complex-from-polar 1 0)]
      (is (approx= 1.0 (real-part z)))
      (is (approx= 0.0 (imag-part z)))))

  (testing "Polar form: magnitude 1, angle pi/2 -> 0+1i (the imaginary unit)"
    (let [z (complex-from-polar 1 (/ Math/PI 2))]
      (is (approx= 0.0 (real-part z)))
      (is (approx= 1.0 (imag-part z)))))

  (testing "Polar form: magnitude 1, angle pi -> -1+0i"
    (let [z (complex-from-polar 1 Math/PI)]
      (is (approx= -1.0 (real-part z)))
      (is (approx= 0.0 (imag-part z)))))

  (testing "Polar form: magnitude 2, angle pi/4 -> sqrt(2)+sqrt(2)i"
    (let [z (complex-from-polar 2 (/ Math/PI 4))
          sqrt2 (Math/sqrt 2)]
      (is (approx= sqrt2 (real-part z)))
      (is (approx= sqrt2 (imag-part z))))))

;; =============================================================================
;; Accessor Tests
;; =============================================================================

(deftest accessor-test
  (let [z (complex 3 4)]
    (testing "real-part"
      (is (= 3.0 (real-part z))))

    (testing "imag-part"
      (is (= 4.0 (imag-part z))))

    (testing "magnitude (3-4-5 right triangle)"
      (is (approx= 5.0 (magnitude z)))
      (is (approx= 5.0 (c/abs z))))

    (testing "phase"
      (is (approx= (Math/atan2 4 3) (phase z)))
      (is (approx= (Math/atan2 4 3) (c/arg z))))

    (testing "conjugate"
      (let [conj-z (conjugate z)]
        (is (= 3.0 (real-part conj-z)))
        (is (= -4.0 (imag-part conj-z)))))))

(deftest magnitude-special-cases-test
  (testing "Magnitude of zero"
    (is (= 0.0 (magnitude ZERO))))

  (testing "Magnitude of real number"
    (is (= 5.0 (magnitude (complex 5 0))))
    (is (= 5.0 (magnitude (complex -5 0)))))

  (testing "Magnitude of pure imaginary"
    (is (= 3.0 (magnitude (complex 0 3))))
    (is (= 3.0 (magnitude (complex 0 -3))))))

(deftest phase-special-cases-test
  (testing "Phase of positive real"
    (is (approx= 0.0 (phase (complex 1 0)))))

  (testing "Phase of negative real"
    (is (approx= Math/PI (phase (complex -1 0)))))

  (testing "Phase of positive imaginary"
    (is (approx= (/ Math/PI 2) (phase I))))

  (testing "Phase of negative imaginary"
    (is (approx= (- (/ Math/PI 2)) (phase -I)))))

;; =============================================================================
;; Arithmetic Tests
;; =============================================================================

(deftest complex-add-test
  (testing "Basic addition"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)
          result (complex-add z1 z2)]
      (is (= 4.0 (real-part result)))
      (is (= 6.0 (imag-part result)))))

  (testing "Addition with negative components"
    (let [z1 (complex 1 -2)
          z2 (complex -3 4)
          result (complex-add z1 z2)]
      (is (= -2.0 (real-part result)))
      (is (= 2.0 (imag-part result)))))

  (testing "Addition with zero"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-add z ZERO)))
      (is (complex-approx= z (complex-add ZERO z)))))

  (testing "Commutativity: z1 + z2 = z2 + z1"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)]
      (is (complex-approx= (complex-add z1 z2)
                           (complex-add z2 z1)))))

  (testing "Associativity: (z1 + z2) + z3 = z1 + (z2 + z3)"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)
          z3 (complex 5 6)]
      (is (complex-approx= (complex-add (complex-add z1 z2) z3)
                           (complex-add z1 (complex-add z2 z3)))))))

(deftest complex-sub-test
  (testing "Basic subtraction"
    (let [z1 (complex 5 7)
          z2 (complex 2 3)
          result (complex-sub z1 z2)]
      (is (= 3.0 (real-part result)))
      (is (= 4.0 (imag-part result)))))

  (testing "Subtraction from self gives zero"
    (let [z (complex 3 4)]
      (is (c/zero? (complex-sub z z)))))

  (testing "Subtracting zero"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-sub z ZERO))))))

(deftest complex-mul-test
  (testing "Basic multiplication: (1+2i)(3+4i) = (1*3 - 2*4) + (1*4 + 2*3)i = -5 + 10i"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)
          result (complex-mul z1 z2)]
      (is (= -5.0 (real-part result)))
      (is (= 10.0 (imag-part result)))))

  (testing "Multiplication by i rotates by 90 degrees"
    (let [z (complex 1 0)
          result (complex-mul z I)]
      (is (approx= 0.0 (real-part result)))
      (is (approx= 1.0 (imag-part result)))))

  (testing "i * i = -1"
    (let [result (complex-mul I I)]
      (is (approx= -1.0 (real-part result)))
      (is (approx= 0.0 (imag-part result)))))

  (testing "Multiplication by one"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-mul z ONE)))
      (is (complex-approx= z (complex-mul ONE z)))))

  (testing "Multiplication by zero"
    (let [z (complex 3 4)]
      (is (c/zero? (complex-mul z ZERO)))
      (is (c/zero? (complex-mul ZERO z)))))

  (testing "Commutativity: z1 * z2 = z2 * z1"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)]
      (is (complex-approx= (complex-mul z1 z2)
                           (complex-mul z2 z1)))))

  (testing "Associativity: (z1 * z2) * z3 = z1 * (z2 * z3)"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)
          z3 (complex 5 6)]
      (is (complex-approx= (complex-mul (complex-mul z1 z2) z3)
                           (complex-mul z1 (complex-mul z2 z3))))))

  (testing "Distributivity: z1 * (z2 + z3) = z1*z2 + z1*z3"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)
          z3 (complex 5 6)]
      (is (complex-approx= (complex-mul z1 (complex-add z2 z3))
                           (complex-add (complex-mul z1 z2)
                                        (complex-mul z1 z3)))))))

(deftest complex-div-test
  (testing "Basic division: (1+2i)/(3+4i)"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)
          result (complex-div z1 z2)]
      ;; (1+2i)/(3+4i) = (1+2i)(3-4i)/((3+4i)(3-4i)) = (3+8 + (6-4)i)/25 = 11/25 + 2/25i
      (is (approx= 0.44 (real-part result)))
      (is (approx= 0.08 (imag-part result)))))

  (testing "Division by one"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-div z ONE)))))

  (testing "Division by self gives one"
    (let [z (complex 3 4)
          result (complex-div z z)]
      (is (complex-approx= ONE result))))

  (testing "Division is inverse of multiplication"
    (let [z1 (complex 2 3)
          z2 (complex 4 5)]
      (is (complex-approx= z1 (complex-div (complex-mul z1 z2) z2))))))

(deftest complex-neg-test
  (testing "Negation"
    (let [z (complex 3 4)
          neg-z (complex-neg z)]
      (is (= -3.0 (real-part neg-z)))
      (is (= -4.0 (imag-part neg-z)))))

  (testing "Double negation"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-neg (complex-neg z))))))

  (testing "z + (-z) = 0"
    (let [z (complex 3 4)]
      (is (c/zero? (complex-add z (complex-neg z)))))))

(deftest complex-scale-test
  (testing "Scaling by 2"
    (let [z (complex 3 4)
          result (complex-scale z 2)]
      (is (= 6.0 (real-part result)))
      (is (= 8.0 (imag-part result)))))

  (testing "Scaling by 0"
    (let [z (complex 3 4)]
      (is (c/zero? (complex-scale z 0)))))

  (testing "Scaling by 1"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-scale z 1)))))

  (testing "Scaling by -1 is negation"
    (let [z (complex 3 4)]
      (is (complex-approx= (complex-neg z) (complex-scale z -1))))))

;; =============================================================================
;; Math Function Tests
;; =============================================================================

(deftest complex-sqrt-test
  (testing "sqrt(1) = 1"
    (let [result (complex-sqrt ONE)]
      (is (complex-approx= ONE result))))

  (testing "sqrt(-1) = i"
    (let [result (complex-sqrt (complex -1 0))]
      (is (complex-approx= I result))))

  (testing "sqrt(i)"
    ;; sqrt(i) = (1 + i) / sqrt(2)
    (let [result (complex-sqrt I)
          expected (complex (/ 1 (Math/sqrt 2)) (/ 1 (Math/sqrt 2)))]
      (is (complex-approx= expected result))))

  (testing "sqrt(z)^2 = z"
    (let [z (complex 3 4)
          sqrt-z (complex-sqrt z)]
      (is (complex-approx= z (complex-mul sqrt-z sqrt-z))))))

(deftest complex-exp-test
  (testing "e^0 = 1"
    (let [result (complex-exp ZERO)]
      (is (complex-approx= ONE result))))

  (testing "e^1 = e"
    (let [result (complex-exp ONE)]
      (is (approx= Math/E (real-part result)))
      (is (approx= 0.0 (imag-part result)))))

  (testing "Euler's formula: e^(i*pi) = -1"
    (let [result (complex-exp (complex 0 Math/PI))]
      (is (approx= -1.0 (real-part result)))
      (is (approx= 0.0 (imag-part result)))))

  (testing "e^(i*pi/2) = i"
    (let [result (complex-exp (complex 0 (/ Math/PI 2)))]
      (is (complex-approx= I result)))))

(deftest complex-log-test
  (testing "log(1) = 0"
    (let [result (complex-log ONE)]
      (is (c/zero? result))))

  (testing "log(e) = 1"
    (let [result (complex-log (complex Math/E 0))]
      (is (complex-approx= ONE result))))

  (testing "log(-1) = i*pi"
    (let [result (complex-log (complex -1 0))]
      (is (approx= 0.0 (real-part result)))
      (is (approx= Math/PI (imag-part result)))))

  (testing "log(i) = i*pi/2"
    (let [result (complex-log I)]
      (is (approx= 0.0 (real-part result)))
      (is (approx= (/ Math/PI 2) (imag-part result)))))

  (testing "log(exp(z)) = z (for principal value)"
    (let [z (complex 1 0.5)  ;; Use a z where we stay in principal branch
          result (complex-log (complex-exp z))]
      (is (complex-approx= z result)))))

(deftest complex-pow-test
  (testing "z^1 = z"
    (let [z (complex 3 4)
          result (complex-pow z ONE)]
      (is (complex-approx= z result))))

  (testing "z^0 = 1"
    (let [z (complex 3 4)
          result (complex-pow z ZERO)]
      (is (complex-approx= ONE result))))

  (testing "i^2 = -1"
    (let [result (complex-pow I (complex 2 0))]
      (is (approx= -1.0 (real-part result)))
      (is (approx= 0.0 (imag-part result)))))

  (testing "2^3 = 8"
    (let [result (complex-pow (complex 2 0) (complex 3 0))]
      (is (approx= 8.0 (real-part result)))
      (is (approx= 0.0 (imag-part result))))))

;; =============================================================================
;; Conversion Tests
;; =============================================================================

(deftest conversion-test
  (let [z (complex 3 4)]
    (testing "->vector"
      (is (= [3.0 4.0] (->vector z))))

    (testing "->map"
      (is (= {:real 3.0 :imag 4.0} (->map z))))

    (testing "from-vector"
      (is (complex-approx= z (from-vector [3 4]))))

    (testing "from-map"
      (is (complex-approx= z (from-map {:real 3 :imag 4}))))

    (testing "Round-trip vector"
      (is (complex-approx= z (from-vector (->vector z)))))

    (testing "Round-trip map"
      (is (complex-approx= z (from-map (->map z)))))))

;; =============================================================================
;; Predicate Tests
;; =============================================================================

(deftest predicate-test
  (testing "complex?"
    (is (complex? (complex 1 2)))
    (is (complex? ZERO))
    (is (complex? I))
    (is (not (complex? 5)))
    (is (not (complex? [1 2])))
    (is (not (complex? {:real 1 :imag 2}))))

  (testing "real?"
    (is (real? (complex 5 0)))
    (is (real? ONE))
    (is (real? ZERO))
    (is (not (real? (complex 1 2))))
    (is (not (real? I))))

  (testing "imaginary?"
    (is (imaginary? I))
    (is (imaginary? -I))
    (is (imaginary? (complex 0 5)))
    (is (imaginary? ZERO))  ;; 0 is both real and imaginary
    (is (not (imaginary? (complex 1 2))))
    (is (not (imaginary? ONE))))

  (testing "zero?"
    (is (c/zero? ZERO))
    (is (c/zero? (complex 0 0)))
    (is (not (c/zero? ONE)))
    (is (not (c/zero? I)))
    (is (not (c/zero? (complex 0 1))))))

(deftest complex-equals-test
  (testing "Equal numbers"
    (is (complex-equals? (complex 1 2) (complex 1 2)))
    (is (complex-equals? ZERO (complex 0 0))))

  (testing "Unequal numbers"
    (is (not (complex-equals? (complex 1 2) (complex 1 3))))
    (is (not (complex-equals? (complex 1 2) (complex 2 2)))))

  (testing "Near-equal with tolerance"
    ;; Use explicit tolerance since default (1e-12) is tighter than 1e-10 differences
    (is (complex-equals? (complex 1.0 2.0)
                         (complex 1.0000000001 2.0000000001)
                         1e-9))
    (is (not (complex-equals? (complex 1.0 2.0)
                              (complex 1.1 2.0))))))

;; =============================================================================
;; Constant Tests
;; =============================================================================

(deftest constants-test
  (testing "ZERO"
    (is (= 0.0 (real-part ZERO)))
    (is (= 0.0 (imag-part ZERO)))
    (is (c/zero? ZERO)))

  (testing "ONE"
    (is (= 1.0 (real-part ONE)))
    (is (= 0.0 (imag-part ONE)))
    (is (real? ONE)))

  (testing "I"
    (is (= 0.0 (real-part I)))
    (is (= 1.0 (imag-part I)))
    (is (imaginary? I)))

  (testing "-I"
    (is (= 0.0 (real-part -I)))
    (is (= -1.0 (imag-part -I)))
    (is (imaginary? -I))))

;; =============================================================================
;; Print Tests
;; =============================================================================

(deftest print-test
  (testing "Print positive imaginary"
    (is (= "#complex[1.00000+2.00000i]" (str (complex 1 2)))))

  (testing "Print negative imaginary"
    (is (= "#complex[1.00000-2.00000i]" (str (complex 1 -2)))))

  (testing "Print zero"
    (is (= "#complex[0.00000+0.00000i]" (str ZERO)))))

;; =============================================================================
;; Edge Case Tests
;; =============================================================================

(deftest edge-cases-test
  (testing "Very large numbers"
    (let [large (complex 1e100 1e100)]
      (is (complex? large))
      (is (= 1e100 (real-part large)))))

  (testing "Very small numbers"
    (let [small (complex 1e-100 1e-100)]
      (is (complex? small))
      (is (= 1e-100 (real-part small)))))

  (testing "Conjugate properties: z * conj(z) = |z|^2 (real)"
    (let [z (complex 3 4)
          product (complex-mul z (conjugate z))
          mag-squared (* (magnitude z) (magnitude z))]
      (is (real? product))
      (is (approx= mag-squared (real-part product)))))

  (testing "Polar/Cartesian round-trip"
    (let [z (complex 3 4)
          r (magnitude z)
          theta (phase z)
          reconstructed (complex-from-polar r theta)]
      (is (complex-approx= z reconstructed)))))

;; =============================================================================
;; Algebraic Identity Tests
;; =============================================================================

(deftest algebraic-identities-test
  (testing "Additive identity: z + 0 = z"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-add z ZERO)))))

  (testing "Multiplicative identity: z * 1 = z"
    (let [z (complex 3 4)]
      (is (complex-approx= z (complex-mul z ONE)))))

  (testing "Additive inverse: z + (-z) = 0"
    (let [z (complex 3 4)]
      (is (c/zero? (complex-add z (complex-neg z))))))

  (testing "Multiplicative inverse: z * (1/z) = 1"
    (let [z (complex 3 4)
          inverse (complex-div ONE z)]
      (is (complex-approx= ONE (complex-mul z inverse)))))

  (testing "Conjugate of conjugate: conj(conj(z)) = z"
    (let [z (complex 3 4)]
      (is (complex-approx= z (conjugate (conjugate z))))))

  (testing "Conjugate of sum: conj(z1 + z2) = conj(z1) + conj(z2)"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)]
      (is (complex-approx= (conjugate (complex-add z1 z2))
                           (complex-add (conjugate z1) (conjugate z2))))))

  (testing "Conjugate of product: conj(z1 * z2) = conj(z1) * conj(z2)"
    (let [z1 (complex 1 2)
          z2 (complex 3 4)]
      (is (complex-approx= (conjugate (complex-mul z1 z2))
                           (complex-mul (conjugate z1) (conjugate z2)))))))
