(ns metalmatrix.complex
  "Complex number representation and arithmetic for metalmatrix.

   Provides a Complex record type with full arithmetic support and
   integration with Clojure's core protocols for printing and equality."
  (:refer-clojure :exclude [abs zero?]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Tolerance for floating point comparisons
;; =============================================================================

(def ^:const ^:private default-tolerance 1e-12)

;; =============================================================================
;; Complex Record Definition
;; =============================================================================

(defrecord Complex [^double real ^double imag]
  Object
  (toString [_]
    (if (neg? imag)
      (format "#complex[%.6g%.6gi]" real imag)
      (format "#complex[%.6g+%.6gi]" real imag))))

;; =============================================================================
;; Print Method
;; =============================================================================

(defmethod print-method Complex [^Complex c ^java.io.Writer w]
  (.write w (.toString c)))

;; =============================================================================
;; Constructor Functions
;; =============================================================================

(defn complex
  "Create a complex number from real and imaginary parts.

   (complex 1 2) => 1+2i
   (complex 3)   => 3+0i"
  (^Complex [real]
   (->Complex (double real) 0.0))
  (^Complex [real imag]
   (->Complex (double real) (double imag))))

(defn complex-from-polar
  "Create a complex number from polar coordinates (magnitude and phase).

   z = r * e^(i*theta) = r*cos(theta) + r*sin(theta)*i

   (complex-from-polar 1 (/ Math/PI 2)) => approximately 0+1i"
  ^Complex [r theta]
  (let [r (double r)
        theta (double theta)]
    (->Complex (* r (Math/cos theta))
               (* r (Math/sin theta)))))

;; =============================================================================
;; Accessor Functions
;; =============================================================================

(defn real-part
  "Get the real component of a complex number."
  ^double [^Complex z]
  (.real z))

(defn imag-part
  "Get the imaginary component of a complex number."
  ^double [^Complex z]
  (.imag z))

(defn magnitude
  "Get the magnitude (absolute value) of a complex number.
   |z| = sqrt(real^2 + imag^2)"
  ^double [^Complex z]
  (Math/hypot (.real z) (.imag z)))

(def abs
  "Alias for magnitude."
  magnitude)

(defn phase
  "Get the phase angle (argument) of a complex number in radians.
   Returns value in range (-pi, pi]."
  ^double [^Complex z]
  (Math/atan2 (.imag z) (.real z)))

(def arg
  "Alias for phase."
  phase)

(defn conjugate
  "Return the complex conjugate (flip sign of imaginary part).
   conj(a + bi) = a - bi"
  ^Complex [^Complex z]
  (->Complex (.real z) (- (.imag z))))

;; =============================================================================
;; Arithmetic Functions
;; =============================================================================

(defn complex-add
  "Add two complex numbers.
   (a + bi) + (c + di) = (a + c) + (b + d)i"
  ^Complex [^Complex z1 ^Complex z2]
  (->Complex (+ (.real z1) (.real z2))
             (+ (.imag z1) (.imag z2))))

(defn complex-sub
  "Subtract two complex numbers.
   (a + bi) - (c + di) = (a - c) + (b - d)i"
  ^Complex [^Complex z1 ^Complex z2]
  (->Complex (- (.real z1) (.real z2))
             (- (.imag z1) (.imag z2))))

(defn complex-mul
  "Multiply two complex numbers.
   (a + bi)(c + di) = (ac - bd) + (ad + bc)i"
  ^Complex [^Complex z1 ^Complex z2]
  (let [a (.real z1)
        b (.imag z1)
        c (.real z2)
        d (.imag z2)]
    (->Complex (- (* a c) (* b d))
               (+ (* a d) (* b c)))))

(defn complex-div
  "Divide two complex numbers.
   (a + bi)/(c + di) = ((ac + bd) + (bc - ad)i) / (c^2 + d^2)"
  ^Complex [^Complex z1 ^Complex z2]
  (let [a (.real z1)
        b (.imag z1)
        c (.real z2)
        d (.imag z2)
        denom (+ (* c c) (* d d))]
    (->Complex (/ (+ (* a c) (* b d)) denom)
               (/ (- (* b c) (* a d)) denom))))

(defn complex-neg
  "Negate a complex number.
   -(a + bi) = -a - bi"
  ^Complex [^Complex z]
  (->Complex (- (.real z)) (- (.imag z))))

(defn complex-scale
  "Multiply a complex number by a scalar.
   k * (a + bi) = ka + kbi"
  ^Complex [^Complex z scalar]
  (let [k (double scalar)]
    (->Complex (* k (.real z))
               (* k (.imag z)))))

;; =============================================================================
;; Math Functions
;; =============================================================================

(defn complex-sqrt
  "Square root of a complex number.
   sqrt(z) = sqrt(|z|) * e^(i*arg(z)/2)

   For the principal square root."
  ^Complex [^Complex z]
  (let [r (magnitude z)
        theta (phase z)]
    (complex-from-polar (Math/sqrt r) (/ theta 2.0))))

(defn complex-exp
  "Exponential of a complex number.
   e^(a + bi) = e^a * (cos(b) + i*sin(b))"
  ^Complex [^Complex z]
  (let [ea (Math/exp (.real z))
        b (.imag z)]
    (->Complex (* ea (Math/cos b))
               (* ea (Math/sin b)))))

(defn complex-log
  "Natural logarithm of a complex number.
   log(z) = log(|z|) + i*arg(z)

   Returns the principal value."
  ^Complex [^Complex z]
  (->Complex (Math/log (magnitude z))
             (phase z)))

(defn complex-pow
  "Raise a complex number to a complex power.
   z^w = e^(w * log(z))

   For real exponents, pass (complex n 0) or use complex-scale for integer powers."
  ^Complex [^Complex z ^Complex w]
  (complex-exp (complex-mul w (complex-log z))))

;; =============================================================================
;; Conversion Functions
;; =============================================================================

(defn ->vector
  "Convert a complex number to a [real imag] vector."
  [^Complex z]
  [(.real z) (.imag z)])

(defn ->map
  "Convert a complex number to a {:real r :imag i} map."
  [^Complex z]
  {:real (.real z) :imag (.imag z)})

(defn from-vector
  "Create a complex number from a [real imag] vector."
  ^Complex [[r i]]
  (->Complex (double r) (double i)))

(defn from-map
  "Create a complex number from a {:real r :imag i} map."
  ^Complex [{:keys [real imag]}]
  (->Complex (double real) (double imag)))

;; =============================================================================
;; Predicate Functions
;; =============================================================================

(defn complex?
  "Check if the value is a Complex number."
  [x]
  (instance? Complex x))

(defn real?
  "Check if the imaginary part is zero (or nearly zero within tolerance)."
  ([^Complex z]
   (real? z default-tolerance))
  ([^Complex z tolerance]
   (< (Math/abs (.imag z)) (double tolerance))))

(defn imaginary?
  "Check if the real part is zero (or nearly zero within tolerance)."
  ([^Complex z]
   (imaginary? z default-tolerance))
  ([^Complex z tolerance]
   (< (Math/abs (.real z)) (double tolerance))))

(defn zero?
  "Check if both real and imaginary parts are zero (within tolerance)."
  ([^Complex z]
   (zero? z default-tolerance))
  ([^Complex z tolerance]
   (and (real? z tolerance) (imaginary? z tolerance))))

(defn complex-equals?
  "Check if two complex numbers are equal within tolerance."
  ([^Complex z1 ^Complex z2]
   (complex-equals? z1 z2 default-tolerance))
  ([^Complex z1 ^Complex z2 tolerance]
   (let [tol (double tolerance)]
     (and (< (Math/abs (- (.real z1) (.real z2))) tol)
          (< (Math/abs (- (.imag z1) (.imag z2))) tol)))))

;; =============================================================================
;; Constants
;; =============================================================================

(def ZERO
  "The complex zero: 0 + 0i"
  (->Complex 0.0 0.0))

(def ONE
  "The complex one: 1 + 0i"
  (->Complex 1.0 0.0))

(def I
  "The imaginary unit: 0 + 1i"
  (->Complex 0.0 1.0))

(def -I
  "Negative imaginary unit: 0 - 1i"
  (->Complex 0.0 -1.0))
