(ns metalmatrix.impl.type-detection
  "Automatic type detection for matrix data.

   This namespace provides functions to automatically detect the appropriate
   matrix element type based on input data. It supports detection of:
   - :double  - 64-bit double precision (default for integers, longs, doubles)
   - :float   - 32-bit single precision (when all elements are Float instances)
   - :complex - Complex numbers (when any element is a complex representation)

   Type Hierarchy (widening):
   :float < :double < :complex

   When mixed types are present, the widest type is returned:
   - Float + Double -> :double
   - Float/Double + Complex -> :complex

   Complex Number Representations:
   - 2-element vector where both are numbers: [1 2] represents 1+2i
   - Map with :real and :imag keys: {:real 1 :imag 2}
   - Instance of metalmatrix.complex/Complex record"
  (:require [metalmatrix.complex :as c]))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Complex Detection
;; =============================================================================

(defn complex-element?
  "Returns true if element is a complex number representation.

   An element is considered complex if:
   - It's a 2-element vector where both elements are numbers: [1 2] -> 1+2i
   - It's a map with :real and :imag keys: {:real 1 :imag 2}
   - It's an instance of metalmatrix.complex/Complex

   Arguments:
     element - Any value to check

   Returns: boolean

   Examples:
     (complex-element? [1 2])                ; => true (vector form)
     (complex-element? {:real 1 :imag 2})    ; => true (map form)
     (complex-element? (complex 1 2))        ; => true (Complex record)
     (complex-element? 1.0)                  ; => false
     (complex-element? [1 2 3])              ; => false (wrong length)"
  [element]
  (cond
    ;; Check for Complex record instance
    (c/complex? element)
    true

    ;; Check for 2-element vector with numeric elements
    (and (vector? element)
         (= 2 (count element))
         (number? (first element))
         (number? (second element)))
    true

    ;; Check for map with :real and :imag keys
    (and (map? element)
         (contains? element :real)
         (contains? element :imag)
         (number? (:real element))
         (number? (:imag element)))
    true

    :else
    false))

;; =============================================================================
;; Element Type Detection
;; =============================================================================

(defn detect-element-type
  "Detect the type of a single element.

   Detection Rules:
   1. If element is a complex representation -> :complex
   2. If element is a java.lang.Float instance -> :float
   3. Otherwise (integers, longs, doubles) -> :double

   Arguments:
     element - A single matrix element value

   Returns: :complex, :float, or :double

   Examples:
     (detect-element-type 1)                  ; => :double (integer)
     (detect-element-type 1.0)                ; => :double (double)
     (detect-element-type (float 1.0))        ; => :float (Float instance)
     (detect-element-type [1 2])              ; => :complex (vector form)
     (detect-element-type {:real 1 :imag 2})  ; => :complex (map form)"
  [element]
  (cond
    ;; Complex takes precedence (widest type)
    (complex-element? element)
    :complex

    ;; Check for Float instance
    (instance? Float element)
    :float

    ;; Default to double (handles Integer, Long, Double, etc.)
    :else
    :double))

;; =============================================================================
;; Type Widening
;; =============================================================================

(def ^:private type-priority
  "Type priority for widening: higher number = wider type."
  {:float   1
   :double  2
   :complex 3})

(defn- wider-type
  "Return the wider of two types."
  [t1 t2]
  (if (> (type-priority t1) (type-priority t2))
    t1
    t2))

;; =============================================================================
;; Data Type Detection
;; =============================================================================

(defn- is-complex-vector-form?
  "Check if elem is a 2-element vector with numeric elements (complex number form)."
  [elem]
  (and (vector? elem)
       (= 2 (count elem))
       (number? (first elem))
       (number? (second elem))))

(defn- is-unambiguous-complex?
  "Check if elem is unambiguously a complex representation (not structural).

   Unambiguous complex:
   - A Complex record instance
   - A map with :real and :imag keys"
  [elem]
  (or (c/complex? elem)
      (and (map? elem)
           (contains? elem :real)
           (contains? elem :imag))))

(defn- count-nesting-depth
  "Count the depth of nesting until we reach non-sequential elements.

   For [[1 2] [3 4]] -> depth is 2 (outer list, then [1 2] contains numbers)
   For [[[1 0] [2 0]] [[3 0] [4 0]]] -> depth is 3 (outer, inner, [1 0] contains numbers)

   We go all the way down to numbers, counting levels."
  [data]
  (cond
    (not (sequential? data)) 0
    (empty? data) 1
    :else
    (let [first-elem (first data)]
      (cond
        (number? first-elem) 1
        (is-unambiguous-complex? first-elem) 1
        (sequential? first-elem) (inc (count-nesting-depth first-elem))
        :else 1))))

(defn- extract-at-depth
  "Extract all elements at a given depth in the nested structure.
   Depth 1 means the immediate children of data.
   Depth 2 means the grandchildren, etc."
  [data depth]
  (cond
    (not (sequential? data)) [data]
    (= depth 1) (vec data)
    :else (vec (mapcat #(extract-at-depth % (dec depth)) data))))

(defn- analyze-structure
  "Analyze the structure to determine the element type.

   The key insight for distinguishing:
   - [[1 2] [3 4]] (2x2 double matrix):
     - Depth 2: level 1 = rows, level 2 = numbers
     - Elements at depth 2 are numbers: 1, 2, 3, 4

   - [[[1 0] [2 0]] [[3 0] [4 0]]] (2x2 complex matrix):
     - Depth 3: level 1 = rows, level 2 = complex elements, level 3 = [real imag]
     - Elements at depth 2 are [1 0], [2 0], etc. (complex vectors)
     - Elements at depth 3 are numbers

   Strategy:
   1. Count nesting depth to numbers
   2. For depth >= 3, check if elements at depth-1 are uniformly 2-element numeric vectors
      If so, those are complex numbers
   3. Otherwise, flatten to numbers

   Returns a map with:
   - :leaf-elements - flat sequence of all leaf elements
   - :has-complex-vectors? - true if leaves are 2-element numeric vectors"
  [data]
  (cond
    ;; Single element (not a collection)
    (not (sequential? data))
    {:leaf-elements [data]
     :has-complex-vectors? (is-complex-vector-form? data)}

    ;; Empty collection
    (empty? data)
    {:leaf-elements []
     :has-complex-vectors? false}

    :else
    (let [depth (count-nesting-depth data)]
      (cond
        ;; Depth 1: data directly contains elements (numbers, Complex, maps)
        (= depth 1)
        (let [first-elem (first data)]
          (cond
            (number? first-elem)
            {:leaf-elements (vec data)
             :has-complex-vectors? false}

            (c/complex? first-elem)
            {:leaf-elements (vec data)
             :has-complex-vectors? false}

            (and (map? first-elem)
                 (contains? first-elem :real)
                 (contains? first-elem :imag))
            {:leaf-elements (vec data)
             :has-complex-vectors? false}

            :else
            {:leaf-elements (vec data)
             :has-complex-vectors? false}))

        ;; Depth 2: e.g., [[1 2] [3 4]]
        ;; Elements at depth 2 are numbers, so this is a double/float matrix
        (= depth 2)
        {:leaf-elements (extract-at-depth data 2)
         :has-complex-vectors? false}

        ;; Depth >= 3: e.g., [[[1 0] [2 0]] [[3 0] [4 0]]]
        ;; Check elements at depth-1 to see if they're 2-element numeric vectors
        :else
        (let [penultimate-elements (extract-at-depth data (dec depth))]
          (if (every? is-complex-vector-form? penultimate-elements)
            ;; All are 2-element numeric vectors -> complex
            {:leaf-elements penultimate-elements
             :has-complex-vectors? true}
            ;; Otherwise, flatten all the way to numbers
            {:leaf-elements (extract-at-depth data depth)
             :has-complex-vectors? false}))))))

(defn detect-data-type
  "Detect the type for nested matrix data.

   Scans all elements and returns the widest type needed.
   Uses type widening rules:
   - If any element is complex -> :complex
   - Else if all elements are Float instances -> :float
   - Otherwise -> :double

   Arguments:
     data - Nested vectors/sequences of matrix data

   Returns: :complex, :float, or :double

   Examples:
     ;; Double data (default)
     (detect-data-type [[1 2] [3 4]])         ; => :double (integers)
     (detect-data-type [[1.0 2.0] [3.0 4.0]]) ; => :double (doubles)

     ;; Float data (requires all Float instances)
     (detect-data-type [[(float 1) (float 2)]
                        [(float 3) (float 4)]]) ; => :float

     ;; Complex data (any complex element triggers this)
     (detect-data-type [[[1 0] [2 0]]
                        [[3 0] [4 0]]])         ; => :complex

     ;; Mixed data uses widest type
     (detect-data-type [[(float 1) 2.0]])       ; => :double (float + double)"
  [data]
  (let [{:keys [leaf-elements has-complex-vectors?]} (analyze-structure data)]
    (cond
      ;; Empty data -> default to double
      (empty? leaf-elements)
      :double

      ;; If we detected complex vector form [r i], it's complex
      has-complex-vectors?
      :complex

      ;; Otherwise, check all elements and find the widest type
      :else
      (reduce (fn [acc-type elem]
                (let [elem-type (detect-element-type elem)]
                  (wider-type acc-type elem-type)))
              :float  ;; Start with narrowest type
              leaf-elements))))
