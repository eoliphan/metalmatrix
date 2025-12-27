(ns metalmatrix.native.ffi
  "FFM (Foreign Function & Memory) utilities for Metal Matrix.

   Provides Clojure-friendly wrappers around Java 21's Foreign Function & Memory API
   for native code interop with the Accelerate framework."
  (:import (java.lang.foreign Arena MemorySegment ValueLayout MemoryLayout
                              ValueLayout$OfDouble ValueLayout$OfInt ValueLayout$OfFloat)))

(set! *warn-on-reflection* true)

;; =============================================================================
;; Arena Helpers
;; =============================================================================

(defmacro with-arena
  "Execute body with a confined arena bound to the given symbol.
   The arena is automatically closed when the body exits (try-with-resources pattern).

   Example:
     (with-arena [arena]
       (let [seg (allocate-doubles arena [1.0 2.0 3.0])]
         (segment-get-double seg 0)))"
  [[arena-sym] & body]
  `(with-open [~arena-sym (Arena/ofConfined)]
     ~@body))

(defn create-shared-arena
  "Create a shared arena that can be accessed from multiple threads.
   The caller is responsible for closing the arena when done.

   Returns: Arena"
  ^Arena []
  (Arena/ofShared))

(defn global-arena
  "Returns the global arena. Memory allocated in this arena is never deallocated.
   Use sparingly for truly global/permanent allocations.

   Returns: Arena"
  ^Arena []
  (Arena/global))

;; =============================================================================
;; Memory Segment Utilities
;; =============================================================================

(def ^:private ^ValueLayout$OfDouble double-layout
  "The memory layout for a 64-bit double value."
  ValueLayout/JAVA_DOUBLE)

(def ^:private double-size
  "Size in bytes of a double value."
  (.byteSize double-layout))

(defn allocate-doubles
  "Allocate a memory segment for n doubles in the given arena.

   Arguments:
     arena - The arena to allocate in
     n     - Number of doubles to allocate space for

   Returns: MemorySegment"
  ^MemorySegment [^Arena arena ^long n]
  (.allocate arena (long (* n double-size)) (long (.byteAlignment double-layout))))

(defn segment-get-double
  "Get the double value at the given index in the memory segment.

   Arguments:
     segment - The memory segment
     index   - Zero-based index into the double array

   Returns: double"
  ^double [^MemorySegment segment ^long index]
  (.getAtIndex segment double-layout index))

(defn segment-set-double!
  "Set the double value at the given index in the memory segment.

   Arguments:
     segment - The memory segment
     index   - Zero-based index into the double array
     value   - The double value to set

   Returns: nil"
  [^MemorySegment segment ^long index ^double value]
  (.setAtIndex segment double-layout index value)
  nil)

(defn doubles->segment
  "Create a MemorySegment from a Clojure sequence of doubles.

   Arguments:
     arena  - The arena to allocate in
     doubles - A sequence of numbers (will be coerced to doubles)

   Returns: MemorySegment containing the doubles"
  ^MemorySegment [^Arena arena doubles]
  (let [arr (double-array doubles)]
    (.allocateFrom arena double-layout arr)))

(defn segment->doubles
  "Extract a MemorySegment to a Clojure vector of doubles.

   Arguments:
     segment - The memory segment containing doubles

   Returns: A Clojure vector of doubles"
  [^MemorySegment segment]
  (let [size (.byteSize segment)
        n (quot size double-size)]
    (mapv #(segment-get-double segment %) (range n))))

(defn segment->double-array
  "Extract a MemorySegment to a Java double array.
   More efficient than segment->doubles for large arrays.

   Arguments:
     segment - The memory segment containing doubles

   Returns: double[]"
  ^doubles [^MemorySegment segment]
  (.toArray segment double-layout))

;; =============================================================================
;; Integer Memory Segment Utilities
;; =============================================================================

(def ^:private ^ValueLayout$OfInt int-layout
  "The memory layout for a 32-bit int value."
  ValueLayout/JAVA_INT)

(def ^:private int-size
  "Size in bytes of an int value."
  (.byteSize int-layout))

(defn allocate-int
  "Allocate a memory segment for a single int in the given arena.
   Optionally initialize with a value.

   Arguments:
     arena - The arena to allocate in
     value - (optional) Initial int value

   Returns: MemorySegment"
  (^MemorySegment [^Arena arena]
   (.allocate arena (long int-size) (long (.byteAlignment int-layout))))
  (^MemorySegment [^Arena arena ^long value]
   (.allocateFrom arena ^ValueLayout$OfInt int-layout (int value))))

(defn allocate-ints
  "Allocate a memory segment for n ints in the given arena.

   Arguments:
     arena - The arena to allocate in
     n     - Number of ints to allocate space for

   Returns: MemorySegment"
  ^MemorySegment [^Arena arena ^long n]
  (.allocate arena (long (* n int-size)) (long (.byteAlignment int-layout))))

(defn segment-get-int
  "Get the int value at the given index in the memory segment.

   Arguments:
     segment - The memory segment
     index   - Zero-based index into the int array

   Returns: int"
  ^long [^MemorySegment segment ^long index]
  (.getAtIndex segment int-layout index))

(defn segment-set-int!
  "Set the int value at the given index in the memory segment.

   Arguments:
     segment - The memory segment
     index   - Zero-based index into the int array
     value   - The int value to set

   Returns: nil"
  [^MemorySegment segment ^long index ^long value]
  (.setAtIndex segment int-layout index (int value))
  nil)

(defn ints->segment
  "Create a MemorySegment from a Clojure sequence of ints.

   Arguments:
     arena - The arena to allocate in
     ints  - A sequence of integers

   Returns: MemorySegment containing the ints"
  ^MemorySegment [^Arena arena ints]
  (let [arr (int-array ints)]
    (.allocateFrom arena int-layout arr)))

(defn segment->int-array
  "Extract a MemorySegment to a Java int array.

   Arguments:
     segment - The memory segment containing ints

   Returns: int[]"
  ^ints [^MemorySegment segment]
  (.toArray segment int-layout))

;; =============================================================================
;; Float Memory Segment Utilities
;; =============================================================================

(def ^:private ^ValueLayout$OfFloat float-layout
  "The memory layout for a 32-bit float value."
  ValueLayout/JAVA_FLOAT)

(def ^:private float-size
  "Size in bytes of a float value."
  (.byteSize float-layout))

(defn allocate-floats
  "Allocate a memory segment for n floats in the given arena.

   Arguments:
     arena - The arena to allocate in
     n     - Number of floats to allocate space for

   Returns: MemorySegment"
  ^MemorySegment [^Arena arena ^long n]
  (.allocate arena (long (* n float-size)) (long (.byteAlignment float-layout))))

(defn segment-get-float
  "Get the float value at the given index in the memory segment.

   Arguments:
     segment - The memory segment
     index   - Zero-based index into the float array

   Returns: float (boxed, since Clojure doesn't support primitive float returns)"
  [^MemorySegment segment ^long index]
  (.getAtIndex segment float-layout index))

(defn segment-set-float!
  "Set the float value at the given index in the memory segment.

   Arguments:
     segment - The memory segment
     index   - Zero-based index into the float array
     value   - The float value to set (will be coerced to float)

   Returns: nil"
  [^MemorySegment segment ^long index value]
  (.setAtIndex segment float-layout index (float value))
  nil)

(defn floats->segment
  "Create a MemorySegment from a Clojure sequence of floats.

   Arguments:
     arena  - The arena to allocate in
     floats - A sequence of numbers (will be coerced to floats)

   Returns: MemorySegment containing the floats"
  ^MemorySegment [^Arena arena floats]
  (let [arr (float-array floats)]
    (.allocateFrom arena float-layout arr)))

(defn segment->floats
  "Extract a MemorySegment to a Clojure vector of floats.

   Arguments:
     segment - The memory segment containing floats

   Returns: A Clojure vector of floats"
  [^MemorySegment segment]
  (let [size (.byteSize segment)
        n (quot size float-size)]
    (mapv #(segment-get-float segment %) (range n))))

(defn segment->float-array
  "Extract a MemorySegment to a Java float array.
   More efficient than segment->floats for large arrays.

   Arguments:
     segment - The memory segment containing floats

   Returns: float[]"
  ^floats [^MemorySegment segment]
  (.toArray segment float-layout))

;; =============================================================================
;; Complex Number Memory Segment Utilities (Interleaved Real/Imag)
;; =============================================================================

(defn allocate-complex-doubles
  "Allocate a memory segment for n complex numbers in the given arena.
   Each complex number requires 2 doubles (interleaved real/imag format).

   Arguments:
     arena - The arena to allocate in
     n     - Number of complex numbers to allocate space for

   Returns: MemorySegment with space for 2*n doubles"
  ^MemorySegment [^Arena arena ^long n]
  (allocate-doubles arena (* 2 n)))

(defn complex-segment-get-real
  "Get the real part of the complex value at the given index in the memory segment.
   The index is the logical complex number index (not the double index).

   Arguments:
     segment - The memory segment with interleaved complex doubles
     index   - Zero-based index into the complex array

   Returns: double (real part)"
  ^double [^MemorySegment segment ^long index]
  (.getAtIndex segment double-layout (* 2 index)))

(defn complex-segment-get-imag
  "Get the imaginary part of the complex value at the given index in the memory segment.
   The index is the logical complex number index (not the double index).

   Arguments:
     segment - The memory segment with interleaved complex doubles
     index   - Zero-based index into the complex array

   Returns: double (imaginary part)"
  ^double [^MemorySegment segment ^long index]
  (.getAtIndex segment double-layout (inc (* 2 index))))

(defn complex-segment-get
  "Get the complex value at the given index as a [real imag] vector.
   The index is the logical complex number index (not the double index).

   Arguments:
     segment - The memory segment with interleaved complex doubles
     index   - Zero-based index into the complex array

   Returns: [real imag] vector"
  [^MemorySegment segment ^long index]
  [(complex-segment-get-real segment index)
   (complex-segment-get-imag segment index)])

(defn complex-segment-set!
  "Set the complex value at the given index in the memory segment.
   The index is the logical complex number index (not the double index).

   Arguments:
     segment - The memory segment with interleaved complex doubles
     index   - Zero-based index into the complex array
     real    - The real part of the complex value
     imag    - The imaginary part of the complex value

   Returns: nil"
  [^MemorySegment segment ^long index ^double real ^double imag]
  (let [real-idx (* 2 index)
        imag-idx (inc real-idx)]
    (.setAtIndex segment double-layout real-idx real)
    (.setAtIndex segment double-layout imag-idx imag)
    nil))

(defn complex-doubles->segment
  "Create a MemorySegment from a Clojure sequence of complex numbers.
   Each complex number can be a [real imag] vector or {:real r :imag i} map.

   Arguments:
     arena   - The arena to allocate in
     complex - A sequence of complex numbers

   Returns: MemorySegment containing interleaved real/imag doubles"
  ^MemorySegment [^Arena arena complex]
  (let [n (count complex)
        arr (double-array (* 2 n))]
    (doseq [[i c] (map-indexed vector complex)]
      (let [[real imag] (if (map? c)
                          [(:real c) (:imag c)]
                          c)]
        (aset arr (* 2 i) (double real))
        (aset arr (inc (* 2 i)) (double imag))))
    (.allocateFrom arena double-layout arr)))

(defn segment->complex-doubles
  "Extract a MemorySegment to a Clojure vector of [real imag] pairs.

   Arguments:
     segment - The memory segment containing interleaved complex doubles

   Returns: A Clojure vector of [real imag] vectors"
  [^MemorySegment segment]
  (let [size (.byteSize segment)
        n (quot (quot size double-size) 2)]  ; n complex numbers
    (mapv #(complex-segment-get segment %) (range n))))
