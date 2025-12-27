(ns metalmatrix.native.ffi
  "FFM (Foreign Function & Memory) utilities for Metal Matrix.

   Provides Clojure-friendly wrappers around Java 21's Foreign Function & Memory API
   for native code interop with the Accelerate framework."
  (:import (java.lang.foreign Arena MemorySegment ValueLayout MemoryLayout
                              ValueLayout$OfDouble ValueLayout$OfInt)))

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
