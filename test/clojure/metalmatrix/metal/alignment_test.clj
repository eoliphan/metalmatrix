(ns metalmatrix.metal.alignment-test
  "Tests for Metal matrix size optimization and alignment utilities.

   Tests alignment calculations, padded matrix operations, transparent padding
   wrappers, and performance helper functions. All GPU tests skip gracefully
   if Metal is not available."
  (:require [clojure.test :refer [deftest testing is use-fixtures]]
            [metalmatrix.metal.alignment :as align]
            [metalmatrix.metal.mps :as mps]
            [metalmatrix.metal.memory :as memory]
            [metalmatrix.impl.metal :as metal])
  (:import [mm.metal MetalDevice MPSMatrix]
           [java.lang.foreign MemorySegment]))

;; =============================================================================
;; Test Fixtures
;; =============================================================================

(def ^:dynamic *device* nil)
(def ^:dynamic *queue* nil)

(defn with-metal-device
  "Test fixture that creates a Metal device and queue for tests that need it.
   Skips tests if Metal is not available."
  [f]
  (if (MetalDevice/isMetalAvailable)
    (binding [*device* (MetalDevice/getDefaultDevice)
              *queue* (MetalDevice/createCommandQueue (MetalDevice/getDefaultDevice))]
      (f))
    (do
      (println "SKIPPING alignment tests - Metal not available on this system")
      (f))))

(use-fixtures :once with-metal-device)

;; =============================================================================
;; Constants Tests
;; =============================================================================

(deftest constants-test
  (testing "Alignment constants have expected values"
    (is (= 8 align/simd-width) "SIMD width should be 8 for float32")
    (is (= 256 align/row-alignment) "Row alignment should be 256 bytes")
    (is (= 64 align/cache-line-size) "Cache line size should be 64 bytes")
    (is (= 4 align/float-size) "Float size should be 4 bytes")))

(deftest auto-pad-threshold-test
  (testing "Auto-pad threshold default value"
    (is (= [64 64] align/*auto-pad-threshold*)
        "Default threshold should be 64x64"))

  (testing "Auto-pad threshold can be rebound"
    (binding [align/*auto-pad-threshold* [32 32]]
      (is (= [32 32] align/*auto-pad-threshold*)))))

;; =============================================================================
;; Size Calculation Tests
;; =============================================================================

(deftest align-to-test
  (testing "align-to rounds up correctly"
    (is (= 8 (align/align-to 1 8)) "1 aligned to 8 = 8")
    (is (= 8 (align/align-to 7 8)) "7 aligned to 8 = 8")
    (is (= 8 (align/align-to 8 8)) "8 aligned to 8 = 8")
    (is (= 16 (align/align-to 9 8)) "9 aligned to 8 = 16")
    (is (= 256 (align/align-to 100 256)) "100 aligned to 256 = 256")
    (is (= 256 (align/align-to 256 256)) "256 aligned to 256 = 256")
    (is (= 512 (align/align-to 257 256)) "257 aligned to 256 = 512")))

(deftest optimal-rows-test
  (testing "optimal-rows returns multiples of simd-width"
    (is (= 8 (align/optimal-rows 1)) "1 row -> 8")
    (is (= 8 (align/optimal-rows 7)) "7 rows -> 8")
    (is (= 8 (align/optimal-rows 8)) "8 rows -> 8")
    (is (= 16 (align/optimal-rows 9)) "9 rows -> 16")
    (is (= 16 (align/optimal-rows 16)) "16 rows -> 16")
    (is (= 24 (align/optimal-rows 17)) "17 rows -> 24")
    (is (= 128 (align/optimal-rows 127)) "127 rows -> 128")))

(deftest optimal-cols-test
  (testing "optimal-cols returns multiples of simd-width"
    (is (= 8 (align/optimal-cols 1)) "1 col -> 8")
    (is (= 8 (align/optimal-cols 8)) "8 cols -> 8")
    (is (= 16 (align/optimal-cols 9)) "9 cols -> 16")
    (is (= 64 (align/optimal-cols 63)) "63 cols -> 64")))

(deftest optimal-rowbytes-test
  (testing "optimal-rowbytes returns 256-byte aligned values"
    ;; 1 col = 4 bytes, aligned to 256
    (is (= 256 (align/optimal-rowbytes 1)) "1 col -> 256 bytes")
    ;; 64 cols = 256 bytes, already aligned
    (is (= 256 (align/optimal-rowbytes 64)) "64 cols -> 256 bytes")
    ;; 65 cols = 260 bytes, aligned to 512
    (is (= 512 (align/optimal-rowbytes 65)) "65 cols -> 512 bytes")
    ;; 100 cols = 400 bytes, aligned to 512
    (is (= 512 (align/optimal-rowbytes 100)) "100 cols -> 512 bytes")
    ;; 128 cols = 512 bytes, already aligned
    (is (= 512 (align/optimal-rowbytes 128)) "128 cols -> 512 bytes")))

(deftest optimal-dimensions-test
  (testing "optimal-dimensions returns complete dimension info"
    (let [dims (align/optimal-dimensions 31 47)]
      (is (= 32 (:rows dims)) "31 rows padded to 32")
      (is (= 48 (:cols dims)) "47 cols padded to 48")
      (is (= 256 (:row-bytes dims)) "48*4=192 bytes, aligned to 256")
      (is (= 31 (:original-rows dims)) "Original rows preserved")
      (is (= 47 (:original-cols dims)) "Original cols preserved")))

  (testing "Already-aligned dimensions"
    (let [dims (align/optimal-dimensions 64 64)]
      (is (= 64 (:rows dims)) "64 rows stays 64")
      (is (= 64 (:cols dims)) "64 cols stays 64")
      (is (= 256 (:row-bytes dims)) "64*4=256 bytes, already aligned")
      (is (= 64 (:original-rows dims)))
      (is (= 64 (:original-cols dims)))))

  (testing "Edge case: 1x1 matrix"
    (let [dims (align/optimal-dimensions 1 1)]
      (is (= 8 (:rows dims)) "1 row padded to 8")
      (is (= 8 (:cols dims)) "1 col padded to 8")
      (is (= 256 (:row-bytes dims)) "8*4=32 bytes, aligned to 256")
      (is (= 1 (:original-rows dims)))
      (is (= 1 (:original-cols dims)))))

  (testing "Edge case: prime dimensions"
    (let [dims (align/optimal-dimensions 97 101)]
      (is (= 104 (:rows dims)) "97 padded to 104 (13*8)")
      (is (= 104 (:cols dims)) "101 padded to 104 (13*8)")
      (is (= 512 (:row-bytes dims)) "104*4=416 bytes, aligned to 512"))))

(deftest padding-needed-test
  (testing "padding-needed? detects unaligned dimensions"
    (is (align/padding-needed? 31 47) "31x47 needs padding")
    (is (align/padding-needed? 1 1) "1x1 needs padding")
    (is (align/padding-needed? 8 9) "8x9 needs padding (cols)")
    (is (align/padding-needed? 9 8) "9x8 needs padding (rows)"))

  (testing "padding-needed? returns false for aligned dimensions"
    (is (not (align/padding-needed? 8 8)) "8x8 doesn't need padding")
    (is (not (align/padding-needed? 64 64)) "64x64 doesn't need padding")
    (is (not (align/padding-needed? 128 128)) "128x128 doesn't need padding")))

;; =============================================================================
;; Alignment Check Tests
;; =============================================================================

(deftest is-aligned-test
  (testing "is-aligned? checks all alignment criteria"
    (is (align/is-aligned? 8 8 256) "8x8 with 256 bytes is aligned")
    (is (align/is-aligned? 64 64 256) "64x64 with 256 bytes is aligned")
    (is (align/is-aligned? 128 128 512) "128x128 with 512 bytes is aligned")
    (is (not (align/is-aligned? 7 8 256)) "7 rows not aligned")
    (is (not (align/is-aligned? 8 7 256)) "7 cols not aligned")
    (is (not (align/is-aligned? 8 8 200)) "200 bytes not aligned")))

(deftest alignment-penalty-test
  (testing "alignment-penalty returns 0.0 for perfect alignment"
    (is (= 0.0 (align/alignment-penalty 8 8 256)))
    (is (= 0.0 (align/alignment-penalty 64 64 256)))
    (is (= 0.0 (align/alignment-penalty 128 128 512))))

  (testing "alignment-penalty returns non-zero for misalignment"
    (is (> (align/alignment-penalty 7 8 256) 0.0) "Row misalignment")
    (is (> (align/alignment-penalty 8 7 256) 0.0) "Col misalignment")
    (is (> (align/alignment-penalty 8 8 200) 0.0) "Byte misalignment")
    (is (> (align/alignment-penalty 31 47 200) 0.0) "Multiple misalignments"))

  (testing "alignment-penalty is bounded 0.0 to 1.0"
    (is (<= 0.0 (align/alignment-penalty 1 1 4) 1.0))
    (is (<= 0.0 (align/alignment-penalty 31 47 200) 1.0))))

(deftest should-pad-test
  (testing "should-pad? returns true for large unaligned matrices"
    (is (align/should-pad? 100 100) "100x100 should be padded")
    (is (align/should-pad? 127 255) "127x255 should be padded"))

  (testing "should-pad? returns false for small matrices"
    (is (not (align/should-pad? 10 10)) "10x10 too small")
    (is (not (align/should-pad? 32 32)) "32x32 below threshold"))

  (testing "should-pad? returns false for already aligned"
    ;; Even if large, if already aligned, some implementations might skip
    ;; But our implementation checks padding-needed? first
    (is (not (align/should-pad? 64 64)) "64x64 already aligned"))

  (testing "should-pad? respects rebound threshold"
    (binding [align/*auto-pad-threshold* [16 16]]
      (is (align/should-pad? 17 17) "17x17 above threshold")
      (is (not (align/should-pad? 15 15)) "15x15 below threshold"))))

;; =============================================================================
;; Padded Data Operations Tests
;; =============================================================================

(deftest copy-with-padding-test
  (testing "copy-with-padding adds correct stride"
    ;; Source: 3x3 matrix flattened
    (let [src (float-array [1 2 3  4 5 6  7 8 9])
          ;; Destination has 256-byte rows = 64 floats per row
          result (align/copy-with-padding src 3 3 256)]
      ;; Result should have 3 * 64 = 192 floats
      (is (= 192 (alength result)))
      ;; Check first row
      (is (= 1.0 (aget result 0)))
      (is (= 2.0 (aget result 1)))
      (is (= 3.0 (aget result 2)))
      ;; Padding should be zeros
      (is (= 0.0 (aget result 3)))
      (is (= 0.0 (aget result 63)))
      ;; Check second row starts at offset 64
      (is (= 4.0 (aget result 64)))
      (is (= 5.0 (aget result 65)))
      (is (= 6.0 (aget result 66))))))

(deftest copy-without-padding-test
  (testing "copy-without-padding extracts original data"
    ;; Create padded array (3 rows, 64 floats per row)
    (let [padded (float-array 192)]
      ;; Fill with data at correct positions
      (aset padded 0 1.0) (aset padded 1 2.0) (aset padded 2 3.0)
      (aset padded 64 4.0) (aset padded 65 5.0) (aset padded 66 6.0)
      (aset padded 128 7.0) (aset padded 129 8.0) (aset padded 130 9.0)
      (let [result (align/copy-without-padding padded 3 3 256)]
        (is (= 9 (alength result)))
        (is (= [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0]
               (vec result)))))))

(deftest pad-unpad-roundtrip-test
  (testing "pad-data and unpad-data round-trip preserves data"
    (let [original [[1.0 2.0 3.0]
                    [4.0 5.0 6.0]
                    [7.0 8.0 9.0]]
          padded (align/pad-data original)
          unpadded (align/unpad-data (:data padded)
                                     (:original-rows padded)
                                     (:original-cols padded))]
      (is (= original unpadded) "Data should survive round-trip")))

  (testing "pad-data preserves metadata"
    (let [original [[1 2 3] [4 5 6]]
          padded (align/pad-data original)]
      (is (= 2 (:original-rows padded)))
      (is (= 3 (:original-cols padded)))
      (is (= 8 (:rows padded)) "2 rows padded to 8")
      (is (= 8 (:cols padded)) "3 cols padded to 8")))

  (testing "Round-trip with prime dimensions"
    (let [original (vec (for [r (range 7)]
                          (vec (for [c (range 11)]
                                 (double (+ (* r 11) c))))))
          padded (align/pad-data original)
          unpadded (align/unpad-data (:data padded)
                                     (:original-rows padded)
                                     (:original-cols padded))]
      (is (= original unpadded))))

  (testing "Round-trip with 1x1 matrix"
    (let [original [[42.0]]
          padded (align/pad-data original)
          unpadded (align/unpad-data (:data padded) 1 1)]
      (is (= original unpadded)))))

;; =============================================================================
;; GPU Tests (require Metal)
;; =============================================================================

(deftest create-padded-buffer-test
  (when *device*
    (testing "create-padded-buffer creates properly sized buffer"
      (let [result (align/create-padded-buffer *device* 31 47)]
        (is (instance? MemorySegment (:buffer result)))
        (is (= 32 (:rows result)))
        (is (= 48 (:cols result)))
        (is (= 256 (:row-bytes result)))
        (is (= 31 (:original-rows result)))
        (is (= 47 (:original-cols result)))))))

(deftest create-padded-matrix-test
  (when *device*
    (testing "create-padded-matrix creates MPS matrix with padding"
      (let [result (align/create-padded-matrix 10 15 {:device *device*})]
        (is (instance? MemorySegment (:buffer result)))
        (is (instance? MemorySegment (:mps-matrix result)))
        (is (= 16 (:rows result)) "10 rows padded to 16")
        (is (= 16 (:cols result)) "15 cols padded to 16")
        (is (= 10 (:original-rows result)))
        (is (= 15 (:original-cols result)))))))

;; =============================================================================
;; MetalMatrix Alignment Tests
;; =============================================================================

(deftest metal-matrix-padding-test
  (when *device*
    (testing "MetalMatrix uses optimal padding by default"
      (let [data [[1 2 3] [4 5 6]]
            m (metal/->metal-matrix data :device *device*)]
        ;; Logical dimensions
        (is (= [2 3] (metal/shape m)) "Shape returns original dims")
        (is (= 6 (metal/element-count m)) "Element count is logical")
        ;; Padded dimensions
        (is (= [8 8] (metal/padded-shape m)) "Padded shape is aligned")
        (is (= 64 (metal/padded-element-count m))
            "Padded count includes padding")
        ;; Data round-trip
        (is (= [[1.0 2.0 3.0] [4.0 5.0 6.0]]
               (metal/matrix->nested-vectors m))
            "Data preserved through padding")))

    (testing "MetalMatrix can disable padding"
      (let [data [[1 2 3] [4 5 6]]
            m (metal/->metal-matrix data :device *device* :align? false)]
        (is (= [2 3] (metal/shape m)))
        ;; Without alignment, padded shape equals original
        ;; (row-bytes still aligned to 256 by MPS though)
        (is (= 2 (first (metal/padded-shape m)))
            "No row padding when disabled")))))

(deftest metal-matrix-zeros-padding-test
  (when *device*
    (testing "zeros creates padded matrix"
      (let [m (metal/zeros 5 7 :device *device*)]
        (is (= [5 7] (metal/shape m)))
        (is (= [8 8] (metal/padded-shape m)))
        ;; All elements should be zero
        (let [data (metal/matrix->nested-vectors m)]
          (is (every? (fn [row]
                        (every? #(= 0.0 %) row))
                      data)))))

    (testing "zeros without alignment"
      (let [m (metal/zeros 5 7 :device *device* :align? false)]
        (is (= [5 7] (metal/shape m)))
        (is (= 5 (first (metal/padded-shape m))))))))

(deftest metal-matrix-ones-padding-test
  (when *device*
    (testing "ones creates padded matrix with ones in logical area"
      (let [m (metal/ones 3 5 :device *device*)]
        (is (= [3 5] (metal/shape m)))
        (is (= [8 8] (metal/padded-shape m)))
        ;; Logical elements should be 1.0
        (let [data (metal/matrix->nested-vectors m)]
          (is (every? (fn [row]
                        (every? #(= 1.0 %) row))
                      data)))))))

(deftest metal-matrix-identity-padding-test
  (when *device*
    (testing "identity-matrix creates padded identity"
      (let [m (metal/identity-matrix 5 :device *device*)]
        (is (= [5 5] (metal/shape m)))
        (is (= [8 8] (metal/padded-shape m)))
        ;; Check diagonal
        (let [data (metal/matrix->nested-vectors m)]
          (doseq [i (range 5)]
            (is (= 1.0 (get-in data [i i]))
                (str "Diagonal at " i " should be 1.0"))
            (doseq [j (range 5)]
              (when (not= i j)
                (is (= 0.0 (get-in data [i j]))
                    (str "Off-diagonal at " i "," j " should be 0.0"))))))))))

(deftest metal-matrix-mget-mset-with-padding-test
  (when *device*
    (testing "mget/mset work correctly with padded matrices"
      (let [m (metal/zeros 5 7 :device *device*)]
        ;; Set a value
        (metal/mset! m 3 4 42.0)
        ;; Read it back
        (is (= 42.0 (metal/mget m 3 4)))
        ;; Other values should still be zero
        (is (= 0.0 (metal/mget m 0 0)))
        (is (= 0.0 (metal/mget m 4 6)))))))

;; =============================================================================
;; Padded Operations Tests
;; =============================================================================

(deftest padded-add-test
  (testing "padded-add performs element-wise addition"
    (let [a [[1 2] [3 4]]
          b [[5 6] [7 8]]
          result (align/padded-add a b)]
      (is (= [[6.0 8.0] [10.0 12.0]] result)))))

(deftest padded-scale-test
  (testing "padded-scale multiplies by scalar"
    (let [m [[1 2] [3 4]]
          result (align/padded-scale 2.0 m)]
      (is (= [[2.0 4.0] [6.0 8.0]] result)))))

(deftest padded-mmul-test
  (when (and *device* *queue*)
    (testing "padded-mmul produces correct results"
      (let [a [[1 2 3] [4 5 6]]
            b [[7 8] [9 10] [11 12]]
            result (align/padded-mmul *device* *queue* a b)]
        ;; Expected: [[1*7+2*9+3*11, 1*8+2*10+3*12], [4*7+5*9+6*11, 4*8+5*10+6*12]]
        ;;         = [[58, 64], [139, 154]]
        (is (= 2 (count result)) "Result has 2 rows")
        (is (= 2 (count (first result))) "Result has 2 cols")
        ;; Check with tolerance for float precision
        (is (< (Math/abs (- 58.0 (get-in result [0 0]))) 0.01))
        (is (< (Math/abs (- 64.0 (get-in result [0 1]))) 0.01))
        (is (< (Math/abs (- 139.0 (get-in result [1 0]))) 0.01))
        (is (< (Math/abs (- 154.0 (get-in result [1 1]))) 0.01))))

    (testing "padded-mmul works with small matrices (no padding)"
      (binding [align/*auto-pad-threshold* [1000 1000]]
        ;; Force all matrices to be "small"
        (let [a [[1 2] [3 4]]
              b [[5 6] [7 8]]
              result (align/padded-mmul *device* *queue* a b)]
          ;; Expected: [[19, 22], [43, 50]]
          (is (< (Math/abs (- 19.0 (get-in result [0 0]))) 0.01))
          (is (< (Math/abs (- 22.0 (get-in result [0 1]))) 0.01))
          (is (< (Math/abs (- 43.0 (get-in result [1 0]))) 0.01))
          (is (< (Math/abs (- 50.0 (get-in result [1 1]))) 0.01)))))))

;; =============================================================================
;; Utility Function Tests
;; =============================================================================

(deftest dimensions-info-test
  (testing "dimensions-info provides complete analysis"
    (let [info (align/dimensions-info 31 47)]
      (is (= {:rows 31 :cols 47} (:original info)))
      (is (= 32 (get-in info [:optimal :rows])))
      (is (= 48 (get-in info [:optimal :cols])))
      (is (= 256 (get-in info [:optimal :row-bytes])))
      (is (:needs-padding? info))
      (is (> (:penalty info) 0.0))
      (is (= 1 (get-in info [:padding-overhead :extra-rows])))
      (is (= 1 (get-in info [:padding-overhead :extra-cols]))))))

(deftest suggest-dimensions-test
  (testing "suggest-dimensions returns aligned dimensions"
    (let [dims (align/suggest-dimensions 1000)]
      (is (zero? (rem (:rows dims) align/simd-width)))
      (is (zero? (rem (:cols dims) align/simd-width)))
      (is (zero? (rem (:row-bytes dims) align/row-alignment)))))

  (testing "suggest-dimensions respects aspect ratio"
    (let [dims (align/suggest-dimensions 1000 2.0)]
      ;; With 2:1 ratio, rows should be ~2x cols
      (is (> (:rows dims) (:cols dims))))))

;; =============================================================================
;; Edge Case Tests
;; =============================================================================

(deftest edge-cases-test
  (testing "1x1 matrix handling"
    (let [dims (align/optimal-dimensions 1 1)]
      (is (= 8 (:rows dims)))
      (is (= 8 (:cols dims)))
      (is (= 256 (:row-bytes dims)))))

  (testing "Prime number dimensions"
    (let [dims (align/optimal-dimensions 97 101)]
      (is (zero? (rem (:rows dims) align/simd-width)))
      (is (zero? (rem (:cols dims) align/simd-width)))
      (is (zero? (rem (:row-bytes dims) align/row-alignment)))))

  (testing "Already-optimal dimensions stay the same"
    (let [dims (align/optimal-dimensions 64 64)]
      (is (= 64 (:rows dims)))
      (is (= 64 (:cols dims)))
      (is (= (:rows dims) (:original-rows dims)))
      (is (= (:cols dims) (:original-cols dims)))))

  (testing "Very large dimensions"
    (let [dims (align/optimal-dimensions 10000 10000)]
      (is (zero? (rem (:rows dims) align/simd-width)))
      (is (zero? (rem (:cols dims) align/simd-width)))
      (is (>= (:rows dims) 10000))
      (is (>= (:cols dims) 10000))))

  (testing "Asymmetric dimensions"
    (let [dims (align/optimal-dimensions 3 1000)]
      (is (= 8 (:rows dims)) "Small rows padded to 8")
      (is (= 1000 (:cols dims)) "Large cols already multiple of 8"))))

;; =============================================================================
;; Mathematical Correctness Tests
;; =============================================================================

(deftest padding-preserves-mathematical-correctness-test
  (when (and *device* *queue*)
    (testing "Matrix multiply same result with/without padding"
      (let [a [[1 2 3 4 5]
               [6 7 8 9 10]
               [11 12 13 14 15]]
            b [[1 2]
               [3 4]
               [5 6]
               [7 8]
               [9 10]]
            ;; Force no padding
            result-no-pad (binding [align/*auto-pad-threshold* [1000 1000]]
                            (align/padded-mmul *device* *queue* a b))
            ;; Force padding
            result-with-pad (binding [align/*auto-pad-threshold* [1 1]]
                              (align/padded-mmul *device* *queue* a b))]
        ;; Results should be very close (float precision)
        (doseq [r (range 3)
                c (range 2)]
          (is (< (Math/abs (- (double (get-in result-no-pad [r c]))
                              (double (get-in result-with-pad [r c]))))
                 0.1)
              (str "Results differ at [" r "," c "]")))))))
