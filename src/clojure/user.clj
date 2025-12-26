(ns user
  (:require [clojure.reflect :as r])
  #_(:import (java.lang.foreign FunctionDescriptor MemorySegment ValueLayout)
      (jdk.incubator.vector DoubleVector)
      #_(mm TestForeignFunc))
  (:import (java.lang.foreign FunctionDescriptor ValueLayout)))

(comment
  (require #_'[clojure.core.matrix :refer :all]
    #_'[clojure.core.matrix.operators :refer :all]
    '[clojure.reflect :as r]
    '[insn.core :as insn])

  (import (java.lang.foreign Arena ValueLayout MemoryLayout Linker
                             FunctionDescriptor Linker$Option
                             MemorySegment))
  #_(import (net.bytebuddy ByteBuddy))
  #_(import (mm TestForeignFunc))
  (import (java.lang.invoke MethodHandle))
  #_(import (org.accelbridge accelbridge_h))


  ;-Djava.library.path=/System/Library/Frameworks/Accelerate.framework/Versions/Current/Frameworks/vecLib.framework

  (type ValueLayout/JAVA_LONG)
  (FunctionDescriptor/of ValueLayout/JAVA_LONG ValueLayout/JAVA_LONG)
  (def mystr "12345")
  (with-open [arena (Arena/ofConfined)]
    (let [nativeString (.allocateFrom arena mystr)
          linker (Linker/nativeLinker)
          stdLib (.defaultLookup linker)
          strlen-addr (-> (.find stdLib "strlen") .get)
          strlen-sig (FunctionDescriptor/of ValueLayout/JAVA_LONG ValueLayout/ADDRESS)
          #_#_strlen (.downcallHandle linker strlen-addr strlen-sig)]
      )
    )
  (accelbridge_h/helloworld)
  (def cdata
    {:name    "TestInvoke"
     :methods [{:flags #{:public :static}
                :name  "nativestrlen"
                :desc  [MethodHandle MemorySegment :long]
                :emit  [[:aload 0]
                        [:aload 1]
                        [:invokevirtual MethodHandle "invokeExact" [MemorySegment :long]]
                        [:lreturn]]}]})

  (def bc (insn/visit cdata))
  (def mycls (insn/define cdata))
  bc
  (r/reflect mycls)
  #_(type TestForeignFunc)


  (def cdata
    {:name    "TestInvoke2"
     :methods [{:flags #{:public :static}
                :name  "vvproduct"
                :desc  [MethodHandle MemorySegment :double]
                :emit  [[:aload 0]
                        [:aload 1]
                        [:invokevirtual MethodHandle "invokeExact" [MemorySegment :double]]
                        [:lreturn]]}]})
  (import (jdk.incubator.vector DoubleVector))

  (def dbl-species (DoubleVector/SPECIES_PREFERRED))
  (def arr1 (double-array [1.0 2.0 3.0 4.0]))
  (def arr2 (double-array [1.0 2.0 3.0 4.0]))
  (def jdkV1 (DoubleVector/fromArray dbl-species arr1 0))
  (def jdkV2 (DoubleVector/fromArray dbl-species arr2 0))
  (.toArray (.mul jdkV1 jdkV2))
  (with-open [a (Arena/ofConfined)]
    (let [vec1 (.allocateArray a ValueLayout/JAVA_DOUBLE arr1)
          vec2 (.allocateArray a ValueLayout/JAVA_DOUBLE arr2)]
      (accelbridge_h/vectorvector_product vec1 vec2 4)))
  (require '[clojure.core.matrix :as mat]
           '[clojure.core.matrix.implementations :as mat.impl])
  (mat/matrix [[1 2] [3 4]])
  mat.impl/*matrix-implementation*
  (keys mat.impl/KNOWN-IMPLEMENTATIONS)
  (mat.impl)

  #_(+ [[1 2]
        [3 4]]
       (* (mat/identity-matrix 2) 3.0))

  )
