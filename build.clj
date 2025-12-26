(ns build
  (:require [clojure.tools.build.api :as b]))

(defn compile-java [& _]
  (b/delete {:path "target"})
  (b/javac {:src-dirs  ["src/java"]
            :class-dir "target/classes"
            :javac-opts ["--release" "22"]}))

(defn run [& _]
  (compile-java)
  #_(let [cmd (b/java-command {:basis (b/create-basis)
                             :main  'clojure.main
                             :main-args ["-m" "my.main"]})]
    (b/process cmd)))

(comment
  (run)
  )
