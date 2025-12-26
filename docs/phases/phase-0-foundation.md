# Phase 0: Foundation & Test Infrastructure

**Status:** Complete
**Estimated Effort:** 1-2 weeks

## Overview

Set up the testing infrastructure, FFM foundation layers, and project structure required for TDD implementation.

---

## 0.1 Test Infrastructure Setup

- [x] Add test dependencies to `deps.edn`:
  ```clojure
  :test {:extra-deps {lambdaisland/kaocha {:mvn/version "1.91.1392"}
                      org.clojure/test.check {:mvn/version "1.1.1"}}
         :extra-paths ["test/clojure"]}
  ```
- [x] Create `tests.edn` for Kaocha configuration
- [x] Create test directory structure:
  - [x] `test/clojure/metalmatrix/impl/`
  - [x] `test/clojure/metalmatrix/native/`
- [x] Create benchmark harness for vectorz-clj comparison
- [x] Create property-based test generators for matrices

---

## 0.2 FFM Foundation Layer (Java)

### 0.2.1 AccelerateLoader.java

- [x] Create `src/java/mm/ffi/AccelerateLoader.java`
- [x] Implement library loading with fallback paths:
  - [x] `/System/Library/Frameworks/Accelerate.framework/Accelerate`
  - [x] Local `libaccelbridge.dylib`
- [x] Implement symbol lookup caching
- [x] **TEST:** Verify library loads successfully
- [x] **TEST:** Verify symbol lookup for `cblas_ddot`

### 0.2.2 TypeLayouts.java

- [x] Create `src/java/mm/ffi/TypeLayouts.java`
- [x] Define `ValueLayout` constants:
  - [x] `JAVA_DOUBLE` for double
  - [x] `JAVA_FLOAT` for float
  - [x] `JAVA_INT` for int
  - [x] `JAVA_LONG` for long
  - [x] `ADDRESS` for pointers
- [x] **TEST:** Verify layout sizes match C sizeof

### 0.2.3 MethodHandles.java

- [x] Create `src/java/mm/ffi/MethodHandles.java`
- [x] Implement cached downcall handles for:
  - [x] `cblas_ddot`
  - [x] `cblas_dnrm2`
  - [x] `cblas_dscal`
  - [x] `cblas_dcopy`
  - [x] `cblas_daxpy`
  - [x] `cblas_dgemm`
  - [x] `cblas_dgemv`
- [x] **TEST:** Verify handles are callable

---

## 0.3 FFM Foundation Layer (Clojure)

### 0.3.1 metalmatrix.native.ffi

- [x] Create `src/clojure/metalmatrix/native/ffi.clj`
- [x] Implement Arena creation helpers:
  - [x] `with-arena` macro for confined arenas
  - [x] `create-shared-arena` for shared arenas
- [x] Implement memory segment utilities:
  - [x] `allocate-doubles` - allocate double array
  - [x] `segment->doubles` - extract to Clojure vector
  - [x] `doubles->segment` - create from Clojure vector
- [x] **TEST:** Round-trip data through native memory

### 0.3.2 metalmatrix.native.blas

- [x] Create `src/clojure/metalmatrix/native/blas.clj`
- [x] Implement basic BLAS wrappers:
  - [x] `ddot` - vector dot product
  - [x] `dnrm2` - vector norm
  - [x] `dscal` - scale vector
  - [x] `dcopy` - copy vector
  - [x] `daxpy` - y = a*x + y
- [x] **TEST:** `cblas_ddot` with known values
- [x] **TEST:** `cblas_dnrm2` with known values

---

## 0.4 C Bridge Expansion

### 0.4.1 Makefile

- [x] Create `src/c/Makefile`:
  ```makefile
  CC = clang
  CFLAGS = -shared -fPIC -framework Accelerate -DACCELERATE_NEW_LAPACK

  all: libaccelbridge.dylib

  libaccelbridge.dylib: accelbridge.c
  	$(CC) $(CFLAGS) -o $@ $<

  clean:
  	rm -f libaccelbridge.dylib
  ```
- [x] **TEST:** Build succeeds with `make`

### 0.4.2 jextract Script

- [x] Create `scripts/generate-bindings.sh`
- [x] Document jextract installation steps
- [ ] Generate bindings for:
  - [ ] `accelbridge.h`
  - [ ] BLAS headers (cblas.h)
  - [ ] LAPACK headers (if needed)

---

## 0.5 Project Structure

- [x] Create namespace directories:
  - [x] `src/clojure/metalmatrix/`
  - [x] `src/clojure/metalmatrix/impl/`
  - [x] `src/clojure/metalmatrix/impl/protocols/`
  - [x] `src/clojure/metalmatrix/native/`
- [x] Update `deps.edn` paths:
  ```clojure
  :paths ["src/clojure" "src/java" "target/classes"]
  ```
- [x] Create placeholder namespaces

---

## Completion Criteria

- [x] All tests pass with `clj -M:test`
- [x] `cblas_ddot` callable from Clojure REPL
- [x] Memory round-trip works without leaks
- [x] Native library builds with `make`
