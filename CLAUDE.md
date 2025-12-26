# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Metal Matrix is an experimental Clojure/Java project exploring Java 21's Foreign Function & Memory (FFM) API for native code interop. The goal is building an OSX/Metal implementation of core.matrix using Apple's Accelerate framework for BLAS operations.

**Requirements:** Java 21 (uses preview FFM features)

## Build Commands

```bash
# Compile Java sources (required before REPL use)
clj -T:build compile-java

# Start REPL with dev sources
clj -A:dev

# Compile C bridge library (from src/c directory)
clang -shared -o libaccelbridge.dylib accelbridge.c -framework Accelerate -DACCELERATE_NEW_LAPACK
```

The Java compilation uses `--enable-preview --enable-native-access=ALL-UNNAMED` flags for FFM API access.

## Architecture

```
Clojure REPL (user.clj)
    │
    ├── insn bytecode generation → Dynamic method handle invokers
    │
    ├── Java FFM API (TestForeignFunc.java)
    │       │
    │       └── Linker/SymbolLookup → libc (strlen, etc.)
    │
    └── accelbridge.dylib (C native library)
            │
            └── Apple Accelerate framework (cblas_ddot, etc.)
```

**Key Components:**
- `src/clojure/user.clj` - REPL experimentation with FFM, SIMD vectors, bytecode gen
- `src/java/mm/TestForeignFunc.java` - Java FFM bridge for native calls
- `src/c/accelbridge.c` - Accelerate framework wrapper exposing BLAS operations
- `src/c/org/accelbridge/` - jextract-generated JNI bindings (if present)

## FFM API Usage Pattern

```java
try (Arena arena = Arena.ofConfined()) {
    MemorySegment nativeData = arena.allocateFrom(string);
    Linker linker = Linker.nativeLinker();
    SymbolLookup lib = linker.defaultLookup();
    MethodHandle fn = linker.downcallHandle(
        lib.find("funcname").get(),
        FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS)
    );
    return (long) fn.invokeExact(nativeData);
}
```

## Dependencies

- `core.matrix` / `vectorz-clj` - Linear algebra API and implementation
- `insn` - Bytecode generation for dynamic method handle wrappers
- `byte-buddy` - Runtime bytecode manipulation
- `virgil` - Hot-reload utilities
