# Code Style and Conventions

## Clojure Style
- Standard Clojure formatting (use cljfmt via clojure-mcp-light hooks)
- Namespaces follow directory structure: `metalmatrix.impl.protocols.*`, `metalmatrix.native.*`
- Protocol implementations use `extend-protocol` or `extend-type`
- Use `deftype` for matrix types with native memory backing

## Java Style
- Package: `mm.ffi.*` for FFM utilities
- Use Java 21+ FFM API patterns:
  - `Arena` for memory lifecycle
  - `MemorySegment` for native memory
  - `Linker.downcallHandle` for native function calls
- Static methods for cached MethodHandles

## Naming Conventions
- Clojure: kebab-case for functions, PascalCase for protocols
- Java: standard camelCase, UPPER_CASE for constants
- BLAS wrappers: match BLAS naming (ddot, dnrm2, dgemm)

## Testing
- Use Kaocha with clojure.test
- Property-based tests with test.check for matrix operations
- Test files: `*_test.clj` suffix
