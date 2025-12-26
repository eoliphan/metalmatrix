# Codebase Structure

```
metalmatrix/
├── src/
│   ├── clojure/
│   │   ├── user.clj                    # REPL experimentation
│   │   └── metalmatrix/
│   │       ├── core.clj                # Public API (to be created)
│   │       ├── impl/                   # Protocol implementations
│   │       │   ├── base.clj            # AccelerateMatrix deftype
│   │       │   └── protocols/          # Protocol extensions
│   │       └── native/                 # FFM bindings
│   │           ├── ffi.clj             # Arena/memory utilities
│   │           └── blas.clj            # BLAS function wrappers
│   ├── java/
│   │   └── mm/
│   │       ├── TestForeignFunc.java    # FFM experiments
│   │       └── ffi/
│   │           ├── AccelerateLoader.java   # Library loading
│   │           ├── TypeLayouts.java        # ValueLayout constants
│   │           └── MethodHandles.java      # Cached downcall handles
│   └── c/
│       ├── accelbridge.h               # C bridge header
│       ├── accelbridge.c               # Accelerate wrapper
│       ├── libaccelbridge.dylib        # Compiled library
│       └── Makefile                    # Build script
├── test/
│   └── clojure/
│       └── metalmatrix/                # Test namespaces
├── docs/
│   ├── SPEC.md                         # Main specification
│   └── phases/                         # Phase-specific specs
├── deps.edn                            # Dependencies
├── build.clj                           # Build configuration
├── tests.edn                           # Kaocha config
└── bin/
    └── kaocha                          # Test runner script
```
