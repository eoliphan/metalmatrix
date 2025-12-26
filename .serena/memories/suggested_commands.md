# Suggested Commands for Metal Matrix Development

## Build Commands

```bash
# Compile Java sources (required before REPL use)
clj -T:build compile-java

# Build native C library
cd src/c && make

# Start REPL with dev sources
clj -A:dev
```

## Test Commands

```bash
# Run all tests with Kaocha
./bin/kaocha

# Run tests with watch mode
./bin/kaocha --watch

# Run specific test namespace
./bin/kaocha --focus metalmatrix.native.blas-test
```

## Java FFM Flags
When running Java code that uses FFM API on Java 21:
```bash
--enable-preview --enable-native-access=ALL-UNNAMED
```

## Utility Commands

```bash
# List project structure
ls -la src/

# Check deps
clj -Stree

# Clean build artifacts
rm -rf target/
cd src/c && make clean
```
