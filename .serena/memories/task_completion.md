# Task Completion Workflow

## Before Committing Changes

1. **Compile Java** (if Java files changed):
   ```bash
   clj -T:build compile-java
   ```

2. **Build native library** (if C files changed):
   ```bash
   cd src/c && make
   ```

3. **Run tests**:
   ```bash
   ./bin/kaocha
   ```

4. **Update spec documents** (docs/phases/*.md):
   - Mark completed items with `[x]`
   - Update phase status if all items complete

## Phase 0 Tracking
Current implementation is in Phase 0: Foundation & Test Infrastructure.
Track progress in: `docs/phases/phase-0-foundation.md`

## Implementation Phases
- Phase 0: Foundation (current)
- Phase 1: MVP - Core Protocols
- Phase 2: Standard Operations
- Phase 3: Full Linear Algebra
- Phase 4: Data Type Extensions
- Phase 5: Metal GPU Integration

See `docs/SPEC.md` for full implementation plan.
