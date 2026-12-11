# Contributing to Gallop

Thank you for your interest in contributing to **Gallop**!

## Development Setup

Gallop targets **Apple Silicon macOS (14+)** and compiles with stable Rust (Edition 2024):

```bash
cargo build --release --workspace
cargo test --release --workspace
```

> Metal kernels in `crates/gallop-metal/shaders/` are compiled at runtime via `objc2-metal` — every unit test in `gallop-metal` executes directly on your Mac GPU and verifies numerical parity against CPU FP32 references.

## Performance & Kernel Optimization Standards

When modifying Metal shaders or inference loops:

1. **Zero NaNs & Exact Parity**:
   - Run `cargo test --release --workspace` (all tests must pass with zero warnings).
   - For Qwen4 changes, run `gallop-qwen4-bench --profile --test-sparse-qsa --test-speculative` and `gallop-qwen4-prefill-bench` and include before/after timings, parity tokens, and `0` NaN confirmation.
   - For Inkling-2-Mini changes, run `gallop-bench` and verify `[PARITY]` and `[SPEC-OK]`.
2. **Clean GPU Measurements**:
   - Pause background GPU workloads (including `gallopd` and `Gallop.app`) when recording roofline numbers, and run warm-cache passes after `cargo build` so macOS mmap page faults do not skew measurements.
3. **Keep `127.0.0.1` Privacy Guarantees Intact**:
   - Never expose loopback endpoints on `0.0.0.0` by default or add external telemetry.

## Pull Requests

- Keep commits focused and descriptive (e.g. `perf(qwen4): ...`, `feat(server): ...`, `fix(metal): ...`).
- Fill in the PR template (`Summary`, `Evidence`, `Merge Danger`) with real test/benchmark output.
