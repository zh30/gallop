# Gallop — Dedicated Inkling 2 Mini Metal 4 Engine & GPUI Control App for Mac Studio M2 Max (64GB)

**Gallop** is a pure-Rust + hand-written Metal (MSL) local inference engine and native **GPUI** macOS control center engineered exclusively for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on Apple Silicon (tuned for **Mac Studio M2 Max, 38-core GPU, 64GB UMA, 400 GB/s**), with first-class private integration for the **Pi Coding Agent (`pi`)**.

## Key Architecture Highlights

- **100% Pure Rust + Hand-Written MSL Kernels (`objc2-metal`)**: Zero Python/GIL, zero C++ FFI tax, runtime-compiled Metal shaders (no Xcode license required).
- **Zero-Copy Native NVFP4 & MXFP8 Execution**: Directly `mmap`s official `model-00001-of-00001.safetensors` (`20 layers NVFP4` + `4 layers MXFP8`, ~20.5 GB) into Apple Silicon Unified Memory via `newBufferWithBytesNoCopy` with in-register FP4 E2M1 + FP8 E4M3FN block-16 & UE8M0 block-32 dequantization and exact **SITU** (`beta=4.0, linear_beta=25.0`) activation.
- **Exact 48-Logical-Layer Looped Core**: Prelude (`0..6`) + 3-pass Loop Core (`6..18`) with Attention Residuals (`AttnRes`) and Rank-64 cross-pass controllers + Coda (`18..24`), 5:1 SWA (1,024) / Global Full Attention with relative position bias, zero-sink softmax, and dynamic short causal convolutions (`k=4`).
- **DSpark Speculator & Radix Prefix KV/Conv Cache**: Built-in lossless speculative verification controller (`mtp.safetensors`) + block-level Radix Tree prefix cache to keep Pi Agent multi-turn repo context warm.
- **Privacy-First Loopback API + GPUI Desktop App**: Strictly binds to `127.0.0.1:11435`, supports one-click `~/.pi/agent/models.json` sync (with automatic timestamped backup) and one-click **Zeroize KV** memory wipe.

## Quick Start

### 1. Download `thinkingmachines/Inkling-2-Mini` Weights (~21 GB)
```bash
mkdir -p ~/.gallop/models/Inkling-2-Mini
huggingface-cli download thinkingmachines/Inkling-2-Mini \
  --local-dir ~/.gallop/models/Inkling-2-Mini
```

### 2. Build Release Binaries
```bash
cargo build --release --workspace
```

### 3. Run M2 Max Metal Roofline Micro-Benchmark
```bash
cargo run --release --bin gallop-bench
```

### 4. Launch the GPUI macOS Control Center (or Start `gallopd` Directly)
```bash
# Option A: Launch GPUI desktop app (can start/stop gallopd, tune context/KV/DSpark, sync Pi)
cargo run --release -p gallop-app

# Option B: Start daemon directly and auto-sync Pi Agent config
cargo run --release --bin gallopd -- --sync-pi --model-dir ~/.gallop/models/Inkling-2-Mini
```

### 5. Use in Pi Coding Agent
```bash
pi
# Inside Pi TUI:
/model   # Select "Inkling 2 Mini (Gallop M2 Max Local)"
```
