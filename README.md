<div align="center">

<img src="crates/gallop-app/assets/AppIcon.png" alt="Gallop Logo" width="96" height="96" />

# Gallop

**Pure-Rust + Hand-Written MSL 3.2 (Metal 4 Forward Path) Local LLM Engine & Native GPUI macOS App**

Engineered for **Apple Silicon** (`M2 Max` 64 GB UMA roofline-tuned) with first-class **Claude Code** & **Pi Agent** integration.

[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust)](https://www.rust-lang.org/)
[![MSL 3.2](https://img.shields.io/badge/Apple%20Silicon-MSL%203.2%20(Metal%204%20ready)-111111?logo=apple)](https://developer.apple.com/metal/)
[![macOS](https://img.shields.io/badge/macOS-14%2B%20GPUI-0071e3?logo=apple)](https://www.gpui.rs/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

</div>

---

## Why Gallop?

**Gallop** runs large Mixture-of-Experts and looped-transformer models directly on Apple Silicon with **zero Python, zero C++ FFI tax, and zero cloud round-trips** — purpose-built for long-context coding agents like **Claude Code** and **Pi Agent**.

- **100% Pure Rust + Hand-Written MSL 3.2 Kernels (`objc2-metal`)**: Runtime-compiled Metal shaders (no Xcode install required) with `MTLBinaryArchive` caching and a forward-compatible Metal 4 Tensor API (`mpp::tensor_ops`) compile path, saturating **305–308 GB/s** on peak kernels on Apple M2 Max's 400 GB/s unified memory bus.
- **Native Multi-Model Engine**:
  - **Qwen4-35B-A3B** (4-bit MLX affine & Uncensored variants): Full 40-layer hybrid **30× Gated DeltaNet + 10× QSA Sparse Attention**, **4-stream Hyper-Connections**, **256-expert Top-8 MoE + Shared Expert**, and **zero-VRAM MMap PLE** (`10.7 GiB` streamed from SSD/OS page cache, leaving `18.4 GiB` GPU footprint).
  - **Inkling-2-Mini**: Zero-copy native **NVFP4** (E2M1) & **MXFP8** (E4M3FN) execution, exact 48-logical-layer Looped Core with Attention Residuals (`AttnRes`), SITU activation, and GPU-resident **DSpark MTP** (`mtp.safetensors`) neural speculator.
  - **Muse Glimmer 1.5 30B INT4** (text-only): Official **fractional_q4** (`gs=256`) + dynamic **INT8** activations (W4A8), 52-layer dense GQA (SWA 2048 + 13 global KV layers), FlashAttention-2, GPU-side sampled verify, and L1/L2/L3 prefix cache. Loads LM shards 1–3 (~14.4 GiB disk; vision shard skipped).
- **Lossless Speculative Decoding**:
  - Qwen4 zero-VRAM adaptive 6→4→3-gram suffix drafter + batched `B=2..8` weight-sharing verify + **`0.91 ms` bit-exact GPU DeltaNet/Conv rollback** (mathematically lossless for both greedy and sampled decoding).
  - Inkling-2-Mini native DSpark neural draft + exact rejection sampling.
- **3-Tier Exact Prefix Cache (L1 Live → L2 UMA Pool → L3 NVMe Disk)**: Preserves full KV, QSA indexer, SWA ring, DeltaNet, and short-conv states across multi-turn agent loops, hot-swaps, and daemon restarts.
- **Claude Code & Pi Agent Ready Out of the Box**:
  - Dual loopback API on `http://127.0.0.1:11435`: **Anthropic Messages API** (`/v1/messages`, `/v1/messages/count_tokens`, prompt caching, extended thinking, tool calls) and **OpenAI Chat Completions** (`/v1/chat/completions`).
  - One-click `--sync-claude` (`~/.claude/settings.json`) and `--sync-pi` (`~/.pi/agent/models.json`) with automatic timestamped backups.
- **Native GPUI macOS Control Center (`Gallop.app`)**: Live model hot-swap, real-time unified memory & bandwidth telemetry, Slipstream velocity FX during generation, context/KV tuning, and one-click **Zeroize KV** privacy wipe.

---

## Verified Performance (Apple M2 Max, 38-Core GPU, 64 GB UMA)

Measured on real weights with `0` NaNs. Qwen4 and Inkling-2-Mini have exact greedy/speculative parity. Muse Glimmer verifies drafts with faster FP16 kernels by default, so its output can differ from plain greedy decode unless `gallopd` runs with `--exact-verify`:

| Model | Workload / Path | Throughput | Latency / Notes |
|---|---|---:|---|
| **Qwen4-35B-A3B** (4-bit) | Pure `B=1` Dense Decode (Single-CB E2E) | **`75.8 tok/s`** | `13.19 ms/tok` (LM Head **`308 GB/s`**) |
| **Qwen4-35B-A3B** (4-bit) | Long-Context Sparse QSA (`seq=2366`) | **`70.4 tok/s`** | `14.20 ms/tok` (QSA Core `1.23 ms`) |
| **Qwen4-35B-A3B** (4-bit) | Coding Edit Lossless Speculative | **`96.26 tok/s`** | `64/64` bit-exact, `B=8` verify max **`145.5 tok/s`** |
| **Qwen4-35B-A3B** (4-bit) | Live `/v1/messages` Sampled Refactor (`T=0.6`) | **`86.20 tok/s`** | Avg `6.06` accepted tok/step (`0` extra VRAM) |
| **Qwen4-35B-A3B** (4-bit) | Dense / 12K Sparse Prefill (`chunk=2048`) | **`1,110.8 / 1,062.1 tok/s`** | `1.84 s` / `1.93 s` per 2,048 tokens |
| **Inkling-2-Mini** (NVFP4/MXFP8) | `B=1` Decode (`seq=64` / `seq=19K`) | **`44.0 / 40.8 tok/s`** | `22.7 / 24.5 ms/tok`, `143 / 165 GB/s` eff. BW (`3.25 / 4.04 GB/tok`) |
| **Inkling-2-Mini** (NVFP4/MXFP8) | Prefill (`512 tok`) | **`415.8 tok/s`** | `100%` bit-exact SWA+Conv rollback verified |
| **Muse Glimmer 1.5 30B** (INT4) | Text-only W4A8 (`seq=2048` SWA) | See `gallop-glimmer-bench` | Dynamic INT8 act, FlashAttention-2, GPU sampled verify |

---

## Architecture

```mermaid
flowchart LR
    CC["Claude Code<br/>(/v1/messages)"] --> HTTP
    PI["Pi Coding Agent<br/>(/v1/chat/completions)"] --> HTTP
    APP["Gallop.app<br/>(Native GPUI)"] <-->|UDS IPC| IPC

    subgraph gallopd["gallopd (127.0.0.1:11435)"]
        HTTP["HTTP Server<br/>(Axum + SSE)"] --> RT["GallopRuntime"]
        IPC["UDS IPC Server"] --> RT
        RT --> CACHE["3-Tier Prefix Cache<br/>L1 Live · L2 UMA · L3 NVMe"]
        RT --> SPEC["Lossless Speculator<br/>Suffix N-gram / DSpark MTP"]
        RT --> ENG["Model Engines<br/>Qwen4 · Inkling-2 · Glimmer 1.5 INT4"]
    end

    ENG --> METAL["gallop-metal<br/>Hand-Written MSL 3.2 (Metal 4 ready)<br/>Zero-Copy UMA Weights & States"]
```

### Workspace Layout

```text
crates/
├── gallop-protocol/   # OpenAI & Anthropic wire translation, IPC schemas, EngineConfig
├── gallop-weights/    # Zero-copy safetensors mmap, MLX Q4, NVFP4/MXFP8, MMap PLE loader
├── gallop-metal/      # objc2-metal context + hand-written MSL kernels (Qwen4 & Inkling-2)
├── gallop-engine/     # Stateful runtime, 3-tier prefix cache, lossless speculators, parsers
├── gallop-server/     # gallopd HTTP/IPC daemon, Claude Code & Pi config sync, RSI benches
└── gallop-app/        # Native macOS GPUI control center & Slipstream velocity FX
```

---

## Quick Start

### Prerequisites
- **Apple Silicon Mac** (M1 / M2 / M3 / M4, **64 GB UMA recommended** for 35B/256K context; macOS 14+)
- **Rust toolchain** (edition 2024, `rustup` stable)

### 1. Download Local Model Weights

Models are auto-discovered from `~/.gallop/models/`:

```bash
# Option A: Qwen4-35B-A3B (4-bit MLX checkpoint, ~29 GB disk / 18.4 GiB GPU + 10.7 GiB MMap PLE)
mkdir -p ~/.gallop/models/Qwen4-35B-A3B-4bit
# Place your Qwen4-35B-A3B 4-bit safetensors + config.json + tokenizer.json here

# Option B: Inkling-2-Mini (~21 GB)
mkdir -p ~/.gallop/models/Inkling-2-Mini
huggingface-cli download thinkingmachines/Inkling-2-Mini \
  --local-dir ~/.gallop/models/Inkling-2-Mini

# Option C: Muse Glimmer 1.5 30B INT4 (text-only, LM shards 1-3, ~14.4 GiB)
mkdir -p ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --local-dir ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4 \
  --exclude "model-00004-of-00004.safetensors"
```

### 2. Build & Bundle

```bash
# Build all release binaries
cargo build --release --workspace

# Optional: Bundle native macOS Gallop.app at target/release/Gallop.app
bash tools/bundle_macos_app.sh
```

### 3. Start `gallopd` & Connect Claude Code / Pi Agent

```bash
# Start daemon and auto-sync both Claude Code (~/.claude/settings.json) and Pi Agent (~/.pi/agent/models.json)
./target/release/gallopd \
  --model-dir ~/.gallop/models/Qwen4-35B-A3B-4bit \
  --sync-claude \
  --sync-pi
```

Then launch the desktop control center or start coding immediately:

```bash
# Launch native GPUI macOS control center
open target/release/Gallop.app

# Use with Claude Code (automatically routed to http://127.0.0.1:11435)
claude

# Use with Pi Coding Agent
pi
```

### 4. Run Roofline Benchmarks & Tests

```bash
# Full workspace test suite (CPU + live Metal GPU kernel parity)
cargo test --release --workspace

# Qwen4 decode X-ray profiler, Sparse QSA & 64/64 bit-exact speculative benchmark
./target/release/gallop-qwen4-bench \
  --model-dir ~/.gallop/models/Qwen4-35B-A3B-4bit \
  --max-tokens 96 --profile --test-sparse-qsa --test-speculative

# Qwen4 dense & 12K sparse prefill roofline benchmark
./target/release/gallop-qwen4-prefill-bench \
  --model-dir ~/.gallop/models/Qwen4-35B-A3B-4bit

# Inkling-2-Mini real-weight benchmark
./target/release/gallop-bench ~/.gallop/models/Inkling-2-Mini
```

---

## CLI Reference (`gallopd`)

| Flag | Default | Description |
|---|---|---|
| `--model-dir <PATH>` | `~/.gallop/models/...` | Local model directory (`config.json`, safetensors, `tokenizer.json`) |
| `--port <PORT>` | `11435` | Loopback HTTP port (strictly bound to `127.0.0.1`) |
| `--context-len <TOKENS>` | `262144` | Maximum context window (`256K` default) |
| `--sync-claude` | `false` | Sync `~/.claude/settings.json` with timestamped backup |
| `--sync-pi` | `false` | Sync `~/.pi/agent/models.json` with timestamped backup |
| `--no-dspark` | `false` | Disable speculative decoding |
| `--no-radix` | `false` | Disable 3-tier prefix cache |
| `--exact-verify` | `false` | Muse Glimmer only: make speculative decoding match plain greedy decode bit for bit, at lower speed |

---

## Privacy & Security

- **100% Local Loopback + Request Guard**: `gallopd` binds strictly to `127.0.0.1`, validates loopback `Host` headers, rejects cross-origin browser requests (`Origin`), and supports optional `GALLOP_API_KEY` (`Authorization: Bearer` / `x-api-key`).
- **Non-Destructive Config Sync**: `--sync-claude` and `--sync-pi` preserve existing user preferences and create timestamped `.gallop-bak-*` backups before writing.
- **Zeroize KV**: Explicit memory scrubbing for sensitive local coding sessions.

---

## Contributing & License

Contributions, Metal kernel optimizations, and benchmarks on other Apple Silicon SKUs (M3 Max, M4 Max, Ultra) are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

Licensed under the [Apache License 2.0](LICENSE).
