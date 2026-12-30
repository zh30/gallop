<div align="center">

<img src="crates/gallop-app/assets/AppIcon.png" alt="Gallop Logo" width="96" height="96" />

# Gallop

**纯 Rust + 手写 MSL 3.2（含 Metal 4 前瞻路径）本地大模型推理引擎与原生 GPUI macOS 控制中心**

专为 **Apple Silicon**（针对 **Mac Studio M2 Max 64 GB UMA** 带宽天花板深度调优）打造，开箱即用适配 **Claude Code** 与 **Pi Agent**。

[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange?logo=rust)](https://www.rust-lang.org/)
[![MSL 3.2](https://img.shields.io/badge/Apple%20Silicon-MSL%203.2%20(Metal%204%20ready)-111111?logo=apple)](https://developer.apple.com/metal/)
[![macOS](https://img.shields.io/badge/macOS-14%2B%20GPUI-0071e3?logo=apple)](https://www.gpui.rs/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

</div>

---

## 核心特性

**Gallop** 摒弃 Python 与 C++ FFI 开销，使用纯 Rust 与手写 Metal Shading Language (MSL) 内核在 Apple Silicon 统一内存上直接执行现代大模型，面向本地长上下文代码 Agent 工作流深度优化。

- **100% 纯 Rust + 手写 MSL 3.2 内核（`objc2-metal`）**：支持按需延迟编译与 `MTLBinaryArchive` 缓存（无需完整 Xcode 授权），并预留 Metal 4 Tensor API (`mpp::tensor_ops`) 编译路径；M2 Max 峰值算子实测触及 **`305–308 GB/s`** 有效带宽。
- **原生双架构多模型引擎**：
  - **Qwen4-35B-A3B**（4-bit MLX / Uncensored 版本）：完整实现 40 层混合架构（**30 层 Gated DeltaNet + 10 层 QSA 稀疏注意力**）、**4 流 Hyper-Connections**、**256 专家 Top-8 MoE + 共享专家**，以及 **零显存 MMap PLE**（`10.7 GiB` 直接走 SSD/系统页缓存，GPU 仅占 `18.4 GiB`）。
  - **Inkling-2-Mini**：零拷贝原生 **NVFP4**（E2M1）与 **MXFP8**（E4M3FN）执行、精确 48 逻辑层循环核心（`AttnRes`）、SITU 激活及 GPU 常驻 **DSpark MTP**（`mtp.safetensors`）投机草稿模型。
  - **Muse Glimmer 1.5 30B INT4**（文本）：官方 **fractional_q4**（gs=256）+ 动态 **INT8** 激活（W4A8）、52 层 dense GQA（SWA 2048 + 13 层全局 KV）、ATEM 工具模板；**text-only** 仅加载 LM 分片 1–3（约 14.4 GiB 磁盘，跳过 vision 分片）。
- **零显存 / 原生无损投机解码**：
  - Qwen4 内置自适应 6→4→3-gram 后缀草稿器 + `B=2..8` 权重共享验证内核 + **`0.91 ms` 比特级精确 GPU DeltaNet/Conv 状态回滚**（贪心与温度采样均 100% 数学无损）。
  - Inkling-2-Mini 内置 DSpark 神经草稿与精确拒绝采样。
- **三级精确前缀缓存（L1 实时检查点 → L2 统一内存池 → L3 NVMe 磁盘）**：完整保存 KV、QSA 索引、SWA 滑动窗口、DeltaNet 与短卷积状态，支持多轮 Agent 秒级复用、热切换与重启恢复。
- **原生适配 Claude Code 与 Pi Agent**：
  - 严格监听本地回环 `http://127.0.0.1:11435`，同时提供 **Anthropic Messages API**（`/v1/messages`、`/v1/messages/count_tokens`、Prompt Caching、Thinking、Tool Calling）与 **OpenAI Chat Completions API**（`/v1/chat/completions`）。
  - 一键 `--sync-claude`（同步 `~/.claude/settings.json`）与 `--sync-pi`（同步 `~/.pi/agent/models.json`），写入前自动保留时间戳备份。
- **原生 GPUI macOS 控制中心（`Gallop.app`）**：实时模型热切换、统一内存与带宽遥测、生成态 Slipstream 速度粒子炫光动效、上下文与 KV 精度调节、一键 **Zeroize KV** 隐私内存擦除。

---

## 实测性能（Apple M2 Max · 38 核 GPU · 64 GB UMA）

基于真实权重实测，`0` NaN。Qwen4 与 Inkling-2-Mini 通过贪心与投机解码比特级一致性验证；Muse Glimmer 默认用更快的 FP16 内核验证草稿，输出可能与普通贪心解码不同，需要逐位一致时用 `--exact-verify` 启动 `gallopd`：

| 模型 | 测试场景 | 实测吞吐 | 延迟与说明 |
|---|---|---:|---|
| **Qwen4-35B-A3B** (4-bit) | 纯 `B=1` Dense 解码（单 CB E2E） | **`75.8 tok/s`** | `13.19 ms/tok`（LM Head **`308 GB/s`**） |
| **Qwen4-35B-A3B** (4-bit) | 长上下文 Sparse QSA（`seq=2366`） | **`70.4 tok/s`** | `14.20 ms/tok`（QSA Core `1.23 ms`） |
| **Qwen4-35B-A3B** (4-bit) | 代码编辑无损投机解码 | **`96.26 tok/s`** | `64/64` 比特级一致，`B=8` 上限 **`145.5 tok/s`** |
| **Qwen4-35B-A3B** (4-bit) | 线上 `/v1/messages` 代码重构（`T=0.6`） | **`86.20 tok/s`** | 平均每步接受 `6.06 tok`（零额外显存） |
| **Qwen4-35B-A3B** (4-bit) | Dense / 12K Sparse Prefill（`chunk=2048`） | **`1,110.8 / 1,062.1 tok/s`** | 每 2,048 token 仅 `1.84 s / 1.93 s` |
| **Inkling-2-Mini** (NVFP4/MXFP8) | `B=1` 解码（`seq=64` / `seq=19K`） | **`44.0 / 40.8 tok/s`** | `22.7 / 24.5 ms/tok`，真实有效带宽 `143 / 165 GB/s`（`3.25 / 4.04 GB/tok`） |
| **Inkling-2-Mini** (NVFP4/MXFP8) | Prefill（`512 tok`） | **`415.8 tok/s`** | `100%` 比特级 SWA+Conv 回滚验证通过 |

---

## 系统架构

```mermaid
flowchart LR
    CC["Claude Code<br/>(/v1/messages)"] --> HTTP
    PI["Pi Coding Agent<br/>(/v1/chat/completions)"] --> HTTP
    APP["Gallop.app<br/>(原生 GPUI)"] <-->|UDS IPC| IPC

    subgraph gallopd["gallopd (127.0.0.1:11435)"]
        HTTP["HTTP 服务<br/>(Axum + SSE)"] --> RT["GallopRuntime"]
        IPC["UDS IPC 服务"] --> RT
        RT --> CACHE["三级前缀缓存<br/>L1 实时 · L2 UMA · L3 NVMe"]
        RT --> SPEC["无损投机解码<br/>后缀 N-gram / DSpark MTP"]
        RT --> ENG["模型推理引擎<br/>Qwen4 · Inkling-2 · Glimmer 1.5 INT4"]
    end

    ENG --> METAL["gallop-metal<br/>手写 MSL 3.2 (Metal 4 ready)<br/>零拷贝统一内存权重与状态"]
```

### 工作区结构

```text
crates/
├── gallop-protocol/   # OpenAI / Anthropic 协议转换、IPC 数据结构、引擎配置
├── gallop-weights/    # 零拷贝 safetensors mmap、MLX Q4、NVFP4/MXFP8、MMap PLE 加载器
├── gallop-metal/      # objc2-metal 上下文与手写 MSL 内核（Qwen4 & Inkling-2）
├── gallop-engine/     # 有状态运行时、三级前缀缓存、无损投机解码与流式解析器
├── gallop-server/     # gallopd 守护进程、Claude Code / Pi 自动配置同步与性能基准工具
└── gallop-app/        # 原生 macOS GPUI 控制中心与 Slipstream 动效渲染
```

---

## 快速开始

### 环境要求
- **Apple Silicon Mac**（M1 / M2 / M3 / M4，运行 35B 与 256K 上下文建议 **64 GB 统一内存**；macOS 14+）
- **Rust 工具链**（Edition 2024，`rustup` 稳定版）

### 1. 准备本地模型权重

Gallop 会自动扫描 `~/.gallop/models/` 目录下的本地模型：

```bash
# 方案 A：Qwen4-35B-A3B（4-bit MLX 格式，磁盘 ~29 GB / GPU 18.4 GiB + MMap PLE 10.7 GiB）
mkdir -p ~/.gallop/models/Qwen4-35B-A3B-4bit
# 将 Qwen4-35B-A3B 4-bit 的 safetensors、config.json、tokenizer.json 放入该目录

# 方案 B：Inkling-2-Mini（~21 GB）
mkdir -p ~/.gallop/models/Inkling-2-Mini
huggingface-cli download thinkingmachines/Inkling-2-Mini \
  --local-dir ~/.gallop/models/Inkling-2-Mini

# 方案 C：Muse Glimmer 1.5 30B INT4（文本，LM 分片 1–3，约 14.4 GiB；勿下载 model-00004 vision 分片亦可手动省略）
mkdir -p ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --local-dir ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4 \
  --exclude "model-00004-of-00004.safetensors"
```

### 2. 编译与打包

```bash
# 编译全部 Release 可执行文件
cargo build --release --workspace

# 可选：打包原生 macOS 应用至 target/release/Gallop.app
bash tools/bundle_macos_app.sh
```

### 3. 启动守护进程并自动接入 Claude Code / Pi Agent

```bash
# 启动 gallopd 并一键同步 Claude Code 与 Pi Agent 配置（写入前自动备份原配置）
./target/release/gallopd \
  --model-dir ~/.gallop/models/Qwen4-35B-A3B-4bit \
  --sync-claude \
  --sync-pi
```

使用 Muse Glimmer 时，如需投机解码与普通贪心解码逐位一致，给 `gallopd` 加上 `--exact-verify`（投机速度会下降）。

随后可打开控制中心或直接使用命令行 Agent：

```bash
# 启动原生 GPUI macOS 控制中心
open target/release/Gallop.app

# 启动 Claude Code（已自动路由至本地 http://127.0.0.1:11435）
claude

# 启动 Pi Coding Agent
pi
```

### 4. 运行测试与 Roofline 基准

```bash
# 全工作区单元测试（含真实 Metal GPU 内核精度验证）
cargo test --release --workspace

# Qwen4 解码 X-ray 拆解、Sparse QSA 与 64/64 比特级无损投机测试
./target/release/gallop-qwen4-bench \
  --model-dir ~/.gallop/models/Qwen4-35B-A3B-4bit \
  --max-tokens 96 --profile --test-sparse-qsa --test-speculative

# Qwen4 Dense 与 12K Sparse Prefill 基准
./target/release/gallop-qwen4-prefill-bench \
  --model-dir ~/.gallop/models/Qwen4-35B-A3B-4bit

# Inkling-2-Mini 真实权重基准
./target/release/gallop-bench ~/.gallop/models/Inkling-2-Mini

# Muse Glimmer 1.5 INT4 文本基准（请在 M2 Max 64 GB 真机验收吞吐；本机需完整权重）
./target/release/gallop-glimmer-bench ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4
python3 tools/glimmer_parity_verify.py --model-dir ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4

# 外部对照（同一台 Mac）：Meta muse-inference Metal INT4 文本引擎
#   uv pip install muse-inference && muse-inference pull glimmer_1_5 && muse-inference serve
```

---

## 隐私与安全设计

- **严格本地回环**：`gallopd` 仅绑定 `127.0.0.1`，无任何云端遥测或外部请求。
- **无损配置同步**：`--sync-claude` 与 `--sync-pi` 保留你原有的偏好配置，并在修改前生成带时间戳的 `.gallop-bak-*` 备份。
- **一键 Zeroize KV**：支持手动主动覆写清零推理上下文与状态内存。

---

## 贡献与开源协议

欢迎提交 Issue、PR 以及在 M3 Max / M4 Max / Ultra 等更多 Apple Silicon 机型上的实测数据，详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

本项目基于 [Apache License 2.0](LICENSE) 开源。
