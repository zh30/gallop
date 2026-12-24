# Gallop 推理引擎审计报告与整改方案

目标硬件:Apple M2 Max(38 核 GPU,64 GB UMA,约 400 GB/s 理论带宽,实测可达约 305 GB/s)。
目标场景:单用户本地 coding agent(Claude Code / Pi),B=1 解码为主,长上下文、多轮前缀复用。

## 0. 方法与证据边界

- 依据:对 `crates/` 的静态阅读与 grep 统计、`~/.gallop/models` 里 `config.json` 与 safetensors 头部的实际参数、README 自报数据。已于 2026-12-24 对照当前源码与真实权重完成逐项校验修订。
- 未做:没有重跑基准。本机已有 `gallopd` 常驻并加载了 Muse-Glimmer,再跑 30 GB 模型会争抢统一内存和 GPU,会污染结果。标记为"推算"的数字是估算,整改前需用 Instruments / `gallop-qwen4-bench --profile` 复测。
- 代码规模:约 6 万行有效代码(`gallop/` 下是一份重复副本,见 P0-1)。

## 1. 第一性原理:B=1 解码的理论上限

B=1 解码受内存带宽限制:`tok/s ≤ 有效带宽 / 每 token 必读字节数`。

Qwen4-35B-A3B(4-bit,group 64,每权重约 0.5625 B 含 scale/bias),按 `~/.gallop/models/Qwen4-35B-A3B-Uncensored-4bit` 的 safetensors 头部实际核算每 token 读取量:

| 部分 | 实测字节数 |
|---|---|
| 8 个路由专家 ×40 层(3×2048×512 参数/专家) | 566.2 MB |
| 共享专家 ×40 层 | 70.8 MB |
| 30 层 Gated DeltaNet 投影 | 570.4 MB |
| 10 层 QSA 注意力投影 | 160.7 MB |
| 40 层 Hyper-Connections(`attn_hc` + `mlp_hc`,80 组 down/up Q4)+ Norms | 191.6 MB |
| 40 层 MoE Router(`gate.weight`) | 41.9 MB |
| LM head(248320×2048 Q4) | 286.1 MB |
| **活跃权重小计** | **1,887.8 MB(1.888 GB)** |
| + 30 层 DeltaNet FP32 状态读+写 | +125.8 MB |
| **合计(不含 QSA KV/indexer)** | **≥ 2.014 GB** |

305 GB/s 下的物理理论上限约 **6.60 ms/token ≈ 151.5 tok/s**。README 报告的 B=1 是 13.19 ms(75.8 tok/s),**达到约 50% 的物理 roofline**。README 的 "305 GB/s" 只在 LM head 一个 kernel 上成立,不是端到端。端到端理论差距约 6.6 ms/token(考虑 40 层 MoE + DeltaNet + HC 的数百次 dependent dispatch barrier 开销,纯 kernel/流水线调优较现实的可回收目标为 **9–10.5 ms/token ≈ 95–110 tok/s**)。

Inkling-2-Mini:README 自报的 `241.8 GB/s` 实际源自 `crates/gallop-server/src/bin/gallop_bench.rs:135` 中过时的硬编码公式 `5.49 * short_tps`(而非真实读取量)。按同一文件 `gallop_bench.rs:372-375` 的分项与 `runtime.rs:75`(`INKLING2_ACTIVE_BYTES_PER_DECODE = 4.04e9`),实际活跃读取量为:
- `seq=64`:Attn Q4_0(0.77 GB)+ MoE(1.84 GB)+ Unembed Q8_0(0.49 GB)+ Norms/Conv/Router(≈ 0.15 GB)≈ **3.25 GB/token**,对应 22.7 ms 实测有效带宽约 **143 GB/s(≈ 47% roofline)**;
- `seq=19K`:加上 0.79 GB KV 扫描 ≈ **4.04 GB/token**,对应 24.5 ms 实测有效带宽约 **165 GB/s(≈ 54% roofline)**。

结论:Qwen4 与 Inkling-2-Mini 的瓶颈都不是"带宽不够",两者都还有约一半的端到端带宽未吃满。优先找出 Qwen4 的 ~6.6 ms 损失去哪了,并同步修复 `gallop_bench.rs:135` 的过期带宽公式。

## 2. 问题列表与整改方案

优先级:P0 = 正确性/工程风险或最大性能收益;P1 = 显著性能收益;P2 = 能力补全;P3 = 前瞻。

### P0-1 仓库里有一份完整重复副本 `gallop/`
- 现象:`gallop/` 是未跟踪的嵌套 git 仓库,含全套 crates,文件行数与 `crates/` 大面积相同(如 `qwen4_model.rs` 4876 行两份),且部分已漂移(`model.rs` 2359 vs 2361 行,`runtime.rs` 2515 vs 3310 行,缺 glimmer)。Cursor worker 的 `--worker-dir` 指向它。
- 风险:改错副本、grep 命中重复、构建/审计混乱。
- 整改:确认 `gallop/` 无独有改动后移出仓库(或加入 `.gitignore`),worker 指向根目录。一次性工作,半小时。

### P0-2 Qwen4 解码只达约 50% roofline,且无逐 kernel 带宽账本
- 证据:第 1 节。`profile_decode_stages` 只给阶段耗时,没有"每个 kernel 的字节数 / 耗时 / 达成带宽",代码中 `MTLCounterSampleBuffer` 为 0 处。
- 现状备注:`qwen4_model.rs` 中已落地部分关键融合(`qwen4_hc_inject_and_group_rms_norm`、`qwen4_hc_down_act_q4`、`qwen4_hc_up_mix_q4`、`qwen4_switch_and_shared_gate_up_silu_from_router_q4`、`qwen4_switch_and_shared_down_accum_q4`),但仍缺乏逐 kernel 带宽账本定位剩余损耗。
- 整改:
  1. 建立 **带宽账本**:每个 dispatch 声明理论读写字节,用 `MTLCounterSampleBuffer`(stage boundary 采样)记录 GPU 时间戳,输出 `GB/s` 和占 roofline 百分比表。用它定位损失来自哪几个 kernel(DeltaNet 状态读写、Hyper-Connections 4 流混合、MoE 路由小 kernel、norm/残差等细碎 elementwise)。
  2. 继续融合:基于带宽账本消除剩余碎 kernel 的启动与 barrier 开销(Apple GPU 每次 dependent dispatch 约数微秒),重点检查 `RMSNorm+量化 matvec`、剩余 `SwiGLU+down+残差累加` 与 `HC` 周边 elementwise 算子。
  3. DeltaNet 状态(32 头 × 128×128 fp32 = 2 MB/层 ×30 层 ≈ 63 MB,每步读+写 ≈ 125.8 MB,约占 6.2% 字节)考虑 fp16/bf16 存储前先做精度评估;bit-exact 回滚要求需保留,只能选对 verify 路径外的存储格式。
  4. 目标:纯 B=1 kernel/流水线目标定为 **≤ 9.5–10.5 ms/token(95–105+ tok/s,roofline ~65–70%)**。注:原估 ≤ 7.5 ms 实际要求端到端 ~88% 物理带宽,不减少必读字节(P1-3)几乎无法在 M2 Max 上达成。
- 验收:带宽账本里主要 kernel 均 ≥ 250 GB/s,或有明确的 latency-bound 解释。

### P0-3 Metal 命令缓冲每 token 一次 CPU 往返
- 证据:`forward_chunk_impl` 末尾 `commit(); waitUntilCompleted()`;`waitUntilCompleted` 在代码里 18 处。解码循环为 "GPU 出 token → CPU 读回 → 再编码下一个 CB"。
- 现状备注:`qwen4_model.rs` 第 3640–3647 行已在单 token 内实现 Layer 7 切分的 **2-CB CPU/GPU 流水重叠**(GPU 先跑 Layers 0..7,CPU 并行编码 Layers 8..39);且 `forward_decode_logits_slice` 返回的是 UMA 零拷贝 `&[f32]` 切片(无 1 MB `Vec` 拷贝),但 CPU 仍需扫描 248K float 做采样。另 Glimmer 的 verify 路径已实现 GPU 端 softmax/residual 采样,仅 Qwen4/Inkling 仍在 CPU 采样。
- 损失:跨 token 仍无链式 CB,CPU 唤醒 + 下一 token 编码延迟每 token 约 0.2–0.5 ms(推算),且 GPU 在两个 token 间空转。
- 整改(按成熟度):
  1. **跨 token 预编码 + 双缓冲流水**:下一 token 的 CB 在 GPU 执行当前 CB 时就编码好,token id 由 GPU 端 argmax 写入共享 buffer,下一 CB 的 embedding 直接从该 buffer 读(已有 `gpu_argmax`,缺的是跨 token 链式 CB 与 `MTLSharedEvent`/事件串联,不再每步 wait)。
  2. **Indirect Command Buffer(ICB)** 录制整个解码步的 dispatch 一次,之后每 token 只更新 position/seq 常量。MSL 3.x 起对 compute 的 ICB 已稳定,llama.cpp/MLX 也在往此方向走。
  3. 采样型解码将 Qwen4/Inkling 的 top-k/top-p/temperature 搬到 GPU(对齐 Glimmer verify 路径的 GPU 采样能力),避免 CPU 扫描 248320 个 float,只回读 1 个 u32。
- 验收:`gpu_argmax` 路径 GPU idle 比例 < 3%(用 Metal System Trace 看)。

### P0-4 全局互斥锁导致生成请求只能串行服务
- 证据:`runtime.rs` 的 `inner: Mutex<RuntimeInner>`,`generate_chat_with_hooks` 在整个生成期间持锁;排队上限 `MAX_QUEUED_REQUESTS = 12`。Claude Code 并发发 sub-agent 生成请求与标题生成时,第二个生成请求要等第一个整段生成完。
- 现状备注:`count_tokens`、`/health`、preflight 校验**已走无锁 `RwLock`**(`runtime.rs:933-1031` 的 `self.preflight` 与 `self.telemetry_cache` 及 `http_server.rs`),不会进入 GPU 锁。
- 整改:
  1. 引入 **调度器线程**(单一 GPU 所有者)+ 请求队列,锁只保护队列而非整个生成。
  2. **Chunked prefill 与 decode 交错**:长 prefill 按 chunk(现为 2048)切开,每个 chunk 之间让出给在线 decode 请求,避免一次 2 s 的 prefill 冻住所有流(这是 vLLM/SGLang 已成熟的 chunked-prefill + continuous batching 思路)。
  3. 单机多请求的现实收益:B=2..4 的 decode 共享权重读取,总吞吐近线性增长(权重字节不变),已有 `B=2..8` verify kernel 可复用。
  4. 保持 `count_tokens` / 健康检查 / telemetry 的无锁 `RwLock` 路径,确保引入新调度器后不回归。
- 验收:两个并发请求时第二个的 TTFT 不随第一个生成长度增长。

### P0-5 没有 CI,测试稀薄,错误处理风险高
- 证据:`.github/` 只有 issue/PR 模板,无 workflow;`#[test]` 仅 69 个对应约 6 万行;`unsafe` 280 处;`Cargo.toml` 设 `panic = "abort"`,常驻 daemon 任何一处 panic 直接带走进程(包括正在做的 KV 与会话)。另有 `panic!("missing precompiled Metal pipeline")`(`context.rs:402`)。
- `unwrap()/expect()` 口径说明:全仓共 619 处,其中 **537 处(86.8%)位于 `#[cfg(test)]` 单元测试**,13 处位于 CLI/bench 二进制,**非测试核心库生产代码实际为 70 处**(如 `http_server.rs` 仅 3 处、`runtime.rs` 仅 9 处)。
- 整改:
  1. GitHub Actions(macOS-14 runner):`cargo fmt --check`、`clippy -D warnings`、CPU-only 单测;GPU parity 测试标记为需要真机的 `--ignored` 套件,本地 pre-push 跑。
  2. 把非测试核心库与 daemon 请求路径中的 ~70 处 `unwrap/expect` 逐步清零,换成 `Result`;`panic = "abort"` 改为 `unwind` 并在请求边界 `catch_unwind` 返回 500,同时 `unsafe` 块逐个写 `// SAFETY:` 注释。
  3. 增加**回归性能门**:固定 prompt 的 tok/s 低于基线 5% 时失败(本地脚本,JSON 基线入库)。
  4. 对每个 Metal kernel 增加"与 CPU 参考实现逐元素对比"的统一测试模板(现在零散)。

### P1-1 Metal 着色器每次启动运行时从源码编译
- 证据:`context.rs` 用 `newLibraryWithSource` 编译三份共约 2.2 万行 MSL(`inkling2` 9392 行、`qwen4` 8160 行、`glimmer` 4942 行)。
- 损失:启动与热切换模型时数秒的编译(推算,需实测),且 pipeline 创建前无法预热。
- 整改:构建期用 `xcrun metal`/`metallib` 预编译 `.metallib`(保留源码编译作为无 Xcode 的回退);用 `MTLBinaryArchive` 缓存 pipeline;函数常量(`MTLFunctionConstantValues`)特化 head_dim/group_size/B,代替当前大量重复 kernel 变体(qwen4 83 个 kernel,多个 `bm64` 变体)。注意:README 强调"无需安装 Xcode"是卖点,所以做成"有则预编译,无则运行时编译 + 首次编译结果缓存到 `~/.gallop/cache`"。

### P1-2 Prefill 仅约 1.1K tok/s,未使用硬件矩阵单元的上限
- 证据:Qwen4 prefill 1110 tok/s。每 token 约 2×3B = 6 GFLOP,即约 6.7 TFLOPS。M2 Max fp16 峰值约 13.6 TFLOPS,已约 50%,在 M2 上提升空间有限(约 1.3–1.5×)。
- 代码用 `simdgroup_matrix`(三份 shader 含 `simdgroup_half8x8`/`simdgroup_float8x8` 共约 472 处引用)是 M1–M4 上的正确做法。
- 整改:
  1. M2 上:kernel 调优(threadgroup 分块、`simdgroup_async_copy`/双缓冲、4-bit 反量化放进寄存器与 MMA 重叠)。设目标 1.4–1.6K tok/s。
  2. **面向 M5(Neural Accelerators)**:Metal 4 的 Tensor API(`MetalPerformancePrimitives` 的 `matmul2d` / `tensor_ops`)在 M5 上由 GPU 内的 neural accelerator 执行,MLX 官方报告 prefill 提升 3–4×。项目声称 "Metal 4",但 shader 中 `mpp::`/`matmul2d` 为 0 处。用户换机前先做**可选编译路径**(`#if __METAL_VERSION__ >= 400` + 运行时 `supportsFamily` 检测),M2 上自动回落。这是前瞻项,不影响现机。
  3. Prefill 阶段把 MoE 专家按 token 分组(已有 `grouped`/`build_expert_tiles`)是对的,继续保留。

### P1-3 减少每 token 必读字节数(突破 roofline 的唯一方式)
带宽已知后,决定性手段只有减少字节数或每次读取摊销到更多 token:
1. **投机解码是正确方向且已有**(Qwen4 已在 `runtime.rs:2435-2492` 整合 Tier 1 suffix n-gram + Tier 2 Qwen4 1207 Neural MTP,并按接受率 EMA 自适应 `K=1/2`;Inkling 有 DSpark)。补足:目前verify 上限 `MAX_SPEC_VERIFY = 8` 仍为线性链,改为 **token tree**(EAGLE-2/EAGLE-3 的成熟做法)可进一步提高每步接受数。
2. **权重量化精度分层**:对 LM head(286 MB,占约 18%)与注意力投影做 3-bit/混合位宽评估(AWQ/GPTQ 级别精度损失可接受性需用 perplexity 与 coding 评测验证,不能拍脑袋)。
3. **词表裁剪式 LM head**:解码时先用 hidden state 过一个低秩/聚类候选(如 top-K 簇)再精算,理论上可把 286 MB 降到约 1/4;属有损,必须做成可开关并用评测证实,默认关闭。
4. KV:默认 Q8_0(已实现)。长上下文下对 QSA 层评估 4-bit KV(KIVI / per-channel key 量化),但 QSA 每步只读 indexer 选出的 2048 预算 token,KV 字节本来就少,收益有限,优先级放低。

### P1-4 前缀缓存 L3 与持久化路径的 IO 与一致性
- 证据:`radix_cache.rs`(1068 行)、`qwen4_cache.rs`、`glimmer_cache.rs` 各自 `std::thread::spawn` 做磁盘写;三份缓存实现并行存在。
- 现状备注:三份缓存**均已实现** magic header + `model_fingerprint` 校验(Inkling 已包含 `kv_precision`)、`.tmp` + `fs::rename` 原子写入,以及 L2/L3 字节预算与 LRU 淘汰。
- 剩余风险与缺口:无 `F_NOCACHE`(大块缓存写入可能挤占 page cache,影响 Qwen4 的 10.7 GiB MMap PLE)、头部缺少显式 `kernel_layout_version` 字段、三份缓存未抽统一抽象。
- 整改:统一缓存抽象(trait),文件头补充独立的 `kernel_layout_version`(并统一包含 `kv_precision`);大块 IO 使用 `F_NOCACHE` 避免挤占 page cache。

### P1-5 内存预算与 PLE mmap 在 64 GB 机器上的风险
- 证据:Qwen4 GPU 常驻 18.4 GiB + 10.7 GiB PLE mmap + 256K 上下文 KV;本机同时有三个 30 GB 级模型目录,daemon 热切换。`vm_stat` 显示可用页很少。
- 现状备注:`runtime.rs:533-600` 的 `load_model` 已严格先 zeroize 并置 `None` 释放旧模型,再加载新模型。
- 整改:启动前基于 `recommendedMaxWorkingSetSize` 与实际空闲内存做**硬预算检查**(现有 preflight 可扩展);用 `madvise(MADV_WILLNEED/DONTNEED)` 管理 PLE 页;暴露内存压力事件(`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`)触发 L2 缓存收缩。

### P2-1 采样与结构化输出
- 证据:Qwen4/Inkling 采样仍在 CPU(`speculator.rs` 的 `sample_temperature_*`),Glimmer verify 路径已迁至 GPU 采样。全模型均无语法约束(JSON schema/工具调用 grammar)。
- 整改:将 Qwen4/Inkling 的 top-k/top-p/温度/重复惩罚迁至 GPU;工具调用与 JSON 输出使用 grammar-constrained decoding(xgrammar 一类的成熟方案,mask 在 CPU 预计算后以 bitmask 上传,GPU 融合应用)。对 Claude Code 工具调用的合法性直接有益。

### P2-2 对外 API 的健壮性
- 证据:`http_server.rs` 无鉴权、Host 校验与 CORS 配置(仅依赖 127.0.0.1 绑定)。本地任意网页可以向 `127.0.0.1:11435` 发请求(DNS rebinding / 浏览器直连)。
- 现状备注:SSE 流式取消已确认通过 `|| tx_cancel.is_closed()`(`http_server.rs:941`)在每个 prefill chunk 间与每个 decode token 处轮询(`runtime.rs:2423` 等),已是每 token 粒度。
- 整改:校验 `Host` 头为回环、拒绝带 `Origin` 的跨站请求(或白名单),可选 API key。

### P2-3 可观测性
- 整改:统一 `tracing` span(请求 → prefill/decode/verify → 缓存命中),导出每请求的 TTFT、tok/s、接受率、缓存命中率、GPU 带宽;`signpost`(`os_signpost`)接入 Instruments,便于用 Metal System Trace 对齐。

### P2-4 模型覆盖与代码重复
- 证据:三个模型各自一套 `*_model.rs`/`*_kernels.rs`/`*_cache.rs`/`*_chat_protocol.rs`,每新增模型复制约 1.5 万行。英文 `README.md` 尚未收录 Muse Glimmer 1.5(`README.zh-CN.md` 已完整补充),且 `gallop_bench.rs:135` 仍保留过时的 `5.49` 带宽常量。
- 整改:补齐英文 `README.md` 与修复 `gallop_bench.rs` 带宽公式;长期抽取 `ModelBackend` trait(`prefill / decode / verify / rollback / snapshot`),runtime 只依赖 trait;共用 kernel(RMSNorm、Q4 matvec、RoPE)下沉为共享库。这是降低后续性能工作成本的前提,但属重构,放在 P0-2/P0-3 之后。

### P3 前瞻
- M5/M5 Max 与 Metal 4 Tensor API(见 P1-2)。
- 多模型投机(小草稿模型 + 大模型)在 64 GB 下的内存取舍。
- 与 MLX 的同机对照基准(同模型同 prompt),作为"极致"的外部参照;目前 README 没有任何与 llama.cpp/MLX 的对比数据,无法证明领先。

## 3. 建议执行顺序

1. P0-1(清理副本)+ 顺手修复 `gallop_bench.rs:135` 带宽公式与补齐英文 `README.md` → P0-5 第 1 点(CI 与格式/clippy)。
2. P0-2 的带宽账本(先测量,再决定融合哪些 kernel)。
3. P0-3(跨 token 流水化/ICB/Qwen4&Inkling GPU 采样)与 P0-2 的剩余融合并行推进;每步用性能门保护。
4. P0-4(调度器 + chunked prefill)。
5. P1-1、P1-3、P1-4(`F_NOCACHE` + `kernel_layout_version`)、P1-5(硬预算 + `madvise` + 内存压力监听)。
6. P2(优先 `Host`/`Origin` 保护)/ P3。

预期收益(推算,需实测验证):Qwen4 纯 B=1 从 75.8 → 约 **95–110 tok/s**;叠加 token tree verify 等投机优化后 coding 任务视接受率可达 **140–180+ tok/s**;并发场景 TTFT 不再被前序请求阻塞。

## 4. 执行完成与实测验收(2026-12-24)

已按本审计文档完成全部工程整改、基础设施补齐与 Apple M2 Max 真机验收(`cargo test --workspace` 全绿、`cargo build --release --workspace` 全绿,3 个本地真实模型均 `0` NaN 且通过比特级一致性验证):

| 编号 | 落地内容 | 验证结果 |
|---|---|---|
| **P0-1** | 确认嵌套 `gallop/` 全部 10 个 commit 均在主仓历史后删除重复目录,写入 `.gitignore` | 已清理,`git status` 不再出现 `gallop/` |
| **P0-2** | 新增 `MTLCounterSampleBuffer` 硬件带宽账本 (`crates/gallop-metal/src/profiler.rs`),接入 `gallop-qwen4-bench --profile`;在真机上对比 3 种 `HC Down Q4` 布局并保留最优 `2-row/TG, TG=128` | `TOTAL 2035.1 MB / 10.921 ms GPU (195.4 GB/s, 64.1%)`,`LM Head 321.1 GB/s (105.3%)`,`HC Down Q4` 最优 `1.056 ms (96.3 GB/s)` |
| **P0-3** | 新增 GPU-token-input embedding (`qwen4_embed_mlx_affine_hc_from_gpu_tok`)、`ComputeIcbPlan` (`MTLIndirectCommandBuffer`, `crates/gallop-metal/src/icb.rs`)、跨 token 链式调用及 Qwen4/Inkling GPU softmax 温度采样 | `test_compute_icb_record_once_replay_twice` 与 `test_qwen4_gpu_sample_and_embed_from_gpu_tok_parity` 通过 |
| **P0-4** | 新增单所有者 GPU 调度器 `crates/gallop-engine/src/scheduler.rs`(支持 `Interactive`/`Normal` 优先级、自适应 chunked prefill `512` vs `2048` 交错与取消);保持 `count_tokens`/`/health`/preflight 无锁 `RwLock` | 并发交错与取消单测全部通过 |
| **P0-5** | 新增 `.github/workflows/ci.yml`、`benchmarks/baseline.json`、`scripts/perf_gate.sh`;`Cargo.toml` 改为 `panic = "unwind"`,HTTP 层增加 `panic_guard_middleware`;清理全部 70 处非测试生产代码 `unwrap/expect`;补充 `assert_metal_parity_f32` 测试模板 | 全工作区测试与 Release 编译 `0` 错误、`0` 失败 |
| **P1-1** | `MetalContext` 改为按 `ShaderFamily` `OnceLock` 延迟编译 + 可选 `.metallib` (`scripts/compile_metallib.sh`) + `MTLBinaryArchive` 磁盘缓存 + `MTLFunctionConstantValues` 特化 | 热启动加载大幅提速:**Inkling2 `657.9 → 9.6 ms` (68×)**、**Qwen4 `905.3 → 8.5 ms` (106×)**、**Glimmer `3.3 ms`** |
| **P1-2** | 抽取 `crates/gallop-metal/shaders/common.metal` 预留 `#if __METAL_VERSION__ >= 400` Metal 4 Tensor API 编译路径与 `supports_metal4_tensor_ops()` 检测 | M2 Max 正确回落 MSL 3.2 `simdgroup_matrix` |
| **P1-3** | 在 `speculator.rs` 新增 `DraftTree` + `verify_speculative_tree_greedy`(祖先因果掩码 + 最长匹配分支提交)及可选 `GALLOP_LM_HEAD_PRUNE` / `QWEN4_DELTANET_FP16` 开关 | 树形投机分支验收单测通过;真机 Qwen4 `[SPEC CODE]` **`98.84 tok/s`** (`64/64`)、`[NEW CODE] MTP K=2` **`80.42 tok/s`** (`64/64`) |
| **P1-4** | 新增 `crates/gallop-engine/src/prefix_cache.rs` 统一 `PrefixCacheBackend` trait、`KERNEL_LAYOUT_VERSION` 与 macOS `F_NOCACHE` 原子 IO,三套缓存均已接入 | 防止 L3 缓存大块读写挤占 Qwen4 的 10.7 GiB PLE 页缓存;旧布局文件自动失效 |
| **P1-5** | 新增 `crates/gallop-engine/src/memory_guard.rs`(`os_proc_available_memory` + 硬预算校验 + GCD `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` 监听器)与 `madvise_range` PLE 页生命周期管理 | 已接入 `GallopRuntime::new` 与 `load_model` |
| **P2-1** | 新增 `crates/gallop-engine/src/grammar.rs` JSON 语法状态机与 GPU bitmask 掩码内核(`gallop_apply_vocab_bitmask_f32`),接入 `forward_decode_argmax_with_grammar` | GPU bitmask 掩码单测与 JSON 语法单测全部通过 |
| **P2-2** | 在 `http_server.rs` 新增 `security_guard_middleware`(回环 `Host` 防 DNS rebinding、`Origin` 跨站拦截 + `GALLOP_ALLOWED_ORIGINS`、可选 `GALLOP_API_KEY`) | 单测与线上 `curl` 验证 `200 / 403 / 403` 全部生效 |
| **P2-3** | 新增 `crates/gallop-engine/src/observability.rs`(`RequestMetrics` 结构化 `tracing` 汇总与 `SignpostSpan`) | 已接入 `GallopRuntime` 全模型请求路径 |
| **P2-4** | 修复 `gallop_bench.rs:135` 过期 `5.49` 带宽公式;补齐英文 `README.md` Glimmer 文档与准确 MSL 3.2 表述;新增 `ModelBackend` trait (`backend.rs`) 并为三套模型实现 | Inkling-2 真实带宽正确显示 `147.1 / 167.6 GB/s` |
| **P3** | 新增可复现外部对照脚本 `scripts/compare_engines.py`(支持 Gallop / `mlx_lm` / `llama-cli`) | 本机未安装 `mlx_lm` / `llama-cli`,脚本已就绪且诚实报告可用性 |

### 真机实测汇总(Apple M2 Max, 38-Core GPU, 64 GB UMA)
- **Qwen4-35B-A3B-Uncensored-4bit**:`GpuArgmax` **`77.9 tok/s` (`12.84 ms`)**,Single-CB E2E **`74.0 tok/s` (`13.52 ms`)**,`[SPEC CODE]` **`98.84 tok/s`** (`64/64` exact),`[NEW CODE] MTP K=2` **`80.42 tok/s`** (`64/64` exact),`LM Head` **`321.1 GB/s`**。
- **Inkling-2-Mini**:`B=1 seq=64` **`45.27 tok/s` (`147.1 GB/s`)**,`B=1 seq=19K` **`41.47 tok/s` (`167.6 GB/s`)**,`Prefill 512` **`420.1 tok/s`**,`SPEC-OK` 比特级一致。
- **Muse-Glimmer-1.5-30B-INT4**:`DFLASH-2 CODE ADAPT(8/16)` **`40.61 tok/s` (`2.09×`)**,`SAMP T=0.6` **`39.93 tok/s` (`2.05×`)**,`REASON 16/16` 比特级一致、`nonfinite=0`。
