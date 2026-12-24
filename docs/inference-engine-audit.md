# Gallop 推理引擎审计报告与整改方案

目标硬件:Apple M2 Max(38 核 GPU,64 GB UMA,约 400 GB/s 理论带宽,实测可达约 305 GB/s)。
目标场景:单用户本地 coding agent(Claude Code / Pi),B=1 解码为主,长上下文、多轮前缀复用。

## 0. 方法与证据边界

- 依据:对 `crates/` 的静态阅读与 grep 统计、`~/.gallop/models` 里 `config.json` 的实际参数、README 自报数据。
- 未做:没有重跑基准。本机已有 `gallopd` 常驻并加载了 Muse-Glimmer,再跑 30 GB 模型会争抢统一内存和 GPU,会污染结果。标记为"推算"的数字是我的估算,整改前需用 Instruments / `gallop-qwen4-bench --profile` 复测。
- 代码规模:约 6 万行有效代码(`gallop/` 下是一份重复副本,见 P0-1)。

## 1. 第一性原理:B=1 解码的理论上限

B=1 解码受内存带宽限制:`tok/s ≤ 有效带宽 / 每 token 必读字节数`。

Qwen4-35B-A3B(4-bit,group 64,每权重约 0.5625 B 含 scale/bias),按 `config.json` 估算每 token 读取量:

| 部分 | 估算 |
|---|---|
| 8 个路由专家 ×40 层(3×2048×512 参数/专家) | ≈ 566 MB |
| 共享专家 ×40 层 | ≈ 71 MB |
| 30 层 Gated DeltaNet 投影 | ≈ 565 MB |
| 10 层 QSA 注意力投影 | ≈ 106 MB |
| LM head(248320×2048) | ≈ 286 MB |
| 合计(推算) | ≈ 1.6 GB |

305 GB/s 下的理论上限约 **5.2 ms/token ≈ 190 tok/s**。README 报告的 B=1 是 13.19 ms(75.8 tok/s),**只达到约 40% 的 roofline**。README 的 "305 GB/s" 只在 LM head 一个 kernel 上成立,不是端到端。端到端有约 8 ms/token 的可回收空间,这是最大的单项收益。

Inkling-2-Mini:22.7 ms × 241.8 GB/s ≈ 5.5 GB/token,达到约 79% 的带宽,已较接近上限。剩余收益来自减少字节数(见 P1-3),不是调 kernel。

结论:Qwen4 的瓶颈不是"带宽不够",是"没有把带宽吃满"。优先找出这 8 ms 去哪了。

## 2. 问题列表与整改方案

优先级:P0 = 正确性/工程风险或最大性能收益;P1 = 显著性能收益;P2 = 能力补全;P3 = 前瞻。

### P0-1 仓库里有一份完整重复副本 `gallop/`
- 现象:`gallop/` 是未跟踪的嵌套 git 仓库,含全套 crates,文件行数与 `crates/` 大面积相同(如 `qwen4_model.rs` 4876 行两份),且部分已漂移(`model.rs` 2359 vs 2361 行,`runtime.rs` 2515 vs 3310 行,缺 glimmer)。Cursor worker 的 `--worker-dir` 指向它。
- 风险:改错副本、grep 命中重复、构建/审计混乱。
- 整改:确认 `gallop/` 无独有改动后移出仓库(或加入 `.gitignore`),worker 指向根目录。一次性工作,半小时。

### P0-2 Qwen4 解码只达约 40% roofline,且无逐 kernel 带宽账本
- 证据:第 1 节。`profile_decode_stages` 只给阶段耗时,没有"每个 kernel 的字节数 / 耗时 / 达成带宽"。
- 整改:
  1. 建立 **带宽账本**:每个 dispatch 声明理论读写字节,用 `MTLCounterSampleBuffer`(stage boundary 采样)记录 GPU 时间戳,输出 `GB/s` 和占 roofline 百分比表。用它定位损失来自哪几个 kernel(DeltaNet 状态读写、Hyper-Connections 4 流混合、MoE 路由小 kernel、norm/残差等细碎 elementwise)。
  2. 融合:每层碎 kernel 的启动与 barrier 开销在 B=1 上占比大(40 层 × 十几个 dispatch,Apple GPU 每次 dependent dispatch 约数微秒)。把 `RMSNorm+量化 matvec`、`SwiGLU+down+残差累加`、`HC 混合+norm` 融合。
  3. DeltaNet 状态(32 头 × 128×128 fp32 = 2 MB/层 ×30 层 ≈ 63 MB,每步读+写 ≈ 126 MB,约占 8% 字节)考虑 fp16/bf16 存储前先做精度评估;bit-exact 回滚要求需保留,只能选对 verify 路径外的存储格式。
  4. 目标:B=1 ≤ 7.5 ms/token(≥ 130 tok/s,roofline 70%)。
- 验收:带宽账本里主要 kernel 均 ≥ 250 GB/s,或有明确的 latency-bound 解释。

### P0-3 Metal 命令缓冲每 token 一次 CPU 往返
- 证据:`forward_chunk_impl` 末尾 `commit(); waitUntilCompleted()`;`waitUntilCompleted` 在代码里 18 处。解码循环为 "GPU 出 token → CPU 读回 → 再编码下一个 CB"。
- 损失:CPU 编码 + commit + 唤醒延迟每 token 约 0.2–0.5 ms(推算),且 GPU 在两个 CB 间空转。
- 整改(按成熟度):
  1. **预编码 + 双缓冲流水**:下一 token 的 CB 在 GPU 执行当前 CB 时就编码好,token id 由 GPU 端 argmax 写入共享 buffer,下一 CB 的 embedding 直接从该 buffer 读(已有 `gpu_argmax`,缺的是链式 CB 与 `MTLSharedEvent`/事件串联,不再 wait)。
  2. **Indirect Command Buffer(ICB)** 录制整个解码步的 dispatch 一次,之后每 token 只更新 position/seq 常量。MSL 3.x 起对 compute 的 ICB 已稳定,llama.cpp/MLX 也在往此方向走。
  3. 采样型解码把 top-k/top-p/temperature 搬到 GPU(现在 `forward_decode_logits_slice` 回读 248320×4 B ≈ 1 MB logits 在 CPU 采样),只回读 1 个 u32。
- 验收:`gpu_argmax` 路径 GPU idle 比例 < 3%(用 Metal System Trace 看)。

### P0-4 全局互斥锁导致引擎只能串行服务
- 证据:`runtime.rs` 的 `inner: Mutex<RuntimeInner>`,`generate_chat_with_hooks` 在整个生成期间持锁;排队上限 `MAX_QUEUED_REQUESTS = 12`。Claude Code 会并发发 sub-agent 请求、标题生成、`count_tokens`,第二个请求要等第一个整段生成完。
- 整改:
  1. 引入 **调度器线程**(单一 GPU 所有者)+ 请求队列,锁只保护队列而非整个生成。
  2. **Chunked prefill 与 decode 交错**:长 prefill 按 chunk(现为 2048)切开,每个 chunk 之间让出给在线 decode 请求,避免一次 2 s 的 prefill 冻住所有流(这是 vLLM/SGLang 已成熟的 chunked-prefill + continuous batching 思路)。
  3. 单机多请求的现实收益:B=2..4 的 decode 共享权重读取,总吞吐近线性增长(权重字节不变),已有 `B=2..8` verify kernel 可复用。
  4. `count_tokens` / 健康检查 / telemetry 不得进入 GPU 锁。
- 验收:两个并发请求时第二个的 TTFT 不随第一个生成长度增长。

### P0-5 没有 CI,测试稀薄,错误处理风险高
- 证据:`.github/` 只有 issue/PR 模板,无 workflow;`#[test]` 仅 69 个对应约 6 万行;`unwrap()/expect()` 619 处;`unsafe` 280 处;`Cargo.toml` 设 `panic = "abort"`,常驻 daemon 任何一处 panic 直接带走进程(包括正在做的 KV 与会话)。另有 `panic!("missing precompiled Metal pipeline")`。
- 整改:
  1. GitHub Actions(macOS-14 runner):`cargo fmt --check`、`clippy -D warnings`、CPU-only 单测;GPU parity 测试标记为需要真机的 `--ignored` 套件,本地 pre-push 跑。
  2. 把 daemon 的请求路径中 `unwrap/expect` 逐步清零,换成 `Result`;`panic = "abort"` 改为 `unwind` 并在请求边界 `catch_unwind` 返回 500,同时 unsafe 块逐个写 `// SAFETY:` 注释。
  3. 增加**回归性能门**:固定 prompt 的 tok/s 低于基线 5% 时失败(本地脚本,JSON 基线入库)。
  4. 对每个 Metal kernel 增加"与 CPU 参考实现逐元素对比"的统一测试模板(现在零散)。

### P1-1 Metal 着色器每次启动运行时从源码编译
- 证据:`context.rs` 用 `newLibraryWithSource` 编译三份共约 2.2 万行 MSL(`inkling2` 9392 行、`qwen4` 8160 行、`glimmer` 4942 行)。
- 损失:启动与热切换模型时数秒的编译(推算,需实测),且 pipeline 创建前无法预热。
- 整改:构建期用 `xcrun metal`/`metallib` 预编译 `.metallib`(保留源码编译作为无 Xcode 的回退);用 `MTLBinaryArchive` 缓存 pipeline;函数常量(`MTLFunctionConstantValues`)特化 head_dim/group_size/B,代替当前大量重复 kernel 变体(qwen4 83 个 kernel,多个 `bm64` 变体)。注意:README 强调"无需安装 Xcode"是卖点,所以做成"有则预编译,无则运行时编译 + 首次编译结果缓存到 `~/.gallop/cache`"。

### P1-2 Prefill 仅约 1.1K tok/s,未使用硬件矩阵单元的上限
- 证据:Qwen4 prefill 1110 tok/s。每 token 约 2×3B = 6 GFLOP,即约 6.7 TFLOPS。M2 Max fp16 峰值约 13.6 TFLOPS,已约 50%,在 M2 上提升空间有限(约 1.3–1.5×)。
- 代码用 `simdgroup_matrix`(三份 shader 共 360 处引用)是 M1–M4 上的正确做法。
- 整改:
  1. M2 上:kernel 调优(threadgroup 分块、`simdgroup_async_copy`/双缓冲、4-bit 反量化放进寄存器与 MMA 重叠)。设目标 1.4–1.6K tok/s。
  2. **面向 M5(Neural Accelerators)**:Metal 4 的 Tensor API(`MetalPerformancePrimitives` 的 `matmul2d` / `tensor_ops`)在 M5 上由 GPU 内的 neural accelerator 执行,MLX 官方报告 prefill 提升 3–4×。项目声称 "Metal 4",但 shader 中 `mpp::`/`matmul2d` 为 0 处。用户换机前先做**可选编译路径**(`#if __METAL_VERSION__ >= 400` + 运行时 `supportsFamily` 检测),M2 上自动回落。这是前瞻项,不影响现机。
  3. Prefill 阶段把 MoE 专家按 token 分组(已有 `grouped`/`build_expert_tiles`)是对的,继续保留。

### P1-3 减少每 token 必读字节数(突破 roofline 的唯一方式)
带宽已知后,决定性手段只有减少字节数或每次读取摊销到更多 token:
1. **投机解码是正确方向且已有**(suffix n-gram + DSpark MTP)。补足:Qwen4 的 MTP 层(`mtp_num_hidden_layers: 1`,已有 `gallop-pack-qwen4-mtp`)与 n-gram 并行,按接受率自适应;树形(tree attention)verify 目前上限 `MAX_SPEC_VERIFY = 8` 线性链,改为 **token tree**(EAGLE-2/EAGLE-3 的成熟做法)可提高每步接受数。
2. **权重量化精度分层**:对 LM head(286 MB,占约 18%)与注意力投影做 3-bit/混合位宽评估(AWQ/GPTQ 级别精度损失可接受性需用 perplexity 与 coding 评测验证,不能拍脑袋)。
3. **词表裁剪式 LM head**:解码时先用 hidden state 过一个低秩/聚类候选(如 top-K 簇)再精算,理论上可把 286 MB 降到约 1/4;属有损,必须做成可开关并用评测证实,默认关闭。
4. KV:默认 Q8_0(已实现)。长上下文下对 QSA 层评估 4-bit KV(KIVI / per-channel key 量化),但 QSA 每步只读 indexer 选出的 2048 预算 token,KV 字节本来就少,收益有限,优先级放低。

### P1-4 前缀缓存 L3 与持久化路径的 IO 与一致性
- 证据:`radix_cache.rs`(1068 行)、`qwen4_cache.rs`、`glimmer_cache.rs` 各自 `std::thread::spawn` 做磁盘写;三份缓存实现并行存在。
- 风险:模型 KV/state 布局变动后旧 L3 文件的版本校验、崩溃时半写文件、磁盘空间上限与淘汰策略。
- 整改:统一缓存抽象(trait),文件头写入 `model_hash + kernel_layout_version + kv_precision`,写入用临时文件 + `rename` 原子替换,设置总容量上限与 LRU 淘汰;大块 IO 用 `F_NOCACHE` 避免挤占 page cache(Qwen4 的 10.7 GiB MMap PLE 依赖 page cache,缓存写入不应把它挤出去)。

### P1-5 内存预算与 PLE mmap 在 64 GB 机器上的风险
- 证据:Qwen4 GPU 常驻 18.4 GiB + 10.7 GiB PLE mmap + 256K 上下文 KV;本机同时有三个 30 GB 级模型目录,daemon 热切换。`vm_stat` 显示可用页很少。
- 整改:启动前基于 `recommendedMaxWorkingSetSize` 与实际空闲内存做**硬预算检查**(现有 preflight 可扩展),热切换先释放旧模型再加载并校验;用 `madvise(MADV_WILLNEED/DONTNEED)` 管理 PLE 页;暴露内存压力事件(`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`)触发 L2 缓存收缩。

### P2-1 采样与结构化输出
- 证据:采样在 CPU(`speculator.rs` 的 `sample_temperature_*`),需要读回完整 logits。无语法约束(JSON schema/工具调用 grammar)。
- 整改:GPU 端 top-k/top-p/温度/重复惩罚;工具调用与 JSON 输出使用 grammar-constrained decoding(xgrammar 一类的成熟方案,mask 在 CPU 预计算后以 bitmask 上传,GPU 融合应用)。对 Claude Code 工具调用的合法性直接有益。

### P2-2 对外 API 的健壮性
- 证据:`http_server.rs` 无鉴权与 CORS 配置(仅依赖 127.0.0.1 绑定)。本地任意网页可以向 `127.0.0.1:11435` 发请求(DNS rebinding / 浏览器直连)。
- 整改:校验 `Host` 头为回环、拒绝带 `Origin` 的跨站请求(或白名单),可选 API key;`/v1/messages` 的流式取消要确保 GPU 端及时中止(现有 `is_cancelled` 轮询粒度需确认为每 token)。

### P2-3 可观测性
- 整改:统一 `tracing` span(请求 → prefill/decode/verify → 缓存命中),导出每请求的 TTFT、tok/s、接受率、缓存命中率、GPU 带宽;`signpost`(`os_signpost`)接入 Instruments,便于用 Metal System Trace 对齐。

### P2-4 模型覆盖与代码重复
- 证据:三个模型各自一套 `*_model.rs`/`*_kernels.rs`/`*_cache.rs`/`*_chat_protocol.rs`,Glimmer 在 README 中未出现。每新增模型复制约 1.5 万行。
- 整改:抽取 `ModelBackend` trait(`prefill / decode / verify / rollback / snapshot`),runtime 只依赖 trait;共用 kernel(RMSNorm、Q4 matvec、RoPE)下沉为共享库。这是降低后续性能工作成本的前提,但属重构,放在 P0-2/P0-3 之后。

### P3 前瞻
- M5/M5 Max 与 Metal 4 Tensor API(见 P1-2)。
- 多模型投机(小草稿模型 + 大模型)在 64 GB 下的内存取舍。
- 与 MLX 的同机对照基准(同模型同 prompt),作为"极致"的外部参照;目前 README 没有任何与 llama.cpp/MLX 的对比数据,无法证明领先。

## 3. 建议执行顺序

1. P0-1(清理副本)→ P0-5 第 1 点(CI 与格式/clippy)。
2. P0-2 的带宽账本(先测量,再决定融合哪些 kernel)。
3. P0-3(流水化/ICB/GPU 采样)与 P0-2 的融合并行推进;每步用性能门保护。
4. P0-4(调度器 + chunked prefill)。
5. P1-1、P1-3、P1-4、P1-5。
6. P2/P3。

预期收益(推算,需实测验证):Qwen4 B=1 从 75.8 → 约 120–140 tok/s;投机场景叠加后 coding 任务可到 150–200 tok/s;并发场景 TTFT 不再被前序请求阻塞。
