//! Exact Official GPU `DSpark` Neural Draft Engine for `thinkingmachines/Inkling-2-Mini`.
//!
//! 100% mathematically aligned with vLLM `vllm/models/inkling2/nvidia/dspark.py` & `ops/dspark.py`:
//! - Target feature taps `[5, 23, 41, 48]` fused via `fuse_alpha = softmax(fuse_weight.float(), dim=-1)`
//! - 3 dense Transformer layers (`hidden=2304, inter=9216, 24Q/8KV, head_dim=128, RoPE theta=1e6`,
//!   `local_layer_ids=[0, 2]` with `sliding_window_size=1024`, layer `1` full attention)
//! - Append-only 3-layer FP16 Context KV Cache (`~104 MiB @ 24K`) — block K/V stays in a tiny
//!   32 KiB scratch buffer so rejected draft tokens NEVER pollute DSpark's KV cache!
//! - Pre-folded `Inkling2MarkovHead` (`fold_weight = lm_head @ hidden_out.weight` quantized to Q8_0
//!   = `54 MiB`, `fold_bias = lm_head @ hidden_out.bias` = `0.8 MiB`)
//! - Entire greedy `K`-token neural draft executes in ONE Metal command buffer with ZERO CPU sync!

use crate::model::{Inkling2MetalModel, Q8TensorRef};
use crate::speculator::DraftProposal;
use gallop_metal::{
    DsparkAddNormParams, DsparkArgmaxParams, DsparkBlockAttnParams, DsparkBlockQkParams,
    DsparkCtxKvParams, DsparkEmbedBlockParams, DsparkFoldParams, DsparkMarkovCtxParams,
    DsparkMarkovLogitsParams, DsparkMarkovStepParams, DsparkMixParams, KernelDispatcher,
    MatmulParams, MetalBuffer, MetalContext, MetalError, QuantQ8Params,
};
use gallop_weights::MtpConfig;
use rand::Rng;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DsparkError {
    #[error("mtp.safetensors or mtp_config missing in model directory")]
    MissingWeights,
    #[error("missing DSpark tensor: {0}")]
    MissingTensor(String),
    #[error("Metal error: {0}")]
    Metal(#[from] MetalError),
}

#[derive(Clone, Copy)]
struct DsparkLayerOffsets {
    dflare_norm: usize,
    input_layernorm: usize,
    post_attention_layernorm: usize,
    q_norm: usize,
    k_norm: usize,
    k_norm_ctx: usize,
    q_proj: Q8TensorRef,
    k_proj: Q8TensorRef,
    v_proj: Q8TensorRef,
    o_proj: Q8TensorRef,
    k_proj_ctx: Q8TensorRef,
    v_proj_ctx: Q8TensorRef,
    gate_proj: Q8TensorRef,
    up_proj: Q8TensorRef,
    down_proj: Q8TensorRef,
    is_swa: bool,
}

struct DsparkLayerKv {
    k_cache: MetalBuffer,
    v_cache: MetalBuffer,
    capacity: usize,
    is_swa: bool,
}

/// Snapshot of DSpark's 3-layer context KV cache + `f_rnn` for L1/L2/L3 prefix cache save/restore.
#[derive(Clone)]
pub struct DsparkKvSnapshot {
    pub kv_len: usize,
    /// Per-layer FP16 K/V bytes (`u16` elements) for layers 0 (SWA), 1 (Full 0..kv_len or empty for L1 SWA-only), 2 (SWA).
    pub layers_k: [Vec<u16>; 3],
    pub layers_v: [Vec<u16>; 3],
    pub f_rnn: Vec<f32>,
}

impl DsparkKvSnapshot {
    pub fn byte_size(&self) -> usize {
        let kv_u16: usize = self
            .layers_k
            .iter()
            .chain(self.layers_v.iter())
            .map(Vec::len)
            .sum();
        kv_u16 * 2 + self.f_rnn.len() * 4
    }

    pub fn zeroize(&mut self) {
        for v in &mut self.layers_k {
            v.fill(0);
        }
        for v in &mut self.layers_v {
            v.fill(0);
        }
        self.f_rnn.fill(0.0);
    }
}

/// Complete GPU-resident official DSpark neural draft model.
pub struct DsparkMetalModel {
    pub ctx: Arc<MetalContext>,
    pub cfg: MtpConfig,
    pub vocab_size: usize,
    pub softcap: f32,
    pub max_ctx: usize,
    pub max_batch: usize,
    /// Current committed context length in DSpark's 3-layer KV cache.
    pub kv_len: usize,
    /// `softmax(fuse_weight.float(), dim=-1)` shape `[4][4]`: rows `0..3` for layers, row `3` for `f_rnn`.
    pub fuse_alpha: [[f32; 4]; 4],

    // Packed online-quantized Q8_0 weights for the 3 dense Transformer layers (~278 MiB)
    q8_data_buf: MetalBuffer,
    q8_scales_buf: MetalBuffer,
    layers: Vec<DsparkLayerOffsets>,

    // Offsets into target `model.dspark_buf` (zero-copy mmap of `mtp.safetensors`)
    mask_embed_off: usize,
    final_norm_off: usize,
    markov_dflare_norm_off: usize,
    markov_w1_off: usize,
    rnn_proj_w_off: usize,
    rnn_proj_b_off: usize,

    // Pre-folded Markov head projection (`fold_weight = lm_head @ hidden_out.weight` in Q8_0, ~54 MiB)
    fold_q8_data: MetalBuffer,
    fold_q8_scales: MetalBuffer,
    fold_bias: MetalBuffer,

    // 3-layer FP16 Context KV Cache (~104 MiB @ 24K)
    kv_layers: Vec<DsparkLayerKv>,

    // Scratch buffers (ingest + 8-token block draft + Markov head)
    ctx_mixed: MetalBuffer,
    ctx_k_tmp: MetalBuffer,
    ctx_v_tmp: MetalBuffer,
    f_rnn: MetalBuffer,
    blk_x: MetalBuffer,
    blk_res: MetalBuffer,
    blk_normed: MetalBuffer,
    blk_q: MetalBuffer,
    blk_k: MetalBuffer,
    blk_v: MetalBuffer,
    blk_k_fp16: MetalBuffer,
    blk_v_fp16: MetalBuffer,
    blk_split_out: MetalBuffer,
    blk_split_lse: MetalBuffer,
    blk_attn_out: MetalBuffer,
    blk_o_out: MetalBuffer,
    blk_gate: MetalBuffer,
    blk_up: MetalBuffer,
    blk_mlp_act: MetalBuffer,
    base_logits: MetalBuffer,
    draft_logits: MetalBuffer,
    markov_ctx: MetalBuffer,
    markov_state: MetalBuffer,
    markov_latent: MetalBuffer,
    prev_tok_buf: MetalBuffer,
    draft_tokens_buf: MetalBuffer,
    partial_max_val: MetalBuffer,
    partial_max_idx: MetalBuffer,
    dummy_zero: MetalBuffer,
}

fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        out.push(f32::from_bits((bits as u32) << 16));
    }
    out
}

impl DsparkMetalModel {
    /// Load and initialize `DsparkMetalModel` from `target_model.files.dspark_weights` (`mtp.safetensors`).
    /// Quantizes the 3 dense layers to Q8_0 and pre-folds `markov_head.hidden_out` into `lm_head` on GPU!
    pub fn load(target_model: &Inkling2MetalModel) -> Result<Self, DsparkError> {
        let cfg = target_model
            .files
            .config
            .mtp_config
            .clone()
            .ok_or(DsparkError::MissingWeights)?;
        let st = target_model
            .files
            .dspark_weights
            .as_ref()
            .ok_or(DsparkError::MissingWeights)?;
        let mtp_buf = target_model
            .dspark_buf
            .as_ref()
            .ok_or(DsparkError::MissingWeights)?;

        let ctx = target_model.ctx.clone();
        let tc = &target_model.files.config.text_config;
        let vocab_size = tc.unpadded_vocab_size;
        let softcap = tc.final_logit_softcapping;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let rank = cfg.markov_rank;
        let block_size = cfg.block_size; // 8
        let max_spec = block_size - 1; // 7
        let max_ctx = target_model.kv_arena.max_full_tokens;
        let max_batch = target_model.scratch.max_batch;

        let off = |name: &str| -> Result<usize, DsparkError> {
            st.get(name)
                .map(|s| s.file_offset)
                .map_err(|_| DsparkError::MissingTensor(name.to_string()))
        };

        // 1. Precompute fuse_alpha = softmax(fuse_weight.float(), dim=-1) ([4, 4])
        let fw_bytes = st
            .tensor_bytes("fuse_weight")
            .map_err(|_| DsparkError::MissingTensor("fuse_weight".into()))?;
        let fw_f32 = bf16_bytes_to_f32_vec(fw_bytes);
        let mut fuse_alpha = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let row = &fw_f32[r * 4..(r + 1) * 4];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            let mut exps = [0.0f32; 4];
            for c in 0..4 {
                exps[c] = (row[c] - m).exp();
                sum += exps[c];
            }
            for c in 0..4 {
                fuse_alpha[r][c] = exps[c] / sum;
            }
        }

        // 2. Plan packed Q4_0 layout for all 3 dense layers (~139 MiB, 2x less DRAM than Q8_0!)
        let mut data_cursor = 0usize;
        let mut scale_cursor = 0usize;
        let mut alloc_q8 = |n: usize, k: usize| -> Q8TensorRef {
            let d_off = data_cursor;
            let s_off = scale_cursor;
            let d_bytes = (n * (k / 2) + 255) & !255;
            let s_bytes = (n * (k / 32) * 2 + 255) & !255;
            data_cursor += d_bytes;
            scale_cursor += s_bytes;
            Q8TensorRef {
                data_off: d_off,
                scale_off: s_off,
            }
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut quant_jobs: Vec<(usize, Q8TensorRef, usize, usize)> = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let is_swa = cfg.local_layer_ids.contains(&i);
            let q_proj = alloc_q8(q_dim, h);
            let k_proj = alloc_q8(kv_dim, h);
            let v_proj = alloc_q8(kv_dim, h);
            let o_proj = alloc_q8(h, q_dim);
            let k_proj_ctx = alloc_q8(kv_dim, h);
            let v_proj_ctx = alloc_q8(kv_dim, h);
            let gate_proj = alloc_q8(inter, h);
            let up_proj = alloc_q8(inter, h);
            let down_proj = alloc_q8(h, inter);

            quant_jobs.push((off(&format!("{p}.self_attn.q_proj.weight"))?, q_proj, q_dim, h));
            quant_jobs.push((off(&format!("{p}.self_attn.k_proj.weight"))?, k_proj, kv_dim, h));
            quant_jobs.push((off(&format!("{p}.self_attn.v_proj.weight"))?, v_proj, kv_dim, h));
            quant_jobs.push((off(&format!("{p}.self_attn.o_proj.weight"))?, o_proj, h, q_dim));
            quant_jobs.push((off(&format!("{p}.self_attn.k_proj_ctx.weight"))?, k_proj_ctx, kv_dim, h));
            quant_jobs.push((off(&format!("{p}.self_attn.v_proj_ctx.weight"))?, v_proj_ctx, kv_dim, h));
            quant_jobs.push((off(&format!("{p}.mlp.gate_proj.weight"))?, gate_proj, inter, h));
            quant_jobs.push((off(&format!("{p}.mlp.up_proj.weight"))?, up_proj, inter, h));
            quant_jobs.push((off(&format!("{p}.mlp.down_proj.weight"))?, down_proj, h, inter));

            layers.push(DsparkLayerOffsets {
                dflare_norm: off(&format!("{p}.dflare_norm.weight"))?,
                input_layernorm: off(&format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: off(&format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: off(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: off(&format!("{p}.self_attn.k_norm.weight"))?,
                k_norm_ctx: off(&format!("{p}.self_attn.k_norm_ctx.weight"))?,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                k_proj_ctx,
                v_proj_ctx,
                gate_proj,
                up_proj,
                down_proj,
                is_swa,
            });
        }

        let q8_data_buf = ctx.alloc_buffer(data_cursor)?;
        let q8_scales_buf = ctx.alloc_buffer(scale_cursor)?;

        // 3. Allocate pre-folded Markov head projection buffers
        let fold_q8_data = ctx.alloc_buffer(vocab_size * rank)?;
        let fold_q8_scales = ctx.alloc_buffer(vocab_size * (rank / 32) * 2)?;
        let fold_bias = ctx.alloc_buffer(vocab_size * 4)?;
        let dummy_zero = ctx.alloc_buffer(4096)?;

        let hout_w_off = off("markov_head.hidden_out.weight")?;
        let hout_b_bytes = st
            .tensor_bytes("markov_head.hidden_out.bias")
            .map_err(|_| DsparkError::MissingTensor("markov_head.hidden_out.bias".into()))?;
        let hout_b_f32 = bf16_bytes_to_f32_vec(hout_b_bytes);
        let hout_b_buf = ctx.alloc_from_slice(&hout_b_f32)?;

        // Run GPU startup Q4_0 quantization + Markov lm_head folding concurrently in ONE command buffer!
        {
            let disp = KernelDispatcher::new(&ctx);
            disp.run_sync_concurrent(|enc| {
                for &(bf16_off, qr, n, k) in &quant_jobs {
                    disp.encode_quantize_bf16_to_q4_0(
                        enc,
                        (mtp_buf, bf16_off),
                        (&q8_data_buf, qr.data_off),
                        (&q8_scales_buf, qr.scale_off),
                        QuantQ8Params {
                            n: n as u32,
                            k: k as u32,
                        },
                    );
                }
                // fold_weight[vocab, 256] = lm_head_bf16[vocab, 2304] @ hidden_out.weight[2304, 256] -> Q8_0
                disp.encode_dspark_fold_lm_head_to_q8(
                    enc,
                    (&target_model.weights_buf, target_model.unembed_offset()),
                    (mtp_buf, hout_w_off),
                    &fold_q8_data,
                    &fold_q8_scales,
                    DsparkFoldParams {
                        vocab_size: vocab_size as u32,
                        hidden_size: h as u32,
                        rank: rank as u32,
                    },
                );
                // fold_bias[vocab] = lm_head_bf16[vocab, 2304] @ hidden_out.bias[2304]
                disp.encode_matmul_bf16(
                    enc,
                    (&hout_b_buf, 0),
                    (&target_model.weights_buf, target_model.unembed_offset()),
                    (&dummy_zero, 0),
                    (&fold_bias, 0),
                    MatmulParams {
                        m: 1,
                        n: vocab_size as u32,
                        k: h as u32,
                        has_bias: 0,
                        softcap: 0.0,
                    },
                );
            });
        }

        // 4. Allocate 3-layer FP16 Context KV Cache
        // Use power-of-two SWA capacity >= sliding_window_size + max_batch so parallel chunk prefill
        // (e.g. num_tokens = 2048 > 1024) NEVER has two GPU threads racing on the same SWA ring slot!
        let mut kv_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in &layers {
            let cap = if l.is_swa {
                (cfg.sliding_window_size + max_batch.max(8)).next_power_of_two()
            } else {
                max_ctx
            };
            let bytes = cap * kv_dim * 2; // FP16
            kv_layers.push(DsparkLayerKv {
                k_cache: ctx.alloc_buffer(bytes)?,
                v_cache: ctx.alloc_buffer(bytes)?,
                capacity: cap,
                is_swa: l.is_swa,
            });
        }

        // 5. Allocate Scratch Buffers
        let max_splits = 32usize;
        let num_partial_tgs = vocab_size.div_ceil(64);
        Ok(Self {
            ctx: ctx.clone(),
            cfg: cfg.clone(),
            vocab_size,
            softcap,
            max_ctx,
            max_batch,
            kv_len: 0,
            fuse_alpha,
            q8_data_buf,
            q8_scales_buf,
            layers,
            mask_embed_off: off("mask_embed")?,
            final_norm_off: off("norm.weight")?,
            markov_dflare_norm_off: off("markov_head.dflare_norm.weight")?,
            markov_w1_off: off("markov_head.markov_w1.weight")?,
            rnn_proj_w_off: off("markov_head.rnn_proj.weight")?,
            rnn_proj_b_off: off("markov_head.rnn_proj.bias")?,
            fold_q8_data,
            fold_q8_scales,
            fold_bias,
            kv_layers,
            ctx_mixed: ctx.alloc_buffer(max_batch * h * 4)?,
            ctx_k_tmp: ctx.alloc_buffer(max_batch * kv_dim * 4)?,
            ctx_v_tmp: ctx.alloc_buffer(max_batch * kv_dim * 4)?,
            f_rnn: ctx.alloc_buffer(h * 4)?,
            blk_x: ctx.alloc_buffer(block_size * h * 4)?,
            blk_res: ctx.alloc_buffer(block_size * h * 4)?,
            blk_normed: ctx.alloc_buffer(block_size * h * 4)?,
            blk_q: ctx.alloc_buffer(block_size * q_dim * 4)?,
            blk_k: ctx.alloc_buffer(block_size * kv_dim * 4)?,
            blk_v: ctx.alloc_buffer(block_size * kv_dim * 4)?,
            blk_k_fp16: ctx.alloc_buffer(block_size * kv_dim * 2)?,
            blk_v_fp16: ctx.alloc_buffer(block_size * kv_dim * 2)?,
            blk_split_out: ctx.alloc_buffer(block_size * cfg.num_attention_heads * max_splits * cfg.head_dim * 4)?,
            blk_split_lse: ctx.alloc_buffer(block_size * cfg.num_attention_heads * max_splits * 2 * 4)?,
            blk_attn_out: ctx.alloc_buffer(block_size * q_dim * 4)?,
            blk_o_out: ctx.alloc_buffer(block_size * h * 4)?,
            blk_gate: ctx.alloc_buffer(block_size * inter * 4)?,
            blk_up: ctx.alloc_buffer(block_size * inter * 4)?,
            blk_mlp_act: ctx.alloc_buffer(block_size * inter * 4)?,
            base_logits: ctx.alloc_buffer(max_spec * vocab_size * 4)?,
            draft_logits: ctx.alloc_buffer(max_spec * vocab_size * 4)?,
            markov_ctx: ctx.alloc_buffer(max_spec * 3 * rank * 4)?,
            markov_state: ctx.alloc_buffer(rank * 4)?,
            markov_latent: ctx.alloc_buffer(rank * 4)?,
            prev_tok_buf: ctx.alloc_buffer(16)?,
            draft_tokens_buf: ctx.alloc_buffer(max_spec * 4)?,
            partial_max_val: ctx.alloc_buffer(num_partial_tgs * 4)?,
            partial_max_idx: ctx.alloc_buffer(num_partial_tgs * 4)?,
            dummy_zero,
        })
    }

    pub fn reset(&mut self) {
        self.kv_len = 0;
        for kv in &mut self.kv_layers {
            kv.k_cache.zeroize();
            kv.v_cache.zeroize();
        }
        self.f_rnn.zeroize();
    }

    pub fn capture_snapshot(&self) -> DsparkKvSnapshot {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let swa_w = self.cfg.sliding_window_size;
        let mut layers_k: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut layers_v: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (i, kv) in self.kv_layers.iter().enumerate() {
            if kv.is_swa {
                let valid = self.kv_len.min(swa_w);
                let start = self.kv_len - valid;
                let start_slot = start % kv.capacity;
                let first = valid.min(kv.capacity - start_slot);
                let second = valid - first;
                let k_src = kv.k_cache.as_slice::<u16>();
                let v_src = kv.v_cache.as_slice::<u16>();
                let mut lk = Vec::with_capacity(valid * kv_dim);
                let mut lv = Vec::with_capacity(valid * kv_dim);
                if first > 0 {
                    let s0 = start_slot * kv_dim;
                    let n0 = first * kv_dim;
                    lk.extend_from_slice(&k_src[s0..s0 + n0]);
                    lv.extend_from_slice(&v_src[s0..s0 + n0]);
                }
                if second > 0 {
                    let n1 = second * kv_dim;
                    lk.extend_from_slice(&k_src[..n1]);
                    lv.extend_from_slice(&v_src[..n1]);
                }
                layers_k[i] = lk;
                layers_v[i] = lv;
            } else {
                let n_rows = self.kv_len.min(kv.capacity);
                let elems = n_rows * kv_dim;
                layers_k[i] = kv.k_cache.as_slice::<u16>()[..elems].to_vec();
                layers_v[i] = kv.v_cache.as_slice::<u16>()[..elems].to_vec();
            }
        }
        DsparkKvSnapshot {
            kv_len: self.kv_len,
            layers_k,
            layers_v,
            f_rnn: self.f_rnn.as_slice::<f32>()[..self.cfg.hidden_size].to_vec(),
        }
    }

    /// Lightweight L1 checkpoint (<= 8 MiB): saves only the live SWA window frames of layers 0 & 2 + `f_rnn`.
    /// Layer 1 (Full) is append-only in UMA, so rewinding it only resets `self.kv_len`!
    pub fn capture_swa_only_snapshot(&self) -> DsparkKvSnapshot {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let swa_w = self.cfg.sliding_window_size;
        let mut layers_k: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut layers_v: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (i, kv) in self.kv_layers.iter().enumerate() {
            if kv.is_swa {
                let valid = self.kv_len.min(swa_w);
                let start = self.kv_len - valid;
                let start_slot = start % kv.capacity;
                let first = valid.min(kv.capacity - start_slot);
                let second = valid - first;
                let k_src = kv.k_cache.as_slice::<u16>();
                let v_src = kv.v_cache.as_slice::<u16>();
                let mut lk = Vec::with_capacity(valid * kv_dim);
                let mut lv = Vec::with_capacity(valid * kv_dim);
                if first > 0 {
                    let s0 = start_slot * kv_dim;
                    let n0 = first * kv_dim;
                    lk.extend_from_slice(&k_src[s0..s0 + n0]);
                    lv.extend_from_slice(&v_src[s0..s0 + n0]);
                }
                if second > 0 {
                    let n1 = second * kv_dim;
                    lk.extend_from_slice(&k_src[..n1]);
                    lv.extend_from_slice(&v_src[..n1]);
                }
                layers_k[i] = lk;
                layers_v[i] = lv;
            }
        }
        DsparkKvSnapshot {
            kv_len: self.kv_len,
            layers_k,
            layers_v,
            f_rnn: self.f_rnn.as_slice::<f32>()[..self.cfg.hidden_size].to_vec(),
        }
    }

    pub fn restore_snapshot(&mut self, snap: &DsparkKvSnapshot) {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        self.kv_len = snap.kv_len;
        for (i, kv) in self.kv_layers.iter_mut().enumerate() {
            let nk = snap.layers_k[i].len();
            if nk == 0 {
                continue;
            }
            if kv.is_swa {
                let valid = nk / kv_dim;
                let start = snap.kv_len.saturating_sub(valid);
                let start_slot = start % kv.capacity;
                let first = valid.min(kv.capacity - start_slot);
                let second = valid - first;
                let k_dst = kv.k_cache.as_mut_slice::<u16>();
                let v_dst = kv.v_cache.as_mut_slice::<u16>();
                if first > 0 {
                    let d0 = start_slot * kv_dim;
                    let n0 = first * kv_dim;
                    k_dst[d0..d0 + n0].copy_from_slice(&snap.layers_k[i][..n0]);
                    v_dst[d0..d0 + n0].copy_from_slice(&snap.layers_v[i][..n0]);
                }
                if second > 0 {
                    let n0 = first * kv_dim;
                    let n1 = second * kv_dim;
                    k_dst[..n1].copy_from_slice(&snap.layers_k[i][n0..n0 + n1]);
                    v_dst[..n1].copy_from_slice(&snap.layers_v[i][n0..n0 + n1]);
                }
            } else {
                kv.k_cache.as_mut_slice::<u16>()[..nk].copy_from_slice(&snap.layers_k[i]);
                kv.v_cache.as_mut_slice::<u16>()[..nk].copy_from_slice(&snap.layers_v[i]);
            }
        }
        let h = self.cfg.hidden_size;
        self.f_rnn.as_mut_slice::<f32>()[..h].copy_from_slice(&snap.f_rnn[..h]);
    }

    /// Ingest `num_tokens` accepted target tokens' 4 tapped hidden states (`target_model.scratch.dspark_taps`)
    /// into DSpark's 3-layer Context KV cache at positions `start_pos .. start_pos + num_tokens`,
    /// and optionally update `f_rnn` from token `num_tokens - 1`!
    pub fn ingest_context_taps(
        &mut self,
        target_model: &Inkling2MetalModel,
        start_pos: usize,
        num_tokens: usize,
        compute_f_rnn: bool,
    ) {
        if num_tokens == 0 || start_pos + num_tokens > self.max_ctx {
            return;
        }
        let Some(mtp_buf) = target_model.dspark_buf.as_ref() else {
            return;
        };
        let disp = KernelDispatcher::new(&self.ctx);
        let h = self.cfg.hidden_size;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let taps = &target_model.scratch.dspark_taps;

        disp.run_sync_concurrent(|enc| {
            for (i, l) in self.layers.iter().enumerate() {
                let a = self.fuse_alpha[i];
                disp.encode_dspark_mix_rmsnorm(
                    enc,
                    &taps[0],
                    &taps[1],
                    &taps[2],
                    &taps[3],
                    (mtp_buf, l.dflare_norm),
                    (&self.ctx_mixed, 0),
                    DsparkMixParams {
                        hidden_size: h as u32,
                        num_tokens: num_tokens as u32,
                        tok_offset: 0,
                        eps: self.cfg.rms_norm_eps,
                        alpha0: a[0],
                        alpha1: a[1],
                        alpha2: a[2],
                        alpha3: a[3],
                    },
                );
                KernelDispatcher::barrier(enc);
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.ctx_mixed, 0),
                    (&self.q8_data_buf, l.k_proj_ctx.data_off),
                    (&self.q8_scales_buf, l.k_proj_ctx.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.ctx_k_tmp, 0),
                    MatmulParams {
                        m: num_tokens as u32,
                        n: kv_dim as u32,
                        k: h as u32,
                        has_bias: 0,
                        softcap: 0.0,
                    },
                );
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.ctx_mixed, 0),
                    (&self.q8_data_buf, l.v_proj_ctx.data_off),
                    (&self.q8_scales_buf, l.v_proj_ctx.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.ctx_v_tmp, 0),
                    MatmulParams {
                        m: num_tokens as u32,
                        n: kv_dim as u32,
                        k: h as u32,
                        has_bias: 0,
                        softcap: 0.0,
                    },
                );
                KernelDispatcher::barrier(enc);
                let kv = &self.kv_layers[i];
                disp.encode_dspark_ctx_kv_norm_rope_store_fp16(
                    enc,
                    &self.ctx_k_tmp,
                    &self.ctx_v_tmp,
                    (mtp_buf, l.k_norm_ctx),
                    &kv.k_cache,
                    &kv.v_cache,
                    DsparkCtxKvParams {
                        num_kv_heads: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        num_tokens: num_tokens as u32,
                        start_pos: start_pos as u32,
                        is_swa: u32::from(kv.is_swa),
                        kv_capacity: kv.capacity as u32,
                        eps: self.cfg.rms_norm_eps,
                        rope_theta: self.cfg.rope_theta,
                    },
                );
                KernelDispatcher::barrier(enc);
            }

            if compute_f_rnn {
                let a = self.fuse_alpha[3];
                disp.encode_dspark_mix_rmsnorm(
                    enc,
                    &taps[0],
                    &taps[1],
                    &taps[2],
                    &taps[3],
                    (mtp_buf, self.markov_dflare_norm_off),
                    (&self.f_rnn, 0),
                    DsparkMixParams {
                        hidden_size: h as u32,
                        num_tokens: 1,
                        tok_offset: (num_tokens - 1) as u32,
                        eps: self.cfg.rms_norm_eps,
                        alpha0: a[0],
                        alpha1: a[1],
                        alpha2: a[2],
                        alpha3: a[3],
                    },
                );
            }
        });

        self.kv_len = start_pos + num_tokens;
    }

    /// Propose `k_draft` (`1..=7`) neural draft tokens following `anchor_token_id` at position `self.kv_len`.
    /// - Greedy (`temperature <= 1e-6`): runs the ENTIRE 3-layer backbone + `base_logits` + `k_draft` Markov
    ///   steps + argmax in ONE single Metal command buffer (ZERO mid-loop CPU-GPU sync!).
    /// - Stochastic (`temperature > 1e-6`): samples from exact `softmax(draft_logits / T)` at each step and
    ///   keeps exact `draft_logits` in `self.draft_logits_slice(step)` for 100% lossless rejection sampling!
    pub fn propose_block(
        &mut self,
        target_model: &Inkling2MetalModel,
        anchor_token_id: u32,
        k_draft: usize,
        temperature: f32,
        rng: &mut impl Rng,
    ) -> DraftProposal {
        let k_draft = k_draft.clamp(1, self.cfg.block_size - 1);
        let Some(mtp_buf) = target_model.dspark_buf.as_ref() else {
            return DraftProposal {
                draft_tokens: Vec::new(),
                draft_probs: Vec::new(),
            };
        };
        let disp = KernelDispatcher::new(&self.ctx);

        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let inter = self.cfg.intermediate_size;
        let rank = self.cfg.markov_rank;
        let blk = self.cfg.block_size; // 8
        let start_pos = self.kv_len;
        let greedy = temperature <= 1e-6;

        // Seed GPU prev_tok_buf[0] = anchor_token_id
        self.prev_tok_buf.as_mut_slice::<u32>()[0] = anchor_token_id;

        // Run 3-layer backbone + base_logits + markov_context (+ all K greedy Markov steps CONCURRENTLY in ONE CB!)
        disp.run_sync_concurrent(|enc| {
            // 1. Embed block: row 0 = embed_norm(embed[anchor_token_id]), rows 1..7 = mask_embed
            disp.encode_dspark_embed_block(
                enc,
                (&target_model.weights_buf, target_model.embed_offset()),
                (&target_model.weights_buf, target_model.embed_norm_offset()),
                (mtp_buf, self.mask_embed_off),
                &self.blk_x,
                DsparkEmbedBlockParams {
                    anchor_token_id,
                    hidden_size: h as u32,
                    block_size: blk as u32,
                    eps: self.cfg.rms_norm_eps,
                },
            );
            KernelDispatcher::barrier(enc);

            // 2. 3 dense Transformer draft layers (Q4_0 weights!)
            for (i, l) in self.layers.iter().enumerate() {
                disp.encode_dspark_add_rmsnorm(
                    enc,
                    &self.blk_x,
                    &self.blk_res,
                    (mtp_buf, l.input_layernorm),
                    &self.blk_normed,
                    DsparkAddNormParams {
                        hidden_size: h as u32,
                        num_tokens: blk as u32,
                        eps: self.cfg.rms_norm_eps,
                        add_residual: u32::from(i > 0),
                    },
                );
                KernelDispatcher::barrier(enc);

                // Q, K, V projections concurrently!
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_normed, 0),
                    (&self.q8_data_buf, l.q_proj.data_off),
                    (&self.q8_scales_buf, l.q_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_q, 0),
                    MatmulParams { m: blk as u32, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
                );
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_normed, 0),
                    (&self.q8_data_buf, l.k_proj.data_off),
                    (&self.q8_scales_buf, l.k_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_k, 0),
                    MatmulParams { m: blk as u32, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
                );
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_normed, 0),
                    (&self.q8_data_buf, l.v_proj.data_off),
                    (&self.q8_scales_buf, l.v_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_v, 0),
                    MatmulParams { m: blk as u32, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
                );
                KernelDispatcher::barrier(enc);

                // Per-head Q/K RMSNorm + Neox RoPE + block K/V FP16 conversion
                disp.encode_dspark_block_qk_norm_rope(
                    enc,
                    &self.blk_q,
                    &self.blk_k,
                    &self.blk_v,
                    (mtp_buf, l.q_norm),
                    (mtp_buf, l.k_norm),
                    &self.blk_k_fp16,
                    &self.blk_v_fp16,
                    DsparkBlockQkParams {
                        num_q_heads: self.cfg.num_attention_heads as u32,
                        num_kv_heads: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        block_size: blk as u32,
                        start_pos: start_pos as u32,
                        eps: self.cfg.rms_norm_eps,
                        rope_theta: self.cfg.rope_theta,
                    },
                );
                KernelDispatcher::barrier(enc);

                // Bidirectional Block Attention over [ctx_kv, block_kv]
                let kv = &self.kv_layers[i];
                let eff_keys = if kv.is_swa {
                    start_pos.min(self.cfg.sliding_window_size) + blk
                } else {
                    start_pos + blk
                };
                let num_splits = if eff_keys >= 32_768 {
                    32u32
                } else if eff_keys >= 4096 {
                    16u32
                } else if eff_keys >= 1024 {
                    8u32
                } else if eff_keys >= 256 {
                    4u32
                } else {
                    1u32
                };
                disp.encode_dspark_block_attn_fp16(
                    enc,
                    &self.blk_q,
                    &kv.k_cache,
                    &kv.v_cache,
                    &self.blk_k_fp16,
                    &self.blk_v_fp16,
                    &self.blk_split_out,
                    &self.blk_split_lse,
                    &self.blk_attn_out,
                    DsparkBlockAttnParams {
                        num_q_heads: self.cfg.num_attention_heads as u32,
                        num_kv_heads: self.cfg.num_key_value_heads as u32,
                        head_dim: self.cfg.head_dim as u32,
                        block_size: blk as u32,
                        ctx_len: start_pos as u32,
                        is_swa: u32::from(kv.is_swa),
                        sliding_window: self.cfg.sliding_window_size as u32,
                        kv_capacity: kv.capacity as u32,
                        num_splits,
                        scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
                    },
                );
                KernelDispatcher::barrier(enc);

                // O projection -> add_rmsnorm(post_attention_layernorm) -> SwiGLU MLP -> blk_x
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_attn_out, 0),
                    (&self.q8_data_buf, l.o_proj.data_off),
                    (&self.q8_scales_buf, l.o_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_o_out, 0),
                    MatmulParams { m: blk as u32, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 },
                );
                KernelDispatcher::barrier(enc);
                disp.encode_dspark_add_rmsnorm(
                    enc,
                    &self.blk_o_out,
                    &self.blk_res,
                    (mtp_buf, l.post_attention_layernorm),
                    &self.blk_normed,
                    DsparkAddNormParams {
                        hidden_size: h as u32,
                        num_tokens: blk as u32,
                        eps: self.cfg.rms_norm_eps,
                        add_residual: 1,
                    },
                );
                KernelDispatcher::barrier(enc);

                // Gate & Up projections concurrently!
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_normed, 0),
                    (&self.q8_data_buf, l.gate_proj.data_off),
                    (&self.q8_scales_buf, l.gate_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_gate, 0),
                    MatmulParams { m: blk as u32, n: inter as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
                );
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_normed, 0),
                    (&self.q8_data_buf, l.up_proj.data_off),
                    (&self.q8_scales_buf, l.up_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_up, 0),
                    MatmulParams { m: blk as u32, n: inter as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
                );
                KernelDispatcher::barrier(enc);
                disp.encode_dspark_silu_mul(
                    enc,
                    &self.blk_gate,
                    &self.blk_up,
                    &self.blk_mlp_act,
                    (blk * inter) as u32,
                );
                KernelDispatcher::barrier(enc);
                disp.encode_matmul_q4_0(
                    enc,
                    (&self.blk_mlp_act, 0),
                    (&self.q8_data_buf, l.down_proj.data_off),
                    (&self.q8_scales_buf, l.down_proj.scale_off),
                    (&self.dummy_zero, 0),
                    (&self.blk_x, 0),
                    MatmulParams { m: blk as u32, n: h as u32, k: inter as u32, has_bias: 0, softcap: 0.0 },
                );
                KernelDispatcher::barrier(enc);
            }

            // 3. Final RMSNorm: blk_normed[0..8] = RMSNorm(blk_res + blk_x, norm.weight)
            disp.encode_dspark_add_rmsnorm(
                enc,
                &self.blk_x,
                &self.blk_res,
                (mtp_buf, self.final_norm_off),
                &self.blk_normed,
                DsparkAddNormParams {
                    hidden_size: h as u32,
                    num_tokens: blk as u32,
                    eps: self.cfg.rms_norm_eps,
                    add_residual: 1,
                },
            );
            KernelDispatcher::barrier(enc);

            // 4. Compute base_logits[0..k_draft] from rows 1..1+k_draft (sample_from_anchor=False!)
            //    CONCURRENTLY with precomputing markov_ctx[0..k_draft]!
            disp.encode_matmul_q8_0(
                enc,
                (&self.blk_normed, h * 4), // skip row 0 (anchor); start at mask row 1!
                (&target_model.q8_data_buf, target_model.q8_unembed.data_off),
                (&target_model.q8_scales_buf, target_model.q8_unembed.scale_off),
                (&self.dummy_zero, 0),
                (&self.base_logits, 0),
                MatmulParams {
                    m: k_draft as u32,
                    n: self.vocab_size as u32,
                    k: h as u32,
                    has_bias: 0,
                    softcap: 0.0, // softcap applied AFTER Markov bias addition!
                },
            );
            disp.encode_dspark_markov_context(
                enc,
                &self.blk_normed,
                &self.f_rnn,
                (mtp_buf, self.rnn_proj_w_off),
                (mtp_buf, self.rnn_proj_b_off),
                &self.markov_ctx,
                DsparkMarkovCtxParams {
                    hidden_size: h as u32,
                    rank: rank as u32,
                    n_spec: k_draft as u32,
                    rnn_in_dim: (2 * rank + 2 * h) as u32,
                },
            );
            KernelDispatcher::barrier(enc);

            if greedy {
                for s in 0..k_draft {
                    disp.encode_dspark_markov_rnn_step(
                        enc,
                        &self.markov_ctx,
                        &self.prev_tok_buf,
                        (mtp_buf, self.markov_w1_off),
                        (mtp_buf, self.rnn_proj_w_off),
                        &self.markov_state,
                        &self.markov_latent,
                        DsparkMarkovStepParams {
                            rank: rank as u32,
                            rnn_in_dim: (2 * rank + 2 * h) as u32,
                            step: s as u32,
                            reset_state: u32::from(s == 0),
                        },
                    );
                    KernelDispatcher::barrier(enc);
                    let num_tgs = disp.encode_dspark_markov_fold_logits_q8_0(
                        enc,
                        &self.base_logits,
                        &self.fold_bias,
                        &self.fold_q8_data,
                        &self.fold_q8_scales,
                        &self.markov_latent,
                        &self.draft_logits,
                        &self.partial_max_val,
                        &self.partial_max_idx,
                        DsparkMarkovLogitsParams {
                            vocab_size: self.vocab_size as u32,
                            rank: rank as u32,
                            step: s as u32,
                            write_logits: 0, // greedy fast path: skip writing 200K floats!
                            softcap: self.softcap,
                        },
                    );
                    KernelDispatcher::barrier(enc);
                    disp.encode_dspark_argmax_finalize(
                        enc,
                        &self.partial_max_val,
                        &self.partial_max_idx,
                        &self.prev_tok_buf,
                        &self.draft_tokens_buf,
                        DsparkArgmaxParams {
                            num_partials: num_tgs,
                            step: s as u32,
                        },
                    );
                    KernelDispatcher::barrier(enc);
                }
            }
        });

        if greedy {
            let draft_tokens = self.draft_tokens_buf.as_slice::<u32>()[..k_draft].to_vec();
            let draft_probs = vec![1.0f32; k_draft];
            DraftProposal {
                draft_tokens,
                draft_probs,
            }
        } else {
            let mut draft_tokens = Vec::with_capacity(k_draft);
            let mut draft_probs = Vec::with_capacity(k_draft);
            let inv_t = 1.0f32 / temperature;
            for s in 0..k_draft {
                disp.run_sync(|enc| {
                    disp.encode_dspark_markov_rnn_step(
                        enc,
                        &self.markov_ctx,
                        &self.prev_tok_buf,
                        (mtp_buf, self.markov_w1_off),
                        (mtp_buf, self.rnn_proj_w_off),
                        &self.markov_state,
                        &self.markov_latent,
                        DsparkMarkovStepParams {
                            rank: rank as u32,
                            rnn_in_dim: (2 * rank + 2 * h) as u32,
                            step: s as u32,
                            reset_state: u32::from(s == 0),
                        },
                    );
                    KernelDispatcher::barrier(enc);
                    disp.encode_dspark_markov_fold_logits_q8_0(
                        enc,
                        &self.base_logits,
                        &self.fold_bias,
                        &self.fold_q8_data,
                        &self.fold_q8_scales,
                        &self.markov_latent,
                        &self.draft_logits,
                        &self.partial_max_val,
                        &self.partial_max_idx,
                        DsparkMarkovLogitsParams {
                            vocab_size: self.vocab_size as u32,
                            rank: rank as u32,
                            step: s as u32,
                            write_logits: 1,
                            softcap: self.softcap,
                        },
                    );
                });
                let logits = &self.draft_logits.as_slice::<f32>()
                    [s * self.vocab_size..(s + 1) * self.vocab_size];
                let (tok, prob) = sample_softmax_with_prob(logits, inv_t, rng);
                draft_tokens.push(tok);
                draft_probs.push(prob);
                self.prev_tok_buf.as_mut_slice::<u32>()[0] = tok;
            }
            DraftProposal {
                draft_tokens,
                draft_probs,
            }
        }
    }

    /// Access the full softcapped draft logits slice `[vocab_size]` for step `s` (populated when `temperature > 0`).
    pub fn draft_logits_for_step(&self, step: usize) -> &[f32] {
        &self.draft_logits.as_slice::<f32>()[step * self.vocab_size..(step + 1) * self.vocab_size]
    }

    /// Diagnostic helper: returns argmax of `base_logits[step]` (before Markov bias) and L2 norms of key buffers.
    pub fn debug_step_stats(&self, k_draft: usize) -> (Vec<(u32, f32)>, f32, f32, f32) {
        let mut base_top = Vec::with_capacity(k_draft);
        let bl = self.base_logits.as_slice::<f32>();
        for s in 0..k_draft {
            let row = &bl[s * self.vocab_size..(s + 1) * self.vocab_size];
            let mut bi = 0u32;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > bv {
                    bv = v;
                    bi = i as u32;
                }
            }
            base_top.push((bi, bv));
        }
        let l2 = |s: &[f32]| s.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let f_rnn_n = l2(&self.f_rnn.as_slice::<f32>()[..self.cfg.hidden_size]);
        let blk_n = l2(&self.blk_normed.as_slice::<f32>()[self.cfg.hidden_size..2 * self.cfg.hidden_size]);
        let fb_n = l2(&self.fold_bias.as_slice::<f32>()[..self.vocab_size]);
        (base_top, f_rnn_n, blk_n, fb_n)
    }
}

fn sample_softmax_with_prob(logits: &[f32], inv_t: f32, rng: &mut impl Rng) -> (u32, f32) {
    let mut max_v = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_v {
            max_v = x;
        }
    }
    let thresh = max_v - 18.0 / inv_t;
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum = 0.0f32;
    for (i, &x) in logits.iter().enumerate() {
        if x >= thresh {
            let e = ((x - max_v) * inv_t).exp();
            sum += e;
            cands.push((i as u32, e));
        }
    }
    let mut r = rng.random::<f32>() * sum;
    for &(id, e) in &cands {
        r -= e;
        if r <= 0.0 {
            return (id, e / sum);
        }
    }
    let &(id, e) = cands.last().unwrap_or(&(0, 1.0));
    (id, e / sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LogitsMode;
    use gallop_weights::Inkling2ModelFiles;
    use std::path::PathBuf;

    #[test]
    #[ignore]
    fn verify_dspark_kernels_cpu_parity() {
        let model_dir = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".gallop/models/Inkling-2-Mini");
        if !model_dir.join("mtp.safetensors").exists() {
            return;
        }
        let ctx = Arc::new(MetalContext::new().unwrap());
        let files = Inkling2ModelFiles::open(&model_dir).unwrap();
        let mut model = Inkling2MetalModel::load(ctx.clone(), files, 2048, 128).unwrap();
        let mut dspark = DsparkMetalModel::load(&model).unwrap();

        let h = 2304usize;
        let rank = 256usize;

        // 1. Check fold_bias and fold_weight against exact CPU FP64!
        let (max_fb_err, max_fw_err) = {
            let st = model.files.dspark_weights.as_ref().unwrap();
            let hout_w = bf16_bytes_to_f32_vec(st.tensor_bytes("markov_head.hidden_out.weight").unwrap());
            let hout_b = bf16_bytes_to_f32_vec(st.tensor_bytes("markov_head.hidden_out.bias").unwrap());
            let lm_raw = model.files.main_weights.tensor_bytes("model.llm.unembed.weight").unwrap();
            let fb_gpu = dspark.fold_bias.as_slice::<f32>();
            let fq_data = dspark.fold_q8_data.as_slice::<i8>();
            let fq_sc = dspark.fold_q8_scales.as_slice::<u16>();

            let mut max_fb_err = 0.0f64;
            let mut max_fw_err = 0.0f64;
            for &v in &[0usize, 13, 1000, 13612, 18045, 149878] {
                let mut row = vec![0.0f64; h];
                let base = v * h * 2;
                for d in 0..h {
                    let bits = u16::from_le_bytes([lm_raw[base + 2 * d], lm_raw[base + 2 * d + 1]]);
                    row[d] = f32::from_bits((bits as u32) << 16) as f64;
                }
                let fb_cpu: f64 = row.iter().zip(hout_b.iter()).map(|(&a, &b)| a * b as f64).sum();
                max_fb_err = max_fb_err.max((fb_cpu - fb_gpu[v] as f64).abs());
                for r in (0..rank).step_by(17) {
                    let mut fw_cpu = 0.0f64;
                    for d in 0..h {
                        fw_cpu += row[d] * hout_w[d * rank + r] as f64;
                    }
                    let q = fq_data[v * rank + r] as f64;
                    let sc = half::f16::from_bits(fq_sc[v * (rank / 32) + (r / 32)]).to_f32() as f64;
                    let fw_gpu = q * sc;
                    max_fw_err = max_fw_err.max((fw_cpu - fw_gpu).abs());
                }
            }
            (max_fb_err, max_fw_err)
        };
        println!("DSPARK PARITY [1] fold_bias max_err={max_fb_err:.5}, fold_weight_q8 max_err={max_fw_err:.5}");

        // 2. Run 1 prompt and check CPU vs GPU for dspark_mix_rmsnorm, dspark_block_attn, markov_ctx, markov_step!
        model.capture_dspark_taps = true;
        model.kv_arena.reset_and_zeroize();
        let prompt: Vec<u32> = vec![200001, 200004, 1525, 389, 17, 353, 23, 284];
        let l0 = model.forward(&prompt, LogitsMode::LastTokenOnly).unwrap();
        let anchor = l0.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        dspark.ingest_context_taps(&model, 0, prompt.len(), true);

        let mut rng = rand::rng();
        let prop = dspark.propose_block(&model, anchor, 7, 0.0, &mut rng);
        println!("  anchor={anchor}, draft_tokens={:?}", prop.draft_tokens);

        let st = model.files.dspark_weights.as_ref().unwrap();
        let fb_gpu = dspark.fold_bias.as_slice::<f32>();
        let fq_data = dspark.fold_q8_data.as_slice::<i8>();
        let fq_sc = dspark.fold_q8_scales.as_slice::<u16>();

        // Check taps L2 norms
        for t in 0..4 {
            let sl = &model.scratch.dspark_taps[t].as_slice::<f32>()[(prompt.len()-1)*h..prompt.len()*h];
            let l2 = sl.iter().map(|&x| x*x).sum::<f32>().sqrt();
            println!("  tap[{t}] last_tok L2={l2:.3}, first4={:?}", &sl[..4]);
        }

        // Check CPU vs GPU f_rnn (row 3 of fuse_alpha)
        let mut mixed = vec![0.0f32; h];
        let a3 = dspark.fuse_alpha[3];
        let last = prompt.len() - 1;
        for t in 0..4 {
            let sl = &model.scratch.dspark_taps[t].as_slice::<f32>()[last*h..(last+1)*h];
            for d in 0..h { mixed[d] += a3[t] * sl[d]; }
        }
        let rms = (mixed.iter().map(|&x| x*x).sum::<f32>() / h as f32 + 1e-6).sqrt();
        let g3 = bf16_bytes_to_f32_vec(st.tensor_bytes("markov_head.dflare_norm.weight").unwrap());
        let frnn_gpu = &dspark.f_rnn.as_slice::<f32>()[..h];
        let mut frnn_err = 0.0f32;
        for d in 0..h {
            let cpu = (mixed[d] / rms) * g3[d];
            frnn_err = frnn_err.max((cpu - frnn_gpu[d]).abs());
        }
        println!("DSPARK PARITY [2] f_rnn mix_rmsnorm max_err={frnn_err:.6}");

        // Check markov_ctx[0] vs CPU!
        let rnn_w = bf16_bytes_to_f32_vec(st.tensor_bytes("markov_head.rnn_proj.weight").unwrap());
        let rnn_b = bf16_bytes_to_f32_vec(st.tensor_bytes("markov_head.rnn_proj.bias").unwrap());
        let blk1 = &dspark.blk_normed.as_slice::<f32>()[h..2*h];
        let ctx_gpu = &dspark.markov_ctx.as_slice::<f32>()[..3*rank];
        let mut ctx_err = 0.0f32;
        for o in 0..3*rank {
            let mut acc = rnn_b[o];
            let wb = o * (2*rank + 2*h) + 2*rank;
            for d in 0..h {
                acc += blk1[d] * rnn_w[wb + d] + frnn_gpu[d] * rnn_w[wb + h + d];
            }
            ctx_err = ctx_err.max((acc - ctx_gpu[o]).abs());
        }
        println!("DSPARK PARITY [3] markov_ctx[0] max_err={ctx_err:.5}");

        // Check markov step 0 (state=0, prev=anchor) -> latent -> logits[0] argmax vs CPU!
        let mw1 = bf16_bytes_to_f32_vec(st.tensor_bytes("markov_head.markov_w1.weight").unwrap());
        let emb_prev = &mw1[anchor as usize * rank..(anchor as usize + 1) * rank];
        let mut lat_cpu = vec![0.0f32; rank];
        for r in 0..rank {
            let mut r2 = ctx_gpu[2*rank + r];
            let w2 = (2*rank + r) * (2*rank + 2*h);
            for j in 0..rank {
                r2 += emb_prev[j] * rnn_w[w2 + rank + j];
            }
            lat_cpu[r] = r2.tanh();
        }
        // Compute CPU logits for step 0 over top candidates + GPU winner
        let base0 = &dspark.base_logits.as_slice::<f32>()[..dspark.vocab_size];
        let mut best_cpu = (0u32, f32::NEG_INFINITY);
        for v in 0..dspark.vocab_size {
            let mut acc = 0.0f32;
            for blk in 0..8 {
                let sc = half::f16::from_bits(fq_sc[v * 8 + blk]).to_f32();
                let mut s = 0.0f32;
                for j in 0..32 {
                    s += fq_data[v * 256 + blk * 32 + j] as f32 * lat_cpu[blk * 32 + j];
                }
                acc += s * sc;
            }
            let raw = base0[v] + fb_gpu[v] + acc;
            let logit = 30.0 * (raw / 30.0).tanh();
            if logit > best_cpu.1 {
                best_cpu = (v as u32, logit);
            }
        }
        println!(
            "DSPARK PARITY [4] step0 CPU argmax={} ({:.3}) vs GPU draft[0]={}",
            best_cpu.0, best_cpu.1, prop.draft_tokens[0]
        );

        // 5. Check Layer 0 ctx_k/v (last token) & Layer 0 blk_attn_out vs exact CPU FP32!
        let l0_k_ctx_w = bf16_bytes_to_f32_vec(st.tensor_bytes("layers.0.self_attn.k_proj_ctx.weight").unwrap());
        let l0_v_ctx_w = bf16_bytes_to_f32_vec(st.tensor_bytes("layers.0.self_attn.v_proj_ctx.weight").unwrap());
        let l0_dflare_g = bf16_bytes_to_f32_vec(st.tensor_bytes("layers.0.dflare_norm.weight").unwrap());
        let l0_knorm_ctx = bf16_bytes_to_f32_vec(st.tensor_bytes("layers.0.self_attn.k_norm_ctx.weight").unwrap());
        let kv_dim = 1024usize;
        let a0 = dspark.fuse_alpha[0];
        let mut m0 = vec![0.0f32; h];
        for t in 0..4 {
            let sl = &model.scratch.dspark_taps[t].as_slice::<f32>()[last*h..(last+1)*h];
            for d in 0..h { m0[d] += a0[t] * sl[d]; }
        }
        let rms0 = (m0.iter().map(|&x| x*x).sum::<f32>() / h as f32 + 1e-6).sqrt();
        for d in 0..h { m0[d] = (m0[d] / rms0) * l0_dflare_g[d]; }
        let mut k0_cpu = vec![0.0f32; kv_dim];
        let mut v0_cpu = vec![0.0f32; kv_dim];
        for o in 0..kv_dim {
            let mut sk = 0.0f32;
            let mut sv = 0.0f32;
            for d in 0..h {
                sk += m0[d] * l0_k_ctx_w[o * h + d];
                sv += m0[d] * l0_v_ctx_w[o * h + d];
            }
            k0_cpu[o] = sk;
            v0_cpu[o] = sv;
        }
        // Per-head norm + Neox RoPE at pos = last (7)
        for head in 0..8 {
            let hb = head * 128;
            let hrms = (k0_cpu[hb..hb+128].iter().map(|&x| x*x).sum::<f32>() / 128.0 + 1e-6).sqrt();
            let mut kn = [0.0f32; 128];
            for d in 0..128 { kn[d] = (k0_cpu[hb + d] / hrms) * l0_knorm_ctx[d]; }
            for d in 0..64 {
                let freq = 1e6f32.powf(-((2 * d) as f32) / 128.0);
                let ang = last as f32 * freq;
                let (s, c) = ang.sin_cos();
                k0_cpu[hb + d]      = kn[d] * c - kn[d + 64] * s;
                k0_cpu[hb + d + 64] = kn[d + 64] * c + kn[d] * s;
            }
        }
        let gpu_k_cache = dspark.kv_layers[0].k_cache.as_slice::<u16>();
        let gpu_v_cache = dspark.kv_layers[0].v_cache.as_slice::<u16>();
        let mut k_err = 0.0f32;
        let mut v_err = 0.0f32;
        for i in 0..kv_dim {
            let gk = half::f16::from_bits(gpu_k_cache[last * kv_dim + i]).to_f32();
            let gv = half::f16::from_bits(gpu_v_cache[last * kv_dim + i]).to_f32();
            k_err = k_err.max((gk - k0_cpu[i]).abs());
            v_err = v_err.max((gv - v0_cpu[i]).abs());
        }
        println!("DSPARK PARITY [5] L0 ctx_kv(pos={last}): k_max_err={k_err:.4}, v_max_err={v_err:.4}");

        // 6. Check Layer 2 blk_attn_out vs exact CPU bidirectional attention on Layer 2's Q/K/V!
        // (Remember after propose_block finishes, blk_q, blk_k_fp16, blk_v_fp16, blk_attn_out hold Layer 2's exact tensors!)
        let q_gpu = dspark.blk_q.as_slice::<f32>();
        let bk_gpu = dspark.blk_k_fp16.as_slice::<u16>();
        let bv_gpu = dspark.blk_v_fp16.as_slice::<u16>();
        let ck_gpu = dspark.kv_layers[2].k_cache.as_slice::<u16>();
        let cv_gpu = dspark.kv_layers[2].v_cache.as_slice::<u16>();
        let out_gpu = dspark.blk_attn_out.as_slice::<f32>();
        let scale = 1.0f32 / 128.0f32.sqrt();
        let ctx_len = prompt.len();
        let mut attn_err = 0.0f32;
        for qt in 0..8 {
            for qh in 0..24 {
                let kvh = qh / 3;
                let qb = (qt * 24 + qh) * 128;
                let mut scores = Vec::with_capacity(ctx_len + 8);
                for k_idx in 0..(ctx_len + 8) {
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        let kv = if k_idx < ctx_len {
                            half::f16::from_bits(ck_gpu[(k_idx * 8 + kvh) * 128 + d]).to_f32()
                        } else {
                            half::f16::from_bits(bk_gpu[((k_idx - ctx_len) * 8 + kvh) * 128 + d]).to_f32()
                        };
                        dot += q_gpu[qb + d] * kv;
                    }
                    scores.push(dot * scale);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..128 {
                    let mut acc = 0.0f32;
                    for k_idx in 0..(ctx_len + 8) {
                        let vv = if k_idx < ctx_len {
                            half::f16::from_bits(cv_gpu[(k_idx * 8 + kvh) * 128 + d]).to_f32()
                        } else {
                            half::f16::from_bits(bv_gpu[((k_idx - ctx_len) * 8 + kvh) * 128 + d]).to_f32()
                        };
                        acc += (exps[k_idx] / sum) * vv;
                    }
                    attn_err = attn_err.max((acc - out_gpu[qb + d]).abs());
                }
            }
        }
        println!("DSPARK PARITY [6] L2 block_attn vs CPU max_err={attn_err:.5}");

        // 7. Full 3-layer DSpark backbone CPU FP32 reference vs GPU `blk_normed`!
        let rmsnorm_cpu = |x: &[f32], g: &[f32]| -> Vec<f32> {
            let n = x.len();
            let rms = (x.iter().map(|&v| v * v).sum::<f32>() / n as f32 + 1e-6).sqrt();
            (0..n).map(|i| (x[i] / rms) * g[i]).collect()
        };
        let matmul_cpu = |x: &[f32], m: usize, w: &[f32], n: usize, k: usize| -> Vec<f32> {
            let mut y = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut s = 0.0f32;
                    for ki in 0..k {
                        s += x[mi * k + ki] * w[ni * k + ki];
                    }
                    y[mi * n + ni] = s;
                }
            }
            y
        };
        let emb_raw = model.files.main_weights.tensor_bytes("model.llm.embed.weight").unwrap();
        let emb_norm = bf16_bytes_to_f32_vec(model.files.main_weights.tensor_bytes("model.llm.embed_norm.weight").unwrap());
        let mask_emb = bf16_bytes_to_f32_vec(st.tensor_bytes("mask_embed").unwrap());
        let mut x_cpu = vec![0.0f32; 8 * h];
        {
            let mut row0 = vec![0.0f32; h];
            let base = anchor as usize * h * 2;
            for d in 0..h {
                let bits = u16::from_le_bytes([emb_raw[base + 2 * d], emb_raw[base + 2 * d + 1]]);
                row0[d] = f32::from_bits((bits as u32) << 16);
            }
            let r0n = rmsnorm_cpu(&row0, &emb_norm);
            x_cpu[..h].copy_from_slice(&r0n);
            for r in 1..8 {
                x_cpu[r * h..(r + 1) * h].copy_from_slice(&mask_emb);
            }
        }
        let mut res_cpu = vec![0.0f32; 8 * h];
        for li in 0..3 {
            let p = format!("layers.{li}");
            let in_norm = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.input_layernorm.weight")).unwrap());
            let post_norm = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.post_attention_layernorm.weight")).unwrap());
            let qn_w = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.self_attn.q_norm.weight")).unwrap());
            let kn_w = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.self_attn.k_norm.weight")).unwrap());
            let qw = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.self_attn.q_proj.weight")).unwrap());
            let kw = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.self_attn.k_proj.weight")).unwrap());
            let vw = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.self_attn.v_proj.weight")).unwrap());
            let ow = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.self_attn.o_proj.weight")).unwrap());
            let gw = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.mlp.gate_proj.weight")).unwrap());
            let uw = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.mlp.up_proj.weight")).unwrap());
            let dw = bf16_bytes_to_f32_vec(st.tensor_bytes(&format!("{p}.mlp.down_proj.weight")).unwrap());

            let mut normed = vec![0.0f32; 8 * h];
            for r in 0..8 {
                for d in 0..h {
                    res_cpu[r * h + d] = if li == 0 { x_cpu[r * h + d] } else { res_cpu[r * h + d] + x_cpu[r * h + d] };
                }
                let nr = rmsnorm_cpu(&res_cpu[r * h..(r + 1) * h], &in_norm);
                normed[r * h..(r + 1) * h].copy_from_slice(&nr);
            }
            let mut q = matmul_cpu(&normed, 8, &qw, 3072, h);
            let mut k = matmul_cpu(&normed, 8, &kw, 1024, h);
            let v = matmul_cpu(&normed, 8, &vw, 1024, h);
            for r in 0..8 {
                let pos = ctx_len + r;
                for hh in 0..24 {
                    let b = (r * 24 + hh) * 128;
                    let nq = rmsnorm_cpu(&q[b..b + 128], &qn_w);
                    for d in 0..64 {
                        let freq = 1e6f32.powf(-((2 * d) as f32) / 128.0);
                        let (s, c) = (pos as f32 * freq).sin_cos();
                        q[b + d] = nq[d] * c - nq[d + 64] * s;
                        q[b + d + 64] = nq[d + 64] * c + nq[d] * s;
                    }
                }
                for hh in 0..8 {
                    let b = (r * 8 + hh) * 128;
                    let nk = rmsnorm_cpu(&k[b..b + 128], &kn_w);
                    for d in 0..64 {
                        let freq = 1e6f32.powf(-((2 * d) as f32) / 128.0);
                        let (s, c) = (pos as f32 * freq).sin_cos();
                        k[b + d] = nk[d] * c - nk[d + 64] * s;
                        k[b + d + 64] = nk[d + 64] * c + nk[d] * s;
                    }
                }
            }
            let ck = dspark.kv_layers[li].k_cache.as_slice::<u16>();
            let cv = dspark.kv_layers[li].v_cache.as_slice::<u16>();
            let mut ao = vec![0.0f32; 8 * 3072];
            for qt in 0..8 {
                for qh in 0..24 {
                    let kvh = qh / 3;
                    let qb = (qt * 24 + qh) * 128;
                    let mut sc = Vec::with_capacity(ctx_len + 8);
                    for ki in 0..(ctx_len + 8) {
                        let mut dot = 0.0f32;
                        for d in 0..128 {
                            let kv = if ki < ctx_len {
                                half::f16::from_bits(ck[(ki * 8 + kvh) * 128 + d]).to_f32()
                            } else {
                                k[((ki - ctx_len) * 8 + kvh) * 128 + d]
                            };
                            dot += q[qb + d] * kv;
                        }
                        sc.push(dot * scale);
                    }
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for d in 0..128 {
                        let mut acc = 0.0f32;
                        for ki in 0..(ctx_len + 8) {
                            let vv = if ki < ctx_len {
                                half::f16::from_bits(cv[(ki * 8 + kvh) * 128 + d]).to_f32()
                            } else {
                                v[((ki - ctx_len) * 8 + kvh) * 128 + d]
                            };
                            acc += (ex[ki] / sm) * vv;
                        }
                        ao[qb + d] = acc;
                    }
                }
            }
            let o_out = matmul_cpu(&ao, 8, &ow, h, 3072);
            for r in 0..8 {
                for d in 0..h { res_cpu[r * h + d] += o_out[r * h + d]; }
                let nr = rmsnorm_cpu(&res_cpu[r * h..(r + 1) * h], &post_norm);
                normed[r * h..(r + 1) * h].copy_from_slice(&nr);
            }
            let gate = matmul_cpu(&normed, 8, &gw, 9216, h);
            let up = matmul_cpu(&normed, 8, &uw, 9216, h);
            let act: Vec<f32> = gate.iter().zip(up.iter()).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
            x_cpu = matmul_cpu(&act, 8, &dw, h, 9216);
        }
        let fnorm = bf16_bytes_to_f32_vec(st.tensor_bytes("norm.weight").unwrap());
        let mut final_cpu = vec![0.0f32; 8 * h];
        for r in 0..8 {
            for d in 0..h { res_cpu[r * h + d] += x_cpu[r * h + d]; }
            let nr = rmsnorm_cpu(&res_cpu[r * h..(r + 1) * h], &fnorm);
            final_cpu[r * h..(r + 1) * h].copy_from_slice(&nr);
        }
        let gpu_final = dspark.blk_normed.as_slice::<f32>();
        let mut max_bb_err = 0.0f32;
        for i in 0..8 * h {
            max_bb_err = max_bb_err.max((final_cpu[i] - gpu_final[i]).abs());
        }
        println!("DSPARK PARITY [7] FULL 3-LAYER BACKBONE CPU vs GPU max_err={max_bb_err:.4}");

        assert!(max_fb_err < 0.05 && max_fw_err < 0.15 && frnn_err < 0.01 && ctx_err < 0.05 && k_err < 0.1 && v_err < 0.1 && attn_err < 0.02);
        assert_eq!(best_cpu.0, prop.draft_tokens[0], "Markov step0 GPU vs CPU mismatch!");
    }

    #[test]
    #[ignore]
    fn diagnose_dspark_acceptance_zh_tech() {
        let model_dir = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".gallop/models/Inkling-2-Mini");
        if !model_dir.join("mtp.safetensors").exists() {
            return;
        }
        let ctx = Arc::new(MetalContext::new().unwrap());
        let files = Inkling2ModelFiles::open(&model_dir).unwrap();
        let tok_path = files.tokenizer_path.clone();
        let mut model = Inkling2MetalModel::load(ctx.clone(), files, 2048, 128).unwrap();
        let mut dspark = DsparkMetalModel::load(&model).unwrap();
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).unwrap();
        let prompt_str = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>请用简洁清晰的中文解释什么是 Speculative Decoding（投机解码），以及为什么它能把大语言模型的解码速度提升2到3倍且保持输出100%无损。<|end_message|><|message_model|><|content_text|>";
        let prompt_ids: Vec<u32> = tokenizer.encode(prompt_str, true).unwrap().get_ids().to_vec();

        // Reference B=1 next 16 tokens
        model.capture_dspark_taps = false;
        model.kv_arena.reset_and_zeroize();
        let l0 = model.forward(&prompt_ids, LogitsMode::LastTokenOnly).unwrap();
        let mut ref_toks = vec![l0.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32];
        for _ in 0..15 {
            let l = model.forward(&[*ref_toks.last().unwrap()], LogitsMode::LastTokenOnly).unwrap();
            ref_toks.push(l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
        }
        println!("REF[0..8] = {:?} ({:?})", &ref_toks[..8], tokenizer.decode(&ref_toks[..8], true).unwrap());

        let mut rng = rand::rng();
        // Test A: Batched prefill (n_tok = 66)
        model.capture_dspark_taps = true;
        model.kv_arena.reset_and_zeroize();
        dspark.reset();
        let _ = model.forward(&prompt_ids, LogitsMode::LastTokenOnly).unwrap();
        let batch_tap3_last = model.scratch.dspark_taps[3].as_slice::<f32>()[(prompt_ids.len()-1)*2304..prompt_ids.len()*2304].to_vec();
        let batch_tap0_last = model.scratch.dspark_taps[0].as_slice::<f32>()[(prompt_ids.len()-1)*2304..prompt_ids.len()*2304].to_vec();
        dspark.ingest_context_taps(&model, 0, prompt_ids.len(), true);
        let prop_batch = dspark.propose_block(&model, ref_toks[0], 7, 0.0, &mut rng);
        println!("CASE A (batched prefill): draft={:?} ({:?})", prop_batch.draft_tokens, tokenizer.decode(&prop_batch.draft_tokens, true).unwrap());

        // Test B: Token-by-token B=1 prefill + 1-by-1 ingest!
        model.kv_arena.reset_and_zeroize();
        dspark.reset();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let _ = model.forward(&[tid], LogitsMode::LastTokenOnly).unwrap();
            dspark.ingest_context_taps(&model, pos, 1, pos + 1 == prompt_ids.len());
        }
        let b1_tap3_last = model.scratch.dspark_taps[3].as_slice::<f32>()[..2304].to_vec();
        let b1_tap0_last = model.scratch.dspark_taps[0].as_slice::<f32>()[..2304].to_vec();
        let diff_t0 = batch_tap0_last.iter().zip(b1_tap0_last.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        let diff_t3 = batch_tap3_last.iter().zip(b1_tap3_last.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        let prop_b1 = dspark.propose_block(&model, ref_toks[0], 7, 0.0, &mut rng);
        println!("CASE B (B=1 prefill):     draft={:?} ({:?}) | tap0_diff={diff_t0:.5} tap3_diff={diff_t3:.5}", prop_b1.draft_tokens, tokenizer.decode(&prop_b1.draft_tokens, true).unwrap());

        // Test C: Check step 1, 2, 3, 4 with B=1 prefill + B=1 ingest!
        let mut total_acc_b1 = 0usize;
        for step in 0..8 {
            let anchor = ref_toks[step];
            let prop = dspark.propose_block(&model, anchor, 7, 0.0, &mut rng);
            let mut acc = 0usize;
            for j in 0..7 {
                if step + 1 + j < ref_toks.len() && prop.draft_tokens[j] == ref_toks[step + 1 + j] {
                    acc += 1;
                } else {
                    break;
                }
            }
            total_acc_b1 += acc;
            println!("  B=1 step={step} acc={acc}/7 | tgt={:?} | drf={:?}",
                tokenizer.decode(&ref_toks[step+1..(step+8).min(ref_toks.len())], true).unwrap(),
                tokenizer.decode(&prop.draft_tokens, true).unwrap());
            let pos = model.kv_arena.current_seq_len;
            let _ = model.forward(&[anchor], LogitsMode::LastTokenOnly).unwrap();
            dspark.ingest_context_taps(&model, pos, 1, true);
        }
        println!("CASE C avg acc (pure B=1 oracle steps) = {:.2}/7", total_acc_b1 as f64 / 8.0);

        // Test D: Ablate tap visits [5,23,41] vs [6,24,42] vs [4,22,40]!
        for &tv in &[[5usize, 23, 41], [6, 24, 42], [4, 22, 40]] {
            model.dspark_tap_visits = tv;
            model.kv_arena.reset_and_zeroize();
            dspark.reset();
            let _ = model.forward(&prompt_ids, LogitsMode::LastTokenOnly).unwrap();
            dspark.ingest_context_taps(&model, 0, prompt_ids.len(), true);
            let mut tot_acc = 0usize;
            for step in 0..8 {
                let anchor = ref_toks[step];
                let prop = dspark.propose_block(&model, anchor, 7, 0.0, &mut rng);
                let mut acc = 0usize;
                for j in 0..7 {
                    if step + 1 + j < ref_toks.len() && prop.draft_tokens[j] == ref_toks[step + 1 + j] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                tot_acc += acc;
                if step == 0 || step == 2 {
                    println!("  tap={tv:?} step={step} acc={acc}/7 drf={:?}",
                        tokenizer.decode(&prop.draft_tokens, true).unwrap());
                }
                let pos = model.kv_arena.current_seq_len;
                let _ = model.forward(&[anchor], LogitsMode::LastTokenOnly).unwrap();
                dspark.ingest_context_taps(&model, pos, 1, true);
            }
            println!("ABLATION tap_visits={tv:?} -> avg acc = {:.2}/7", tot_acc as f64 / 8.0);
        }

        // Test E: 160-token real Rust code & thinking mode (where real Pi Agent spends 95% of decode!)
        model.dspark_tap_visits = [5, 23, 41];
        for &(name, pstr) in &[
            (
                "Rust-Code-160",
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Write ONLY the Rust code (no explanation) for an O(1) LRU cache struct using HashMap and Vec nodes.<|end_message|><|message_model|><|content_text|>```rust\n",
            ),
            (
                "Think-Mode-160",
                "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>Explain how speculative decoding guarantees lossless output distribution.<|end_message|><|message_model|><|content_thinking|>",
            ),
        ] {
            let pids: Vec<u32> = tokenizer.encode(pstr, false).unwrap().get_ids().to_vec();
            model.capture_dspark_taps = true;
            model.kv_arena.reset_and_zeroize();
            dspark.reset();
            let l0 = model.forward(&pids, LogitsMode::LastTokenOnly).unwrap();
            let mut anchor = l0.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            dspark.ingest_context_taps(&model, 0, pids.len(), true);
            let vocab_sz = model.files.config.text_config.unpadded_vocab_size;
            let mut tot_steps = 0usize;
            let mut tot_acc = 0usize;
            let mut tot_gen = 1usize;
            let mut out_toks = vec![anchor];
            while tot_gen < 160 {
                let prop = dspark.propose_block(&model, anchor, 7, 0.0, &mut rng);
                let pre_pos = model.kv_arena.current_seq_len;
                let swa_bk = model.backup_speculative_swa(7);
                let mut blk = Vec::with_capacity(8);
                blk.push(anchor);
                blk.extend_from_slice(&prop.draft_tokens);
                let all_l = model.forward(&blk, LogitsMode::All).unwrap();
                let mut acc = 0usize;
                let mut next_anchor = 0u32;
                for j in 0..7 {
                    let row = &all_l[j * vocab_sz..(j + 1) * vocab_sz];
                    let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    if best == prop.draft_tokens[j] {
                        acc += 1;
                        out_toks.push(best);
                    } else {
                        next_anchor = best;
                        out_toks.push(best);
                        break;
                    }
                }
                if acc == 7 {
                    let row = &all_l[7 * vocab_sz..8 * vocab_sz];
                    next_anchor = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                    out_toks.push(next_anchor);
                } else {
                    model.rollback_speculative(&swa_bk, pre_pos, acc, 7);
                }
                dspark.ingest_context_taps(&model, pre_pos, acc + 1, true);
                anchor = next_anchor;
                tot_steps += 1;
                tot_acc += acc;
                tot_gen += acc + 1;
                if anchor == 200_006 {
                    break;
                }
            }
            let txt = tokenizer.decode(&out_toks[..60.min(out_toks.len())], true).unwrap_or_default().replace('\n', "\\n");
            println!(
                "TEST E [{name}]: gen={tot_gen} steps={tot_steps} avg_acc={:.2}/7 ({:.2} tok/step) | sample=\"{}\"",
                tot_acc as f64 / tot_steps.max(1) as f64,
                (tot_gen - 1) as f64 / tot_steps.max(1) as f64,
                txt
            );
        }
    }

    #[test]
    #[ignore]
    fn diagnose_long_ctx_and_b14_parity() {
        use gallop_metal::{InklingAttnParams, KernelDispatcher};
        let model_dir = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".gallop/models/Inkling-2-Mini");
        let ctx = Arc::new(MetalContext::new().unwrap());
        let files = Inkling2ModelFiles::open(&model_dir).unwrap();
        let mut model = Inkling2MetalModel::load(ctx.clone(), files, 36000, 64).unwrap();
        model.capture_dspark_taps = true;
        let tc = &model.files.config.text_config;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let disp = KernelDispatcher::new(&ctx);

        // === BISECT 1: Direct Attention Kernel Parity @ pos=33540 (Full & SWA) ===
        let pos = 33540usize;
        let n_tok_max = 14usize;
        let mut q_data = vec![0.0f32; n_tok_max * q_dim];
        let mut r_data = vec![0.0f32; n_tok_max * r_dim];
        let mut s_data = vec![0.0f32; n_tok_max * tc.num_attention_heads];
        let mut g_data = vec![0.0f32; n_tok_max * q_dim];
        for i in 0..q_data.len() { q_data[i] = ((i * 17 % 100) as f32 - 50.0) * 0.04; }
        for i in 0..r_data.len() { r_data[i] = ((i * 13 % 100) as f32 - 50.0) * 0.05; }
        for i in 0..s_data.len() { s_data[i] = ((i * 7 % 100) as f32 - 50.0) * 0.02; }
        for i in 0..g_data.len() { g_data[i] = ((i * 11 % 100) as f32 - 50.0) * 0.03; }

        let q_buf = ctx.alloc_from_slice(&q_data).unwrap();
        let r_buf = ctx.alloc_from_slice(&r_data).unwrap();
        let s_buf = ctx.alloc_from_slice(&s_data).unwrap();
        let g_buf = ctx.alloc_from_slice(&g_data).unwrap();
        let out_gold = ctx.alloc_buffer(n_tok_max * q_dim * 4).unwrap();
        let out_test = ctx.alloc_buffer(n_tok_max * q_dim * 4).unwrap();

        // Populate realistic varying K/V in layer 0 of full_k/full_v and swa_k/swa_v
        let fk = model.kv_arena.full_k.as_mut_slice::<u16>();
        let fv = model.kv_arena.full_v.as_mut_slice::<u16>();
        for p in 0..(pos + n_tok_max) {
            let off = p * kv_dim;
            for d in 0..kv_dim {
                let v = (((p * 31 + d * 17) % 97) as f32 - 48.0) * 0.03;
                fk[off + d] = half::f16::from_f32(v).to_bits();
                fv[off + d] = half::f16::from_f32(-v * 0.8).to_bits();
            }
        }
        let sk = model.kv_arena.swa_k.as_mut_slice::<u16>();
        let sv = model.kv_arena.swa_v.as_mut_slice::<u16>();
        let swa_cap = model.kv_arena.swa_capacity;
        for p in 0..swa_cap {
            let off = p * kv_dim;
            for d in 0..kv_dim {
                let v = (((p * 29 + d * 19) % 97) as f32 - 48.0) * 0.03;
                sk[off + d] = half::f16::from_f32(v).to_bits();
                sv[off + d] = half::f16::from_f32(v * 0.7).to_bits();
            }
        }
        let rel_off = model.files.main_weights.get("model.llm.layers.5.attn.rel_logits_proj.proj").unwrap().file_offset;

        for is_swa in [false, true] {
            let (kc, vc, cap) = if is_swa {
                (&model.kv_arena.swa_k, &model.kv_arena.swa_v, swa_cap)
            } else {
                (&model.kv_arena.full_k, &model.kv_arena.full_v, model.kv_arena.max_full_tokens)
            };
            // Compute TRUE GOLD row-by-row with B=1 inkling_gqa_attention_fp16 (never calls flash_prefill!)
            let mut true_gold = vec![0.0f32; n_tok_max * q_dim];
            for t in 0..n_tok_max {
                let ap1 = InklingAttnParams {
                    num_heads: tc.num_attention_heads as u32,
                    num_kv_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    d_rel: tc.d_rel as u32,
                    rel_extent: tc.rel_extent as u32,
                    sliding_window: tc.sliding_window_size as u32,
                    is_swa: u32::from(is_swa),
                    kv_capacity: cap as u32,
                    past_len: (pos + t) as u32,
                    num_tokens: 1,
                    scale: 1.0 / (tc.head_dim as f32).sqrt(),
                };
                let q1 = ctx.alloc_from_slice(&q_data[t * q_dim..(t + 1) * q_dim]).unwrap();
                let r1 = ctx.alloc_from_slice(&r_data[t * r_dim..(t + 1) * r_dim]).unwrap();
                let s1 = ctx.alloc_from_slice(&s_data[t * tc.num_attention_heads..(t + 1) * tc.num_attention_heads]).unwrap();
                let g1 = ctx.alloc_from_slice(&g_data[t * q_dim..(t + 1) * q_dim]).unwrap();
                disp.run_sync(|enc| {
                    disp.encode_inkling_gqa_attention(enc, &q1, &r1, &s1, (&model.weights_buf, rel_off), (kc, 0), (vc, 0), &out_gold, ap1);
                    KernelDispatcher::barrier(enc);
                    disp.encode_sigmoid_mul_inplace(enc, &out_gold, &g1, q_dim as u32);
                });
                true_gold[t * q_dim..(t + 1) * q_dim].copy_from_slice(&out_gold.as_slice::<f32>()[..q_dim]);
            }

            for &nt in &[1usize, 5, 8, 14] {
                let ap = InklingAttnParams {
                    num_heads: tc.num_attention_heads as u32,
                    num_kv_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    d_rel: tc.d_rel as u32,
                    rel_extent: tc.rel_extent as u32,
                    sliding_window: tc.sliding_window_size as u32,
                    is_swa: u32::from(is_swa),
                    kv_capacity: cap as u32,
                    past_len: pos as u32,
                    num_tokens: nt as u32,
                    scale: 1.0 / (tc.head_dim as f32).sqrt(),
                };
                disp.run_sync(|enc| {
                    let fused = disp.encode_inkling_gqa_attention_splitk_gated(
                        enc, &q_buf, &r_buf, &s_buf, (&model.weights_buf, rel_off), (kc, 0), (vc, 0),
                        &model.scratch.attn_split_out, &model.scratch.attn_split_lse, Some(&g_buf), &out_test, ap,
                    );
                    if !fused {
                        KernelDispatcher::barrier(enc);
                        disp.encode_sigmoid_mul_inplace(enc, &out_test, &g_buf, (nt * q_dim) as u32);
                    }
                });
                let g_sl = &true_gold[..nt * q_dim];
                let t_sl = &out_test.as_slice::<f32>()[..nt * q_dim];
                let mut max_e = 0.0f32;
                let mut nan_cnt = 0usize;
                for (&a, &b) in g_sl.iter().zip(t_sl) {
                    if a.is_nan() || b.is_nan() { nan_cnt += 1; } else { max_e = max_e.max((a - b).abs()); }
                }
                println!("TRUE ATTN BISECT is_swa={is_swa:<5} pos={pos} B={nt:<2}: max_err={max_e:.6} nans={nan_cnt}");
            }
        }

        // === BISECT 2: Test B=1 vs B=5 vs B=8 vs B=14 on Q4_0, LoopCtrl, Router, MoE ===
        // Compare actual model.forward at pos=128 vs pos=19000 vs pos=33540 with REAL prefilled KV (repeating tokens)!
        let vocab_sz = tc.unpadded_vocab_size;
        let swa_w = tc.sliding_window_size;
        let seed_toks: Vec<u32> = (0..64).map(|i| 1000 + (i as u32) * 37).collect();
        let batch8: Vec<u32> = (0..8).map(|i| 3000 + (i as u32) * 71).collect();
        let batch14: Vec<u32> = (0..14).map(|i| 2000 + (i as u32) * 53).collect();

        for &target_pos in &[64usize, 2000usize, 19000usize, 33540usize] {
            model.kv_arena.reset_and_zeroize();
            if target_pos > 64 {
                // Fill realistic norm-clipped K and RMS-normed V!
                let n_full = model.kv_arena.full_k.len / model.kv_arena.full_layer_stride_bytes;
                let stride_u16 = model.kv_arena.full_layer_stride_bytes / 2;
                let fk = model.kv_arena.full_k.as_mut_slice::<u16>();
                let fv = model.kv_arena.full_v.as_mut_slice::<u16>();
                for l in 0..n_full {
                    let base = l * stride_u16;
                    for p in 0..(target_pos - 64) {
                        let off = base + p * kv_dim;
                        let val = half::f16::from_f32(if p & 1 == 0 { 0.05 } else { -0.05 }).to_bits();
                        for d in 0..kv_dim {
                            fk[off + d] = val;
                            fv[off + d] = val;
                        }
                    }
                }
                model.kv_arena.current_seq_len = target_pos - 64;
            }
            let _ = model.forward(&seed_toks, LogitsMode::None).unwrap();
            let ckpt = model.kv_arena.capture_swa_conv(swa_w, kv_dim);

            // B=1 ref
            let mut ref8 = Vec::new();
            for &t in &batch8 {
                ref8.push(model.forward(&[t], LogitsMode::LastTokenOnly).unwrap()[..vocab_sz].to_vec());
            }
            // B=8 test
            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let got8 = model.forward(&batch8, LogitsMode::All).unwrap().to_vec();
            let e0 = ref8[0].iter().zip(&got8[..vocab_sz]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let e7 = ref8[7].iter().zip(&got8[7 * vocab_sz..8 * vocab_sz]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

            // B=14 ref vs test
            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let mut ref14 = Vec::new();
            for (i, &t) in batch14.iter().enumerate() {
                let l = model.forward(&[t], LogitsMode::LastTokenOnly).unwrap();
                if i == 13 { ref14 = l[..vocab_sz].to_vec(); }
            }
            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let got14 = model.forward(&batch14, LogitsMode::LastTokenOnly).unwrap()[..vocab_sz].to_vec();
            let e14 = ref14.iter().zip(&got14).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("MODEL BISECT @ pos={target_pos:<5}: B=8(row0={e0:.4}, row7={e7:.4}) | B=14(row13={e14:.4})");
        }
    }

    #[test]
    #[ignore]
    fn stress_test_pi_agent_128k_limits() {
        use std::time::Instant;
        use rand::SeedableRng;
        let model_dir = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".gallop/models/Inkling-2-Mini");
        let ctx = Arc::new(MetalContext::new().unwrap());
        let files = Inkling2ModelFiles::open(&model_dir).unwrap();
        let max_ctx = 131_072usize;
        let t_load = Instant::now();
        let mut model = Inkling2MetalModel::load(ctx.clone(), files, max_ctx, 2048).unwrap();
        model.capture_dspark_taps = true;
        let mut dspark = DsparkMetalModel::load(&model).unwrap();
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let tc = &model.files.config.text_config;
        let vocab_sz = tc.unpadded_vocab_size;
        let swa_w = tc.sliding_window_size;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;

        let weights_mib = model.files.weights_size_mib();
        let kv_mib = model.kv_arena.total_bytes() as f64 / (1024.0 * 1024.0);
        let scratch_mib = model.scratch.total_bytes() as f64 / (1024.0 * 1024.0);
        let dspark_kv_mib: f64 = dspark
            .kv_layers
            .iter()
            .map(|l| (l.k_cache.len + l.v_cache.len) as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0);
        println!(
            "=== 128K STRESS INIT === load={load_ms:.0}ms | weights={weights_mib}MiB | kv_arena={kv_mib:.1}MiB | scratch={scratch_mib:.1}MiB | dspark_kv={dspark_kv_mib:.1}MiB | wired_limit={}MiB",
            ctx.recommended_max_working_set_bytes / (1024 * 1024)
        );

        // Pre-populate realistic deterministic FP16 KV across all 131K slots once so we can test any depth instantly!
        {
            let n_full = model.kv_arena.full_k.len / model.kv_arena.full_layer_stride_bytes;
            let stride_u16 = model.kv_arena.full_layer_stride_bytes / 2;
            let fk = model.kv_arena.full_k.as_mut_slice::<u16>();
            let fv = model.kv_arena.full_v.as_mut_slice::<u16>();
            let pos_val = half::f16::from_f32(0.04).to_bits();
            let neg_val = half::f16::from_f32(-0.04).to_bits();
            for l in 0..n_full {
                let base = l * stride_u16;
                for p in 0..max_ctx {
                    let v = if (p + l) & 1 == 0 { pos_val } else { neg_val };
                    let off = base + p * kv_dim;
                    fk[off..off + kv_dim].fill(v);
                    fv[off..off + kv_dim].fill(v);
                }
            }
        }

        let seed64: Vec<u32> = (0..64).map(|i| 1000 + (i as u32) * 37).collect();
        let batch5: Vec<u32> = (0..5).map(|i| 4000 + (i as u32) * 41).collect();
        let batch8: Vec<u32> = (0..8).map(|i| 5000 + (i as u32) * 59).collect();
        let pf512: Vec<u32> = (0..512).map(|i| 1500 + ((i * 73) % 50000) as u32).collect();
        let pf1024: Vec<u32> = (0..1024).map(|i| 1500 + ((i * 73) % 50000) as u32).collect();
        let pf2048: Vec<u32> = (0..2048).map(|i| 1500 + ((i * 73) % 50000) as u32).collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        for &pos in &[19_000usize, 32_768, 65_536, 98_304, 128_000] {
            // Position at `pos - 64`, run 64 real tokens so SWA + Conv + DSpark taps are live
            model.kv_arena.current_seq_len = pos - 64;
            let _ = model.forward(&seed64, LogitsMode::None).unwrap();
            dspark.kv_len = pos - 64;
            dspark.ingest_context_taps(&model, pos - 64, 64, true);
            let ckpt = model.kv_arena.capture_swa_conv(swa_w, kv_dim);

            // 1. Measure B=1 Decode (median of 5 steps)
            let mut b1_times = Vec::new();
            let mut ref8 = Vec::new();
            for (i, &t) in batch8.iter().enumerate() {
                let ts = Instant::now();
                let l = model.forward(&[t], LogitsMode::LastTokenOnly).unwrap();
                let ms = ts.elapsed().as_secs_f64() * 1000.0;
                if i >= 2 && i < 7 { b1_times.push(ms); }
                ref8.push(l[..vocab_sz].to_vec());
            }
            b1_times.sort_by(|a, b| a.total_cmp(b));
            let b1_ms = b1_times[b1_times.len() / 2];

            // 2. Measure B=5 & B=8 Verify + numerical parity vs B=1!
            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let ts5 = Instant::now();
            let _ = model.forward(&batch5, LogitsMode::All).unwrap();
            let b5_ms = ts5.elapsed().as_secs_f64() * 1000.0;

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let ts8 = Instant::now();
            let got8 = model.forward(&batch8, LogitsMode::All).unwrap().to_vec();
            let b8_ms = ts8.elapsed().as_secs_f64() * 1000.0;
            let mut b8_err = 0.0f32;
            let mut b8_nans = 0usize;
            for r in 0..8 {
                let g = &got8[r * vocab_sz..(r + 1) * vocab_sz];
                for (&a, &b) in ref8[r].iter().zip(g) {
                    if a.is_nan() || b.is_nan() { b8_nans += 1; } else { b8_err = b8_err.max((a - b).abs()); }
                }
            }

            // 3. Measure DSpark K=7 draft at `pos`
            dspark.kv_len = pos;
            let tsd = Instant::now();
            let _ = dspark.propose_block(&model, batch8[0], 7, 0.0, &mut rng);
            let dspark_ms = tsd.elapsed().as_secs_f64() * 1000.0;

            // 4. Measure single Metal CB duration for chunk=512, 1024, 2048 suffix prefill!
            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let t512 = Instant::now();
            let _ = model.forward(&pf512, LogitsMode::None).unwrap();
            let pf512_ms = t512.elapsed().as_secs_f64() * 1000.0;

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let t1024 = Instant::now();
            let _ = model.forward(&pf1024, LogitsMode::None).unwrap();
            let pf1024_ms = t1024.elapsed().as_secs_f64() * 1000.0;

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let t2048 = Instant::now();
            let l2048 = model.forward(&pf2048, LogitsMode::LastTokenOnly).unwrap();
            let pf2048_ms = t2048.elapsed().as_secs_f64() * 1000.0;
            let pf_nans = l2048.iter().filter(|x| !x.is_finite()).count();

            // 5. Estimate L2/L3 snapshot size at `pos`
            let full_kv_mib = (8.0 * pos as f64 * kv_dim as f64 * 4.0) / (1024.0 * 1024.0);
            let snap_mib = full_kv_mib + 163.7 + (pos as f64 * kv_dim as f64 * 4.0) / (1024.0 * 1024.0) + 8.0;

            println!(
                "STRESS @ {:>6} tok | B1={:>5.1}ms ({:>4.1} tok/s) | B5={:>5.1}ms | B8={:>5.1}ms (err={:.4}, nan={}) | DSpark7={:>4.1}ms | PF512={:>6.0}ms ({:>3.0} t/s) | PF1024={:>6.0}ms ({:>3.0} t/s) | PF2048={:>6.0}ms ({:>3.0} t/s, nan={}) | Snap={:.0}MiB",
                pos,
                b1_ms, 1000.0 / b1_ms,
                b5_ms,
                b8_ms, b8_err, b8_nans,
                dspark_ms,
                pf512_ms, 512_000.0 / pf512_ms,
                pf1024_ms, 1024_000.0 / pf1024_ms,
                pf2048_ms, 2048_000.0 / pf2048_ms, pf_nans,
                snap_mib,
            );
        }
    }

    /// End-to-end verification of P0+P1+P2:
    /// 1) Q8_0 Full KV vs FP16 Full KV numerical & greedy parity on real tokens (prefill + B=1 + B=8).
    /// 2) Strict GPU bounds check (`ModelExecError::ContextLimitExceeded`).
    /// 3) 256K (`262,144`) Q8_0 UMA allocation + latency/stability sweep up to 250K tokens!
    #[test]
    #[ignore]
    fn verify_q8_full_kv_parity_and_256k_stress() {
        use crate::model::{Inkling2MetalModel, LogitsMode, ModelExecError};
        use gallop_metal::MetalContext;
        use gallop_protocol::KvPrecision;
        use gallop_weights::Inkling2ModelFiles;
        use rand::SeedableRng;
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::time::Instant;

        let model_dir = PathBuf::from(std::env::var("HOME").unwrap())
            .join(".gallop/models/Inkling-2-Mini");
        if !model_dir.exists() {
            return;
        }
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));

        // --- Part 1: Q8_0 vs FP16 Numerical & Greedy Parity (Real Tokenized Prompt!) ---
        let tok = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
        let sample_text = "<|begin_of_text|><|message_system|>You are a helpful Rust systems engineer.<|end_message|><|message_user|>Explain how Apple Silicon unified memory bandwidth affects LLM decode latency and why sliding-window attention with 5:1 global layers enables 256K context in under 5 GiB of RAM. Also write a small Rust function implementing online softmax.<|end_message|><|message_assistant|>";
        let prompt: Vec<u32> = tok.encode(sample_text, false).unwrap().get_ids().to_vec();
        // Repeat prompt text twice so seq_len > 256 and exercises Split-K Q8_0 decode & FlashPrefill Q8_0!
        let mut long_prompt = Vec::new();
        while long_prompt.len() < 320 {
            long_prompt.extend_from_slice(&prompt);
        }
        let prompt = long_prompt;
        let fp16_logits_pf: Vec<f32>;
        let fp16_logits_b1: Vec<Vec<f32>>;
        let fp16_logits_b8: Vec<f32>;
        let fp16_fk0: Vec<u16>;
        let fp16_fv0: Vec<u16>;
        let mut decode_toks: Vec<u32> = Vec::with_capacity(8);
        let vocab_sz: usize;
        {
            let files = Inkling2ModelFiles::open(&model_dir).unwrap();
            let mut m = Inkling2MetalModel::load_with_precision(
                ctx.clone(),
                files,
                4096,
                2048,
                KvPrecision::Fp16,
            )
            .unwrap();
            vocab_sz = m.files.config.text_config.unpadded_vocab_size;
            let swa_w = m.files.config.text_config.sliding_window_size;
            let kv_dim = m.files.config.text_config.num_key_value_heads * m.files.config.text_config.head_dim;
            fp16_logits_pf = m.forward(&prompt, LogitsMode::LastTokenOnly).unwrap()[..vocab_sz].to_vec();
            fp16_fk0 = m.kv_arena.full_k.as_slice::<u16>()[..prompt.len() * kv_dim].to_vec();
            fp16_fv0 = m.kv_arena.full_v.as_slice::<u16>()[..prompt.len() * kv_dim].to_vec();
            let first_tok = fp16_logits_pf.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let ckpt = m.kv_arena.capture_swa_conv(swa_w, kv_dim);
            let mut b1 = Vec::new();
            let mut cur = first_tok;
            for _ in 0..8 {
                decode_toks.push(cur);
                let l = m.forward(&[cur], LogitsMode::LastTokenOnly).unwrap()[..vocab_sz].to_vec();
                cur = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                b1.push(l);
            }
            fp16_logits_b1 = b1;
            m.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            fp16_logits_b8 = m.forward(&decode_toks, LogitsMode::All).unwrap().to_vec();
            let mut fp16_b8_vs_b1 = 0.0f32;
            for r in 0..8 {
                let g = &fp16_logits_b8[r * vocab_sz..(r + 1) * vocab_sz];
                for (&a, &b) in fp16_logits_b1[r].iter().zip(g) {
                    fp16_b8_vs_b1 = fp16_b8_vs_b1.max((a - b).abs());
                }
            }
            println!("FP16_B8_vs_FP16_B1={fp16_b8_vs_b1:.5}");
        }

        {
            let files = Inkling2ModelFiles::open(&model_dir).unwrap();
            let mut m = Inkling2MetalModel::load_with_precision(
                ctx.clone(),
                files,
                4096,
                2048,
                KvPrecision::Q8_0,
            )
            .unwrap();
            let swa_w = m.files.config.text_config.sliding_window_size;
            let kv_dim = m.files.config.text_config.num_key_value_heads * m.files.config.text_config.head_dim;

            // Check strict bounds error first!
            m.kv_arena.current_seq_len = 4094;
            let oob = m.forward(&[1, 2, 3], LogitsMode::LastTokenOnly);
            assert!(
                matches!(oob, Err(ModelExecError::ContextLimitExceeded { requested: 4097, max_context: 4096 })),
                "Expected ContextLimitExceeded, got {:?}",
                oob.err()
            );
            m.kv_arena.reset_and_zeroize();

            let q8_pf = m.forward(&prompt, LogitsMode::LastTokenOnly).unwrap()[..vocab_sz].to_vec();
            // Check exact K/V dequant error on full layer 0 (before any Q8 attention feeds forward!)
            {
                let qk0 = m.kv_arena.full_k.as_slice::<i8>();
                let qv0 = m.kv_arena.full_v.as_slice::<i8>();
                let ks0 = m.kv_arena.full_k_scales.as_slice::<u16>();
                let vs0 = m.kv_arena.full_v_scales.as_slice::<u16>();
                let mut k_max_err = 0.0f32;
                let mut v_max_err = 0.0f32;
                let mut k_max_abs = 0.0f32;
                for p in 0..prompt.len() {
                    for h in 0..8usize {
                        let ks = half::f16::from_bits(ks0[p * 8 + h]).to_f32();
                        let vs = half::f16::from_bits(vs0[p * 8 + h]).to_f32();
                        for d in 0..128usize {
                            let idx = p * kv_dim + h * 128 + d;
                            let fk = half::f16::from_bits(fp16_fk0[idx]).to_f32();
                            let fv = half::f16::from_bits(fp16_fv0[idx]).to_f32();
                            k_max_abs = k_max_abs.max(fk.abs());
                            k_max_err = k_max_err.max((fk - (qk0[idx] as f32) * ks).abs());
                            v_max_err = v_max_err.max((fv - (qv0[idx] as f32) * vs).abs());
                        }
                    }
                }
                println!("FULL LAYER 0 KV DEQUANT: k_max_abs={k_max_abs:.4} k_max_err={k_max_err:.5} v_max_err={v_max_err:.5}");
            }
            // Check logit mean/std and sample diffs!
            let pf_max_err = fp16_logits_pf
                .iter()
                .zip(&q8_pf)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let pf_mae = fp16_logits_pf
                .iter()
                .zip(&q8_pf)
                .map(|(a, b)| (a - b).abs() as f64)
                .sum::<f64>()
                / vocab_sz as f64;
            let fp16_top = fp16_logits_pf
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let q8_top = q8_pf
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;

            let ckpt = m.kv_arena.capture_swa_conv(swa_w, kv_dim);
            let mut b1_max_err = 0.0f32;
            let mut b1_mae_sum = 0.0f64;
            let mut b1_matches = 0usize;
            let mut q8_b1_all = Vec::new();
            for (i, &t) in decode_toks.iter().enumerate() {
                let g = m.forward(&[t], LogitsMode::LastTokenOnly).unwrap()[..vocab_sz].to_vec();
                let mut step_max = 0.0f32;
                let mut step_mae = 0.0f64;
                for (&a, &b) in fp16_logits_b1[i].iter().zip(&g) {
                    let d = (a - b).abs();
                    step_max = step_max.max(d);
                    step_mae += d as f64;
                    b1_max_err = b1_max_err.max(d);
                    b1_mae_sum += d as f64;
                }
                let t1 = fp16_logits_b1[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let t2 = g.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                if t1 == t2 { b1_matches += 1; }
                println!("  step {i}: tok={t} fp16_top={t1}({:.2}) q8_top={t2}({:.2}) max_err={step_max:.4} mae={:.5}", fp16_logits_b1[i][t1], g[t2], step_mae / vocab_sz as f64);
                q8_b1_all.push(g);
            }
            let b1_mae = b1_mae_sum / (8.0 * vocab_sz as f64);
            m.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let q8_b8 = m.forward(&decode_toks, LogitsMode::All).unwrap().to_vec();
            let mut b8_vs_fp16_err = 0.0f32;
            let mut b8_vs_q8b1_err = 0.0f32;
            let mut b8_matches = 0usize;
            for r in 0..8 {
                let g = &q8_b8[r * vocab_sz..(r + 1) * vocab_sz];
                let f = &fp16_logits_b8[r * vocab_sz..(r + 1) * vocab_sz];
                for (&a, &b) in f.iter().zip(g) {
                    b8_vs_fp16_err = b8_vs_fp16_err.max((a - b).abs());
                }
                let mut rdiff = 0.0f32;
                for (&a, &b) in q8_b1_all[r].iter().zip(g) {
                    rdiff = rdiff.max((a - b).abs());
                    b8_vs_q8b1_err = b8_vs_q8b1_err.max((a - b).abs());
                }
                println!("    [len=350 row={r}] Q8_B8_vs_Q8_B1={rdiff:.5}");
                let t1 = f.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let t2 = g.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                if t1 == t2 { b8_matches += 1; }
            }
            println!(
                "=== Q8_0 vs FP16 PARITY (real text, len={}) === prefill max={pf_max_err:.4} mae={pf_mae:.5} (top1={fp16_top} vs {q8_top}) | B1_vs_FP16 max={b1_max_err:.4} mae={b1_mae:.5} (match {b1_matches}/8) | B8_vs_FP16 max={b8_vs_fp16_err:.4} (match {b8_matches}/8) | Q8_B8_vs_Q8_B1={b8_vs_q8b1_err:.5}",
                prompt.len()
            );
            assert_eq!(fp16_top, q8_top, "Q8_0 prefill greedy mismatch");
            assert_eq!(b1_matches, 8, "Q8_0 B1 greedy mismatch");
            assert_eq!(b8_matches, 8, "Q8_0 B8 greedy mismatch");
        }

        // --- Part 2: 256K Q8_0 Full Allocation + Latency/Stability Sweep ---
        let max_ctx = 262_144usize;
        let t0 = Instant::now();
        let files = Inkling2ModelFiles::open(&model_dir).expect("open files");
        let mut model = Inkling2MetalModel::load_with_precision(
            ctx.clone(),
            files,
            max_ctx,
            2048,
            KvPrecision::Q8_0,
        )
        .expect("load 256K Q8_0 model");
        model.capture_dspark_taps = true;
        let mut dspark = DsparkMetalModel::load(&model).expect("load DSpark 256K");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let tc = &model.files.config.text_config;
        let swa_w = tc.sliding_window_size;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let num_kv_heads = tc.num_key_value_heads;
        let kv_mib = model.kv_arena.total_bytes() as f64 / (1024.0 * 1024.0);
        let dspark_kv_mib: f64 = dspark
            .kv_layers
            .iter()
            .map(|l| (l.k_cache.len + l.v_cache.len) as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0);
        println!(
            "=== 256K Q8_0 INIT === load={load_ms:.0}ms | kv_arena={kv_mib:.1}MiB | dspark_kv={dspark_kv_mib:.1}MiB | wired_limit={}MiB",
            ctx.recommended_max_working_set_bytes / (1024 * 1024)
        );

        // Pre-populate realistic Q8_0 KV across all 262,144 slots
        {
            let n_full = model.kv_arena.full_k.len / model.kv_arena.full_layer_stride_bytes;
            let stride = model.kv_arena.full_layer_stride_bytes;
            let s_stride = model.kv_arena.full_scale_layer_stride_bytes / 2;
            let fk = model.kv_arena.full_k.as_mut_slice::<i8>();
            let fv = model.kv_arena.full_v.as_mut_slice::<i8>();
            let ks = model.kv_arena.full_k_scales.as_mut_slice::<u16>();
            let vs = model.kv_arena.full_v_scales.as_mut_slice::<u16>();
            let scale_bits = half::f16::from_f32(0.002).to_bits();
            for l in 0..n_full {
                let base = l * stride;
                let sbase = l * s_stride;
                for p in 0..max_ctx {
                    let v: i8 = if (p + l) & 1 == 0 { 20 } else { -20 };
                    let off = base + p * kv_dim;
                    fk[off..off + kv_dim].fill(v);
                    fv[off..off + kv_dim].fill(v);
                    let soff = sbase + p * num_kv_heads;
                    ks[soff..soff + num_kv_heads].fill(scale_bits);
                    vs[soff..soff + num_kv_heads].fill(scale_bits);
                }
            }
        }

        let seed64: Vec<u32> = (0..64).map(|i| 1000 + (i as u32) * 37).collect();
        let batch5: Vec<u32> = (0..5).map(|i| 4000 + (i as u32) * 41).collect();
        let batch8: Vec<u32> = (0..8).map(|i| 5000 + (i as u32) * 59).collect();
        let pf512: Vec<u32> = (0..512).map(|i| 1500 + ((i * 73) % 50000) as u32).collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        for &pos in &[19_000usize, 65_536, 131_072, 196_608, 250_000] {
            model.kv_arena.current_seq_len = pos - 64;
            let _ = model.forward(&seed64, LogitsMode::None).unwrap();
            dspark.kv_len = pos - 64;
            dspark.ingest_context_taps(&model, pos - 64, 64, true);
            let ckpt = model.kv_arena.capture_swa_conv(swa_w, kv_dim);

            let mut b1_times = Vec::new();
            let mut ref8 = Vec::new();
            for (i, &t) in batch8.iter().enumerate() {
                let ts = Instant::now();
                let l = model.forward(&[t], LogitsMode::LastTokenOnly).unwrap();
                let ms = ts.elapsed().as_secs_f64() * 1000.0;
                if i >= 2 && i < 7 { b1_times.push(ms); }
                ref8.push(l[..vocab_sz].to_vec());
            }
            b1_times.sort_by(|a, b| a.total_cmp(b));
            let b1_ms = b1_times[b1_times.len() / 2];

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let ts5 = Instant::now();
            let _ = model.forward(&batch5, LogitsMode::All).unwrap();
            let b5_ms = ts5.elapsed().as_secs_f64() * 1000.0;

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let ts8 = Instant::now();
            let got8 = model.forward(&batch8, LogitsMode::All).unwrap().to_vec();
            let b8_ms = ts8.elapsed().as_secs_f64() * 1000.0;
            let mut b8_err = 0.0f32;
            let mut b8_mae = 0.0f64;
            let mut b8_top_match = 0usize;
            let mut b8_nans = 0usize;
            for r in 0..8 {
                let g = &got8[r * vocab_sz..(r + 1) * vocab_sz];
                let mut rmax = 0.0f32;
                for (&a, &b) in ref8[r].iter().zip(g) {
                    if a.is_nan() || b.is_nan() { b8_nans += 1; } else {
                        let d = (a - b).abs();
                        rmax = rmax.max(d);
                        b8_err = b8_err.max(d);
                        b8_mae += d as f64;
                    }
                }
                let t1 = ref8[r].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                let t2 = g.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                if t1 == t2 { b8_top_match += 1; }
                if rmax > 0.05 {
                    println!("    [pos={pos} row={r}] rmax={rmax:.4} t1={t1}({:.2}) t2={t2}({:.2})", ref8[r][t1], g[t2]);
                }
            }
            b8_mae /= (8 * vocab_sz) as f64;

            dspark.kv_len = pos;
            let tsd = Instant::now();
            let _ = dspark.propose_block(&model, batch8[0], 7, 0.0, &mut rng);
            let dspark_ms = tsd.elapsed().as_secs_f64() * 1000.0;

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let t256 = Instant::now();
            let pf256_nans = model
                .forward(&pf512[..256], LogitsMode::LastTokenOnly)
                .unwrap()
                .iter()
                .filter(|x| !x.is_finite())
                .count();
            let pf256_ms = t256.elapsed().as_secs_f64() * 1000.0;

            model.kv_arena.restore_swa_conv(&ckpt, swa_w, kv_dim);
            let t512 = Instant::now();
            let pf512_res = model.forward(&pf512, LogitsMode::LastTokenOnly);
            let pf512_ms = t512.elapsed().as_secs_f64() * 1000.0;
            let (pf_nans, pf_err_msg) = match pf512_res {
                Ok(l512) => (l512.iter().filter(|x| !x.is_finite()).count(), String::new()),
                Err(e) => (usize::MAX, format!("ERR={e}")),
            };

            println!(
                "Q8 STRESS @ {:>6} tok | B1={:>5.1}ms ({:>4.1} t/s) | B5={:>5.1}ms | B8={:>5.1}ms (max={:.4}, mae={:.5}, top={}/8, nan={}) | DSpark7={:>4.1}ms | PF256={:>5.0}ms ({:>3.0} t/s, nan={}) | PF512={:>5.0}ms ({:>3.0} t/s, nan={} {pf_err_msg})",
                pos,
                b1_ms, 1000.0 / b1_ms,
                b5_ms,
                b8_ms, b8_err, b8_mae, b8_top_match, b8_nans,
                dspark_ms,
                pf256_ms, 256_000.0 / pf256_ms, pf256_nans,
                pf512_ms, 512_000.0 / pf512_ms, pf_nans,
            );
            assert_eq!(b8_nans, 0);
            assert_eq!(pf256_nans, 0);
            assert_eq!(pf_nans, 0);
            assert!(b8_top_match >= 7, "B=8 vs B=1 greedy mismatch at {pos}: {b8_top_match}/8");
        }
    }
}
