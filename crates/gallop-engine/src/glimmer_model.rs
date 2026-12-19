//! Muse Glimmer 1.5 30B INT4 dense text transformer (52 layers, SWA + global GQA, W4A8).

use crate::model::{LogitsMode, ModelExecError};
use gallop_metal::{
    encode_glimmer_add_inplace, encode_glimmer_dynamic_quant, encode_glimmer_embed,
    encode_glimmer_gqa_decode, encode_glimmer_logit_softcapping, encode_glimmer_matmul_frac_q4,
    encode_glimmer_rms_norm, encode_glimmer_rope, encode_glimmer_sigmoid_gate_mul,
    encode_glimmer_silu_mul, FracQ4Weight,
    GlimmerBuf, KernelDispatcher, MetalBuffer, MetalContext,
};
use gallop_weights::{GlimmerLayerKind, GlimmerModelFiles, GlimmerTextConfig};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct TensorOff {
    shard: usize,
    offset: usize,
}

#[derive(Clone, Copy)]
struct FracQ4Off {
    packed: TensorOff,
    scale: TensorOff,
    offset_zp: TensorOff,
}

#[derive(Clone, Copy)]
struct LayerWeights {
    input_ln: TensorOff,
    post_attn_ln: TensorOff,
    pre_ff_ln: TensorOff,
    post_ff_ln: TensorOff,
    q: FracQ4Off,
    k: FracQ4Off,
    v: FracQ4Off,
    gate_attn: FracQ4Off,
    o: FracQ4Off,
    mlp_gate: FracQ4Off,
    mlp_up: FracQ4Off,
    mlp_down: FracQ4Off,
    kind: GlimmerLayerKind,
    rope_theta: f32,
}

struct LayerKv {
    k: MetalBuffer,
    v: MetalBuffer,
    is_swa: bool,
}

pub struct GlimmerKvArena {
    pub max_context_tokens: usize,
    pub seq_len: usize,
    layers: Vec<LayerKv>,
    kv_dim: usize,
    window: usize,
}

impl GlimmerKvArena {
    fn allocate(
        ctx: &MetalContext,
        cfg: &GlimmerTextConfig,
        max_ctx: usize,
    ) -> Result<Self, ModelExecError> {
        let kv_dim = cfg.kv_dim();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let is_swa = matches!(cfg.layer_kind(l), GlimmerLayerKind::SlidingAttention);
            let slots = if is_swa { cfg.sliding_window } else { max_ctx };
            let bytes = slots * kv_dim * 4;
            layers.push(LayerKv {
                k: ctx
                    .alloc_buffer(bytes)
                    .map_err(ModelExecError::Metal)?,
                v: ctx
                    .alloc_buffer(bytes)
                    .map_err(ModelExecError::Metal)?,
                is_swa,
            });
        }
        Ok(Self {
            max_context_tokens: max_ctx,
            seq_len: 0,
            layers,
            kv_dim,
            window: cfg.sliding_window,
        })
    }

    pub fn reset_and_zeroize(&mut self) {
        self.seq_len = 0;
        for layer in &mut self.layers {
            layer.k.zeroize();
            layer.v.zeroize();
        }
    }

    fn swa_slot(&self, abs_pos: usize) -> usize {
        abs_pos % self.window
    }

    pub fn total_kv_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.k.len + l.v.len)
            .sum()
    }
}

struct ScratchArena {
    hidden: MetalBuffer,
    hidden2: MetalBuffer,
    residual: MetalBuffer,
    x_quant: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    gate_attn: MetalBuffer,
    attn_out: MetalBuffer,
    mlp_gate: MetalBuffer,
    mlp_up: MetalBuffer,
    mlp_mid: MetalBuffer,
    logits: MetalBuffer,
    token_ids: MetalBuffer,
    quant_scale: MetalBuffer,
    dummy_gamma: MetalBuffer,
}

impl ScratchArena {
    pub fn total_bytes(&self) -> usize {
        self.hidden.len
            + self.hidden2.len
            + self.residual.len
            + self.x_quant.len
            + self.q.len
            + self.k.len
            + self.v.len
            + self.gate_attn.len
            + self.attn_out.len
            + self.mlp_gate.len
            + self.mlp_up.len
            + self.mlp_mid.len
            + self.logits.len
    }

    fn allocate(ctx: &MetalContext, cfg: &GlimmerTextConfig) -> Result<Self, ModelExecError> {
        let h = cfg.hidden_size;
        let qd = cfg.q_dim();
        let vd = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        Ok(Self {
            hidden: alloc_f32(ctx, h)?,
            hidden2: alloc_f32(ctx, h)?,
            residual: alloc_f32(ctx, h)?,
            x_quant: alloc_f32(ctx, h)?,
            q: alloc_f32(ctx, qd)?,
            k: alloc_f32(ctx, vd)?,
            v: alloc_f32(ctx, vd)?,
            gate_attn: alloc_f32(ctx, qd)?,
            attn_out: alloc_f32(ctx, qd)?,
            mlp_gate: alloc_f32(ctx, inter)?,
            mlp_up: alloc_f32(ctx, inter)?,
            mlp_mid: alloc_f32(ctx, inter)?,
            logits: alloc_f32(ctx, vocab)?,
            token_ids: ctx
                .alloc_buffer(4)
                .map_err(ModelExecError::Metal)?,
            quant_scale: ctx
                .alloc_buffer(4)
                .map_err(ModelExecError::Metal)?,
            dummy_gamma: ctx
                .alloc_buffer(16)
                .map_err(ModelExecError::Metal)?,
        })
    }
}

fn alloc_f32(ctx: &MetalContext, n: usize) -> Result<MetalBuffer, ModelExecError> {
    ctx.alloc_buffer(n * 4)
        .map_err(ModelExecError::Metal)
}

pub struct GlimmerMetalModel {
    pub ctx: Arc<MetalContext>,
    pub files: GlimmerModelFiles,
    shard_bufs: Vec<MetalBuffer>,
    embed: FracQ4Off,
    lm_head: FracQ4Off,
    final_norm: TensorOff,
    layers: Vec<LayerWeights>,
    pub kv: GlimmerKvArena,
    scratch: ScratchArena,
    cfg: GlimmerTextConfig,
}

impl GlimmerMetalModel {
    pub fn scratch_total_bytes(&self) -> usize {
        self.scratch.total_bytes()
    }

    pub fn load(
        ctx: Arc<MetalContext>,
        files: GlimmerModelFiles,
        max_context_tokens: usize,
    ) -> Result<Self, ModelExecError> {
        let cfg = files.config.text_config.clone();
        let max_ctx = max_context_tokens.min(cfg.max_position_embeddings);
        let mut shard_bufs = Vec::with_capacity(files.shards.len());
        for shard in &files.shards {
            let buf = unsafe {
                ctx.wrap_mmap_no_copy(shard.as_ptr(), shard.byte_len())
                    .map_err(ModelExecError::Metal)?
            };
            shard_bufs.push(buf);
        }
        let tensor_off = |name: &str| -> Result<TensorOff, ModelExecError> {
            let (shard, span) = files
                .get(name)
                .map_err(ModelExecError::Weights)?;
            Ok(TensorOff {
                shard,
                offset: span.file_offset,
            })
        };
        let frac = |base: &str| -> Result<FracQ4Off, ModelExecError> {
            Ok(FracQ4Off {
                packed: tensor_off(&format!("{base}.weight_packed"))?,
                scale: tensor_off(&format!("{base}.weight_scale"))?,
                offset_zp: tensor_off(&format!("{base}.weight_offset"))?,
            })
        };
        let embed = frac("model.language_model.embed_tokens")?;
        let lm_head = frac("lm_head")?;
        let final_norm = tensor_off("model.language_model.norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{l}");
            layers.push(LayerWeights {
                input_ln: tensor_off(&format!("{p}.input_layernorm.weight"))?,
                post_attn_ln: tensor_off(&format!("{p}.post_attention_layernorm.weight"))?,
                pre_ff_ln: tensor_off(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ff_ln: tensor_off(&format!("{p}.post_feedforward_layernorm.weight"))?,
                q: frac(&format!("{p}.self_attn.q_proj"))?,
                k: frac(&format!("{p}.self_attn.k_proj"))?,
                v: frac(&format!("{p}.self_attn.v_proj"))?,
                gate_attn: frac(&format!("{p}.self_attn.gate_proj"))?,
                o: frac(&format!("{p}.self_attn.o_proj"))?,
                mlp_gate: frac(&format!("{p}.mlp.gate_proj"))?,
                mlp_up: frac(&format!("{p}.mlp.up_proj"))?,
                mlp_down: frac(&format!("{p}.mlp.down_proj"))?,
                kind: cfg.layer_kind(l),
                rope_theta: cfg.rope_theta_for_layer(l),
            });
        }
        let kv = GlimmerKvArena::allocate(&ctx, &cfg, max_ctx)?;
        let scratch = ScratchArena::allocate(&ctx, &cfg)?;
        Ok(Self {
            ctx,
            files,
            shard_bufs,
            embed,
            lm_head,
            final_norm,
            layers,
            kv,
            scratch,
            cfg,
        })
    }

    fn frac_buf(&self, off: TensorOff) -> GlimmerBuf<'_> {
        GlimmerBuf {
            buf: &self.shard_bufs[off.shard],
            offset: off.offset,
        }
    }

    fn frac_w(&self, w: FracQ4Off) -> FracQ4Weight<'_> {
        FracQ4Weight {
            packed: self.frac_buf(w.packed),
            scale: self.frac_buf(w.scale),
            offset: self.frac_buf(w.offset_zp),
        }
    }

    fn matmul1(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: GlimmerBuf<'_>,
        w: FracQ4Off,
        y: GlimmerBuf<'_>,
        in_dim: u32,
        out_dim: u32,
    ) {
        encode_glimmer_matmul_frac_q4(
            &self.ctx,
            enc,
            x,
            self.frac_w(w),
            y,
            in_dim,
            out_dim,
            1,
        );
    }

    fn run_layer(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        lw: &LayerWeights,
        layer_idx: usize,
        pos: usize,
    ) {
        let h = self.cfg.hidden_size as u32;
        let qd = self.cfg.q_dim() as u32;
        let vd = self.cfg.kv_dim() as u32;
        let inter = self.cfg.intermediate_size as u32;
        let scratch = &self.scratch;
        let dummy = GlimmerBuf {
            buf: &scratch.dummy_gamma,
            offset: 0,
        };
        encode_glimmer_add_inplace(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.residual,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.hidden,
                offset: 0,
            },
            h,
        );
        encode_glimmer_rms_norm(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden,
                offset: 0,
            },
            self.frac_buf(lw.input_ln),
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            h,
            1,
            self.cfg.rms_norm_eps,
            true,
        );
        encode_glimmer_dynamic_quant(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.x_quant,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.quant_scale,
                offset: 0,
            },
            h,
        );
        let xq = GlimmerBuf {
            buf: &scratch.x_quant,
            offset: 0,
        };
        self.matmul1(enc, xq, lw.q, GlimmerBuf { buf: &scratch.q, offset: 0 }, h, qd);
        self.matmul1(enc, xq, lw.k, GlimmerBuf { buf: &scratch.k, offset: 0 }, h, vd);
        self.matmul1(enc, xq, lw.v, GlimmerBuf { buf: &scratch.v, offset: 0 }, h, vd);
        self.matmul1(
            enc,
            xq,
            lw.gate_attn,
            GlimmerBuf {
                buf: &scratch.gate_attn,
                offset: 0,
            },
            h,
            qd,
        );
        if lw.rope_theta > 0.0 {
            encode_glimmer_rope(
                &self.ctx,
                enc,
                GlimmerBuf {
                    buf: &scratch.q,
                    offset: 0,
                },
                GlimmerBuf {
                    buf: &scratch.k,
                    offset: 0,
                },
                self.cfg.num_attention_heads as u32,
                self.cfg.num_key_value_heads as u32,
                self.cfg.head_dim as u32,
                pos as u32,
                lw.rope_theta,
            );
        }
        let kv_layer = &self.kv.layers[layer_idx];
        let slot = if kv_layer.is_swa {
            self.kv.swa_slot(pos)
        } else {
            pos
        };
        let kv_base = slot * self.kv.kv_dim * 4;
        unsafe {
            std::ptr::copy_nonoverlapping(
                scratch.k.contents_ptr() as *const f32,
                kv_layer.k.contents_ptr().add(kv_base) as *mut f32,
                self.kv.kv_dim,
            );
            std::ptr::copy_nonoverlapping(
                scratch.v.contents_ptr() as *const f32,
                kv_layer.v.contents_ptr().add(kv_base) as *mut f32,
                self.kv.kv_dim,
            );
        }
        let seq_len = (pos + 1) as u32;
        let window = if kv_layer.is_swa {
            self.kv.window as u32
        } else {
            0
        };
        encode_glimmer_gqa_decode(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.q,
                offset: 0,
            },
            GlimmerBuf {
                buf: &kv_layer.k,
                offset: 0,
            },
            GlimmerBuf {
                buf: &kv_layer.v,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.attn_out,
                offset: 0,
            },
            seq_len,
            window,
            self.cfg.num_attention_heads as u32,
            self.cfg.num_key_value_heads as u32,
            self.cfg.head_dim as u32,
            self.cfg.qk_scale_factor,
        );
        encode_glimmer_sigmoid_gate_mul(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.attn_out,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.gate_attn,
                offset: 0,
            },
            qd,
        );
        encode_glimmer_dynamic_quant(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.attn_out,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.x_quant,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.quant_scale,
                offset: 0,
            },
            qd,
        );
        self.matmul1(
            enc,
            GlimmerBuf {
                buf: &scratch.x_quant,
                offset: 0,
            },
            lw.o,
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            qd,
            h,
        );
        encode_glimmer_add_inplace(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            h,
        );
        encode_glimmer_rms_norm(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden,
                offset: 0,
            },
            self.frac_buf(lw.post_attn_ln),
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            h,
            1,
            self.cfg.rms_norm_eps,
            true,
        );
        encode_glimmer_rms_norm(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            self.frac_buf(lw.pre_ff_ln),
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            h,
            1,
            self.cfg.rms_norm_eps,
            true,
        );
        encode_glimmer_dynamic_quant(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.x_quant,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.quant_scale,
                offset: 0,
            },
            h,
        );
        let xq = GlimmerBuf {
            buf: &scratch.x_quant,
            offset: 0,
        };
        self.matmul1(
            enc,
            xq,
            lw.mlp_gate,
            GlimmerBuf {
                buf: &scratch.mlp_gate,
                offset: 0,
            },
            h,
            inter,
        );
        self.matmul1(
            enc,
            xq,
            lw.mlp_up,
            GlimmerBuf {
                buf: &scratch.mlp_up,
                offset: 0,
            },
            h,
            inter,
        );
        encode_glimmer_silu_mul(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.mlp_gate,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.mlp_up,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.mlp_mid,
                offset: 0,
            },
            inter,
            1,
        );
        encode_glimmer_dynamic_quant(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.mlp_mid,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.x_quant,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.quant_scale,
                offset: 0,
            },
            inter,
        );
        self.matmul1(
            enc,
            GlimmerBuf {
                buf: &scratch.x_quant,
                offset: 0,
            },
            lw.mlp_down,
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            inter,
            h,
        );
        encode_glimmer_rms_norm(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            self.frac_buf(lw.post_ff_ln),
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            h,
            1,
            self.cfg.rms_norm_eps,
            true,
        );
        encode_glimmer_add_inplace(
            &self.ctx,
            enc,
            GlimmerBuf {
                buf: &scratch.hidden,
                offset: 0,
            },
            GlimmerBuf {
                buf: &scratch.hidden2,
                offset: 0,
            },
            h,
        );
    }

    pub fn forward(&mut self, tokens: &[u32], logits_mode: LogitsMode) -> Result<Vec<f32>, ModelExecError> {
        if tokens.is_empty() {
            return Err(ModelExecError::InvalidRequest("empty token batch".into()));
        }
        let start_pos = self.kv.seq_len;
        if start_pos + tokens.len() > self.kv.max_context_tokens {
            return Err(ModelExecError::ContextLimitExceeded {
                requested: start_pos + tokens.len(),
                max_context: self.kv.max_context_tokens,
            });
        }
        let disp = KernelDispatcher::new(&self.ctx);
        let mut last_logits = vec![0.0f32; self.cfg.vocab_size];
        if start_pos == 0 {
            self.kv.reset_and_zeroize();
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            unsafe {
                *(self.scratch.token_ids.contents_ptr() as *mut u32) = tok;
            }
            disp.run_sync(|enc| {
                let _ = enc;
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf {
                        buf: &self.scratch.token_ids,
                        offset: 0,
                    },
                    self.frac_w(self.embed),
                    GlimmerBuf {
                        buf: &self.scratch.hidden,
                        offset: 0,
                    },
                    self.cfg.hidden_size as u32,
                    1,
                );
                for (li, lw) in self.layers.iter().enumerate() {
                    self.run_layer(enc, lw, li, pos);
                }
                encode_glimmer_rms_norm(
                    &self.ctx,
                    enc,
                    GlimmerBuf {
                        buf: &self.scratch.hidden,
                        offset: 0,
                    },
                    self.frac_buf(self.final_norm),
                    GlimmerBuf {
                        buf: &self.scratch.hidden2,
                        offset: 0,
                    },
                    self.cfg.hidden_size as u32,
                    1,
                    self.cfg.rms_norm_eps,
                    true,
                );
                encode_glimmer_dynamic_quant(
                    &self.ctx,
                    enc,
                    GlimmerBuf {
                        buf: &self.scratch.hidden2,
                        offset: 0,
                    },
                    GlimmerBuf {
                        buf: &self.scratch.x_quant,
                        offset: 0,
                    },
                    GlimmerBuf {
                        buf: &self.scratch.quant_scale,
                        offset: 0,
                    },
                    self.cfg.hidden_size as u32,
                );
                self.matmul1(
                    enc,
                    GlimmerBuf {
                        buf: &self.scratch.x_quant,
                        offset: 0,
                    },
                    self.lm_head,
                    GlimmerBuf {
                        buf: &self.scratch.logits,
                        offset: 0,
                    },
                    self.cfg.hidden_size as u32,
                    self.cfg.vocab_size as u32,
                );
                encode_glimmer_logit_softcapping(
                    &self.ctx,
                    enc,
                    GlimmerBuf {
                        buf: &self.scratch.logits,
                        offset: 0,
                    },
                    self.cfg.vocab_size as u32,
                    self.cfg.final_logit_softcapping,
                    self.cfg.output_multiplier,
                );
            });
            let want = matches!(logits_mode, LogitsMode::All)
                || i + 1 == tokens.len()
                || matches!(logits_mode, LogitsMode::LastTokenOnly);
            if want {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.scratch.logits.contents_ptr() as *const f32,
                        last_logits.as_mut_ptr(),
                        self.cfg.vocab_size,
                    );
                }
            }
        }
        self.kv.seq_len = start_pos + tokens.len();
        Ok(last_logits)
    }

    pub fn forward_decode_argmax_gpu(&mut self, token: u32) -> Result<(u32, f32), ModelExecError> {
        let logits = self.forward(&[token], LogitsMode::LastTokenOnly)?;
        let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        Ok((best_i as u32, best_v))
    }
}