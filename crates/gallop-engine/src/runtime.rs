//! Stateful Gallop Runtime combining Metal model execution, tokenizer, Radix Prefix Cache,
//! DSpark speculative telemetry, macOS hardware introspection, and streaming generation.

use crate::chat_protocol::{
    render_inkling2_prompt, EOS_TOKEN_ID, InklingStreamParser, ParsedStreamEvent,
    TOK_END_MESSAGE, TOK_MSG_USER,
};
use crate::dspark::DsparkMetalModel;
use crate::model::{Inkling2MetalModel, LogitsMode, SwaConvCheckpoint};
use crate::qwen4_cache::{compute_qwen4_model_fingerprint, Qwen4PrefixCache};
use crate::glimmer_cache::{compute_glimmer_model_fingerprint, GlimmerFullPrefixSnapshot, GlimmerPrefixCache};
use crate::glimmer_chat_protocol::{
    render_glimmer_prompt, GlimmerStreamParser, GLIMMER_EOS_ID, GLIMMER_EOT_ID,
};
use crate::glimmer_dflash2::{choose_dflash2_verify_len, GlimmerDflash2Engine};
use crate::glimmer_model::{GlimmerMetalModel, GLIMMER_PREFILL_CHUNK};
use crate::qwen4_chat_protocol::{render_qwen4_prompt, Qwen4StreamParser};
use crate::qwen4_model::{
    Qwen4FullPrefixSnapshot, Qwen4MetalModel, Qwen4StateCheckpoint, MAX_SPEC_VERIFY,
};
use crate::radix_cache::{compute_model_fingerprint_with_precision, TieredPrefixCache};
use crate::speculator::{
    propose_suffix_draft, propose_suffix_draft_adaptive, propose_suffix_draft_min_ngram,
    sample_temperature_fast,
    sample_temperature_with_prob, verify_speculative_block, verify_speculative_block_exact,
    DraftProposal, DsparkTracker,
};
use anyhow::{Context, Result};
use gallop_metal::MetalContext;
use gallop_protocol::{
    ChatCompletionRequest, EngineConfig, EngineState, KvPrecision, MemoryBreakdown,
    ModelArchitecture, ModelDescriptor, ReasoningEffort, StopCondition, TelemetrySnapshot,
};
use gallop_weights::{
    detect_model_architecture, discover_local_models, DetectedArchitecture, GlimmerModelFiles,
    Inkling2ModelFiles, Qwen4ModelFiles,
};
use parking_lot::{Mutex, RwLock};
use rand::SeedableRng;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

const MAX_QUEUED_REQUESTS: usize = 12;
const MIN_GENERATION_HEADROOM_TOKENS: usize = 16;
const MAX_L2_L3_SNAPSHOT_TOKENS: usize = 65_536;
const MAX_L1_SWA_CHECKPOINTS: usize = 6;
const MAX_QWEN4_L1_CHECKPOINTS: usize = 8;

#[derive(Debug, Clone)]
pub enum PreflightError {
    ModelNotLoaded,
    ServerBusy {
        queued: usize,
        max_queued: usize,
    },
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_context_tokens: usize,
    },
    EmptyPrompt,
    Tokenize(String),
}

struct PreflightState {
    tokenizer: Option<Arc<Tokenizer>>,
    architecture: Option<ModelArchitecture>,
    max_context_tokens: usize,
    default_effort: ReasoningEffort,
}

/// Active bytes read per B=1 decode step (Inkling-2-Mini ≈ 4.04 GB).
const INKLING2_ACTIVE_BYTES_PER_DECODE: f64 = 4.04e9;
/// Active bytes read per B=1 decode step for Qwen4-35B-A3B 4-bit (verified via MTLCounterSampleBuffer ledger: 2,035.1 MB = 2.035 GB).
const QWEN4_ACTIVE_BYTES_PER_DECODE: f64 = 2.035e9;
/// Active bytes read per B=1 decode for Muse Glimmer 1.5 30B INT4 dense (~14.3 GB: 27.8B active text params * 0.5156 B).
const GLIMMER_ACTIVE_BYTES_PER_DECODE: f64 = 1.43e10;

pub struct HardwareInfo {
    pub gpu_name: String,
    pub gpu_cores: u32,
    pub metal_version: String,
    pub total_system_mib: u64,
    pub wired_limit_mib: u64,
    pub bandwidth_ceiling_gbs: f32,
}

impl HardwareInfo {
    pub fn probe(ctx: &MetalContext) -> Self {
        let total_mem_bytes = sysctl_u64("hw.memsize").unwrap_or(64 * 1024 * 1024 * 1024);
        let total_system_mib = total_mem_bytes / (1024 * 1024);
        let wired_limit_mib = ctx.recommended_max_working_set_bytes / (1024 * 1024);

        let gpu_name = ctx.device_name.clone();
        // M2 Max bandwidth ceiling is 400 GB/s; detect M2 Ultra (800), M3/M4 Max (400/546), Pro (200)
        let (gpu_cores, bandwidth_ceiling_gbs) = if gpu_name.contains("M2 Max") {
            (38, 400.0)
        } else if gpu_name.contains("M2 Ultra") {
            (76, 800.0)
        } else if gpu_name.contains("M3 Max") {
            (40, 400.0)
        } else if gpu_name.contains("M4 Max") {
            (40, 546.0)
        } else {
            (32, 400.0)
        };

        Self {
            gpu_name,
            gpu_cores,
            metal_version: "Metal 4 (MSL 3.2)".to_string(),
            total_system_mib,
            wired_limit_mib,
            bandwidth_ceiling_gbs,
        }
    }
}

fn sysctl_u64(key: &str) -> Option<u64> {
    let out = Command::new("sysctl").args(["-n", key]).output().ok()?;
    let s = String::from_utf8(out.stdout).ok()?;
    s.trim().parse::<u64>().ok()
}

#[derive(Debug, Clone, Copy)]
pub struct PrefillReport {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub created_cache_tokens: usize,
}

pub struct GenerationSummary {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub created_cache_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: String,
    pub matched_stop_sequence: Option<String>,
}

pub struct GallopRuntime {
    pub metal: Arc<MetalContext>,
    pub hw: HardwareInfo,
    inner: Mutex<RuntimeInner>,
    /// Lock-free / non-blocking telemetry snapshot updated during prefill & decode so GPUI
    /// and `/health` ALWAYS respond in <1ms even while a long inference is running on Metal.
    telemetry_cache: RwLock<TelemetrySnapshot>,
    /// Lock-free preflight validation state so HTTP 400 `context_length_exceeded` & 503 busy checks
    /// never wait behind an active 128K prefill lock!
    preflight: RwLock<PreflightState>,
    /// Number of requests currently executing or queued waiting for the GPU inference lock.
    queued_requests: AtomicUsize,
    /// Dedicated single-owner GPU scheduler supporting cooperative chunked prefill / decode interleaving (P0-4).
    scheduler: crate::scheduler::GpuScheduler,
    /// Pending macOS memory-pressure flag set lock-free by GCD (`0=Normal, 1=Warn, 2=Critical`) (P1-5).
    pressure_flag: Arc<AtomicU8>,
    /// Keeps the GCD `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` listener alive for runtime lifetime.
    _pressure_monitor: crate::memory_guard::MemoryPressureMonitor,
}

struct RuntimeInner {
    config: EngineConfig,
    state: EngineState,
    status_message: String,
    active_model_id: String,
    active_model_name: String,
    active_architecture: Option<ModelArchitecture>,
    available_models: Vec<ModelDescriptor>,
    model: Option<Inkling2MetalModel>,
    /// Native Qwen4-35B-A3B Metal 4 model (mutually exclusive with `model` to stay cleanly inside 64GB UMA).
    qwen4_model: Option<Qwen4MetalModel>,
    /// Muse Glimmer 1.5 30B INT4 text model (mutually exclusive with Inkling/Qwen4).
    glimmer_model: Option<GlimmerMetalModel>,
    glimmer_dflash: GlimmerDflash2Engine,
    /// L2 UMA + L3 NVMe persistent prefix cache for Muse Glimmer 1.5 (survives restarts & hot-swaps!).
    glimmer_cache: GlimmerPrefixCache,
    /// Compact L1 recurrent state checkpoints for Qwen4 multi-turn prefix reuse (~63 MiB each).
    qwen4_checkpoints: Vec<Qwen4StateCheckpoint>,
    /// L2 UMA + L3 NVMe persistent prefix cache for Qwen4-35B-A3B (survives restarts & hot-swaps!).
    qwen4_cache: Qwen4PrefixCache,
    /// Official GPU-resident DSpark neural draft model (`mtp.safetensors`, Q4_0 3-layer + folded Q8_0 Markov head).
    dspark_model: Option<DsparkMetalModel>,
    /// True when `dspark_model`'s 3-layer context KV cache + `f_rnn` is 100% lockstep-synced with `live_seq_tokens`.
    dspark_synced: bool,
    tokenizer: Option<Tokenizer>,
    tok_end_message: Option<u32>,
    tok_msg_user: Option<u32>,
    cache: TieredPrefixCache,
    /// Exact token sequence whose Full KV + SWA/DeltaNet + short-conv states are currently live in the active model.
    live_seq_tokens: Vec<u32>,
    /// Bit-exact L1 (SWA ring + short-conv) checkpoints keyed by prefix length for zero-corruption rewind!
    live_swa_checkpoints: Vec<SwaConvCheckpoint>,
    dspark: DsparkTracker,
    decode_tok_s: f32,
    prefill_tok_s: f32,
    last_ttft_ms: f32,
    active_requests: u32,
    total_requests_served: u64,
    total_tokens_generated: u64,
}

fn default_models_root() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".gallop/models")
}

fn map_arch(a: DetectedArchitecture) -> ModelArchitecture {
    match a {
        DetectedArchitecture::Inkling2Mini => ModelArchitecture::Inkling2Mini,
        DetectedArchitecture::Qwen4Moe => ModelArchitecture::Qwen4Moe,
        DetectedArchitecture::MuseGlimmer15 => ModelArchitecture::MuseGlimmer15,
    }
}

fn scan_model_descriptors(active_dir: Option<&Path>) -> Vec<ModelDescriptor> {
    let root = default_models_root();
    let discovered = discover_local_models(&root, active_dir);
    let canon_active = active_dir
        .map(|d| std::fs::canonicalize(d).unwrap_or_else(|_| d.to_path_buf()));
    discovered
        .into_iter()
        .map(|m| {
            let arch = map_arch(m.architecture);
            let canon_m = std::fs::canonicalize(&m.dir).unwrap_or_else(|_| m.dir.clone());
            let is_active = canon_active.as_ref().map(|a| a == &canon_m).unwrap_or(false);
            ModelDescriptor {
                id: m.id,
                display_name: m.display_name,
                architecture: arch,
                dir: m.dir,
                disk_size_mib: m.disk_size_mib,
                recommended_context: m.recommended_context,
                supports_dspark: arch.supports_dspark(),
                is_active,
            }
        })
        .collect()
}

fn default_l3_cache_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".gallop/cache")
}

impl GallopRuntime {
    pub fn new(config: EngineConfig) -> Result<Self> {
        let metal = Arc::new(MetalContext::new().context("initializing Metal on Apple Silicon")?);
        let hw = HardwareInfo::probe(&metal);

        // Allocate up to 6 GiB L2 UMA Pool (clamped to half of KV budget, min 2 GiB) + 6 GiB L3 NVMe disk cache
        let l2_mib = (config.kv_memory_budget_mib / 2).clamp(2048, 6144);
        let cache = TieredPrefixCache::new(
            config.enable_radix_cache,
            l2_mib * 1024 * 1024,
            6 * 1024 * 1024 * 1024,
            default_l3_cache_dir(),
            0,
        );
        let dspark = DsparkTracker::new(config.enable_dspark, false);

        let initial_max_ctx = config.max_context_tokens;
        let initial_effort = config.default_reasoning_effort;
        let enable_spec = config.enable_dspark;
        let available_models = scan_model_descriptors(None);
        let initial_inner = RuntimeInner {
            config,
            state: EngineState::Stopped,
            status_message: "Engine idle — select Inkling 2 Mini or Qwen4-35B-A3B to load".into(),
            active_model_id: String::new(),
            active_model_name: String::new(),
            active_architecture: None,
            available_models,
            model: None,
            qwen4_model: None,
            glimmer_model: None,
            glimmer_dflash: GlimmerDflash2Engine::new(enable_spec),
            glimmer_cache: GlimmerPrefixCache::new(GlimmerPrefixCache::default_cache_dir()),
            qwen4_checkpoints: Vec::new(),
            qwen4_cache: Qwen4PrefixCache::new(Qwen4PrefixCache::default_cache_dir()),
            dspark_model: None,
            dspark_synced: false,
            tokenizer: None,
            tok_end_message: None,
            tok_msg_user: None,
            cache,
            live_seq_tokens: Vec::new(),
            live_swa_checkpoints: Vec::new(),
            dspark,
            decode_tok_s: 0.0,
            prefill_tok_s: 0.0,
            last_ttft_ms: 0.0,
            active_requests: 0,
            total_requests_served: 0,
            total_tokens_generated: 0,
        };
        let initial_snap = Self::build_snapshot(&hw, &initial_inner);

        let pressure_flag = Arc::new(AtomicU8::new(0));
        let pf_cb = Arc::clone(&pressure_flag);
        let pressure_monitor = crate::memory_guard::MemoryPressureMonitor::start(move |level| {
            let code = match level {
                crate::memory_guard::MemoryPressureLevel::Normal => 0,
                crate::memory_guard::MemoryPressureLevel::Warn => 1,
                crate::memory_guard::MemoryPressureLevel::Critical => 2,
            };
            if code > 0 {
                pf_cb.fetch_max(code, Ordering::AcqRel);
                tracing::warn!(level = ?level, "macOS memory pressure event received; L2 cache trim scheduled");
            }
        });

        Ok(Self {
            metal,
            hw,
            inner: Mutex::new(initial_inner),
            telemetry_cache: RwLock::new(initial_snap),
            preflight: RwLock::new(PreflightState {
                tokenizer: None,
                architecture: None,
                max_context_tokens: initial_max_ctx,
                default_effort: initial_effort,
            }),
            queued_requests: AtomicUsize::new(0),
            scheduler: crate::scheduler::GpuScheduler::spawn("gallop-gpu-sched"),
            pressure_flag,
            _pressure_monitor: pressure_monitor,
        })
    }

    pub fn scheduler_pending_jobs(&self) -> usize {
        self.scheduler.pending_jobs()
    }

    fn apply_pending_memory_pressure(&self, g: &mut RuntimeInner) {
        use crate::prefix_cache::PrefixCacheBackend;
        let level = self.pressure_flag.swap(0, Ordering::AcqRel);
        if level == 0 {
            return;
        }
        if level >= 2 {
            tracing::warn!("CRITICAL memory pressure: purging L2 prefix caches and releasing PLE pages");
            g.cache.purge_l2();
            g.qwen4_cache.purge_l2();
            g.glimmer_cache.purge_l2();
            if let Some(q) = g.qwen4_model.as_ref() {
                q.files.advise_ple_pages(false);
            }
        } else {
            let half_l2 = (g.config.kv_memory_budget_mib as usize / 4).max(512) * 1024 * 1024;
            tracing::info!(target_mib = half_l2 / (1024 * 1024), "WARN memory pressure: trimming L2 prefix caches");
            g.cache.trim_l2_to_budget(half_l2);
            g.qwen4_cache.trim_l2_to_budget(half_l2);
            g.glimmer_cache.trim_l2_to_budget(half_l2);
        }
    }

    fn build_snapshot(hw: &HardwareInfo, g: &RuntimeInner) -> TelemetrySnapshot {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let (weights_mib, dspark_mib, kv_cache_mib, scratch_arena_mib, ple_mmap_mib) =
            if let Some(m) = &g.model {
                (
                    m.files.weights_size_mib(),
                    m.files.dspark_size_mib(),
                    (m.kv_arena.total_bytes() as u64) / (1024 * 1024),
                    (m.scratch.total_bytes() as u64) / (1024 * 1024),
                    0u64,
                )
            } else if let Some(q) = &g.qwen4_model {
                (
                    q.files.gpu_weights_mib(),
                    0u64,
                    (q.state_arena.total_bytes() as u64) / (1024 * 1024),
                    (q.scratch.total_bytes() as u64) / (1024 * 1024),
                    q.files.ple_mmap_mib(),
                )
            } else if let Some(gl) = &g.glimmer_model {
                let df_mib = g
                    .glimmer_dflash
                    .model
                    .as_ref()
                    .map(|m| m.files.size_mib())
                    .unwrap_or(0);
                (
                    gl.files.gpu_weights_mib(),
                    df_mib,
                    (gl.kv.total_kv_bytes() as u64) / (1024 * 1024),
                    (gl.scratch_total_bytes() as u64) / (1024 * 1024),
                    0u64,
                )
            } else {
                (0, 0, 0, 0, 0)
            };

        let radix_stats = g.cache.stats(g.live_seq_tokens.len());
        let l1_ckpt_mib: u64 = if g.qwen4_model.is_some() {
            g.qwen4_checkpoints
                .iter()
                .map(|c| c.byte_size() as u64)
                .sum::<u64>()
                / (1024 * 1024)
        } else {
            g.live_swa_checkpoints
                .iter()
                .map(|c| c.byte_size() as u64)
                .sum::<u64>()
                / (1024 * 1024)
        };
        let radix_prefix_mib = g.cache.l2_used_mib()
            + l1_ckpt_mib
            + ((g.qwen4_cache.l2_bytes() + g.glimmer_cache.l2_bytes()) as u64) / (1024 * 1024);

        let active_bytes_per_decode = match g.active_architecture {
            Some(ModelArchitecture::Qwen4Moe) => QWEN4_ACTIVE_BYTES_PER_DECODE,
            Some(ModelArchitecture::MuseGlimmer15) => GLIMMER_ACTIVE_BYTES_PER_DECODE,
            _ => INKLING2_ACTIVE_BYTES_PER_DECODE,
        };
        let effective_bandwidth_gbs =
            ((g.decode_tok_s as f64 * active_bytes_per_decode) / 1e9) as f32;
        let bandwidth_util_pct =
            ((effective_bandwidth_gbs / hw.bandwidth_ceiling_gbs) * 100.0).min(100.0);

        TelemetrySnapshot {
            timestamp_ms: now_ms,
            state: g.state,
            status_message: g.status_message.clone(),
            gpu_name: hw.gpu_name.clone(),
            gpu_cores: hw.gpu_cores,
            metal_version: hw.metal_version.clone(),
            bandwidth_ceiling_gbs: hw.bandwidth_ceiling_gbs,
            decode_tok_s: g.decode_tok_s,
            prefill_tok_s: g.prefill_tok_s,
            last_ttft_ms: g.last_ttft_ms,
            effective_bandwidth_gbs,
            bandwidth_util_pct,
            active_requests: g.active_requests,
            total_requests_served: g.total_requests_served,
            total_tokens_generated: g.total_tokens_generated,
            memory: MemoryBreakdown {
                total_system_mib: hw.total_system_mib,
                wired_limit_mib: hw.wired_limit_mib,
                weights_mib,
                dspark_mib,
                kv_cache_mib,
                radix_prefix_mib,
                scratch_arena_mib,
                ple_mmap_mib,
            },
            dspark: if g.glimmer_model.is_some() {
                let df = &g.glimmer_dflash;
                let mean_acc = df.mean_accepted();
                gallop_protocol::DsparkStats {
                    enabled: df.enabled,
                    loaded: df.model.is_some(),
                    avg_accepted_tokens: mean_acc,
                    speedup_multiplier: if df.total_steps > 0 {
                        (1.0 + mean_acc) / 1.15
                    } else {
                        1.0
                    },
                    total_draft_steps: df.total_steps,
                    total_accepted_tokens: df.total_accepted,
                }
            } else {
                g.dspark.stats()
            },
            radix: radix_stats,
            config: g.config.clone(),
            active_model_id: g.active_model_id.clone(),
            active_model_name: g.active_model_name.clone(),
            active_architecture: g.active_architecture,
            available_models: g.available_models.clone(),
        }
    }

    #[inline]
    fn publish_telemetry(&self, g: &RuntimeInner) {
        *self.telemetry_cache.write() = Self::build_snapshot(&self.hw, g);
    }

    pub fn scan_models(&self) -> Vec<ModelDescriptor> {
        let mut g = self.inner.lock();
        let active_dir = if g.model.is_some() || g.qwen4_model.is_some() {
            Some(g.config.model_dir.as_path())
        } else {
            None
        };
        g.available_models = scan_model_descriptors(active_dir);
        self.publish_telemetry(&g);
        g.available_models.clone()
    }

    pub fn select_model(&self, model_id: &str) -> Result<()> {
        let target_dir = {
            let mut g = self.inner.lock();
            let active_dir = if g.model.is_some() || g.qwen4_model.is_some() {
                Some(g.config.model_dir.as_path())
            } else {
                None
            };
            g.available_models = scan_model_descriptors(active_dir);
            let needle = model_id.trim().to_ascii_lowercase();
            // If already active, no-op!
            if (g.model.is_some() || g.qwen4_model.is_some())
                && g.active_model_id.eq_ignore_ascii_case(&needle)
            {
                return Ok(());
            }
            let found = g
                .available_models
                .iter()
                .find(|m| {
                    m.id.eq_ignore_ascii_case(&needle)
                        || m.display_name.eq_ignore_ascii_case(&needle)
                })
                .or_else(|| {
                    // Longest matching local model id prevents "qwen4-35b-a3b" from shadowing
                    // "qwen4-35b-a3b-uncensored".
                    g.available_models
                        .iter()
                        .filter(|m| needle.contains(&m.id.to_ascii_lowercase()))
                        .max_by_key(|m| m.id.len())
                })
                .map(|m| m.dir.clone());
            found.ok_or_else(|| anyhow::anyhow!("local model '{model_id}' not found in ~/.gallop/models"))?
        };
        self.load_model(target_dir)
    }

    /// Ensure the requested model ID is loaded before preflight/inference.
    /// - Empty string or Claude/Anthropic aliases (`claude-*`, `auto*`, `sonnet*`, `opus*`, `haiku*`)
    ///   route immediately (0ms) to the currently active local model so Claude Code background
    ///   Haiku/subagent calls NEVER trigger a reload or 404!
    /// - If it explicitly matches a *different* discovered local model, performs exclusive hot-swap cleanly.
    pub fn ensure_model_for_request(&self, requested_model: &str) -> Result<()> {
        let trimmed = requested_model.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let target_id: Option<String> = {
            let snap = self.telemetry_cache.read();
            let is_loaded = snap.active_architecture.is_some();
            if is_loaded && snap.active_model_id.eq_ignore_ascii_case(trimmed) {
                None
            } else {
                let needle = trimmed.to_ascii_lowercase();
                let best_match = snap
                    .available_models
                    .iter()
                    .find(|m| {
                        m.id.eq_ignore_ascii_case(&needle)
                            || m.display_name.eq_ignore_ascii_case(&needle)
                    })
                    .or_else(|| {
                        snap.available_models
                            .iter()
                            .filter(|m| needle.contains(&m.id.to_ascii_lowercase()))
                            .max_by_key(|m| m.id.len())
                    });
                match best_match {
                    Some(m) if is_loaded && m.id.eq_ignore_ascii_case(&snap.active_model_id) => None,
                    Some(m) => Some(m.id.clone()),
                    None => None,
                }
            }
        };
        if let Some(id) = target_id {
            tracing::info!(target_model = %id, requested = %trimmed, "Auto-switching active local model for incoming request");
            self.select_model(&id)?;
        }
        Ok(())
    }

    pub fn load_model(&self, model_dir: PathBuf) -> Result<()> {
        let (max_ctx, kv_precision, default_effort) = {
            let mut g = self.inner.lock();
            // Exclusive hot-swap: ALWAYS release previous model's GPU Metal buffers BEFORE
            // mapping/allocating the new model so 64 GB UMA never sees two models resident at once!
            if let Some(m) = g.model.as_mut() {
                m.kv_arena.reset_and_zeroize();
            }
            // Preserve valuable live Qwen4 prefix to L2 + L3 NVMe BEFORE hot-swapping away!
            let preserved_q4 = if g.config.enable_radix_cache
                && g.live_seq_tokens.len() >= 1024
                && g.live_seq_tokens.len() <= MAX_L2_L3_SNAPSHOT_TOKENS
            {
                g.qwen4_model.as_ref().map(|q| {
                    let cr = q.files.config.text_config.indexer_compress_ratio;
                    Arc::new(q.state_arena.capture_full_snapshot(&g.live_seq_tokens, cr))
                })
            } else {
                None
            };
            if let Some(snap) = preserved_q4 {
                g.qwen4_cache.insert_l2(snap.clone(), false);
                g.qwen4_cache.persist_l3_async(snap);
            }
            // Preserve valuable live Glimmer prefix to L2 + L3 NVMe BEFORE hot-swapping away!
            let preserved_gl = if g.config.enable_radix_cache
                && g.live_seq_tokens.len() >= 1024
                && g.live_seq_tokens.len() <= MAX_L2_L3_SNAPSHOT_TOKENS
            {
                let fp = g.glimmer_cache.model_fingerprint();
                g.glimmer_model.as_ref().map(|gl| {
                    Arc::new(gl.capture_full_snapshot(
                        &g.live_seq_tokens,
                        g.glimmer_dflash.model.as_ref(),
                        fp,
                    ))
                })
            } else {
                None
            };
            if let Some(snap) = preserved_gl {
                g.glimmer_cache.insert_l2(snap.clone(), false);
                g.glimmer_cache.persist_l3_async(snap);
            }
            if let Some(q) = g.qwen4_model.as_mut() {
                q.state_arena.zeroize_all();
                q.files.advise_ple_pages(false);
            }
            if let Some(dm) = g.dspark_model.as_mut() {
                dm.reset();
            }
            g.model = None;
            g.qwen4_model = None;
            g.glimmer_model = None;
            g.qwen4_checkpoints.clear();
            g.dspark_model = None;
            g.dspark_synced = false;
            g.tokenizer = None;
            g.live_seq_tokens.clear();
            for mut ckpt in g.live_swa_checkpoints.drain(..) {
                ckpt.zeroize();
            }
            g.cache.purge_and_zeroize();
            g.active_architecture = None;
            g.state = EngineState::LoadingWeights;
            g.config.model_dir = model_dir.clone();
            g.status_message = format!("Zero-copy mapping weights from {}...", model_dir.display());
            {
                let mut pf = self.preflight.write();
                pf.tokenizer = None;
                pf.architecture = None;
            }
            self.publish_telemetry(&g);
            (
                g.config.max_context_tokens,
                g.config.kv_precision,
                g.config.default_reasoning_effort,
            )
        };

        let detected = match detect_model_architecture(&model_dir) {
            Ok(a) => a,
            Err(e) => {
                let mut g = self.inner.lock();
                g.state = EngineState::Error;
                g.status_message = format!("Model detection failed: {e}");
                self.publish_telemetry(&g);
                return Err(e.into());
            }
        };

        match detected {
            DetectedArchitecture::Inkling2Mini => {
                let files = match Inkling2ModelFiles::open(&model_dir) {
                    Ok(f) => f,
                    Err(e) => {
                        let mut g = self.inner.lock();
                        g.state = EngineState::Error;
                        g.status_message = format!("Weight load failed: {e}");
                        self.publish_telemetry(&g);
                        return Err(e.into());
                    }
                };

                let tokenizer = Tokenizer::from_file(&files.tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("failed loading tokenizer.json: {e}"))?;

                let has_dspark = files.dspark_weights.is_some();
                let model_fp = compute_model_fingerprint_with_precision(
                    &model_dir,
                    files.weights_size_mib(),
                    kv_precision,
                );
                let tok_end_message = tokenizer.token_to_id(TOK_END_MESSAGE);
                let tok_msg_user = tokenizer.token_to_id(TOK_MSG_USER);
                let avail_mem = crate::memory_guard::available_system_memory_bytes();
                let req_bytes = files.weights_size_mib() * 1024 * 1024;
                let budget_report = crate::memory_guard::check_model_memory_budget(
                    "Inkling-2-Mini",
                    req_bytes,
                    self.metal.recommended_max_working_set_bytes,
                    avail_mem,
                )?;
                if let Some(warn_msg) = &budget_report.warning {
                    tracing::warn!("{warn_msg}");
                }
                let mut model = Inkling2MetalModel::load_with_precision(
                    self.metal.clone(),
                    files,
                    max_ctx,
                    2048,
                    kv_precision,
                )?;
                let dspark_model = if has_dspark {
                    match DsparkMetalModel::load(&model) {
                        Ok(dm) => {
                            model.capture_dspark_taps = true;
                            tracing::info!(
                                "Official GPU DSpark neural draft engine loaded (Q4_0 3L + folded Markov head)"
                            );
                            Some(dm)
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "Failed loading DSpark draft engine; falling back to suffix speculator"
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                let dspark_loaded = dspark_model.is_some();
                let tok_arc = Arc::new(tokenizer.clone());

                let mut g = self.inner.lock();
                g.dspark = DsparkTracker::new(g.config.enable_dspark, dspark_loaded);
                g.dspark_model = dspark_model;
                g.dspark_synced = dspark_loaded;
                g.model = Some(model);
                g.qwen4_model = None;
                g.tokenizer = Some(tokenizer);
                g.tok_end_message = tok_end_message;
                g.tok_msg_user = tok_msg_user;
                g.cache.set_model_fingerprint(model_fp);
                g.available_models = scan_model_descriptors(Some(&model_dir));
                let active_desc = g.available_models.iter().find(|m| m.is_active).cloned();
                g.active_model_id = active_desc
                    .as_ref()
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "inkling-2-mini".into());
                g.active_model_name = active_desc
                    .as_ref()
                    .map(|m| m.display_name.clone())
                    .unwrap_or_else(|| "Inkling 2 Mini".into());
                g.active_architecture = Some(ModelArchitecture::Inkling2Mini);
                g.state = EngineState::Ready;
                let kv_label = match kv_precision {
                    KvPrecision::Fp16 => "FP16",
                    KvPrecision::Q8_0 => "Q8_0",
                };
                g.status_message = format!(
                    "Inkling 2 Mini resident in UMA (DSpark: {}, KV: {kv_label}, MaxCtx: {}K)",
                    if dspark_loaded { "loaded" } else { "missing" },
                    max_ctx / 1024
                );
                {
                    let mut pf = self.preflight.write();
                    pf.tokenizer = Some(tok_arc);
                    pf.architecture = Some(ModelArchitecture::Inkling2Mini);
                    pf.max_context_tokens = max_ctx;
                    pf.default_effort = default_effort;
                }
                self.publish_telemetry(&g);
                Ok(())
            }
            DetectedArchitecture::Qwen4Moe => {
                let files = match Qwen4ModelFiles::open(&model_dir) {
                    Ok(f) => f,
                    Err(e) => {
                        let mut g = self.inner.lock();
                        g.state = EngineState::Error;
                        g.status_message = format!("Qwen4 weight load failed: {e}");
                        self.publish_telemetry(&g);
                        return Err(e.into());
                    }
                };
                let tokenizer = Tokenizer::from_file(&files.tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("failed loading Qwen4 tokenizer.json: {e}"))?;
                let gpu_weights_mib = files.gpu_weights_mib();
                let gpu_gib = gpu_weights_mib as f32 / 1024.0;
                let ple_gib = files.ple_mmap_mib() as f32 / 1024.0;
                let qwen4_fp = compute_qwen4_model_fingerprint(&model_dir, gpu_weights_mib);
                let avail_mem = crate::memory_guard::available_system_memory_bytes();
                let req_bytes = gpu_weights_mib * 1024 * 1024;
                let budget_report = crate::memory_guard::check_model_memory_budget(
                    "Qwen4-35B-A3B",
                    req_bytes,
                    self.metal.recommended_max_working_set_bytes,
                    avail_mem,
                )?;
                if let Some(warn_msg) = &budget_report.warning {
                    tracing::warn!("{warn_msg}");
                }
                files.advise_ple_pages(true);
                let qwen4_model = Qwen4MetalModel::load(self.metal.clone(), files, max_ctx)?;
                let actual_max_ctx = qwen4_model.state_arena.max_context_tokens;
                let mtp_loaded = qwen4_model.has_mtp();
                let tok_arc = Arc::new(tokenizer.clone());

                let mut g = self.inner.lock();
                g.dspark = DsparkTracker::new(g.config.enable_dspark, mtp_loaded);
                g.dspark_model = None;
                g.dspark_synced = false;
                g.model = None;
                g.qwen4_model = Some(qwen4_model);
                g.qwen4_checkpoints.clear();
                g.qwen4_cache.set_model_fingerprint(qwen4_fp);
                g.tokenizer = Some(tokenizer);
                g.tok_end_message = None;
                g.tok_msg_user = None;
                g.available_models = scan_model_descriptors(Some(&model_dir));
                let active_desc = g.available_models.iter().find(|m| m.is_active).cloned();
                g.active_model_id = active_desc
                    .as_ref()
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "qwen4-35b-a3b".into());
                g.active_model_name = active_desc
                    .as_ref()
                    .map(|m| m.display_name.clone())
                    .unwrap_or_else(|| "Qwen4 35B-A3B".into());
                g.active_architecture = Some(ModelArchitecture::Qwen4Moe);
                g.state = EngineState::Ready;
                g.status_message = format!(
                    "Qwen4 35B-A3B ready (GPU: {gpu_gib:.1} GiB, MMap PLE: {ple_gib:.1} GiB, QSA+DeltaNet{}, MaxCtx: {}K)",
                    if mtp_loaded { "+MTP" } else { "" },
                    actual_max_ctx / 1024
                );
                {
                    let mut pf = self.preflight.write();
                    pf.tokenizer = Some(tok_arc);
                    pf.architecture = Some(ModelArchitecture::Qwen4Moe);
                    pf.max_context_tokens = actual_max_ctx;
                    pf.default_effort = default_effort;
                }
                self.publish_telemetry(&g);
                Ok(())
            }
            DetectedArchitecture::MuseGlimmer15 => {
                let files = match GlimmerModelFiles::open_text_only(&model_dir) {
                    Ok(f) => f,
                    Err(e) => {
                        let mut g = self.inner.lock();
                        g.state = EngineState::Error;
                        g.status_message = format!("Glimmer weight load failed: {e}");
                        self.publish_telemetry(&g);
                        return Err(e.into());
                    }
                };
                let prompt_media = std::fs::read_to_string(&files.chat_template_path).ok();
                let _ = prompt_media;
                let tokenizer = Tokenizer::from_file(&files.tokenizer_path)
                    .map_err(|e| anyhow::anyhow!("failed loading Glimmer tokenizer.json: {e}"))?;
                let gpu_gib = files.gpu_weights_mib() as f32 / 1024.0;
                let glimmer_fp = compute_glimmer_model_fingerprint(
                    &model_dir,
                    files.gpu_weights_mib() * 1024 * 1024,
                );
                let avail_mem = crate::memory_guard::available_system_memory_bytes();
                let req_bytes = files.gpu_weights_mib() * 1024 * 1024;
                let budget_report = crate::memory_guard::check_model_memory_budget(
                    "Muse-Glimmer-1.5",
                    req_bytes,
                    self.metal.recommended_max_working_set_bytes,
                    avail_mem,
                )?;
                if let Some(warn_msg) = &budget_report.warning {
                    tracing::warn!("{warn_msg}");
                }
                let glimmer_model = GlimmerMetalModel::load(self.metal.clone(), files, max_ctx)?;
                let actual_max_ctx = glimmer_model.kv.max_context_tokens;
                let tok_arc = Arc::new(tokenizer.clone());

                let mut g = self.inner.lock();
                g.dspark = DsparkTracker::new(false, false);
                g.dspark_model = None;
                g.dspark_synced = false;
                g.model = None;
                g.qwen4_model = None;
                g.glimmer_cache.set_model_fingerprint(glimmer_fp);
                g.glimmer_model = Some(glimmer_model);
                g.glimmer_dflash = GlimmerDflash2Engine::try_load_for_model(
                    self.metal.clone(),
                    &model_dir,
                    g.config.enable_dspark,
                );
                let dflash_tag = if g.glimmer_dflash.is_ready() {
                    " + DFlash-2"
                } else {
                    ""
                };
                g.tokenizer = Some(tokenizer);
                g.tok_end_message = Some(GLIMMER_EOS_ID);
                g.tok_msg_user = None;
                g.live_seq_tokens.clear();
                g.available_models = scan_model_descriptors(Some(&model_dir));
                let active_desc = g.available_models.iter().find(|m| m.is_active).cloned();
                g.active_model_id = active_desc
                    .as_ref()
                    .map(|m| m.id.clone())
                    .unwrap_or_else(|| "muse-glimmer-1.5-30b-int4".into());
                g.active_model_name = active_desc
                    .as_ref()
                    .map(|m| m.display_name.clone())
                    .unwrap_or_else(|| "Muse Glimmer 1.5 30B INT4".into());
                g.active_architecture = Some(ModelArchitecture::MuseGlimmer15);
                g.state = EngineState::Ready;
                g.status_message = format!(
                    "Muse Glimmer 1.5 INT4{dflash_tag} ready ({gpu_gib:.1} GiB, MaxCtx: {}K)",
                    actual_max_ctx / 1024
                );
                {
                    let mut pf = self.preflight.write();
                    pf.tokenizer = Some(tok_arc);
                    pf.architecture = Some(ModelArchitecture::MuseGlimmer15);
                    pf.max_context_tokens = actual_max_ctx;
                    pf.default_effort = default_effort;
                }
                self.publish_telemetry(&g);
                Ok(())
            }
        }
    }

    pub fn unload_model(&self) {
        let mut g = self.inner.lock();
        if let Some(m) = g.model.as_mut() {
            m.kv_arena.reset_and_zeroize();
        }
        if let Some(q) = g.qwen4_model.as_mut() {
            q.state_arena.zeroize_all();
            q.mtp_zeroize();
        }
        if let Some(gl) = g.glimmer_model.as_mut() {
            gl.kv.reset_and_zeroize();
        }
        g.glimmer_dflash.zeroize();
        if let Some(dm) = g.dspark_model.as_mut() {
            dm.reset();
        }
        g.model = None;
        g.qwen4_model = None;
        g.glimmer_model = None;
        g.qwen4_checkpoints.clear();
        g.dspark_model = None;
        g.dspark_synced = false;
        g.tokenizer = None;
        g.tok_end_message = None;
        g.tok_msg_user = None;
        g.active_model_id.clear();
        g.active_model_name.clear();
        g.active_architecture = None;
        g.available_models = scan_model_descriptors(None);
        g.cache.purge_and_zeroize();
        g.live_seq_tokens.clear();
        for mut ckpt in g.live_swa_checkpoints.drain(..) {
            ckpt.zeroize();
        }
        g.state = EngineState::Stopped;
        g.status_message = "Model unloaded and unified memory released".into();
        {
            let mut pf = self.preflight.write();
            pf.tokenizer = None;
            pf.architecture = None;
        }
        self.publish_telemetry(&g);
    }

    pub fn update_config(&self, cfg: EngineConfig) {
        let reload_dir = {
            let mut g = self.inner.lock();
            let is_loaded =
                g.model.is_some() || g.qwen4_model.is_some() || g.glimmer_model.is_some();
            let needs_reload = is_loaded
                && (g.config.kv_precision != cfg.kv_precision
                    || g.config.max_context_tokens != cfg.max_context_tokens
                    || g.config.model_dir != cfg.model_dir);
            g.cache.set_enabled(cfg.enable_radix_cache);
            g.dspark.enabled = cfg.enable_dspark;
            g.glimmer_dflash.enabled = cfg.enable_dspark;
            g.config = cfg.clone();
            {
                let mut pf = self.preflight.write();
                pf.max_context_tokens = cfg.max_context_tokens;
                pf.default_effort = cfg.default_reasoning_effort;
            }
            self.publish_telemetry(&g);
            if needs_reload {
                Some(cfg.model_dir)
            } else {
                None
            }
        };
        if let Some(dir) = reload_dir {
            tracing::info!(dir = %dir.display(), "Reloading model to apply updated config");
            if let Err(e) = self.load_model(dir) {
                tracing::error!(error = %e, "Failed reloading model after config update");
            }
        }
    }

    /// Lock-free exact token count for Anthropic `POST /v1/messages/count_tokens`.
    /// Never acquires the GPU inference lock and never rejects oversized prompts so
    /// Claude Code can inspect context size and trigger `/compact` accurately in <5ms.
    pub fn count_prompt_tokens(
        &self,
        req: &ChatCompletionRequest,
    ) -> std::result::Result<usize, PreflightError> {
        let (tok_arc, arch, default_effort) = {
            let pf = self.preflight.read();
            (pf.tokenizer.clone(), pf.architecture, pf.default_effort)
        };
        let tokenizer = tok_arc.ok_or(PreflightError::ModelNotLoaded)?;
        let prompt_str = match arch {
            Some(ModelArchitecture::Qwen4Moe) => render_qwen4_prompt(req, default_effort).0,
            Some(ModelArchitecture::MuseGlimmer15) => render_glimmer_prompt(req, default_effort),
            _ => render_inkling2_prompt(req, default_effort),
        };
        let encoding = tokenizer
            .encode(prompt_str.as_str(), false)
            .map_err(|e| PreflightError::Tokenize(e.to_string()))?;
        Ok(encoding.get_ids().len())
    }

    /// Lock-free preflight validation run BEFORE starting an HTTP SSE stream.
    /// Returns `PreflightError::ContextLengthExceeded` so OpenAI / Anthropic clients receive true HTTP 400
    /// and can automatically trigger `/compact` instead of crashing or hanging!
    pub fn preflight_validate_request(&self, req: &ChatCompletionRequest) -> std::result::Result<usize, PreflightError> {
        let queued = self.queued_requests.load(Ordering::Acquire);
        if queued >= MAX_QUEUED_REQUESTS {
            return Err(PreflightError::ServerBusy {
                queued,
                max_queued: MAX_QUEUED_REQUESTS,
            });
        }
        let (tok_arc, arch, max_ctx, default_effort) = {
            let pf = self.preflight.read();
            (
                pf.tokenizer.clone(),
                pf.architecture,
                pf.max_context_tokens,
                pf.default_effort,
            )
        };
        let tokenizer = tok_arc.ok_or(PreflightError::ModelNotLoaded)?;
        let prompt_str = match arch {
            Some(ModelArchitecture::Qwen4Moe) => render_qwen4_prompt(req, default_effort).0,
            Some(ModelArchitecture::MuseGlimmer15) => render_glimmer_prompt(req, default_effort),
            _ => render_inkling2_prompt(req, default_effort),
        };
        let encoding = tokenizer
            .encode(prompt_str.as_str(), false)
            .map_err(|e| PreflightError::Tokenize(e.to_string()))?;
        let prompt_len = encoding.get_ids().len();
        if prompt_len == 0 {
            return Err(PreflightError::EmptyPrompt);
        }
        if prompt_len + MIN_GENERATION_HEADROOM_TOKENS > max_ctx {
            return Err(PreflightError::ContextLengthExceeded {
                prompt_tokens: prompt_len,
                max_context_tokens: max_ctx,
            });
        }
        Ok(prompt_len)
    }

    pub fn purge_and_zeroize_cache(&self) {
        let mut g = self.inner.lock();
        g.cache.purge_and_zeroize();
        g.live_seq_tokens.clear();
        for mut ckpt in g.live_swa_checkpoints.drain(..) {
            ckpt.zeroize();
        }
        g.qwen4_checkpoints.clear();
        g.glimmer_cache.clear_all();
        if let Some(m) = g.model.as_mut() {
            m.kv_arena.reset_and_zeroize();
        }
        if let Some(q) = g.qwen4_model.as_mut() {
            q.state_arena.zeroize_all();
            q.mtp_zeroize();
        }
        if let Some(gl) = g.glimmer_model.as_mut() {
            gl.kv.reset_and_zeroize();
        }
        g.glimmer_dflash.zeroize();
        if let Some(dm) = g.dspark_model.as_mut() {
            dm.reset();
            g.dspark_synced = true;
        }
        g.status_message = "KV cache, DeltaNet/conv states, and prefix checkpoints securely zeroized".into();
        self.publish_telemetry(&g);
    }

    /// Non-blocking telemetry read for GPUI Control Center & `/health` (never waits on inference lock).
    pub fn telemetry(&self) -> TelemetrySnapshot {
        let mut snap = self.telemetry_cache.read().clone();
        snap.timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(snap.timestamp_ms);
        snap
    }

    /// Run a complete chat completion request, streaming parsed `ParsedStreamEvent`s via `on_event`
    /// and checking `is_cancelled()` between prefill chunks & decode tokens.
    pub fn generate_chat<F, C>(
        &self,
        req: &ChatCompletionRequest,
        on_event: F,
        is_cancelled: C,
    ) -> Result<GenerationSummary>
    where
        F: FnMut(ParsedStreamEvent),
        C: Fn() -> bool,
    {
        self.generate_chat_with_hooks(req, |_| {}, on_event, is_cancelled)
    }

    /// Run a complete chat completion request with an additional `on_prefill_done` hook
    /// reporting exact cache read/creation counts immediately after prompt prefill
    /// (enables exact Anthropic SSE `message_start` usage telemetry!).
    pub fn generate_chat_with_hooks<P, F, C>(
        &self,
        req: &ChatCompletionRequest,
        on_prefill_done: P,
        on_event: F,
        is_cancelled: C,
    ) -> Result<GenerationSummary>
    where
        P: FnMut(PrefillReport),
        F: FnMut(ParsedStreamEvent),
        C: Fn() -> bool,
    {
        struct QueueGuard<'a>(&'a AtomicUsize);
        impl<'a> Drop for QueueGuard<'a> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let prev_queued = self.queued_requests.fetch_add(1, Ordering::AcqRel);
        let _queue_guard = QueueGuard(&self.queued_requests);
        if prev_queued >= MAX_QUEUED_REQUESTS {
            anyhow::bail!("server busy: {prev_queued} requests already queued (max {MAX_QUEUED_REQUESTS})");
        }

        let mut g = self.inner.lock();
        self.apply_pending_memory_pressure(&mut g);
        // Prune ghost requests immediately if the HTTP client disconnected while waiting on the GPU lock!
        if is_cancelled() {
            anyhow::bail!("client disconnected while queued");
        }
        let _req_span = crate::observability::SignpostSpan::begin("generate_chat");
        let req_started = Instant::now();
        let res = if g.qwen4_model.is_some() {
            self.generate_chat_qwen4(&mut g, req, on_prefill_done, on_event, is_cancelled)
        } else if g.glimmer_model.is_some() {
            self.generate_chat_glimmer(&mut g, req, on_prefill_done, on_event, is_cancelled)
        } else {
            // Fall through to Inkling-2-Mini path below by wrapping in a block
            return {
                drop(_req_span);
                let _inkling_span = crate::observability::SignpostSpan::begin("generate_chat_inkling2");
                let r = self.generate_chat_inkling2_body(&mut g, req, on_prefill_done, on_event, is_cancelled);
                if let Ok(ref s) = r {
                    crate::observability::RequestMetrics {
                        model_id: g.active_model_id.clone(),
                        prompt_tokens: s.prompt_tokens,
                        cached_prompt_tokens: s.cached_prompt_tokens,
                        completion_tokens: s.completion_tokens,
                        ttft_ms: g.last_ttft_ms as f64,
                        total_ms: req_started.elapsed().as_secs_f64() * 1000.0,
                        decode_tok_s: g.decode_tok_s as f64,
                        prefill_tok_s: g.prefill_tok_s as f64,
                        spec_accept_rate: g.dspark.stats().avg_accepted_tokens as f64,
                        achieved_bw_gbs: (INKLING2_ACTIVE_BYTES_PER_DECODE * g.decode_tok_s as f64) / 1e9,
                        finish_reason: s.finish_reason.clone(),
                    }
                    .emit_tracing_summary();
                }
                r
            };
        };
        if let Ok(ref s) = res {
            let active_bytes = if g.qwen4_model.is_some() {
                QWEN4_ACTIVE_BYTES_PER_DECODE
            } else {
                GLIMMER_ACTIVE_BYTES_PER_DECODE
            };
            crate::observability::RequestMetrics {
                model_id: g.active_model_id.clone(),
                prompt_tokens: s.prompt_tokens,
                cached_prompt_tokens: s.cached_prompt_tokens,
                completion_tokens: s.completion_tokens,
                ttft_ms: g.last_ttft_ms as f64,
                total_ms: req_started.elapsed().as_secs_f64() * 1000.0,
                decode_tok_s: g.decode_tok_s as f64,
                prefill_tok_s: g.prefill_tok_s as f64,
                spec_accept_rate: g.dspark.stats().avg_accepted_tokens as f64,
                achieved_bw_gbs: (active_bytes * g.decode_tok_s as f64) / 1e9,
                finish_reason: s.finish_reason.clone(),
            }
            .emit_tracing_summary();
        }
        res
    }

    fn generate_chat_inkling2_body<P, F, C>(
        &self,
        g: &mut RuntimeInner,
        req: &ChatCompletionRequest,
        mut on_prefill_done: P,
        mut on_event: F,
        is_cancelled: C,
    ) -> Result<GenerationSummary>
    where
        P: FnMut(PrefillReport),
        F: FnMut(ParsedStreamEvent),
        C: Fn() -> bool,
    {
        let default_effort = g.config.default_reasoning_effort;
        let prompt_str = render_inkling2_prompt(req, default_effort);

        let tokenizer = g
            .tokenizer
            .as_ref()
            .context("model not loaded — load thinkingmachines/Inkling-2-Mini first")?
            .clone();

        let encoding = tokenizer
            .encode(prompt_str.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode error: {e}"))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
        let prompt_len = prompt_ids.len();
        if prompt_len == 0 {
            anyhow::bail!("encoded prompt is empty");
        }
        let max_ctx_check = g
            .model
            .as_ref()
            .map(|m| m.kv_arena.max_full_tokens)
            .unwrap_or(g.config.max_context_tokens);
        if prompt_len + MIN_GENERATION_HEADROOM_TOKENS > max_ctx_check {
            anyhow::bail!(
                "context_length_exceeded: prompt has {prompt_len} tokens, maximum context window is {max_ctx_check} tokens"
            );
        }

        // --------------------------------------------------------------------
        // 3-Tier Exact Hybrid Prefix Cache Lookup (L1 Live -> L2 UMA -> L3 NVMe)
        // Guarantees 100% bit-exact Full KV + SWA Ring + Short-Conv restoration!
        // --------------------------------------------------------------------
        let (swa_window, kv_dim) = {
            let model = g.model.as_ref().context("Metal model not loaded")?;
            let tc = &model.files.config.text_config;
            (tc.sliding_window_size, tc.num_key_value_heads * tc.head_dim)
        };

        // Detect exact semantic System+Tools boundary (right before first `<|message_user|>`)
        let sys_boundary = g
            .tok_msg_user
            .and_then(|uid| prompt_ids.iter().position(|&t| t == uid))
            .filter(|&p| p >= 128 && p < prompt_len);

        // Compute L1 match: either exact append (`common_len == live_seq_tokens.len()`, 0ms copy!)
        // or deepest exact L1 `SwaConvCheckpoint` <= common_len!
        let common_len = g
            .live_seq_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_len.saturating_sub(1));

        let l1_exact_append = g.config.enable_radix_cache
            && !g.live_seq_tokens.is_empty()
            && common_len == g.live_seq_tokens.len();

        let l1_ckpt_idx = if g.config.enable_radix_cache && !l1_exact_append && common_len > 0 {
            g.live_swa_checkpoints
                .iter()
                .enumerate()
                .filter(|(_, c)| c.pos <= common_len)
                .max_by_key(|(_, c)| c.pos)
                .map(|(i, _)| i)
        } else {
            None
        };
        let l1_len = if l1_exact_append {
            common_len
        } else if let Some(idx) = l1_ckpt_idx {
            g.live_swa_checkpoints[idx].pos
        } else {
            0
        };

        // Check L2 Resident UMA Pool & L3 Persistent NVMe SSD index for a deeper match!
        let l2_match = if g.config.enable_radix_cache {
            g.cache.match_best_l2(&prompt_ids)
        } else {
            None
        };
        let l2_len = l2_match.as_ref().map(|s| s.tokens.len()).unwrap_or(0);
        let l3_avail_len = if g.config.enable_radix_cache {
            g.cache.best_l3_match_len(&prompt_ids)
        } else {
            0
        };

        // Select winning tier (deepest exact prefix match; tie-break L1 > L2 > L3)
        enum CachePlan {
            Miss,
            L1Append(usize),
            L1Rewind(usize),
            L2Restore(Arc<crate::model::FullPrefixSnapshot>),
            L3Restore,
        }
        let plan = if l1_len >= l2_len && l1_len >= l3_avail_len && l1_len > 0 {
            if l1_exact_append {
                CachePlan::L1Append(l1_len)
            } else if let Some(idx) = l1_ckpt_idx {
                CachePlan::L1Rewind(idx)
            } else {
                CachePlan::Miss
            }
        } else if l2_len >= l3_avail_len && l2_len > 0 {
            if let Some(m) = l2_match {
                CachePlan::L2Restore(m)
            } else {
                CachePlan::Miss
            }
        } else if l3_avail_len > 0 {
            CachePlan::L3Restore
        } else {
            CachePlan::Miss
        };

        // Before switching away from a valuable live session (1K..64K tok), preserve it in L2 UMA Pool!
        // Skip >64K snapshots so giant 4+ GiB entries never evict high-reuse System+Tools anchors or spike RAM.
        let switching_away = matches!(plan, CachePlan::Miss | CachePlan::L2Restore(_) | CachePlan::L3Restore)
            || matches!(plan, CachePlan::L1Rewind(i) if g.live_seq_tokens.len().saturating_sub(g.live_swa_checkpoints[i].pos) >= 1024);
        if g.config.enable_radix_cache
            && switching_away
            && g.live_seq_tokens.len() >= 1024
            && g.live_seq_tokens.len() <= MAX_L2_L3_SNAPSHOT_TOKENS
        {
            let live_snap = {
                let model = g.model.as_ref().context("Metal model not loaded")?;
                let mut s = model.kv_arena.capture_full_snapshot(&g.live_seq_tokens, swa_window, kv_dim);
                if g.dspark_synced {
                    s.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_snapshot());
                }
                Arc::new(s)
            };
            g.cache.insert_l2(live_snap, false);
        }

        // Execute chosen restore plan
        let t_restore = Instant::now();
        let (cached_tokens, hit_tier): (usize, u8) = match plan {
            CachePlan::L1Append(pos) => {
                if let Some(dm) = g.dspark_model.as_ref() {
                    g.dspark_synced = g.dspark_synced && dm.kv_len == pos;
                }
                (pos, 1)
            }
            CachePlan::L1Rewind(idx) => {
                let ckpt = g.live_swa_checkpoints[idx].clone();
                let model = g.model.as_mut().context("Metal model not loaded")?;
                model.kv_arena.restore_swa_conv(&ckpt, swa_window, kv_dim);
                if let Some(dm) = g.dspark_model.as_mut() {
                    if let Some(dkv) = &ckpt.dspark_kv {
                        dm.restore_snapshot(dkv);
                        g.dspark_synced = dm.kv_len == ckpt.pos;
                    } else {
                        g.dspark_synced = false;
                    }
                }
                let pos = ckpt.pos;
                g.live_seq_tokens.truncate(pos);
                g.live_swa_checkpoints.retain(|c| c.pos <= pos);
                (pos, 1)
            }
            CachePlan::L2Restore(snap) => {
                let ok = {
                    let model = g.model.as_mut().context("Metal model not loaded")?;
                    model.kv_arena.restore_full_snapshot(&snap, swa_window)
                };
                if ok {
                    let pos = snap.tokens.len();
                    if let Some(dm) = g.dspark_model.as_mut() {
                        if let Some(dkv) = &snap.dspark_kv {
                            dm.restore_snapshot(dkv);
                            g.dspark_synced = dm.kv_len == pos;
                        } else {
                            g.dspark_synced = false;
                        }
                    }
                    g.live_seq_tokens = snap.tokens.clone();
                    g.live_swa_checkpoints.clear();
                    let ckpt = {
                        let model = g.model.as_ref().context("Metal model not loaded")?;
                        let mut c = model.kv_arena.capture_swa_conv(swa_window, kv_dim);
                        if g.dspark_synced {
                            c.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_swa_only_snapshot());
                        }
                        c
                    };
                    g.live_swa_checkpoints.push(ckpt);
                    (pos, 2)
                } else {
                    let model = g.model.as_mut().context("Metal model not loaded")?;
                    model.kv_arena.reset_and_zeroize();
                    if let Some(dm) = g.dspark_model.as_mut() {
                        dm.reset();
                        g.dspark_synced = true;
                    }
                    g.live_seq_tokens.clear();
                    g.live_swa_checkpoints.clear();
                    (0, 0)
                }
            }
            CachePlan::L3Restore => {
                if let Some(snap) = g.cache.load_best_l3(&prompt_ids) {
                    let ok = {
                        let model = g.model.as_mut().context("Metal model not loaded")?;
                        model.kv_arena.restore_full_snapshot(&snap, swa_window)
                    };
                    if ok {
                        let pos = snap.tokens.len();
                        if let Some(dm) = g.dspark_model.as_mut() {
                            if let Some(dkv) = &snap.dspark_kv {
                                dm.restore_snapshot(dkv);
                                g.dspark_synced = dm.kv_len == pos;
                            } else {
                                g.dspark_synced = false;
                            }
                        }
                        g.live_seq_tokens = snap.tokens.clone();
                        g.live_swa_checkpoints.clear();
                        let ckpt = {
                            let model = g.model.as_ref().context("Metal model not loaded")?;
                            let mut c = model.kv_arena.capture_swa_conv(swa_window, kv_dim);
                            if g.dspark_synced {
                                c.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_swa_only_snapshot());
                            }
                            c
                        };
                        g.live_swa_checkpoints.push(ckpt);
                        (pos, 3)
                    } else {
                        let model = g.model.as_mut().context("Metal model not loaded")?;
                        model.kv_arena.reset_and_zeroize();
                        if let Some(dm) = g.dspark_model.as_mut() {
                            dm.reset();
                            g.dspark_synced = true;
                        }
                        g.live_seq_tokens.clear();
                        g.live_swa_checkpoints.clear();
                        (0, 0)
                    }
                } else {
                    let model = g.model.as_mut().context("Metal model not loaded")?;
                    model.kv_arena.reset_and_zeroize();
                    if let Some(dm) = g.dspark_model.as_mut() {
                        dm.reset();
                        g.dspark_synced = true;
                    }
                    g.live_seq_tokens.clear();
                    g.live_swa_checkpoints.clear();
                    (0, 0)
                }
            }
            CachePlan::Miss => {
                let model = g.model.as_mut().context("Metal model not loaded")?;
                model.kv_arena.reset_and_zeroize();
                if let Some(dm) = g.dspark_model.as_mut() {
                    dm.reset();
                    g.dspark_synced = true;
                }
                g.live_seq_tokens.clear();
                g.live_swa_checkpoints.clear();
                (0, 0)
            }
        };
        let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
        g.cache.record_lookup(hit_tier, cached_tokens);

        let kv_label = match g.config.kv_precision {
            KvPrecision::Fp16 => "FP16",
            KvPrecision::Q8_0 => "Q8_0",
        };
        let ready_status = format!(
            "Inkling 2 Mini resident in UMA (DSpark: {}, KV: {kv_label}, MaxCtx: {}K)",
            if g.dspark.loaded { "loaded" } else { "missing" },
            g.config.max_context_tokens / 1024
        );

        g.state = EngineState::Generating;
        g.active_requests += 1;
        tracing::info!(
            prompt_tokens = prompt_len,
            cached_tokens = cached_tokens,
            uncached_tokens = prompt_len.saturating_sub(cached_tokens),
            cache_tier = hit_tier,
            restore_ms = format_args!("{:.2}", restore_ms),
            "Starting generation"
        );
        g.status_message = format!(
            "Prefilling 0 / {} tokens (L{} hit: {} tok in {:.1}ms)...",
            prompt_len.saturating_sub(cached_tokens),
            hit_tier,
            cached_tokens,
            restore_ms
        );
        self.publish_telemetry(&g);

        let result: Result<GenerationSummary> = (|| {
            let t_start = Instant::now();

            // Semantic boundary-aligned chunked prefill!
            // Stops EXACTLY on `sys_boundary` (System+Tools end) so we pin a 100% exact L1/L2/L3 snapshot!
            let (chunk_sz, vocab_sz, max_full_tokens) = {
                let model = g.model.as_ref().context("Metal model not loaded")?;
                (
                    model.scratch.max_batch.min(2048),
                    model.files.config.text_config.unpadded_vocab_size,
                    model.kv_arena.max_full_tokens,
                )
            };

            let uncached_total = prompt_len.saturating_sub(cached_tokens);
            let mut last_logits = Vec::with_capacity(vocab_sz);
            let mut prefilled_so_far = 0usize;
            let mut cur_pos = cached_tokens;

            while cur_pos < prompt_len {
                if is_cancelled() {
                    anyhow::bail!("client disconnected during prefill");
                }
                // Context-adaptive prefill chunk keeps EVERY single Metal command buffer <= ~2.2s
                // even at 256K context (prevents macOS GPU Watchdog timeouts, keeps GPUI smooth,
                // and allows <2s Ctrl+C abort!).
                let adaptive_chunk = if cur_pos >= 131_072 {
                    chunk_sz.min(256)
                } else if cur_pos >= 65_536 {
                    chunk_sz.min(512)
                } else if cur_pos >= 32_768 {
                    chunk_sz.min(1024)
                } else {
                    chunk_sz
                };
                let mut next_end = (cur_pos + adaptive_chunk).min(prompt_len);
                // Align chunk end to exact System+Tools boundary if inside this chunk!
                if let Some(sb) = sys_boundary {
                    if sb > cur_pos && sb < next_end {
                        next_end = sb;
                    }
                }
                let chunk = &prompt_ids[cur_pos..next_end];
                let is_last_chunk = next_end == prompt_len;
                let mode = if is_last_chunk {
                    LogitsMode::LastTokenOnly
                } else {
                    LogitsMode::None
                };

                let chunk_start = cur_pos;
                {
                    let inner = &mut *g;
                    let model = inner.model.as_mut().context("Metal model not loaded")?;
                    let logits = model.forward(chunk, mode)?;
                    if is_last_chunk {
                        last_logits.clear();
                        last_logits.extend_from_slice(&logits[..vocab_sz]);
                    }
                    if inner.dspark_synced {
                        if let Some(dm) = inner.dspark_model.as_mut() {
                            dm.ingest_context_taps(model, chunk_start, chunk.len(), is_last_chunk);
                        }
                    }
                }
                g.live_seq_tokens.extend_from_slice(chunk);
                cur_pos = next_end;

                // Capture exact SWA+Conv checkpoint (+ pinned L2/L3 snapshot!) at System+Tools boundary
                let hit_sys_boundary = sys_boundary == Some(cur_pos);
                let hit_periodic_ckpt = cur_pos == prompt_len
                    || (g.tok_end_message.is_some()
                        && chunk.last() == g.tok_end_message.as_ref()
                        && cur_pos >= 1024);

                if g.config.enable_radix_cache && (hit_sys_boundary || hit_periodic_ckpt) {
                    let ckpt = {
                        let model = g.model.as_ref().context("Metal model not loaded")?;
                        let mut c = model.kv_arena.capture_swa_conv(swa_window, kv_dim);
                        if g.dspark_synced {
                            c.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_swa_only_snapshot());
                        }
                        c
                    };
                    g.live_swa_checkpoints.retain(|c| c.pos != ckpt.pos);
                    g.live_swa_checkpoints.push(ckpt);
                    // Keep up to MAX_L1_SWA_CHECKPOINTS (~656 MiB max), always preserving sys_boundary!
                    while g.live_swa_checkpoints.len() > MAX_L1_SWA_CHECKPOINTS {
                        let drop_idx = if sys_boundary == Some(g.live_swa_checkpoints[0].pos) {
                            1
                        } else {
                            0
                        };
                        let mut old = g.live_swa_checkpoints.remove(drop_idx);
                        old.zeroize();
                    }
                }

                if g.config.enable_radix_cache && hit_sys_boundary && cur_pos >= 1024 {
                    let sys_snap = {
                        let model = g.model.as_ref().context("Metal model not loaded")?;
                        let mut s = model.kv_arena.capture_full_snapshot(&g.live_seq_tokens, swa_window, kv_dim);
                        if g.dspark_synced {
                            s.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_snapshot());
                        }
                        Arc::new(s)
                    };
                    g.cache.insert_l2(Arc::clone(&sys_snap), true);
                    g.cache.persist_l3_async(sys_snap);
                }

                prefilled_so_far += chunk.len();
                let elapsed = t_start.elapsed().as_secs_f32();
                if elapsed > 0.0 {
                    g.prefill_tok_s = prefilled_so_far as f32 / elapsed;
                }
                g.status_message = format!(
                    "Prefilling {prefilled_so_far} / {uncached_total} tokens ({:.0} tok/s)...",
                    g.prefill_tok_s
                );
                self.publish_telemetry(&g);
            }

            let ttft = t_start.elapsed();
            g.last_ttft_ms = (ttft.as_secs_f64() * 1000.0 + restore_ms) as f32;
            if uncached_total > 0 && ttft.as_secs_f32() > 0.0 {
                g.prefill_tok_s = uncached_total as f32 / ttft.as_secs_f32();
            }

            // Persist full prompt snapshot to L2 (and L3 if newly prefilled >= 4096 tokens),
            // capped at MAX_L2_L3_SNAPSHOT_TOKENS (64K) to protect pinned System+Tools anchors and avoid multi-GiB RAM/SSD spikes.
            if g.config.enable_radix_cache
                && prompt_len >= 2048
                && prompt_len <= MAX_L2_L3_SNAPSHOT_TOKENS
                && uncached_total >= 1024
            {
                let snap = {
                    let model = g.model.as_ref().context("Metal model not loaded")?;
                    let mut s = model.kv_arena.capture_full_snapshot(&g.live_seq_tokens, swa_window, kv_dim);
                    if g.dspark_synced {
                        s.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_snapshot());
                    }
                    Arc::new(s)
                };
                g.cache.insert_l2(Arc::clone(&snap), false);
                if uncached_total >= 4096 {
                    g.cache.persist_l3_async(snap);
                }
            }

            let created_cache_tokens = if g.config.enable_radix_cache && prompt_len >= 1024 {
                uncached_total
            } else {
                0
            };
            on_prefill_done(PrefillReport {
                prompt_tokens: prompt_len,
                cached_prompt_tokens: cached_tokens,
                created_cache_tokens,
            });

            let max_new = req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(4096)
                .min(max_full_tokens.saturating_sub(prompt_len));
            let temp = req.temperature.unwrap_or(0.6);
            let mut rng = match req.seed {
                Some(s) => rand::rngs::StdRng::seed_from_u64(s),
                None => rand::rngs::StdRng::from_os_rng(),
            };

            let mut parser = InklingStreamParser::new();
            let mut completion_tokens = 0usize;
            let mut finish_reason = "length".to_string();
            let mut emitted_tool_call = false;
            let decode_start = Instant::now();
            let mut next_tok = sample_temperature_fast(&last_logits, temp, &mut rng);

            // Adaptive-K Official GPU DSpark Controller:
            //   - Starts at K=5 (probes coding/JSON/structured vs high-entropy prose).
            //   - High acceptance (acc >= 4 or ema >= 3.4) -> K=7 (max 65–95+ tok/s!).
            //   - Medium acceptance (ema >= 2.1)           -> K=5 (or K=4 if ema < 2.5).
            //   - Low acceptance (high-entropy prose, 2+ low steps) -> B=1 fast path (K=0 @ ~41 tok/s,
            //     ZERO slowdown!), probing K=4 every 16 tokens to snap back instantly on code/JSON!
            let mut dspark_k: usize = 5;
            let mut dspark_ema_acc: f32 = 2.5;
            let mut low_acc_streak: usize = 0;
            let mut b1_cooldown: usize = 0;
            let mut suffix_cooldown: usize = 0;

            'decode: while completion_tokens < max_new {
                if is_cancelled() {
                    finish_reason = "cancelled".to_string();
                    break;
                }

                // Emit the already-sampled token `next_tok`
                completion_tokens += 1;
                g.total_tokens_generated += 1;
                if next_tok == EOS_TOKEN_ID {
                    for ev in parser.finish() {
                        if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                            emitted_tool_call = true;
                        }
                        on_event(ev);
                    }
                    finish_reason = if emitted_tool_call { "tool_calls" } else { "stop" }.to_string();
                    break;
                }
                if let Ok(piece) = tokenizer.decode(&[next_tok], false) {
                    let mut saw_end = false;
                    for ev in parser.push_text(&piece) {
                        if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                            emitted_tool_call = true;
                        }
                        if matches!(ev, ParsedStreamEvent::EndSampling) {
                            saw_end = true;
                        }
                        on_event(ev);
                    }
                    if saw_end {
                        finish_reason = if emitted_tool_call { "tool_calls" } else { "stop" }.to_string();
                        break;
                    }
                }
                if completion_tokens >= max_new {
                    break;
                }

                let rem = max_new - completion_tokens;
                let use_neural_dspark = g.dspark.enabled
                    && g.dspark_synced
                    && g.dspark_model.is_some()
                    && b1_cooldown == 0
                    && rem >= 4
                    && g.live_seq_tokens.len() + 9 < max_full_tokens;

                if use_neural_dspark {
                    let k_use = dspark_k.min(rem).min(7);
                    let (outcome, eff_acc, pre_pos) = {
                        let inner = &mut *g;
                        let model = inner.model.as_mut().context("Metal model not loaded")?;
                        let dm = inner.dspark_model.as_mut().context("dspark_model not loaded")?;
                        let proposal = dm.propose_block(model, next_tok, k_use, temp, &mut rng);

                        let pre_pos = model.kv_arena.current_seq_len;
                        let swa_backup = model.backup_speculative_swa(k_use);
                        let mut verify_seq = Vec::with_capacity(k_use + 1);
                        verify_seq.push(next_tok);
                        verify_seq.extend_from_slice(&proposal.draft_tokens);

                        let all_logits = model.forward(&verify_seq, LogitsMode::All)?;
                        let target_slices: Vec<&[f32]> = (0..=k_use)
                            .map(|i| &all_logits[i * vocab_sz..(i + 1) * vocab_sz])
                            .collect();

                        // 100% lossless verification: exact greedy when T==0, exact norm(max(0, p-q)) when T>0!
                        let out = if temp <= 1e-6 {
                            verify_speculative_block(&proposal, &target_slices, 0.0, &mut rng)
                        } else {
                            let draft_slices: Vec<&[f32]> =
                                (0..k_use).map(|s| dm.draft_logits_for_step(s)).collect();
                            verify_speculative_block_exact(
                                &proposal,
                                &target_slices,
                                Some(&draft_slices),
                                temp,
                                &mut rng,
                            )
                        };

                        // If an accepted draft token is EOS, stop BEFORE committing EOS (or post-EOS tokens!)
                        // into `kv_arena` / `dspark` / `live_seq_tokens`, matching B=1 exact state!
                        let mut eff_acc = out.accepted_draft_count;
                        if let Some(eos_idx) = out.committed_tokens[..eff_acc]
                            .iter()
                            .position(|&t| t == EOS_TOKEN_ID)
                        {
                            eff_acc = eos_idx;
                        }
                        if eff_acc < k_use {
                            model.rollback_speculative(&swa_backup, pre_pos, eff_acc, k_use);
                        }
                        // Ingest anchor + committed accepted drafts into DSpark append-only context KV + fresh f_rnn!
                        dm.ingest_context_taps(model, pre_pos, eff_acc + 1, true);
                        (out, eff_acc, pre_pos)
                    };
                    let _ = pre_pos;

                    // Commit anchor + accepted pre-EOS draft tokens to live history
                    g.live_seq_tokens.push(next_tok);
                    for &dt in &outcome.committed_tokens[..eff_acc] {
                        g.live_seq_tokens.push(dt);
                    }
                    let acc = outcome.accepted_draft_count;
                    g.dspark.record_step(acc + 1);

                    // Long-context-aware Adaptive-K controller:
                    // At >= 64K ctx, B=8/B=1 narrows from 3.1x down to ~2.1x, so lower EMA thresholds keep DSpark accelerating!
                    let long_ctx = g.live_seq_tokens.len() >= 65_536;
                    let high_ema = if long_ctx { 2.5 } else { 3.4 };
                    let med_ema = if long_ctx { 1.4 } else { 2.1 };
                    dspark_ema_acc = 0.65 * dspark_ema_acc + 0.35 * (acc as f32);
                    if acc >= 4 || dspark_ema_acc >= high_ema {
                        dspark_k = 7;
                        low_acc_streak = 0;
                    } else if acc >= 2 || dspark_ema_acc >= med_ema {
                        dspark_k = if dspark_ema_acc >= (med_ema + 0.4) { 5 } else { 4 };
                        low_acc_streak = 0;
                    } else {
                        low_acc_streak += 1;
                        if low_acc_streak >= 2 || (dspark_k == 4 && acc < 2) {
                            // High-entropy prose detected -> drop cleanly to B=1 fast path (~41 tok/s),
                            // then probe K=4 after 16 tokens to immediately catch code/JSON blocks!
                            b1_cooldown = if low_acc_streak >= 3 { 24 } else { 16 };
                            dspark_k = 4;
                        } else {
                            dspark_k = 4;
                        }
                    }

                    // Stream accepted draft tokens immediately
                    for &dt in &outcome.committed_tokens[..acc] {
                        completion_tokens += 1;
                        g.total_tokens_generated += 1;
                        if dt == EOS_TOKEN_ID {
                            for ev in parser.finish() {
                                if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                                    emitted_tool_call = true;
                                }
                                on_event(ev);
                            }
                            finish_reason = if emitted_tool_call { "tool_calls" } else { "stop" }.to_string();
                            break 'decode;
                        }
                        if let Ok(piece) = tokenizer.decode(&[dt], false) {
                            let mut saw_end = false;
                            for ev in parser.push_text(&piece) {
                                if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                                    emitted_tool_call = true;
                                }
                                if matches!(ev, ParsedStreamEvent::EndSampling) {
                                    saw_end = true;
                                }
                                on_event(ev);
                            }
                            if saw_end {
                                finish_reason = if emitted_tool_call { "tool_calls" } else { "stop" }.to_string();
                                break 'decode;
                            }
                        }
                    }

                    next_tok = *outcome.committed_tokens.last().unwrap_or(&next_tok);
                } else {
                    // Fallback: suffix 4-gram speculation ONLY if neural DSpark is unavailable/unsynced;
                    // otherwise run pure B=1 fast path (~41 tok/s) while keeping DSpark context KV in lockstep!
                    let suffix_opt = if g.dspark.enabled
                        && (!g.dspark_synced || g.dspark_model.is_none())
                        && suffix_cooldown == 0
                        && rem >= 3
                        && g.live_seq_tokens.len() + 5 < max_full_tokens
                    {
                        propose_suffix_draft(&g.live_seq_tokens, next_tok, rem.min(3))
                    } else {
                        suffix_cooldown = suffix_cooldown.saturating_sub(1);
                        None
                    };

                    if let Some(proposal) = suffix_opt {
                        let k = proposal.draft_tokens.len();
                        let mut verify_seq = Vec::with_capacity(k + 1);
                        verify_seq.push(next_tok);
                        verify_seq.extend_from_slice(&proposal.draft_tokens);
                        let outcome = {
                            let model = g.model.as_mut().context("Metal model not loaded")?;
                            let pre_pos = model.kv_arena.current_seq_len;
                            let swa_backup = model.backup_speculative_swa(k);
                            let all_logits = model.forward(&verify_seq, LogitsMode::All)?;
                            let slices: Vec<&[f32]> = (0..=k)
                                .map(|i| &all_logits[i * vocab_sz..(i + 1) * vocab_sz])
                                .collect();
                            let out = verify_speculative_block(&proposal, &slices, temp, &mut rng);
                            model.rollback_speculative(&swa_backup, pre_pos, out.accepted_draft_count, k);
                            out
                        };
                        g.live_seq_tokens.push(next_tok);
                        for &dt in &outcome.committed_tokens[..outcome.accepted_draft_count] {
                            g.live_seq_tokens.push(dt);
                        }
                        g.dspark.record_step(outcome.accepted_draft_count + 1);
                        if outcome.accepted_draft_count < 2 {
                            suffix_cooldown = 4;
                        }
                        for &dt in &outcome.committed_tokens[..outcome.accepted_draft_count] {
                            completion_tokens += 1;
                            g.total_tokens_generated += 1;
                            if dt == EOS_TOKEN_ID {
                                for ev in parser.finish() {
                                    if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                                        emitted_tool_call = true;
                                    }
                                    on_event(ev);
                                }
                                finish_reason = if emitted_tool_call { "tool_calls" } else { "stop" }.to_string();
                                break 'decode;
                            }
                            if let Ok(piece) = tokenizer.decode(&[dt], false) {
                                let mut saw_end = false;
                                for ev in parser.push_text(&piece) {
                                    if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                                        emitted_tool_call = true;
                                    }
                                    if matches!(ev, ParsedStreamEvent::EndSampling) {
                                        saw_end = true;
                                    }
                                    on_event(ev);
                                }
                                if saw_end {
                                    finish_reason = if emitted_tool_call { "tool_calls" } else { "stop" }.to_string();
                                    break 'decode;
                                }
                            }
                        }
                        next_tok = *outcome.committed_tokens.last().unwrap_or(&next_tok);
                    } else {
                        let compute_frnn = b1_cooldown <= 1;
                        b1_cooldown = b1_cooldown.saturating_sub(1);
                        {
                            let inner = &mut *g;
                            let model = inner.model.as_mut().context("Metal model not loaded")?;
                            let pre_pos = model.kv_arena.current_seq_len;
                            let logits = model.forward(&[next_tok], LogitsMode::LastTokenOnly)?;
                            last_logits.clear();
                            last_logits.extend_from_slice(&logits[..vocab_sz]);
                            if inner.dspark_synced {
                                if let Some(dm) = inner.dspark_model.as_mut() {
                                    dm.ingest_context_taps(model, pre_pos, 1, compute_frnn);
                                }
                            }
                        }
                        g.live_seq_tokens.push(next_tok);
                        if g.dspark.enabled && g.dspark.loaded {
                            g.dspark.record_step(1);
                        }
                        next_tok = sample_temperature_fast(&last_logits, temp, &mut rng);
                    }
                }

                if completion_tokens % 2 == 0 {
                    let dec_secs = decode_start.elapsed().as_secs_f32();
                    if dec_secs > 0.0 {
                        g.decode_tok_s = completion_tokens as f32 / dec_secs;
                    }
                    g.status_message = format!(
                        "Generating ({completion_tokens} tok @ {:.1} tok/s)...",
                        g.decode_tok_s
                    );
                    self.publish_telemetry(&g);
                }
            }

            // Save end-of-turn exact SWA+Conv (+ DSpark SWA!) checkpoint so Pi Agent's next turn hits 100% of conversation history!
            if g.config.enable_radix_cache && !g.live_seq_tokens.is_empty() {
                if let Some(model) = g.model.as_ref() {
                    let mut ckpt = model.kv_arena.capture_swa_conv(swa_window, kv_dim);
                    if g.dspark_synced {
                        ckpt.dspark_kv = g.dspark_model.as_ref().map(|d| d.capture_swa_only_snapshot());
                    }
                    g.live_swa_checkpoints.retain(|c| c.pos != ckpt.pos);
                    g.live_swa_checkpoints.push(ckpt);
                    while g.live_swa_checkpoints.len() > MAX_L1_SWA_CHECKPOINTS {
                        let drop_idx = if sys_boundary == Some(g.live_swa_checkpoints[0].pos) {
                            1
                        } else {
                            0
                        };
                        let mut old = g.live_swa_checkpoints.remove(drop_idx);
                        old.zeroize();
                    }
                }
            }

            let dec_secs = decode_start.elapsed().as_secs_f32();
            if completion_tokens > 0 && dec_secs > 0.0 {
                g.decode_tok_s = completion_tokens as f32 / dec_secs;
            }

            Ok(GenerationSummary {
                prompt_tokens: prompt_len,
                cached_prompt_tokens: cached_tokens,
                created_cache_tokens,
                completion_tokens,
                finish_reason,
                matched_stop_sequence: None,
            })
        })();

        g.active_requests = g.active_requests.saturating_sub(1);
        if result.is_ok() {
            g.total_requests_served += 1;
        }
        g.state = EngineState::Ready;
        g.status_message = ready_status;
        self.publish_telemetry(&g);

        result
    }

    fn generate_chat_qwen4<P, F, C>(
        &self,
        g: &mut RuntimeInner,
        req: &ChatCompletionRequest,
        mut on_prefill_done: P,
        mut on_event: F,
        is_cancelled: C,
    ) -> Result<GenerationSummary>
    where
        P: FnMut(PrefillReport),
        F: FnMut(ParsedStreamEvent),
        C: Fn() -> bool,
    {
        let default_effort = g.config.default_reasoning_effort;
        let (prompt_str, thinking_prefilled) = render_qwen4_prompt(req, default_effort);
        let tokenizer = g
            .tokenizer
            .as_ref()
            .context("Qwen4 tokenizer not loaded")?
            .clone();

        let encoding = tokenizer
            .encode(prompt_str.as_str(), false)
            .map_err(|e| anyhow::anyhow!("Qwen4 tokenizer encode error: {e}"))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
        let prompt_len = prompt_ids.len();
        if prompt_len == 0 {
            anyhow::bail!("encoded Qwen4 prompt is empty");
        }

        let (max_ctx, vocab_sz, stop_ids, compress_ratio, gpu_gib, ple_gib) = {
            let m = g.qwen4_model.as_ref().context("Qwen4 Metal model not loaded")?;
            (
                m.state_arena.max_context_tokens,
                m.files.config.text_config.vocab_size,
                m.files.config.stop_token_ids.clone(),
                m.files.config.text_config.indexer_compress_ratio,
                m.files.gpu_weights_mib() as f32 / 1024.0,
                m.files.ple_mmap_mib() as f32 / 1024.0,
            )
        };
        if prompt_len + MIN_GENERATION_HEADROOM_TOKENS > max_ctx {
            anyhow::bail!(
                "context_length_exceeded: prompt has {prompt_len} tokens, maximum context window is {max_ctx} tokens"
            );
        }

        // Detect semantic System+Tools anchor boundary right before first `<|im_start|>user`
        let tok_im_start = tokenizer.token_to_id("<|im_start|>");
        let tok_user = tokenizer.token_to_id("user");
        let sys_boundary = match (tok_im_start, tok_user) {
            (Some(ims), Some(usr)) => prompt_ids
                .windows(2)
                .position(|w| w[0] == ims && w[1] == usr)
                .filter(|&p| p >= 128 && p < prompt_len),
            _ => None,
        };

        // --------------------------------------------------------------------
        // 3-Tier Exact Qwen4 Prefix Cache Lookup (L1 Live -> L2 UMA -> L3 NVMe)
        // --------------------------------------------------------------------
        let common_len = g
            .live_seq_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_len.saturating_sub(1));

        let l1_exact_append = g.config.enable_radix_cache
            && !g.live_seq_tokens.is_empty()
            && common_len == g.live_seq_tokens.len();

        let l1_ckpt_idx = if g.config.enable_radix_cache && !l1_exact_append && common_len > 0 {
            g.qwen4_checkpoints
                .iter()
                .enumerate()
                .filter(|(_, c)| c.seq_pos <= common_len)
                .max_by_key(|(_, c)| c.seq_pos)
                .map(|(i, _)| i)
        } else {
            None
        };
        let l1_len = if l1_exact_append {
            common_len
        } else if let Some(idx) = l1_ckpt_idx {
            g.qwen4_checkpoints[idx].seq_pos
        } else {
            0
        };

        let l2_match = if g.config.enable_radix_cache {
            g.qwen4_cache.match_best_l2(&prompt_ids)
        } else {
            None
        };
        let l2_len = l2_match.as_ref().map(|s| s.tokens.len()).unwrap_or(0);
        let l3_avail_len = if g.config.enable_radix_cache {
            g.qwen4_cache.best_l3_match_len(&prompt_ids)
        } else {
            0
        };

        enum Q4CachePlan {
            Miss,
            L1Append(usize),
            L1Rewind(usize),
            L2Restore(Arc<Qwen4FullPrefixSnapshot>),
            L3Restore,
        }
        let plan = if l1_len >= l2_len && l1_len >= l3_avail_len && l1_len > 0 {
            if l1_exact_append {
                Q4CachePlan::L1Append(l1_len)
            } else if let Some(idx) = l1_ckpt_idx {
                Q4CachePlan::L1Rewind(idx)
            } else {
                Q4CachePlan::Miss
            }
        } else if l2_len >= l3_avail_len && l2_len > 0 {
            if let Some(m) = l2_match {
                Q4CachePlan::L2Restore(m)
            } else {
                Q4CachePlan::Miss
            }
        } else if l3_avail_len > 0 {
            Q4CachePlan::L3Restore
        } else {
            Q4CachePlan::Miss
        };

        // Before switching away from a valuable live session (1K..64K tok), preserve it in L2 UMA Pool!
        let switching_away = matches!(
            plan,
            Q4CachePlan::Miss | Q4CachePlan::L2Restore(_) | Q4CachePlan::L3Restore
        ) || matches!(
            plan,
            Q4CachePlan::L1Rewind(i) if g.live_seq_tokens.len().saturating_sub(g.qwen4_checkpoints[i].seq_pos) >= 1024
        );
        if g.config.enable_radix_cache
            && switching_away
            && g.live_seq_tokens.len() >= 1024
            && g.live_seq_tokens.len() <= MAX_L2_L3_SNAPSHOT_TOKENS
        {
            if let Some(m) = g.qwen4_model.as_ref() {
                let snap = Arc::new(
                    m.state_arena
                        .capture_full_snapshot(&g.live_seq_tokens, compress_ratio),
                );
                g.qwen4_cache.insert_l2(snap, false);
            }
        }

        let t_restore = Instant::now();
        let (cached_tokens, hit_tier): (usize, u8) = match plan {
            Q4CachePlan::L1Append(pos) => (pos, 1),
            Q4CachePlan::L1Rewind(idx) => {
                let ckpt = g.qwen4_checkpoints[idx].clone();
                let pos = ckpt.seq_pos;
                let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                m.state_arena.restore_checkpoint(&ckpt);
                m.mtp_invalidate();
                g.live_seq_tokens.truncate(pos);
                g.qwen4_checkpoints.retain(|c| c.seq_pos <= pos);
                (pos, 1)
            }
            Q4CachePlan::L2Restore(snap) => {
                let ok = {
                    let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                    m.mtp_invalidate();
                    m.state_arena.restore_full_snapshot(&snap)
                };
                if ok {
                    let pos = snap.tokens.len();
                    g.live_seq_tokens = snap.tokens.clone();
                    g.qwen4_checkpoints.clear();
                    if let Some(m) = g.qwen4_model.as_ref() {
                        g.qwen4_checkpoints.push(m.state_arena.capture_checkpoint());
                    }
                    (pos, 2)
                } else {
                    let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                    m.state_arena.reset();
                    m.mtp_invalidate();
                    g.live_seq_tokens.clear();
                    g.qwen4_checkpoints.clear();
                    (0, 0)
                }
            }
            Q4CachePlan::L3Restore => {
                if let Some(snap) = g.qwen4_cache.load_best_l3(&prompt_ids) {
                    let ok = {
                        let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                        m.mtp_invalidate();
                        m.state_arena.restore_full_snapshot(&snap)
                    };
                    if ok {
                        let pos = snap.tokens.len();
                        g.live_seq_tokens = snap.tokens.clone();
                        g.qwen4_checkpoints.clear();
                        if let Some(m) = g.qwen4_model.as_ref() {
                            g.qwen4_checkpoints.push(m.state_arena.capture_checkpoint());
                        }
                        (pos, 3)
                    } else {
                        let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                        m.state_arena.reset();
                        g.live_seq_tokens.clear();
                        g.qwen4_checkpoints.clear();
                        (0, 0)
                    }
                } else {
                    let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                    m.state_arena.reset();
                    m.mtp_invalidate();
                    g.live_seq_tokens.clear();
                    g.qwen4_checkpoints.clear();
                    (0, 0)
                }
            }
            Q4CachePlan::Miss => {
                let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                m.state_arena.reset();
                m.mtp_invalidate();
                g.live_seq_tokens.clear();
                g.qwen4_checkpoints.clear();
                (0, 0)
            }
        };
        let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
        g.cache.record_lookup(hit_tier, cached_tokens);

        let mtp_loaded = g.qwen4_model.as_ref().map(|m| m.has_mtp()).unwrap_or(false);
        let ready_status = format!(
            "Qwen4 35B-A3B ready (GPU: {gpu_gib:.1} GiB, MMap PLE: {ple_gib:.1} GiB, QSA+DeltaNet{}, MaxCtx: {}K)",
            if mtp_loaded { "+MTP" } else { "" },
            max_ctx / 1024
        );
        g.state = EngineState::Generating;
        g.active_requests += 1;
        let uncached_total = prompt_len.saturating_sub(cached_tokens);
        tracing::info!(
            model = "qwen4-35b-a3b",
            prompt_tokens = prompt_len,
            cached_tokens,
            hit_tier,
            uncached_tokens = uncached_total,
            restore_ms = format_args!("{:.2}", restore_ms),
            "Starting Qwen4 generation"
        );
        g.status_message = format!(
            "Qwen4 prefilling 0 / {uncached_total} tokens (L{hit_tier} hit: {cached_tokens} tok)..."
        );
        self.publish_telemetry(g);

        let result: Result<GenerationSummary> = (|| {
            let t_start = Instant::now();
            let mut last_logits = Vec::with_capacity(vocab_sz);
            let mut cur_pos = cached_tokens;
            let mut prefilled_so_far = 0usize;
            let mut sys_anchor_saved = sys_boundary.map(|b| cached_tokens >= b).unwrap_or(true);

            while cur_pos < prompt_len {
                if is_cancelled() {
                    anyhow::bail!("client disconnected during Qwen4 prefill");
                }
                let mut next_end = (cur_pos + Qwen4MetalModel::max_prefill_chunk()).min(prompt_len);
                if !sys_anchor_saved {
                    if let Some(sb) = sys_boundary {
                        if cur_pos < sb && next_end > sb {
                            next_end = sb;
                        }
                    }
                }
                let chunk = &prompt_ids[cur_pos..next_end];
                let is_last = next_end == prompt_len;
                let mode = if is_last {
                    LogitsMode::LastTokenOnly
                } else {
                    LogitsMode::None
                };
                {
                    let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                    let logits = m.forward(chunk, mode)?;
                    if is_last {
                        last_logits = logits;
                    }
                }
                g.live_seq_tokens.extend_from_slice(chunk);
                cur_pos = next_end;
                prefilled_so_far += chunk.len();

                // Capture & persist System+Tools anchor (L1 + L2 pinned + L3 NVMe!) at exact boundary!
                if !sys_anchor_saved && sys_boundary == Some(cur_pos) {
                    sys_anchor_saved = true;
                    if g.config.enable_radix_cache && cur_pos <= MAX_L2_L3_SNAPSHOT_TOKENS {
                        if let Some(m) = g.qwen4_model.as_ref() {
                            let ckpt = m.state_arena.capture_checkpoint();
                            g.qwen4_checkpoints.retain(|c| c.seq_pos != ckpt.seq_pos);
                            g.qwen4_checkpoints.push(ckpt);
                            if cur_pos >= 1024 {
                                let snap = Arc::new(
                                    m.state_arena
                                        .capture_full_snapshot(&g.live_seq_tokens, compress_ratio),
                                );
                                g.qwen4_cache.insert_l2(snap.clone(), true);
                                g.qwen4_cache.persist_l3_async(snap);
                            }
                        }
                    }
                }

                let elapsed = t_start.elapsed().as_secs_f32();
                if elapsed > 0.0 {
                    g.prefill_tok_s = prefilled_so_far as f32 / elapsed;
                }
                g.status_message = format!(
                    "Qwen4 prefilling {prefilled_so_far} / {uncached_total} tokens ({:.0} tok/s)...",
                    g.prefill_tok_s
                );
                self.publish_telemetry(g);
            }

            // Capture end-of-prompt L1 checkpoint (+ L2/L3 snapshot for long prompts >= 2048 tok!)
            if g.config.enable_radix_cache && !g.live_seq_tokens.is_empty() {
                if let Some(m) = g.qwen4_model.as_ref() {
                    let ckpt = m.state_arena.capture_checkpoint();
                    g.qwen4_checkpoints.retain(|c| c.seq_pos != ckpt.seq_pos);
                    g.qwen4_checkpoints.push(ckpt);
                    while g.qwen4_checkpoints.len() > MAX_QWEN4_L1_CHECKPOINTS {
                        let drop_idx = if sys_boundary == Some(g.qwen4_checkpoints[0].seq_pos) {
                            1
                        } else {
                            0
                        };
                        g.qwen4_checkpoints.remove(drop_idx);
                    }
                    if prompt_len >= 2048
                        && uncached_total >= 512
                        && prompt_len <= MAX_L2_L3_SNAPSHOT_TOKENS
                    {
                        let snap = Arc::new(
                            m.state_arena
                                .capture_full_snapshot(&g.live_seq_tokens, compress_ratio),
                        );
                        g.qwen4_cache.insert_l2(snap.clone(), false);
                        if uncached_total >= 1024 {
                            g.qwen4_cache.persist_l3_async(snap);
                        }
                    }
                }
            }

            let created_cache_tokens = if g.config.enable_radix_cache && prompt_len >= 1024 {
                uncached_total
            } else {
                0
            };
            on_prefill_done(PrefillReport {
                prompt_tokens: prompt_len,
                cached_prompt_tokens: cached_tokens,
                created_cache_tokens,
            });

            let ttft = t_start.elapsed();
            g.last_ttft_ms = (ttft.as_secs_f64() * 1000.0 + restore_ms) as f32;
            if uncached_total > 0 && ttft.as_secs_f32() > 0.0 {
                g.prefill_tok_s = uncached_total as f32 / ttft.as_secs_f32();
            }

            let max_new = req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(4096)
                .min(max_ctx.saturating_sub(prompt_len));
            let temp = req.temperature.unwrap_or(0.6);
            let mut rng = match req.seed {
                Some(s) => rand::rngs::StdRng::seed_from_u64(s),
                None => rand::rngs::StdRng::from_os_rng(),
            };

            let stop_seqs: Vec<String> = match &req.stop {
                Some(StopCondition::Single(s)) if !s.is_empty() => vec![s.clone()],
                Some(StopCondition::Multiple(v)) => {
                    v.iter().filter(|s| !s.is_empty()).cloned().collect()
                }
                _ => Vec::new(),
            };
            let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
            let mut stop_holdback = String::new();
            let mut matched_stop_sequence: Option<String> = None;

            let mut parser = Qwen4StreamParser::new_with_tools(
                thinking_prefilled,
                req.tools.as_deref(),
            );
            let mut completion_tokens = 0usize;
            let mut finish_reason = "length".to_string();
            let mut emitted_tool_call = false;
            let decode_start = Instant::now();
            let mut next_tok = sample_temperature_fast(&last_logits, temp, &mut rng);

            // Lossless Hybrid Speculative Decoding:
            //   Tier 1: Zero-VRAM Adaptive Suffix N-gram (K <= 7, 0.02ms -> 96-135+ tok/s on code edits)
            //   Tier 2: Official Qwen4 1207 Neural MTP (K=1..2 adaptive -> +8-15% on prose & brand-new code!)
            let spec_enabled = g.config.enable_dspark;
            let mut spec_consecutive_misses = 0usize;
            let mut spec_cooldown = 0usize;
            let mut mtp_ema_d1 = 0.85f32;
            let mut mtp_ema_d2 = 0.55f32;
            let mut mtp_cooldown = 0usize;
            let mut last_telemetry_tok = 0usize;

            // Emit a single committed token through stop_ids / Qwen4StreamParser / stop_seqs.
            // Returns `true` if generation must terminate immediately (and sets `finish_reason`).
            let mut emit_committed_token = |tok: u32,
                                            completion_tokens: &mut usize,
                                            total_generated: &mut u64,
                                            finish_reason: &mut String,
                                            emitted_tool_call: &mut bool,
                                            matched_stop_sequence: &mut Option<String>|
             -> bool {
                *completion_tokens += 1;
                *total_generated += 1;

                if stop_ids.contains(&tok) {
                    if !stop_holdback.is_empty() {
                        on_event(ParsedStreamEvent::ContentDelta(std::mem::take(
                            &mut stop_holdback,
                        )));
                    }
                    for ev in parser.finish() {
                        if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                            *emitted_tool_call = true;
                        }
                        on_event(ev);
                    }
                    *finish_reason = if *emitted_tool_call || parser.saw_tool_call {
                        "tool_calls"
                    } else {
                        "stop"
                    }
                    .to_string();
                    return true;
                }

                if let Ok(piece) = tokenizer.decode(&[tok], false) {
                    let mut saw_end = false;
                    let mut hit_stop_seq = false;
                    for ev in parser.push_text(&piece) {
                        match ev {
                            ParsedStreamEvent::ContentDelta(txt) if !stop_seqs.is_empty() => {
                                stop_holdback.push_str(&txt);
                                let mut best_match: Option<(usize, &str)> = None;
                                for seq in &stop_seqs {
                                    if let Some(pos) = stop_holdback.find(seq.as_str()) {
                                        if best_match.map(|(bp, _)| pos < bp).unwrap_or(true) {
                                            best_match = Some((pos, seq.as_str()));
                                        }
                                    }
                                }
                                if let Some((pos, seq)) = best_match {
                                    let before = stop_holdback[..pos].to_string();
                                    if !before.is_empty() {
                                        on_event(ParsedStreamEvent::ContentDelta(before));
                                    }
                                    stop_holdback.clear();
                                    *matched_stop_sequence = Some(seq.to_string());
                                    hit_stop_seq = true;
                                    break;
                                }
                                let keep = max_stop_len.saturating_sub(1);
                                if stop_holdback.len() > keep {
                                    let mut split_at = stop_holdback.len() - keep;
                                    while split_at > 0 && !stop_holdback.is_char_boundary(split_at)
                                    {
                                        split_at -= 1;
                                    }
                                    if split_at > 0 {
                                        let flush: String =
                                            stop_holdback.drain(..split_at).collect();
                                        on_event(ParsedStreamEvent::ContentDelta(flush));
                                    }
                                }
                            }
                            other => {
                                if !stop_holdback.is_empty()
                                    && matches!(
                                        other,
                                        ParsedStreamEvent::ToolCall { .. }
                                            | ParsedStreamEvent::EndSampling
                                    )
                                {
                                    on_event(ParsedStreamEvent::ContentDelta(std::mem::take(
                                        &mut stop_holdback,
                                    )));
                                }
                                if matches!(other, ParsedStreamEvent::ToolCall { .. }) {
                                    *emitted_tool_call = true;
                                }
                                if matches!(other, ParsedStreamEvent::EndSampling) {
                                    saw_end = true;
                                }
                                on_event(other);
                            }
                        }
                    }
                    if hit_stop_seq {
                        *finish_reason = "stop_sequence".to_string();
                        return true;
                    }
                    if saw_end {
                        *finish_reason = if *emitted_tool_call || parser.saw_tool_call {
                            "tool_calls"
                        } else {
                            "stop"
                        }
                        .to_string();
                        return true;
                    }
                }

                if *completion_tokens >= max_new {
                    if !stop_holdback.is_empty() {
                        on_event(ParsedStreamEvent::ContentDelta(std::mem::take(
                            &mut stop_holdback,
                        )));
                    }
                    for ev in parser.finish() {
                        if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                            *emitted_tool_call = true;
                        }
                        on_event(ev);
                    }
                    if *emitted_tool_call || parser.saw_tool_call {
                        *finish_reason = "tool_calls".to_string();
                    }
                    return true;
                }
                false
            };

            while completion_tokens < max_new {
                if is_cancelled() {
                    finish_reason = "cancelled".to_string();
                    break;
                }

                if emit_committed_token(
                    next_tok,
                    &mut completion_tokens,
                    &mut g.total_tokens_generated,
                    &mut finish_reason,
                    &mut emitted_tool_call,
                    &mut matched_stop_sequence,
                ) {
                    break;
                }

                let remaining_budget = max_new.saturating_sub(completion_tokens);
                let ctx_headroom = max_ctx.saturating_sub(g.live_seq_tokens.len());

                // Tier 1: Zero-VRAM Suffix N-gram Drafter (highest priority on repeated code/JSON/context)
                let suffix_prop = if spec_enabled
                    && spec_cooldown == 0
                    && remaining_budget >= 3
                    && ctx_headroom >= 4
                {
                    let max_draft = (remaining_budget - 1)
                        .min(ctx_headroom - 1)
                        .min(MAX_SPEC_VERIFY - 1);
                    propose_suffix_draft_adaptive(&g.live_seq_tokens, next_tok, max_draft)
                } else {
                    None
                };

                // Tier 2: Official Qwen4 1207 Neural MTP Drafter (works on fresh prose & brand-new code!)
                let mut used_mtp = false;
                let mut mtp_draft_logits: Option<Vec<Vec<f32>>> = None;
                let spec_prop: Option<DraftProposal> = if suffix_prop.is_some() {
                    suffix_prop
                } else if spec_enabled
                    && mtp_cooldown == 0
                    && remaining_budget >= 2
                    && ctx_headroom >= 3
                    && g.qwen4_model.as_ref().map(|m| m.mtp_is_synced()).unwrap_or(false)
                {
                    let k_mtp = if mtp_ema_d1 >= 0.86 && mtp_ema_d2 >= 0.60 && remaining_budget >= 3 && ctx_headroom >= 4 {
                        2usize
                    } else {
                        1usize
                    };
                    let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                    if temp <= 1e-5 {
                        let drafts = m.mtp_sync_and_draft_argmax(next_tok, k_mtp)?;
                        if drafts.iter().all(|&(_, _, nan)| !nan) && !drafts.is_empty() {
                            used_mtp = true;
                            Some(DraftProposal {
                                draft_tokens: drafts.iter().map(|&(t, _, _)| t).collect(),
                                draft_probs: vec![1.0; drafts.len()],
                            })
                        } else {
                            None
                        }
                    } else {
                        let (toks, probs, d_logits) = m.mtp_sync_and_draft_sampled(next_tok, k_mtp, |l| {
                            sample_temperature_with_prob(l, temp, &mut rng)
                        })?;
                        if !toks.is_empty() {
                            used_mtp = true;
                            mtp_draft_logits = Some(d_logits);
                            Some(DraftProposal {
                                draft_tokens: toks,
                                draft_probs: probs,
                            })
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };

                if let Some(prop) = spec_prop {
                    let k_draft = prop.draft_tokens.len();
                    let mut block = Vec::with_capacity(1 + k_draft);
                    block.push(next_tok);
                    block.extend_from_slice(&prop.draft_tokens);

                    let (accepted, bonus_or_corr) = {
                        let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                        if temp <= 1e-5 {
                            let (guard, verified) = m.forward_verify_argmax_gpu(&block)?;
                            let mut acc = 0usize;
                            let mut next = verified[0].0;
                            for i in 0..k_draft {
                                let pred = verified[i].0;
                                if pred == prop.draft_tokens[i] {
                                    acc += 1;
                                    next = verified[i + 1].0;
                                } else {
                                    next = pred;
                                    break;
                                }
                            }
                            m.rollback_speculative(guard, &block[..1 + acc]);
                            (acc, next)
                        } else {
                            let (guard, out) = {
                                let (guard, flat) = m.forward_verify_logits_slice(&block)?;
                                let mut rows: Vec<&[f32]> = Vec::with_capacity(k_draft + 1);
                                for i in 0..=k_draft {
                                    rows.push(&flat[i * vocab_sz..(i + 1) * vocab_sz]);
                                }
                                let out = if let Some(ref d_vecs) = mtp_draft_logits {
                                    let d_slices: Vec<&[f32]> =
                                        d_vecs.iter().map(|v| v.as_slice()).collect();
                                    verify_speculative_block_exact(
                                        &prop,
                                        &rows,
                                        Some(&d_slices),
                                        temp,
                                        &mut rng,
                                    )
                                } else {
                                    verify_speculative_block(&prop, &rows, temp, &mut rng)
                                };
                                (guard, out)
                            };
                            let acc = out.accepted_draft_count;
                            let next = *out.committed_tokens.last().unwrap_or(&next_tok);
                            m.rollback_speculative(guard, &block[..1 + acc]);
                            (acc, next)
                        }
                    };

                    // `m.state_arena` now holds exactly `orig_pos + 1 + accepted` tokens!
                    g.live_seq_tokens.extend_from_slice(&block[..1 + accepted]);
                    g.dspark.record_step(1 + accepted);

                    if used_mtp {
                        let hit1 = if accepted >= 1 { 1.0f32 } else { 0.0f32 };
                        mtp_ema_d1 = mtp_ema_d1 * 0.80 + hit1 * 0.20;
                        if k_draft >= 2 {
                            let hit2 = if accepted >= 2 { 1.0f32 } else { 0.0f32 };
                            mtp_ema_d2 = mtp_ema_d2 * 0.80 + hit2 * 0.20;
                        }
                        if mtp_ema_d1 < 0.72 {
                            mtp_cooldown = 12;
                            mtp_ema_d1 = 0.78;
                        }
                    } else if accepted == 0 {
                        spec_consecutive_misses += 1;
                        if spec_consecutive_misses >= 2 {
                            spec_cooldown = 8;
                            spec_consecutive_misses = 0;
                        }
                    } else {
                        spec_consecutive_misses = 0;
                    }

                    // Emit accepted draft tokens through the exact same parser/stop pipeline!
                    let mut stopped_in_draft = false;
                    for &d_tok in &prop.draft_tokens[..accepted] {
                        if is_cancelled() {
                            finish_reason = "cancelled".to_string();
                            stopped_in_draft = true;
                            break;
                        }
                        if emit_committed_token(
                            d_tok,
                            &mut completion_tokens,
                            &mut g.total_tokens_generated,
                            &mut finish_reason,
                            &mut emitted_tool_call,
                            &mut matched_stop_sequence,
                        ) {
                            stopped_in_draft = true;
                            break;
                        }
                    }
                    if stopped_in_draft {
                        break;
                    }
                    next_tok = bonus_or_corr;
                } else {
                    if spec_cooldown > 0 {
                        spec_cooldown -= 1;
                    }
                    if mtp_cooldown > 0 {
                        mtp_cooldown -= 1;
                    }
                    let sampled = {
                        let m = g.qwen4_model.as_mut().context("Qwen4 model not loaded")?;
                        if temp <= 1e-5 {
                            let (nt, _, _) = m.forward_decode_argmax_gpu(next_tok)?;
                            nt
                        } else {
                            let logits_slice = m.forward_decode_logits_slice(next_tok)?;
                            sample_temperature_fast(logits_slice, temp, &mut rng)
                        }
                    };
                    g.live_seq_tokens.push(next_tok);
                    next_tok = sampled;
                }

                if completion_tokens.saturating_sub(last_telemetry_tok) >= 2 {
                    last_telemetry_tok = completion_tokens;
                    let dec_secs = decode_start.elapsed().as_secs_f32();
                    if dec_secs > 0.0 {
                        g.decode_tok_s = completion_tokens as f32 / dec_secs;
                    }
                    g.status_message = format!(
                        "Qwen4 generating ({completion_tokens} tok @ {:.1} tok/s)...",
                        g.decode_tok_s
                    );
                    self.publish_telemetry(g);
                }
            }

            // Capture end-of-turn checkpoint for instant Pi Agent next-turn reuse
            if g.config.enable_radix_cache && !g.live_seq_tokens.is_empty() {
                if let Some(m) = g.qwen4_model.as_ref() {
                    let ckpt = m.state_arena.capture_checkpoint();
                    g.qwen4_checkpoints.retain(|c| c.seq_pos != ckpt.seq_pos);
                    g.qwen4_checkpoints.push(ckpt);
                    while g.qwen4_checkpoints.len() > MAX_QWEN4_L1_CHECKPOINTS {
                        g.qwen4_checkpoints.remove(0);
                    }
                }
            }

            let dec_secs = decode_start.elapsed().as_secs_f32();
            if completion_tokens > 0 && dec_secs > 0.0 {
                g.decode_tok_s = completion_tokens as f32 / dec_secs;
            }

            Ok(GenerationSummary {
                prompt_tokens: prompt_len,
                cached_prompt_tokens: cached_tokens,
                created_cache_tokens,
                completion_tokens,
                finish_reason,
                matched_stop_sequence,
            })
        })();

        g.active_requests = g.active_requests.saturating_sub(1);
        if result.is_ok() {
            g.total_requests_served += 1;
        }
        g.state = EngineState::Ready;
        g.status_message = ready_status;
        self.publish_telemetry(g);

        result
    }

    fn generate_chat_glimmer<P, F, C>(
        &self,
        g: &mut RuntimeInner,
        req: &ChatCompletionRequest,
        mut on_prefill_done: P,
        mut on_event: F,
        is_cancelled: C,
    ) -> Result<GenerationSummary>
    where
        P: FnMut(PrefillReport),
        F: FnMut(ParsedStreamEvent),
        C: Fn() -> bool,
    {
        use crate::glimmer_model::GLIMMER_SWA_RING_CAP;
        use crate::speculator::sample_temperature_fast;

        let default_effort = g.config.default_reasoning_effort;
        let prompt_str = render_glimmer_prompt(req, default_effort);
        if prompt_str.contains("<unsupported_media>") {
            anyhow::bail!("multimodal inputs are not supported for Muse Glimmer 1.5 text mode");
        }
        let tokenizer = g
            .tokenizer
            .as_ref()
            .context("Glimmer tokenizer not loaded")?
            .clone();
        let encoding = tokenizer
            .encode(prompt_str.as_str(), false)
            .map_err(|e| anyhow::anyhow!("Glimmer tokenizer encode error: {e}"))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
        let prompt_len = prompt_ids.len();
        if prompt_len == 0 {
            anyhow::bail!("encoded Glimmer prompt is empty");
        }
        let (max_ctx, vocab_sz, stop_ids, sliding_window) = {
            let m = g.glimmer_model.as_ref().context("Glimmer model not loaded")?;
            (
                m.kv.max_context_tokens,
                m.files.config.text_config.vocab_size,
                m.files.config.stop_token_ids.clone(),
                m.files.config.text_config.sliding_window,
            )
        };
        if prompt_len + MIN_GENERATION_HEADROOM_TOKENS > max_ctx {
            anyhow::bail!(
                "context_length_exceeded: prompt has {prompt_len} tokens, maximum context window is {max_ctx} tokens"
            );
        }

        let max_new = req
            .max_completion_tokens
            .or(req.max_tokens)
            .unwrap_or(2048)
            .min(max_ctx.saturating_sub(prompt_len));
        let temperature = req.temperature.unwrap_or(0.6);

        // Exact L1 / L2 UMA / L3 NVMe tiered prefix cache lookup!
        let use_dflash = g.glimmer_dflash.is_ready();
        let lcp_raw = g
            .live_seq_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let lcp = if lcp_raw == prompt_len {
            prompt_len.saturating_sub(1)
        } else {
            lcp_raw
        };
        let ring_headroom = GLIMMER_SWA_RING_CAP.saturating_sub(sliding_window);
        let l1_valid = g.config.enable_radix_cache
            && lcp > 0
            && g.glimmer_model
                .as_ref()
                .map(|m| m.seq_pos() >= lcp && m.seq_pos().saturating_sub(lcp) <= ring_headroom)
                .unwrap_or(false)
            && (!use_dflash
                || g.glimmer_dflash
                    .model
                    .as_ref()
                    .map(|df| df.ctx_len >= lcp)
                    .unwrap_or(true));
        let l1_len = if l1_valid { lcp } else { 0 };
        let l2_match = if g.config.enable_radix_cache {
            g.glimmer_cache.match_best_l2(&prompt_ids)
        } else {
            None
        };
        let l2_len = l2_match.as_ref().map(|s| s.tokens.len()).unwrap_or(0);
        let l3_avail_len = if g.config.enable_radix_cache {
            g.glimmer_cache.best_l3_match_len(&prompt_ids)
        } else {
            0
        };

        enum GlimmerCachePlan {
            Miss,
            L1Reuse(usize),
            L2Restore(Arc<GlimmerFullPrefixSnapshot>),
            L3Restore,
        }
        let plan = if l1_len >= l2_len && l1_len >= l3_avail_len && l1_len > 0 {
            GlimmerCachePlan::L1Reuse(l1_len)
        } else if l2_len >= l3_avail_len && l2_len > 0 {
            if let Some(m) = l2_match {
                GlimmerCachePlan::L2Restore(m)
            } else {
                GlimmerCachePlan::Miss
            }
        } else if l3_avail_len > 0 {
            GlimmerCachePlan::L3Restore
        } else {
            GlimmerCachePlan::Miss
        };

        let switching_away = matches!(
            plan,
            GlimmerCachePlan::Miss | GlimmerCachePlan::L2Restore(_) | GlimmerCachePlan::L3Restore
        );
        if g.config.enable_radix_cache
            && switching_away
            && g.live_seq_tokens.len() >= 1024
            && g.live_seq_tokens.len() <= MAX_L2_L3_SNAPSHOT_TOKENS
        {
            let fp = g.glimmer_cache.model_fingerprint();
            if let Some(m) = g.glimmer_model.as_ref() {
                let snap = Arc::new(m.capture_full_snapshot(
                    &g.live_seq_tokens,
                    g.glimmer_dflash.model.as_ref(),
                    fp,
                ));
                g.glimmer_cache.insert_l2(snap, false);
            }
        }

        let t_restore = Instant::now();
        let (cached_tokens, hit_tier): (usize, u8) = match plan {
            GlimmerCachePlan::L1Reuse(pos) => {
                let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                m.truncate_cache(pos);
                if let Some(df) = g.glimmer_dflash.model.as_mut() {
                    df.truncate(pos);
                }
                g.live_seq_tokens.truncate(pos);
                (pos, 1)
            }
            GlimmerCachePlan::L2Restore(snap) => {
                let ok = {
                    let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                    m.restore_full_snapshot(&snap, g.glimmer_dflash.model.as_mut())
                };
                if ok {
                    let pos = snap.tokens.len();
                    g.live_seq_tokens = snap.tokens.clone();
                    (pos, 2)
                } else {
                    let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                    m.reset_cache();
                    g.glimmer_dflash.reset();
                    g.live_seq_tokens.clear();
                    (0, 0)
                }
            }
            GlimmerCachePlan::L3Restore => {
                if let Some(snap) = g.glimmer_cache.load_best_l3(&prompt_ids) {
                    let ok = {
                        let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                        m.restore_full_snapshot(&snap, g.glimmer_dflash.model.as_mut())
                    };
                    if ok {
                        let pos = snap.tokens.len();
                        g.live_seq_tokens = snap.tokens.clone();
                        (pos, 3)
                    } else {
                        let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                        m.reset_cache();
                        g.glimmer_dflash.reset();
                        g.live_seq_tokens.clear();
                        (0, 0)
                    }
                } else {
                    let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                    m.reset_cache();
                    g.glimmer_dflash.reset();
                    g.live_seq_tokens.clear();
                    (0, 0)
                }
            }
            GlimmerCachePlan::Miss => {
                let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                m.reset_cache();
                g.glimmer_dflash.reset();
                g.live_seq_tokens.clear();
                (0, 0)
            }
        };
        let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
        g.cache.record_lookup(hit_tier, cached_tokens);
        let created_cache_tokens = prompt_len - cached_tokens;

        tracing::info!(
            model = "muse-glimmer-1.5-30b-int4",
            prompt_tokens = prompt_len,
            cached_tokens,
            hit_tier,
            uncached_tokens = created_cache_tokens,
            restore_ms = format_args!("{:.2}", restore_ms),
            "Starting Glimmer generation"
        );

        on_prefill_done(PrefillReport {
            prompt_tokens: prompt_len,
            cached_prompt_tokens: cached_tokens,
            created_cache_tokens,
        });

        g.state = EngineState::Generating;
        g.active_requests += 1;
        let ready_status = g.status_message.clone();
        g.status_message = format!(
            "Muse Glimmer prefilling 0 / {created_cache_tokens} tok (L{hit_tier} hit: {cached_tokens} tok)..."
        );
        self.publish_telemetry(g);

        let sys_boundary = prompt_ids
            .iter()
            .position(|&t| t == GLIMMER_EOT_ID)
            .map(|i| i + 1);
        let dflash_win = g
            .glimmer_dflash
            .model
            .as_ref()
            .map(|df| df.files.config.sliding_window)
            .unwrap_or(sliding_window);
        let inject_from = prompt_len.saturating_sub(dflash_win);

        let result: Result<GenerationSummary> = (|| {
            let mut completion_tokens = 0usize;
            let mut finish_reason = "stop".to_string();
            let matched_stop_sequence: Option<String> = None;
            let mut parser = GlimmerStreamParser::new();
            let mut emitted_tool_call = false;

            let mut dflash_zero_streak: usize = 0;
            let mut dflash_slow_streak: usize = 0;
            let mut dflash_cooldown: usize = 0;
            let mut suffix_zero_streak: usize = 0;
            let mut suffix_cooldown: usize = 0;
            let mut pending_inject: Option<(usize, usize)> = None;
            let mut ema_b1_ms: f32 = 53.0;
            let mut ema_t8_ms: f32 = 160.0;
            let mut ema_t16_ms: f32 = 220.0;
            let t_prefill = Instant::now();
            let mut logits = Vec::with_capacity(vocab_sz);
            let mut cur_pos = cached_tokens;
            let mut prefilled_so_far = 0usize;
            let mut sys_anchor_saved = sys_boundary.map(|b| cached_tokens >= b).unwrap_or(true);
            let glimmer_fp = g.glimmer_cache.model_fingerprint();

            while cur_pos < prompt_len {
                if is_cancelled() {
                    anyhow::bail!("client disconnected during Glimmer prefill");
                }
                let mut next_end = (cur_pos + GLIMMER_PREFILL_CHUNK).min(prompt_len);
                if !sys_anchor_saved {
                    if let Some(sb) = sys_boundary {
                        if cur_pos < sb && next_end > sb {
                            next_end = sb;
                        }
                    }
                }
                let chunk = &prompt_ids[cur_pos..next_end];
                let is_last = next_end == prompt_len;
                let need_taps = use_dflash && next_end > inject_from;
                {
                    let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                    let res = m.forward_prefill_chunk_with_dflash2(
                        chunk,
                        is_last,
                        need_taps,
                        g.glimmer_dflash.model.as_mut(),
                    )?;
                    if is_last {
                        logits = res;
                    }
                }
                g.live_seq_tokens.extend_from_slice(chunk);
                cur_pos = next_end;
                prefilled_so_far += chunk.len();

                if !sys_anchor_saved && sys_boundary == Some(cur_pos) {
                    sys_anchor_saved = true;
                    if g.config.enable_radix_cache
                        && cur_pos >= 1024
                        && cur_pos <= MAX_L2_L3_SNAPSHOT_TOKENS
                    {
                        if let Some(m) = g.glimmer_model.as_ref() {
                            let snap = Arc::new(m.capture_full_snapshot(
                                &g.live_seq_tokens,
                                g.glimmer_dflash.model.as_ref(),
                                glimmer_fp,
                            ));
                            g.glimmer_cache.insert_l2(snap.clone(), true);
                            g.glimmer_cache.persist_l3_async(snap);
                        }
                    }
                }

                let elapsed = t_prefill.elapsed().as_secs_f32();
                if elapsed > 0.0 {
                    g.prefill_tok_s = prefilled_so_far as f32 / elapsed;
                }
                g.status_message = format!(
                    "Muse Glimmer prefilling {prefilled_so_far} / {created_cache_tokens} tok ({:.0} tok/s)...",
                    g.prefill_tok_s
                );
                self.publish_telemetry(g);
            }

            // Persist end-of-prompt snapshot for instant next-turn L2/L3 reuse
            if g.config.enable_radix_cache
                && prompt_len >= 2048
                && created_cache_tokens >= 512
                && prompt_len <= MAX_L2_L3_SNAPSHOT_TOKENS
            {
                if let Some(m) = g.glimmer_model.as_ref() {
                    let snap = Arc::new(m.capture_full_snapshot(
                        &g.live_seq_tokens,
                        g.glimmer_dflash.model.as_ref(),
                        glimmer_fp,
                    ));
                    g.glimmer_cache.insert_l2(snap.clone(), false);
                    if created_cache_tokens >= 1024 {
                        g.glimmer_cache.persist_l3_async(snap);
                    }
                }
            }

            let prefill_secs = t_prefill.elapsed().as_secs_f32();
            if prefill_secs > 0.0 {
                g.prefill_tok_s = created_cache_tokens as f32 / prefill_secs;
                g.last_ttft_ms = prefill_secs * 1000.0;
            }

            let mut rng = rand::rng();
            let mut dflash_rng: u64 = rand::Rng::random(&mut rng);
            let mut next_tok = if temperature <= 1e-5 {
                argmax_u32(&logits[..vocab_sz])
            } else {
                sample_temperature_fast(&logits[..vocab_sz], temperature, &mut rng)
            };
            let decode_start = Instant::now();
            let mut last_telemetry_tok = 0usize;

            let mut emit_token = |tok: u32,
                                  completion_tokens: &mut usize,
                                  total_tokens_generated: &mut u64,
                                  live_seq_tokens: &mut Vec<u32>,
                                  finish_reason: &mut String,
                                  emitted_tool_call: &mut bool|
             -> bool {
                if stop_ids.contains(&tok) {
                    *finish_reason = if *emitted_tool_call {
                        "tool_calls".into()
                    } else {
                        "stop".into()
                    };
                    return true;
                }
                *completion_tokens += 1;
                *total_tokens_generated += 1;
                live_seq_tokens.push(tok);
                if let Ok(piece) = tokenizer.decode(&[tok], false) {
                    for ev in parser.push_token_text(&piece) {
                        if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                            *emitted_tool_call = true;
                        }
                        on_event(ev);
                    }
                }
                if *completion_tokens >= max_new {
                    *finish_reason = "length".into();
                    return true;
                }
                false
            };

            while completion_tokens < max_new {
                if is_cancelled() {
                    finish_reason = "cancelled".into();
                    break;
                }
                if emit_token(
                    next_tok,
                    &mut completion_tokens,
                    &mut g.total_tokens_generated,
                    &mut g.live_seq_tokens,
                    &mut finish_reason,
                    &mut emitted_tool_call,
                ) {
                    break;
                }

                let room_ok = max_new.saturating_sub(completion_tokens) >= 4
                    && g.glimmer_model
                        .as_ref()
                        .map(|m| m.seq_pos() + 16 <= max_ctx)
                        .unwrap_or(false);

                // Tier 1: Zero-cost adaptive Suffix N-gram Hybrid Drafter (skips 32ms DFlash-2 draft!)
                let suffix_proposal = if room_ok
                    && suffix_cooldown == 0
                    && g.live_seq_tokens.len() >= 6
                {
                    let min_ng = if temperature <= 1e-5 { 4 } else { 5 };
                    let hist = &g.live_seq_tokens[..g.live_seq_tokens.len() - 1];
                    propose_suffix_draft_min_ngram(hist, next_tok, min_ng, 7)
                } else {
                    None
                };

                // Tier 2: Lossless DFlash-2 parallel block drafting + single-pass B=8/B=16 verify
                let can_dflash = use_dflash && dflash_cooldown == 0 && room_ok;

                if let Some(sp) = suffix_proposal {
                    let vlen = sp.draft_tokens.len();
                    let mut verify_in = Vec::with_capacity(1 + vlen);
                    verify_in.push(next_tok);
                    verify_in.extend_from_slice(&sp.draft_tokens);
                    let (accepted, bonus_tok, start_pos) = {
                        let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                        // CRITICAL: flush deferred taps BEFORE verify overwrites m.scratch.tap_hidden!
                        if use_dflash {
                            if let Some((inj_pos, inj_n)) = pending_inject.take() {
                                if let Some(df) = g.glimmer_dflash.model.as_mut() {
                                    df.inject_from_target_taps(m, inj_pos, inj_n)?;
                                }
                            }
                        }
                        let start_pos = m.seq_pos();
                        let (acc, bonus) = if temperature <= 1e-5 {
                            let target_argmax = m.forward_batch_verify_greedy(&verify_in, use_dflash)?;
                            let mut a = 0usize;
                            while a < vlen && target_argmax[a] == sp.draft_tokens[a] {
                                a += 1;
                            }
                            (a, target_argmax[a])
                        } else {
                            let cand_ids: Vec<Vec<u32>> =
                                sp.draft_tokens.iter().map(|&t| vec![t]).collect();
                            let q_probs: Vec<Vec<f32>> = vec![vec![1.0f32]; vlen];
                            m.forward_batch_verify_sampled_gpu(
                                &verify_in,
                                use_dflash,
                                temperature,
                                &cand_ids,
                                &q_probs,
                                &mut dflash_rng,
                            )?
                        };
                        m.truncate_cache(start_pos + acc + 1);
                        (acc, bonus, start_pos)
                    };
                    if use_dflash {
                        pending_inject = Some((start_pos, accepted + 1));
                    }
                    g.glimmer_dflash.total_steps += 1;
                    g.glimmer_dflash.total_drafted += vlen as u64;
                    g.glimmer_dflash.total_accepted += accepted as u64;
                    if accepted == 0 {
                        suffix_zero_streak += 1;
                        if suffix_zero_streak >= 2 {
                            suffix_cooldown = 8;
                            suffix_zero_streak = 0;
                        }
                    } else {
                        suffix_zero_streak = 0;
                    }

                    let mut stopped = false;
                    for &d_tok in &sp.draft_tokens[..accepted] {
                        if is_cancelled() {
                            finish_reason = "cancelled".into();
                            stopped = true;
                            break;
                        }
                        if emit_token(
                            d_tok,
                            &mut completion_tokens,
                            &mut g.total_tokens_generated,
                            &mut g.live_seq_tokens,
                            &mut finish_reason,
                            &mut emitted_tool_call,
                        ) {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                    next_tok = bonus_tok;
                } else if can_dflash {
                    suffix_cooldown = suffix_cooldown.saturating_sub(1);
                    let t_cycle = Instant::now();
                    let (verify_drafts, accepted, bonus_tok, start_pos) = if temperature <= 1e-5 {
                        let (verify_drafts, target_argmax, start_pos) = {
                            let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                            let df = g.glimmer_dflash.model.as_mut().context("DFlash-2 not loaded")?;
                            let start_pos = m.seq_pos();
                            let (inj_pos, inj_n) = pending_inject.take().unwrap_or((start_pos, 0));
                            let (all_drafts, slot_probs) = df.inject_and_draft_greedy_with_conf(
                                m, inj_pos, inj_n, next_tok, start_pos,
                            )?;
                            let vlen = choose_dflash2_verify_len(&slot_probs, ema_t8_ms, ema_t16_ms)
                                .min(all_drafts.len());
                            let verify_drafts = all_drafts[..vlen].to_vec();
                            let mut verify_in = Vec::with_capacity(1 + verify_drafts.len());
                            verify_in.push(next_tok);
                            verify_in.extend_from_slice(&verify_drafts);
                            let target_argmax = m.forward_batch_verify_greedy(&verify_in, true)?;
                            (verify_drafts, target_argmax, start_pos)
                        };
                        let mut accepted = 0usize;
                        while accepted < verify_drafts.len()
                            && target_argmax[accepted] == verify_drafts[accepted]
                        {
                            accepted += 1;
                        }
                        let bonus_tok = target_argmax[accepted];
                        (verify_drafts, accepted, bonus_tok, start_pos)
                    } else {
                        let (sampled_tokens, accepted, bonus_tok, start_pos) = {
                            let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                            let df = g.glimmer_dflash.model.as_mut().context("DFlash-2 not loaded")?;
                            let start_pos = m.seq_pos();
                            let (inj_pos, inj_n) = pending_inject.take().unwrap_or((start_pos, 0));
                            let sampled_draft = df.inject_and_draft_sampled(
                                m,
                                inj_pos,
                                inj_n,
                                next_tok,
                                start_pos,
                                temperature,
                                &mut dflash_rng,
                            )?;
                            let slot_q: Vec<f32> = sampled_draft
                                .tokens
                                .iter()
                                .enumerate()
                                .map(|(i, &tok)| {
                                    sampled_draft.cand_ids[i]
                                        .iter()
                                        .zip(sampled_draft.q_probs[i].iter())
                                        .find(|&(&cid, _)| cid == tok)
                                        .map(|(_, &qp)| qp)
                                        .unwrap_or(0.0)
                                })
                                .collect();
                            let vlen = choose_dflash2_verify_len(&slot_q, ema_t8_ms, ema_t16_ms)
                                .min(sampled_draft.tokens.len());
                            let mut verify_in = Vec::with_capacity(1 + vlen);
                            verify_in.push(next_tok);
                            verify_in.extend_from_slice(&sampled_draft.tokens[..vlen]);
                            let (accepted, bonus_tok) = m.forward_batch_verify_sampled_gpu(
                                &verify_in,
                                true,
                                temperature,
                                &sampled_draft.cand_ids[..vlen],
                                &sampled_draft.q_probs[..vlen],
                                &mut dflash_rng,
                            )?;
                            (sampled_draft.tokens[..vlen].to_vec(), accepted, bonus_tok, start_pos)
                        };
                        (sampled_tokens, accepted, bonus_tok, start_pos)
                    };
                    let cycle_ms = t_cycle.elapsed().as_secs_f32() * 1000.0;
                    if verify_drafts.len() <= 7 {
                        ema_t8_ms = ema_t8_ms * 0.8 + cycle_ms * 0.2;
                    } else {
                        ema_t16_ms = ema_t16_ms * 0.8 + cycle_ms * 0.2;
                    }
                    let n_committed = accepted + 1;

                    // Truncate target KV to exact accepted count and DEFER tap inject to fuse with next draft CB!
                    {
                        let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                        m.truncate_cache(start_pos + n_committed);
                    }
                    pending_inject = Some((start_pos, n_committed));
                    g.glimmer_dflash.total_steps += 1;
                    g.glimmer_dflash.total_drafted += verify_drafts.len() as u64;
                    g.glimmer_dflash.total_accepted += accepted as u64;

                    // Throughput-optimal fallback gate: pause DFlash-2 for 8 tokens if below 92% of pure B=1
                    // for 4 consecutive steps OR after 3 consecutive 0-accept steps!
                    let step_tps = (n_committed as f32) * 1000.0 / cycle_ms.max(1.0);
                    let b1_tps = 1000.0 / ema_b1_ms.max(1.0);
                    if step_tps < 0.92 * b1_tps {
                        dflash_slow_streak += 1;
                    } else {
                        dflash_slow_streak = 0;
                    }
                    if accepted == 0 {
                        dflash_zero_streak += 1;
                    } else {
                        dflash_zero_streak = 0;
                    }
                    if dflash_zero_streak >= 3 || dflash_slow_streak >= 4 {
                        dflash_cooldown = 8;
                        dflash_zero_streak = 0;
                        dflash_slow_streak = 0;
                    }

                    let mut stopped = false;
                    for &d_tok in &verify_drafts[..accepted] {
                        if is_cancelled() {
                            finish_reason = "cancelled".into();
                            stopped = true;
                            break;
                        }
                        if emit_token(
                            d_tok,
                            &mut completion_tokens,
                            &mut g.total_tokens_generated,
                            &mut g.live_seq_tokens,
                            &mut finish_reason,
                            &mut emitted_tool_call,
                        ) {
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                    next_tok = bonus_tok;
                } else {
                    suffix_cooldown = suffix_cooldown.saturating_sub(1);
                    if use_dflash {
                        dflash_cooldown = dflash_cooldown.saturating_sub(1);
                    }
                    next_tok = {
                        let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                        if let Some((inj_pos, inj_n)) = pending_inject.take() {
                            if use_dflash {
                                if let Some(df) = g.glimmer_dflash.model.as_mut() {
                                    df.inject_from_target_taps(m, inj_pos, inj_n)?;
                                }
                            }
                        }
                        let start_pos = m.seq_pos();
                        let t_b1 = Instant::now();
                        let tok = if temperature <= 1e-5 {
                            m.forward_decode_argmax_gpu(next_tok, use_dflash)?
                        } else {
                            let logits_slice = m.forward_decode_logits_slice(next_tok, use_dflash)?;
                            sample_temperature_fast(&logits_slice[..vocab_sz], temperature, &mut rng)
                        };
                        let b1_ms = t_b1.elapsed().as_secs_f32() * 1000.0;
                        if b1_ms > 1.0 && b1_ms < 500.0 {
                            ema_b1_ms = ema_b1_ms * 0.8 + b1_ms * 0.2;
                        }
                        if use_dflash {
                            if let Some(df) = g.glimmer_dflash.model.as_mut() {
                                df.inject_from_target_taps(m, start_pos, 1)?;
                            }
                        }
                        tok
                    };
                }

                if completion_tokens.saturating_sub(last_telemetry_tok) >= 2 {
                    last_telemetry_tok = completion_tokens;
                    let dec_secs = decode_start.elapsed().as_secs_f32();
                    if dec_secs > 0.0 {
                        g.decode_tok_s = completion_tokens as f32 / dec_secs;
                    }
                    g.status_message = format!(
                        "Glimmer generating ({completion_tokens} tok @ {:.1} tok/s)...",
                        g.decode_tok_s
                    );
                    self.publish_telemetry(g);
                }
            }
            // CRITICAL L1 SYNC: flush clamped pending_inject and align BOTH target & DFlash-2 KV
            // to exact g.live_seq_tokens.len() so Turn 2 hits L1 0ms instead of re-prefilling!
            {
                let final_len = g.live_seq_tokens.len();
                let m = g.glimmer_model.as_mut().context("Glimmer model not loaded")?;
                if use_dflash {
                    if let Some(df) = g.glimmer_dflash.model.as_mut() {
                        if let Some((inj_pos, inj_n)) = pending_inject.take() {
                            let clamped_n =
                                inj_pos.saturating_add(inj_n).min(final_len).saturating_sub(inj_pos);
                            if clamped_n > 0 {
                                df.inject_from_target_taps(m, inj_pos, clamped_n)?;
                            }
                        }
                        df.truncate(final_len);
                    }
                }
                m.truncate_cache(final_len);
            }
            for ev in parser.flush() {
                if matches!(ev, ParsedStreamEvent::ToolCall { .. }) {
                    emitted_tool_call = true;
                }
                on_event(ev);
            }
            if finish_reason == "stop" && emitted_tool_call {
                finish_reason = "tool_calls".into();
            }
            let dec_secs = decode_start.elapsed().as_secs_f32();
            if completion_tokens > 0 && dec_secs > 0.0 {
                g.decode_tok_s = completion_tokens as f32 / dec_secs;
            }
            Ok(GenerationSummary {
                prompt_tokens: prompt_len,
                cached_prompt_tokens: cached_tokens,
                created_cache_tokens,
                completion_tokens,
                finish_reason,
                matched_stop_sequence,
            })
        })();

        g.active_requests = g.active_requests.saturating_sub(1);
        if result.is_ok() {
            g.total_requests_served += 1;
        }
        g.state = EngineState::Ready;
        g.status_message = ready_status;
        self.publish_telemetry(g);
        result
    }
}

fn argmax_u32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
