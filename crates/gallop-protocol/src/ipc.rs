use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Default local Unix Domain Socket path for GPUI <-> gallopd IPC.
pub fn default_socket_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".gallop").join("gallopd.sock")
}

/// Default loopback HTTP port for Pi Agent OpenAI-compatible API.
pub const DEFAULT_HTTP_PORT: u16 = 11435;
pub const DEFAULT_HTTP_HOST: &str = "127.0.0.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    Inkling2Mini,
    Qwen4Moe,
    MuseGlimmer15,
}

impl ModelArchitecture {
    pub fn display_label(self) -> &'static str {
        match self {
            Self::Inkling2Mini => "Inkling-2 Loop MoE",
            Self::Qwen4Moe => "Qwen4 MoE + DeltaNet + QSA",
            Self::MuseGlimmer15 => "Muse Glimmer 1.5 30B INT4",
        }
    }

    pub fn canonical_id(self) -> &'static str {
        match self {
            Self::Inkling2Mini => "inkling-2-mini",
            Self::Qwen4Moe => "qwen4-35b-a3b",
            Self::MuseGlimmer15 => "muse-glimmer-1.5-30b-int4",
        }
    }

    pub fn supports_dspark(self) -> bool {
        matches!(self, Self::Inkling2Mini)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub display_name: String,
    pub architecture: ModelArchitecture,
    pub dir: PathBuf,
    pub disk_size_mib: u64,
    pub recommended_context: usize,
    pub supports_dspark: bool,
    pub is_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPrecision {
    Fp16,
    Q8_0,
}

impl Default for KvPrecision {
    fn default() -> Self {
        Self::Q8_0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        Self::High
    }
}

impl ReasoningEffort {
    pub fn as_numeric(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Minimal => 0.1,
            Self::Low => 0.2,
            Self::Medium => 0.7,
            Self::High => 0.9,
            Self::XHigh => 0.99,
        }
    }

    pub fn from_str_or_float(s: &str) -> Option<f32> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(0.0),
            "minimal" => Some(0.1),
            "low" => Some(0.2),
            "medium" => Some(0.7),
            "high" => Some(0.9),
            "xhigh" | "max" => Some(0.99),
            other => other.parse::<f32>().ok().filter(|v| (0.0..=0.99).contains(v)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Local directory containing `config.json`, `tokenizer.json`,
    /// `model-00001-of-00001.safetensors`, and `mtp.safetensors`.
    pub model_dir: PathBuf,
    /// Strict loopback bind host (defaults to 127.0.0.1 for privacy).
    pub bind_host: String,
    pub bind_port: u16,
    /// Maximum context window allocated in KV cache (up to 1,048,576).
    pub max_context_tokens: usize,
    /// KV cache quantization mode for the 8 global full-attention logical layers.
    pub kv_precision: KvPrecision,
    /// Enable native DSpark semi-autoregressive speculative decoding (`mtp.safetensors`).
    pub enable_dspark: bool,
    /// Enable Radix Tree prefix KV + Conv state caching across multi-turn Pi Agent loops.
    pub enable_radix_cache: bool,
    /// Make Glimmer speculative verification match plain greedy decode bit for bit, at
    /// lower speculative throughput.
    #[serde(default)]
    pub exact_verify: bool,
    /// Hard cap on Radix + KV unified memory pool in MiB to guarantee zero swap on 64GB M2 Max.
    pub kv_memory_budget_mib: usize,
    /// Default thinking effort when request does not specify `reasoning_effort`.
    pub default_reasoning_effort: ReasoningEffort,
    /// Zeroize KV and activation buffers on session end / purge for private codebases.
    pub privacy_zeroize_on_purge: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        Self {
            model_dir: PathBuf::from(home)
                .join(".gallop")
                .join("models")
                .join("Inkling-2-Mini"),
            bind_host: DEFAULT_HTTP_HOST.to_string(),
            bind_port: DEFAULT_HTTP_PORT,
            max_context_tokens: 262_144,
            kv_precision: KvPrecision::Q8_0,
            enable_dspark: true,
            enable_radix_cache: true,
            exact_verify: false,
            kv_memory_budget_mib: 16_384,
            default_reasoning_effort: ReasoningEffort::XHigh,
            privacy_zeroize_on_purge: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineState {
    Stopped,
    LoadingWeights,
    Ready,
    Generating,
    Error,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryBreakdown {
    pub total_system_mib: u64,
    pub wired_limit_mib: u64,
    pub weights_mib: u64,
    pub dspark_mib: u64,
    pub kv_cache_mib: u64,
    pub radix_prefix_mib: u64,
    pub scratch_arena_mib: u64,
    /// Zero-copy SSD/page-cache mapped N-gram PLE table size (not pinned in GPU wired RAM).
    #[serde(default)]
    pub ple_mmap_mib: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DsparkStats {
    pub enabled: bool,
    pub loaded: bool,
    pub avg_accepted_tokens: f32,
    pub speedup_multiplier: f32,
    pub total_draft_steps: u64,
    pub total_accepted_tokens: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RadixCacheStats {
    pub enabled: bool,
    pub cached_blocks: usize,
    pub max_blocks: usize,
    pub cached_tokens: usize,
    pub hit_rate_pct: f32,
    pub total_hits: u64,
    pub total_lookups: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub timestamp_ms: u64,
    pub state: EngineState,
    pub status_message: String,
    pub gpu_name: String,
    pub gpu_cores: u32,
    pub metal_version: String,
    pub bandwidth_ceiling_gbs: f32,
    pub decode_tok_s: f32,
    pub prefill_tok_s: f32,
    pub last_ttft_ms: f32,
    pub effective_bandwidth_gbs: f32,
    pub bandwidth_util_pct: f32,
    pub active_requests: u32,
    pub total_requests_served: u64,
    pub total_tokens_generated: u64,
    pub memory: MemoryBreakdown,
    pub dspark: DsparkStats,
    pub radix: RadixCacheStats,
    pub config: EngineConfig,
    #[serde(default)]
    pub active_model_id: String,
    #[serde(default)]
    pub active_model_name: String,
    #[serde(default)]
    pub active_architecture: Option<ModelArchitecture>,
    #[serde(default)]
    pub available_models: Vec<ModelDescriptor>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum IpcRequest {
    GetTelemetry,
    UpdateConfig { config: EngineConfig },
    LoadModel { model_dir: PathBuf },
    SelectModel { model_id: String },
    ScanModels,
    UnloadModel,
    PurgeAndZeroizeCache,
    SyncPiAgentConfig,
    SyncClaudeCodeConfig,
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IpcResponse {
    Ok { message: String },
    Telemetry(TelemetrySnapshot),
    PiSynced { path: PathBuf, backup_path: Option<PathBuf> },
    ClaudeSynced {
        path: PathBuf,
        backup_path: Option<PathBuf>,
        model_id: String,
    },
    Error { message: String },
}
