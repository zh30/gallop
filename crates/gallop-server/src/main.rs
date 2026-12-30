//! `gallopd` — Dedicated Inkling 2 Mini Metal 4 Inference Daemon for Mac Studio M2 Max 64GB.

mod claude_config;
mod http_server;
mod ipc_server;
mod pi_config;

use anyhow::Result;
use clap::Parser;
use gallop_engine::GallopRuntime;
use gallop_protocol::{default_socket_path, EngineConfig, DEFAULT_HTTP_HOST, DEFAULT_HTTP_PORT};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Notify;
use tracing::{error, info, warn};

#[derive(Debug, Parser)]
#[command(name = "gallopd", about = "Dedicated Inkling 2 Mini Metal 4 Engine Daemon for Apple M2 Max")]
struct Cli {
    /// Directory containing Inkling 2 Mini weights (`config.json`, `model-00001-of-00001.safetensors`, `mtp.safetensors`)
    #[arg(long)]
    model_dir: Option<PathBuf>,

    /// Loopback HTTP port (strictly bound to 127.0.0.1 for private local projects)
    #[arg(long, default_value_t = DEFAULT_HTTP_PORT)]
    port: u16,

    /// Maximum KV context window in tokens (256K default with Q8_0 Full KV = 4.69 GiB UMA!)
    #[arg(long, default_value_t = 262_144)]
    context_len: usize,

    /// Disable DSpark speculative decoding
    #[arg(long)]
    no_dspark: bool,

    /// Disable Radix Tree prefix KV cache
    #[arg(long)]
    no_radix: bool,

    /// Glimmer only: make speculative decoding match plain greedy decode bit for bit (slower)
    #[arg(long)]
    exact_verify: bool,

    /// Sync `~/.pi/agent/models.json` on startup so Pi Agent can immediately select local Gallop models
    #[arg(long)]
    sync_pi: bool,

    /// Sync `~/.claude/settings.json` on startup (with timestamped backup) so Claude Code connects directly to Gallop
    #[arg(long)]
    sync_claude: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,gallop_server=debug,gallop_engine=debug".into()),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = EngineConfig::default();
    if let Some(dir) = cli.model_dir {
        cfg.model_dir = dir;
    }
    cfg.bind_host = DEFAULT_HTTP_HOST.to_string();
    cfg.bind_port = cli.port;
    cfg.max_context_tokens = cli.context_len;
    cfg.enable_dspark = !cli.no_dspark;
    cfg.enable_radix_cache = !cli.no_radix;
    cfg.exact_verify = cli.exact_verify;

    let runtime = Arc::new(GallopRuntime::new(cfg.clone())?);
    let discovered = runtime.scan_models();
    info!(
        "Gallop Metal Engine initialized on {} ({} GPU cores, {} MiB UMA, ceiling {:.0} GB/s, {} local model(s))",
        runtime.hw.gpu_name,
        runtime.hw.gpu_cores,
        runtime.hw.total_system_mib,
        runtime.hw.bandwidth_ceiling_gbs,
        discovered.len()
    );

    if cli.sync_pi {
        match pi_config::sync_pi_agent_models_json(&cfg, &discovered) {
            Ok(out) => info!(
                "Synced Pi Agent config at {} with {} local model(s) (backup: {:?})",
                out.models_json_path.display(),
                discovered.len(),
                out.backup_path
            ),
            Err(e) => warn!("Failed to sync Pi Agent config: {e:#}"),
        }
    }

    if cli.sync_claude {
        let preferred_id = discovered
            .iter()
            .find(|m| m.dir == cfg.model_dir)
            .map(|m| m.id.as_str())
            .unwrap_or("");
        match claude_config::sync_claude_code_settings_json(&cfg, &discovered, preferred_id) {
            Ok(out) => info!(
                "Synced Claude Code config at {} -> model '{}' (backup: {:?})",
                out.settings_json_path.display(),
                out.active_model_id,
                out.backup_path
            ),
            Err(e) => warn!("Failed to sync Claude Code config: {e:#}"),
        }
    }

    // Auto-load weights if present at configured directory
    if cfg.model_dir.join("config.json").exists() {
        let rt_clone = runtime.clone();
        let dir = cfg.model_dir.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = rt_clone.load_model(dir) {
                error!("Auto-load failed: {e:#}");
            }
        });
    } else {
        info!(
            "No weights found yet at {} — waiting for GPUI LoadModel command or download",
            cfg.model_dir.display()
        );
    }

    let shutdown = Arc::new(Notify::new());
    let sock_path = default_socket_path();

    let ipc_rt = runtime.clone();
    let ipc_sd = shutdown.clone();
    let ipc_handle = tokio::spawn(async move {
        if let Err(e) = ipc_server::run_ipc_server(sock_path, ipc_rt, ipc_sd).await {
            error!("IPC server error: {e:#}");
        }
    });

    let addr: SocketAddr = format!("{}:{}", cfg.bind_host, cfg.bind_port).parse()?;
    let app = http_server::build_router(runtime.clone());
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) loopback API listening at http://{addr}");

    let http_sd = shutdown.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = http_sd.notified() => {},
                _ = tokio::signal::ctrl_c() => {
                    info!("Received Ctrl+C, shutting down gallopd...");
                    http_sd.notify_waiters();
                }
            }
        })
        .await?;

    let _ = ipc_handle.await;
    Ok(())
}
