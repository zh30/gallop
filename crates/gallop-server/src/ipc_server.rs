//! Local Unix Domain Socket IPC server (`~/.gallop/gallopd.sock`) for GPUI Control App.

use crate::claude_config::sync_claude_code_settings_json;
use crate::pi_config::sync_pi_agent_models_json;
use anyhow::Result;
use gallop_engine::GallopRuntime;
use gallop_protocol::{IpcRequest, IpcResponse};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Notify;
use tracing::{error, info, warn};

pub async fn run_ipc_server(
    socket_path: PathBuf,
    runtime: Arc<GallopRuntime>,
    shutdown: Arc<Notify>,
) -> Result<()> {
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if socket_path.exists() {
        let _ = std::fs::remove_file(&socket_path);
    }

    let listener = UnixListener::bind(&socket_path)?;
    info!("UDS IPC listening at {}", socket_path.display());

    loop {
        tokio::select! {
            _ = shutdown.notified() => {
                info!("IPC server shutting down");
                break;
            }
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, _)) => {
                        let rt = runtime.clone();
                        let sd = shutdown.clone();
                        tokio::spawn(async move {
                            if let Err(e) = handle_client(stream, rt, sd).await {
                                warn!("IPC client disconnected: {e}");
                            }
                        });
                    }
                    Err(e) => error!("UDS accept error: {e}"),
                }
            }
        }
    }

    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

async fn handle_client(
    stream: UnixStream,
    runtime: Arc<GallopRuntime>,
    shutdown: Arc<Notify>,
) -> Result<()> {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let req: IpcRequest = match serde_json::from_str(line.trim()) {
            Ok(r) => r,
            Err(e) => {
                let resp = IpcResponse::Error {
                    message: format!("invalid IPC request JSON: {e}"),
                };
                send_response(&mut write_half, &resp).await?;
                continue;
            }
        };

        let resp = dispatch_ipc(req, &runtime, &shutdown).await;
        send_response(&mut write_half, &resp).await?;
    }
    Ok(())
}

async fn dispatch_ipc(
    req: IpcRequest,
    runtime: &Arc<GallopRuntime>,
    shutdown: &Arc<Notify>,
) -> IpcResponse {
    match req {
        IpcRequest::GetTelemetry => IpcResponse::Telemetry(runtime.telemetry()),
        IpcRequest::UpdateConfig { config } => {
            runtime.update_config(config);
            IpcResponse::Ok {
                message: "Configuration updated".into(),
            }
        }
        IpcRequest::LoadModel { model_dir } => {
            let rt = runtime.clone();
            match tokio::task::spawn_blocking(move || rt.load_model(model_dir)).await {
                Ok(Ok(())) => {
                    let name = runtime.telemetry().active_model_name;
                    IpcResponse::Ok {
                        message: format!("{} loaded into Unified Memory", if name.is_empty() { "Model" } else { &name }),
                    }
                }
                Ok(Err(e)) => IpcResponse::Error {
                    message: format!("{e:#}"),
                },
                Err(e) => IpcResponse::Error {
                    message: format!("loader task panic: {e}"),
                },
            }
        }
        IpcRequest::SelectModel { model_id } => {
            let rt = runtime.clone();
            let id_copy = model_id.clone();
            match tokio::task::spawn_blocking(move || rt.select_model(&id_copy)).await {
                Ok(Ok(())) => {
                    let snap = runtime.telemetry();
                    let label = if snap.active_model_name.is_empty() {
                        model_id
                    } else {
                        snap.active_model_name
                    };
                    IpcResponse::Ok {
                        message: format!("Switched active engine to {label}"),
                    }
                }
                Ok(Err(e)) => IpcResponse::Error {
                    message: format!("{e:#}"),
                },
                Err(e) => IpcResponse::Error {
                    message: format!("model switch task panic: {e}"),
                },
            }
        }
        IpcRequest::ScanModels => {
            let found = runtime.scan_models();
            IpcResponse::Ok {
                message: format!("Discovered {} local model(s)", found.len()),
            }
        }
        IpcRequest::UnloadModel => {
            runtime.unload_model();
            IpcResponse::Ok {
                message: "Model unloaded".into(),
            }
        }
        IpcRequest::PurgeAndZeroizeCache => {
            runtime.purge_and_zeroize_cache();
            IpcResponse::Ok {
                message: "KV & Radix caches zeroized".into(),
            }
        }
        IpcRequest::SyncPiAgentConfig => {
            let models = runtime.scan_models();
            let cfg = runtime.telemetry().config;
            match sync_pi_agent_models_json(&cfg, &models) {
                Ok(res) => IpcResponse::PiSynced {
                    path: res.models_json_path,
                    backup_path: res.backup_path,
                },
                Err(e) => IpcResponse::Error {
                    message: format!("Pi sync failed: {e:#}"),
                },
            }
        }
        IpcRequest::SyncClaudeCodeConfig => {
            let models = runtime.scan_models();
            let snap = runtime.telemetry();
            match sync_claude_code_settings_json(&snap.config, &models, &snap.active_model_id) {
                Ok(res) => IpcResponse::ClaudeSynced {
                    path: res.settings_json_path,
                    backup_path: res.backup_path,
                    model_id: res.active_model_id,
                },
                Err(e) => IpcResponse::Error {
                    message: format!("Claude Code sync failed: {e:#}"),
                },
            }
        }
        IpcRequest::Shutdown => {
            runtime.unload_model();
            shutdown.notify_waiters();
            IpcResponse::Ok {
                message: "Shutting down gallopd".into(),
            }
        }
    }
}

async fn send_response(
    write_half: &mut tokio::net::unix::OwnedWriteHalf,
    resp: &IpcResponse,
) -> Result<()> {
    let mut encoded = serde_json::to_string(resp)?;
    encoded.push('\n');
    write_half.write_all(encoded.as_bytes()).await?;
    write_half.flush().await?;
    Ok(())
}
