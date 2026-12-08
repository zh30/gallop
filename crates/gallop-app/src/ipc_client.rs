//! Local Unix Domain Socket client connecting the GPUI desktop app to `gallopd`.

use gallop_protocol::{default_socket_path, IpcRequest, IpcResponse, TelemetrySnapshot};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

#[derive(Clone)]
pub struct DaemonClient {
    socket_path: PathBuf,
}

impl DaemonClient {
    pub fn new() -> Self {
        Self {
            socket_path: default_socket_path(),
        }
    }

    pub fn send(&self, req: &IpcRequest) -> Result<IpcResponse, String> {
        let mut stream = UnixStream::connect(&self.socket_path)
            .map_err(|e| format!("gallopd offline ({}): {e}", self.socket_path.display()))?;
        let read_timeout = match req {
            IpcRequest::LoadModel { .. }
            | IpcRequest::SelectModel { .. }
            | IpcRequest::UpdateConfig { .. } => Duration::from_secs(45),
            _ => Duration::from_secs(5),
        };
        let _ = stream.set_read_timeout(Some(read_timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

        let mut payload = serde_json::to_string(req).map_err(|e| e.to_string())?;
        payload.push('\n');
        stream
            .write_all(payload.as_bytes())
            .map_err(|e| format!("IPC write error: {e}"))?;
        stream.flush().map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("IPC read error: {e}"))?;

        serde_json::from_str::<IpcResponse>(line.trim())
            .map_err(|e| format!("IPC decode error: {e}"))
    }

    pub fn poll_telemetry(&self) -> Result<TelemetrySnapshot, String> {
        match self.send(&IpcRequest::GetTelemetry)? {
            IpcResponse::Telemetry(snap) => Ok(snap),
            IpcResponse::Error { message } => Err(message),
            other => Err(format!("unexpected response: {other:?}")),
        }
    }

    /// Spawn `gallopd` cleanly as a detached local background daemon next to the app binary.
    pub fn spawn_daemon(&self) -> Result<String, String> {
        // Prefer sibling `gallopd` binary in the same target/install directory
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let candidate = exe.parent().map(|p| p.join("gallopd"));
        let bin = match candidate {
            Some(p) if p.exists() => p,
            _ => PathBuf::from("gallopd"),
        };

        Command::new(&bin)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to launch {}: {e}", bin.display()))?;

        Ok(format!("Launched {}", bin.display()))
    }
}

impl Default for DaemonClient {
    fn default() -> Self {
        Self::new()
    }
}
