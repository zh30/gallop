//! Safe, backup-first Claude Code (`~/.claude/settings.json`) auto-configurator.
//!
//! Configures Claude Code to speak native Anthropic Messages API (`/v1/messages` +
//! `/v1/messages/count_tokens`) directly to Gallop's private `127.0.0.1` loopback server,
//! while backing up any existing `~/.claude/settings.json` first and preserving user
//! preferences (`theme`, `hooks`, `statusLine`, permissions, etc.).

use anyhow::{Context, Result};
use gallop_protocol::{EngineConfig, ModelDescriptor};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct ClaudeSyncOutcome {
    pub settings_json_path: PathBuf,
    pub backup_path: Option<PathBuf>,
    pub active_model_id: String,
}

/// Sync `~/.claude/settings.json` for local Claude Code usage against `gallopd`.
pub fn sync_claude_code_settings_json(
    cfg: &EngineConfig,
    available_models: &[ModelDescriptor],
    active_model_id: &str,
) -> Result<ClaudeSyncOutcome> {
    let home = dirs::home_dir().context("unable to resolve $HOME directory")?;
    let claude_dir = home.join(".claude");
    sync_claude_code_settings_at(&claude_dir, cfg, available_models, active_model_id)
}

pub fn sync_claude_code_settings_at(
    claude_dir: &Path,
    cfg: &EngineConfig,
    available_models: &[ModelDescriptor],
    active_model_id: &str,
) -> Result<ClaudeSyncOutcome> {
    std::fs::create_dir_all(claude_dir)
        .with_context(|| format!("creating {}", claude_dir.display()))?;

    let target = claude_dir.join("settings.json");
    let mut backup_path = None;

    let mut root: Value = if target.exists() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let bak = claude_dir.join(format!("settings.json.gallop-bak-{ts}"));
        std::fs::copy(&target, &bak)
            .with_context(|| format!("backing up {} -> {}", target.display(), bak.display()))?;
        backup_path = Some(bak);

        let raw = std::fs::read_to_string(&target)
            .with_context(|| format!("reading {}", target.display()))?;
        serde_json::from_str(&raw).unwrap_or_else(|_| json!({}))
    } else {
        json!({})
    };

    if !root.is_object() {
        root = json!({});
    }

    let resolved_model = if !active_model_id.trim().is_empty() {
        active_model_id.trim().to_string()
    } else if let Some(first_active) = available_models.iter().find(|m| m.is_active) {
        first_active.id.clone()
    } else if let Some(first) = available_models.first() {
        first.id.clone()
    } else {
        "qwen4-35b-a3b-uncensored".to_string()
    };

    // Anthropic SDK automatically appends `/v1/messages`, so ANTHROPIC_BASE_URL must NOT include `/v1`!
    let base_url = format!("http://{}:{}", cfg.bind_host, cfg.bind_port);

    let Some(root_obj) = root.as_object_mut() else {
        anyhow::bail!("claude settings root is not a JSON object");
    };
    let env_val = root_obj
        .entry("env".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !env_val.is_object() {
        *env_val = Value::Object(Map::new());
    }
    let Some(env_obj) = env_val.as_object_mut() else {
        anyhow::bail!("claude settings env field is not a JSON object");
    };

    // Remove conflicting cloud-proxy headers/plugins that interfere with loopback Gallop
    env_obj.remove("ANTHROPIC_CUSTOM_HEADERS");
    if let Some(plugin_dir) = env_obj
        .get("CLAUDE_CODE_PLUGIN_DIRS")
        .and_then(|v| v.as_str())
    {
        if plugin_dir.contains("fireworks") || plugin_dir.contains("nexus") {
            env_obj.remove("CLAUDE_CODE_PLUGIN_DIRS");
        }
    }

    env_obj.insert("ANTHROPIC_BASE_URL".to_string(), Value::String(base_url));
    env_obj.insert(
        "ANTHROPIC_AUTH_TOKEN".to_string(),
        Value::String("gallop-local-private".to_string()),
    );
    env_obj.insert(
        "ANTHROPIC_MODEL".to_string(),
        Value::String(resolved_model.clone()),
    );
    env_obj.insert(
        "ANTHROPIC_DEFAULT_SONNET_MODEL".to_string(),
        Value::String(resolved_model.clone()),
    );
    env_obj.insert(
        "ANTHROPIC_DEFAULT_OPUS_MODEL".to_string(),
        Value::String(resolved_model.clone()),
    );
    env_obj.insert(
        "ANTHROPIC_DEFAULT_HAIKU_MODEL".to_string(),
        Value::String(resolved_model.clone()),
    );
    env_obj.insert(
        "CLAUDE_CODE_SUBAGENT_MODEL".to_string(),
        Value::String(resolved_model.clone()),
    );
    env_obj.insert(
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_string(),
        Value::String("1".to_string()),
    );

    // Point active Claude Code default model to Gallop's active local model
    root_obj.insert("model".to_string(), Value::String(resolved_model.clone()));

    // Populate Claude Code's `/model` picker with all discovered local Gallop models
    let picker_options: Vec<Value> = if available_models.is_empty() {
        vec![json!({
            "model": resolved_model,
            "label": format!("Gallop Local ({resolved_model})"),
            "description": "Private local Metal inference on Apple Silicon (127.0.0.1)"
        })]
    } else {
        available_models
            .iter()
            .map(|m| {
                json!({
                    "model": m.id,
                    "label": format!("{} (Gallop Local)", m.display_name),
                    "description": format!(
                        "Private M2 Max local Metal engine ({:.1} GiB, {}K ctx)",
                        m.disk_size_mib as f32 / 1024.0,
                        cfg.max_context_tokens.min(m.recommended_context) / 1024
                    )
                })
            })
            .collect()
    };

    root_obj.insert(
        "modelPicker".to_string(),
        json!({
            "options": picker_options,
            "replaceBuiltInOptions": false
        }),
    );

    let formatted = serde_json::to_string_pretty(&root)?;
    std::fs::write(&target, formatted)
        .with_context(|| format!("writing {}", target.display()))?;

    Ok(ClaudeSyncOutcome {
        settings_json_path: target,
        backup_path,
        active_model_id: resolved_model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_protocol::ModelArchitecture;

    #[test]
    fn test_sync_claude_code_preserves_user_prefs_and_creates_backup() {
        let tmp = std::env::temp_dir().join(format!(
            "gallop-claude-sync-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let existing = json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.fireworks.ai/inference",
                "ANTHROPIC_CUSTOM_HEADERS": "X-Fireworks-Api-Key: secret",
                "ENABLE_TOOL_SEARCH": "true"
            },
            "theme": "auto",
            "skipDangerousModePermissionPrompt": true
        });
        std::fs::write(
            tmp.join("settings.json"),
            serde_json::to_string_pretty(&existing).unwrap(),
        )
        .unwrap();

        let cfg = EngineConfig::default();
        let models = vec![ModelDescriptor {
            id: "qwen4-35b-a3b-uncensored".into(),
            display_name: "Qwen4 35B-A3B Uncensored".into(),
            architecture: ModelArchitecture::Qwen4Moe,
            dir: PathBuf::from("/tmp/qwen4"),
            disk_size_mib: 29809,
            recommended_context: 262_144,
            supports_dspark: false,
            is_active: true,
        }];

        let out = sync_claude_code_settings_at(&tmp, &cfg, &models, "qwen4-35b-a3b-uncensored")
            .unwrap();
        assert!(out.backup_path.as_ref().unwrap().exists());
        assert_eq!(out.active_model_id, "qwen4-35b-a3b-uncensored");

        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&out.settings_json_path).unwrap())
                .unwrap();
        assert_eq!(written["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:11435");
        assert_eq!(written["env"]["ANTHROPIC_MODEL"], "qwen4-35b-a3b-uncensored");
        assert_eq!(written["env"]["ENABLE_TOOL_SEARCH"], "true");
        assert!(written["env"].get("ANTHROPIC_CUSTOM_HEADERS").is_none());
        assert_eq!(written["theme"], "auto");
        assert_eq!(written["skipDangerousModePermissionPrompt"], true);
        assert_eq!(written["model"], "qwen4-35b-a3b-uncensored");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
