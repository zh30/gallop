//! Safe, backup-first Pi Coding Agent (`~/.pi/agent/models.json`) auto-configurator.

use anyhow::{Context, Result};
use gallop_protocol::{EngineConfig, ModelDescriptor};
use serde_json::{json, Map, Value};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct PiSyncOutcome {
    pub models_json_path: PathBuf,
    pub backup_path: Option<PathBuf>,
}

/// Register or update the `gallop-local` provider inside `~/.pi/agent/models.json`
/// with ALL discovered local models (e.g. `inkling-2-mini`, `qwen4-35b-a3b`),
/// while preserving all existing user providers and creating a timestamped backup first.
pub fn sync_pi_agent_models_json(
    cfg: &EngineConfig,
    available_models: &[ModelDescriptor],
) -> Result<PiSyncOutcome> {
    let home = dirs::home_dir().context("unable to resolve $HOME directory")?;
    let pi_dir = home.join(".pi").join("agent");
    std::fs::create_dir_all(&pi_dir)
        .with_context(|| format!("creating {}", pi_dir.display()))?;

    let target = pi_dir.join("models.json");
    let mut backup_path = None;

    let mut root: Value = if target.exists() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let bak = pi_dir.join(format!("models.json.gallop-bak-{ts}"));
        std::fs::copy(&target, &bak)
            .with_context(|| format!("backing up {} -> {}", target.display(), bak.display()))?;
        backup_path = Some(bak);

        let raw = std::fs::read_to_string(&target)
            .with_context(|| format!("reading {}", target.display()))?;
        serde_json::from_str(&raw).unwrap_or_else(|_| json!({}))
    } else {
        json!({
            "$schema": "https://pi.dev/schemas/models.schema.json"
        })
    };

    if !root.is_object() {
        root = json!({});
    }
    let Some(root_obj) = root.as_object_mut() else {
        anyhow::bail!("pi models.json root is not a JSON object");
    };
    if !root_obj.contains_key("$schema") {
        root_obj.insert(
            "$schema".to_string(),
            Value::String("https://pi.dev/schemas/models.schema.json".to_string()),
        );
    }

    let providers = root_obj
        .entry("providers")
        .or_insert_with(|| Value::Object(Map::new()));
    if !providers.is_object() {
        *providers = Value::Object(Map::new());
    }

    let base_url = format!("http://{}:{}/v1", cfg.bind_host, cfg.bind_port);
    let model_entries: Vec<Value> = if available_models.is_empty() {
        vec![json!({
            "id": "inkling-2-mini",
            "name": "Inkling 2 Mini (Gallop M2 Max Local)",
            "reasoning": true,
            "contextWindow": cfg.max_context_tokens,
            "maxTokens": 16384
        })]
    } else {
        available_models
            .iter()
            .map(|m| {
                json!({
                    "id": m.id,
                    "name": format!("{} (Gallop M2 Max Local)", m.display_name),
                    "reasoning": true,
                    "contextWindow": cfg.max_context_tokens.min(m.recommended_context),
                    "maxTokens": 16384
                })
            })
            .collect()
    };

    let gallop_provider = json!({
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": "gallop-local-private",
        "models": model_entries
    });

    let Some(providers_obj) = providers.as_object_mut() else {
        anyhow::bail!("pi models.json providers field is not a JSON object");
    };
    providers_obj.insert("gallop-local".to_string(), gallop_provider);

    let formatted = serde_json::to_string_pretty(&root)?;
    std::fs::write(&target, formatted)
        .with_context(|| format!("writing {}", target.display()))?;

    Ok(PiSyncOutcome {
        models_json_path: target,
        backup_path,
    })
}
