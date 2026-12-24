//! Strict `127.0.0.1` loopback OpenAI-compatible (`/v1/chat/completions`) AND
//! Anthropic Messages API-compatible (`/v1/messages`, `/v1/messages/count_tokens`)
//! HTTP/SSE server for Claude Code & Pi Coding Agent.

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use gallop_engine::{GallopRuntime, ParsedStreamEvent, PrefillReport, PreflightError};
use gallop_protocol::{
    build_anthropic_usage, map_finish_reason_to_anthropic, translate_anthropic_count_tokens,
    translate_anthropic_messages, AnthropicCountTokensRequest, AnthropicCountTokensResponse,
    AnthropicMessageResponse, AnthropicMessagesRequest, AnthropicResponseBlock, ChatChoice,
    ChatChunkChoice, ChatChunkDelta, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatResponseMessage, ModelCard, ModelListResponse,
    PromptTokensDetails, ToolCall, ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta,
    UsageStats,
};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub runtime: Arc<GallopRuntime>,
}

/// Maximum HTTP request body size (64 MiB) to accommodate 256K-token Pi Agent sessions
/// (axum's default 2 MiB body limit rejects large multi-turn tool-result transcripts).
const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

pub fn build_router(runtime: Arc<GallopRuntime>) -> Router {
    let state = AppState { runtime };
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        // Anthropic Messages API routes for Claude Code
        .route("/v1/messages", post(anthropic_messages_handler))
        .route("/messages", post(anthropic_messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic_count_tokens_handler),
        )
        .route(
            "/messages/count_tokens",
            post(anthropic_count_tokens_handler),
        )
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .layer(middleware::from_fn(security_guard_middleware))
        .layer(middleware::from_fn(panic_guard_middleware))
        .with_state(state)
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return true;
    }
    let bare = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        trimmed.split(':').next().unwrap_or("")
    };
    matches!(
        bare.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1"
    )
}

fn origin_is_allowed(origin: &str, allowlist_env: &str) -> bool {
    if allowlist_env.trim().is_empty() {
        return false;
    }
    let o = origin.trim();
    allowlist_env
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|allowed| allowed == "*" || allowed.eq_ignore_ascii_case(o))
}

fn extract_provided_api_key(req: &Request) -> Option<&str> {
    if let Some(auth) = req.headers().get(header::AUTHORIZATION) {
        if let Ok(s) = auth.to_str() {
            if let Some(token) = s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")) {
                return Some(token.trim());
            }
        }
    }
    req.headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
}

/// Hardens loopback HTTP server against DNS rebinding, cross-origin browser requests,
/// and optional API-key enforcement (`GALLOP_API_KEY`, `GALLOP_ALLOWED_ORIGINS`).
async fn security_guard_middleware(req: Request, next: Next) -> Response {
    if let Some(host_val) = req.headers().get(header::HOST) {
        let host_str = host_val.to_str().unwrap_or("");
        if !is_loopback_host(host_str) {
            warn!(host = %host_str, "Rejected non-loopback Host header (DNS rebinding guard)");
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({
                    "error": {
                        "message": format!("Forbidden Host header '{host_str}': loopback only"),
                        "type": "forbidden_host"
                    }
                })),
            )
                .into_response();
        }
    }

    if let Some(origin_val) = req.headers().get(header::ORIGIN) {
        let origin_str = origin_val.to_str().unwrap_or("");
        let allowlist = std::env::var("GALLOP_ALLOWED_ORIGINS").unwrap_or_default();
        if !origin_is_allowed(origin_str, &allowlist) {
            warn!(origin = %origin_str, "Rejected cross-origin request");
            return (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({
                    "error": {
                        "message": format!("Forbidden Origin '{origin_str}'"),
                        "type": "forbidden_origin"
                    }
                })),
            )
                .into_response();
        }
    }

    let path = req.uri().path();
    let requires_auth = path != "/health";
    if requires_auth {
        if let Ok(expected_key) = std::env::var("GALLOP_API_KEY") {
            let expected = expected_key.trim();
            if !expected.is_empty() {
                let provided = extract_provided_api_key(&req).unwrap_or("");
                if provided != expected {
                    warn!(path = %path, "Rejected unauthorized request (invalid API key)");
                    return (
                        StatusCode::UNAUTHORIZED,
                        Json(serde_json::json!({
                            "error": {
                                "message": "Invalid or missing API key",
                                "type": "authentication_error"
                            }
                        })),
                    )
                        .into_response();
                }
            }
        }
    }

    next.run(req).await
}

/// Catches synchronous panics inside request handling so `gallopd` never crashes
/// and instead returns HTTP 500 JSON (requires `panic = "unwind"`).
async fn panic_guard_middleware(req: Request, next: Next) -> Response {
    let fut = next.run(req);
    let task = tokio::spawn(fut);
    match task.await {
        Ok(resp) => resp,
        Err(join_err) => {
            warn!(error = %join_err, "Caught panic/abort in HTTP handler task");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "error": {
                        "message": "Internal server error (recovered from handler panic)",
                        "type": "server_error"
                    }
                })),
            )
                .into_response()
        }
    }
}

async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    Json(state.runtime.telemetry())
}

async fn models_handler(State(state): State<AppState>) -> impl IntoResponse {
    let snap = state.runtime.telemetry();
    let now = unix_now();
    let data: Vec<ModelCard> = if snap.available_models.is_empty() {
        let fallback_id = if snap.active_model_id.is_empty() {
            "inkling-2-mini".to_string()
        } else {
            snap.active_model_id.clone()
        };
        vec![ModelCard {
            id: fallback_id,
            object: "model".into(),
            created: now,
            owned_by: "gallop-local".into(),
            context_window: snap.config.max_context_tokens,
        }]
    } else {
        snap.available_models
            .iter()
            .map(|m| ModelCard {
                id: m.id.clone(),
                object: "model".into(),
                created: now,
                owned_by: match m.architecture {
                    gallop_protocol::ModelArchitecture::Inkling2Mini => {
                        "thinkingmachines-local".into()
                    }
                    gallop_protocol::ModelArchitecture::Qwen4Moe => "qwen-local".into(),
                    gallop_protocol::ModelArchitecture::MuseGlimmer15 => {
                        "muse-glimmer-local".into()
                    }
                },
                context_window: snap.config.max_context_tokens.min(m.recommended_context),
            })
            .collect()
    };
    let resp = ModelListResponse {
        object: "list".into(),
        data,
    };
    Json(resp)
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Response {
    let req: ChatCompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            warn!("Rejected /v1/chat/completions payload ({} bytes): {e}", body.len());
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": {
                        "message": format!("Invalid chat completion request: {e}"),
                        "type": "invalid_request_error"
                    }
                })),
            )
                .into_response();
        }
    };

    let is_stream = req.stream.unwrap_or(false);
    let completion_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created = unix_now();
    let active_id = state.runtime.telemetry().active_model_id;
    let model_name = if req.model.is_empty() {
        if active_id.is_empty() {
            "inkling-2-mini".to_string()
        } else {
            active_id
        }
    } else {
        req.model.clone()
    };

    info!(
        id = %completion_id,
        model = %model_name,
        stream = is_stream,
        messages = req.messages.len(),
        tools = req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
        reasoning_effort = ?req.reasoning_effort,
        temperature = ?req.temperature,
        max_tokens = ?req.max_completion_tokens.or(req.max_tokens),
        "Incoming /v1/chat/completions"
    );

    // Seamless on-demand model hot-swap if `req.model` selects a different discovered local model!
    {
        let rt = state.runtime.clone();
        let req_model = model_name.clone();
        match tokio::task::spawn_blocking(move || rt.ensure_model_for_request(&req_model)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                warn!(id = %completion_id, model = %model_name, error = %e, "Failed switching local model");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "error": {
                            "message": format!("Failed switching to local model '{model_name}': {e:#}"),
                            "type": "server_error",
                            "code": "model_load_failed"
                        }
                    })),
                )
                    .into_response();
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({
                        "error": {
                            "message": format!("Model switch task failed: {e}"),
                            "type": "server_error"
                        }
                    })),
                )
                    .into_response();
            }
        }
    }

    // Lock-free preflight BEFORE opening SSE stream: returns true OpenAI HTTP 400
    // `context_length_exceeded` (triggering Pi Agent auto-compaction!) or HTTP 503 if busy.
    if let Err(pf_err) = state.runtime.preflight_validate_request(&req) {
        let (status, payload) = match pf_err {
            PreflightError::ContextLengthExceeded {
                prompt_tokens,
                max_context_tokens,
            } => {
                warn!(
                    id = %completion_id,
                    prompt_tokens,
                    max_context_tokens,
                    "Rejected oversized prompt with HTTP 400 context_length_exceeded"
                );
                (
                    StatusCode::BAD_REQUEST,
                    serde_json::json!({
                        "error": {
                            "message": format!(
                                "This model's maximum context length is {} tokens. However, your messages resulted in {} tokens. Please reduce the length of the messages.",
                                max_context_tokens, prompt_tokens
                            ),
                            "type": "invalid_request_error",
                            "param": "messages",
                            "code": "context_length_exceeded"
                        }
                    }),
                )
            }
            PreflightError::EmptyPrompt => (
                StatusCode::BAD_REQUEST,
                serde_json::json!({
                    "error": {
                        "message": "Prompt tokenized to zero tokens.",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "empty_prompt"
                    }
                }),
            ),
            PreflightError::Tokenize(e) => (
                StatusCode::BAD_REQUEST,
                serde_json::json!({
                    "error": {
                        "message": format!("Tokenization failed: {e}"),
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "invalid_prompt"
                    }
                }),
            ),
            PreflightError::ModelNotLoaded => (
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({
                    "error": {
                        "message": "Model is not loaded yet. Please wait for Gallop engine initialization.",
                        "type": "server_error",
                        "code": "model_not_loaded"
                    }
                }),
            ),
            PreflightError::ServerBusy { queued, max_queued } => {
                warn!(
                    id = %completion_id,
                    queued,
                    max_queued,
                    "Rejected request with HTTP 503 server_busy"
                );
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    serde_json::json!({
                        "error": {
                            "message": format!(
                                "Gallop local inference queue is full ({queued}/{max_queued} pending requests). Retry shortly."
                            ),
                            "type": "server_error",
                            "code": "server_busy"
                        }
                    }),
                )
            }
        };
        return (status, Json(payload)).into_response();
    }

    if is_stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let rt = state.runtime.clone();

        tokio::task::spawn_blocking(move || {
            // Initial role delta
            let first = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk".into(),
                created,
                model: model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatChunkDelta {
                        role: Some("assistant".into()),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Ok(data) = serde_json::to_string(&first) {
                let _ = tx.blocking_send(Ok(Event::default().data(data)));
            }

            let tx_events = tx.clone();
            let tx_cancel = tx.clone();
            let res = rt.generate_chat(
                &req,
                |ev| {
                    let delta = match ev {
                        ParsedStreamEvent::ReasoningDelta(r) => ChatChunkDelta {
                            reasoning_content: Some(r),
                            ..Default::default()
                        },
                        ParsedStreamEvent::ContentDelta(c) => ChatChunkDelta {
                            content: Some(c),
                            ..Default::default()
                        },
                        ParsedStreamEvent::ToolCall {
                            index,
                            id,
                            name,
                            arguments,
                        } => ChatChunkDelta {
                            tool_calls: Some(vec![ToolCallDelta {
                                index,
                                id: Some(id),
                                kind: Some("function".into()),
                                function: ToolCallFunctionDelta {
                                    name: Some(name),
                                    arguments: Some(arguments),
                                },
                            }]),
                            ..Default::default()
                        },
                        ParsedStreamEvent::EndSampling => return,
                    };
                    let chunk = ChatCompletionChunk {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk".into(),
                        created,
                        model: model_name.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta,
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if let Ok(data) = serde_json::to_string(&chunk) {
                        let _ = tx_events.blocking_send(Ok(Event::default().data(data)));
                    }
                },
                || tx_cancel.is_closed(),
            );

            match res {
                Ok(summary) => {
                    info!(
                        id = %completion_id,
                        prompt_tokens = summary.prompt_tokens,
                        cached_tokens = summary.cached_prompt_tokens,
                        completion_tokens = summary.completion_tokens,
                        finish_reason = %summary.finish_reason,
                        "Completed streaming /v1/chat/completions"
                    );
                    let final_chunk = ChatCompletionChunk {
                        id: completion_id,
                        object: "chat.completion.chunk".into(),
                        created,
                        model: model_name,
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatChunkDelta::default(),
                            finish_reason: Some(summary.finish_reason),
                        }],
                        usage: Some(UsageStats {
                            prompt_tokens: summary.prompt_tokens,
                            completion_tokens: summary.completion_tokens,
                            total_tokens: summary.prompt_tokens + summary.completion_tokens,
                            prompt_tokens_details: Some(PromptTokensDetails {
                                cached_tokens: summary.cached_prompt_tokens,
                            }),
                        }),
                    };
                    if let Ok(data) = serde_json::to_string(&final_chunk) {
                        let _ = tx.blocking_send(Ok(Event::default().data(data)));
                    }
                }
                Err(e) => {
                    warn!(id = %completion_id, error = %format!("{e:#}"), "Streaming /v1/chat/completions ended with error");
                    let err_json = serde_json::json!({ "error": { "message": format!("{e:#}") } });
                    let _ = tx.blocking_send(Ok(Event::default().data(err_json.to_string())));
                }
            }
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]")));
        });

        let stream = ReceiverStream::new(rx).map(|item| item);
        Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(5)))
            .into_response()
    } else {
        let rt = state.runtime.clone();
        let req_id = completion_id.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut tool_calls = Vec::new();
            let summary = rt.generate_chat(
                &req,
                |ev| match ev {
                    ParsedStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ParsedStreamEvent::ContentDelta(c) => content.push_str(&c),
                    ParsedStreamEvent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => tool_calls.push(ToolCall {
                        id,
                        kind: "function".into(),
                        function: ToolCallFunction { name, arguments },
                    }),
                    ParsedStreamEvent::EndSampling => {}
                },
                || false,
            )?;
            info!(
                id = %req_id,
                prompt_tokens = summary.prompt_tokens,
                cached_tokens = summary.cached_prompt_tokens,
                completion_tokens = summary.completion_tokens,
                finish_reason = %summary.finish_reason,
                "Completed /v1/chat/completions"
            );
            Ok::<_, anyhow::Error>((content, reasoning, tool_calls, summary))
        })
        .await;

        match res {
            Ok(Ok((content, reasoning, tool_calls, summary))) => {
                let resp = ChatCompletionResponse {
                    id: completion_id,
                    object: "chat.completion".into(),
                    created,
                    model: model_name,
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatResponseMessage {
                            role: "assistant".into(),
                            content: if content.is_empty() && !tool_calls.is_empty() {
                                None
                            } else {
                                Some(content)
                            },
                            reasoning_content: if reasoning.is_empty() {
                                None
                            } else {
                                Some(reasoning)
                            },
                            tool_calls: if tool_calls.is_empty() {
                                None
                            } else {
                                Some(tool_calls)
                            },
                        },
                        finish_reason: summary.finish_reason,
                    }],
                    usage: UsageStats {
                        prompt_tokens: summary.prompt_tokens,
                        completion_tokens: summary.completion_tokens,
                        total_tokens: summary.prompt_tokens + summary.completion_tokens,
                        prompt_tokens_details: Some(PromptTokensDetails {
                            cached_tokens: summary.cached_prompt_tokens,
                        }),
                    },
                };
                Json(resp).into_response()
            }
            Ok(Err(e)) => (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": { "message": format!("{e:#}") } })),
            )
                .into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": { "message": format!("worker panic: {e}") } })),
            )
                .into_response(),
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// =============================================================================
// Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`) for Claude Code
// =============================================================================

fn anthropic_error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(serde_json::json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into()
            }
        })),
    )
        .into_response()
}

fn normalize_anthropic_tool_id(raw: &str) -> String {
    if raw.starts_with("toolu_") {
        raw.to_string()
    } else {
        let suffix = raw.trim_start_matches("call_");
        if suffix.is_empty() {
            format!("toolu_{}", &Uuid::new_v4().simple().to_string()[..16])
        } else {
            format!("toolu_{suffix}")
        }
    }
}

fn sanitize_tool_json_object(raw: &str) -> (String, serde_json::Value) {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(v @ serde_json::Value::Object(_)) => {
            let s = serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_string());
            (s, v)
        }
        _ => ("{}".to_string(), serde_json::json!({})),
    }
}

fn send_anthropic_sse(tx: &mpsc::Sender<Result<Event, Infallible>>, event_name: &str, payload: &serde_json::Value) {
    if let Ok(data) = serde_json::to_string(payload) {
        let _ = tx.blocking_send(Ok(Event::default().event(event_name).data(data)));
    }
}

/// Lock-free exact token counting endpoint (`POST /v1/messages/count_tokens`).
/// Claude Code queries this to display context usage and decide when to run `/compact`.
async fn anthropic_count_tokens_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Response {
    let req: AnthropicCountTokensRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            warn!("Rejected /v1/messages/count_tokens ({} bytes): {e}", body.len());
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Invalid count_tokens request: {e}"),
            );
        }
    };

    let chat_req = translate_anthropic_count_tokens(&req);
    match state.runtime.count_prompt_tokens(&chat_req) {
        Ok(input_tokens) => Json(AnthropicCountTokensResponse { input_tokens }).into_response(),
        Err(PreflightError::ModelNotLoaded) => anthropic_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "Local Gallop model is not loaded yet.",
        ),
        Err(PreflightError::Tokenize(e)) => anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Tokenization failed: {e}"),
        ),
        Err(_) => Json(AnthropicCountTokensResponse { input_tokens: 0 }).into_response(),
    }
}

/// Official Anthropic Messages API handler (`POST /v1/messages`) tailored for Claude Code.
async fn anthropic_messages_handler(
    State(state): State<AppState>,
    body: Bytes,
) -> Response {
    let req: AnthropicMessagesRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            warn!("Rejected /v1/messages payload ({} bytes): {e}", body.len());
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Invalid Anthropic messages request: {e}"),
            );
        }
    };

    let msg_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..24]);
    let is_stream = req.stream.unwrap_or(false);
    let translated = translate_anthropic_messages(&req);
    let chat_req = translated.chat_req;
    let is_aux = translated.is_auxiliary_helper;

    let active_id = state.runtime.telemetry().active_model_id;
    let requested_model = if req.model.is_empty() {
        if active_id.is_empty() {
            "qwen4-35b-a3b".to_string()
        } else {
            active_id.clone()
        }
    } else {
        req.model.clone()
    };

    info!(
        id = %msg_id,
        model = %requested_model,
        stream = is_stream,
        messages = req.messages.len(),
        tools = req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
        max_tokens = req.max_tokens,
        aux_fast_path = is_aux,
        thinking = ?req.thinking.as_ref().map(|t| t.kind.as_str()),
        "Incoming /v1/messages (Claude Code)"
    );

    // Seamless model resolution:
    // - Claude aliases (`claude-sonnet-*`, `claude-haiku-*`, `claude-opus-*`, `auto[1m]`) stay on active local model (0ms)
    // - Explicit local model IDs hot-swap cleanly if needed
    {
        let rt = state.runtime.clone();
        let req_model = requested_model.clone();
        match tokio::task::spawn_blocking(move || rt.ensure_model_for_request(&req_model)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                warn!(id = %msg_id, model = %requested_model, error = %e, "Failed switching local model");
                return anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    format!("Failed switching to local model '{requested_model}': {e:#}"),
                );
            }
            Err(e) => {
                return anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    format!("Model switch task failed: {e}"),
                );
            }
        }
    }

    // Lock-free preflight BEFORE opening SSE stream.
    // Returns exact Anthropic error wording (`prompt is too long: X tokens > Y maximum`)
    // so Claude Code automatically triggers `/compact`, and HTTP 529 `overloaded_error` when busy!
    if let Err(pf_err) = state.runtime.preflight_validate_request(&chat_req) {
        return match pf_err {
            PreflightError::ContextLengthExceeded {
                prompt_tokens,
                max_context_tokens,
            } => {
                warn!(
                    id = %msg_id,
                    prompt_tokens,
                    max_context_tokens,
                    "Rejected oversized Claude Code prompt with HTTP 400"
                );
                anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!(
                        "prompt is too long: {prompt_tokens} tokens > {max_context_tokens} maximum"
                    ),
                )
            }
            PreflightError::EmptyPrompt => anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "messages: prompt tokenized to zero tokens",
            ),
            PreflightError::Tokenize(e) => anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("Tokenization failed: {e}"),
            ),
            PreflightError::ModelNotLoaded => anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "Local Gallop model is not loaded yet. Wait for initialization.",
            ),
            PreflightError::ServerBusy { queued, max_queued } => {
                warn!(id = %msg_id, queued, max_queued, "Returning HTTP 529 overloaded_error");
                anthropic_error_response(
                    StatusCode::from_u16(529).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
                    "overloaded_error",
                    format!(
                        "Gallop local inference queue is full ({queued}/{max_queued} pending requests). Retry shortly."
                    ),
                )
            }
        };
    }

    if is_stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);
        let rt = state.runtime.clone();
        let resp_model = requested_model.clone();
        let stream_msg_id = msg_id.clone();

        tokio::task::spawn_blocking(move || {
            // Immediate ping flushes HTTP 200 SSE headers right away while cold prefill runs
            send_anthropic_sse(&tx, "ping", &serde_json::json!({ "type": "ping" }));

            let message_started = std::cell::Cell::new(false);
            let mut next_block_idx: usize = 0;
            // Currently open streaming block: (block_index, "thinking" | "text")
            let mut open_block: Option<(usize, &'static str)> = None;

            let emit_message_start = |tx: &mpsc::Sender<Result<Event, Infallible>>,
                                      report: PrefillReport| {
                let usage = build_anthropic_usage(
                    report.prompt_tokens,
                    report.cached_prompt_tokens,
                    0,
                    report.created_cache_tokens,
                );
                let payload = serde_json::json!({
                    "type": "message_start",
                    "message": {
                        "id": stream_msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": resp_model,
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": usage,
                    }
                });
                send_anthropic_sse(tx, "message_start", &payload);
            };

            let close_open_block = |tx: &mpsc::Sender<Result<Event, Infallible>>,
                                    open_block: &mut Option<(usize, &'static str)>| {
                if let Some((idx, kind)) = open_block.take() {
                    if kind == "thinking" {
                        let sig = format!(
                            "gallop_sig_v1_{}",
                            &Uuid::new_v4().simple().to_string()[..16]
                        );
                        send_anthropic_sse(
                            tx,
                            "content_block_delta",
                            &serde_json::json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": sig
                                }
                            }),
                        );
                    }
                    send_anthropic_sse(
                        tx,
                        "content_block_stop",
                        &serde_json::json!({
                            "type": "content_block_stop",
                            "index": idx
                        }),
                    );
                }
            };

            let tx_prefill = tx.clone();
            let tx_events = tx.clone();
            let tx_cancel = tx.clone();
            let res = rt.generate_chat_with_hooks(
                &chat_req,
                |report| {
                    if !message_started.get() {
                        emit_message_start(&tx_prefill, report);
                        message_started.set(true);
                    }
                },
                |ev| {
                    if !message_started.get() {
                        emit_message_start(
                            &tx_events,
                            PrefillReport {
                                prompt_tokens: 0,
                                cached_prompt_tokens: 0,
                                created_cache_tokens: 0,
                            },
                        );
                        message_started.set(true);
                    }
                    match ev {
                        ParsedStreamEvent::ReasoningDelta(r) => {
                            if r.is_empty() {
                                return;
                            }
                            let idx = match open_block {
                                Some((i, "thinking")) => i,
                                _ => {
                                    close_open_block(&tx_events, &mut open_block);
                                    let i = next_block_idx;
                                    next_block_idx += 1;
                                    send_anthropic_sse(
                                        &tx_events,
                                        "content_block_start",
                                        &serde_json::json!({
                                            "type": "content_block_start",
                                            "index": i,
                                            "content_block": {
                                                "type": "thinking",
                                                "thinking": ""
                                            }
                                        }),
                                    );
                                    open_block = Some((i, "thinking"));
                                    i
                                }
                            };
                            send_anthropic_sse(
                                &tx_events,
                                "content_block_delta",
                                &serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "thinking_delta",
                                        "thinking": r
                                    }
                                }),
                            );
                        }
                        ParsedStreamEvent::ContentDelta(c) => {
                            if c.is_empty() {
                                return;
                            }
                            let idx = match open_block {
                                Some((i, "text")) => i,
                                _ => {
                                    close_open_block(&tx_events, &mut open_block);
                                    let i = next_block_idx;
                                    next_block_idx += 1;
                                    send_anthropic_sse(
                                        &tx_events,
                                        "content_block_start",
                                        &serde_json::json!({
                                            "type": "content_block_start",
                                            "index": i,
                                            "content_block": {
                                                "type": "text",
                                                "text": ""
                                            }
                                        }),
                                    );
                                    open_block = Some((i, "text"));
                                    i
                                }
                            };
                            send_anthropic_sse(
                                &tx_events,
                                "content_block_delta",
                                &serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "text_delta",
                                        "text": c
                                    }
                                }),
                            );
                        }
                        ParsedStreamEvent::ToolCall {
                            id,
                            name,
                            arguments,
                            ..
                        } => {
                            close_open_block(&tx_events, &mut open_block);
                            let tool_id = normalize_anthropic_tool_id(&id);
                            let (args_json, _) = sanitize_tool_json_object(&arguments);
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            send_anthropic_sse(
                                &tx_events,
                                "content_block_start",
                                &serde_json::json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tool_id,
                                        "name": name,
                                        "input": {}
                                    }
                                }),
                            );
                            // Stream JSON arguments in UTF-8 safe chunks via `input_json_delta`
                            if !args_json.is_empty() && args_json != "{}" {
                                let bytes = args_json.as_bytes();
                                let mut start = 0usize;
                                while start < bytes.len() {
                                    let mut end = (start + 512).min(bytes.len());
                                    while end < bytes.len() && !args_json.is_char_boundary(end) {
                                        end -= 1;
                                    }
                                    if end <= start {
                                        end = bytes.len();
                                    }
                                    let piece = &args_json[start..end];
                                    send_anthropic_sse(
                                        &tx_events,
                                        "content_block_delta",
                                        &serde_json::json!({
                                            "type": "content_block_delta",
                                            "index": idx,
                                            "delta": {
                                                "type": "input_json_delta",
                                                "partial_json": piece
                                            }
                                        }),
                                    );
                                    start = end;
                                }
                            }
                            send_anthropic_sse(
                                &tx_events,
                                "content_block_stop",
                                &serde_json::json!({
                                    "type": "content_block_stop",
                                    "index": idx
                                }),
                            );
                        }
                        ParsedStreamEvent::EndSampling => {}
                    }
                },
                || tx_cancel.is_closed(),
            );

            match res {
                Ok(summary) => {
                    if !message_started.get() {
                        emit_message_start(
                            &tx,
                            PrefillReport {
                                prompt_tokens: summary.prompt_tokens,
                                cached_prompt_tokens: summary.cached_prompt_tokens,
                                created_cache_tokens: summary.created_cache_tokens,
                            },
                        );
                    }
                    close_open_block(&tx, &mut open_block);
                    let stop_reason = map_finish_reason_to_anthropic(&summary.finish_reason);
                    info!(
                        id = %msg_id,
                        prompt_tokens = summary.prompt_tokens,
                        cached_tokens = summary.cached_prompt_tokens,
                        created_cache = summary.created_cache_tokens,
                        output_tokens = summary.completion_tokens,
                        stop_reason,
                        "Completed streaming /v1/messages (Claude Code)"
                    );
                    send_anthropic_sse(
                        &tx,
                        "message_delta",
                        &serde_json::json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": summary.matched_stop_sequence,
                            },
                            "usage": {
                                "output_tokens": summary.completion_tokens
                            }
                        }),
                    );
                    send_anthropic_sse(
                        &tx,
                        "message_stop",
                        &serde_json::json!({ "type": "message_stop" }),
                    );
                }
                Err(e) => {
                    warn!(id = %msg_id, error = %format!("{e:#}"), "Streaming /v1/messages ended with error");
                    send_anthropic_sse(
                        &tx,
                        "error",
                        &serde_json::json!({
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": format!("{e:#}")
                            }
                        }),
                    );
                }
            }
        });

        let stream = ReceiverStream::new(rx).map(|item| item);
        Sse::new(stream)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(3))
                    .event(Event::default().event("ping").data("{\"type\":\"ping\"}")),
            )
            .into_response()
    } else {
        let rt = state.runtime.clone();
        let req_id = msg_id.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut thinking = String::new();
            let mut text = String::new();
            let mut tool_blocks: Vec<AnthropicResponseBlock> = Vec::new();
            let summary = rt.generate_chat(
                &chat_req,
                |ev| match ev {
                    ParsedStreamEvent::ReasoningDelta(r) => thinking.push_str(&r),
                    ParsedStreamEvent::ContentDelta(c) => text.push_str(&c),
                    ParsedStreamEvent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        let tool_id = normalize_anthropic_tool_id(&id);
                        let (_, input) = sanitize_tool_json_object(&arguments);
                        tool_blocks.push(AnthropicResponseBlock::ToolUse {
                            id: tool_id,
                            name,
                            input,
                        });
                    }
                    ParsedStreamEvent::EndSampling => {}
                },
                || false,
            )?;
            info!(
                id = %req_id,
                prompt_tokens = summary.prompt_tokens,
                cached_tokens = summary.cached_prompt_tokens,
                output_tokens = summary.completion_tokens,
                finish_reason = %summary.finish_reason,
                "Completed /v1/messages (Claude Code)"
            );
            Ok::<_, anyhow::Error>((thinking, text, tool_blocks, summary))
        })
        .await;

        match res {
            Ok(Ok((thinking, text, tool_blocks, summary))) => {
                let mut content: Vec<AnthropicResponseBlock> = Vec::new();
                if !thinking.is_empty() {
                    content.push(AnthropicResponseBlock::Thinking {
                        thinking,
                        signature: format!(
                            "gallop_sig_v1_{}",
                            &Uuid::new_v4().simple().to_string()[..16]
                        ),
                    });
                }
                if !text.is_empty() || tool_blocks.is_empty() {
                    content.push(AnthropicResponseBlock::Text { text });
                }
                content.extend(tool_blocks);
                let usage = build_anthropic_usage(
                    summary.prompt_tokens,
                    summary.cached_prompt_tokens,
                    summary.completion_tokens,
                    summary.created_cache_tokens,
                );
                let resp = AnthropicMessageResponse {
                    id: msg_id,
                    kind: "message".to_string(),
                    role: "assistant".to_string(),
                    content,
                    model: requested_model,
                    stop_reason: Some(map_finish_reason_to_anthropic(&summary.finish_reason).to_string()),
                    stop_sequence: summary.matched_stop_sequence,
                    usage,
                };
                Json(resp).into_response()
            }
            Ok(Err(e)) => anthropic_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                format!("{e:#}"),
            ),
            Err(e) => anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                format!("worker panic: {e}"),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_loopback_host() {
        assert!(is_loopback_host("127.0.0.1:11435"));
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost:11435"));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(is_loopback_host("[::1]:11435"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("evil.com"));
        assert!(!is_loopback_host("evil.com:11435"));
        assert!(!is_loopback_host("192.168.1.5:11435"));
        assert!(!is_loopback_host("127.0.0.1.evil.com"));
    }

    #[test]
    fn test_origin_allowlist() {
        assert!(!origin_is_allowed("https://evil.example", ""));
        assert!(!origin_is_allowed("https://evil.example", "https://trusted.local"));
        assert!(origin_is_allowed(
            "https://trusted.local",
            "https://other.local, https://trusted.local"
        ));
        assert!(origin_is_allowed("https://any.local", "*"));
    }
}
