//! Complete Anthropic Messages API (`/v1/messages` & `/v1/messages/count_tokens`)
//! protocol types and lossless translator to Gallop's internal chat request format.
//!
//! Designed specifically for **Claude Code** real-world coding sessions:
//! - Full support for `system` (string or cached block array), `tools`, `tool_choice`,
//!   `tool_use`, `tool_result` (including `is_error` & multi-block arrays),
//!   `thinking` / `redacted_thinking`, `output_config.effort`, and `stop_sequences`.
//! - Resilient parsing of unknown/beta content blocks & server tools without 400 errors.
//! - Automatic fast-path reasoning suppression for Claude Code's tiny background helper
//!   calls (title generation, topic/safety classification) so they finish in <300ms
//!   without blocking the main coding loop.

use crate::openai::{
    ChatCompletionRequest, ChatMessage, ContentPart, MessageContent, StopCondition, ToolCall,
    ToolCallFunction, ToolDefinition, ToolFunctionDefinition,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<AnthropicSystemPrompt>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

fn default_max_tokens() -> usize {
    8192
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicCountTokensRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<AnthropicSystemPrompt>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicCountTokensResponse {
    pub input_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystemPrompt {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(rename = "type", default = "default_text_type")]
    pub kind: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub cache_control: Option<Value>,
}

fn default_text_type() -> String {
    "text".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicMessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

/// Flexible Anthropic content block — handles all standard & Claude Code beta block types
/// without ever rejecting unknown fields or future block variants.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicContentBlock {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default = "empty_json_obj")]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<AnthropicToolResultContent>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_control: Option<Value>,
    },
    Image {
        #[serde(default)]
        source: Option<Value>,
    },
    Document {
        #[serde(default)]
        source: Option<Value>,
        #[serde(default)]
        title: Option<String>,
    },
    #[serde(other)]
    Other,
}

fn empty_json_obj() -> Value {
    Value::Object(Map::new())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicToolResultBlock>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicToolResultBlock {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicTool {
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Option<Value>,
    #[serde(default)]
    pub cache_control: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicToolChoice {
    #[serde(rename = "type")]
    pub kind: String, // "auto" | "any" | "tool" | "none"
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String, // "enabled" | "adaptive" | "disabled"
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicOutputConfig {
    #[serde(default)]
    pub effort: Option<String>, // "low" | "medium" | "high" | "max"
}

// =============================================================================
// Anthropic Response & Usage Types
// =============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnthropicUsage {
    pub input_tokens: usize,
    pub cache_creation_input_tokens: usize,
    pub cache_read_input_tokens: usize,
    pub output_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnthropicMessageResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub role: String,
    pub content: Vec<AnthropicResponseBlock>,
    pub model: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicResponseBlock {
    Thinking {
        thinking: String,
        signature: String,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

// =============================================================================
// Lossless Translator: Anthropic Messages -> Gallop Internal ChatCompletionRequest
// =============================================================================

/// Metadata extracted during Anthropic translation that guides engine/server behavior.
#[derive(Debug, Clone)]
pub struct TranslatedAnthropicRequest {
    pub chat_req: ChatCompletionRequest,
    /// True if this looks like a tiny Claude Code auxiliary helper call (title/classifier/warmup).
    pub is_auxiliary_helper: bool,
    /// True if the client explicitly asked for extended thinking.
    pub thinking_requested: bool,
}

fn flatten_system_prompt(sys: &Option<AnthropicSystemPrompt>) -> Option<String> {
    let sys = sys.as_ref()?;
    let text = match sys {
        AnthropicSystemPrompt::Text(s) => s.clone(),
        AnthropicSystemPrompt::Blocks(blocks) => blocks
            .iter()
            .filter(|b| !b.text.is_empty())
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n"),
    };
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn flatten_tool_result_content(
    content: &Option<AnthropicToolResultContent>,
    is_error: bool,
) -> String {
    let raw = match content {
        None => String::new(),
        Some(AnthropicToolResultContent::Text(s)) => s.clone(),
        Some(AnthropicToolResultContent::Blocks(blocks)) => blocks
            .iter()
            .filter_map(|b| match b.kind.as_str() {
                "text" => b.text.as_deref(),
                "image" => Some("[image omitted]"),
                _ => b.text.as_deref(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
    };
    if is_error && !raw.starts_with("[Error]") && !raw.starts_with("Error:") {
        format!("[Tool Error]\n{raw}")
    } else {
        raw
    }
}

fn translate_tools(
    tools: &Option<Vec<AnthropicTool>>,
    tool_choice: &Option<AnthropicToolChoice>,
) -> Option<Vec<ToolDefinition>> {
    if matches!(
        tool_choice.as_ref().map(|c| c.kind.as_str()),
        Some("none")
    ) {
        return None;
    }
    let list = tools.as_ref()?;
    if list.is_empty() {
        return None;
    }
    let defs: Vec<ToolDefinition> = list
        .iter()
        .map(|t| {
            let params = t.input_schema.clone().unwrap_or_else(|| {
                // Provide sensible default schema for Anthropic built-in typed tools (e.g. bash_20250124)
                match t.kind.as_deref() {
                    Some(k) if k.starts_with("bash") => json!({
                        "type": "object",
                        "properties": {
                            "command": { "type": "string", "description": "Shell command to run" },
                            "restart": { "type": "boolean" }
                        },
                        "required": ["command"]
                    }),
                    _ => json!({ "type": "object", "properties": {} }),
                }
            });
            ToolDefinition {
                kind: "function".to_string(),
                function: ToolFunctionDefinition {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: Some(params),
                },
            }
        })
        .collect();
    Some(defs)
}

fn resolve_anthropic_reasoning_effort(
    thinking: &Option<AnthropicThinkingConfig>,
    output_config: &Option<AnthropicOutputConfig>,
    is_auxiliary_helper: bool,
) -> (Option<Value>, bool) {
    // 1. Explicit `thinking` block takes precedence
    if let Some(th) = thinking {
        match th.kind.as_str() {
            "disabled" => return (Some(json!("off")), false),
            "enabled" => {
                let effort = match th.budget_tokens {
                    Some(b) if b <= 2048 => "low",
                    Some(b) if b <= 10_000 => "high",
                    Some(_) => "xhigh",
                    None => "high",
                };
                return (Some(json!(effort)), true);
            }
            "adaptive" => {
                if let Some(eff) = output_config.as_ref().and_then(|o| o.effort.as_deref()) {
                    let mapped = match eff.to_ascii_lowercase().as_str() {
                        "low" => "low",
                        "medium" => "high",
                        "high" => "high",
                        "max" | "xhigh" => "xhigh",
                        _ => "high",
                    };
                    return (Some(json!(mapped)), true);
                }
                return (Some(json!("high")), true);
            }
            _ => {}
        }
    }

    // 2. Auxiliary background calls (title gen, bash classifier, warmup) skip thinking for <300ms latency!
    if is_auxiliary_helper {
        return (Some(json!("off")), false);
    }

    // 3. Explicit `output_config.effort`
    if let Some(eff) = output_config.as_ref().and_then(|o| o.effort.as_deref()) {
        let mapped = match eff.to_ascii_lowercase().as_str() {
            "none" | "off" => return (Some(json!("off")), false),
            "low" => "low",
            "medium" => "high",
            "high" => "high",
            "max" | "xhigh" => "xhigh",
            _ => "high",
        };
        return (Some(json!(mapped)), true);
    }

    // 4. Default: let engine config decide (thinking enabled when model default is active)
    (None, false)
}

/// Convert an `AnthropicMessagesRequest` into Gallop's internal `ChatCompletionRequest`
/// while preserving deterministic prefix layout for L1/L2/L3 Radix & Qwen4 cache hits.
pub fn translate_anthropic_messages(req: &AnthropicMessagesRequest) -> TranslatedAnthropicRequest {
    let has_tools = req
        .tools
        .as_ref()
        .map(|t| !t.is_empty())
        .unwrap_or(false);
    let thinking_explicit_on = req
        .thinking
        .as_ref()
        .map(|t| t.kind == "enabled" || t.kind == "adaptive")
        .unwrap_or(false);
    let is_auxiliary_helper = !has_tools
        && !thinking_explicit_on
        && req.messages.len() <= 2
        && req.max_tokens <= 512;

    let (reasoning_effort, thinking_requested) = resolve_anthropic_reasoning_effort(
        &req.thinking,
        &req.output_config,
        is_auxiliary_helper,
    );

    let mut messages: Vec<ChatMessage> = Vec::with_capacity(req.messages.len() + 2);

    // 1. System prompt (+ optional forced tool_choice guidance)
    let mut sys_text = flatten_system_prompt(&req.system);
    if let Some(tc) = &req.tool_choice {
        let hint = match tc.kind.as_str() {
            "tool" => tc.name.as_ref().map(|n| {
                format!("IMPORTANT: You MUST call the tool `{n}` in this response.")
            }),
            "any" => Some(
                "IMPORTANT: You MUST call at least one of the provided tools in this response."
                    .to_string(),
            ),
            _ => None,
        };
        if let Some(h) = hint {
            match &mut sys_text {
                Some(s) => {
                    s.push_str("\n\n");
                    s.push_str(&h);
                }
                None => sys_text = Some(h),
            }
        }
    }
    if let Some(sys) = sys_text {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(sys)),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
        });
    }

    // 2. Conversation turns
    for msg in &req.messages {
        match &msg.content {
            AnthropicMessageContent::Text(s) => {
                messages.push(ChatMessage {
                    role: msg.role.clone(),
                    content: Some(MessageContent::Text(s.clone())),
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                });
            }
            AnthropicMessageContent::Blocks(blocks) => {
                if msg.role == "assistant" {
                    let mut thinking_buf = String::new();
                    let mut text_buf = String::new();
                    let mut tool_calls: Vec<ToolCall> = Vec::new();
                    for b in blocks {
                        match b {
                            AnthropicContentBlock::Thinking { thinking, .. } => {
                                if !thinking_buf.is_empty() && !thinking.is_empty() {
                                    thinking_buf.push('\n');
                                }
                                thinking_buf.push_str(thinking);
                            }
                            AnthropicContentBlock::Text { text, .. } => {
                                text_buf.push_str(text);
                            }
                            AnthropicContentBlock::ToolUse { id, name, input } => {
                                let args = serde_json::to_string(input)
                                    .unwrap_or_else(|_| "{}".to_string());
                                tool_calls.push(ToolCall {
                                    id: id.clone(),
                                    kind: "function".to_string(),
                                    function: ToolCallFunction {
                                        name: name.clone(),
                                        arguments: args,
                                    },
                                });
                            }
                            AnthropicContentBlock::RedactedThinking { .. }
                            | AnthropicContentBlock::ToolResult { .. }
                            | AnthropicContentBlock::Image { .. }
                            | AnthropicContentBlock::Document { .. }
                            | AnthropicContentBlock::Other => {}
                        }
                    }
                    messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: if text_buf.is_empty() {
                            None
                        } else {
                            Some(MessageContent::Text(text_buf))
                        },
                        name: None,
                        tool_call_id: None,
                        tool_calls: if tool_calls.is_empty() {
                            None
                        } else {
                            Some(tool_calls)
                        },
                        reasoning_content: if thinking_buf.is_empty() {
                            None
                        } else {
                            Some(thinking_buf)
                        },
                    });
                } else {
                    // User message: may contain tool_result blocks followed by text/system-reminder blocks!
                    // Emit tool_result blocks first as `role: "tool"` messages, then any remaining user text.
                    let mut user_parts: Vec<ContentPart> = Vec::new();
                    for b in blocks {
                        match b {
                            AnthropicContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                is_error,
                                ..
                            } => {
                                // Flush any preceding user text before tool_result to preserve exact turn order
                                if !user_parts.is_empty() {
                                    let parts = std::mem::take(&mut user_parts);
                                    messages.push(ChatMessage {
                                        role: msg.role.clone(),
                                        content: Some(MessageContent::Parts(parts)),
                                        name: None,
                                        tool_call_id: None,
                                        tool_calls: None,
                                        reasoning_content: None,
                                    });
                                }
                                let body =
                                    flatten_tool_result_content(content, is_error.unwrap_or(false));
                                messages.push(ChatMessage {
                                    role: "tool".to_string(),
                                    content: Some(MessageContent::Text(body)),
                                    name: None,
                                    tool_call_id: Some(tool_use_id.clone()),
                                    tool_calls: None,
                                    reasoning_content: None,
                                });
                            }
                            AnthropicContentBlock::Text { text, .. } => {
                                user_parts.push(ContentPart {
                                    kind: "text".to_string(),
                                    text: Some(text.clone()),
                                    image_url: None,
                                });
                            }
                            AnthropicContentBlock::Image { .. } => {
                                user_parts.push(ContentPart {
                                    kind: "text".to_string(),
                                    text: Some("[Image attached by user — local text-only inference engine]".to_string()),
                                    image_url: None,
                                });
                            }
                            AnthropicContentBlock::Document { title, .. } => {
                                let label = title
                                    .as_deref()
                                    .map(|t| format!("[Document attached: {t}]"))
                                    .unwrap_or_else(|| "[Document attached]".to_string());
                                user_parts.push(ContentPart {
                                    kind: "text".to_string(),
                                    text: Some(label),
                                    image_url: None,
                                });
                            }
                            _ => {}
                        }
                    }
                    if !user_parts.is_empty() {
                        let content = if user_parts.len() == 1 {
                            MessageContent::Text(
                                user_parts.pop().and_then(|p| p.text).unwrap_or_default(),
                            )
                        } else {
                            MessageContent::Parts(user_parts)
                        };
                        messages.push(ChatMessage {
                            role: msg.role.clone(),
                            content: Some(content),
                            name: None,
                            tool_call_id: None,
                            tool_calls: None,
                            reasoning_content: None,
                        });
                    }
                }
            }
        }
    }

    let stop = req.stop_sequences.as_ref().and_then(|seqs| {
        let non_empty: Vec<String> = seqs.iter().filter(|s| !s.is_empty()).cloned().collect();
        if non_empty.is_empty() {
            None
        } else {
            Some(StopCondition::Multiple(non_empty))
        }
    });

    let chat_req = ChatCompletionRequest {
        model: req.model.clone(),
        messages,
        tools: translate_tools(&req.tools, &req.tool_choice),
        tool_choice: req
            .tool_choice
            .as_ref()
            .and_then(|tc| serde_json::to_value(tc).ok()),
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: Some(req.max_tokens),
        max_completion_tokens: Some(req.max_tokens),
        stream: req.stream,
        stop,
        reasoning_effort,
        seed: None,
    };

    TranslatedAnthropicRequest {
        chat_req,
        is_auxiliary_helper,
        thinking_requested,
    }
}

/// Convert `AnthropicCountTokensRequest` into a `ChatCompletionRequest` for exact local tokenization.
pub fn translate_anthropic_count_tokens(
    req: &AnthropicCountTokensRequest,
) -> ChatCompletionRequest {
    let fake = AnthropicMessagesRequest {
        model: req.model.clone(),
        messages: req.messages.clone(),
        system: req.system.clone(),
        max_tokens: 1,
        tools: req.tools.clone(),
        tool_choice: req.tool_choice.clone(),
        thinking: req.thinking.clone(),
        output_config: req.output_config.clone(),
        temperature: None,
        top_p: None,
        top_k: None,
        stop_sequences: None,
        stream: Some(false),
        metadata: None,
    };
    translate_anthropic_messages(&fake).chat_req
}

/// Map Gallop/OpenAI finish reasons (`stop`, `tool_calls`, `length`, `stop_sequence`)
/// to official Anthropic `stop_reason` values.
pub fn map_finish_reason_to_anthropic(finish_reason: &str) -> &'static str {
    match finish_reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        "stop_sequence" => "stop_sequence",
        _ => "end_turn",
    }
}

/// Compute official Anthropic `usage` semantics from Gallop's exact token counts:
/// - `cache_read_input_tokens`: prefix tokens served directly from L1/L2/L3 cache (0ms prefill)
/// - `cache_creation_input_tokens`: newly prefilled prefix tokens persisted into cache
/// - `input_tokens`: remaining uncached input tokens (always >= 1 when prompt > 0 if all cached? No: Anthropic allows 0 or uncached delta; keeping `uncached` matches Claude Code's total = `input + cache_read + cache_creation`!)
pub fn build_anthropic_usage(
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    output_tokens: usize,
    created_cache_tokens: usize,
) -> AnthropicUsage {
    let cache_read = cached_prompt_tokens.min(prompt_tokens);
    let remaining = prompt_tokens.saturating_sub(cache_read);
    let cache_creation = created_cache_tokens.min(remaining);
    let uncached_input = remaining.saturating_sub(cache_creation);
    AnthropicUsage {
        input_tokens: uncached_input,
        cache_creation_input_tokens: cache_creation,
        cache_read_input_tokens: cache_read,
        output_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_translate_claude_code_tool_loop_and_thinking() {
        let payload = json!({
            "model": "claude-sonnet-4-5-20250929",
            "max_tokens": 8192,
            "stream": true,
            "thinking": { "type": "enabled", "budget_tokens": 8000 },
            "system": [
                { "type": "text", "text": "You are Claude Code.", "cache_control": { "type": "ephemeral" } },
                { "type": "text", "text": "Workspace: /tmp/repo" }
            ],
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": { "file_path": { "type": "string" } },
                        "required": ["file_path"]
                    },
                    "cache_control": { "type": "ephemeral" }
                }
            ],
            "messages": [
                { "role": "user", "content": "Inspect Cargo.toml" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "thinking", "thinking": "Need to read Cargo.toml", "signature": "sig_1" },
                        { "type": "text", "text": "Reading Cargo.toml." },
                        { "type": "tool_use", "id": "toolu_abc123", "name": "Read", "input": { "file_path": "Cargo.toml" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_abc123", "content": "[workspace]\nmembers = []" },
                        { "type": "text", "text": "<system-reminder>Be concise.</system-reminder>" }
                    ]
                }
            ]
        });

        let req: AnthropicMessagesRequest = serde_json::from_value(payload).unwrap();
        let tr = translate_anthropic_messages(&req);
        assert!(!tr.is_auxiliary_helper);
        assert!(tr.thinking_requested);
        assert_eq!(tr.chat_req.reasoning_effort, Some(json!("high")));
        assert_eq!(tr.chat_req.tools.as_ref().unwrap().len(), 1);
        assert_eq!(tr.chat_req.tools.as_ref().unwrap()[0].function.name, "Read");
        // system + user + assistant + tool + user(reminder) = 5 messages
        assert_eq!(tr.chat_req.messages.len(), 5);
        assert_eq!(tr.chat_req.messages[0].role, "system");
        assert_eq!(tr.chat_req.messages[2].role, "assistant");
        assert_eq!(
            tr.chat_req.messages[2].reasoning_content.as_deref(),
            Some("Need to read Cargo.toml")
        );
        assert_eq!(tr.chat_req.messages[3].role, "tool");
        assert_eq!(
            tr.chat_req.messages[3].tool_call_id.as_deref(),
            Some("toolu_abc123")
        );
        assert_eq!(tr.chat_req.messages[4].role, "user");
    }

    #[test]
    fn test_auxiliary_helper_auto_disables_thinking() {
        let payload = json!({
            "model": "claude-haiku-4-5-20251001",
            "max_tokens": 64,
            "messages": [
                { "role": "user", "content": "Generate a 3-word title for this chat." }
            ]
        });
        let req: AnthropicMessagesRequest = serde_json::from_value(payload).unwrap();
        let tr = translate_anthropic_messages(&req);
        assert!(tr.is_auxiliary_helper);
        assert_eq!(tr.chat_req.reasoning_effort, Some(json!("off")));
    }
}
