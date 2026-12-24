//! Bit-exact Inkling 2 Mini chat template renderer (matching `chat_template.jinja`)
//! and incremental streaming parser for `<|content_thinking|>`, `<|content_text|>`,
//! `<|content_invoke_tool_json|>`, and `<|content_model_end_sampling|>`.

use gallop_protocol::{
    ChatCompletionRequest, ChatMessage, MessageContent, ReasoningEffort, ToolDefinition,
};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use uuid::Uuid;

pub const TOK_MSG_SYSTEM: &str = "<|message_system|>";
pub const TOK_MSG_USER: &str = "<|message_user|>";
pub const TOK_MSG_MODEL: &str = "<|message_model|>";
pub const TOK_MSG_TOOL: &str = "<|message_tool|>";
pub const TOK_CONTENT_TEXT: &str = "<|content_text|>";
pub const TOK_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const TOK_CONTENT_XML: &str = "<|content_xml|>";
pub const TOK_CONTENT_IMAGE: &str = "<|content_image|>";
pub const TOK_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const TOK_END_MESSAGE: &str = "<|end_message|>";
pub const TOK_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const EOS_TOKEN_ID: u32 = 200_006;

fn canonical_json_compact(val: &Value) -> String {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            let mut out = String::from("{");
            for (i, (k, v)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push(':');
                out.push_str(&canonical_json_compact(v));
            }
            out.push('}');
            out
        }
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&canonical_json_compact(v));
            }
            out.push(']');
            out
        }
        other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
    }
}

fn format_effort(effort: f32) -> String {
    let clamped = effort.clamp(0.0, 0.99);
    if clamped == 0.0 {
        format!("{TOK_MSG_SYSTEM}{TOK_CONTENT_TEXT}Thinking effort level: 0{TOK_END_MESSAGE}")
    } else {
        // Match Python float formatting for standard presets (0.1, 0.2, 0.7, 0.9, 0.99)
        let s = format!("{clamped:.2}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string();
        format!("{TOK_MSG_SYSTEM}{TOK_CONTENT_TEXT}Thinking effort level: {s}{TOK_END_MESSAGE}")
    }
}

fn resolve_effort(req: &ChatCompletionRequest, default_effort: ReasoningEffort) -> f32 {
    if let Some(val) = &req.reasoning_effort {
        if let Some(s) = val.as_str() {
            if let Some(num) = ReasoningEffort::from_str_or_float(s) {
                return num;
            }
        } else if let Some(n) = val.as_f64() {
            return (n as f32).clamp(0.0, 0.99);
        }
    }
    default_effort.as_numeric()
}

fn render_tools(tools: &[ToolDefinition]) -> String {
    let mut specs = Vec::with_capacity(tools.len());
    for t in tools {
        let mut obj = Map::new();
        obj.insert(
            "description".to_string(),
            Value::String(t.function.description.clone().unwrap_or_default()),
        );
        obj.insert("name".to_string(), Value::String(t.function.name.clone()));
        obj.insert(
            "parameters".to_string(),
            t.function
                .parameters
                .clone()
                .unwrap_or_else(|| Value::Object(Map::new())),
        );
        obj.insert("type".to_string(), Value::String(t.kind.clone()));
        specs.push(Value::Object(obj));
    }
    let json = canonical_json_compact(&Value::Array(specs));
    format!("{TOK_MSG_SYSTEM}tool_declare{TOK_CONTENT_XML}{json}{TOK_END_MESSAGE}")
}

fn lookup_tool_name<'a>(messages: &'a [ChatMessage], tool_call_id: &str) -> Option<&'a str> {
    for msg in messages {
        if msg.role == "assistant" {
            if let Some(tcs) = &msg.tool_calls {
                for tc in tcs {
                    if tc.id == tool_call_id {
                        return Some(tc.function.name.as_str());
                    }
                }
            }
        }
    }
    None
}

/// Render an OpenAI `ChatCompletionRequest` into the exact Inkling 2 Mini prompt string
/// matching `thinkingmachines/Inkling-2-Mini/chat_template.jinja`.
pub fn render_inkling2_prompt(
    req: &ChatCompletionRequest,
    default_effort: ReasoningEffort,
) -> String {
    let mut out = String::with_capacity(4096);

    if let Some(tools) = &req.tools {
        if !tools.is_empty() {
            out.push_str(&render_tools(tools));
        }
    }

    let effort_val = resolve_effort(req, default_effort);
    let mut effort_emitted = false;

    for msg in &req.messages {
        let is_system_like = msg.role == "system" || msg.role == "developer";
        let role_tok = match msg.role.as_str() {
            "system" | "developer" => TOK_MSG_SYSTEM,
            "user" => TOK_MSG_USER,
            "assistant" => TOK_MSG_MODEL,
            "tool" => TOK_MSG_TOOL,
            _ => TOK_MSG_USER,
        };

        if !effort_emitted && !is_system_like {
            out.push_str(&format_effort(effort_val));
            effort_emitted = true;
        }

        let mut header = String::from(role_tok);
        if msg.role == "tool" {
            if let Some(name) = &msg.name {
                header.push_str(name);
            } else if let Some(id) = &msg.tool_call_id {
                if let Some(name) = lookup_tool_name(&req.messages, id) {
                    header.push_str(name);
                }
            }
        } else if msg.role == "assistant" {
            if let Some(name) = &msg.name {
                header.push_str(name);
            }
        }

        if msg.role == "assistant" {
            if let Some(reasoning) = &msg.reasoning_content {
                if !reasoning.is_empty() {
                    out.push_str(&header);
                    out.push_str(TOK_CONTENT_THINKING);
                    out.push_str(reasoning);
                    out.push_str(TOK_END_MESSAGE);
                }
            }
        }

        let has_tools_or_reasoning = msg.role == "assistant"
            && (msg.tool_calls.as_ref().is_some_and(|v| !v.is_empty())
                || msg.reasoning_content.as_ref().is_some_and(|r| !r.is_empty()));

        match &msg.content {
            Some(MessageContent::Text(text)) => {
                if !text.is_empty() || !has_tools_or_reasoning {
                    out.push_str(&header);
                    out.push_str(TOK_CONTENT_TEXT);
                    out.push_str(text);
                    out.push_str(TOK_END_MESSAGE);
                }
            }
            Some(MessageContent::Parts(parts)) => {
                for part in parts {
                    match part.kind.as_str() {
                        "text" | "input_text" => {
                            out.push_str(&header);
                            out.push_str(TOK_CONTENT_TEXT);
                            if let Some(t) = &part.text {
                                out.push_str(t);
                            }
                            out.push_str(TOK_END_MESSAGE);
                        }
                        "image" | "input_image" | "image_url" => {
                            out.push_str(&header);
                            out.push_str(TOK_CONTENT_IMAGE);
                            out.push_str("<|unused_200054|>");
                            out.push_str(TOK_END_MESSAGE);
                        }
                        _ => {}
                    }
                }
            }
            None => {}
        }

        if msg.role == "assistant" {
            if let Some(tool_calls) = &msg.tool_calls {
                for tc in tool_calls {
                    let parsed_args: Value = serde_json::from_str(&tc.function.arguments)
                        .unwrap_or_else(|_| Value::Object(Map::new()));
                    let args_json = canonical_json_compact(&parsed_args);
                    let name_json = serde_json::to_string(&tc.function.name)
                        .unwrap_or_else(|_| "\"\"".to_string());
                    out.push_str(TOK_MSG_MODEL);
                    out.push_str(&tc.function.name);
                    out.push_str(TOK_INVOKE_TOOL_JSON);
                    out.push_str(&format!(
                        "{{\"name\":{name_json},\"args\":{args_json}}}{TOK_END_MESSAGE}"
                    ));
                }
            }
            out.push_str(TOK_END_SAMPLING);
        }
    }

    if !effort_emitted {
        out.push_str(&format_effort(effort_val));
    }

    // Generation prompt: Inkling 2 Mini starts generating directly with `<|message_model|>`
    out.push_str(TOK_MSG_MODEL);
    out
}

/// Incremental parsed output events emitted by `InklingStreamParser` for SSE streaming to Pi Agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedStreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall {
        index: u32,
        id: String,
        name: String,
        arguments: String,
    },
    EndSampling,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParserMode {
    AwaitingHeader,
    InThinking,
    InText,
    InToolJson { header_name: String },
    Done,
}

/// Deterministic streaming state machine that parses raw decoded Inkling 2 Mini tokens
/// into OpenAI-compatible `reasoning_content`, `content`, and structured `tool_calls`.
pub struct InklingStreamParser {
    mode: ParserMode,
    buf: String,
    tool_call_index: u32,
}

impl InklingStreamParser {
    pub fn new() -> Self {
        Self {
            mode: ParserMode::AwaitingHeader,
            buf: String::new(),
            tool_call_index: 0,
        }
    }

    pub fn push_text(&mut self, piece: &str) -> Vec<ParsedStreamEvent> {
        if self.mode == ParserMode::Done {
            return Vec::new();
        }
        self.buf.push_str(piece);
        let mut events = Vec::new();

        loop {
            match &self.mode {
                ParserMode::Done => break,
                ParserMode::AwaitingHeader => {
                    // Strip leading `<|message_model|>` if repeated across blocks
                    if let Some(rest) = self.buf.strip_prefix(TOK_MSG_MODEL) {
                        self.buf = rest.to_string();
                        continue;
                    }
                    if self.buf.starts_with(TOK_END_SAMPLING) {
                        self.buf.clear();
                        self.mode = ParserMode::Done;
                        events.push(ParsedStreamEvent::EndSampling);
                        break;
                    }
                    if let Some(pos) = self.buf.find(TOK_CONTENT_THINKING) {
                        self.buf = self.buf[pos + TOK_CONTENT_THINKING.len()..].to_string();
                        self.mode = ParserMode::InThinking;
                        continue;
                    }
                    if let Some(pos) = self.buf.find(TOK_CONTENT_TEXT) {
                        self.buf = self.buf[pos + TOK_CONTENT_TEXT.len()..].to_string();
                        self.mode = ParserMode::InText;
                        continue;
                    }
                    if let Some(pos) = self.buf.find(TOK_INVOKE_TOOL_JSON) {
                        let header_name = self.buf[..pos].trim().to_string();
                        self.buf = self.buf[pos + TOK_INVOKE_TOOL_JSON.len()..].to_string();
                        self.mode = ParserMode::InToolJson { header_name };
                        continue;
                    }
                    break;
                }
                ParserMode::InThinking => {
                    if let Some(end_pos) = self.buf.find(TOK_END_MESSAGE) {
                        let chunk = self.buf[..end_pos].to_string();
                        if !chunk.is_empty() {
                            events.push(ParsedStreamEvent::ReasoningDelta(chunk));
                        }
                        self.buf = self.buf[end_pos + TOK_END_MESSAGE.len()..].to_string();
                        self.mode = ParserMode::AwaitingHeader;
                        continue;
                    }
                    // Flush safe prefix that cannot start `<|end_message|>`
                    let safe_len = safe_prefix_len(&self.buf, TOK_END_MESSAGE);
                    if safe_len > 0 {
                        let chunk = self.buf[..safe_len].to_string();
                        self.buf.drain(..safe_len);
                        events.push(ParsedStreamEvent::ReasoningDelta(chunk));
                    }
                    break;
                }
                ParserMode::InText => {
                    if let Some(end_pos) = self.buf.find(TOK_END_MESSAGE) {
                        let chunk = self.buf[..end_pos].to_string();
                        if !chunk.is_empty() {
                            events.push(ParsedStreamEvent::ContentDelta(chunk));
                        }
                        self.buf = self.buf[end_pos + TOK_END_MESSAGE.len()..].to_string();
                        self.mode = ParserMode::AwaitingHeader;
                        continue;
                    }
                    if let Some(eos_pos) = self.buf.find(TOK_END_SAMPLING) {
                        let chunk = self.buf[..eos_pos].to_string();
                        if !chunk.is_empty() {
                            events.push(ParsedStreamEvent::ContentDelta(chunk));
                        }
                        self.buf.clear();
                        self.mode = ParserMode::Done;
                        events.push(ParsedStreamEvent::EndSampling);
                        break;
                    }
                    let safe_len = safe_prefix_len(&self.buf, TOK_END_MESSAGE)
                        .min(safe_prefix_len(&self.buf, TOK_END_SAMPLING));
                    if safe_len > 0 {
                        let chunk = self.buf[..safe_len].to_string();
                        self.buf.drain(..safe_len);
                        events.push(ParsedStreamEvent::ContentDelta(chunk));
                    }
                    break;
                }
                ParserMode::InToolJson { header_name } => {
                    let header_name = header_name.clone();
                    if let Some(end_pos) = self.buf.find(TOK_END_MESSAGE) {
                        let raw_json = self.buf[..end_pos].trim().to_string();
                        self.buf = self.buf[end_pos + TOK_END_MESSAGE.len()..].to_string();
                        self.mode = ParserMode::AwaitingHeader;

                        let (fn_name, args_str) = parse_inkling_tool_json(&raw_json, &header_name);
                        let idx = self.tool_call_index;
                        self.tool_call_index += 1;
                        let call_id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..12]);
                        events.push(ParsedStreamEvent::ToolCall {
                            index: idx,
                            id: call_id,
                            name: fn_name,
                            arguments: args_str,
                        });
                        continue;
                    }
                    break;
                }
            }
        }
        events
    }

    pub fn finish(&mut self) -> Vec<ParsedStreamEvent> {
        let mut events = Vec::new();
        if !self.buf.is_empty() {
            match &self.mode {
                ParserMode::InThinking => {
                    events.push(ParsedStreamEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                ParserMode::InText => {
                    events.push(ParsedStreamEvent::ContentDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                _ => {}
            }
        }
        self.mode = ParserMode::Done;
        events
    }
}

impl Default for InklingStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

fn safe_prefix_len(buf: &str, sentinel: &str) -> usize {
    let max_overlap = sentinel.len().saturating_sub(1).min(buf.len());
    for overlap in (1..=max_overlap).rev() {
        let start = buf.len() - overlap;
        if buf.is_char_boundary(start) && sentinel.starts_with(&buf[start..]) {
            return start;
        }
    }
    buf.len()
}

fn parse_inkling_tool_json(raw: &str, fallback_name: &str) -> (String, String) {
    if let Ok(val) = serde_json::from_str::<Value>(raw) {
        let name = val
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or(fallback_name)
            .to_string();
        let args = val
            .get("args")
            .or_else(|| val.get("arguments"))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let args_str = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
        (name, args_str)
    } else {
        (fallback_name.to_string(), raw.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_protocol::{ToolFunctionDefinition};

    #[test]
    fn test_render_prompt_matches_official_chat_template() {
        let req = ChatCompletionRequest {
            model: "inkling-2-mini".into(),
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some(MessageContent::Text("You are Pi.".into())),
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(MessageContent::Text("Read Cargo.toml".into())),
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
            ],
            tools: Some(vec![ToolDefinition {
                kind: "function".into(),
                function: ToolFunctionDefinition {
                    name: "read".into(),
                    description: Some("Read file".into()),
                    parameters: Some(serde_json::json!({"type": "object"})),
                },
            }]),
            tool_choice: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            stop: None,
            reasoning_effort: Some(serde_json::json!("xhigh")),
            seed: None,
        };

        let rendered = render_inkling2_prompt(&req, ReasoningEffort::High);
        assert!(rendered.starts_with(
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Read file\",\"name\":\"read\",\"parameters\":{\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>"
        ));
        assert!(rendered.contains("Thinking effort level: 0.99<|end_message|>"));
        assert!(rendered.ends_with("<|message_user|><|content_text|>Read Cargo.toml<|end_message|><|message_model|>"));
    }

    #[test]
    fn test_streaming_parser_thinking_and_tool_call() {
        let raw = "<|content_thinking|>Need to inspect Cargo.toml.<|end_message|>\
                   <|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"Cargo.toml\"}}<|end_message|>\
                   <|content_model_end_sampling|>";

        let mut parser = InklingStreamParser::new();
        let mut reasoning = String::new();
        let mut tools = Vec::new();
        let mut ended = false;

        // Feed byte-by-byte / tiny chunks to stress boundary detection
        for chunk in raw.as_bytes().chunks(5) {
            let s = std::str::from_utf8(chunk).unwrap();
            for ev in parser.push_text(s) {
                match ev {
                    ParsedStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ParsedStreamEvent::ToolCall { name, arguments, .. } => {
                        tools.push((name, arguments));
                    }
                    ParsedStreamEvent::EndSampling => ended = true,
                    _ => {}
                }
            }
        }
        assert_eq!(reasoning, "Need to inspect Cargo.toml.");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, "read");
        assert_eq!(tools[0].1, "{\"path\":\"Cargo.toml\"}");
        assert!(ended);
    }
}
