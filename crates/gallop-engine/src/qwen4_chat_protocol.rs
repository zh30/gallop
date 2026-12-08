//! Exact Qwen4-35B-A3B chat template renderer (matching `chat_template.jinja`) and
//! incremental streaming parser for `<think>...</think>` and XML `<tool_call>` blocks.

use crate::chat_protocol::ParsedStreamEvent;
use gallop_protocol::{
    ChatCompletionRequest, ChatMessage, MessageContent, ReasoningEffort, ToolDefinition,
};
use serde_json::{Map, Value};
use std::collections::HashMap;
use uuid::Uuid;

pub const QWEN4_IM_START: &str = "<|im_start|>";
pub const QWEN4_IM_END: &str = "<|im_end|>";
pub const QWEN4_EOS_ID: u32 = 248_046; // <|im_end|>
pub const QWEN4_EOT_ID: u32 = 248_044; // <|endoftext|>
pub const QWEN4_THINK_START: &str = "<think>";
pub const QWEN4_THINK_END: &str = "</think>";
pub const QWEN4_TOOL_CALL_START: &str = "<tool_call>";
pub const QWEN4_TOOL_CALL_END: &str = "</tool_call>";

/// Map Gallop/OpenAI `ReasoningEffort` to Qwen4's official 4-level effort strings
/// (`off`, `low`, `high`, `xhigh`).
pub fn resolve_qwen4_effort(req: &ChatCompletionRequest, default_effort: ReasoningEffort) -> &'static str {
    if let Some(val) = &req.reasoning_effort {
        if let Some(s) = val.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "false" => "off",
                "minimal" | "low" => "low",
                "medium" | "high" => "high",
                "xhigh" | "max" => "xhigh",
                other => match other.parse::<f32>().ok() {
                    Some(v) if v <= 0.0 => "off",
                    Some(v) if v <= 0.35 => "low",
                    Some(v) if v <= 0.92 => "high",
                    Some(_) => "xhigh",
                    None => "high",
                },
            };
        } else if let Some(n) = val.as_f64() {
            return if n <= 0.0 {
                "off"
            } else if n <= 0.35 {
                "low"
            } else if n <= 0.92 {
                "high"
            } else {
                "xhigh"
            };
        }
    }
    match default_effort {
        ReasoningEffort::None => "off",
        ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium | ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

fn flatten_content(content: &Option<MessageContent>) -> String {
    match content {
        None => String::new(),
        Some(MessageContent::Text(s)) => s.clone(),
        Some(MessageContent::Parts(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.kind.as_str() {
                    "text" => {
                        if let Some(t) = &p.text {
                            out.push_str(t);
                        }
                    }
                    "image" | "image_url" => {
                        out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                    }
                    "video" | "video_url" => {
                        out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                    }
                    "audio" | "audio_url" => {
                        out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                    }
                    _ => {
                        if let Some(t) = &p.text {
                            out.push_str(t);
                        }
                    }
                }
            }
            out
        }
    }
}

fn render_tools_block(tools: &[ToolDefinition]) -> String {
    let mut s = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let obj = serde_json::json!({
            "type": "function",
            "function": {
                "name": t.function.name,
                "description": t.function.description.as_deref().unwrap_or(""),
                "parameters": t.function.parameters.clone().unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
            }
        });
        s.push_str(&serde_json::to_string(&obj).unwrap_or_default());
        s.push('\n');
    }
    s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    s.push_str("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    s
}

fn render_assistant_tool_calls(msg: &ChatMessage) -> String {
    let Some(calls) = &msg.tool_calls else {
        return String::new();
    };
    let mut out = String::new();
    for tc in calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&tc.function.name);
        out.push_str(">\n");
        let parsed: Value = serde_json::from_str(&tc.function.arguments)
            .unwrap_or(Value::Object(Map::new()));
        if let Value::Object(map) = parsed {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(sv) => out.push_str(&sv),
                    other => out.push_str(&serde_json::to_string(&other).unwrap_or_default()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// Render an OpenAI `ChatCompletionRequest` into Qwen4's exact prompt string.
/// Returns `(rendered_prompt, thinking_prefilled)`.
pub fn render_qwen4_prompt(
    req: &ChatCompletionRequest,
    default_effort: ReasoningEffort,
) -> (String, bool) {
    let effort = resolve_qwen4_effort(req, default_effort);
    let mut out = String::with_capacity(4096);

    // 1. Official Qwen4 system header with reasoning effort + optional tools
    out.push_str(QWEN4_IM_START);
    out.push_str("system\nReasoning effort is set to ");
    out.push_str(effort);
    out.push('.');
    if let Some(tools) = &req.tools {
        if !tools.is_empty() {
            out.push_str("\n\n");
            out.push_str(&render_tools_block(tools));
        }
    }
    out.push_str(QWEN4_IM_END);
    out.push('\n');

    // 2. Conversation messages
    for msg in &req.messages {
        let role = match msg.role.as_str() {
            "developer" => "system",
            other => other,
        };
        match role {
            "system" | "user" => {
                out.push_str(QWEN4_IM_START);
                out.push_str(role);
                out.push('\n');
                out.push_str(&flatten_content(&msg.content));
                out.push_str(QWEN4_IM_END);
                out.push('\n');
            }
            "assistant" => {
                let reasoning = msg
                    .reasoning_content
                    .as_deref()
                    .unwrap_or("")
                    .trim();
                let content = flatten_content(&msg.content);
                let content_trimmed = content.trim();
                out.push_str(QWEN4_IM_START);
                out.push_str("assistant\n");
                out.push_str(QWEN4_THINK_START);
                if effort == "off" && reasoning.is_empty() {
                    out.push_str(QWEN4_THINK_END);
                } else {
                    out.push_str(reasoning);
                    out.push_str(QWEN4_THINK_END);
                }
                out.push_str(content_trimmed);
                out.push_str(&render_assistant_tool_calls(msg));
                out.push_str(QWEN4_IM_END);
                out.push('\n');
            }
            "tool" => {
                out.push_str(QWEN4_IM_START);
                out.push_str("tool\n");
                out.push_str(&flatten_content(&msg.content));
                out.push('\n');
                out.push_str(QWEN4_IM_END);
                out.push('\n');
            }
            _ => {
                out.push_str(QWEN4_IM_START);
                out.push_str(role);
                out.push('\n');
                out.push_str(&flatten_content(&msg.content));
                out.push_str(QWEN4_IM_END);
                out.push('\n');
            }
        }
    }

    // 3. Generation prompt
    out.push_str(QWEN4_IM_START);
    out.push_str("assistant\n");
    out.push_str(QWEN4_THINK_START);
    let thinking_prefilled = effort != "off";
    if !thinking_prefilled {
        out.push_str(QWEN4_THINK_END);
    }
    (out, thinking_prefilled)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Thinking,
    Content,
    InToolCall,
}

/// Incremental token-stream parser for Qwen4 outputs:
/// - `<think>...</think>` -> `ParsedStreamEvent::ReasoningDelta`
/// - `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
///   -> `ParsedStreamEvent::ToolCall` with clean JSON arguments
/// - Plain text -> `ParsedStreamEvent::ContentDelta`
/// - `<|im_end|>` / `<|endoftext|>` -> `ParsedStreamEvent::EndSampling`
pub struct Qwen4StreamParser {
    state: ParserState,
    pending: String,
    tool_buf: String,
    tool_call_index: u32,
    pub saw_tool_call: bool,
    pub ended: bool,
    trim_next_content_newlines: bool,
    /// Schema-derived parameter types (`tool_name -> (param_name -> expected JSON type)`)
    /// so string parameters (e.g. Claude Code `Edit.old_string`, `Write.content`) are
    /// NEVER coerced into JSON booleans/numbers/objects!
    param_types: HashMap<String, HashMap<String, String>>,
}

impl Qwen4StreamParser {
    pub fn new(thinking_prefilled: bool) -> Self {
        Self::new_with_tools(thinking_prefilled, None)
    }

    pub fn new_with_tools(thinking_prefilled: bool, tools: Option<&[ToolDefinition]>) -> Self {
        let mut param_types: HashMap<String, HashMap<String, String>> = HashMap::new();
        if let Some(defs) = tools {
            for t in defs {
                let mut map = HashMap::new();
                if let Some(props) = t
                    .function
                    .parameters
                    .as_ref()
                    .and_then(|p| p.get("properties"))
                    .and_then(|p| p.as_object())
                {
                    for (k, v) in props {
                        if let Some(ty) = v.get("type").and_then(|tv| tv.as_str()) {
                            map.insert(k.clone(), ty.to_ascii_lowercase());
                        }
                    }
                }
                param_types.insert(t.function.name.clone(), map);
            }
        }
        Self {
            state: if thinking_prefilled {
                ParserState::Thinking
            } else {
                ParserState::Content
            },
            pending: String::new(),
            tool_buf: String::new(),
            tool_call_index: 0,
            saw_tool_call: false,
            ended: false,
            trim_next_content_newlines: false,
            param_types,
        }
    }

    pub fn push_text(&mut self, piece: &str) -> Vec<ParsedStreamEvent> {
        let mut events = Vec::new();
        if self.ended || piece.is_empty() {
            return events;
        }
        self.pending.push_str(piece);

        // If an explicit stop marker (`<|im_end|>` / `<|endoftext|>`) appeared,
        // strip everything from the stop marker onward, run the full state machine
        // over the preceding text (so `<tool_call>...</tool_call>` / `</think>` right
        // before `<|im_end|>` are NEVER swallowed as raw text!), then finish cleanly.
        let saw_stop = if let Some(pos) = find_first_stop(&self.pending) {
            self.pending.truncate(pos);
            true
        } else {
            false
        };

        loop {
            match self.state {
                ParserState::Thinking => {
                    if let Some(pos) = self.pending.find(QWEN4_THINK_END) {
                        let think_part = self.pending[..pos].to_string();
                        self.pending.drain(..pos + QWEN4_THINK_END.len());
                        if !think_part.is_empty() {
                            events.push(ParsedStreamEvent::ReasoningDelta(think_part));
                        }
                        self.state = ParserState::Content;
                        self.trim_next_content_newlines = true;
                        continue;
                    }
                    // Emit safe prefix leaving potential partial `</think>` or `<|im_end|>` suffix buffered
                    let keep = safe_tail_keep_len(&self.pending, &[QWEN4_THINK_END, QWEN4_IM_END, "<|endoftext|>"]);
                    if self.pending.len() > keep {
                        let split_at = floor_char_boundary(&self.pending, self.pending.len() - keep);
                        if split_at > 0 {
                            let emit: String = self.pending.drain(..split_at).collect();
                            events.push(ParsedStreamEvent::ReasoningDelta(emit));
                        }
                    }
                    break;
                }
                ParserState::Content => {
                    if self.trim_next_content_newlines {
                        let trimmed_len = self.pending.len() - self.pending.trim_start_matches('\n').len();
                        if trimmed_len > 0 {
                            self.pending.drain(..trimmed_len);
                        }
                        if !self.pending.is_empty() {
                            self.trim_next_content_newlines = false;
                        } else {
                            break;
                        }
                    }
                    if let Some(pos) = self.pending.find(QWEN4_TOOL_CALL_START) {
                        let text_part = self.pending[..pos].to_string();
                        self.pending.drain(..pos + QWEN4_TOOL_CALL_START.len());
                        if !text_part.is_empty() {
                            events.push(ParsedStreamEvent::ContentDelta(text_part));
                        }
                        self.tool_buf.clear();
                        self.state = ParserState::InToolCall;
                        continue;
                    }
                    let keep = safe_tail_keep_len(
                        &self.pending,
                        &[QWEN4_TOOL_CALL_START, QWEN4_IM_END, "<|endoftext|>"],
                    );
                    if self.pending.len() > keep {
                        let split_at = floor_char_boundary(&self.pending, self.pending.len() - keep);
                        if split_at > 0 {
                            let emit: String = self.pending.drain(..split_at).collect();
                            events.push(ParsedStreamEvent::ContentDelta(emit));
                        }
                    }
                    break;
                }
                ParserState::InToolCall => {
                    if let Some(pos) = self.pending.find(QWEN4_TOOL_CALL_END) {
                        self.tool_buf.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + QWEN4_TOOL_CALL_END.len());
                        if let Some(ev) = self.parse_xml_tool_call() {
                            self.saw_tool_call = true;
                            events.push(ev);
                        }
                        self.tool_buf.clear();
                        self.state = ParserState::Content;
                        self.trim_next_content_newlines = true;
                        continue;
                    }
                    // Keep draining safe prefix into tool_buf while holding potential `</tool_call>` suffix
                    let keep = safe_tail_keep_len(
                        &self.pending,
                        &[QWEN4_TOOL_CALL_END, QWEN4_IM_END, "<|endoftext|>"],
                    );
                    if self.pending.len() > keep {
                        let split_at = floor_char_boundary(&self.pending, self.pending.len() - keep);
                        if split_at > 0 {
                            self.tool_buf.push_str(&self.pending[..split_at]);
                            self.pending.drain(..split_at);
                        }
                    }
                    break;
                }
            }
        }
        if saw_stop {
            events.extend(self.finish());
            self.ended = true;
            events.push(ParsedStreamEvent::EndSampling);
        }
        events
    }

    pub fn finish(&mut self) -> Vec<ParsedStreamEvent> {
        let mut events = Vec::new();
        if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            self.emit_body_chunk(&rem, &mut events);
        }
        if self.state == ParserState::InToolCall && !self.tool_buf.trim().is_empty() {
            if let Some(ev) = self.parse_xml_tool_call() {
                self.saw_tool_call = true;
                events.push(ev);
            }
            self.tool_buf.clear();
        }
        events
    }

    fn emit_body_chunk(&mut self, text: &str, events: &mut Vec<ParsedStreamEvent>) {
        match self.state {
            ParserState::Thinking => {
                events.push(ParsedStreamEvent::ReasoningDelta(text.to_string()));
            }
            ParserState::Content => {
                let s = if self.trim_next_content_newlines {
                    self.trim_next_content_newlines = false;
                    text.trim_start_matches('\n')
                } else {
                    text
                };
                if !s.is_empty() {
                    events.push(ParsedStreamEvent::ContentDelta(s.to_string()));
                }
            }
            ParserState::InToolCall => {
                self.tool_buf.push_str(text);
            }
        }
    }

    fn parse_xml_tool_call(&mut self) -> Option<ParsedStreamEvent> {
        let raw = self.tool_buf.trim();
        if raw.is_empty() {
            return None;
        }
        // Fallback: if the model emitted JSON inside <tool_call>{...}</tool_call>, handle that too!
        if raw.starts_with('{') {
            if let Ok(val) = serde_json::from_str::<Value>(raw) {
                let name = val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string();
                let args = val
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new()));
                let arguments = if let Value::String(s) = args {
                    s
                } else {
                    serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string())
                };
                let idx = self.tool_call_index;
                self.tool_call_index += 1;
                return Some(ParsedStreamEvent::ToolCall {
                    index: idx,
                    id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..12]),
                    name,
                    arguments,
                });
            }
        }

        // Standard Qwen4 XML format:
        // <function=NAME>
        // <parameter=KEY>
        // VALUE
        // </parameter>
        // </function>
        let fn_start = raw.find("<function=")?;
        let after_fn = &raw[fn_start + "<function=".len()..];
        let fn_gt = after_fn.find('>')?;
        let fn_name = after_fn[..fn_gt].trim().to_string();
        let body_start = &after_fn[fn_gt + 1..];
        let body = match body_start.rfind("</function>") {
            Some(end) => &body_start[..end],
            None => body_start,
        };

        let mut args_map = Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let key = after_p[..p_gt].trim().to_string();
            let val_part = &after_p[p_gt + 1..];
            let Some(p_end) = val_part.find("</parameter>") else {
                break;
            };
            let raw_val = val_part[..p_end]
                .strip_prefix('\n')
                .unwrap_or(&val_part[..p_end]);
            let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);

            // Respect declared JSON schema type so string parameters (like Edit old_string="true"
            // or Write content="42" or JSON file text) are NEVER wrongly coerced to non-strings!
            let expected_ty = self
                .param_types
                .get(&fn_name)
                .and_then(|m| m.get(&key))
                .map(|s| s.as_str());
            let parsed_val = match expected_ty {
                Some("string") => Value::String(raw_val.to_string()),
                Some("boolean" | "integer" | "number" | "array" | "object") => {
                    serde_json::from_str::<Value>(raw_val.trim())
                        .unwrap_or_else(|_| Value::String(raw_val.to_string()))
                }
                _ => match serde_json::from_str::<Value>(raw_val.trim()) {
                    Ok(
                        v @ (Value::Number(_)
                        | Value::Bool(_)
                        | Value::Array(_)
                        | Value::Object(_)
                        | Value::Null),
                    ) => v,
                    _ => Value::String(raw_val.to_string()),
                },
            };
            args_map.insert(key, parsed_val);
            cursor = &val_part[p_end + "</parameter>".len()..];
        }

        let idx = self.tool_call_index;
        self.tool_call_index += 1;
        Some(ParsedStreamEvent::ToolCall {
            index: idx,
            id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..12]),
            name: fn_name,
            arguments: serde_json::to_string(&Value::Object(args_map))
                .unwrap_or_else(|_| "{}".to_string()),
        })
    }
}

fn find_first_stop(s: &str) -> Option<usize> {
    let a = s.find(QWEN4_IM_END);
    let b = s.find("<|endoftext|>");
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Returns how many trailing bytes must stay buffered because they could be a prefix of any marker.
fn safe_tail_keep_len(s: &str, markers: &[&str]) -> usize {
    let mut keep = 0usize;
    for &m in markers {
        let max_check = m.len().saturating_sub(1).min(s.len());
        for len in (1..=max_check).rev() {
            if s.as_bytes().ends_with(&m.as_bytes()[..len]) {
                keep = keep.max(len);
                break;
            }
        }
    }
    keep
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_protocol::ToolFunctionDefinition;

    #[test]
    fn test_qwen4_prompt_rendering_thinking_and_tools() {
        let req = ChatCompletionRequest {
            model: "qwen4-35b-a3b".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("List files".into())),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            tools: Some(vec![ToolDefinition {
                kind: "function".into(),
                function: ToolFunctionDefinition {
                    name: "bash".into(),
                    description: Some("Run shell command".into()),
                    parameters: Some(serde_json::json!({
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"]
                    })),
                },
            }]),
            tool_choice: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            stop: None,
            reasoning_effort: Some(serde_json::json!("high")),
            seed: None,
        };
        let (prompt, thinking) = render_qwen4_prompt(&req, ReasoningEffort::High);
        assert!(thinking);
        assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools"));
        assert!(prompt.contains("<function={function-name}>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn test_qwen4_stream_parser_thinking_content_and_xml_tool_call() {
        let mut p = Qwen4StreamParser::new(true);
        let chunks = [
            "Let me ",
            "check files.</thi",
            "nk>\n\nSure!\n<tool_",
            "call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>",
            "<|im_end|>",
        ];
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        let mut ended = false;
        for c in chunks {
            for ev in p.push_text(c) {
                match ev {
                    ParsedStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ParsedStreamEvent::ContentDelta(t) => content.push_str(&t),
                    ParsedStreamEvent::ToolCall { name, arguments, .. } => tools.push((name, arguments)),
                    ParsedStreamEvent::EndSampling => ended = true,
                }
            }
        }
        assert_eq!(reasoning, "Let me check files.");
        assert_eq!(content, "Sure!\n");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, "bash");
        let parsed: Value = serde_json::from_str(&tools[0].1).unwrap();
        assert_eq!(parsed["command"], "ls -la");
        assert_eq!(parsed["timeout"], 30);
        assert!(ended);
    }

    #[test]
    fn test_qwen4_schema_aware_tool_param_typing_preserves_strings() {
        let tools = vec![ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionDefinition {
                name: "Edit".into(),
                description: Some("Edit a file".into()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string" },
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    }
                })),
            },
        }];
        let mut p = Qwen4StreamParser::new_with_tools(false, Some(&tools));
        let raw = "<tool_call>\n<function=Edit>\n<parameter=file_path>\nconfig.json\n</parameter>\n<parameter=old_string>\ntrue\n</parameter>\n<parameter=new_string>\n{\"enabled\": 42}\n</parameter>\n<parameter=replace_all>\ntrue\n</parameter>\n</function>\n</tool_call><|im_end|>";
        let mut calls = Vec::new();
        for ev in p.push_text(raw) {
            if let ParsedStreamEvent::ToolCall { name, arguments, .. } = ev {
                calls.push((name, arguments));
            }
        }
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "Edit");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["old_string"], Value::String("true".into()));
        assert_eq!(v["new_string"], Value::String("{\"enabled\": 42}".into()));
        assert_eq!(v["replace_all"], Value::Bool(true));
    }
}
