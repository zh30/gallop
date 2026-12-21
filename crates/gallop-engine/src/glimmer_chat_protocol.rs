//! Official Muse Glimmer 1.5 chat template (`chat_template.jinja`) and streaming parser.
//!
//! Matches Meta's `meta-models/Muse-Glimmer-1.5-30B-INT4/chat_template.jinja`:
//! - Turn framing: `<|begin_of_text|>`, `<|start|>role<|message|>...<|eot|>` / `<|eom|>`
//! - Reasoning strength: `low -> 8`, `medium -> 32`, `high -> 256`, `xhigh -> 512`
//! - Assistant recipients:
//!   - `to=self`: private reasoning (`ParsedStreamEvent::ReasoningDelta`)
//!   - `to=commentary`: user-visible pre-tool commentary (`ParsedStreamEvent::ContentDelta`)
//!   - `to=<tool_name>`: ATEM tool call (`<atem:function_calls>...`) -> `ParsedStreamEvent::ToolCall`
//!   - `to=user`: final response ending the assistant turn (`ParsedStreamEvent::ContentDelta`)
//! - Tool results: `<|start|>tool <name><|message|><tool_output name="...">\n...\n</tool_output><|eot|>`

use crate::chat_protocol::ParsedStreamEvent;
use gallop_protocol::{
    ChatCompletionRequest, MessageContent, ReasoningEffort, ToolDefinition,
};
use serde_json::{Map, Value};

pub const GLIMMER_BOS_ID: u32 = 200_000;
pub const GLIMMER_EOS_ID: u32 = 200_001;
pub const GLIMMER_EOT_ID: u32 = 200_008;

fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc(s).replace('\r', " ").replace('\n', " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn flatten_content(content: &Option<MessageContent>) -> String {
    match content {
        None => String::new(),
        Some(MessageContent::Text(s)) => esc(s),
        Some(MessageContent::Parts(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.kind.as_str() {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = &p.text {
                            out.push_str(&esc(t));
                        }
                    }
                    "image" | "input_image" | "image_url" | "video" | "input_video"
                    | "video_url" | "audio" | "audio_url" => {
                        return String::from("<unsupported_media>");
                    }
                    _ => {
                        if let Some(t) = &p.text {
                            out.push_str(&esc(t));
                        }
                    }
                }
            }
            out
        }
    }
}

pub fn resolve_glimmer_effort(
    req: &ChatCompletionRequest,
    default_effort: ReasoningEffort,
) -> &'static str {
    if let Some(val) = &req.reasoning_effort {
        if let Some(s) = val.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "none" | "minimal" | "low" => "low",
                "medium" => "medium",
                "high" => "high",
                "xhigh" | "max" => "xhigh",
                other => match other.parse::<f32>().ok() {
                    Some(v) if v <= 0.35 => "low",
                    Some(v) if v <= 0.75 => "medium",
                    Some(v) if v <= 0.92 => "high",
                    Some(_) => "xhigh",
                    None => "high",
                },
            };
        }
    }
    match default_effort {
        ReasoningEffort::None | ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

fn effort_strength_value(effort: &str) -> u32 {
    match effort {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    }
}

fn render_tool_defs(tools: &[ToolDefinition]) -> String {
    let mut s = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n\
<atem:invoke name=\"$FUNCTION_NAME\">\n\
<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
...\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
Here are the functions available in JSONSchema format:\n\
// Tool metadata\n\
{\"name\": \"\", \"description\": \"\"}\n\
// Function schemas",
    );
    for t in tools {
        let name_json = esc(&serde_json::to_string(&t.function.name).unwrap_or_default());
        let desc_json = esc(
            &serde_json::to_string(t.function.description.as_deref().unwrap_or(""))
                .unwrap_or_default(),
        );
        let params_val = match &t.function.parameters {
            Some(Value::Object(map)) if !map.is_empty() => {
                let mut m = map.clone();
                if !m.contains_key("additionalProperties") {
                    m.insert("additionalProperties".into(), Value::Bool(false));
                }
                Value::Object(m)
            }
            Some(other) if !matches!(other, Value::Object(_)) => other.clone(),
            _ => serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        };
        let params_json = esc(&serde_json::to_string(&params_val).unwrap_or_default());
        s.push_str(&format!(
            "\n{{\"name\": {name_json}, \"description\": {desc_json}, \"parameters\": {params_json}}}"
        ));
    }
    s.push_str(
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
to=example_tool_name_1.example_function_name_1\n\n\
<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
to=example_tool_name_2.example_function_name_2\n\n\
<atem:function_calls>\n\
<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n\
that can span\n\
\"multiple\" lines\n\
</atem:parameter>\n\
<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
</atem:invoke>\n\
</atem:function_calls>\n\n\
Tool Use Constraints:\n\
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
    s
}

fn render_valid_recipients(tools: Option<&[ToolDefinition]>) -> String {
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut s = String::from(
        "Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(ts) = tools {
        if let Some(first) = ts.first() {
            recipients.push(format!(
                "\"[func_name] (e.g., {})\"",
                esc_header(&first.function.name)
            ));
            s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }
    recipients.push("\"user\"".to_string());
    s.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n",
    );
    s.push_str(&format!("# Valid recipients: {}.", recipients.join(", ")));
    s
}

fn render_atem_call(name: &str, arguments_json: &str) -> String {
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(arguments_json) {
        for (k, v) in map {
            out.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(&k)));
            match v {
                Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(sv) => out.push_str(&esc(&sv)),
                Value::Number(n) => out.push_str(&n.to_string()),
                Value::Array(_) | Value::Object(_) => {
                    out.push_str(&esc(&serde_json::to_string(&v).unwrap_or_default()));
                }
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

pub fn render_glimmer_prompt(
    req: &ChatCompletionRequest,
    default_effort: ReasoningEffort,
) -> String {
    let effort = resolve_glimmer_effort(req, default_effort);
    let strength = effort_strength_value(effort);
    let tools = req.tools.as_deref().filter(|t| !t.is_empty());

    let (instructions, rest) = if let Some(first) = req.messages.first() {
        if first.role == "system" || first.role == "developer" {
            let flat = flatten_content(&first.content);
            if flat == "<unsupported_media>" {
                return flat;
            }
            let norm = flat
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (Some(norm), &req.messages[1..])
        } else {
            (None, &req.messages[..])
        }
    } else {
        (None, &req.messages[..])
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(inst) = &instructions {
        if !inst.is_empty() {
            sys_parts.push(inst.clone());
        }
    }
    if let Some(ts) = tools {
        sys_parts.push(render_tool_defs(ts));
    }
    let has_strength = instructions
        .as_deref()
        .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if !has_strength {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    sys_parts.push(render_valid_recipients(tools));

    let mut out = String::from("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, msg) in rest.iter().enumerate() {
        let role = msg.role.as_str();
        let next_same_role = rest.get(idx + 1).map(|m| m.role == msg.role).unwrap_or(false);
        let end_tok = if next_same_role { "<|eom|>" } else { "<|eot|>" };
        let body = flatten_content(&msg.content);
        if body == "<unsupported_media>" {
            return body;
        }

        match role {
            "system" | "developer" => {
                out.push_str(&format!("<|start|>{role}<|message|>{body}<|eot|>"));
            }
            "user" => {
                out.push_str(&format!("<|start|>user<|message|>{body}<|eot|>"));
            }
            "tool" => {
                let tname = msg
                    .name
                    .clone()
                    .or_else(|| {
                        let tcid = msg.tool_call_id.as_deref()?;
                        for m in &req.messages {
                            if let Some(tcs) = &m.tool_calls {
                                for tc in tcs {
                                    if tc.id == tcid {
                                        return Some(tc.function.name.clone());
                                    }
                                }
                            }
                        }
                        Some(tcid.to_string())
                    })
                    .unwrap_or_else(|| "tool".to_string());
                out.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_header(&tname),
                    esc_attr(&tname),
                    body
                ));
            }
            "assistant" => {
                if let Some(reasoning) = &msg.reasoning_content {
                    if !reasoning.is_empty() {
                        out.push_str(&format!(
                            "<|start|>assistant to=self<|message|>{}<|eom|>",
                            esc(reasoning)
                        ));
                    }
                }
                if let Some(calls) = &msg.tool_calls {
                    if !calls.is_empty() {
                        if !body.is_empty() {
                            out.push_str(&format!(
                                "<|start|>assistant to=commentary<|message|>{body}<|eom|>"
                            ));
                        }
                        for (ci, tc) in calls.iter().enumerate() {
                            let tc_end = if ci + 1 == calls.len() {
                                end_tok
                            } else {
                                "<|eom|>"
                            };
                            out.push_str(&format!(
                                "<|start|>assistant to={}<|message|>{}{}",
                                esc_header(&tc.function.name),
                                render_atem_call(&tc.function.name, &tc.function.arguments),
                                tc_end
                            ));
                        }
                        continue;
                    }
                }
                if !body.is_empty() || msg.reasoning_content.is_none() {
                    out.push_str(&format!(
                        "<|start|>assistant to=user<|message|>{body}<|eot|>"
                    ));
                }
            }
            _ => {
                out.push_str(&format!("<|start|>{role}<|message|>{body}<|eot|>"));
            }
        }
    }

    out.push_str("<|start|>assistant");
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RecipientState {
    /// Waiting for ` to=<recipient><|message|>` header after `<|start|>assistant`.
    Header,
    /// Streaming private reasoning (`to=self`).
    SelfReasoning,
    /// Streaming user-visible content (`to=user` or `to=commentary`).
    UserContent,
    /// Buffering an ATEM tool call (`to=<tool_name>`).
    ToolCall { recipient: String },
}

/// Streaming parser for official Muse Glimmer 1.5 recipient-framed assistant turns.
pub struct GlimmerStreamParser {
    state: RecipientState,
    buf: String,
    tool_index: usize,
}

impl Default for GlimmerStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl GlimmerStreamParser {
    pub fn new() -> Self {
        Self {
            state: RecipientState::Header,
            buf: String::new(),
            tool_index: 0,
        }
    }

    pub fn push_token_text(&mut self, piece: &str) -> Vec<ParsedStreamEvent> {
        self.buf.push_str(piece);
        let mut events = Vec::new();
        loop {
            let before_len = self.buf.len();
            let before_state = self.state.clone();
            self.step(&mut events);
            if self.buf.len() == before_len && self.state == before_state {
                break;
            }
        }
        events
    }

    fn step(&mut self, events: &mut Vec<ParsedStreamEvent>) {
        match self.state.clone() {
            RecipientState::Header => {
                // Skip leading `<|eom|>` / `<|start|>assistant` if a new sub-message began
                while let Some(rest) = self.buf.strip_prefix("<|eom|>") {
                    self.buf = rest.to_string();
                }
                if let Some(rest) = self.buf.strip_prefix("<|start|>assistant") {
                    self.buf = rest.to_string();
                } else if self.buf.starts_with("<|eot|>") || self.buf.starts_with("<|end_of_text|>") {
                    self.buf.clear();
                    return;
                }
                if let Some(msg_pos) = self.buf.find("<|message|>") {
                    let header = self.buf[..msg_pos].trim().to_string();
                    self.buf.drain(..msg_pos + "<|message|>".len());
                    let recipient = header
                        .split("to=")
                        .nth(1)
                        .map(|s| s.trim())
                        .unwrap_or("user");
                    self.state = match recipient {
                        "self" => RecipientState::SelfReasoning,
                        "user" | "commentary" | "" => RecipientState::UserContent,
                        other => RecipientState::ToolCall {
                            recipient: other.to_string(),
                        },
                    };
                } else if self.buf.len() > 160 && !self.buf.contains("<|") {
                    // Fallback if a raw prompt didn't elicit a header
                    let text = std::mem::take(&mut self.buf);
                    events.push(ParsedStreamEvent::ContentDelta(text));
                    self.state = RecipientState::UserContent;
                }
            }
            RecipientState::SelfReasoning => {
                if let Some((end_pos, tok_len)) = find_end_marker(&self.buf) {
                    let text: String = self.buf.drain(..end_pos).collect();
                    self.buf.drain(..tok_len);
                    if !text.is_empty() {
                        events.push(ParsedStreamEvent::ReasoningDelta(text));
                    }
                    self.state = RecipientState::Header;
                } else if let Some(safe) = safe_prefix_len(&self.buf, 16) {
                    if safe > 0 {
                        let text: String = self.buf.drain(..safe).collect();
                        events.push(ParsedStreamEvent::ReasoningDelta(text));
                    }
                }
            }
            RecipientState::UserContent => {
                if let Some(atem_pos) = self.buf.find("<atem:function_calls>") {
                    if atem_pos > 0 {
                        let text: String = self.buf.drain(..atem_pos).collect();
                        events.push(ParsedStreamEvent::ContentDelta(text));
                    }
                    self.state = RecipientState::ToolCall {
                        recipient: String::new(),
                    };
                    return;
                }
                if let Some((end_pos, tok_len)) = find_end_marker(&self.buf) {
                    let text: String = self.buf.drain(..end_pos).collect();
                    self.buf.drain(..tok_len);
                    if !text.is_empty() {
                        events.push(ParsedStreamEvent::ContentDelta(text));
                    }
                    self.state = RecipientState::Header;
                } else if let Some(safe) = safe_prefix_len(&self.buf, 24) {
                    if safe > 0 {
                        let text: String = self.buf.drain(..safe).collect();
                        events.push(ParsedStreamEvent::ContentDelta(text));
                    }
                }
            }
            RecipientState::ToolCall { recipient } => {
                if let Some(end_atem) = self.buf.find("</atem:function_calls>") {
                    let block: String = self
                        .buf
                        .drain(..end_atem + "</atem:function_calls>".len())
                        .collect();
                    if let Some(ev) = parse_atem_block(&block, &recipient, self.tool_index) {
                        self.tool_index += 1;
                        events.push(ev);
                    }
                    self.state = RecipientState::Header;
                } else if let Some((end_pos, tok_len)) = find_end_marker(&self.buf) {
                    let block: String = self.buf.drain(..end_pos).collect();
                    self.buf.drain(..tok_len);
                    if let Some(ev) = parse_atem_block(&block, &recipient, self.tool_index) {
                        self.tool_index += 1;
                        events.push(ev);
                    }
                    self.state = RecipientState::Header;
                }
            }
        }
    }

    pub fn flush(&mut self) -> Vec<ParsedStreamEvent> {
        let mut out = Vec::new();
        if self.buf.is_empty() {
            return out;
        }
        let rem = std::mem::take(&mut self.buf);
        let cleaned = rem
            .replace("<|eom|>", "")
            .replace("<|eot|>", "")
            .replace("<|end_of_text|>", "");
        if cleaned.is_empty() {
            return out;
        }
        match &self.state {
            RecipientState::SelfReasoning => {
                out.push(ParsedStreamEvent::ReasoningDelta(cleaned));
            }
            RecipientState::ToolCall { recipient } => {
                if let Some(ev) = parse_atem_block(&cleaned, recipient, self.tool_index) {
                    self.tool_index += 1;
                    out.push(ev);
                }
            }
            RecipientState::UserContent | RecipientState::Header => {
                if !cleaned.starts_with("<|start|>") {
                    out.push(ParsedStreamEvent::ContentDelta(cleaned));
                }
            }
        }
        out
    }
}

fn find_end_marker(s: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for marker in ["<|eom|>", "<|eot|>", "<|end_of_text|>"] {
        if let Some(pos) = s.find(marker) {
            if best.map(|(bp, _)| pos < bp).unwrap_or(true) {
                best = Some((pos, marker.len()));
            }
        }
    }
    best
}

fn safe_prefix_len(s: &str, guard_bytes: usize) -> Option<usize> {
    if let Some(lt) = s.rfind('<') {
        if s.len() - lt <= guard_bytes {
            return Some(lt);
        }
    }
    if s.len() > guard_bytes {
        let mut cut = s.len() - guard_bytes;
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        return Some(cut);
    }
    None
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_atem_block(block: &str, fallback_name: &str, index: usize) -> Option<ParsedStreamEvent> {
    let name = if let Some(inv) = block.find("<atem:invoke") {
        let rest = &block[inv..];
        let ns = rest.find("name=\"")? + 6;
        let ne = rest[ns..].find('"')? + ns;
        unescape_attr(&rest[ns..ne])
    } else if !fallback_name.is_empty() {
        fallback_name.to_string()
    } else {
        return None;
    };

    let mut args = Map::new();
    let mut cursor = 0usize;
    while let Some(p0) = block[cursor..].find("<atem:parameter") {
        let p_abs = cursor + p0;
        let rest = &block[p_abs..];
        let Some(ns) = rest.find("name=\"") else { break };
        let key_start = ns + 6;
        let Some(key_end_rel) = rest[key_start..].find('"') else { break };
        let key = unescape_attr(&rest[key_start..key_start + key_end_rel]);
        let Some(gt_rel) = rest[key_start + key_end_rel..].find('>') else { break };
        let val_start = p_abs + key_start + key_end_rel + gt_rel + 1;
        let Some(val_end_rel) = block[val_start..].find("</atem:parameter>") else { break };
        let raw_val = &block[val_start..val_start + val_end_rel];
        // Official template rule: lists/objects/booleans/numbers may be JSON; keep strings verbatim (do NOT strip spaces!)
        let trimmed = raw_val.trim();
        let json_val = if (trimmed.starts_with('{') && trimmed.ends_with('}'))
            || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            || trimmed == "true"
            || trimmed == "false"
            || trimmed == "null"
        {
            serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(raw_val.to_string()))
        } else if !trimmed.is_empty()
            && raw_val == trimmed
            && (trimmed.parse::<i64>().is_ok() || trimmed.parse::<f64>().is_ok())
            && !(trimmed.starts_with('0') && trimmed.len() > 1 && !trimmed.starts_with("0."))
        {
            serde_json::from_str::<Value>(trimmed).unwrap_or_else(|_| Value::String(raw_val.to_string()))
        } else {
            Value::String(raw_val.to_string())
        };
        args.insert(key, json_val);
        cursor = val_start + val_end_rel + "</atem:parameter>".len();
    }

    let arguments = serde_json::to_string(&Value::Object(args)).ok()?;
    Some(ParsedStreamEvent::ToolCall {
        index: index as u32,
        id: format!("call_{index}_{name}"),
        name,
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_protocol::{ChatMessage, ContentPart};

    #[test]
    fn render_matches_official_glimmer_framing() {
        let req = ChatCompletionRequest {
            model: "muse-glimmer-1.5-30b-int4".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text("Hello!".into())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            tools: None,
            tool_choice: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            stop: None,
            reasoning_effort: Some(serde_json::json!("medium")),
            seed: None,
        };
        let p = render_glimmer_prompt(&req, ReasoningEffort::High);
        assert!(p.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(p.contains("Reasoning strength: 32."));
        assert!(p.contains("<|start|>user<|message|>Hello!<|eot|><|start|>assistant"));
    }

    #[test]
    fn parser_splits_reasoning_tool_call_and_user_reply() {
        let mut parser = GlimmerStreamParser::new();
        let stream = " to=self<|message|>Plan step.<|eom|><|start|>assistant to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">src/main.rs</atem:parameter>\n<atem:parameter name=\"limit\">50</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=user<|message|>Done!<|eot|>";
        let mut events = Vec::new();
        for ch in stream.as_bytes().chunks(5) {
            events.extend(parser.push_token_text(std::str::from_utf8(ch).unwrap()));
        }
        events.extend(parser.flush());

        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                ParsedStreamEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = events
            .iter()
            .filter_map(|e| match e {
                ParsedStreamEvent::ContentDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let tools: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ParsedStreamEvent::ToolCall { name, arguments, .. } => Some((name.clone(), arguments.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Plan step.");
        assert_eq!(content, "Done!");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, "read_file");
        let parsed: Value = serde_json::from_str(&tools[0].1).unwrap();
        assert_eq!(parsed["path"], "src/main.rs");
        assert_eq!(parsed["limit"], 50);
    }

    #[test]
    fn render_rejects_media_placeholder() {
        let req = ChatCompletionRequest {
            model: "glimmer".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Parts(vec![ContentPart {
                    kind: "image".into(),
                    text: None,
                    image_url: None,
                }])),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            tools: None,
            tool_choice: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_completion_tokens: None,
            stream: None,
            stop: None,
            reasoning_effort: None,
            seed: None,
        };
        let p = render_glimmer_prompt(&req, ReasoningEffort::High);
        assert_eq!(p, "<unsupported_media>");
    }
}
