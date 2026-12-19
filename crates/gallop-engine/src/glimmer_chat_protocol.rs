//! Muse Glimmer 1.5 chat template (ATEM tools + reasoning effort) and stream parser.

use crate::chat_protocol::ParsedStreamEvent;
use gallop_protocol::{
    ChatCompletionRequest, ChatMessage, MessageContent, ReasoningEffort, ToolDefinition,
};
use serde_json::{Map, Value};
use std::collections::HashMap;

pub const GLIMMER_BOS_ID: u32 = 200_000;
pub const GLIMMER_EOS_ID: u32 = 200_001;

fn flatten_content(content: &Option<MessageContent>) -> String {
    match content {
        None => String::new(),
        Some(MessageContent::Text(s)) => s.clone(),
        Some(MessageContent::Parts(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.kind.as_str() {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = &p.text {
                            out.push_str(t);
                        }
                    }
                    "image" | "image_url" | "video" | "video_url" | "audio" | "audio_url" => {
                        return String::from("<unsupported_media>");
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

pub fn resolve_glimmer_effort(
    req: &ChatCompletionRequest,
    default_effort: ReasoningEffort,
) -> &'static str {
    if let Some(val) = &req.reasoning_effort {
        if let Some(s) = val.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "low" => "low",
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

fn render_tool_defs(tools: &[ToolDefinition]) -> String {
    let mut s = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n\
<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
Here are the functions available in JSONSchema format:\n",
    );
    for t in tools {
        let obj = serde_json::json!({
            "name": t.function.name,
            "description": t.function.description.as_deref().unwrap_or(""),
            "parameters": t.function.parameters.clone().unwrap_or_else(|| serde_json::json!({"type":"object","properties":{}})),
        });
        s.push_str(&serde_json::to_string(&obj).unwrap_or_default());
        s.push('\n');
    }
    s
}

pub fn render_glimmer_prompt(
    req: &ChatCompletionRequest,
    default_effort: ReasoningEffort,
) -> String {
    let effort = resolve_glimmer_effort(req, default_effort);
    let mut out = String::new();
    if let Some(tools) = &req.tools {
        if !tools.is_empty() {
            out.push_str(&render_tool_defs(tools));
        }
    }
    out.push_str(&format!("<|begin_of_text|>reasoning_effort={effort}\n"));
    for msg in &req.messages {
        let role = msg.role.as_str();
        let body = flatten_content(&msg.content);
        if body == "<unsupported_media>" {
            continue;
        }
        out.push_str(&format!("<|start_header|>{role}<|end_header|>\n"));
        if role == "assistant" {
            if let Some(calls) = &msg.tool_calls {
                for tc in calls {
                    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
                    out.push_str(&tc.function.name);
                    out.push_str("\">\n");
                    if let Ok(args) = serde_json::from_str::<Map<String, Value>>(&tc.function.arguments) {
                        for (k, v) in args {
                            out.push_str(&format!("<atem:parameter name=\"{k}\">"));
                            out.push_str(&v.to_string());
                            out.push_str("</atem:parameter>\n");
                        }
                    }
                    out.push_str("</atem:invoke>\n</atem:function_calls>");
                }
            }
        }
        out.push_str(&body);
        if role == "tool" {
            if let Some(id) = &msg.tool_call_id {
                out.push_str(&format!("\n<|tool_result|>{id}"));
            }
        }
        out.push_str("\n");
    }
    out.push_str("<|start_header|>assistant<|end_header|>\n");
    out
}

#[derive(Default)]
pub struct GlimmerStreamParser {
    buf: String,
}

impl GlimmerStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_token_text(&mut self, piece: &str) -> Vec<ParsedStreamEvent> {
        self.buf.push_str(piece);
        let mut events = Vec::new();
        while let Some(ev) = self.try_emit() {
            events.push(ev);
        }
        events
    }

    fn try_emit(&mut self) -> Option<ParsedStreamEvent> {
        if let Some(i) = self.buf.find("<atem:function_calls>") {
            if i > 0 {
                let t = self.buf.drain(..i).collect::<String>();
                return Some(ParsedStreamEvent::ContentDelta(t));
            }
            if let Some(end) = self.buf.find("</atem:function_calls>") {
                let block = self.buf.drain(..end + "</atem:function_calls>".len()).collect::<String>();
                if let Some(ev) = parse_atem_block(&block) {
                    return Some(ev);
                }
            }
            return None;
        }
        if self.buf.len() > 64 {
            let take = self.buf.len() - 32;
            let chunk: String = self.buf.drain(..take).collect();
            return Some(ParsedStreamEvent::ContentDelta(chunk));
        }
        None
    }

    pub fn flush(&mut self) -> Vec<ParsedStreamEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            out.push(ParsedStreamEvent::ContentDelta(self.buf.clone()));
            self.buf.clear();
        }
        out
    }
}

fn parse_atem_block(block: &str) -> Option<ParsedStreamEvent> {
    let name_start = block.find("name=\"")? + 6;
    let name_end = block[name_start..].find('"')? + name_start;
    let name = block[name_start..name_end].to_string();
    let mut args = HashMap::new();
    let mut cursor = name_end;
    while let Some(p0) = block[cursor..].find("<atem:parameter name=\"") {
        let base = cursor + p0 + "<atem:parameter name=\"".len();
        let pend = block[base..].find('"')? + base;
        let key = block[base..pend].to_string();
        let vstart = block[pend..].find('>')? + pend + 1;
        let vend = block[vstart..].find("</atem:parameter>")? + vstart;
        args.insert(key, block[vstart..vend].trim().to_string());
        cursor = vend;
    }
    let arguments = serde_json::to_string(&args).ok()?;
    Some(ParsedStreamEvent::ToolCall {
        index: 0,
        id: format!("call_{name}"),
        name,
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_protocol::ContentPart;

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
        assert!(!p.contains("<|patch|>"));
    }
}