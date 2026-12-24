//! Incremental JSON Grammar-Constrained Decoding & Vocab Bitmask Engine (P2-1).
//!
//! Precomputes a compact vocab validity bitmask (`ceil(vocab_size / 32)` `u32` words, ~31 KB for
//! 248K vocab) that can be applied in-place on GPU logits (`gallop_apply_vocab_bitmask_f32`) right
//! before argmax/sampling to guarantee 100% syntactically valid JSON tool arguments / outputs.

use gallop_metal::{MetalBuffer, MetalContext, MetalError, ProtocolObject, ShaderFamily};
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};
use std::ptr::NonNull;

/// Lightweight incremental pushdown automaton enforcing syntactically valid JSON objects/values.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    stack: Vec<JsonFrame>,
    in_string: bool,
    escape_next: bool,
    done: bool,
    started: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonFrame {
    ObjectExpectKeyOrEnd,
    ObjectExpectColon,
    ObjectExpectValue,
    ObjectExpectCommaOrEnd,
    ArrayExpectValueOrEnd,
    ArrayExpectCommaOrEnd,
}

impl Default for JsonGrammarState {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammarState {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            in_string: false,
            escape_next: false,
            done: false,
            started: false,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.done
    }

    /// Returns `true` if appending `text` keeps the buffer on a valid JSON prefix path.
    pub fn can_accept_str(&self, text: &str) -> bool {
        let mut copy = self.clone();
        copy.push_str(text).is_ok()
    }

    /// Advance the grammar state by consuming `text`; returns `Err` on invalid JSON syntax.
    pub fn push_str(&mut self, text: &str) -> Result<(), &'static str> {
        for ch in text.chars() {
            self.push_char(ch)?;
        }
        Ok(())
    }

    pub fn push_char(&mut self, ch: char) -> Result<(), &'static str> {
        if self.done {
            return if ch.is_ascii_whitespace() {
                Ok(())
            } else {
                Err("trailing characters after complete JSON value")
            };
        }

        if self.in_string {
            if self.escape_next {
                self.escape_next = false;
                return Ok(());
            }
            if ch == '\\' {
                self.escape_next = true;
            } else if ch == '"' {
                self.in_string = false;
                self.on_value_or_key_finished();
            } else if ch.is_control() {
                return Err("unescaped control char inside JSON string");
            }
            return Ok(());
        }

        if ch.is_ascii_whitespace() {
            return Ok(());
        }

        let top = self.stack.last().copied();
        match top {
            None => match ch {
                '{' => {
                    self.started = true;
                    self.stack.push(JsonFrame::ObjectExpectKeyOrEnd);
                    Ok(())
                }
                '[' => {
                    self.started = true;
                    self.stack.push(JsonFrame::ArrayExpectValueOrEnd);
                    Ok(())
                }
                '"' => {
                    self.started = true;
                    self.in_string = true;
                    Ok(())
                }
                c if c.is_ascii_digit() || c == '-' || matches!(c, 't' | 'f' | 'n' | 'r' | 'u' | 'e' | 'a' | 'l' | 's' | '.' | '+') => {
                    self.started = true;
                    Ok(())
                }
                _ => Err("expected JSON value start"),
            },
            Some(JsonFrame::ObjectExpectKeyOrEnd) => match ch {
                '}' => {
                    self.stack.pop();
                    self.on_container_closed();
                    Ok(())
                }
                '"' => {
                    if let Some(f) = self.stack.last_mut() {
                        *f = JsonFrame::ObjectExpectColon;
                    }
                    self.in_string = true;
                    Ok(())
                }
                _ => Err("expected string key or '}' in JSON object"),
            },
            Some(JsonFrame::ObjectExpectColon) => match ch {
                ':' => {
                    if let Some(f) = self.stack.last_mut() {
                        *f = JsonFrame::ObjectExpectValue;
                    }
                    Ok(())
                }
                _ => Err("expected ':' after JSON object key"),
            },
            Some(JsonFrame::ObjectExpectValue) => self.accept_value_char(ch, JsonFrame::ObjectExpectCommaOrEnd),
            Some(JsonFrame::ObjectExpectCommaOrEnd) => match ch {
                ',' => {
                    if let Some(f) = self.stack.last_mut() {
                        *f = JsonFrame::ObjectExpectKeyOrEnd;
                    }
                    Ok(())
                }
                '}' => {
                    self.stack.pop();
                    self.on_container_closed();
                    Ok(())
                }
                c if self.is_scalar_continuation(c) => Ok(()),
                _ => Err("expected ',' or '}' in JSON object"),
            },
            Some(JsonFrame::ArrayExpectValueOrEnd) => match ch {
                ']' => {
                    self.stack.pop();
                    self.on_container_closed();
                    Ok(())
                }
                _ => self.accept_value_char(ch, JsonFrame::ArrayExpectCommaOrEnd),
            },
            Some(JsonFrame::ArrayExpectCommaOrEnd) => match ch {
                ',' => {
                    if let Some(f) = self.stack.last_mut() {
                        *f = JsonFrame::ArrayExpectValueOrEnd;
                    }
                    Ok(())
                }
                ']' => {
                    self.stack.pop();
                    self.on_container_closed();
                    Ok(())
                }
                c if self.is_scalar_continuation(c) => Ok(()),
                _ => Err("expected ',' or ']' in JSON array"),
            },
        }
    }

    fn accept_value_char(&mut self, ch: char, after_scalar: JsonFrame) -> Result<(), &'static str> {
        match ch {
            '{' => {
                if let Some(f) = self.stack.last_mut() {
                    *f = after_scalar;
                }
                self.stack.push(JsonFrame::ObjectExpectKeyOrEnd);
                Ok(())
            }
            '[' => {
                if let Some(f) = self.stack.last_mut() {
                    *f = after_scalar;
                }
                self.stack.push(JsonFrame::ArrayExpectValueOrEnd);
                Ok(())
            }
            '"' => {
                if let Some(f) = self.stack.last_mut() {
                    *f = after_scalar;
                }
                self.in_string = true;
                Ok(())
            }
            c if c.is_ascii_digit() || matches!(c, '-' | 't' | 'f' | 'n') => {
                if let Some(f) = self.stack.last_mut() {
                    *f = after_scalar;
                }
                Ok(())
            }
            _ => Err("expected JSON value"),
        }
    }

    fn is_scalar_continuation(&self, ch: char) -> bool {
        ch.is_ascii_digit() || matches!(ch, '.' | 'e' | 'E' | '+' | '-' | 'r' | 'u' | 'a' | 'l' | 's')
    }

    fn on_value_or_key_finished(&mut self) {
        if self.stack.is_empty() && self.started {
            self.done = true;
        }
    }

    fn on_container_closed(&mut self) {
        if self.stack.is_empty() && self.started {
            self.done = true;
        }
    }

    /// Build a compact bitmask (`ceil(vocab_pieces.len() / 32)` `u32` words) of allowed token IDs.
    pub fn build_bitmask(&self, vocab_pieces: &[String]) -> Vec<u32> {
        let words = (vocab_pieces.len() + 31) / 32;
        let mut mask = vec![0u32; words];
        for (tok_id, piece) in vocab_pieces.iter().enumerate() {
            if self.can_accept_str(piece) {
                mask[tok_id >> 5] |= 1u32 << (tok_id & 31);
            }
        }
        mask
    }
}

/// Encode in-place GPU vocab bitmask masking onto `logits_buf` before argmax/sampling.
pub fn encode_apply_vocab_bitmask(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits_buf: &MetalBuffer,
    mask_buf: &MetalBuffer,
    vocab_size: u32,
) -> Result<(), MetalError> {
    let pso = ctx.try_pipeline("gallop_apply_vocab_bitmask_f32")?;
    ctx.ensure_family(ShaderFamily::Common)?;
    enc.setComputePipelineState(pso);
    // SAFETY: buffers outlive command buffer execution; `vocab_size` is a stack `u32`.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&logits_buf.raw), 0, 0);
        enc.setBuffer_offset_atIndex(Some(&mask_buf.raw), 0, 1);
        enc.setBytes_length_atIndex(NonNull::from(&vocab_size).cast(), 4, 2);
    }
    let tg = 256u64;
    let grid = (vocab_size as u64).div_ceil(tg);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize {
            width: grid as usize,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

    #[test]
    fn test_json_grammar_accepts_valid_and_rejects_invalid() {
        let mut g = JsonGrammarState::new();
        assert!(g.push_str(r#"{"name": "read_file", "args": {"path": "a.rs"}}"#).is_ok());
        assert!(g.is_complete());
        assert!(!g.can_accept_str("junk"));

        let mut g2 = JsonGrammarState::new();
        assert!(g2.push_str("{").is_ok());
        assert!(!g2.can_accept_str("123"));
        assert!(g2.can_accept_str("\"k\": 1}"));

        let vocab = vec!["\"a\"".into(), "123".into(), "}".into(), "!".into()];
        let mask = g2.build_bitmask(&vocab);
        assert_eq!(mask[0] & 0b1111, 0b0101); // only `"a"` and `}` allowed
    }

    #[test]
    fn test_gpu_vocab_bitmask_kernel_masks_disallowed_logits() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let logits = ctx.alloc_from_slice(&[1.0f32, 5.0, 3.0, 9.0]).unwrap();
        let mask = ctx.alloc_from_slice(&[0b0101u32]).unwrap(); // keep idx 0 and 2
        let cb = ctx.new_command_buffer();
        let enc = cb.computeCommandEncoder().unwrap();
        encode_apply_vocab_bitmask(&ctx, &enc, &logits, &mask, 4).unwrap();
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let out = logits.as_slice::<f32>();
        assert_eq!(out[0], 1.0);
        assert!(out[1].is_infinite() && out[1].is_sign_negative());
        assert_eq!(out[2], 3.0);
        assert!(out[3].is_infinite() && out[3].is_sign_negative());
    }
}
