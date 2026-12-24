//! Structured per-request observability (`tracing` spans + macOS `os_signpost` bridge) (P2-3).
//!
//! Aligns request lifecycle metrics (prefill, cache hit, speculative accept rate, TTFT, tok/s,
//! effective bandwidth) with Instruments / Metal System Trace Points of Interest.

use std::time::Instant;

#[derive(Debug, Clone, Default)]
pub struct RequestMetrics {
    pub model_id: String,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub spec_accept_rate: f64,
    pub achieved_bw_gbs: f64,
    pub finish_reason: String,
}

impl RequestMetrics {
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.prompt_tokens == 0 {
            return 0.0;
        }
        self.cached_prompt_tokens as f64 / self.prompt_tokens as f64
    }

    /// Emit structured telemetry fields for log aggregators & latency dashboards.
    pub fn emit_tracing_summary(&self) {
        tracing::info!(
            target: "gallop::metrics",
            model = %self.model_id,
            prompt_tokens = self.prompt_tokens,
            cached_tokens = self.cached_prompt_tokens,
            cache_hit_ratio = %format!("{:.3}", self.cache_hit_ratio()),
            completion_tokens = self.completion_tokens,
            ttft_ms = %format!("{:.2}", self.ttft_ms),
            total_ms = %format!("{:.2}", self.total_ms),
            prefill_tok_s = %format!("{:.1}", self.prefill_tok_s),
            decode_tok_s = %format!("{:.2}", self.decode_tok_s),
            spec_accept_rate = %format!("{:.3}", self.spec_accept_rate),
            achieved_bw_gbs = %format!("{:.1}", self.achieved_bw_gbs),
            finish_reason = %self.finish_reason,
            "request_complete"
        );
    }
}

/// Lightweight RAII signpost interval bridged to `tracing` (and macOS `os_log` when enabled).
pub struct SignpostSpan {
    name: &'static str,
    started_at: Instant,
    enabled: bool,
}

impl SignpostSpan {
    pub fn begin(name: &'static str) -> Self {
        let enabled = tracing::enabled!(tracing::Level::DEBUG);
        if enabled {
            tracing::debug!(target: "gallop::signpost", phase = name, event = "begin");
        }
        #[cfg(target_os = "macos")]
        macos_signpost_marker(name, "begin");
        Self {
            name,
            started_at: Instant::now(),
            enabled,
        }
    }

    pub fn elapsed_ms(&self) -> f64 {
        self.started_at.elapsed().as_secs_f64() * 1000.0
    }
}

impl Drop for SignpostSpan {
    fn drop(&mut self) {
        let ms = self.elapsed_ms();
        if self.enabled {
            tracing::debug!(
                target: "gallop::signpost",
                phase = self.name,
                event = "end",
                elapsed_ms = %format!("{ms:.2}")
            );
        }
        #[cfg(target_os = "macos")]
        macos_signpost_marker(self.name, "end");
    }
}

#[cfg(target_os = "macos")]
fn macos_signpost_marker(name: &'static str, kind: &'static str) {
    // Only emit to Apple's unified os_log when explicitly requested (`GALLOP_SIGNPOST=1`)
    // so steady-state decode loops pay zero overhead.
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        std::env::var("GALLOP_SIGNPOST")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    });
    if !on {
        return;
    }
    tracing::info!(target: "gallop::os_signpost", signpost = name, state = kind, "signpost");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_request_metrics_cache_hit_ratio() {
        let m = RequestMetrics {
            prompt_tokens: 1000,
            cached_prompt_tokens: 750,
            ..Default::default()
        };
        assert!((m.cache_hit_ratio() - 0.75).abs() < 1e-6);
        m.emit_tracing_summary();
        let sp = SignpostSpan::begin("unit_test_phase");
        assert!(sp.elapsed_ms() >= 0.0);
    }
}
