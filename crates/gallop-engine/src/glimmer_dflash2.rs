//! Optional DFlash-2 speculative decoding for Muse Glimmer 1.5 (disabled unless draft weights load).

use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct GlimmerDflash2Stats {
    pub enabled: bool,
    pub loaded: bool,
    pub avg_accepted_tokens: f32,
}

pub struct GlimmerDflash2Engine {
  pub stats: GlimmerDflash2Stats,
}

impl GlimmerDflash2Engine {
    pub fn new(enabled: bool) -> Self {
        Self {
            stats: GlimmerDflash2Stats {
                enabled,
                loaded: false,
                avg_accepted_tokens: 0.0,
            },
        }
    }

    pub fn try_load_draft_dir(&mut self, _draft_dir: &Path) -> bool {
        // Phase-2: load `Muse-Glimmer-1.5-30B-INT4-assistant` safetensors and verify greedy parity.
        self.stats.loaded = false;
        false
    }

    pub fn should_use_speculation(&self) -> bool {
        self.stats.enabled && self.stats.loaded
    }
}