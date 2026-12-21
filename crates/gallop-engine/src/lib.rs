//! Multi-architecture local inference engine for Apple Silicon M2 Max 64GB:
//! - Inkling 2 Mini: 48-logical-layer looped MoE + DSpark speculative decoding + Radix Prefix Cache
//! - Qwen4-35B-A3B: 40-layer Gated DeltaNet + QSA Sparse Attention + Hyper-Connections + zero-copy mmap PLE + Switch-MoE

pub mod chat_protocol;
pub mod dspark;
pub mod glimmer_cache;
pub mod glimmer_model;
pub mod glimmer_chat_protocol;
pub mod glimmer_dflash2;
pub mod model;
pub mod qwen4_cache;
pub mod qwen4_chat_protocol;
pub mod qwen4_model;
pub mod radix_cache;
pub mod runtime;
pub mod speculator;

pub use chat_protocol::*;
pub use dspark::*;
pub use glimmer_cache::*;
pub use glimmer_model::*;
pub use glimmer_chat_protocol::*;
pub use glimmer_dflash2::*;
pub use model::*;
pub use qwen4_cache::*;
pub use qwen4_chat_protocol::*;
pub use qwen4_model::*;
pub use radix_cache::*;
pub use runtime::*;
pub use speculator::*;
