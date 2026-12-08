//! Shared IPC (Unix Domain Socket), telemetry, configuration, and OpenAI-compatible
//! API protocol definitions shared between `gallopd` (inference daemon) and `gallop-app` (GPUI UI).

pub mod anthropic;
pub mod ipc;
pub mod openai;

pub use anthropic::*;
pub use ipc::*;
pub use openai::*;
