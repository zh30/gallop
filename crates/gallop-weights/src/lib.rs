//! Exact model specifications, zero-copy safetensors weight loaders, and quantization math
//! for `thinkingmachines/Inkling-2-Mini` and `Qwen/Qwen4-35B-A3B` (MLX affine 4/8-bit).

pub mod loader;
pub mod quant;
pub mod qwen4;
pub mod spec;

pub use loader::*;
pub use quant::*;
pub use qwen4::*;
pub use spec::*;
