//! Metal 4 / MSL 3.2 GPU compute runtime for Apple M2 Max (38-Core Apple8 GPU).
//!
//! Uses `objc2-metal` directly with zero-copy unified memory buffers (`StorageModeShared` /
//! `newBufferWithBytesNoCopy`), runtime-compiled MSL kernels (no external Xcode CLI dependency),
//! `MTLResidencySet` pinning, and minimal command buffer batching.

pub mod context;
pub mod glimmer_kernels;
pub mod kernels;
pub mod qwen4_kernels;

pub use context::*;
pub use glimmer_kernels::*;
pub use kernels::*;
pub use objc2::runtime::ProtocolObject;
pub use qwen4_kernels::*;
