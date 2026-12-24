//! MSL 3.2 GPU compute runtime (with Metal 4 Tensor API forward path) for Apple Silicon.
//!
//! Uses `objc2-metal` directly with zero-copy unified memory buffers (`StorageModeShared` /
//! `newBufferWithBytesNoCopy`), lazy per-family shader compilation with optional `.metallib`
//! & `MTLBinaryArchive` disk caching, `MTLCounterSampleBuffer` bandwidth ledger profiling,
//! `MTLIndirectCommandBuffer` compute replay, and `MTLResidencySet` pinning.

pub mod context;
pub mod glimmer_kernels;
pub mod icb;
pub mod kernels;
pub mod profiler;
pub mod qwen4_kernels;

pub use context::*;
pub use glimmer_kernels::*;
pub use icb::*;
pub use kernels::*;
pub use objc2::runtime::ProtocolObject;
pub use profiler::*;
pub use qwen4_kernels::*;
