//! Metal Indirect Command Buffer (`MTLIndirectCommandBuffer`) compute recorder (P0-3).
//!
//! Records a sequence of compute dispatches ONCE and replays them across tokens by only
//! updating small constant buffers in UMA (eliminating per-token CPU encoder overhead).

use crate::context::{MetalBuffer, MetalContext, MetalError};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLDevice, MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor,
    MTLIndirectCommandType, MTLIndirectComputeCommand, MTLResource, MTLResourceOptions,
    MTLResourceUsage, MTLSize,
};

pub struct ComputeDispatchSpec<'a> {
    pub pipeline: &'a ProtocolObject<dyn MTLComputePipelineState>,
    pub buffers: &'a [(&'a MetalBuffer, usize)],
    pub grid_threadgroups: MTLSize,
    pub threads_per_threadgroup: MTLSize,
    pub barrier_after: bool,
}

/// Reusable GPU Indirect Command Buffer holding pre-recorded compute dispatches.
pub struct ComputeIcbPlan {
    icb: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    cmd_count: usize,
}

// SAFETY: Indirect command buffers are executed sequentially on the single Metal queue owner.
unsafe impl Send for ComputeIcbPlan {}
unsafe impl Sync for ComputeIcbPlan {}

impl ComputeIcbPlan {
    /// Allocate an `MTLIndirectCommandBuffer` sized for `max_commands` compute dispatches.
    pub fn new(
        ctx: &MetalContext,
        max_commands: usize,
        max_kernel_buffers: usize,
    ) -> Result<Self, MetalError> {
        let desc = MTLIndirectCommandBufferDescriptor::new();
        desc.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
        desc.setInheritPipelineState(false);
        desc.setInheritBuffers(false);
        desc.setMaxKernelBufferBindCount(max_kernel_buffers.max(1));

        // SAFETY: descriptor configures compute-only concurrent dispatch with valid buffer/command counts.
        let icb = unsafe {
            ctx.device
                .newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                    &desc,
                    max_commands.max(1),
                    MTLResourceOptions::StorageModeShared,
                )
        }
        .ok_or_else(|| {
                MetalError::PipelineCreation(
                    "MTLIndirectCommandBuffer".into(),
                    "device failed to create compute ICB".into(),
                )
            })?;

        Ok(Self { icb, cmd_count: 0 })
    }

    pub fn command_count(&self) -> usize {
        self.cmd_count
    }

    /// Encode a single compute dispatch into slot `index` of this ICB.
    pub fn record_dispatch(
        &mut self,
        index: usize,
        spec: ComputeDispatchSpec<'_>,
    ) -> Result<(), MetalError> {
        // SAFETY: caller ensures `index` fits inside `self.icb.size()`.
        let cmd: Retained<ProtocolObject<dyn MTLIndirectComputeCommand>> =
            unsafe { self.icb.indirectComputeCommandAtIndex(index) };
        cmd.setComputePipelineState(spec.pipeline);
        for (buf_idx, (buf, off)) in spec.buffers.iter().enumerate() {
            // SAFETY: buffer lifetime is guaranteed by caller through `execute_sync` / `encode_replay`.
            unsafe {
                cmd.setKernelBuffer_offset_atIndex(&buf.raw, *off, buf_idx);
            }
        }
        cmd.concurrentDispatchThreadgroups_threadsPerThreadgroup(
            spec.grid_threadgroups,
            spec.threads_per_threadgroup,
        );
        if spec.barrier_after {
            cmd.setBarrier();
        }
        if index + 1 > self.cmd_count {
            self.cmd_count = index + 1;
        }
        Ok(())
    }

    /// Encode replay of all recorded commands into `enc`, declaring resource residency for `used_buffers`.
    pub fn encode_replay(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        used_buffers: &[&MetalBuffer],
    ) {
        if self.cmd_count == 0 {
            return;
        }
        for buf in used_buffers {
            let res: &ProtocolObject<dyn MTLResource> = buf.raw.as_ref();
            enc.useResource_usage(res, MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
        // SAFETY: all commands in `0..self.cmd_count` were recorded and resources declared above.
        unsafe {
            enc.executeCommandsInBuffer_withRange(&self.icb, NSRange::new(0, self.cmd_count));
        }
    }

    /// Execute the pre-recorded ICB synchronously on `ctx.queue`.
    pub fn execute_sync(
        &self,
        ctx: &MetalContext,
        used_buffers: &[&MetalBuffer],
    ) -> Result<(), MetalError> {
        let cb = ctx.new_command_buffer();
        let enc = cb.computeCommandEncoder().ok_or_else(|| {
            MetalError::CommandBufferFailed("failed to create compute encoder for ICB".into())
        })?;
        self.encode_replay(&enc, used_buffers);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ShaderFamily;

    #[test]
    fn test_compute_icb_record_once_replay_twice() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        if ctx.ensure_family(ShaderFamily::Common).is_err() {
            return;
        }
        let Ok(pso) = ctx.pipeline_with_constants(
            ShaderFamily::Common,
            "gallop_spec_scale_f32",
            &[(0, 1), (1, 0)],
        ) else {
            return;
        };
        let inp = ctx.alloc_from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let out = ctx.alloc_buffer(16).unwrap();
        let n_buf = ctx.alloc_from_slice(&[4u32]).unwrap();
        let scale_buf = ctx.alloc_from_slice(&[2.0f32]).unwrap();
        let cap_buf = ctx.alloc_from_slice(&[0.0f32]).unwrap();

        let Ok(mut plan) = ComputeIcbPlan::new(&ctx, 1, 5) else {
            return;
        };
        plan.record_dispatch(
            0,
            ComputeDispatchSpec {
                pipeline: pso,
                buffers: &[
                    (&inp, 0),
                    (&out, 0),
                    (&n_buf, 0),
                    (&scale_buf, 0),
                    (&cap_buf, 0),
                ],
                grid_threadgroups: MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                threads_per_threadgroup: MTLSize {
                    width: 4,
                    height: 1,
                    depth: 1,
                },
                barrier_after: true,
            },
        )
        .unwrap();

        // First replay with scale = 2.0
        plan.execute_sync(&ctx, &[&inp, &out, &n_buf, &scale_buf, &cap_buf])
            .unwrap();
        assert_eq!(out.as_slice::<f32>(), &[2.0, 4.0, 6.0, 8.0]);

        // Update ONLY the constant buffer and replay the exact same ICB!
        let mut scale_mut = scale_buf;
        scale_mut.as_mut_slice::<f32>()[0] = 5.0;
        plan.execute_sync(&ctx, &[&inp, &out, &n_buf, &scale_mut, &cap_buf])
            .unwrap();
        assert_eq!(out.as_slice::<f32>(), &[5.0, 10.0, 15.0, 20.0]);
    }
}
