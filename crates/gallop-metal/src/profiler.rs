//! Hardware `MTLCounterSampleBuffer` per-kernel bandwidth ledger & roofline profiler (P0-2).
//!
//! Uses Metal stage-boundary timestamp sampling (`MTLCommonCounterSetTimestamp`) when supported
//! by the GPU, and gracefully falls back to `cb.GPUEndTime() - cb.GPUStartTime()` otherwise.

use crate::context::MetalContext;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLCommonCounterSetTimestamp, MTLComputeCommandEncoder,
    MTLComputePassDescriptor, MTLCounterSampleBuffer, MTLCounterSampleBufferDescriptor,
    MTLCounterSamplingPoint, MTLCounterSet, MTLDevice, MTLStorageMode,
};
use std::collections::BTreeMap;

/// Effective M2 Max measured peak bandwidth (GB/s) used as the roofline denominator.
pub const DEFAULT_ROOFLINE_GBS: f64 = 305.0;

#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub name: String,
    pub dispatches: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub gpu_ms: f64,
}

impl LedgerEntry {
    pub fn total_bytes(&self) -> u64 {
        self.bytes_read.saturating_add(self.bytes_written)
    }

    pub fn achieved_gbs(&self) -> f64 {
        if self.gpu_ms <= 0.0 {
            return 0.0;
        }
        (self.total_bytes() as f64) / (self.gpu_ms * 1.0e6)
    }

    pub fn roofline_pct(&self, roofline_gbs: f64) -> f64 {
        if roofline_gbs <= 0.0 {
            return 0.0;
        }
        (self.achieved_gbs() / roofline_gbs) * 100.0
    }

    pub fn bound_kind(&self) -> &'static str {
        let bw = self.achieved_gbs();
        let avg_us = if self.dispatches > 0 {
            (self.gpu_ms * 1000.0) / self.dispatches as f64
        } else {
            0.0
        };
        if bw >= 250.0 {
            "BW-bound (near-roofline)"
        } else if avg_us < 12.0 || self.total_bytes() < 512 * 1024 {
            "Latency-bound (launch/barrier)"
        } else {
            "BW-underutilized"
        }
    }
}

/// Aggregates per-kernel-family GPU timings and declared bytes read/written into a structured report.
#[derive(Debug, Clone)]
pub struct BandwidthLedger {
    pub roofline_gbs: f64,
    pub hardware_counters_used: bool,
    entries: BTreeMap<String, LedgerEntry>,
}

impl Default for BandwidthLedger {
    fn default() -> Self {
        Self::new(DEFAULT_ROOFLINE_GBS)
    }
}

impl BandwidthLedger {
    pub fn new(roofline_gbs: f64) -> Self {
        Self {
            roofline_gbs,
            hardware_counters_used: false,
            entries: BTreeMap::new(),
        }
    }

    pub fn record(
        &mut self,
        name: &str,
        dispatches: u64,
        bytes_read: u64,
        bytes_written: u64,
        gpu_ms: f64,
    ) {
        let entry = self
            .entries
            .entry(name.to_string())
            .or_insert_with(|| LedgerEntry {
                name: name.to_string(),
                dispatches: 0,
                bytes_read: 0,
                bytes_written: 0,
                gpu_ms: 0.0,
            });
        entry.dispatches = entry.dispatches.saturating_add(dispatches);
        entry.bytes_read = entry.bytes_read.saturating_add(bytes_read);
        entry.bytes_written = entry.bytes_written.saturating_add(bytes_written);
        entry.gpu_ms += gpu_ms.max(0.0);
    }

    pub fn entries(&self) -> Vec<&LedgerEntry> {
        let mut list: Vec<&LedgerEntry> = self.entries.values().collect();
        list.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
        list
    }

    pub fn totals(&self) -> (u64, u64, f64, f64) {
        let mut dispatches = 0u64;
        let mut bytes = 0u64;
        let mut gpu_ms = 0.0f64;
        for e in self.entries.values() {
            dispatches += e.dispatches;
            bytes += e.total_bytes();
            gpu_ms += e.gpu_ms;
        }
        let bw = if gpu_ms > 0.0 {
            bytes as f64 / (gpu_ms * 1.0e6)
        } else {
            0.0
        };
        (dispatches, bytes, gpu_ms, bw)
    }

    pub fn format_table(&self) -> String {
        let source = if self.hardware_counters_used {
            "MTLCounterSampleBuffer (stage boundary)"
        } else {
            "MTLCommandBuffer GPUEndTime-GPUStartTime fallback"
        };
        let mut out = format!(
            "Bandwidth Ledger [source: {source}, roofline: {:.0} GB/s]\n\
             {:<24} {:>5} {:>9} {:>8} {:>9} {:>7}  {}\n\
             {}\n",
            self.roofline_gbs,
            "Kernel Family",
            "Disp",
            "Traffic",
            "GPU ms",
            "Eff GB/s",
            "Roof%",
            "Classification",
            "-".repeat(92)
        );
        for e in self.entries() {
            let mb = e.total_bytes() as f64 / (1024.0 * 1024.0);
            out.push_str(&format!(
                "{:<24} {:>5} {:>6.1} MB {:>8.3} {:>9.1} {:>6.1}%  {}\n",
                e.name,
                e.dispatches,
                mb,
                e.gpu_ms,
                e.achieved_gbs(),
                e.roofline_pct(self.roofline_gbs),
                e.bound_kind()
            ));
        }
        let (tot_d, tot_b, tot_ms, tot_bw) = self.totals();
        let tot_mb = tot_b as f64 / (1024.0 * 1024.0);
        let roof_pct = if self.roofline_gbs > 0.0 {
            (tot_bw / self.roofline_gbs) * 100.0
        } else {
            0.0
        };
        out.push_str(&format!(
            "{}\n{:<24} {:>5} {:>6.1} MB {:>8.3} {:>9.1} {:>6.1}%\n",
            "-".repeat(92),
            "TOTAL",
            tot_d,
            tot_mb,
            tot_ms,
            tot_bw,
            roof_pct
        ));
        out
    }
}

/// Optional hardware timestamp sampler backed by `MTLCounterSampleBuffer`.
pub struct HardwareTimestampSampler {
    sample_buf: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    max_samples: usize,
}

// SAFETY: MTLCounterSampleBuffer is only accessed sequentially from the profiler owner thread.
unsafe impl Send for HardwareTimestampSampler {}
unsafe impl Sync for HardwareTimestampSampler {}

impl HardwareTimestampSampler {
    pub fn new(ctx: &MetalContext, max_passes: usize) -> Self {
        let max_samples = (max_passes.max(1)) * 2;
        let sample_buf = Self::try_create_buffer(ctx, max_samples);
        Self {
            sample_buf,
            max_samples,
        }
    }

    pub fn is_hardware_backed(&self) -> bool {
        self.sample_buf.is_some()
    }

    fn try_create_buffer(
        ctx: &MetalContext,
        sample_count: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
        if !ctx
            .device
            .supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary)
        {
            return None;
        }
        let sets = ctx.device.counterSets()?;
        let ts_name = unsafe { MTLCommonCounterSetTimestamp };
        let mut chosen: Option<Retained<ProtocolObject<dyn MTLCounterSet>>> = None;
        for set in sets.iter() {
            if set.name().isEqualToString(ts_name) {
                chosen = Some(set);
                break;
            }
        }
        let counter_set = chosen?;
        let desc = MTLCounterSampleBufferDescriptor::new();
        desc.setCounterSet(Some(&counter_set));
        desc.setLabel(&NSString::from_str("gallop_bw_ledger_ts"));
        desc.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: `sample_count >= 2` is guaranteed by `new()`.
        unsafe {
            desc.setSampleCount(sample_count);
        }
        ctx.device
            .newCounterSampleBufferWithDescriptor_error(&desc)
            .ok()
    }

    /// Time a single compute pass closure using stage-boundary `MTLCounterSampleBuffer`
    /// timestamps (falling back to `cb.GPUEndTime() - cb.GPUStartTime()` if unavailable).
    /// Returns `(gpu_ms, used_hardware_counter)`.
    pub fn time_compute_pass<F>(&self, ctx: &MetalContext, record: F) -> (f64, bool)
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        let mut record_opt = Some(record);
        let cb = ctx.new_command_buffer();
        let using_counter = if let Some(sb) = &self.sample_buf {
            if self.max_samples >= 2 {
                let pass_desc = MTLComputePassDescriptor::new();
                let attachments = pass_desc.sampleBufferAttachments();
                // SAFETY: slot 0 is always valid on `MTLComputePassSampleBufferAttachmentDescriptorArray`.
                let att = unsafe { attachments.objectAtIndexedSubscript(0) };
                att.setSampleBuffer(Some(sb));
                // SAFETY: indices 0 and 1 are within `0..self.max_samples`.
                unsafe {
                    att.setStartOfEncoderSampleIndex(0);
                    att.setEndOfEncoderSampleIndex(1);
                }
                if let Some(enc) = cb.computeCommandEncoderWithDescriptor(&pass_desc) {
                    if let Some(f) = record_opt.take() {
                        f(&enc);
                    }
                    enc.endEncoding();
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if !using_counter {
            if let Some(enc) = cb.computeCommandEncoder() {
                if let Some(f) = record_opt.take() {
                    f(&enc);
                }
                enc.endEncoding();
            } else {
                return (0.0, false);
            }
        }

        cb.commit();
        cb.waitUntilCompleted();

        if using_counter {
            if let Some(sb) = &self.sample_buf {
                // SAFETY: Command buffer has completed; indices `0..2` contain resolved `u64` timestamps.
                if let Some(data) = unsafe { sb.resolveCounterRange(NSRange::new(0, 2)) } {
                    let bytes = unsafe { data.as_bytes_unchecked() };
                    if bytes.len() >= 16 {
                        let t0 = u64::from_le_bytes([
                            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                            bytes[7],
                        ]);
                        let t1 = u64::from_le_bytes([
                            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13],
                            bytes[14], bytes[15],
                        ]);
                        if t1 >= t0 && t0 > 0 {
                            // Apple Silicon counter timestamps are in nanoseconds.
                            return ((t1 - t0) as f64 / 1.0e6, true);
                        }
                    }
                }
            }
        }

        let gpu_ms = ((cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0).max(0.0);
        (gpu_ms, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bandwidth_ledger_math_and_table() {
        let mut ledger = BandwidthLedger::new(305.0);
        ledger.record("LM Head", 1, 286 * 1024 * 1024, 1024 * 1024, 0.96);
        ledger.record("HC Norm", 80, 16 * 1024 * 1024, 16 * 1024 * 1024, 0.45);
        let entries = ledger.entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "LM Head");
        assert!(entries[0].achieved_gbs() > 290.0);
        assert!(entries[0].roofline_pct(305.0) > 95.0);
        let table = ledger.format_table();
        assert!(table.contains("LM Head"));
        assert!(table.contains("TOTAL"));
    }

    #[test]
    fn test_hardware_timestamp_sampler_runs_on_metal() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let sampler = HardwareTimestampSampler::new(&ctx, 2);
        let (ms, _hw) = sampler.time_compute_pass(&ctx, |_enc| {});
        assert!(ms >= 0.0);
    }
}
