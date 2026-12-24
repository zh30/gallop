//! Hard UMA memory budget check & macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` listener (P1-5).
//!
//! Prevents loading a model that would exceed `recommendedMaxWorkingSetSize` or available
//! system memory on 64 GB Macs, and automatically trims L2 prefix caches when macOS signals
//! `WARN` or `CRITICAL` memory pressure.

use anyhow::{bail, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    Normal,
    Warn,
    Critical,
}

#[derive(Debug, Clone)]
pub struct MemoryBudgetReport {
    pub required_mib: u64,
    pub available_mib: u64,
    pub working_set_mib: u64,
    pub fits_comfortably: bool,
    pub warning: Option<String>,
}

/// Query macOS available process memory before hitting jetsam/swap (`os_proc_available_memory`).
#[cfg(target_os = "macos")]
pub fn available_system_memory_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn os_proc_available_memory() -> usize;
    }
    // SAFETY: `os_proc_available_memory` takes no arguments and returns bytes (0 if unavailable).
    let avail = unsafe { os_proc_available_memory() } as u64;
    if avail > 0 { Some(avail) } else { None }
}

#[cfg(not(target_os = "macos"))]
pub fn available_system_memory_bytes() -> Option<u64> {
    None
}

/// Hard pre-load budget check guarding `GallopRuntime::load_model()`.
/// Rejects models whose resident GPU footprint exceeds Metal's `recommendedMaxWorkingSetSize`
/// (with a 1 GiB driver safety margin), and warns or rejects when OS available memory is tight.
pub fn check_model_memory_budget(
    model_label: &str,
    required_gpu_bytes: u64,
    working_set_bytes: u64,
    available_bytes_opt: Option<u64>,
) -> Result<MemoryBudgetReport> {
    const MIB: u64 = 1024 * 1024;
    const SAFETY_MARGIN_BYTES: u64 = 1024 * MIB; // 1 GiB safety reserve
    let required_mib = required_gpu_bytes / MIB;
    let working_set_mib = working_set_bytes / MIB;
    let available_mib = available_bytes_opt.unwrap_or(working_set_bytes) / MIB;

    if working_set_bytes > 0 && required_gpu_bytes > working_set_bytes.saturating_sub(SAFETY_MARGIN_BYTES) {
        bail!(
            "memory budget exceeded for {model_label}: requires {required_mib} MiB GPU memory, \
             recommended working set is {working_set_mib} MiB (leaving 1024 MiB safety margin)"
        );
    }

    let mut warning = None;
    let mut fits_comfortably = true;
    if let Some(avail) = available_bytes_opt {
        if required_gpu_bytes > avail {
            warning = Some(format!(
                "tight available RAM for {model_label}: requires {required_mib} MiB, os_proc_available_memory={available_mib} MiB (macOS may reclaim inactive pages)"
            ));
            fits_comfortably = false;
        }
    }

    Ok(MemoryBudgetReport {
        required_mib,
        available_mib,
        working_set_mib,
        fits_comfortably,
        warning,
    })
}

/// Handle keeping a registered `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` listener alive.
pub struct MemoryPressureMonitor {
    active: Arc<AtomicBool>,
    #[cfg(target_os = "macos")]
    _source_ptr: usize,
}

#[cfg(target_os = "macos")]
unsafe impl Send for MemoryPressureMonitor {}
#[cfg(target_os = "macos")]
unsafe impl Sync for MemoryPressureMonitor {}

type PressureCallback = Box<dyn Fn(MemoryPressureLevel) + Send + Sync + 'static>;

static PRESSURE_CB: OnceLock<PressureCallback> = OnceLock::new();

#[cfg(target_os = "macos")]
impl MemoryPressureMonitor {
    /// Register a single global macOS GCD `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` handler.
    pub fn start<F>(on_pressure: F) -> Self
    where
        F: Fn(MemoryPressureLevel) + Send + Sync + 'static,
    {
        use std::ffi::c_void;

        const DISPATCH_MEMORYPRESSURE_WARN: usize = 0x02;
        const DISPATCH_MEMORYPRESSURE_CRITICAL: usize = 0x04;
        const QOS_CLASS_UTILITY: isize = 0x11;

        unsafe extern "C" {
            static _dispatch_source_type_memorypressure: c_void;
            fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut c_void;
            fn dispatch_source_create(
                src_type: *const c_void,
                handle: usize,
                mask: usize,
                queue: *mut c_void,
            ) -> *mut c_void;
            fn dispatch_source_get_data(source: *mut c_void) -> usize;
            fn dispatch_set_context(object: *mut c_void, context: *mut c_void);
            fn dispatch_source_set_event_handler_f(
                source: *mut c_void,
                handler: extern "C" fn(*mut c_void),
            );
            fn dispatch_resume(object: *mut c_void);
        }

        extern "C" fn on_event(ctx: *mut c_void) {
            if ctx.is_null() {
                return;
            }
            // SAFETY: `ctx` is the live `dispatch_source_t` handle set below.
            let flags = unsafe { dispatch_source_get_data(ctx) };
            let level = if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0 {
                MemoryPressureLevel::Critical
            } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) != 0 {
                MemoryPressureLevel::Warn
            } else {
                MemoryPressureLevel::Normal
            };
            if let Some(cb) = PRESSURE_CB.get() {
                cb(level);
            }
        }

        let _ = PRESSURE_CB.set(Box::new(on_pressure));
        let active = Arc::new(AtomicBool::new(false));
        let mut source_ptr = 0usize;

        // SAFETY: Standard libSystem GCD memory-pressure dispatch source registration.
        unsafe {
            let queue = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
            if !queue.is_null() {
                let src = dispatch_source_create(
                    &_dispatch_source_type_memorypressure,
                    0,
                    DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                    queue,
                );
                if !src.is_null() {
                    dispatch_set_context(src, src);
                    dispatch_source_set_event_handler_f(src, on_event);
                    dispatch_resume(src);
                    source_ptr = src as usize;
                    active.store(true, Ordering::Release);
                }
            }
        }

        Self {
            active,
            _source_ptr: source_ptr,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }
}

#[cfg(not(target_os = "macos"))]
impl MemoryPressureMonitor {
    pub fn start<F>(_on_pressure: F) -> Self
    where
        F: Fn(MemoryPressureLevel) + Send + Sync + 'static,
    {
        Self {
            active: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_active(&self) -> bool {
        false
    }
}

/// Advisory `madvise` wrapper for managing large mmap regions (e.g., Qwen4's 10.7 GiB PLE table).
#[cfg(unix)]
pub fn madvise_region(ptr: *mut u8, len: usize, advice: i32) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller passes a valid mmap region `[ptr, ptr + len)`.
    unsafe {
        let _ = libc::madvise(ptr as *mut libc::c_void, len, advice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_budget_check_logic() {
        let gib = 1024u64 * 1024 * 1024;
        // Fits cleanly within 48 GiB working set
        let ok = check_model_memory_budget("qwen4", 19 * gib, 48 * gib, Some(30 * gib)).unwrap();
        assert!(ok.fits_comfortably);
        assert!(ok.warning.is_none());

        // Exceeds working set safety margin -> hard error
        assert!(check_model_memory_budget("huge", 48 * gib, 48 * gib, Some(48 * gib)).is_err());

        // Fits working set but tight available RAM -> warning
        let tight = check_model_memory_budget("qwen4", 20 * gib, 48 * gib, Some(10 * gib)).unwrap();
        assert!(!tight.fits_comfortably);
        assert!(tight.warning.is_some());
    }

    #[test]
    fn test_available_memory_probe_returns_reasonable_value() {
        if let Some(bytes) = available_system_memory_bytes() {
            assert!(bytes > 0);
        }
    }
}
