//! Unified L2/L3 prefix cache trait, layout versioning, and macOS `F_NOCACHE` IO helpers (P1-4).
//!
//! Ensures L3 NVMe cache reads/writes do not evict Qwen4's 10.7 GiB PLE mmap from the macOS
//! page cache (`fcntl(fd, F_NOCACHE, 1)`), embeds an explicit `KERNEL_LAYOUT_VERSION` alongside
//! `model_fingerprint` and `kv_precision`, and uses atomic `.tmp` + `rename` replacement.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// Bump whenever KV cache, QSA indexer, DeltaNet state, or SWA ring buffer layout changes
/// so stale L3 disk files from older builds are rejected cleanly instead of corrupting output.
pub const KERNEL_LAYOUT_VERSION: u32 = 1;

/// Shared versioned L3 cache header trailer/prefix metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheHeaderMeta {
    pub kernel_layout_version: u32,
    pub kv_precision_tag: u32,
    pub model_fingerprint: u64,
}

impl CacheHeaderMeta {
    pub const fn new(model_fingerprint: u64, kv_precision_tag: u32) -> Self {
        Self {
            kernel_layout_version: KERNEL_LAYOUT_VERSION,
            kv_precision_tag,
            model_fingerprint,
        }
    }

    pub fn validate(&self, expected_fp: u64, expected_kv_tag: Option<u32>) -> io::Result<()> {
        if self.kernel_layout_version != KERNEL_LAYOUT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "stale kernel_layout_version {} (expected {KERNEL_LAYOUT_VERSION})",
                    self.kernel_layout_version
                ),
            ));
        }
        if self.model_fingerprint != expected_fp {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "model fingerprint mismatch",
            ));
        }
        if let Some(tag) = expected_kv_tag {
            if self.kv_precision_tag != tag {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "kv precision mismatch",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheSummary {
    pub l2_entries: usize,
    pub l2_bytes: usize,
    pub l3_entries: usize,
    pub l3_bytes: u64,
}

/// Unified interface across Inkling-2, Qwen4, and Muse Glimmer tiered prefix caches.
pub trait PrefixCacheBackend {
    fn model_fingerprint(&self) -> u64;
    fn set_model_fingerprint(&mut self, fp: u64);
    fn trim_l2_to_budget(&mut self, max_bytes: usize);
    fn purge_l2(&mut self);
    fn summary(&self) -> PrefixCacheSummary;
}

/// Enable `F_NOCACHE` on macOS so large L3 prefix cache IO bypasses the unified page cache
/// and never evicts hot mmap weights (e.g., Qwen4's 10.7 GiB PLE table).
#[cfg(target_os = "macos")]
pub fn set_file_nocache(file: &File) {
    // SAFETY: `file.as_raw_fd()` is a valid open file descriptor; F_NOCACHE takes integer 1.
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
pub fn set_file_nocache(_file: &File) {}

/// Open a file for sequential reading with `F_NOCACHE` enabled.
pub fn open_reader_nocache(path: &Path) -> io::Result<BufReader<File>> {
    let f = File::open(path)?;
    set_file_nocache(&f);
    Ok(BufReader::with_capacity(4 * 1024 * 1024, f))
}

/// Write a cache file atomically (`.tmp` + `flush` + `rename`) with `F_NOCACHE` enabled.
pub fn write_atomic_nocache<F>(final_path: &Path, tmp_path: &Path, writer_fn: F) -> io::Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> io::Result<()>,
{
    if let Some(parent) = final_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(tmp_path)?;
    set_file_nocache(&f);
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    if let Err(e) = writer_fn(&mut w) {
        let _ = fs::remove_file(tmp_path);
        return Err(e);
    }
    w.flush()?;
    drop(w);
    fs::rename(tmp_path, final_path)?;
    Ok(())
}

/// Read a little-endian `u32` without panicking on truncated buffers.
pub fn read_u32_checked(r: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

/// Read a little-endian `u64` without panicking on truncated buffers.
pub fn read_u64_checked(r: &mut impl Read) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_atomic_nocache_roundtrip_and_header_validation() {
        let dir = std::env::temp_dir().join(format!("gallop_pcache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let final_path = dir.join("entry.bin");
        let tmp_path = dir.join("entry.bin.tmp");
        write_atomic_nocache(&final_path, &tmp_path, |w| {
            w.write_all(b"hello-nocache")
        })
        .unwrap();
        assert!(!tmp_path.exists());
        let mut r = open_reader_nocache(&final_path).unwrap();
        let mut out = String::new();
        r.read_to_string(&mut out).unwrap();
        assert_eq!(out, "hello-nocache");
        let _ = fs::remove_dir_all(&dir);

        let meta = CacheHeaderMeta::new(0x1234, 8);
        assert!(meta.validate(0x1234, Some(8)).is_ok());
        assert!(meta.validate(0x9999, Some(8)).is_err());
        assert!(meta.validate(0x1234, Some(16)).is_err());
        let mut stale = meta;
        stale.kernel_layout_version = KERNEL_LAYOUT_VERSION + 1;
        assert!(stale.validate(0x1234, None).is_err());
    }
}
