//! L2 Resident UMA + L3 Persistent NVMe Prefix Cache for `Qwen/Qwen4-35B-A3B`.
//!
//! Stores complete bit-exact Qwen4 prefix states (QSA FP16 KV + Indexer + DeltaNet FP32 states +
//! Conv1d states + PLE conv state). At 14K context, a full snapshot is only ~400 MiB, restoring
//! from NVMe SSD in <100 ms across `gallopd` restarts and `Inkling-2 <-> Qwen4` hot-swaps.

use crate::prefix_cache::{
    open_reader_nocache, read_u32_checked, write_atomic_nocache, PrefixCacheBackend,
    PrefixCacheSummary, KERNEL_LAYOUT_VERSION,
};
use crate::qwen4_model::Qwen4FullPrefixSnapshot;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const Q4KV_MAGIC: &[u8; 8] = b"G4KV0002";
// 4 GiB L2 UMA pool (on 64 GB UMA) holds pinned Claude Code System+Tools + active 30K session
// + subagent context simultaneously so background helper calls never evict the main coding thread!
const DEFAULT_L2_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
const DEFAULT_L3_BUDGET_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB NVMe

struct L2Entry {
    snap: Arc<Qwen4FullPrefixSnapshot>,
    pinned: bool,
    last_access: Instant,
}

struct L3Entry {
    path: PathBuf,
    tokens: Vec<u32>,
    file_bytes: u64,
    last_access: Instant,
}

pub struct Qwen4PrefixCache {
    model_fingerprint: u64,
    cache_dir: PathBuf,
    l2_budget_bytes: usize,
    l3_budget_bytes: usize,
    l2: Vec<L2Entry>,
    l3: Vec<L3Entry>,
}

impl Qwen4PrefixCache {
    pub fn new(cache_dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&cache_dir);
        Self {
            model_fingerprint: 0,
            cache_dir,
            l2_budget_bytes: DEFAULT_L2_BUDGET_BYTES,
            l3_budget_bytes: DEFAULT_L3_BUDGET_BYTES,
            l2: Vec::new(),
            l3: Vec::new(),
        }
    }

    pub fn default_cache_dir() -> PathBuf {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join(".gallop/cache")
    }

    pub fn set_model_fingerprint(&mut self, fp: u64) {
        if self.model_fingerprint == fp && !self.l3.is_empty() {
            return;
        }
        self.model_fingerprint = fp;
        self.l2.clear();
        self.l3.clear();
        self.scan_l3_disk();
    }

    pub fn l2_bytes(&self) -> usize {
        self.l2.iter().map(|e| e.snap.byte_size()).sum()
    }

    pub fn l3_bytes(&self) -> u64 {
        self.l3.iter().map(|e| e.file_bytes).sum()
    }

    pub fn clear_all(&mut self) {
        self.l2.clear();
        for e in self.l3.drain(..) {
            let _ = fs::remove_file(&e.path);
        }
    }

    /// Deepest exact L2 prefix match strictly shorter than `prompt_ids.len()`.
    pub fn match_best_l2(&mut self, prompt_ids: &[u32]) -> Option<Arc<Qwen4FullPrefixSnapshot>> {
        let max_len = prompt_ids.len().saturating_sub(1);
        let best_idx = self
            .l2
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let n = e.snap.tokens.len();
                n > 0 && n <= max_len && prompt_ids[..n] == e.snap.tokens[..]
            })
            .max_by_key(|(_, e)| e.snap.tokens.len())
            .map(|(i, _)| i)?;
        self.l2[best_idx].last_access = Instant::now();
        Some(self.l2[best_idx].snap.clone())
    }

    /// Length of deepest exact L3 disk prefix match strictly shorter than `prompt_ids.len()`.
    pub fn best_l3_match_len(&self, prompt_ids: &[u32]) -> usize {
        let max_len = prompt_ids.len().saturating_sub(1);
        self.l3
            .iter()
            .filter(|e| {
                let n = e.tokens.len();
                n > 0 && n <= max_len && prompt_ids[..n] == e.tokens[..]
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Load deepest exact L3 disk match and promote it into L2 UMA pool.
    pub fn load_best_l3(&mut self, prompt_ids: &[u32]) -> Option<Arc<Qwen4FullPrefixSnapshot>> {
        let max_len = prompt_ids.len().saturating_sub(1);
        let best_idx = self
            .l3
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let n = e.tokens.len();
                n > 0 && n <= max_len && prompt_ids[..n] == e.tokens[..]
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)?;

        let path = self.l3[best_idx].path.clone();
        match read_q4kv_full(&path, self.model_fingerprint) {
            Ok(snap) => {
                self.l3[best_idx].last_access = Instant::now();
                let arc = Arc::new(snap);
                self.insert_l2(arc.clone(), false);
                Some(arc)
            }
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "Corrupt Qwen4 L3 cache file; removing");
                let _ = fs::remove_file(&path);
                self.l3.remove(best_idx);
                None
            }
        }
    }

    pub fn insert_l2(&mut self, snap: Arc<Qwen4FullPrefixSnapshot>, pinned: bool) {
        if snap.tokens.is_empty() || snap.byte_size() > self.l2_budget_bytes {
            return;
        }
        if let Some(existing) = self.l2.iter_mut().find(|e| e.snap.tokens == snap.tokens) {
            existing.last_access = Instant::now();
            existing.pinned |= pinned;
            return;
        }
        self.l2.push(L2Entry {
            snap,
            pinned,
            last_access: Instant::now(),
        });
        while self.l2_bytes() > self.l2_budget_bytes && self.l2.len() > 1 {
            // Prefer evicting unpinned LRU entries first
            let evict_idx = self
                .l2
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_access)
                .map(|(i, _)| i)
                .or_else(|| {
                    self.l2
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_access)
                        .map(|(i, _)| i)
                });
            if let Some(idx) = evict_idx {
                self.l2.remove(idx);
            } else {
                break;
            }
        }
    }

    /// Persist a snapshot to L3 NVMe asynchronously (atomic `.tmp` rename) and register it in the L3 index.
    pub fn persist_l3_async(&mut self, snap: Arc<Qwen4FullPrefixSnapshot>) {
        if self.model_fingerprint == 0 || snap.tokens.is_empty() {
            return;
        }
        if self.l3.iter().any(|e| e.tokens == snap.tokens) {
            return;
        }
        let tok_hash = fnv1a_u32(&snap.tokens);
        let filename = format!(
            "q4kv-{:016x}-{}-{:016x}.q4kv",
            self.model_fingerprint,
            snap.tokens.len(),
            tok_hash
        );
        let path = self.cache_dir.join(filename);
        let est_bytes = snap.byte_size() as u64 + 256;

        // Enforce L3 disk budget before adding
        while self.l3_bytes().saturating_add(est_bytes) > self.l3_budget_bytes as u64
            && !self.l3.is_empty()
        {
            if let Some((idx, _)) = self
                .l3
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_access)
            {
                let old = self.l3.remove(idx);
                let _ = fs::remove_file(&old.path);
            } else {
                break;
            }
        }

        self.l3.push(L3Entry {
            path: path.clone(),
            tokens: snap.tokens.clone(),
            file_bytes: est_bytes,
            last_access: Instant::now(),
        });

        let fp = self.model_fingerprint;
        std::thread::spawn(move || {
            if let Err(err) = write_q4kv_atomic(&path, fp, &snap) {
                tracing::warn!(path = %path.display(), error = %err, "Failed persisting Qwen4 L3 cache");
            } else {
                tracing::info!(
                    path = %path.display(),
                    tokens = snap.tokens.len(),
                    mib = format_args!("{:.1}", snap.byte_size() as f64 / (1024.0 * 1024.0)),
                    "Persisted Qwen4 L3 NVMe prefix snapshot"
                );
            }
        });
    }

    fn scan_l3_disk(&mut self) {
        let Ok(rd) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let prefix = format!("q4kv-{:016x}-", self.model_fingerprint);
        for ent in rd.flatten() {
            let path = ent.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with(&prefix) || !name.ends_with(".q4kv") {
                continue;
            }
            let file_bytes = ent.metadata().map(|m| m.len()).unwrap_or(0);
            if let Ok(tokens) = read_q4kv_header_tokens(&path, self.model_fingerprint) {
                self.l3.push(L3Entry {
                    path,
                    tokens,
                    file_bytes,
                    last_access: Instant::now(),
                });
            }
        }
        if !self.l3.is_empty() {
            tracing::info!(
                entries = self.l3.len(),
                mib = format_args!("{:.1}", self.l3_bytes() as f64 / (1024.0 * 1024.0)),
                "Indexed Qwen4 L3 NVMe prefix cache snapshots"
            );
        }
    }
}

impl PrefixCacheBackend for Qwen4PrefixCache {
    fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
    }

    fn set_model_fingerprint(&mut self, fp: u64) {
        Qwen4PrefixCache::set_model_fingerprint(self, fp);
    }

    fn trim_l2_to_budget(&mut self, max_bytes: usize) {
        while self.l2_bytes() > max_bytes && !self.l2.is_empty() {
            if let Some((idx, _)) = self
                .l2
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.pinned, e.last_access))
            {
                self.l2.remove(idx);
            } else {
                break;
            }
        }
    }

    fn purge_l2(&mut self) {
        self.l2.clear();
    }

    fn summary(&self) -> PrefixCacheSummary {
        PrefixCacheSummary {
            l2_entries: self.l2.len(),
            l2_bytes: self.l2_bytes(),
            l3_entries: self.l3.len(),
            l3_bytes: self.l3_bytes(),
        }
    }
}

pub fn compute_qwen4_model_fingerprint(model_dir: &Path, gpu_weights_mib: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in b"qwen4-35b-a3b-v1" {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let canon = fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
    for b in canon.to_string_lossy().as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for b in gpu_weights_mib.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn fnv1a_u32(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn write_u64(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn write_q4kv_atomic(
    path: &Path,
    model_fp: u64,
    snap: &Qwen4FullPrefixSnapshot,
) -> std::io::Result<()> {
    let tmp = path.with_extension("q4kv.tmp");
    write_atomic_nocache(path, &tmp, |w| {
        w.write_all(Q4KV_MAGIC)?;
        w.write_all(&KERNEL_LAYOUT_VERSION.to_le_bytes())?;
        write_u64(w, model_fp)?;
        write_u64(w, snap.tokens.len() as u64)?;
        w.write_all(bytemuck::cast_slice(&snap.tokens))?;

        write_u64(w, snap.num_full_layers as u64)?;
        write_u64(w, snap.num_linear_layers as u64)?;
        write_u64(w, snap.kv_row_bytes as u64)?;
        write_u64(w, snap.idx_raw_row_bytes as u64)?;
        write_u64(w, snap.idx_blk_row_bytes as u64)?;
        write_u64(w, snap.compress_ratio as u64)?;
        write_u64(w, snap.ple_prev_tokens[0] as u64)?;
        write_u64(w, snap.ple_prev_tokens[1] as u64)?;

        write_u64(w, snap.kv_k.len() as u64)?;
        w.write_all(&snap.kv_k)?;
        write_u64(w, snap.kv_v.len() as u64)?;
        w.write_all(&snap.kv_v)?;
        write_u64(w, snap.idx_raw_k.len() as u64)?;
        w.write_all(&snap.idx_raw_k)?;
        write_u64(w, snap.idx_block_k.len() as u64)?;
        w.write_all(&snap.idx_block_k)?;

        write_u64(w, snap.deltanet_states.len() as u64)?;
        w.write_all(bytemuck::cast_slice(&snap.deltanet_states))?;
        write_u64(w, snap.deltanet_conv_states.len() as u64)?;
        w.write_all(bytemuck::cast_slice(&snap.deltanet_conv_states))?;
        write_u64(w, snap.ple_conv_state.len() as u64)?;
        w.write_all(bytemuck::cast_slice(&snap.ple_conv_state))?;
        Ok(())
    })
}

fn read_q4kv_header_tokens(path: &Path, expected_fp: u64) -> std::io::Result<Vec<u32>> {
    let mut r = open_reader_nocache(path)?;
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != Q4KV_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "bad magic",
        ));
    }
    let layout_ver = read_u32_checked(&mut r)?;
    if layout_ver != KERNEL_LAYOUT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "kernel layout version mismatch",
        ));
    }
    let fp = read_u64(&mut r)?;
    if fp != expected_fp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "fingerprint mismatch",
        ));
    }
    let n_tok = read_u64(&mut r)? as usize;
    let mut tokens = vec![0u32; n_tok];
    r.read_exact(bytemuck::cast_slice_mut(&mut tokens))?;
    Ok(tokens)
}

fn read_q4kv_full(path: &Path, expected_fp: u64) -> std::io::Result<Qwen4FullPrefixSnapshot> {
    let mut r = open_reader_nocache(path)?;
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != Q4KV_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "bad magic",
        ));
    }
    let layout_ver = read_u32_checked(&mut r)?;
    if layout_ver != KERNEL_LAYOUT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "kernel layout version mismatch",
        ));
    }
    let fp = read_u64(&mut r)?;
    if fp != expected_fp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "fingerprint mismatch",
        ));
    }
    let n_tok = read_u64(&mut r)? as usize;
    let mut tokens = vec![0u32; n_tok];
    r.read_exact(bytemuck::cast_slice_mut(&mut tokens))?;

    let num_full_layers = read_u64(&mut r)? as usize;
    let num_linear_layers = read_u64(&mut r)? as usize;
    let kv_row_bytes = read_u64(&mut r)? as usize;
    let idx_raw_row_bytes = read_u64(&mut r)? as usize;
    let idx_blk_row_bytes = read_u64(&mut r)? as usize;
    let compress_ratio = read_u64(&mut r)? as usize;
    let ple0 = read_u64(&mut r)? as u32;
    let ple1 = read_u64(&mut r)? as u32;

    let read_bytes = |r: &mut BufReader<File>| -> std::io::Result<Vec<u8>> {
        let len = read_u64(r)? as usize;
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf)?;
        Ok(buf)
    };
    let read_f32s = |r: &mut BufReader<File>| -> std::io::Result<Vec<f32>> {
        let len = read_u64(r)? as usize;
        let mut buf = vec![0f32; len];
        r.read_exact(bytemuck::cast_slice_mut(&mut buf))?;
        Ok(buf)
    };

    let kv_k = read_bytes(&mut r)?;
    let kv_v = read_bytes(&mut r)?;
    let idx_raw_k = read_bytes(&mut r)?;
    let idx_block_k = read_bytes(&mut r)?;
    let deltanet_states = read_f32s(&mut r)?;
    let deltanet_conv_states = read_f32s(&mut r)?;
    let ple_conv_state = read_f32s(&mut r)?;

    Ok(Qwen4FullPrefixSnapshot {
        tokens,
        num_full_layers,
        num_linear_layers,
        kv_row_bytes,
        idx_raw_row_bytes,
        idx_blk_row_bytes,
        compress_ratio,
        kv_k,
        kv_v,
        idx_raw_k,
        idx_block_k,
        deltanet_states,
        deltanet_conv_states,
        ple_conv_state,
        ple_prev_tokens: [ple0, ple1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen4_l2_l3_roundtrip_and_prefix_match() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "gallop_q4kv_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let fp = 0x1234_5678_9abc_def0u64;

        let snap = Qwen4FullPrefixSnapshot {
            tokens: vec![10, 20, 30, 40, 50, 60, 70, 80],
            num_full_layers: 2,
            num_linear_layers: 3,
            kv_row_bytes: 16,
            idx_raw_row_bytes: 8,
            idx_blk_row_bytes: 8,
            compress_ratio: 4,
            kv_k: vec![7u8; 2 * 8 * 16],
            kv_v: vec![9u8; 2 * 8 * 16],
            idx_raw_k: vec![3u8; 2 * 8 * 8],
            idx_block_k: vec![5u8; 2 * 2 * 8],
            deltanet_states: vec![1.25f32; 64],
            deltanet_conv_states: vec![-0.5f32; 32],
            ple_conv_state: vec![2.5f32; 16],
            ple_prev_tokens: [70, 80],
        };

        let path = tmp_dir.join(format!("q4kv-{fp:016x}-8-deadbeef.q4kv"));
        fs::create_dir_all(&tmp_dir).unwrap();
        write_q4kv_atomic(&path, fp, &snap).unwrap();

        // Simulate fresh daemon restart scanning disk!
        let mut cache = Qwen4PrefixCache::new(tmp_dir.clone());
        cache.set_model_fingerprint(fp);
        let query = vec![10, 20, 30, 40, 50, 60, 70, 80, 99, 100];
        assert_eq!(cache.best_l3_match_len(&query), 8);

        let loaded = cache.load_best_l3(&query).expect("L3 load");
        assert_eq!(loaded.tokens, snap.tokens);
        assert_eq!(loaded.kv_k, snap.kv_k);
        assert_eq!(loaded.deltanet_states, snap.deltanet_states);
        assert_eq!(loaded.ple_prev_tokens, [70, 80]);

        // Promoted to L2!
        let l2 = cache.match_best_l2(&query).expect("L2 promoted");
        assert_eq!(l2.tokens.len(), 8);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
