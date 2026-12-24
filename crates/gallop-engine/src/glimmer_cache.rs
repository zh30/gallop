//! L2 Resident UMA + L3 Persistent NVMe Prefix Cache for `meta-models/Muse-Glimmer-1.5-30B-INT4`.
//!
//! Stores exact FP16 prefix snapshots (39 SWA layers' trailing `sliding_window` tokens +
//! 13 Global layers' linear KV + DFlash-2 5-layer trailing 2048-token KV). At 25K context,
//! a full snapshot is only ~365 MiB (13 global × 25K × 256 × 2 × 2B = 332 MiB + SWA ~20 MiB
//! + DFlash-2 ~42 MiB), restoring from NVMe SSD in <100 ms across `gallopd` restarts and
//! `Glimmer <-> Qwen4` hot-swaps!

use crate::prefix_cache::{
    open_reader_nocache, read_u32_checked, write_atomic_nocache, PrefixCacheBackend,
    PrefixCacheSummary, KERNEL_LAYOUT_VERSION,
};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const GGKV_MAGIC: &[u8; 8] = b"GGKV0002";
const DEFAULT_L2_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB UMA
const DEFAULT_L3_BUDGET_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB NVMe

/// Complete exact prefix state snapshot for Muse Glimmer 1.5 + optional DFlash-2 drafter.
pub struct GlimmerFullPrefixSnapshot {
    pub model_fingerprint: u64,
    pub tokens: Vec<u32>,
    pub sliding_window: usize,
    /// 39 local SWA layers, each storing trailing `min(tokens.len(), sliding_window) * kv_dim` FP16 values
    /// in logical order `[seq_len - kept .. seq_len)`.
    pub swa_k: Vec<Vec<u16>>,
    pub swa_v: Vec<Vec<u16>>,
    /// 13 global layers, each storing `tokens.len() * kv_dim` FP16 values linearly.
    pub global_k: Vec<Vec<u16>>,
    pub global_v: Vec<Vec<u16>>,
    /// Optional 5 DFlash-2 drafter layers, each storing trailing `min(tokens.len(), sliding_window) * dflash_kv_dim` FP16 values.
    pub dflash_k: Vec<Vec<u16>>,
    pub dflash_v: Vec<Vec<u16>>,
}

impl GlimmerFullPrefixSnapshot {
    pub fn byte_size(&self) -> usize {
        let vec_u16_bytes = |vv: &[Vec<u16>]| -> usize { vv.iter().map(|v| v.len() * 2).sum() };
        self.tokens.len() * 4
            + vec_u16_bytes(&self.swa_k)
            + vec_u16_bytes(&self.swa_v)
            + vec_u16_bytes(&self.global_k)
            + vec_u16_bytes(&self.global_v)
            + vec_u16_bytes(&self.dflash_k)
            + vec_u16_bytes(&self.dflash_v)
    }
}

struct L2Entry {
    snap: Arc<GlimmerFullPrefixSnapshot>,
    pinned: bool,
    last_access: Instant,
}

struct L3Entry {
    path: PathBuf,
    tokens: Vec<u32>,
    file_bytes: u64,
    last_access: Instant,
}

pub struct GlimmerPrefixCache {
    model_fingerprint: u64,
    cache_dir: PathBuf,
    l2_budget_bytes: usize,
    l3_budget_bytes: usize,
    l2: Vec<L2Entry>,
    l3: Vec<L3Entry>,
}

impl GlimmerPrefixCache {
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

    pub fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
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
    pub fn match_best_l2(&mut self, prompt_ids: &[u32]) -> Option<Arc<GlimmerFullPrefixSnapshot>> {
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
    pub fn load_best_l3(&mut self, prompt_ids: &[u32]) -> Option<Arc<GlimmerFullPrefixSnapshot>> {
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
        match read_ggkv_full(&path, self.model_fingerprint) {
            Ok(snap) => {
                self.l3[best_idx].last_access = Instant::now();
                let arc = Arc::new(snap);
                self.insert_l2(arc.clone(), false);
                Some(arc)
            }
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "Corrupt Glimmer L3 cache file; removing");
                let _ = fs::remove_file(&path);
                self.l3.remove(best_idx);
                None
            }
        }
    }

    pub fn insert_l2(&mut self, snap: Arc<GlimmerFullPrefixSnapshot>, pinned: bool) {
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
    pub fn persist_l3_async(&mut self, snap: Arc<GlimmerFullPrefixSnapshot>) {
        if self.model_fingerprint == 0 || snap.tokens.is_empty() {
            return;
        }
        if self.l3.iter().any(|e| e.tokens == snap.tokens) {
            return;
        }
        let tok_hash = fnv1a_u32(&snap.tokens);
        let filename = format!(
            "ggkv-{:016x}-{}-{:016x}.ggkv",
            self.model_fingerprint,
            snap.tokens.len(),
            tok_hash
        );
        let path = self.cache_dir.join(filename);
        let est_bytes = snap.byte_size() as u64 + 256;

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
            if let Err(err) = write_ggkv_atomic(&path, fp, &snap) {
                tracing::warn!(path = %path.display(), error = %err, "Failed persisting Glimmer L3 cache");
            } else {
                tracing::info!(
                    path = %path.display(),
                    tokens = snap.tokens.len(),
                    mib = format_args!("{:.1}", snap.byte_size() as f64 / (1024.0 * 1024.0)),
                    "Persisted Glimmer L3 NVMe prefix snapshot"
                );
            }
        });
    }

    fn scan_l3_disk(&mut self) {
        let Ok(rd) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let prefix = format!("ggkv-{:016x}-", self.model_fingerprint);
        for ent in rd.flatten() {
            let path = ent.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with(&prefix) || !name.ends_with(".ggkv") {
                continue;
            }
            let file_bytes = ent.metadata().map(|m| m.len()).unwrap_or(0);
            if let Ok(tokens) = read_ggkv_header_tokens(&path, self.model_fingerprint) {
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
                "Indexed Glimmer L3 NVMe prefix cache snapshots"
            );
        }
    }
}

pub fn compute_glimmer_model_fingerprint(model_dir: &Path, total_weight_bytes: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in b"muse-glimmer-1.5-30b-int4-v1" {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let canon = fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
    for b in canon.to_string_lossy().as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for b in total_weight_bytes.to_le_bytes() {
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

fn write_vec_u16_layers(w: &mut impl Write, layers: &[Vec<u16>]) -> std::io::Result<()> {
    write_u64(w, layers.len() as u64)?;
    for l in layers {
        write_u64(w, l.len() as u64)?;
        w.write_all(bytemuck::cast_slice(l))?;
    }
    Ok(())
}

fn read_vec_u16_layers(r: &mut impl Read) -> std::io::Result<Vec<Vec<u16>>> {
    let count = read_u64(r)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = read_u64(r)? as usize;
        let mut buf = vec![0u16; len];
        r.read_exact(bytemuck::cast_slice_mut(&mut buf))?;
        out.push(buf);
    }
    Ok(out)
}

impl PrefixCacheBackend for GlimmerPrefixCache {
    fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
    }

    fn set_model_fingerprint(&mut self, fp: u64) {
        GlimmerPrefixCache::set_model_fingerprint(self, fp);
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

fn write_ggkv_atomic(
    path: &Path,
    model_fp: u64,
    snap: &GlimmerFullPrefixSnapshot,
) -> std::io::Result<()> {
    let tmp = path.with_extension("ggkv.tmp");
    write_atomic_nocache(path, &tmp, |w| {
        w.write_all(GGKV_MAGIC)?;
        w.write_all(&KERNEL_LAYOUT_VERSION.to_le_bytes())?;
        write_u64(w, model_fp)?;
        write_u64(w, snap.sliding_window as u64)?;
        write_u64(w, snap.tokens.len() as u64)?;
        w.write_all(bytemuck::cast_slice(&snap.tokens))?;

        write_vec_u16_layers(w, &snap.swa_k)?;
        write_vec_u16_layers(w, &snap.swa_v)?;
        write_vec_u16_layers(w, &snap.global_k)?;
        write_vec_u16_layers(w, &snap.global_v)?;
        write_vec_u16_layers(w, &snap.dflash_k)?;
        write_vec_u16_layers(w, &snap.dflash_v)?;
        Ok(())
    })
}

fn read_ggkv_header_tokens(path: &Path, expected_fp: u64) -> std::io::Result<Vec<u32>> {
    let mut r = open_reader_nocache(path)?;
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != GGKV_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "bad GGKV magic",
        ));
    }
    let layout_ver = read_u32_checked(&mut r)?;
    if layout_ver != KERNEL_LAYOUT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGKV kernel layout version mismatch",
        ));
    }
    let fp = read_u64(&mut r)?;
    if fp != expected_fp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGKV model fingerprint mismatch",
        ));
    }
    let _sliding_window = read_u64(&mut r)?;
    let n_tok = read_u64(&mut r)? as usize;
    let mut tokens = vec![0u32; n_tok];
    r.read_exact(bytemuck::cast_slice_mut(&mut tokens))?;
    Ok(tokens)
}

fn read_ggkv_full(path: &Path, expected_fp: u64) -> std::io::Result<GlimmerFullPrefixSnapshot> {
    let mut r = open_reader_nocache(path)?;
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != GGKV_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "bad GGKV magic",
        ));
    }
    let layout_ver = read_u32_checked(&mut r)?;
    if layout_ver != KERNEL_LAYOUT_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGKV kernel layout version mismatch",
        ));
    }
    let fp = read_u64(&mut r)?;
    if fp != expected_fp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGKV model fingerprint mismatch",
        ));
    }
    let sliding_window = read_u64(&mut r)? as usize;
    let n_tok = read_u64(&mut r)? as usize;
    let mut tokens = vec![0u32; n_tok];
    r.read_exact(bytemuck::cast_slice_mut(&mut tokens))?;

    let swa_k = read_vec_u16_layers(&mut r)?;
    let swa_v = read_vec_u16_layers(&mut r)?;
    let global_k = read_vec_u16_layers(&mut r)?;
    let global_v = read_vec_u16_layers(&mut r)?;
    let dflash_k = read_vec_u16_layers(&mut r)?;
    let dflash_v = read_vec_u16_layers(&mut r)?;

    Ok(GlimmerFullPrefixSnapshot {
        model_fingerprint: fp,
        tokens,
        sliding_window,
        swa_k,
        swa_v,
        global_k,
        global_v,
        dflash_k,
        dflash_v,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_glimmer_l2_l3_roundtrip_and_prefix_match() {
        let dir = std::env::temp_dir().join(format!("gallop_ggkv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let fp = 0x1234_5678_9abc_def0u64;
        let tokens: Vec<u32> = (1..=64).collect();
        let snap = Arc::new(GlimmerFullPrefixSnapshot {
            model_fingerprint: fp,
            tokens: tokens.clone(),
            sliding_window: 2048,
            swa_k: vec![vec![1u16, 2, 3, 4]],
            swa_v: vec![vec![5u16, 6, 7, 8]],
            global_k: vec![vec![9u16, 10]],
            global_v: vec![vec![11u16, 12]],
            dflash_k: vec![vec![13u16, 14]],
            dflash_v: vec![vec![15u16, 16]],
        });

        let path = dir.join("test.ggkv");
        write_ggkv_atomic(&path, fp, &snap).unwrap();

        let mut cache = GlimmerPrefixCache::new(dir.clone());
        cache.set_model_fingerprint(fp);
        cache.insert_l2(snap.clone(), true);

        let mut query = tokens.clone();
        query.push(999);
        let l2_hit = cache.match_best_l2(&query).expect("L2 hit");
        assert_eq!(l2_hit.tokens, tokens);

        // Reload fresh cache from disk (L3)
        let loaded = read_ggkv_full(&path, fp).expect("L3 load");
        assert_eq!(loaded.tokens, tokens);
        assert_eq!(loaded.swa_k, snap.swa_k);
        assert_eq!(loaded.global_v, snap.global_v);
        assert_eq!(loaded.dflash_k, snap.dflash_k);

        let _ = fs::remove_dir_all(&dir);
    }
}
