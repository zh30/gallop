//! Block-level Radix Tree Prefix Cache tailored for Inkling 2 Mini + Pi Agent multi-turn loops.
//!
//! Because Inkling 2 Mini has a 5:1 SWA-to-Global ratio:
//! - Only 8 logical layers out of 48 grow linearly with context (32 KiB/token in FP16).
//! - At each cached prefix checkpoint (every `BLOCK_SIZE = 16` tokens), we store:
//!   1. References to the 8 global layers' paged KV block IDs;
//!   2. Lightweight snapshot of the 48-slot short-conv (`k=4`, 3 past frames) state;
//!   3. Optional SWA tail-window metadata for instant multi-turn Pi Agent TTFT (< 150ms).

use crate::model::FullPrefixSnapshot;
use gallop_protocol::{KvPrecision, RadixCacheStats};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const RADIX_BLOCK_TOKENS: usize = 16;

#[derive(Debug, Clone)]
pub struct PrefixMatch {
    /// Number of leading prompt tokens matched in cache (always a multiple of `RADIX_BLOCK_TOKENS`).
    pub matched_tokens: usize,
    /// Ordered physical KV page IDs for the matched prefix blocks.
    pub page_ids: Vec<usize>,
    /// Restored short-conv state snapshot (if stored at the matched node).
    pub conv_snapshot: Option<Vec<f32>>,
}

struct RadixNode {
    children: HashMap<Vec<u32>, usize>,
    parent: Option<usize>,
    edge_tokens: Vec<u32>,
    page_id: Option<usize>,
    conv_snapshot: Option<Vec<f32>>,
    last_access: Instant,
    ref_count: usize,
}

/// Memory-bounded Radix Tree prefix KV cache with LRU eviction and secure zeroization.
pub struct RadixPrefixCache {
    nodes: Vec<Option<RadixNode>>,
    free_pages: Vec<usize>,
    max_pages: usize,
    enabled: bool,
    total_lookups: u64,
    total_hits: u64,
}

impl RadixPrefixCache {
    /// Allocate a Radix Prefix Cache with `max_pages` KV pages (each page holds 16 tokens
    /// across all 8 global full-attention layers = 512 KiB/page in FP16).
    pub fn new(max_pages: usize, enabled: bool) -> Self {
        let root = RadixNode {
            children: HashMap::new(),
            parent: None,
            edge_tokens: Vec::new(),
            page_id: None,
            conv_snapshot: None,
            last_access: Instant::now(),
            ref_count: 1,
        };
        let free_pages = (0..max_pages).rev().collect();
        Self {
            nodes: vec![Some(root)],
            free_pages,
            max_pages,
            enabled,
            total_lookups: 0,
            total_hits: 0,
        }
    }

    /// Match the longest cached prefix of `tokens` aligned to `RADIX_BLOCK_TOKENS`.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> PrefixMatch {
        self.total_lookups += 1;
        if !self.enabled || tokens.len() < RADIX_BLOCK_TOKENS {
            return PrefixMatch {
                matched_tokens: 0,
                page_ids: Vec::new(),
                conv_snapshot: None,
            };
        }

        let now = Instant::now();
        let mut cur_node = 0usize;
        let mut matched_tokens = 0usize;
        let mut page_ids = Vec::new();
        let mut conv_snapshot = None;

        for block in tokens.chunks_exact(RADIX_BLOCK_TOKENS) {
            let next = self.nodes[cur_node]
                .as_ref()
                .and_then(|n| n.children.get(block).copied());
            match next {
                Some(child_id) => {
                    if let Some(child) = self.nodes[child_id].as_mut() {
                        child.last_access = now;
                        if let Some(pid) = child.page_id {
                            page_ids.push(pid);
                            matched_tokens += RADIX_BLOCK_TOKENS;
                            if child.conv_snapshot.is_some() {
                                conv_snapshot = child.conv_snapshot.clone();
                            }
                        }
                    }
                    cur_node = child_id;
                }
                None => break,
            }
        }

        if matched_tokens > 0 {
            self.total_hits += 1;
        }
        PrefixMatch {
            matched_tokens,
            page_ids,
            conv_snapshot,
        }
    }

    /// Insert newly prefilled blocks into the Radix Tree, returning allocated page IDs.
    pub fn insert_prefix(
        &mut self,
        tokens: &[u32],
        final_conv_snapshot: Option<Vec<f32>>,
    ) -> Vec<usize> {
        if !self.enabled || tokens.len() < RADIX_BLOCK_TOKENS {
            return Vec::new();
        }
        let now = Instant::now();
        let mut cur_node = 0usize;
        let mut pages = Vec::new();
        let total_blocks = tokens.len() / RADIX_BLOCK_TOKENS;

        for (blk_idx, block) in tokens.chunks_exact(RADIX_BLOCK_TOKENS).enumerate() {
            let existing = self.nodes[cur_node]
                .as_ref()
                .and_then(|n| n.children.get(block).copied());

            if let Some(child_id) = existing {
                if let Some(child) = self.nodes[child_id].as_mut() {
                    child.last_access = now;
                    if let Some(pid) = child.page_id {
                        pages.push(pid);
                    }
                    if blk_idx + 1 == total_blocks && final_conv_snapshot.is_some() {
                        child.conv_snapshot = final_conv_snapshot.clone();
                    }
                }
                cur_node = child_id;
                continue;
            }

            let Some(page_id) = self.alloc_page_or_evict() else {
                break;
            };
            let new_id = self.nodes.len();
            let snap = if blk_idx + 1 == total_blocks {
                final_conv_snapshot.clone()
            } else {
                None
            };
            self.nodes.push(Some(RadixNode {
                children: HashMap::new(),
                parent: Some(cur_node),
                edge_tokens: block.to_vec(),
                page_id: Some(page_id),
                conv_snapshot: snap,
                last_access: now,
                ref_count: 0,
            }));
            if let Some(parent) = self.nodes[cur_node].as_mut() {
                parent.children.insert(block.to_vec(), new_id);
            }
            pages.push(page_id);
            cur_node = new_id;
        }
        pages
    }

    fn alloc_page_or_evict(&mut self) -> Option<usize> {
        if let Some(p) = self.free_pages.pop() {
            return Some(p);
        }
        // Evict least-recently-used unreferenced leaf node
        let mut victim: Option<(usize, Instant)> = None;
        for (idx, slot) in self.nodes.iter().enumerate().skip(1) {
            if let Some(node) = slot {
                if node.children.is_empty() && node.ref_count == 0 {
                    match victim {
                        None => victim = Some((idx, node.last_access)),
                        Some((_, ts)) if node.last_access < ts => victim = Some((idx, node.last_access)),
                        _ => {}
                    }
                }
            }
        }
        let (victim_idx, _) = victim?;
        let removed = self.nodes[victim_idx].take()?;
        if let Some(parent_idx) = removed.parent {
            if let Some(parent) = self.nodes[parent_idx].as_mut() {
                parent.children.remove(&removed.edge_tokens);
            }
        }
        removed.page_id
    }

    /// Purge all cached prefixes and securely zeroize stored conv snapshots.
    pub fn purge_and_zeroize(&mut self) {
        for slot in self.nodes.iter_mut().skip(1) {
            if let Some(mut node) = slot.take() {
                if let Some(mut snap) = node.conv_snapshot.take() {
                    snap.fill(0.0);
                }
            }
        }
        self.nodes.truncate(1);
        if let Some(root) = self.nodes[0].as_mut() {
            root.children.clear();
        }
        self.free_pages = (0..self.max_pages).rev().collect();
    }

    pub fn stats(&self) -> RadixCacheStats {
        let used = self.max_pages.saturating_sub(self.free_pages.len());
        let hit_rate_pct = if self.total_lookups == 0 {
            0.0
        } else {
            (self.total_hits as f32 / self.total_lookups as f32) * 100.0
        };
        RadixCacheStats {
            enabled: self.enabled,
            cached_blocks: used,
            max_blocks: self.max_pages,
            cached_tokens: used * RADIX_BLOCK_TOKENS,
            hit_rate_pct,
            total_hits: self.total_hits,
            total_lookups: self.total_lookups,
        }
    }
}

// ============================================================================
// 3-Tier Exact Hybrid Prefix Cache (L1 Arena + L2 Resident UMA + L3 NVMe SSD)
// ============================================================================

const GKV_MAGIC: &[u8; 4] = b"GKV1";
const GKV_VERSION: u32 = 1;
const GKV_VERSION_Q8: u32 = 2;
const GKV_HEADER_BYTES: usize = 48;

/// Fast deterministic 64-bit FNV-1a hash over token IDs (or model fingerprint bytes).
pub fn fnv1a_u32(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Compute a strict model fingerprint from weight size + config so L3 disk cache never loads stale KV!
pub fn compute_model_fingerprint(model_dir: &Path, main_weight_bytes: u64) -> u64 {
    compute_model_fingerprint_with_precision(model_dir, main_weight_bytes, KvPrecision::Fp16)
}

pub fn compute_model_fingerprint_with_precision(
    model_dir: &Path,
    main_weight_bytes: u64,
    kv_precision: KvPrecision,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    match kv_precision {
        KvPrecision::Fp16 => feed(b"gallop-inkling2-q4attn-fp16kv-logicalswa-v2"),
        KvPrecision::Q8_0 => feed(b"gallop-inkling2-q4attn-q8fullkv-logicalswa-v2"),
    }
    feed(&crate::prefix_cache::KERNEL_LAYOUT_VERSION.to_le_bytes());
    feed(&main_weight_bytes.to_le_bytes());
    if let Ok(cfg_bytes) = fs::read(model_dir.join("config.json")) {
        feed(&cfg_bytes);
    }
    h
}

struct L2Entry {
    snap: Arc<FullPrefixSnapshot>,
    token_hash: u64,
    pinned: bool,
    last_access: Instant,
}

struct L3DiskEntry {
    path: PathBuf,
    tokens: Vec<u32>,
    token_hash: u64,
    file_bytes: u64,
    last_access: Instant,
}

/// Production L2 (Resident UMA) + L3 (Persistent NVMe SSD) Prefix Cache with real hit tracking.
pub struct TieredPrefixCache {
    enabled: bool,
    max_l2_bytes: usize,
    max_l3_bytes: u64,
    cache_dir: PathBuf,
    model_fingerprint: u64,
    l2_entries: Vec<L2Entry>,
    l2_used_bytes: usize,
    l3_entries: Vec<L3DiskEntry>,
    /// Limits concurrent background L3 disk writes to at most 1 (prevents stacked Arc RAM spikes!).
    l3_in_flight: Arc<AtomicUsize>,
    pub total_lookups: u64,
    pub total_hits: u64,
    pub l1_hits: u64,
    pub l2_hits: u64,
    pub l3_hits: u64,
    pub last_hit_tokens: usize,
}

impl TieredPrefixCache {
    pub fn new(
        enabled: bool,
        max_l2_bytes: usize,
        max_l3_bytes: u64,
        cache_dir: PathBuf,
        model_fingerprint: u64,
    ) -> Self {
        let mut cache = Self {
            enabled,
            max_l2_bytes,
            max_l3_bytes,
            cache_dir,
            model_fingerprint,
            l2_entries: Vec::new(),
            l2_used_bytes: 0,
            l3_entries: Vec::new(),
            l3_in_flight: Arc::new(AtomicUsize::new(0)),
            total_lookups: 0,
            total_hits: 0,
            l1_hits: 0,
            l2_hits: 0,
            l3_hits: 0,
            last_hit_tokens: 0,
        };
        if enabled && model_fingerprint != 0 {
            cache.scan_l3_headers();
        }
        cache
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn set_model_fingerprint(&mut self, fp: u64) {
        self.model_fingerprint = fp;
        self.l2_entries.clear();
        self.l2_used_bytes = 0;
        self.l3_entries.clear();
        if self.enabled && fp != 0 {
            self.scan_l3_headers();
        }
    }

    /// Scan `~/.gallop/cache/*.gkv` headers only (<2 ms!) to index all compatible on-disk prefixes.
    pub fn scan_l3_headers(&mut self) {
        self.l3_entries.clear();
        let Ok(rd) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("gkv") {
                continue;
            }
            if path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.starts_with('.'))
                .unwrap_or(false)
            {
                continue;
            }
            if let Ok((fp, token_hash, tokens, file_bytes)) = read_gkv_header(&path) {
                if fp == self.model_fingerprint && !tokens.is_empty() {
                    self.l3_entries.push(L3DiskEntry {
                        path,
                        tokens,
                        token_hash,
                        file_bytes,
                        last_access: Instant::now(),
                    });
                }
            }
        }
        tracing::info!(
            entries = self.l3_entries.len(),
            dir = %self.cache_dir.display(),
            "Indexed L3 persistent NVMe KV cache"
        );
    }

    /// Longest exact prefix match in L2 UMA Pool (`snap.tokens.len() < prompt_ids.len()`).
    pub fn match_best_l2(&mut self, prompt_ids: &[u32]) -> Option<Arc<FullPrefixSnapshot>> {
        if !self.enabled || prompt_ids.len() < 2 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.l2_entries.iter().enumerate() {
            let len = e.snap.tokens.len();
            if len > best_len && len < prompt_ids.len() && prompt_ids[..len] == e.snap.tokens[..] {
                best_len = len;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            self.l2_entries[idx].last_access = Instant::now();
            return Some(Arc::clone(&self.l2_entries[idx].snap));
        }
        None
    }

    /// Check length of best on-disk L3 match without reading KV payload yet.
    pub fn best_l3_match_len(&self, prompt_ids: &[u32]) -> usize {
        if !self.enabled || prompt_ids.len() < 2 {
            return 0;
        }
        self.l3_entries
            .iter()
            .filter(|e| {
                let l = e.tokens.len();
                l < prompt_ids.len() && prompt_ids[..l] == e.tokens[..]
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Load the best matching on-disk L3 `GKV1` snapshot sequentially into UMA and promote to L2!
    pub fn load_best_l3(&mut self, prompt_ids: &[u32]) -> Option<Arc<FullPrefixSnapshot>> {
        if !self.enabled || prompt_ids.len() < 2 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.l3_entries.iter().enumerate() {
            let l = e.tokens.len();
            if l > best_len && l < prompt_ids.len() && prompt_ids[..l] == e.tokens[..] {
                best_len = l;
                best_idx = Some(i);
            }
        }
        let idx = best_idx?;
        let path = self.l3_entries[idx].path.clone();
        match load_gkv_full(&path, self.model_fingerprint) {
            Ok(snap) => {
                self.l3_entries[idx].last_access = Instant::now();
                let arc = Arc::new(snap);
                self.insert_l2(Arc::clone(&arc), true);
                Some(arc)
            }
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "Failed loading L3 cache file; removing corrupt entry");
                let _ = fs::remove_file(&path);
                self.l3_entries.remove(idx);
                None
            }
        }
    }

    /// Insert a full prefix snapshot into L2 UMA pool with LRU eviction + zeroization.
    pub fn insert_l2(&mut self, snap: Arc<FullPrefixSnapshot>, pinned: bool) {
        if !self.enabled || snap.tokens.is_empty() {
            return;
        }
        let bytes = snap.byte_size();
        if bytes > self.max_l2_bytes {
            return;
        }
        let token_hash = fnv1a_u32(&snap.tokens);
        if let Some(existing) = self
            .l2_entries
            .iter_mut()
            .find(|e| e.token_hash == token_hash && e.snap.tokens.len() == snap.tokens.len())
        {
            existing.last_access = Instant::now();
            existing.pinned |= pinned;
            return;
        }

        while self.l2_used_bytes + bytes > self.max_l2_bytes && !self.l2_entries.is_empty() {
            // Prefer evicting LRU unpinned first; if all pinned, evict oldest pinned
            let victim = self
                .l2_entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_access)
                .or_else(|| {
                    self.l2_entries
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_access)
                })
                .map(|(i, _)| i);
            let Some(vi) = victim else { break };
            let mut removed = self.l2_entries.remove(vi);
            self.l2_used_bytes = self.l2_used_bytes.saturating_sub(removed.snap.byte_size());
            if let Some(s) = Arc::get_mut(&mut removed.snap) {
                s.zeroize();
            }
        }

        self.l2_used_bytes += bytes;
        self.l2_entries.push(L2Entry {
            snap,
            token_hash,
            pinned,
            last_access: Instant::now(),
        });
    }

    /// Persist a long prefix snapshot asynchronously to `~/.gallop/cache/*.gkv` (0 ms inference stall!).
    /// Enforces max 1 concurrent background write so stacked `Arc<FullPrefixSnapshot>` never spike UMA!
    pub fn persist_l3_async(&mut self, snap: Arc<FullPrefixSnapshot>) {
        if !self.enabled || self.model_fingerprint == 0 || snap.tokens.len() < 1024 {
            return;
        }
        if self
            .l3_in_flight
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            tracing::debug!(tokens = snap.tokens.len(), "Skipping async L3 write: previous persistence still in flight");
            return;
        }
        let token_hash = fnv1a_u32(&snap.tokens);
        if self
            .l3_entries
            .iter()
            .any(|e| e.token_hash == token_hash && e.tokens.len() == snap.tokens.len())
        {
            self.l3_in_flight.store(0, Ordering::Release);
            return;
        }

        let est_bytes = (GKV_HEADER_BYTES + snap.byte_size()) as u64;
        if est_bytes > self.max_l3_bytes {
            self.l3_in_flight.store(0, Ordering::Release);
            return;
        }

        // Enforce disk budget via LRU deletion before adding new file
        let mut total_disk: u64 = self.l3_entries.iter().map(|e| e.file_bytes).sum();
        while total_disk + est_bytes > self.max_l3_bytes && !self.l3_entries.is_empty() {
            if let Some((vi, _)) = self
                .l3_entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_access)
            {
                let old = self.l3_entries.remove(vi);
                total_disk = total_disk.saturating_sub(old.file_bytes);
                let _ = fs::remove_file(&old.path);
            }
        }

        let filename = format!(
            "gkv-{:016x}-{}-{:016x}.gkv",
            self.model_fingerprint,
            snap.tokens.len(),
            token_hash
        );
        let final_path = self.cache_dir.join(&filename);
        self.l3_entries.push(L3DiskEntry {
            path: final_path.clone(),
            tokens: snap.tokens.clone(),
            token_hash,
            file_bytes: est_bytes,
            last_access: Instant::now(),
        });

        let dir = self.cache_dir.clone();
        let fp = self.model_fingerprint;
        let in_flight = Arc::clone(&self.l3_in_flight);
        std::thread::spawn(move || {
            let res = save_gkv_atomic(&dir, &final_path, fp, token_hash, &snap);
            in_flight.store(0, Ordering::Release);
            if let Err(e) = res {
                tracing::warn!(error = %e, path = %final_path.display(), "Async L3 KV cache write failed");
            } else {
                tracing::info!(
                    tokens = snap.tokens.len(),
                    mib = est_bytes / (1024 * 1024),
                    path = %final_path.display(),
                    "Persisted L3 NVMe KV prefix cache"
                );
            }
        });
    }

    /// Synchronous L3 save (used by benchmarks and tests).
    pub fn persist_l3_sync(&mut self, snap: &FullPrefixSnapshot) -> std::io::Result<PathBuf> {
        let token_hash = fnv1a_u32(&snap.tokens);
        let filename = format!(
            "gkv-{:016x}-{}-{:016x}.gkv",
            self.model_fingerprint,
            snap.tokens.len(),
            token_hash
        );
        let final_path = self.cache_dir.join(&filename);
        save_gkv_atomic(&self.cache_dir, &final_path, self.model_fingerprint, token_hash, snap)?;
        let file_bytes = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
        self.l3_entries.retain(|e| e.path != final_path);
        self.l3_entries.push(L3DiskEntry {
            path: final_path.clone(),
            tokens: snap.tokens.clone(),
            token_hash,
            file_bytes,
            last_access: Instant::now(),
        });
        Ok(final_path)
    }

    pub fn record_lookup(&mut self, tier: u8, matched_tokens: usize) {
        self.total_lookups += 1;
        if matched_tokens > 0 {
            self.total_hits += 1;
            self.last_hit_tokens = matched_tokens;
            match tier {
                1 => self.l1_hits += 1,
                2 => self.l2_hits += 1,
                3 => self.l3_hits += 1,
                _ => {}
            }
        }
    }

    /// Securely zeroize all L2 UMA memory AND delete all L3 disk cache files!
    pub fn purge_and_zeroize(&mut self) {
        for mut e in self.l2_entries.drain(..) {
            if let Some(s) = Arc::get_mut(&mut e.snap) {
                s.zeroize();
            }
        }
        self.l2_used_bytes = 0;
        for e in self.l3_entries.drain(..) {
            let _ = fs::remove_file(&e.path);
        }
        if let Ok(rd) = fs::read_dir(&self.cache_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gkv") {
                    let _ = fs::remove_file(p);
                }
            }
        }
        self.last_hit_tokens = 0;
    }

    pub fn l2_used_mib(&self) -> u64 {
        (self.l2_used_bytes as u64) / (1024 * 1024)
    }

    pub fn stats(&self, live_tokens: usize) -> RadixCacheStats {
        let l2_tokens: usize = self.l2_entries.iter().map(|e| e.snap.tokens.len()).sum();
        let cached_tokens = l2_tokens.max(live_tokens);
        let cached_blocks = cached_tokens / RADIX_BLOCK_TOKENS;
        let max_blocks = (self.max_l2_bytes / (512 * 1024)).max(256);
        let hit_rate_pct = if self.total_lookups == 0 {
            0.0
        } else {
            (self.total_hits as f32 / self.total_lookups as f32) * 100.0
        };
        RadixCacheStats {
            enabled: self.enabled,
            cached_blocks,
            max_blocks,
            cached_tokens,
            hit_rate_pct,
            total_hits: self.total_hits,
            total_lookups: self.total_lookups,
        }
    }
}

impl crate::prefix_cache::PrefixCacheBackend for TieredPrefixCache {
    fn model_fingerprint(&self) -> u64 {
        self.model_fingerprint
    }

    fn set_model_fingerprint(&mut self, fp: u64) {
        TieredPrefixCache::set_model_fingerprint(self, fp);
    }

    fn trim_l2_to_budget(&mut self, max_bytes: usize) {
        while self.l2_used_bytes > max_bytes && !self.l2_entries.is_empty() {
            if let Some((idx, _)) = self
                .l2_entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (e.pinned, e.last_access))
            {
                let mut evicted = self.l2_entries.remove(idx);
                self.l2_used_bytes = self.l2_used_bytes.saturating_sub(evicted.snap.byte_size());
                if let Some(s) = Arc::get_mut(&mut evicted.snap) {
                    s.zeroize();
                }
            } else {
                break;
            }
        }
    }

    fn purge_l2(&mut self) {
        for mut e in self.l2_entries.drain(..) {
            if let Some(s) = Arc::get_mut(&mut e.snap) {
                s.zeroize();
            }
        }
        self.l2_used_bytes = 0;
    }

    fn summary(&self) -> crate::prefix_cache::PrefixCacheSummary {
        let l3_bytes: u64 = self.l3_entries.iter().map(|e| e.file_bytes).sum();
        crate::prefix_cache::PrefixCacheSummary {
            l2_entries: self.l2_entries.len(),
            l2_bytes: self.l2_used_bytes,
            l3_entries: self.l3_entries.len(),
            l3_bytes,
        }
    }
}

fn read_u32_le(slice: &[u8]) -> std::io::Result<u32> {
    let bytes: [u8; 4] = slice.try_into().map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated u32 field")
    })?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(slice: &[u8]) -> std::io::Result<u64> {
    let bytes: [u8; 8] = slice.try_into().map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated u64 field")
    })?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_gkv_header(path: &Path) -> std::io::Result<(u64, u64, Vec<u32>, u64)> {
    let meta = fs::metadata(path)?;
    let mut f = BufReader::new(File::open(path)?);
    let mut hdr = [0u8; GKV_HEADER_BYTES];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != GKV_MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad GKV magic"));
    }
    let ver = read_u32_le(&hdr[4..8])?;
    if ver != GKV_VERSION && ver != GKV_VERSION_Q8 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported GKV version"));
    }
    let fp = read_u64_le(&hdr[8..16])?;
    let token_hash = read_u64_le(&hdr[16..24])?;
    let n_tokens = read_u32_le(&hdr[24..28])? as usize;
    let mut tok_bytes = vec![0u8; n_tokens * 4];
    f.read_exact(&mut tok_bytes)?;
    let mut tokens = Vec::with_capacity(n_tokens);
    for c in tok_bytes.chunks_exact(4) {
        tokens.push(read_u32_le(c)?);
    }
    if fnv1a_u32(&tokens) != token_hash {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "token hash mismatch"));
    }
    Ok((fp, token_hash, tokens, meta.len()))
}

fn load_gkv_full(path: &Path, expected_fp: u64) -> std::io::Result<FullPrefixSnapshot> {
    let mut f = crate::prefix_cache::open_reader_nocache(path)?;
    let mut hdr = [0u8; GKV_HEADER_BYTES];
    f.read_exact(&mut hdr)?;
    let ver = read_u32_le(&hdr[4..8])?;
    if &hdr[0..4] != GKV_MAGIC || (ver != GKV_VERSION && ver != GKV_VERSION_Q8) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid GKV header"));
    }
    let full_kv_q8 = ver == GKV_VERSION_Q8;
    let fp = read_u64_le(&hdr[8..16])?;
    if fp != expected_fp {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "model fingerprint mismatch"));
    }
    let token_hash = read_u64_le(&hdr[16..24])?;
    let n_tokens = read_u32_le(&hdr[24..28])? as usize;
    let n_full_layers = read_u32_le(&hdr[28..32])? as usize;
    let n_swa_layers = read_u32_le(&hdr[32..36])? as usize;
    let swa_valid_frames = read_u32_le(&hdr[36..40])? as usize;
    let kv_dim = read_u32_le(&hdr[40..44])? as usize;
    let conv_len_f32 = read_u32_le(&hdr[44..48])? as usize;

    let mut tokens = vec![0u32; n_tokens];
    f.read_exact(bytemuck::cast_slice_mut(&mut tokens))?;
    if fnv1a_u32(&tokens) != token_hash {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "token hash mismatch"));
    }

    let mut conv_state = vec![0f32; conv_len_f32];
    f.read_exact(bytemuck::cast_slice_mut(&mut conv_state))?;

    let swa_elems = n_swa_layers * swa_valid_frames * kv_dim;
    let mut swa_k = vec![0u16; swa_elems];
    let mut swa_v = vec![0u16; swa_elems];
    f.read_exact(bytemuck::cast_slice_mut(&mut swa_k))?;
    f.read_exact(bytemuck::cast_slice_mut(&mut swa_v))?;

    let (full_k, full_v, full_k_q8, full_v_q8, full_k_scales, full_v_scales) = if full_kv_q8 {
        let full_elems = n_full_layers * n_tokens * kv_dim;
        let mut qk = vec![0i8; full_elems];
        let mut qv = vec![0i8; full_elems];
        f.read_exact(bytemuck::cast_slice_mut(&mut qk))?;
        f.read_exact(bytemuck::cast_slice_mut(&mut qv))?;
        let mut sc_len_bytes = [0u8; 8];
        f.read_exact(&mut sc_len_bytes)?;
        let sc_elems = u64::from_le_bytes(sc_len_bytes) as usize;
        let mut ks = vec![0u16; sc_elems];
        let mut vs = vec![0u16; sc_elems];
        f.read_exact(bytemuck::cast_slice_mut(&mut ks))?;
        f.read_exact(bytemuck::cast_slice_mut(&mut vs))?;
        (Vec::new(), Vec::new(), qk, qv, ks, vs)
    } else {
        let full_elems = n_full_layers * n_tokens * kv_dim;
        let mut fk = vec![0u16; full_elems];
        let mut fv = vec![0u16; full_elems];
        f.read_exact(bytemuck::cast_slice_mut(&mut fk))?;
        f.read_exact(bytemuck::cast_slice_mut(&mut fv))?;
        (fk, fv, Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    // Optional trailing DSPK section (backwards-compatible with legacy GKV1 files!)
    let mut dspark_kv = None;
    let mut tag = [0u8; 4];
    if f.read_exact(&mut tag).is_ok() && &tag == b"DSPK" {
        let mut meta = [0u8; 40];
        if f.read_exact(&mut meta).is_ok() {
            let kv_len = read_u64_le(&meta[0..8])? as usize;
            let l0 = read_u64_le(&meta[8..16])? as usize;
            let l1 = read_u64_le(&meta[16..24])? as usize;
            let l2 = read_u64_le(&meta[24..32])? as usize;
            let f_len = read_u64_le(&meta[32..40])? as usize;
            let mut k0 = vec![0u16; l0];
            let mut v0 = vec![0u16; l0];
            let mut k1 = vec![0u16; l1];
            let mut v1 = vec![0u16; l1];
            let mut k2 = vec![0u16; l2];
            let mut v2 = vec![0u16; l2];
            let mut f_rnn = vec![0f32; f_len];
            let ok = f.read_exact(bytemuck::cast_slice_mut(&mut k0)).is_ok()
                && f.read_exact(bytemuck::cast_slice_mut(&mut v0)).is_ok()
                && f.read_exact(bytemuck::cast_slice_mut(&mut k1)).is_ok()
                && f.read_exact(bytemuck::cast_slice_mut(&mut v1)).is_ok()
                && f.read_exact(bytemuck::cast_slice_mut(&mut k2)).is_ok()
                && f.read_exact(bytemuck::cast_slice_mut(&mut v2)).is_ok()
                && f.read_exact(bytemuck::cast_slice_mut(&mut f_rnn)).is_ok();
            if ok {
                dspark_kv = Some(crate::dspark::DsparkKvSnapshot {
                    kv_len,
                    layers_k: [k0, k1, k2],
                    layers_v: [v0, v1, v2],
                    f_rnn,
                });
            }
        }
    }

    Ok(FullPrefixSnapshot {
        tokens,
        n_full_layers,
        n_swa_layers,
        swa_valid_frames,
        kv_dim,
        full_kv_q8,
        full_k,
        full_v,
        full_k_q8,
        full_v_q8,
        full_k_scales,
        full_v_scales,
        swa_k,
        swa_v,
        conv_state,
        dspark_kv,
    })
}

fn save_gkv_atomic(
    cache_dir: &Path,
    final_path: &Path,
    model_fp: u64,
    token_hash: u64,
    snap: &FullPrefixSnapshot,
) -> std::io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(cache_dir, fs::Permissions::from_mode(0o700));
    }
    let tmp_path = cache_dir.join(format!(".tmp-{:016x}-{}.gkv", token_hash, snap.tokens.len()));
    {
        let file = File::create(&tmp_path)?;
        crate::prefix_cache::set_file_nocache(&file);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
        }
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let mut hdr = [0u8; GKV_HEADER_BYTES];
        let ver = if snap.full_kv_q8 { GKV_VERSION_Q8 } else { GKV_VERSION };
        hdr[0..4].copy_from_slice(GKV_MAGIC);
        hdr[4..8].copy_from_slice(&ver.to_le_bytes());
        hdr[8..16].copy_from_slice(&model_fp.to_le_bytes());
        hdr[16..24].copy_from_slice(&token_hash.to_le_bytes());
        hdr[24..28].copy_from_slice(&(snap.tokens.len() as u32).to_le_bytes());
        hdr[28..32].copy_from_slice(&(snap.n_full_layers as u32).to_le_bytes());
        hdr[32..36].copy_from_slice(&(snap.n_swa_layers as u32).to_le_bytes());
        hdr[36..40].copy_from_slice(&(snap.swa_valid_frames as u32).to_le_bytes());
        hdr[40..44].copy_from_slice(&(snap.kv_dim as u32).to_le_bytes());
        hdr[44..48].copy_from_slice(&(snap.conv_state.len() as u32).to_le_bytes());
        w.write_all(&hdr)?;
        w.write_all(bytemuck::cast_slice(&snap.tokens))?;
        w.write_all(bytemuck::cast_slice(&snap.conv_state))?;
        w.write_all(bytemuck::cast_slice(&snap.swa_k))?;
        w.write_all(bytemuck::cast_slice(&snap.swa_v))?;
        if snap.full_kv_q8 {
            w.write_all(bytemuck::cast_slice(&snap.full_k_q8))?;
            w.write_all(bytemuck::cast_slice(&snap.full_v_q8))?;
            w.write_all(&(snap.full_k_scales.len() as u64).to_le_bytes())?;
            w.write_all(bytemuck::cast_slice(&snap.full_k_scales))?;
            w.write_all(bytemuck::cast_slice(&snap.full_v_scales))?;
        } else {
            w.write_all(bytemuck::cast_slice(&snap.full_k))?;
            w.write_all(bytemuck::cast_slice(&snap.full_v))?;
        }
        if let Some(dkv) = &snap.dspark_kv {
            w.write_all(b"DSPK")?;
            w.write_all(&(dkv.kv_len as u64).to_le_bytes())?;
            w.write_all(&(dkv.layers_k[0].len() as u64).to_le_bytes())?;
            w.write_all(&(dkv.layers_k[1].len() as u64).to_le_bytes())?;
            w.write_all(&(dkv.layers_k[2].len() as u64).to_le_bytes())?;
            w.write_all(&(dkv.f_rnn.len() as u64).to_le_bytes())?;
            for i in 0..3 {
                w.write_all(bytemuck::cast_slice(&dkv.layers_k[i]))?;
                w.write_all(bytemuck::cast_slice(&dkv.layers_v[i]))?;
            }
            w.write_all(bytemuck::cast_slice(&dkv.f_rnn))?;
        }
        w.flush()?;
    }
    fs::rename(&tmp_path, final_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_prefix_hit_and_lru_eviction() {
        let mut cache = RadixPrefixCache::new(4, true);
        let prompt1: Vec<u32> = (0..48).collect(); // 3 blocks
        let pages = cache.insert_prefix(&prompt1, Some(vec![1.0, 2.0]));
        assert_eq!(pages.len(), 3);

        // Turn 2 shares 32 tokens with turn 1
        let mut prompt2: Vec<u32> = (0..32).collect();
        prompt2.extend(100..116);
        let m = cache.match_prefix(&prompt2);
        assert_eq!(m.matched_tokens, 32);
        assert_eq!(m.page_ids.len(), 2);

        // Insert 2 more blocks -> triggers LRU eviction seamlessly without panic
        let prompt3: Vec<u32> = (200..232).collect();
        let p3 = cache.insert_prefix(&prompt3, None);
        assert_eq!(p3.len(), 2);

        cache.purge_and_zeroize();
        assert_eq!(cache.stats().cached_blocks, 0);
    }

    #[test]
    fn test_tiered_prefix_cache_l2_l3_roundtrip_and_purge() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "gallop_cache_unit_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);

        let snap = Arc::new(FullPrefixSnapshot {
            tokens: (0..256u32).map(|i| i + 10).collect(),
            n_full_layers: 2,
            n_swa_layers: 2,
            swa_valid_frames: 256,
            kv_dim: 4,
            full_kv_q8: false,
            full_k: vec![0x3c00; 2 * 256 * 4],
            full_v: vec![0x4000; 2 * 256 * 4],
            full_k_q8: Vec::new(),
            full_v_q8: Vec::new(),
            full_k_scales: Vec::new(),
            full_v_scales: Vec::new(),
            swa_k: vec![0x3800; 2 * 256 * 4],
            swa_v: vec![0x4200; 2 * 256 * 4],
            conv_state: vec![1.25f32; 64],
            dspark_kv: None,
        });

        let mut cache = TieredPrefixCache::new(true, 64 * 1024 * 1024, 64 * 1024 * 1024, tmp_dir.clone(), 0xCAFE_BABE_1234_5678);
        cache.insert_l2(Arc::clone(&snap), true);

        let mut query: Vec<u32> = (0..256u32).map(|i| i + 10).collect();
        query.push(9999);
        let l2_hit = cache.match_best_l2(&query).expect("L2 hit expected");
        assert_eq!(l2_hit.tokens.len(), 256);

        // Save to L3 synchronously
        cache.persist_l3_sync(&snap).expect("L3 save expected");
        assert_eq!(cache.l3_entries.len(), 1);

        // Cold restart with matching model fingerprint -> finds L3 header and loads bit-exact!
        let mut cold_cache = TieredPrefixCache::new(true, 64 * 1024 * 1024, 64 * 1024 * 1024, tmp_dir.clone(), 0xCAFE_BABE_1234_5678);
        assert_eq!(cold_cache.best_l3_match_len(&query), 256);
        let loaded = cold_cache.load_best_l3(&query).expect("L3 reload expected");
        assert_eq!(loaded.tokens, snap.tokens);
        assert_eq!(loaded.full_k, snap.full_k);
        assert_eq!(loaded.swa_v, snap.swa_v);
        assert_eq!(loaded.conv_state, snap.conv_state);

        // Cold restart with DIFFERENT model fingerprint -> strictly rejects!
        let wrong_fp_cache = TieredPrefixCache::new(true, 64 * 1024 * 1024, 64 * 1024 * 1024, tmp_dir.clone(), 0xDEAD_BEEF_0000_0001);
        assert_eq!(wrong_fp_cache.best_l3_match_len(&query), 0);

        // Purge & zeroize must clear L2 AND delete all .gkv files on disk!
        cold_cache.purge_and_zeroize();
        assert_eq!(cold_cache.l2_entries.len(), 0);
        assert_eq!(cold_cache.l3_entries.len(), 0);
        let remaining_gkv = fs::read_dir(&tmp_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("gkv"))
            .count();
        assert_eq!(remaining_gkv, 0);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_tiered_prefix_cache_q8_gkv2_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "gallop_cache_q8_unit_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);

        // kv_dim = 256 -> num_kv_heads = 2 (head_dim=128)
        let kv_dim = 256usize;
        let num_heads = kv_dim / 128;
        let seq_len = 128usize;
        let n_full = 2usize;
        let snap = Arc::new(FullPrefixSnapshot {
            tokens: (0..seq_len as u32).map(|i| i + 50).collect(),
            n_full_layers: n_full,
            n_swa_layers: 2,
            swa_valid_frames: seq_len,
            kv_dim,
            full_kv_q8: true,
            full_k: Vec::new(),
            full_v: Vec::new(),
            full_k_q8: (0..(n_full * seq_len * kv_dim)).map(|i| ((i % 127) as i8) - 60).collect(),
            full_v_q8: (0..(n_full * seq_len * kv_dim)).map(|i| ((i % 99) as i8) - 45).collect(),
            full_k_scales: vec![0x3c00; n_full * seq_len * num_heads],
            full_v_scales: vec![0x3800; n_full * seq_len * num_heads],
            swa_k: vec![0x3c00; 2 * seq_len * kv_dim],
            swa_v: vec![0x4000; 2 * seq_len * kv_dim],
            conv_state: vec![0.5f32; 64],
            dspark_kv: None,
        });

        let fp_q8 = compute_model_fingerprint_with_precision(
            &tmp_dir,
            20_000,
            gallop_protocol::KvPrecision::Q8_0,
        );
        let fp_fp16 = compute_model_fingerprint_with_precision(
            &tmp_dir,
            20_000,
            gallop_protocol::KvPrecision::Fp16,
        );
        assert_ne!(fp_q8, fp_fp16, "FP16 and Q8_0 cache fingerprints must not collide");

        let mut cache = TieredPrefixCache::new(true, 64 * 1024 * 1024, 64 * 1024 * 1024, tmp_dir.clone(), fp_q8);
        cache.persist_l3_sync(&snap).expect("Q8_0 GKV2 L3 save expected");

        let mut cold_cache = TieredPrefixCache::new(true, 64 * 1024 * 1024, 64 * 1024 * 1024, tmp_dir.clone(), fp_q8);
        let mut query = snap.tokens.clone();
        query.push(777);
        let loaded = cold_cache.load_best_l3(&query).expect("Q8_0 GKV2 L3 reload expected");
        assert!(loaded.full_kv_q8);
        assert!(loaded.full_k.is_empty());
        assert_eq!(loaded.full_k_q8, snap.full_k_q8);
        assert_eq!(loaded.full_v_q8, snap.full_v_q8);
        assert_eq!(loaded.full_k_scales, snap.full_k_scales);
        assert_eq!(loaded.full_v_scales, snap.full_v_scales);
        assert_eq!(loaded.swa_k, snap.swa_k);
        assert_eq!(loaded.conv_state, snap.conv_state);

        // FP16 cache must ignore Q8_0 .gkv files
        let fp16_cache = TieredPrefixCache::new(true, 64 * 1024 * 1024, 64 * 1024 * 1024, tmp_dir.clone(), fp_fp16);
        assert_eq!(fp16_cache.best_l3_match_len(&query), 0);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
