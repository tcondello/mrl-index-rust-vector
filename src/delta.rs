//! Append-only MRL delta buffer: WAL-backed flat [`PaxBlock64`] ring.
//!
//! Newly inserted full-dim vectors are quantized immediately with the index's
//! EDEN prefix fit (no k-means) into flat Pax blocks. Each append is framed in
//! `delta.wal` with CRC32 so reopen can replay uncommitted records. By default
//! (`wal_sync_all == false`), WAL frames are flushed to the OS page cache for
//! sub-millisecond ingest; enable `EngineConfig::wal_sync_all = true` or call
//! [`DeltaBuffer::sync_wal`] / `LiveIvfIndex::sync_delta()` for power-loss
//! durability. Deletes flip [`PaxBlock64`] tombstone bits. Compaction
//! (`compact_delta`) is handled by the caller ([`crate::live_ivf::LiveIvfIndex`]
//! or [`crate::engine::IndexEngine`]).

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use parking_lot::Mutex;

use crate::block::{PaxBlock64, VECTORS_PER_BLOCK};
use crate::eden::EdenFit;
use crate::quantize::encode_block_with_fit;

const WAL_MAGIC: u32 = u32::from_le_bytes(*b"DLT1");
const WAL_VERSION: u32 = 1;
/// `magic u32 | version u32 | dims u32 | reserved u32`
const WAL_HEADER_BYTES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeltaLoc {
    /// Index into `slot_ids` / `embeddings` (`block * 64 + slot`).
    Sealed(usize),
    /// Index into `open_ids` / `open_emb`.
    Open(usize),
}

fn sync_parent_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum DeltaError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("delta: {0}")]
    Msg(String),
}

/// In-memory + WAL-backed flat delta segment.
#[derive(Debug)]
pub struct DeltaBuffer {
    dir: PathBuf,
    dims: usize,
    eden: Option<EdenFit>,
    /// Sealed full Pax blocks.
    blocks: Vec<PaxBlock64>,
    /// Corpus / row ids for every live-or-tombstoned delta slot (block-major).
    slot_ids: Vec<u64>,
    /// Per-slot timestamps (block-major, aligned with `slot_ids`).
    slot_ts: Vec<u32>,
    /// Per-slot source masks (block-major, aligned with `slot_ids`).
    slot_src: Vec<u32>,
    /// Full-dim embeddings for every delta slot (block-major, `dims` each); zeros if tombstoned.
    embeddings: Vec<f32>,
    /// Open (partial) block being filled (flat `open_ids.len() * dims`).
    open_emb: Vec<f32>,
    open_ids: Vec<u64>,
    open_ts: Vec<u32>,
    open_src: Vec<u32>,
    /// Tombstones targeting IDs outside this delta (e.g. main IVF slab), persisted in WAL
    /// until the next compaction/save_main + `clear_atomic`.
    external_tombstones: Vec<u64>,
    /// O(1) lookup from live corpus ID -> sealed or open slot index.
    id_index: HashMap<u64, DeltaLoc>,
    /// Lazily cached encoded open `PaxBlock64` (invalidated on append/tombstone/seal/clear).
    open_block_cache: Mutex<Option<PaxBlock64>>,
    wal: File,
    wal_sync_all: bool,
    len: usize,
}

impl DeltaBuffer {
    pub fn create(
        dir: impl AsRef<Path>,
        dims: usize,
        eden: Option<EdenFit>,
    ) -> Result<Self, DeltaError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let wal_path = dir.join("delta.wal");
        let mut wal = File::create(&wal_path)?;
        write_wal_header(&mut wal, dims)?;
        wal.sync_all()?;
        sync_parent_dir(&dir)?;
        Ok(Self {
            dir,
            dims,
            eden,
            blocks: Vec::new(),
            slot_ids: Vec::new(),
            slot_ts: Vec::new(),
            slot_src: Vec::new(),
            embeddings: Vec::new(),
            open_emb: Vec::new(),
            open_ids: Vec::new(),
            open_ts: Vec::new(),
            open_src: Vec::new(),
            external_tombstones: Vec::new(),
            id_index: HashMap::new(),
            open_block_cache: Mutex::new(None),
            wal,
            wal_sync_all: false,
            len: 0,
        })
    }

    /// Open existing WAL (replay) or create empty.
    ///
    /// Rejects a truncated `delta.wal` header (`< 16` bytes) instead of silently truncating it,
    /// and skips rewriting `delta.wal` on clean replays where no torn tail or superseded records
    /// were pruned.
    pub fn open_or_create(
        dir: impl AsRef<Path>,
        dims: usize,
        eden: Option<EdenFit>,
    ) -> Result<Self, DeltaError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let wal_path = dir.join("delta.wal");
        if !wal_path.exists() {
            return Self::create(dir, dims, eden);
        }
        let mut raw = Vec::new();
        File::open(&wal_path)?.read_to_end(&mut raw)?;
        if raw.len() < WAL_HEADER_BYTES {
            return Err(DeltaError::Msg(format!(
                "truncated delta.wal header: {} bytes < expected {WAL_HEADER_BYTES}",
                raw.len()
            )));
        }
        let magic = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        if magic != WAL_MAGIC {
            return Err(DeltaError::Msg(format!("bad delta.wal magic {magic:#x}")));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if version != WAL_VERSION {
            return Err(DeltaError::Msg(format!(
                "unsupported delta.wal version {version}"
            )));
        }
        let file_dims = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if file_dims != dims {
            return Err(DeltaError::Msg(format!(
                "delta.wal dims {file_dims} != expected {dims}"
            )));
        }

        // Open `delta.wal` for append directly; only rewrite via `delta.wal.tmp` + `rename`
        // if replay dropped a torn tail, pruned tombstoned delta rows, or superseded a tombstone.
        let wal = OpenOptions::new().append(true).open(&wal_path)?;
        let mut buf = Self {
            dir: dir.clone(),
            dims,
            eden,
            blocks: Vec::new(),
            slot_ids: Vec::new(),
            slot_ts: Vec::new(),
            slot_src: Vec::new(),
            embeddings: Vec::new(),
            open_emb: Vec::new(),
            open_ids: Vec::new(),
            open_ts: Vec::new(),
            open_src: Vec::new(),
            external_tombstones: Vec::new(),
            id_index: HashMap::new(),
            open_block_cache: Mutex::new(None),
            wal,
            wal_sync_all: false,
            len: 0,
        };
        let mut needs_rewrite = false;
        let mut off = WAL_HEADER_BYTES;
        while off + 4 <= raw.len() {
            let rec_len = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if rec_len == 0 || off + rec_len > raw.len() {
                needs_rewrite = true;
                break;
            }
            let rec = &raw[off..off + rec_len];
            off += rec_len;
            if rec.len() < 4 {
                needs_rewrite = true;
                break;
            }
            let crc = u32::from_le_bytes(rec[0..4].try_into().unwrap());
            let body = &rec[4..];
            if crc32fast::hash(body) != crc || body.is_empty() {
                needs_rewrite = true;
                break;
            }
            match body[0] {
                1 => {
                    let need = 1 + 8 + 4 + 4 + dims * 4;
                    if body.len() < need {
                        needs_rewrite = true;
                        break;
                    }
                    let id = u64::from_le_bytes(body[1..9].try_into().unwrap());
                    let ts = u32::from_le_bytes(body[9..13].try_into().unwrap());
                    let src = u32::from_le_bytes(body[13..17].try_into().unwrap());
                    let mut emb = vec![0.0f32; dims];
                    for i in 0..dims {
                        let o = 17 + i * 4;
                        emb[i] = f32::from_le_bytes(body[o..o + 4].try_into().unwrap());
                    }
                    // If an earlier Tombstone(id) landed in external_tombstones, a later Append(id)
                    // supersedes it so subsequent reopens do not silently delete the re-appended row.
                    let before_ext = buf.external_tombstones.len();
                    buf.external_tombstones.retain(|&x| x != id);
                    if buf.external_tombstones.len() != before_ext {
                        needs_rewrite = true;
                    }
                    buf.append_in_memory(id, &emb, ts, src);
                }
                2 => {
                    if body.len() < 1 + 8 {
                        needs_rewrite = true;
                        break;
                    }
                    let id = u64::from_le_bytes(body[1..9].try_into().unwrap());
                    if buf.tombstone_in_memory(id) {
                        needs_rewrite = true;
                    } else {
                        buf.external_tombstones.push(id);
                    }
                }
                _ => {
                    needs_rewrite = true;
                    break;
                }
            }
        }
        if off < raw.len() {
            needs_rewrite = true;
        }
        if needs_rewrite {
            buf.rewrite_wal_atomic()?;
        }
        Ok(buf)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Enable or disable per-frame `sync_all()` on WAL appends and tombstones.
    pub fn set_wal_sync_all(&mut self, enabled: bool) {
        self.wal_sync_all = enabled;
    }

    /// Whether per-frame WAL `sync_all()` is enabled.
    pub fn wal_sync_all(&self) -> bool {
        self.wal_sync_all
    }

    /// Synchronize WAL data blocks to stable storage (`sync_data`).
    pub fn sync_wal(&self) -> Result<(), DeltaError> {
        self.wal.sync_data()?;
        Ok(())
    }

    /// Sealed blocks only (query also merges an ephemeral open block via [`Self::encode_open_block_opt`]).
    pub fn sealed_blocks(&self) -> &[PaxBlock64] {
        &self.blocks
    }

    /// Return the cached encoded partial open block if non-empty, encoding once lazily on
    /// first query after mutation (invalidated on append/tombstone/seal/clear).
    pub fn encode_open_block_opt(&self) -> Option<PaxBlock64> {
        if self.open_ids.is_empty() {
            return None;
        }
        let mut cache = self.open_block_cache.lock();
        if let Some(blk) = *cache {
            return Some(blk);
        }
        let blk = self.encode_open_block();
        *cache = Some(blk);
        Some(blk)
    }

    /// Corpus IDs in the open partial block (slot `0..open_ids.len()`).
    pub fn open_ids(&self) -> &[u64] {
        &self.open_ids
    }

    /// External tombstones replayed from WAL (IDs not present in delta, e.g. main IVF slab).
    pub fn external_tombstones(&self) -> &[u64] {
        &self.external_tombstones
    }

    /// All Pax blocks visible to scan (sealed + optional open partial).
    pub fn query_blocks(&self) -> Vec<PaxBlock64> {
        let mut out = self.blocks.clone();
        if !self.open_ids.is_empty() {
            out.push(self.encode_open_block());
        }
        out
    }

    /// Block-major corpus ids aligned with [`Self::query_blocks`] (`u64::MAX` = tombstone).
    pub fn query_id_map(&self) -> Vec<u64> {
        let mut out = self.slot_ids.clone();
        if !self.open_ids.is_empty() {
            for i in 0..VECTORS_PER_BLOCK {
                if i < self.open_ids.len() {
                    out.push(self.open_ids[i]);
                } else {
                    out.push(u64::MAX);
                }
            }
        }
        out
    }

    /// Whether `id` is currently live in this delta buffer (`O(1)`).
    #[inline]
    pub fn contains_live_id(&self, id: u64) -> bool {
        self.id_index.contains_key(&id)
    }

    /// Look up the full-dim rotated embedding for a live delta ID in `O(1)` (for exact scoring).
    pub fn embedding_for_id(&self, id: u64) -> Option<&[f32]> {
        match self.id_index.get(&id).copied()? {
            DeltaLoc::Open(pos) => Some(&self.open_emb[pos * self.dims..(pos + 1) * self.dims]),
            DeltaLoc::Sealed(pos) => Some(&self.embeddings[pos * self.dims..(pos + 1) * self.dims]),
        }
    }

    /// Look up the `(timestamp, source_mask)` metadata for a live delta ID in `O(1)`.
    pub fn meta_for_id(&self, id: u64) -> Option<(u32, u32)> {
        match self.id_index.get(&id).copied()? {
            DeltaLoc::Open(pos) => Some((self.open_ts[pos], self.open_src[pos])),
            DeltaLoc::Sealed(pos) => Some((self.slot_ts[pos], self.slot_src[pos])),
        }
    }

    /// Block-major slot → corpus id (`u64::MAX` = tombstone).
    pub fn slot_ids(&self) -> &[u64] {
        &self.slot_ids
    }

    /// Live embeddings as flat `len_slots × dims` (includes tombstoned zeros).
    pub fn embeddings(&self) -> &[f32] {
        &self.embeddings
    }

    /// Append a full-dim vector; durable via WAL before becoming queryable.
    pub fn append(
        &mut self,
        id: u64,
        emb: &[f32],
        timestamp: u32,
        source: u32,
    ) -> Result<(), DeltaError> {
        if emb.len() != self.dims {
            return Err(DeltaError::Msg(format!(
                "emb len {} != dims {}",
                emb.len(),
                self.dims
            )));
        }
        self.write_wal_append(id, emb, timestamp, source)?;
        self.append_in_memory(id, emb, timestamp, source);
        Ok(())
    }

    /// Tombstone by corpus id across sealed + open slots.
    ///
    /// If `id` is not present in this delta, the tombstone is still recorded in the WAL and
    /// tracked in [`Self::external_tombstones`] so callers (e.g. `LiveIvfIndex`) can replay
    /// main-slab deletes on reopen.
    pub fn tombstone(&mut self, id: u64) -> Result<bool, DeltaError> {
        self.write_wal_tombstone(id)?;
        let found = self.tombstone_in_memory(id);
        if !found {
            self.external_tombstones.push(id);
        }
        Ok(found)
    }

    /// Clear all in-memory state and atomically replace WAL with an empty header
    /// (after successful compaction).
    pub fn clear_atomic(&mut self) -> Result<(), DeltaError> {
        self.blocks.clear();
        self.slot_ids.clear();
        self.slot_ts.clear();
        self.slot_src.clear();
        self.embeddings.clear();
        self.open_emb.clear();
        self.open_ids.clear();
        self.open_ts.clear();
        self.open_src.clear();
        self.external_tombstones.clear();
        self.id_index.clear();
        *self.open_block_cache.get_mut() = None;
        self.len = 0;
        self.rewrite_wal_atomic()?;
        Ok(())
    }

    /// Remove any live delta rows whose IDs are already present in the persisted main IVF slab
    /// (e.g. crash recovery between `save_main()` and `clear_atomic()`), and atomically rewrite
    /// `delta.wal` if any duplicate rows were dropped.
    pub fn remove_already_compacted(
        &mut self,
        main_ids: &HashSet<u64>,
    ) -> Result<usize, DeltaError> {
        if main_ids.is_empty() || self.is_empty() {
            return Ok(0);
        }
        let to_drop: Vec<u64> = self
            .slot_ids
            .iter()
            .copied()
            .filter(|&id| id != u64::MAX && main_ids.contains(&id))
            .chain(
                self.open_ids
                    .iter()
                    .copied()
                    .filter(|id| main_ids.contains(id)),
            )
            .collect();
        if to_drop.is_empty() {
            return Ok(0);
        }
        let mut dropped = 0usize;
        for id in to_drop {
            if self.tombstone_in_memory(id) {
                dropped += 1;
            }
        }
        if dropped > 0 {
            self.rewrite_wal_atomic()?;
        }
        Ok(dropped)
    }

    /// Remove compacted row IDs and already-persisted external tombstones from the delta
    /// buffer while preserving any newer foreground inserts or tombstones that arrived
    /// concurrently during shadow compaction.
    pub fn remove_compacted_and_tombstones(
        &mut self,
        compacted_ids: &HashSet<u64>,
        persisted_ext_tombstones: &HashSet<u64>,
    ) -> Result<usize, DeltaError> {
        let mut dropped = 0usize;
        if !compacted_ids.is_empty() && !self.is_empty() {
            let to_drop: Vec<u64> = self
                .slot_ids
                .iter()
                .copied()
                .filter(|&id| id != u64::MAX && compacted_ids.contains(&id))
                .chain(
                    self.open_ids
                        .iter()
                        .copied()
                        .filter(|id| compacted_ids.contains(id)),
                )
                .collect();
            for id in to_drop {
                if self.tombstone_in_memory(id) {
                    dropped += 1;
                }
            }
        }
        let prev_ext = self.external_tombstones.len();
        if !persisted_ext_tombstones.is_empty() {
            self.external_tombstones
                .retain(|id| !persisted_ext_tombstones.contains(id));
        }
        let ext_changed = self.external_tombstones.len() != prev_ext;
        if dropped > 0 || ext_changed {
            if self.is_empty() && self.external_tombstones.is_empty() {
                self.clear_atomic()?;
            } else {
                self.rewrite_wal_atomic()?;
            }
        }
        Ok(dropped)
    }

    fn rewrite_wal_atomic(&mut self) -> Result<(), DeltaError> {
        let tmp_path = self.dir.join("delta.wal.tmp");
        let wal_path = self.dir.join("delta.wal");
        {
            let mut tmp = File::create(&tmp_path)?;
            write_wal_header(&mut tmp, self.dims)?;
            let (ids, embs, ts_vec, src_vec) = self.live_rows_with_meta();
            for (i, &id) in ids.iter().enumerate() {
                let emb = &embs[i * self.dims..(i + 1) * self.dims];
                write_wal_append_to(&mut tmp, id, emb, ts_vec[i], src_vec[i])?;
            }
            for &id in &self.external_tombstones {
                write_wal_tombstone_to(&mut tmp, id)?;
            }
            tmp.sync_all()?;
        }
        std::fs::rename(&tmp_path, &wal_path)?;
        sync_parent_dir(&self.dir)?;
        self.wal = OpenOptions::new().append(true).open(&wal_path)?;
        Ok(())
    }

    /// Collect live (id, embedding) pairs for compaction.
    pub fn live_rows(&self) -> (Vec<u64>, Vec<f32>) {
        let (ids, embs, _, _) = self.live_rows_with_meta();
        (ids, embs)
    }

    /// Collect live `(ids, flat_embeddings, timestamps, sources)` for compaction and WAL replay.
    pub fn live_rows_with_meta(&self) -> (Vec<u64>, Vec<f32>, Vec<u32>, Vec<u32>) {
        let mut ids = Vec::with_capacity(self.len);
        let mut embs = Vec::with_capacity(self.len * self.dims);
        let mut ts = Vec::with_capacity(self.len);
        let mut src = Vec::with_capacity(self.len);
        for i in 0..self.slot_ids.len() {
            let id = self.slot_ids[i];
            if id == u64::MAX {
                continue;
            }
            ids.push(id);
            embs.extend_from_slice(&self.embeddings[i * self.dims..(i + 1) * self.dims]);
            ts.push(self.slot_ts[i]);
            src.push(self.slot_src[i]);
        }
        for (j, &id) in self.open_ids.iter().enumerate() {
            ids.push(id);
            embs.extend_from_slice(&self.open_emb[j * self.dims..(j + 1) * self.dims]);
            ts.push(self.open_ts[j]);
            src.push(self.open_src[j]);
        }
        (ids, embs, ts, src)
    }

    fn append_in_memory(&mut self, id: u64, emb: &[f32], timestamp: u32, source: u32) {
        let open_pos = self.open_ids.len();
        self.open_emb.extend_from_slice(emb);
        self.open_ids.push(id);
        self.open_ts.push(timestamp);
        self.open_src.push(source);
        self.id_index.insert(id, DeltaLoc::Open(open_pos));
        *self.open_block_cache.get_mut() = None;
        self.len += 1;
        if self.open_ids.len() == VECTORS_PER_BLOCK {
            self.seal_open_block();
        }
    }

    fn seal_open_block(&mut self) {
        if self.open_ids.is_empty() {
            return;
        }
        let block = self
            .open_block_cache
            .get_mut()
            .take()
            .unwrap_or_else(|| self.encode_open_block());
        let n = self.open_ids.len();
        let base_slot = self.slot_ids.len();
        for i in 0..VECTORS_PER_BLOCK {
            if i < n {
                let id = self.open_ids[i];
                self.slot_ids.push(id);
                self.slot_ts.push(self.open_ts[i]);
                self.slot_src.push(self.open_src[i]);
                self.embeddings
                    .extend_from_slice(&self.open_emb[i * self.dims..(i + 1) * self.dims]);
                self.id_index.insert(id, DeltaLoc::Sealed(base_slot + i));
            } else {
                self.slot_ids.push(u64::MAX);
                self.slot_ts.push(0);
                self.slot_src.push(0);
                self.embeddings.extend(std::iter::repeat_n(0.0, self.dims));
            }
        }
        self.blocks.push(block);
        self.open_emb.clear();
        self.open_ids.clear();
        self.open_ts.clear();
        self.open_src.clear();
    }

    fn encode_open_block(&self) -> PaxBlock64 {
        let mut refs: Vec<&[f32]> = Vec::with_capacity(self.open_ids.len());
        for i in 0..self.open_ids.len() {
            refs.push(&self.open_emb[i * self.dims..(i + 1) * self.dims]);
        }
        encode_block_with_fit(
            &refs,
            &self.open_ts,
            &self.open_src,
            self.dims,
            self.eden.as_ref(),
        )
    }

    fn tombstone_in_memory(&mut self, id: u64) -> bool {
        let Some(loc) = self.id_index.remove(&id) else {
            return false;
        };
        match loc {
            DeltaLoc::Sealed(i) => {
                self.slot_ids[i] = u64::MAX;
                let block_i = i / VECTORS_PER_BLOCK;
                let slot_i = i % VECTORS_PER_BLOCK;
                if let Some(block) = self.blocks.get_mut(block_i) {
                    block.set_tombstone(slot_i);
                }
                for x in &mut self.embeddings[i * self.dims..(i + 1) * self.dims] {
                    *x = 0.0;
                }
                self.len = self.len.saturating_sub(1);
                true
            }
            DeltaLoc::Open(pos) => {
                // Swap-remove in O(1) (open block slot ordering is internal to the partial block).
                let last = self.open_ids.len() - 1;
                if pos != last {
                    let moved_id = self.open_ids[last];
                    self.open_ids[pos] = moved_id;
                    self.open_ts[pos] = self.open_ts[last];
                    self.open_src[pos] = self.open_src[last];
                    let d = self.dims;
                    let src_start = last * d;
                    let dst_start = pos * d;
                    self.open_emb
                        .copy_within(src_start..src_start + d, dst_start);
                    self.id_index.insert(moved_id, DeltaLoc::Open(pos));
                }
                self.open_ids.pop();
                self.open_ts.pop();
                self.open_src.pop();
                self.open_emb.truncate(self.open_ids.len() * self.dims);
                *self.open_block_cache.get_mut() = None;
                self.len = self.len.saturating_sub(1);
                true
            }
        }
    }

    fn write_wal_append(
        &mut self,
        id: u64,
        emb: &[f32],
        timestamp: u32,
        source: u32,
    ) -> Result<(), DeltaError> {
        write_wal_append_to(&mut self.wal, id, emb, timestamp, source)?;
        self.wal.flush()?;
        if self.wal_sync_all {
            self.wal.sync_all()?;
        }
        Ok(())
    }

    fn write_wal_tombstone(&mut self, id: u64) -> Result<(), DeltaError> {
        write_wal_tombstone_to(&mut self.wal, id)?;
        self.wal.flush()?;
        if self.wal_sync_all {
            self.wal.sync_all()?;
        }
        Ok(())
    }
}

fn write_wal_append_to(
    wal: &mut File,
    id: u64,
    emb: &[f32],
    timestamp: u32,
    source: u32,
) -> Result<(), DeltaError> {
    let body_len = 1 + 8 + 4 + 4 + emb.len() * 4;
    let mut frame = Vec::with_capacity(8 + body_len);
    frame.extend_from_slice(&((4 + body_len) as u32).to_le_bytes());
    frame.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
    frame.push(1u8); // kind=append
    frame.extend_from_slice(&id.to_le_bytes());
    frame.extend_from_slice(&timestamp.to_le_bytes());
    frame.extend_from_slice(&source.to_le_bytes());
    #[cfg(target_endian = "little")]
    frame.extend_from_slice(bytemuck::cast_slice(emb));
    #[cfg(not(target_endian = "little"))]
    for &x in emb {
        frame.extend_from_slice(&x.to_le_bytes());
    }
    let crc = crc32fast::hash(&frame[8..]);
    frame[4..8].copy_from_slice(&crc.to_le_bytes());
    wal.write_all(&frame)?;
    Ok(())
}

fn write_wal_tombstone_to(wal: &mut File, id: u64) -> Result<(), DeltaError> {
    let mut frame = [0u8; 8 + 1 + 8];
    frame[0..4].copy_from_slice(&((4 + 9) as u32).to_le_bytes());
    frame[8] = 2u8;
    frame[9..17].copy_from_slice(&id.to_le_bytes());
    let crc = crc32fast::hash(&frame[8..]);
    frame[4..8].copy_from_slice(&crc.to_le_bytes());
    wal.write_all(&frame)?;
    Ok(())
}

fn write_wal_header(wal: &mut File, dims: usize) -> Result<(), DeltaError> {
    wal.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; WAL_HEADER_BYTES];
    header[0..4].copy_from_slice(&WAL_MAGIC.to_le_bytes());
    header[4..8].copy_from_slice(&WAL_VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&(dims as u32).to_le_bytes());
    wal.write_all(&header)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eden::EdenFit;
    use tempfile::tempdir;

    #[test]
    fn append_visible_and_wal_replay() {
        let dir = tempdir().unwrap();
        let eden = EdenFit::default_prefix(1);
        let mut d = DeltaBuffer::create(dir.path(), 768, Some(eden.clone())).unwrap();
        let mut emb = vec![0.0f32; 768];
        emb[0] = 1.0;
        d.append(42, &emb, 1, 1).unwrap();
        assert_eq!(d.len(), 1);
        assert!(!d.query_blocks().is_empty());

        // Crash-recovery: reopen from WAL
        drop(d);
        let d2 = DeltaBuffer::open_or_create(dir.path(), 768, Some(eden)).unwrap();
        assert_eq!(d2.len(), 1);
        let (ids, _, ts, src) = d2.live_rows_with_meta();
        assert_eq!(ids, vec![42]);
        assert_eq!(ts, vec![1]);
        assert_eq!(src, vec![1]);
    }

    #[test]
    fn tombstone_hides_vector() {
        let dir = tempdir().unwrap();
        let eden = EdenFit::default_prefix(1);
        let mut d = DeltaBuffer::create(dir.path(), 768, Some(eden)).unwrap();
        let mut emb = vec![0.0f32; 768];
        emb[1] = 1.0;
        d.append(7, &emb, 0, 0).unwrap();
        assert!(d.tombstone(7).unwrap());
        assert_eq!(d.len(), 0);
        assert!(d.live_rows().0.is_empty());
    }

    #[test]
    fn open_or_create_atomic_wal_rewrite_and_reappend_supersedes_tombstone() {
        let dir = tempdir().unwrap();
        let eden = EdenFit::default_prefix(1);
        let mut d = DeltaBuffer::create(dir.path(), 64, Some(eden.clone())).unwrap();
        let mut emb = vec![0.0f32; 64];
        emb[0] = 1.0;

        // Tombstone external ID 99, then re-append ID 99 and also record external tombstone 50.
        assert!(!d.tombstone(99).unwrap());
        assert!(!d.tombstone(50).unwrap());
        d.append(99, &emb, 123, 2).unwrap();
        drop(d);

        let d2 = DeltaBuffer::open_or_create(dir.path(), 64, Some(eden.clone())).unwrap();
        assert!(!dir.path().join("delta.wal.tmp").exists());
        assert_eq!(d2.len(), 1);
        assert_eq!(d2.live_rows().0, vec![99]);
        assert_eq!(d2.external_tombstones(), &[50]);

        // Second reopen must still retain ID 99 and external tombstone 50.
        drop(d2);
        let d3 = DeltaBuffer::open_or_create(dir.path(), 64, Some(eden)).unwrap();
        assert_eq!(d3.len(), 1);
        assert_eq!(d3.live_rows().0, vec![99]);
        assert_eq!(d3.external_tombstones(), &[50]);
    }

    #[test]
    fn rejects_truncated_wal_header_instead_of_truncating() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("delta.wal"), b"DLT1\x01\x00").unwrap();
        let err = DeltaBuffer::open_or_create(dir.path(), 64, None)
            .expect_err("truncated WAL header must return Err");
        assert!(err.to_string().contains("truncated delta.wal header"));
        // File must not have been overwritten.
        assert_eq!(
            std::fs::read(dir.path().join("delta.wal")).unwrap().len(),
            6
        );
    }

    #[test]
    fn clean_reopen_skips_wal_rewrite_and_cached_open_block_matches_live() {
        let dir = tempdir().unwrap();
        let eden = EdenFit::default_prefix(1);
        let mut d = DeltaBuffer::create(dir.path(), 192, Some(eden.clone())).unwrap();
        for i in 0..70u64 {
            let mut emb = vec![0.0f32; 192];
            emb[(i as usize) % 192] = 1.0;
            d.append(i, &emb, i as u32, 1).unwrap();
        }
        // Cached open block matches across repeated calls and updates on tombstone.
        let b1 = d.encode_open_block_opt().unwrap();
        let b2 = d.encode_open_block_opt().unwrap();
        assert_eq!(b1.header.crc32c, b2.header.crc32c);
        assert_eq!(d.embedding_for_id(0).unwrap()[0], 1.0);
        assert_eq!(d.embedding_for_id(69).unwrap()[69], 1.0);
        assert_eq!(d.meta_for_id(69), Some((69, 1)));

        // Clean reopen without tombstones/torn tails skips atomic rewrite (inode unchanged).
        #[cfg(unix)]
        let ino_before = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(dir.path().join("delta.wal"))
                .unwrap()
                .ino()
        };
        drop(d);
        let mut d2 = DeltaBuffer::open_or_create(dir.path(), 192, Some(eden)).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ino_after = std::fs::metadata(dir.path().join("delta.wal"))
                .unwrap()
                .ino();
            assert_eq!(
                ino_before, ino_after,
                "clean reopen must not rewrite delta.wal"
            );
        }
        assert_eq!(d2.len(), 70);
        assert!(d2.tombstone(69).unwrap());
        assert!(d2.embedding_for_id(69).is_none());
        let b3 = d2.encode_open_block_opt().unwrap();
        assert_ne!(b1.header.crc32c, b3.header.crc32c);
    }
}
