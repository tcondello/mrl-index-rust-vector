//! Append-only MRL delta buffer: WAL-backed flat [`PaxBlock64`] ring.
//!
//! Newly inserted full-dim vectors are quantized immediately with the index's
//! EDEN prefix fit (no k-means) into flat Pax blocks. Each append is framed in
//! `delta.wal` with CRC32 so reopen can replay uncommitted records. Deletes
//! flip [`PaxBlock64`] tombstone bits. Compaction (`compact_delta`) is handled
//! by the caller ([`crate::live_ivf::LiveIvfIndex`] or [`crate::engine::IndexEngine`]).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::block::{PaxBlock64, VECTORS_PER_BLOCK};
use crate::eden::EdenFit;
use crate::quantize::encode_block_with_fit;

const WAL_MAGIC: u32 = u32::from_le_bytes(*b"DLT1");
const WAL_VERSION: u32 = 1;
/// `magic u32 | version u32 | dims u32 | reserved u32`
const WAL_HEADER_BYTES: usize = 16;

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
    /// Full-dim embeddings for every delta slot (block-major, `dims` each); zeros if tombstoned.
    embeddings: Vec<f32>,
    /// Open (partial) block being filled.
    open_emb: Vec<Vec<f32>>,
    open_ids: Vec<u64>,
    open_ts: Vec<u32>,
    open_src: Vec<u32>,
    wal: File,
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
        Ok(Self {
            dir,
            dims,
            eden,
            blocks: Vec::new(),
            slot_ids: Vec::new(),
            embeddings: Vec::new(),
            open_emb: Vec::new(),
            open_ids: Vec::new(),
            open_ts: Vec::new(),
            open_src: Vec::new(),
            wal,
            len: 0,
        })
    }

    /// Open existing WAL (replay) or create empty.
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
            return Self::create(dir, dims, eden);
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

        // Replay into memory without writing WAL, then rewrite a clean WAL.
        let mut buf = Self {
            dir: dir.clone(),
            dims,
            eden: eden.clone(),
            blocks: Vec::new(),
            slot_ids: Vec::new(),
            embeddings: Vec::new(),
            open_emb: Vec::new(),
            open_ids: Vec::new(),
            open_ts: Vec::new(),
            open_src: Vec::new(),
            wal: File::create(dir.join("delta.wal.replay"))?,
            len: 0,
        };
        write_wal_header(&mut buf.wal, dims)?;
        let mut off = WAL_HEADER_BYTES;
        while off + 4 <= raw.len() {
            let rec_len = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if rec_len == 0 || off + rec_len > raw.len() {
                break;
            }
            let rec = &raw[off..off + rec_len];
            off += rec_len;
            if rec.len() < 4 {
                break;
            }
            let crc = u32::from_le_bytes(rec[0..4].try_into().unwrap());
            let body = &rec[4..];
            if crc32fast::hash(body) != crc || body.is_empty() {
                break;
            }
            match body[0] {
                1 => {
                    let need = 1 + 8 + 4 + 4 + dims * 4;
                    if body.len() < need {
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
                    buf.append_in_memory(id, &emb, ts, src);
                }
                2 => {
                    if body.len() < 1 + 8 {
                        break;
                    }
                    let id = u64::from_le_bytes(body[1..9].try_into().unwrap());
                    let _ = buf.tombstone_in_memory(id);
                }
                _ => break,
            }
        }
        // Rewrite durable WAL from live rows.
        let mut fresh = Self::create(&dir, dims, eden)?;
        let (ids, embs) = buf.live_rows();
        for (i, &id) in ids.iter().enumerate() {
            let emb = &embs[i * dims..(i + 1) * dims];
            fresh.append(id, emb, 0, 0)?;
        }
        let _ = std::fs::remove_file(dir.join("delta.wal.replay"));
        Ok(fresh)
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

    /// Sealed blocks only (query also merges an ephemeral open block via [`Self::query_blocks`]).
    pub fn sealed_blocks(&self) -> &[PaxBlock64] {
        &self.blocks
    }

    /// All Pax blocks visible to scan (sealed + optional open partial).
    pub fn query_blocks(&self) -> Vec<PaxBlock64> {
        let mut out = self.blocks.clone();
        if !self.open_emb.is_empty() {
            out.push(self.encode_open_block());
        }
        out
    }

    /// Block-major corpus ids aligned with [`Self::query_blocks`] (`u64::MAX` = tombstone).
    pub fn query_id_map(&self) -> Vec<u64> {
        let mut out = self.slot_ids.clone();
        if !self.open_emb.is_empty() {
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
    pub fn tombstone(&mut self, id: u64) -> Result<bool, DeltaError> {
        self.write_wal_tombstone(id)?;
        Ok(self.tombstone_in_memory(id))
    }

    /// Clear all in-memory state and truncate WAL (after successful compaction).
    pub fn clear_atomic(&mut self) -> Result<(), DeltaError> {
        self.blocks.clear();
        self.slot_ids.clear();
        self.embeddings.clear();
        self.open_emb.clear();
        self.open_ids.clear();
        self.open_ts.clear();
        self.open_src.clear();
        self.len = 0;
        self.wal = File::create(self.dir.join("delta.wal"))?;
        write_wal_header(&mut self.wal, self.dims)?;
        self.wal.sync_all()?;
        Ok(())
    }

    /// Collect live (id, embedding) pairs for compaction.
    pub fn live_rows(&self) -> (Vec<u64>, Vec<f32>) {
        let mut ids = Vec::new();
        let mut embs = Vec::new();
        for i in 0..self.slot_ids.len() {
            let id = self.slot_ids[i];
            if id == u64::MAX {
                continue;
            }
            ids.push(id);
            embs.extend_from_slice(&self.embeddings[i * self.dims..(i + 1) * self.dims]);
        }
        // Open slots are already mirrored into slot_ids/embeddings on seal only —
        // include open live rows too.
        for (j, id) in self.open_ids.iter().enumerate() {
            ids.push(*id);
            embs.extend_from_slice(&self.open_emb[j]);
        }
        (ids, embs)
    }

    fn append_in_memory(&mut self, id: u64, emb: &[f32], timestamp: u32, source: u32) {
        self.open_emb.push(emb.to_vec());
        self.open_ids.push(id);
        self.open_ts.push(timestamp);
        self.open_src.push(source);
        self.len += 1;
        if self.open_emb.len() == VECTORS_PER_BLOCK {
            self.seal_open_block();
        }
    }

    fn seal_open_block(&mut self) {
        if self.open_emb.is_empty() {
            return;
        }
        let block = self.encode_open_block();
        let n = self.open_emb.len();
        for i in 0..VECTORS_PER_BLOCK {
            if i < n {
                self.slot_ids.push(self.open_ids[i]);
                self.embeddings.extend_from_slice(&self.open_emb[i]);
            } else {
                self.slot_ids.push(u64::MAX);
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
        let refs: Vec<&[f32]> = self.open_emb.iter().map(|v| v.as_slice()).collect();
        encode_block_with_fit(
            &refs,
            &self.open_ts,
            &self.open_src,
            self.dims,
            self.eden.as_ref(),
        )
    }

    fn tombstone_in_memory(&mut self, id: u64) -> bool {
        let mut found = false;
        for (i, slot) in self.slot_ids.iter_mut().enumerate() {
            if *slot == id {
                *slot = u64::MAX;
                let block_i = i / VECTORS_PER_BLOCK;
                let slot_i = i % VECTORS_PER_BLOCK;
                if let Some(block) = self.blocks.get_mut(block_i) {
                    block.set_tombstone(slot_i);
                }
                for x in &mut self.embeddings[i * self.dims..(i + 1) * self.dims] {
                    *x = 0.0;
                }
                self.len = self.len.saturating_sub(1);
                found = true;
            }
        }
        // Open partial
        let mut keep_emb = Vec::new();
        let mut keep_ids = Vec::new();
        let mut keep_ts = Vec::new();
        let mut keep_src = Vec::new();
        for i in 0..self.open_ids.len() {
            if self.open_ids[i] == id {
                self.len = self.len.saturating_sub(1);
                found = true;
                continue;
            }
            keep_emb.push(self.open_emb[i].clone());
            keep_ids.push(self.open_ids[i]);
            keep_ts.push(self.open_ts[i]);
            keep_src.push(self.open_src[i]);
        }
        self.open_emb = keep_emb;
        self.open_ids = keep_ids;
        self.open_ts = keep_ts;
        self.open_src = keep_src;
        found
    }

    fn write_wal_append(
        &mut self,
        id: u64,
        emb: &[f32],
        timestamp: u32,
        source: u32,
    ) -> Result<(), DeltaError> {
        let mut body = Vec::with_capacity(1 + 8 + 4 + 4 + emb.len() * 4);
        body.push(1u8); // kind=append
        body.extend_from_slice(&id.to_le_bytes());
        body.extend_from_slice(&timestamp.to_le_bytes());
        body.extend_from_slice(&source.to_le_bytes());
        for &x in emb {
            body.extend_from_slice(&x.to_le_bytes());
        }
        self.write_wal_frame(&body)
    }

    fn write_wal_tombstone(&mut self, id: u64) -> Result<(), DeltaError> {
        let mut body = Vec::with_capacity(1 + 8);
        body.push(2u8);
        body.extend_from_slice(&id.to_le_bytes());
        self.write_wal_frame(&body)
    }

    fn write_wal_frame(&mut self, body: &[u8]) -> Result<(), DeltaError> {
        let crc = crc32fast::hash(body);
        let rec_len = (4 + body.len()) as u32;
        self.wal.write_all(&rec_len.to_le_bytes())?;
        self.wal.write_all(&crc.to_le_bytes())?;
        self.wal.write_all(body)?;
        self.wal.flush()?;
        Ok(())
    }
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
        assert_eq!(d2.live_rows().0, vec![42]);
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
}
