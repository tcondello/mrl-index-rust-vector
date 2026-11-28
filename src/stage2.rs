//! Opt-in Stage-2 NVMe / mmap quantized refinement.
//!
//! After the Pax shortlist (`shortlist_cand`, typically 1024), score packed
//! 2-bit or 4-bit 768-d codes from a contiguous file to narrow to
//! `stage2_top_k` (typically 128) before exact / JIT text rerank.
//!
//! Disabled by default (`EngineConfig::stage2_rerank = false`) so the base
//! 64 B/vec Pax index is unchanged when the feature is off.

use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

use half::f16;
use memmap2::{Advice, Mmap, MmapOptions};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const STAGE2_MAGIC: u32 = u32::from_le_bytes(*b"S2QR");
pub const STAGE2_VERSION: u32 = 1;
pub const STAGE2_HEADER_BYTES: usize = 64;

/// Bits per dimension for Stage-2 codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage2Bits {
    Bit2 = 2,
    Bit4 = 4,
}

impl Stage2Bits {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            2 => Some(Self::Bit2),
            4 => Some(Self::Bit4),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Packed code bytes (excluding f16 scale).
    pub fn code_bytes(self, dims: usize) -> usize {
        match self {
            Self::Bit2 => (dims * 2).div_ceil(8),
            Self::Bit4 => (dims * 4).div_ceil(8),
        }
    }

    /// Total on-disk bytes per vector (f16 scale + packed codes).
    pub fn bytes_per_vec(self, dims: usize) -> usize {
        2 + self.code_bytes(dims)
    }

    /// Symmetric abs-max level count half-range (codes centered around mid).
    fn half_levels(self) -> f32 {
        match self {
            Self::Bit2 => 1.5, // codes 0..3 → -1.5..1.5
            Self::Bit4 => 7.5, // codes 0..15 → -7.5..7.5
        }
    }

    fn max_code(self) -> u8 {
        match self {
            Self::Bit2 => 3,
            Self::Bit4 => 15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2Meta {
    pub n: usize,
    pub dims: usize,
    pub bits: Stage2Bits,
    pub bytes_per_vec: usize,
    /// Always corpus-row major for bench remapped ids.
    pub ordering: String,
}

impl Stage2Meta {
    pub fn for_bits(n: usize, dims: usize, bits: Stage2Bits) -> Self {
        Self {
            n,
            dims,
            bits,
            bytes_per_vec: bits.bytes_per_vec(dims),
            ordering: "corpus_row".into(),
        }
    }
}

/// Memory-mapped Stage-2 code slab.
pub struct Stage2Store {
    mmap: Mmap,
    meta: Stage2Meta,
    path: PathBuf,
}

impl Stage2Store {
    pub fn meta(&self) -> &Stage2Meta {
        &self.meta
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn bytes_per_vec(&self) -> usize {
        self.meta.bytes_per_vec
    }

    pub fn advise_random(&self) {
        let _ = self.mmap.advise(Advice::Random);
    }

    /// Build contiguous Stage-2 file from fp32 rows (corpus-row order).
    pub fn build_from_f32<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_bits(n, dims, bits);
        let mut file = File::create(path)?;
        let mut header = [0u8; STAGE2_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        header[4..8].copy_from_slice(&STAGE2_VERSION.to_le_bytes());
        header[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        file.write_all(&header)?;

        let mut buf = vec![0u8; meta.bytes_per_vec];
        let progress = (n / 20).max(1);
        for i in 0..n {
            encode_row(rows(i), bits, dims, &mut buf);
            file.write_all(&buf)?;
            if (i + 1) % progress == 0 || i + 1 == n {
                eprintln!(
                    "  stage2 encode {}/{} ({:.0}%)",
                    i + 1,
                    n,
                    100.0 * (i + 1) as f64 / n as f64
                );
            }
        }
        file.sync_all()?;
        drop(file);
        Self::open(path)
    }

    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        // SAFETY: file is not mutated while mapped; we only read.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() < STAGE2_HEADER_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "stage2 file too small",
            ));
        }
        let magic = u32::from_le_bytes(mmap[0..4].try_into().unwrap());
        if magic != STAGE2_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad stage2 magic {magic:#x}"),
            ));
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != STAGE2_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported stage2 version {version}"),
            ));
        }
        let n = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let dims = u32::from_le_bytes(mmap[16..20].try_into().unwrap()) as usize;
        let bits_u = u32::from_le_bytes(mmap[20..24].try_into().unwrap()) as u8;
        let bits = Stage2Bits::from_u8(bits_u).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad stage2 bits {bits_u}"),
            )
        })?;
        let bytes_per_vec = u32::from_le_bytes(mmap[24..28].try_into().unwrap()) as usize;
        let expected = STAGE2_HEADER_BYTES + n * bytes_per_vec;
        if mmap.len() < expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "stage2 size {} < expected {expected} (n={n} bpv={bytes_per_vec})",
                    mmap.len()
                ),
            ));
        }
        let meta = Stage2Meta {
            n,
            dims,
            bits,
            bytes_per_vec,
            ordering: "corpus_row".into(),
        };
        let store = Self { mmap, meta, path };
        store.advise_random();
        Ok(store)
    }

    #[inline]
    fn row_bytes(&self, row: usize) -> &[u8] {
        debug_assert!(row < self.meta.n);
        let start = STAGE2_HEADER_BYTES + row * self.meta.bytes_per_vec;
        &self.mmap[start..start + self.meta.bytes_per_vec]
    }

    /// Asymmetric IP: fp32 query × quantized corpus row.
    #[inline]
    pub fn score_one(&self, query: &[f32], row: usize) -> f32 {
        debug_assert_eq!(query.len(), self.meta.dims);
        let bytes = self.row_bytes(row);
        let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
        let codes = &bytes[2..];
        let half = self.meta.bits.half_levels();
        match self.meta.bits {
            Stage2Bits::Bit4 => score_bit4(query, codes, scale, half),
            Stage2Bits::Bit2 => score_bit2(query, codes, scale, half),
        }
    }

    /// Append `n` new corpus-row codes (must continue from `meta.n`).
    pub fn append_rows<'a, F>(&mut self, rows: F, n: usize, bits: Stage2Bits) -> std::io::Result<()>
    where
        F: Fn(usize) -> &'a [f32],
    {
        if bits != self.meta.bits {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "stage2 append bits mismatch",
            ));
        }
        let dims = self.meta.dims;
        let bpv = self.meta.bytes_per_vec;
        let mut file = OpenOptions::new().append(true).open(&self.path)?;
        let mut buf = vec![0u8; bpv];
        for i in 0..n {
            encode_row(rows(i), bits, dims, &mut buf);
            file.write_all(&buf)?;
        }
        file.sync_all()?;
        drop(file);
        // Rewrite header n.
        let new_n = self.meta.n + n;
        let mut file = OpenOptions::new().read(true).write(true).open(&self.path)?;
        file.seek(std::io::SeekFrom::Start(8))?;
        file.write_all(&(new_n as u64).to_le_bytes())?;
        file.sync_all()?;
        drop(file);
        // Remap.
        *self = Self::open(&self.path)?;
        Ok(())
    }

    /// Score `ids` and keep the top-`k` by approx IP (desc).
    pub fn rerank_top_k(&self, query: &[f32], ids: &[usize], k: usize) -> Vec<(usize, f32)> {
        let k = k.min(ids.len()).max(1);
        let mut scored: Vec<(usize, f32)> = ids
            .par_iter()
            .copied()
            .filter(|&id| id < self.meta.n)
            .map(|id| (id, self.score_one(query, id)))
            .collect();
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored
    }
}

fn encode_row(v: &[f32], bits: Stage2Bits, dims: usize, out: &mut [u8]) {
    debug_assert_eq!(v.len(), dims);
    debug_assert_eq!(out.len(), bits.bytes_per_vec(dims));
    let half = bits.half_levels();
    let max_code = bits.max_code();
    let mut max_abs = 0.0f32;
    for &x in &v[..dims] {
        max_abs = max_abs.max(x.abs());
    }
    let scale = if max_abs < 1e-12 { 0.0 } else { max_abs / half };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    out[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    let codes = &mut out[2..];
    codes.fill(0);
    match bits {
        Stage2Bits::Bit4 => {
            for i in 0..dims {
                let c = ((v[i] * inv) + half).round().clamp(0.0, max_code as f32) as u8;
                let bi = i / 2;
                if i % 2 == 0 {
                    codes[bi] = c & 0x0f;
                } else {
                    codes[bi] |= (c & 0x0f) << 4;
                }
            }
        }
        Stage2Bits::Bit2 => {
            for i in 0..dims {
                let c = ((v[i] * inv) + half).round().clamp(0.0, max_code as f32) as u8;
                let bi = i / 4;
                let shift = (i % 4) * 2;
                codes[bi] |= (c & 0x03) << shift;
            }
        }
    }
}

#[inline]
fn score_bit4(query: &[f32], codes: &[u8], scale: f32, half: f32) -> f32 {
    let dims = query.len();
    let mut acc = 0.0f32;
    let mut qsum = 0.0f32;
    let n_full = dims / 2;
    for i in 0..n_full {
        let b = codes[i];
        let c0 = (b & 0x0f) as f32;
        let c1 = ((b >> 4) & 0x0f) as f32;
        let j = i * 2;
        acc += query[j] * c0 + query[j + 1] * c1;
        qsum += query[j] + query[j + 1];
    }
    if dims % 2 == 1 {
        let j = dims - 1;
        let c0 = (codes[n_full] & 0x0f) as f32;
        acc += query[j] * c0;
        qsum += query[j];
    }
    scale * (acc - half * qsum)
}

#[inline]
fn score_bit2(query: &[f32], codes: &[u8], scale: f32, half: f32) -> f32 {
    let dims = query.len();
    let mut acc = 0.0f32;
    let mut qsum = 0.0f32;
    for i in 0..dims {
        let b = codes[i / 4];
        let shift = (i % 4) * 2;
        let c = ((b >> shift) & 0x03) as f32;
        acc += query[i] * c;
        qsum += query[i];
    }
    scale * (acc - half * qsum)
}

/// Disk overhead helpers for reports.
pub fn stage2_overhead_bytes(n: usize, bits: Stage2Bits, dims: usize) -> (usize, f64) {
    let bpv = bits.bytes_per_vec(dims);
    let total = STAGE2_HEADER_BYTES + n * bpv;
    (bpv, total as f64 / (1024.0 * 1024.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::EMBED_DIMS_768;

    fn unit_vec(i: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBED_DIMS_768];
        v[i % EMBED_DIMS_768] = 1.0;
        v
    }

    #[test]
    fn bit4_roundtrip_prefers_matching_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2.bin");
        let rows: Vec<Vec<f32>> = (0..8).map(unit_vec).collect();
        let store = Stage2Store::build_from_f32(
            &path,
            |i| rows[i].as_slice(),
            8,
            EMBED_DIMS_768,
            Stage2Bits::Bit4,
        )
        .unwrap();
        let q = unit_vec(3);
        let top = store.rerank_top_k(&q, &(0..8).collect::<Vec<_>>(), 1);
        assert_eq!(top[0].0, 3);
        assert!(top[0].1 > 0.5, "score={}", top[0].1);
    }

    #[test]
    fn bit2_bytes_per_vec() {
        assert_eq!(Stage2Bits::Bit2.bytes_per_vec(768), 2 + 192);
        assert_eq!(Stage2Bits::Bit4.bytes_per_vec(768), 2 + 384);
    }

    #[test]
    fn open_roundtrip_meta() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2.bin");
        let rows: Vec<Vec<f32>> = (0..4).map(unit_vec).collect();
        Stage2Store::build_from_f32(
            &path,
            |i| rows[i].as_slice(),
            4,
            EMBED_DIMS_768,
            Stage2Bits::Bit4,
        )
        .unwrap();
        let store = Stage2Store::open(&path).unwrap();
        assert_eq!(store.meta().n, 4);
        assert_eq!(store.meta().bits, Stage2Bits::Bit4);
        assert_eq!(store.bytes_per_vec(), 386);
    }
}
