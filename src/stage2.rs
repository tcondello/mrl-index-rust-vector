//! Opt-in Stage-2 NVMe / mmap quantized refinement.
//!
//! After the Pax shortlist (`shortlist_cand`, typically 1024), score packed
//! 2-bit or 4-bit 768-d codes from a contiguous file to narrow to
//! `stage2_top_k` (typically 128) before exact / JIT text rerank.
//!
//! Disabled by default (`EngineConfig::stage2_rerank = false`) so the base
//! 64 B/vec Pax index is unchanged when the feature is off.
//!
//! I/O residency is selected via [`crate::config::Stage2IoMode`]: mmap,
//! mmap+prefault, or parallel `pread` (no full-file mmap for >RAM files).

use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

use half::f16;
use memmap2::{Advice, Mmap, MmapOptions, UncheckedAdvice};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::block::MRL_PREFIX_DIMS;
use crate::config::Stage2IoMode;

pub const STAGE2_MAGIC: u32 = u32::from_le_bytes(*b"S2QR");
/// On-disk version for 4 KiB page-aligned Stage-2 files (`data_offset = 4096`, power-of-two row stride).
pub const STAGE2_VERSION_V3: u32 = 3;
/// On-disk version for residual quant modes (`quant_mode` in header bytes 28..32).
pub const STAGE2_VERSION: u32 = 2;
pub const STAGE2_VERSION_LEGACY: u32 = 1;
pub const STAGE2_HEADER_BYTES: usize = 64;
/// Header size for `v3` page-aligned Stage-2 files (row 0 begins at byte offset 4096).
pub const STAGE2_V3_HEADER_BYTES: usize = 4096;
/// Recommended `Bit8` dimension count for exact `512 B/vec` v3 rows (`4 B` header + `508 × u8` = `512 B`,
/// fitting 8 vectors per 4 KiB page with `0.00%` split-page reads and zero padding waste).
pub const STAGE2_V3_BIT8_512B_DIMS: usize = 508;

/// Compute the 4 KiB page-aligned row stride for a `v3` Stage-2 row of `raw_bpv` encoded bytes.
///
/// Any `raw_bpv <= 4096` rounds up to a power-of-two in `[64, 4096]` (an exact divisor of 4096),
/// guaranteeing every row lies inside a single 4 KiB page (`0.00%` split-page reads).
#[inline]
pub fn stage2_v3_aligned_stride(raw_bpv: usize) -> usize {
    if raw_bpv <= 4096 {
        raw_bpv.next_power_of_two().max(64)
    } else {
        raw_bpv.div_ceil(4096) * 4096
    }
}

fn default_stage2_data_offset() -> usize {
    STAGE2_HEADER_BYTES
}

fn default_stage2_version() -> u32 {
    STAGE2_VERSION
}

/// Which dimensions Stage-2 quantizes (full 768 vs residual tail only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Stage2QuantMode {
    /// Non-residual full-dims layout (`0..stage2_dims`): supports 2-, 4-, or 8-bit codes
    /// selected by `Stage2Bits` (header version 1 for legacy 4-bit, version 2 for 2-/8-bit).
    /// Variant name kept as `Full4Bit` for serde and API compatibility.
    #[default]
    Full4Bit,
    /// 4-bit on dims `64..dims` only (~354 B/vec @768).
    Residual4Bit,
    /// 2-bit on dims `64..dims` only (~178 B/vec @768).
    Residual2Bit,
}

impl Stage2QuantMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Full4Bit => 0,
            Self::Residual4Bit => 1,
            Self::Residual2Bit => 2,
        }
    }

    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Full4Bit),
            1 => Some(Self::Residual4Bit),
            2 => Some(Self::Residual2Bit),
            _ => None,
        }
    }

    pub fn residual_encoding(self) -> bool {
        matches!(self, Self::Residual4Bit | Self::Residual2Bit)
    }

    pub fn bits(self) -> Stage2Bits {
        match self {
            Self::Full4Bit | Self::Residual4Bit => Stage2Bits::Bit4,
            Self::Residual2Bit => Stage2Bits::Bit2,
        }
    }

    pub fn residual_dims(self, full_dims: usize) -> usize {
        debug_assert!(full_dims >= MRL_PREFIX_DIMS);
        if self.residual_encoding() {
            full_dims - MRL_PREFIX_DIMS
        } else {
            full_dims
        }
    }

    /// Bytes per vector when `bits` is the on-disk code width from the header.
    pub fn bytes_per_vec(self, dims: usize, bits: Stage2Bits) -> usize {
        if self.residual_encoding() {
            bits.header_bytes() + bits.code_bytes(self.residual_dims(dims))
        } else {
            bits.bytes_per_vec(dims)
        }
    }

    /// Infer mode from legacy v1 header (`bits` + `bytes_per_vec`).
    pub fn from_legacy_header(bits: Stage2Bits, dims: usize, bytes_per_vec: usize) -> Self {
        let res4 = Self::Residual4Bit.bytes_per_vec(dims, Stage2Bits::Bit4);
        let res2 = Self::Residual2Bit.bytes_per_vec(dims, Stage2Bits::Bit2);
        if bytes_per_vec == res4 {
            Self::Residual4Bit
        } else if bytes_per_vec == res2 {
            Self::Residual2Bit
        } else {
            let _ = bits;
            Self::Full4Bit
        }
    }
}

/// Bits per dimension for Stage-2 codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage2Bits {
    Bit2 = 2,
    Bit4 = 4,
    /// 8-bit per-row affine quantization: `f16(min) + f16(scale) + dims × u8` (`dims + 4` B/vec).
    Bit8 = 8,
}

impl Stage2Bits {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            2 => Some(Self::Bit2),
            4 => Some(Self::Bit4),
            8 => Some(Self::Bit8),
            _ => None,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Per-row scale/offset header bytes (`2` for symmetric Bit2/Bit4, `4` for affine Bit8).
    pub fn header_bytes(self) -> usize {
        match self {
            Self::Bit2 | Self::Bit4 => 2,
            Self::Bit8 => 4,
        }
    }

    /// Packed code bytes (excluding per-row header).
    pub fn code_bytes(self, dims: usize) -> usize {
        match self {
            Self::Bit2 => (dims * 2).div_ceil(8),
            Self::Bit4 => (dims * 4).div_ceil(8),
            Self::Bit8 => dims,
        }
    }

    /// Total on-disk bytes per vector (header + packed codes).
    pub fn bytes_per_vec(self, dims: usize) -> usize {
        self.header_bytes() + self.code_bytes(dims)
    }

    /// Symmetric abs-max level count half-range (codes centered around mid).
    fn half_levels(self) -> f32 {
        match self {
            Self::Bit2 => 1.5,   // codes 0..3 → -1.5..1.5
            Self::Bit4 => 7.5,   // codes 0..15 → -7.5..7.5
            Self::Bit8 => 127.5, // unused by affine Bit8; kept for completeness
        }
    }

    fn max_code(self) -> u8 {
        match self {
            Self::Bit2 => 3,
            Self::Bit4 => 15,
            Self::Bit8 => 255,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2Meta {
    pub n: usize,
    /// Encoded/scored dimensions (equals `stage2_dims`; may be `< embed_dims` when truncated).
    pub dims: usize,
    /// Explicit Stage-2 dimensions persisted in v2/v3 header bytes `32..36` (same as `dims`).
    /// Legacy v1 headers (`Full4Bit + Bit4`) omit bytes `28..36` and infer `stage2_dims = dims`.
    #[serde(default)]
    pub stage2_dims: usize,
    pub bits: Stage2Bits,
    pub quant_mode: Stage2QuantMode,
    /// On-disk row stride in bytes (equals encoded byte length for v1/v2, or power-of-two
    /// 4 KiB-aligned stride for v3).
    pub bytes_per_vec: usize,
    /// Byte offset where row 0 begins (`64` for v1/v2, `4096` for v3).
    #[serde(default = "default_stage2_data_offset")]
    pub data_offset: usize,
    /// On-disk format version (`1`, `2`, or `3`).
    #[serde(default = "default_stage2_version")]
    pub version: u32,
    /// Always corpus-row major for bench remapped ids.
    pub ordering: String,
}

impl Stage2Meta {
    pub fn for_quant_mode(n: usize, dims: usize, quant_mode: Stage2QuantMode) -> Self {
        Self::for_quant_mode_bits(n, dims, quant_mode, quant_mode.bits())
    }

    pub fn for_quant_mode_bits(
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> Self {
        let version = if quant_mode.residual_encoding() || bits != Stage2Bits::Bit4 {
            STAGE2_VERSION
        } else {
            STAGE2_VERSION_LEGACY
        };
        Self {
            n,
            dims,
            stage2_dims: dims,
            bits,
            quant_mode,
            bytes_per_vec: quant_mode.bytes_per_vec(dims, bits),
            data_offset: STAGE2_HEADER_BYTES,
            version,
            ordering: "corpus_row".into(),
        }
    }

    /// Metadata for a 4 KiB page-aligned `v3` Stage-2 file (`data_offset = 4096`,
    /// power-of-two row stride dividing 4096 with `0.00%` split-page reads).
    pub fn for_v3_aligned(
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> Self {
        let raw_bpv = quant_mode.bytes_per_vec(dims, bits);
        Self {
            n,
            dims,
            stage2_dims: dims,
            bits,
            quant_mode,
            bytes_per_vec: stage2_v3_aligned_stride(raw_bpv),
            data_offset: STAGE2_V3_HEADER_BYTES,
            version: STAGE2_VERSION_V3,
            ordering: "corpus_row".into(),
        }
    }

    /// Returns `true` when row 0 starts on a 4 KiB page boundary and no row crosses a 4 KiB page.
    #[inline]
    pub fn is_page_aligned(&self) -> bool {
        self.data_offset.is_multiple_of(4096)
            && self.bytes_per_vec > 0
            && (4096usize.is_multiple_of(self.bytes_per_vec)
                || self.bytes_per_vec.is_multiple_of(4096))
    }

    pub fn for_bits(n: usize, dims: usize, bits: Stage2Bits) -> Self {
        Self::for_quant_mode_bits(n, dims, Stage2QuantMode::Full4Bit, bits)
    }
}

enum Stage2Backing {
    Mmap(Mmap),
    /// ParallelPread: keep a seekable fd; no full-file mmap.
    File(File),
}

/// Stage-2 code slab with configurable I/O residency.
pub struct Stage2Store {
    backing: Stage2Backing,
    meta: Stage2Meta,
    path: PathBuf,
    /// Resolved mode (`Auto` never stored — always concrete).
    io_mode: Stage2IoMode,
    file_bytes: u64,
}

/// Streaming sequential writer for Stage-2 quantized files (for multi-million-vector builds
/// where the full corpus is never materialized in RAM).
pub struct Stage2Writer {
    writer: std::io::BufWriter<File>,
    meta: Stage2Meta,
    written: usize,
}

impl Stage2Writer {
    /// Create a new Stage-2 file at `path` sized for `total_n` rows of `stage2_dims` dims.
    pub fn create(
        path: impl AsRef<Path>,
        total_n: usize,
        stage2_dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_quant_mode_bits(total_n, stage2_dims, quant_mode, bits);
        let file = File::create(path)?;
        let mut writer = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        let mut header = [0u8; STAGE2_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        let version = if quant_mode.residual_encoding() {
            STAGE2_VERSION
        } else if bits == Stage2Bits::Bit4 {
            STAGE2_VERSION_LEGACY
        } else {
            STAGE2_VERSION
        };
        header[4..8].copy_from_slice(&version.to_le_bytes());
        header[8..16].copy_from_slice(&(total_n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        if version >= STAGE2_VERSION {
            header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
            header[32..36].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        }
        writer.write_all(&header)?;
        Ok(Self {
            writer,
            meta,
            written: 0,
        })
    }

    /// Create a new 4 KiB page-aligned `v3` Stage-2 file at `path` (`data_offset = 4096`,
    /// power-of-two row stride dividing 4096 so zero rows cross a 4 KiB page boundary).
    pub fn create_v3_aligned(
        path: impl AsRef<Path>,
        total_n: usize,
        stage2_dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_v3_aligned(total_n, stage2_dims, quant_mode, bits);
        let file = File::create(path)?;
        let mut writer = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        let mut header = vec![0u8; STAGE2_V3_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        header[4..8].copy_from_slice(&STAGE2_VERSION_V3.to_le_bytes());
        header[8..16].copy_from_slice(&(total_n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
        header[32..36].copy_from_slice(&(stage2_dims as u32).to_le_bytes());
        header[36..40].copy_from_slice(&(STAGE2_V3_HEADER_BYTES as u32).to_le_bytes());
        writer.write_all(&header)?;
        Ok(Self {
            writer,
            meta,
            written: 0,
        })
    }

    pub fn meta(&self) -> &Stage2Meta {
        &self.meta
    }

    /// Encode a contiguous batch of `n_rows` vectors (stride `full_dims`, using leading
    /// `meta.dims`) in parallel via Rayon and append to disk.
    pub fn write_batch(
        &mut self,
        rows_f32: &[f32],
        n_rows: usize,
        full_dims: usize,
    ) -> std::io::Result<()> {
        let dims = self.meta.dims;
        let bpv = self.meta.bytes_per_vec;
        let qm = self.meta.quant_mode;
        let bits = self.meta.bits;
        let raw_bpv = qm.bytes_per_vec(dims, bits);
        assert!(
            full_dims >= dims,
            "full_dims ({full_dims}) < stage2_dims ({dims})"
        );
        assert_eq!(rows_f32.len(), n_rows * full_dims);
        let mut encoded = vec![0u8; n_rows * bpv];
        encoded
            .par_chunks_mut(bpv)
            .enumerate()
            .for_each(|(i, dst)| {
                let row = &rows_f32[i * full_dims..i * full_dims + dims];
                encode_row(row, qm, bits, dims, &mut dst[..raw_bpv]);
            });
        self.writer.write_all(&encoded)?;
        self.written += n_rows;
        Ok(())
    }

    /// Flush, sync, and verify exact row count.
    pub fn finish(mut self) -> std::io::Result<Stage2Meta> {
        self.writer.flush()?;
        self.writer.get_ref().sync_all()?;
        if self.written != self.meta.n {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Stage2Writer wrote {} rows, expected {}",
                    self.written, self.meta.n
                ),
            ));
        }
        Ok(self.meta)
    }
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

    /// Number of leading dimensions encoded and scored by this Stage-2 store.
    pub fn stage2_dims(&self) -> usize {
        self.meta.stage2_dims
    }

    pub fn io_mode(&self) -> Stage2IoMode {
        self.io_mode
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// Resolve [`Stage2IoMode::Auto`] against `file_bytes` / RAM budget.
    pub fn resolve_mode(
        requested: Stage2IoMode,
        file_bytes: u64,
        auto_mmap_bytes: u64,
    ) -> Stage2IoMode {
        match requested {
            Stage2IoMode::Auto => {
                if file_bytes <= auto_mmap_bytes {
                    Stage2IoMode::MmapPrefault
                } else {
                    Stage2IoMode::ParallelPread
                }
            }
            other => other,
        }
    }

    pub fn advise_random(&self) {
        if let Stage2Backing::Mmap(mmap) = &self.backing {
            let _ = mmap.advise(Advice::Random);
        }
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
        Self::build_from_f32_quant_bits(path, rows, n, dims, Stage2QuantMode::Full4Bit, bits)
    }

    /// Build contiguous Stage-2 file with an explicit quantization layout.
    pub fn build_from_f32_quant<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        Self::build_from_f32_quant_bits(path, rows, n, dims, quant_mode, quant_mode.bits())
    }

    /// Build contiguous Stage-2 file encoding only the leading `stage2_dims` (`None` → `full_dims`).
    ///
    /// Validates `64 <= eff_dims <= full_dims` and persists `eff_dims` in header bytes `32..36`.
    pub fn build_from_f32_with_dims<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        full_dims: usize,
        stage2_dims: Option<usize>,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let eff_dims = stage2_dims.unwrap_or(full_dims);
        if eff_dims < 64 || eff_dims > full_dims {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("stage2_dims ({eff_dims}) must be in [64, full_dims ({full_dims})]"),
            ));
        }
        Self::build_from_f32_quant_bits(
            path,
            |i| &rows(i)[..eff_dims],
            n,
            eff_dims,
            quant_mode,
            bits,
        )
    }

    pub fn build_from_f32_quant_bits<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_quant_mode_bits(n, dims, quant_mode, bits);
        let mut file = File::create(path)?;
        let mut header = [0u8; STAGE2_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        let version = if quant_mode.residual_encoding() {
            STAGE2_VERSION
        } else if bits == Stage2Bits::Bit4 {
            STAGE2_VERSION_LEGACY
        } else {
            STAGE2_VERSION
        };
        header[4..8].copy_from_slice(&version.to_le_bytes());
        header[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        if version >= STAGE2_VERSION {
            header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
            header[32..36].copy_from_slice(&(dims as u32).to_le_bytes());
        }
        file.write_all(&header)?;

        let mut buf = vec![0u8; meta.bytes_per_vec];
        let progress = (n / 20).max(1);
        for i in 0..n {
            encode_row(rows(i), quant_mode, bits, dims, &mut buf);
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

    /// Build a 4 KiB page-aligned `v3` Stage-2 file (`data_offset = 4096`, power-of-two row stride
    /// dividing 4096, `0.00%` split-page reads).
    ///
    /// For zero-waste `512 B/vec` (`8` vectors per 4 KiB page) with `Bit8`, pass
    /// `dims = STAGE2_V3_BIT8_512B_DIMS` (`508`).
    pub fn build_from_f32_v3_aligned<'a, F>(
        path: impl AsRef<Path>,
        rows: F,
        n: usize,
        dims: usize,
        quant_mode: Stage2QuantMode,
        bits: Stage2Bits,
    ) -> std::io::Result<Self>
    where
        F: Fn(usize) -> &'a [f32],
    {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let meta = Stage2Meta::for_v3_aligned(n, dims, quant_mode, bits);
        let raw_bpv = quant_mode.bytes_per_vec(dims, bits);
        let mut file = File::create(path)?;
        let mut header = vec![0u8; STAGE2_V3_HEADER_BYTES];
        header[0..4].copy_from_slice(&STAGE2_MAGIC.to_le_bytes());
        header[4..8].copy_from_slice(&STAGE2_VERSION_V3.to_le_bytes());
        header[8..16].copy_from_slice(&(n as u64).to_le_bytes());
        header[16..20].copy_from_slice(&(dims as u32).to_le_bytes());
        header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
        header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
        header[28..32].copy_from_slice(&quant_mode.as_u32().to_le_bytes());
        header[32..36].copy_from_slice(&(dims as u32).to_le_bytes());
        header[36..40].copy_from_slice(&(STAGE2_V3_HEADER_BYTES as u32).to_le_bytes());
        file.write_all(&header)?;

        let mut buf = vec![0u8; meta.bytes_per_vec];
        for i in 0..n {
            buf[raw_bpv..].fill(0);
            encode_row(
                &rows(i)[..dims],
                quant_mode,
                bits,
                dims,
                &mut buf[..raw_bpv],
            );
            file.write_all(&buf)?;
        }
        file.sync_all()?;
        drop(file);
        Self::open(path)
    }

    /// Open with default [`Stage2IoMode::Auto`] and 2 GiB Auto budget.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::open_with_mode(path, Stage2IoMode::Auto, 2 * 1024 * 1024 * 1024)
    }

    /// Open Stage-2 with an explicit I/O mode (and Auto mmap size budget).
    pub fn open_with_mode(
        path: impl AsRef<Path>,
        requested: Stage2IoMode,
        auto_mmap_bytes: u64,
    ) -> std::io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_bytes = file.metadata()?.len();
        let meta = read_meta_from_file(&file, file_bytes)?;
        let io_mode = Self::resolve_mode(requested, file_bytes, auto_mmap_bytes);

        let backing = match io_mode {
            Stage2IoMode::ParallelPread | Stage2IoMode::IoUring => Stage2Backing::File(file),
            Stage2IoMode::Mmap | Stage2IoMode::MmapPrefault => {
                // SAFETY: file is not mutated while mapped; we only read.
                let mmap = unsafe { MmapOptions::new().map(&file)? };
                drop(file);
                if io_mode == Stage2IoMode::MmapPrefault {
                    prefault_mmap(&mmap)?;
                } else {
                    let _ = mmap.advise(Advice::Random);
                }
                Stage2Backing::Mmap(mmap)
            }
            Stage2IoMode::Auto => unreachable!("resolve_mode never returns Auto"),
        };

        Ok(Self {
            backing,
            meta,
            path,
            io_mode,
            file_bytes,
        })
    }

    /// Drop Stage-2 pages from the page cache (cold-start benches).
    pub fn drop_page_cache(&self) -> std::io::Result<()> {
        match &self.backing {
            Stage2Backing::Mmap(mmap) => {
                // SAFETY: MADV_DONTNEED is supported on Linux; pages may be discarded.
                let _ = unsafe { mmap.unchecked_advise(UncheckedAdvice::DontNeed) };
                // Also advise via a fresh fd for kernel page-cache eviction.
                Self::drop_page_cache_path(&self.path)?;
                Ok(())
            }
            Stage2Backing::File(file) => {
                #[cfg(unix)]
                {
                    fadvise_dontneed(file)?;
                }
                #[cfg(not(unix))]
                {
                    let _ = file;
                }
                Ok(())
            }
        }
    }

    /// Also drop via a fresh fd (useful after mmap-backed open).
    pub fn drop_page_cache_path(path: impl AsRef<Path>) -> std::io::Result<()> {
        let file = File::open(path)?;
        #[cfg(unix)]
        {
            fadvise_dontneed(&file)?;
        }
        #[cfg(not(unix))]
        {
            let _ = file;
        }
        Ok(())
    }

    #[inline]
    fn score_bytes(&self, query: &[f32], bytes: &[u8], prefix_ip: f32) -> f32 {
        debug_assert!(query.len() >= self.meta.dims);
        let q_full = &query[..self.meta.dims];
        let q_eff = if self.meta.quant_mode.residual_encoding() {
            &q_full[MRL_PREFIX_DIMS..]
        } else {
            q_full
        };
        let qsum: f32 = q_eff.iter().copied().sum();
        self.score_bytes_with_qsum(q_eff, qsum, bytes, prefix_ip)
    }

    #[inline]
    fn score_bytes_with_qsum(&self, q_eff: &[f32], qsum: f32, bytes: &[u8], prefix_ip: f32) -> f32 {
        match (self.meta.quant_mode, self.meta.bits) {
            (Stage2QuantMode::Full4Bit, Stage2Bits::Bit8) => {
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum)
            }
            (Stage2QuantMode::Full4Bit, Stage2Bits::Bit4) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                score_bit4_with_qsum(
                    q_eff,
                    &bytes[2..],
                    scale,
                    Stage2Bits::Bit4.half_levels(),
                    qsum,
                )
            }
            (Stage2QuantMode::Full4Bit, Stage2Bits::Bit2) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                score_bit2_with_qsum(
                    q_eff,
                    &bytes[2..],
                    scale,
                    Stage2Bits::Bit2.half_levels(),
                    qsum,
                )
            }
            (Stage2QuantMode::Residual4Bit, Stage2Bits::Bit8)
            | (Stage2QuantMode::Residual2Bit, Stage2Bits::Bit8) => {
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                prefix_ip + score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum)
            }
            (Stage2QuantMode::Residual4Bit, _) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                prefix_ip
                    + score_bit4_with_qsum(
                        q_eff,
                        &bytes[2..],
                        scale,
                        Stage2Bits::Bit4.half_levels(),
                        qsum,
                    )
            }
            (Stage2QuantMode::Residual2Bit, _) => {
                let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                prefix_ip
                    + score_bit2_with_qsum(
                        q_eff,
                        &bytes[2..],
                        scale,
                        Stage2Bits::Bit2.half_levels(),
                        qsum,
                    )
            }
        }
    }

    #[inline]
    fn row_offset(&self, row: usize) -> u64 {
        (self.meta.data_offset + row * self.meta.bytes_per_vec) as u64
    }

    /// Asymmetric IP: fp32 query × quantized corpus row.
    /// Accepts `query.len() >= self.meta.dims` (auto-slices `&query[..self.meta.dims]`).
    #[inline]
    pub fn score_one(&self, query: &[f32], row: usize) -> std::io::Result<f32> {
        debug_assert!(query.len() >= self.meta.dims);
        debug_assert!(row < self.meta.n);
        match &self.backing {
            Stage2Backing::Mmap(mmap) => {
                let start = self.meta.data_offset + row * self.meta.bytes_per_vec;
                Ok(self.score_bytes(query, &mmap[start..start + self.meta.bytes_per_vec], 0.0))
            }
            Stage2Backing::File(file) => {
                use std::os::unix::fs::FileExt;
                let mut buf = vec![0u8; self.meta.bytes_per_vec];
                file.read_exact_at(&mut buf, self.row_offset(row))?;
                Ok(self.score_bytes(query, &buf, 0.0))
            }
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
        let quant_mode = self.meta.quant_mode;
        let bpv = self.meta.bytes_per_vec;
        let raw_bpv = quant_mode.bytes_per_vec(dims, bits);
        let data_offset = self.meta.data_offset as u64;
        let mode = self.io_mode;
        let start_off = data_offset + (self.meta.n as u64) * (bpv as u64);
        let new_n = self.meta.n + n;
        let new_end = data_offset + (new_n as u64) * (bpv as u64);
        // Seek explicitly to `data_offset + meta.n * bpv` (never `O_APPEND`) so orphaned trailing
        // bytes from an interrupted prior append are overwritten instead of shifting row offsets.
        let mut file = OpenOptions::new().read(true).write(true).open(&self.path)?;
        file.seek(std::io::SeekFrom::Start(start_off))?;
        let mut buf = vec![0u8; bpv];
        for i in 0..n {
            buf[raw_bpv..].fill(0);
            encode_row(
                &rows(i)[..dims],
                quant_mode,
                bits,
                dims,
                &mut buf[..raw_bpv],
            );
            file.write_all(&buf)?;
        }
        file.set_len(new_end)?;
        file.sync_all()?;
        // Rewrite header n only after payload bytes are durable on disk.
        file.seek(std::io::SeekFrom::Start(8))?;
        file.write_all(&(new_n as u64).to_le_bytes())?;
        file.sync_all()?;
        drop(file);
        // Remap with the same resolved mode (not Auto).
        *self = Self::open_with_mode(&self.path, mode, u64::MAX)?;
        Ok(())
    }

    /// Score `ids` and keep the top-`k` by approx IP (desc).
    ///
    /// For residual quant modes use [`Self::rerank_top_k_with_prefix`] so
    /// Stage-1 prefix IP is included in the score.
    pub fn rerank_top_k(
        &self,
        query: &[f32],
        ids: &[usize],
        k: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        let pairs: Vec<(usize, f32)> = ids.iter().copied().map(|id| (id, 0.0)).collect();
        self.rerank_top_k_with_prefix(query, &pairs, k)
    }

    /// Residual-aware rerank: `prefix_ips` come from Pax scan (dims `0..64`).
    pub fn rerank_top_k_with_prefix(
        &self,
        query: &[f32],
        pairs: &[(usize, f32)],
        k: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        debug_assert!(query.len() >= self.meta.dims);
        let k = k.min(pairs.len()).max(1);
        let q_full = &query[..self.meta.dims];
        let q_eff = if self.meta.quant_mode.residual_encoding() {
            &q_full[MRL_PREFIX_DIMS..]
        } else {
            q_full
        };
        let qsum: f32 = q_eff.iter().copied().sum();
        let bpv = self.meta.bytes_per_vec;
        let data_offset = self.meta.data_offset;
        let n = self.meta.n;
        let mode = self.meta.quant_mode;
        let bits = self.meta.bits;

        let mut scored = match &self.backing {
            Stage2Backing::Mmap(mmap) => {
                score_mmap_monomorphic(mmap, pairs, n, data_offset, bpv, q_eff, qsum, mode, bits)
            }
            Stage2Backing::File(file) => {
                let mut order: Vec<(usize, f32)> =
                    pairs.iter().copied().filter(|&(id, _)| id < n).collect();
                order.sort_unstable_by_key(|&(id, _)| id);
                #[cfg(target_os = "linux")]
                if self.io_mode == Stage2IoMode::IoUring {
                    if let Ok(mut scored) = self.score_sorted_iouring(file, query, &order, bpv) {
                        if scored.len() > k {
                            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                            scored.truncate(k);
                        }
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                        return Ok(scored);
                    }
                }
                score_pread_monomorphic(file, &order, data_offset, bpv, q_eff, qsum, mode, bits)?
            }
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scored)
    }

    /// Score a pre-sorted slice of `(id, prefix_ip)` using batched `io_uring` reads on Linux.
    #[cfg(target_os = "linux")]
    fn score_sorted_iouring(
        &self,
        file: &File,
        query: &[f32],
        order: &[(usize, f32)],
        bpv: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        use std::os::unix::fs::FileExt;
        use std::os::unix::io::AsRawFd;

        if order.is_empty() {
            return Ok(Vec::new());
        }
        let fd = io_uring::types::Fd(file.as_raw_fd());
        let mut out = Vec::with_capacity(order.len());

        iouring_with_worker(|worker| {
            if worker.in_flight > 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "io_uring worker already has an in-flight wave on this thread",
                ));
            }
            const WAVE: usize = IOURING_WAVE_SIZE;
            let mut results = [0i32; WAVE];
            for wave in order.chunks(WAVE) {
                let n_wave = wave.len();
                let need = n_wave * bpv;
                if worker.bufs.len() < need {
                    worker.bufs.resize(need, 0u8);
                }
                let base_ptr = worker.bufs.as_mut_ptr();
                {
                    let mut sq = worker.ring.submission();
                    for (slot, &(id, _)) in wave.iter().enumerate() {
                        let ptr = unsafe { base_ptr.add(slot * bpv) };
                        let off = self.row_offset(id);
                        let sqe = io_uring::opcode::Read::new(fd, ptr, bpv as u32)
                            .offset(off)
                            .build()
                            .user_data(slot as u64);
                        // SAFETY: `worker.bufs` is not mutated or accessed until all `n_wave`
                        // CQEs are reaped by `reap_all_cqes` below, and `file` outlives this call.
                        unsafe {
                            sq.push(&sqe)
                                .expect("io_uring submission queue has capacity >= WAVE");
                        }
                    }
                }
                worker.in_flight += n_wave;
                // Reap ALL CQEs before touching `worker.bufs` so no kernel DMA aliases Rust refs.
                reap_all_cqes(worker, n_wave, |slot, res| {
                    results[slot] = res;
                })?;
                for (slot, &(id, prefix_ip)) in wave.iter().enumerate() {
                    let slice = &mut worker.bufs[slot * bpv..(slot + 1) * bpv];
                    if results[slot] != bpv as i32 {
                        file.read_exact_at(slice, self.row_offset(id))?;
                    }
                    out.push((id, self.score_bytes(query, slice, prefix_ip)));
                }
            }
            Ok(out)
        })
    }

    /// Submit a non-blocking `io_uring` wave of up to `IOURING_WAVE_SIZE` candidate reads
    /// for Stage-1 / Stage-2 lookahead overlap (Step B).
    #[cfg(target_os = "linux")]
    pub(crate) fn iouring_submit_wave(
        &self,
        ids_sorted: &[(usize, f32)],
    ) -> std::io::Result<Option<IoUringWave<'_>>> {
        use std::os::unix::io::AsRawFd;

        if self.io_mode != Stage2IoMode::IoUring || ids_sorted.is_empty() {
            return Ok(None);
        }
        let file = match &self.backing {
            Stage2Backing::File(f) => f,
            Stage2Backing::Mmap(_) => return Ok(None),
        };
        let n_s2 = self.meta.n;
        let bpv = self.meta.bytes_per_vec;
        let items: Vec<(usize, f32)> = ids_sorted
            .iter()
            .copied()
            .filter(|&(id, _)| id < n_s2)
            .take(IOURING_WAVE_SIZE)
            .collect();
        if items.is_empty() {
            return Ok(None);
        }
        let n_wave = items.len();
        let fd = io_uring::types::Fd(file.as_raw_fd());
        iouring_with_worker(|worker| {
            if worker.in_flight > 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "io_uring worker already has an in-flight wave on this thread",
                ));
            }
            let need = n_wave * bpv;
            if worker.bufs.len() < need {
                worker.bufs.resize(need, 0u8);
            }
            let base_ptr = worker.bufs.as_mut_ptr();
            {
                let mut sq = worker.ring.submission();
                for (slot, &(id, _)) in items.iter().enumerate() {
                    let ptr = unsafe { base_ptr.add(slot * bpv) };
                    let off = self.row_offset(id);
                    let sqe = io_uring::opcode::Read::new(fd, ptr, bpv as u32)
                        .offset(off)
                        .build()
                        .user_data(slot as u64);
                    // SAFETY: `IoUringWave<'_>` borrows `&self` (keeping `fd` alive), is `!Send`,
                    // and `worker.in_flight > 0` blocks any other use of `worker.bufs` until
                    // `iouring_finish_wave` or `IoUringWave::drop` reaps all `n_wave` CQEs.
                    unsafe {
                        sq.push(&sqe)
                            .expect("io_uring submission queue has capacity >= IOURING_WAVE_SIZE");
                    }
                }
            }
            worker.in_flight += n_wave;
            // Non-blocking submit: kick off NVMe I/O while caller scans Wave-2 clusters.
            loop {
                match worker.ring.submit() {
                    Ok(_) => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        // Leave `worker.in_flight > 0` so `iouring_with_worker` closes and
                        // discards this ring instead of hanging on unsubmitted SQEs or poisoning.
                        return Err(e);
                    }
                }
            }
            Ok(Some(IoUringWave {
                store: self,
                items,
                bpv,
                remaining: n_wave,
                _not_send: std::marker::PhantomData,
            }))
        })
    }

    /// Reap an in-flight [`IoUringWave`] submitted via [`Self::iouring_submit_wave`] and score it.
    #[cfg(target_os = "linux")]
    pub(crate) fn iouring_finish_wave(
        &self,
        query: &[f32],
        mut wave: IoUringWave<'_>,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        use std::os::unix::fs::FileExt;

        debug_assert!(std::ptr::eq(self, wave.store));
        let file = match &wave.store.backing {
            Stage2Backing::File(f) => f,
            Stage2Backing::Mmap(_) => {
                wave.remaining = 0;
                return Ok(Vec::new());
            }
        };
        let n_wave = wave.remaining;
        let bpv = wave.bpv;
        let mut out = Vec::with_capacity(n_wave);
        let mut results = vec![0i32; n_wave];

        iouring_with_worker(|worker| {
            // Reap ALL CQEs before touching `worker.bufs` so no kernel DMA aliases Rust refs.
            let reap_res = reap_all_cqes(worker, n_wave, |slot, r| {
                results[slot] = r;
                wave.remaining = wave.remaining.saturating_sub(1);
            });
            reap_res?;
            for (slot, &(id, prefix_ip)) in wave.items.iter().enumerate() {
                let slice = &mut worker.bufs[slot * bpv..(slot + 1) * bpv];
                if results[slot] != bpv as i32 {
                    file.read_exact_at(slice, wave.store.row_offset(id))?;
                }
                out.push((id, wave.store.score_bytes(query, slice, prefix_ip)));
            }
            Ok(out)
        })
    }

    /// Score arbitrary pairs (without truncating to `k`) using the active Stage-2 backend.
    pub fn score_pairs_all(
        &self,
        query: &[f32],
        pairs: &[(usize, f32)],
    ) -> std::io::Result<Vec<(usize, f32)>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        self.rerank_top_k_with_prefix(query, pairs, pairs.len())
    }
}

#[cfg(target_os = "linux")]
const IOURING_RING_DEPTH: u32 = 512;
#[cfg(target_os = "linux")]
const IOURING_WAVE_SIZE: usize = 256;

#[cfg(target_os = "linux")]
struct IoUringWorker {
    ring: io_uring::IoUring,
    bufs: Vec<u8>,
    in_flight: usize,
}

#[cfg(target_os = "linux")]
thread_local! {
    static STAGE2_IOURING_WORKER: std::cell::RefCell<Option<IoUringWorker>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(target_os = "linux")]
fn iouring_with_worker<R>(
    f: impl FnOnce(&mut IoUringWorker) -> std::io::Result<R>,
) -> std::io::Result<R> {
    STAGE2_IOURING_WORKER.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let ring = io_uring::IoUring::new(IOURING_RING_DEPTH)?;
            *slot = Some(IoUringWorker {
                ring,
                bufs: Vec::new(),
                in_flight: 0,
            });
        }
        let res = f(slot.as_mut().unwrap());
        if res.is_err() {
            if let Some(w) = slot.as_ref() {
                if w.in_flight > 0 {
                    // Tear down the ring first (`ring` is declared before `bufs` in
                    // `IoUringWorker`, so dropping closes the io_uring fd before freeing `bufs`)
                    // and unpoison the thread-local slot for future queries.
                    *slot = None;
                }
            }
        }
        res
    })
}

/// Reap exactly `n_wave` CQEs from `worker.ring`, retrying on `EINTR`/`EAGAIN`/`EBUSY` and
/// keeping `worker.in_flight` synchronized. Must complete before accessing `worker.bufs`.
#[cfg(target_os = "linux")]
fn reap_all_cqes(
    worker: &mut IoUringWorker,
    n_wave: usize,
    mut on_cqe: impl FnMut(usize, i32),
) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < n_wave {
        match worker.ring.submit_and_wait(n_wave - done) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || matches!(e.raw_os_error(), Some(11 | 16)) =>
            {
                std::thread::yield_now();
                continue;
            }
            Err(e) => return Err(e),
        }
        let mut cq = worker.ring.completion();
        for cqe in &mut cq {
            let slot = cqe.user_data() as usize;
            let res = cqe.result();
            worker.in_flight = worker.in_flight.saturating_sub(1);
            done += 1;
            on_cqe(slot, res);
        }
    }
    Ok(())
}

/// Handle for an in-flight non-blocking `io_uring` Stage-2 read wave (`!Send`).
#[cfg(target_os = "linux")]
pub(crate) struct IoUringWave<'a> {
    store: &'a Stage2Store,
    items: Vec<(usize, f32)>,
    bpv: usize,
    remaining: usize,
    _not_send: std::marker::PhantomData<*mut ()>,
}

#[cfg(target_os = "linux")]
impl Drop for IoUringWave<'_> {
    fn drop(&mut self) {
        if self.remaining > 0 {
            let need = self.remaining;
            let _ = iouring_with_worker(|worker| {
                reap_all_cqes(worker, need, |_, _| {
                    self.remaining = self.remaining.saturating_sub(1);
                })
            });
        }
    }
}

fn read_meta_from_file(file: &File, file_bytes: u64) -> std::io::Result<Stage2Meta> {
    use std::io::Read;
    if file_bytes < STAGE2_HEADER_BYTES as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "stage2 file too small",
        ));
    }
    let mut header = [0u8; STAGE2_HEADER_BYTES];
    // Re-open style: seek not needed if we read from start — but File may be at 0.
    let mut f = file.try_clone()?;
    f.seek(std::io::SeekFrom::Start(0))?;
    f.read_exact(&mut header)?;
    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    if magic != STAGE2_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("bad stage2 magic {magic:#x}"),
        ));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != STAGE2_VERSION && version != STAGE2_VERSION_LEGACY && version != STAGE2_VERSION_V3
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unsupported stage2 version {version}"),
        ));
    }
    let n_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let n = usize::try_from(n_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stage2 n {n_u64} exceeds usize"),
        )
    })?;
    let dims = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
    if dims == 0 || dims > crate::rotation::MAX_ROTATION_DIMS {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "stage2 dims {dims} out of allowed bounds [1, {}]",
                crate::rotation::MAX_ROTATION_DIMS
            ),
        ));
    }
    let bits_u = u32::from_le_bytes(header[20..24].try_into().unwrap()) as u8;
    let bits = Stage2Bits::from_u8(bits_u).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("bad stage2 bits {bits_u}"),
        )
    })?;
    let bytes_per_vec = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
    let quant_mode = if version >= STAGE2_VERSION {
        let qm = u32::from_le_bytes(header[28..32].try_into().unwrap());
        Stage2QuantMode::from_u32(qm)
            .unwrap_or_else(|| Stage2QuantMode::from_legacy_header(bits, dims, bytes_per_vec))
    } else {
        Stage2QuantMode::from_legacy_header(bits, dims, bytes_per_vec)
    };
    let stage2_dims = if version >= STAGE2_VERSION {
        let sd = u32::from_le_bytes(header[32..36].try_into().unwrap()) as usize;
        if sd > 0 {
            sd
        } else {
            dims
        }
    } else {
        dims
    };
    if stage2_dims == 0 || stage2_dims > dims {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stage2 stage2_dims {stage2_dims} out of bounds [1, {dims}]"),
        ));
    }
    let raw_expected_bpv = quant_mode.bytes_per_vec(dims, bits);
    let (data_offset, expected_bpv) = if version == STAGE2_VERSION_V3 {
        let off = u32::from_le_bytes(header[36..40].try_into().unwrap()) as usize;
        if off < STAGE2_V3_HEADER_BYTES || !off.is_multiple_of(4096) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad stage2 v3 data_offset {off} (must be >= 4096 and 4 KiB-aligned)"),
            ));
        }
        (off, stage2_v3_aligned_stride(raw_expected_bpv))
    } else {
        (STAGE2_HEADER_BYTES, raw_expected_bpv)
    };
    if bytes_per_vec != expected_bpv {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "stage2 bytes_per_vec {bytes_per_vec} != expected {expected_bpv} for {quant_mode:?}"
            ),
        ));
    }
    let expected = (data_offset as u64)
        .checked_add(n_u64.checked_mul(bytes_per_vec as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "stage2 byte size overflow")
        })?)
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "stage2 file size overflow")
        })?;
    if file_bytes < expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("stage2 size {file_bytes} < expected {expected} (n={n} bpv={bytes_per_vec})"),
        ));
    }
    Ok(Stage2Meta {
        n,
        dims,
        stage2_dims,
        bits,
        quant_mode,
        bytes_per_vec,
        data_offset,
        version,
        ordering: "corpus_row".into(),
    })
}

fn prefault_mmap(mmap: &Mmap) -> std::io::Result<()> {
    let _ = mmap.advise(Advice::WillNeed);
    // Force first-touch so cold query path does not pay page faults.
    let mut acc = 0u64;
    const STRIDE: usize = 4096;
    let bytes: &[u8] = mmap;
    let mut off = 0usize;
    while off < bytes.len() {
        acc = acc.wrapping_add(bytes[off] as u64);
        off += STRIDE;
    }
    if !bytes.is_empty() {
        acc = acc.wrapping_add(*bytes.last().unwrap() as u64);
    }
    std::hint::black_box(acc);
    let _ = mmap.advise(Advice::Random);
    Ok(())
}

#[cfg(target_os = "linux")]
fn fadvise_dontneed(file: &File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // POSIX_FADV_DONTNEED = 4 on Linux.
    const POSIX_FADV_DONTNEED: i32 = 4;
    let rc = unsafe { libc_posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
    if rc != 0 {
        return Err(std::io::Error::from_raw_os_error(rc));
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "linux")))]
fn fadvise_dontneed(_file: &File) -> std::io::Result<()> {
    // macOS / BSD do not export posix_fadvise(2).
    Ok(())
}

#[cfg(target_os = "linux")]
unsafe fn libc_posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32 {
    // Avoid adding a libc crate dep: declare the symbol we need.
    extern "C" {
        fn posix_fadvise(
            fd: std::os::raw::c_int,
            offset: std::os::raw::c_long,
            len: std::os::raw::c_long,
            advice: std::os::raw::c_int,
        ) -> std::os::raw::c_int;
    }
    posix_fadvise(fd, offset as _, len as _, advice)
}

pub fn encode_row(
    v: &[f32],
    quant_mode: Stage2QuantMode,
    bits: Stage2Bits,
    dims: usize,
    out: &mut [u8],
) {
    debug_assert_eq!(v.len(), dims);
    debug_assert_eq!(out.len(), quant_mode.bytes_per_vec(dims, bits));
    let start = if quant_mode.residual_encoding() {
        MRL_PREFIX_DIMS
    } else {
        0
    };
    let enc_dims = quant_mode.residual_dims(dims);
    let tail = &v[start..start + enc_dims];
    if bits == Stage2Bits::Bit8 {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &x in tail {
            min_v = min_v.min(x);
            max_v = max_v.max(x);
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }
        let range = (max_v - min_v).max(0.0);
        let scale = if range < 1e-12 { 0.0 } else { range / 255.0 };
        let min_f16 = f16::from_f32(min_v);
        let scale_f16 = f16::from_f32(scale);
        let min_q = min_f16.to_f32();
        let scale_q = scale_f16.to_f32();
        let inv = if scale_q > 0.0 { 1.0 / scale_q } else { 0.0 };
        out[0..2].copy_from_slice(&min_f16.to_le_bytes());
        out[2..4].copy_from_slice(&scale_f16.to_le_bytes());
        let codes = &mut out[4..4 + enc_dims];
        for (dst, &x) in codes.iter_mut().zip(tail.iter()) {
            *dst = ((x - min_q) * inv).round().clamp(0.0, 255.0) as u8;
        }
        return;
    }
    let half = bits.half_levels();
    let max_code = bits.max_code();
    let mut max_abs = 0.0f32;
    for &x in tail {
        max_abs = max_abs.max(x.abs());
    }
    let scale = if max_abs < 1e-12 { 0.0 } else { max_abs / half };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    out[0..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
    let codes = &mut out[2..];
    codes.fill(0);
    match bits {
        Stage2Bits::Bit4 => {
            for i in 0..enc_dims {
                let c = ((tail[i] * inv) + half).round().clamp(0.0, max_code as f32) as u8;
                let bi = i / 2;
                if i % 2 == 0 {
                    codes[bi] = c & 0x0f;
                } else {
                    codes[bi] |= (c & 0x0f) << 4;
                }
            }
        }
        Stage2Bits::Bit2 => {
            for i in 0..enc_dims {
                let c = ((tail[i] * inv) + half).round().clamp(0.0, max_code as f32) as u8;
                let bi = i / 4;
                let shift = (i % 4) * 2;
                codes[bi] |= (c & 0x03) << shift;
            }
        }
        Stage2Bits::Bit8 => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn score_mmap_monomorphic(
    mmap: &[u8],
    pairs: &[(usize, f32)],
    n: usize,
    data_offset: usize,
    bpv: usize,
    q_eff: &[f32],
    qsum: f32,
    mode: Stage2QuantMode,
    bits: Stage2Bits,
) -> Vec<(usize, f32)> {
    match (mode, bits) {
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit8) => pairs
            .par_iter()
            .filter(|&&(id, _)| id < n)
            .map(|&(id, _)| {
                let start = data_offset + id * bpv;
                let bytes = &mmap[start..start + bpv];
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                (
                    id,
                    score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum),
                )
            })
            .collect(),
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit4) => {
            let half = Stage2Bits::Bit4.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, _)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        score_bit4_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit2) => {
            let half = Stage2Bits::Bit2.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, _)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        score_bit2_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
        (Stage2QuantMode::Residual4Bit, Stage2Bits::Bit8)
        | (Stage2QuantMode::Residual2Bit, Stage2Bits::Bit8) => pairs
            .par_iter()
            .filter(|&&(id, _)| id < n)
            .map(|&(id, prefix_ip)| {
                let start = data_offset + id * bpv;
                let bytes = &mmap[start..start + bpv];
                let min_val = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                let scale = f16::from_le_bytes([bytes[2], bytes[3]]).to_f32();
                (
                    id,
                    prefix_ip + score_bit8_with_qsum(q_eff, &bytes[4..], min_val, scale, qsum),
                )
            })
            .collect(),
        (Stage2QuantMode::Residual4Bit, _) => {
            let half = Stage2Bits::Bit4.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, prefix_ip)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        prefix_ip + score_bit4_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
        (Stage2QuantMode::Residual2Bit, _) => {
            let half = Stage2Bits::Bit2.half_levels();
            pairs
                .par_iter()
                .filter(|&&(id, _)| id < n)
                .map(|&(id, prefix_ip)| {
                    let start = data_offset + id * bpv;
                    let bytes = &mmap[start..start + bpv];
                    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                    (
                        id,
                        prefix_ip + score_bit2_with_qsum(q_eff, &bytes[2..], scale, half, qsum),
                    )
                })
                .collect()
        }
    }
}

/// Maximum skipped-row gap between consecutive sorted candidate IDs that will be
/// coalesced into a single `read_exact_at` syscall.
const COALESCE_MAX_GAP_ROWS: usize = 2;
/// Maximum byte span for a single coalesced `read_exact_at` syscall (64 KiB).
const COALESCE_MAX_SPAN_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy)]
struct ReadSpan {
    start_row: usize,
    byte_len: usize,
    start_idx: usize,
    end_idx: usize,
}

/// Coalesce a sorted slice of `(row_id, prefix_ip)` pairs into contiguous `ReadSpan`s.
fn coalesce_sorted_spans(order: &[(usize, f32)], bpv: usize) -> Vec<ReadSpan> {
    if order.is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::with_capacity(order.len());
    let mut start_idx = 0usize;
    let mut start_row = order[0].0;
    let mut prev_row = start_row;

    for (i, &(row, _)) in order.iter().enumerate().skip(1) {
        let gap = row.saturating_sub(prev_row);
        let new_rows = row - start_row + 1;
        let new_bytes = new_rows.saturating_mul(bpv);
        if gap <= COALESCE_MAX_GAP_ROWS + 1 && new_bytes <= COALESCE_MAX_SPAN_BYTES {
            prev_row = row;
        } else {
            spans.push(ReadSpan {
                start_row,
                byte_len: (prev_row - start_row + 1) * bpv,
                start_idx,
                end_idx: i,
            });
            start_idx = i;
            start_row = row;
            prev_row = row;
        }
    }
    spans.push(ReadSpan {
        start_row,
        byte_len: (prev_row - start_row + 1) * bpv,
        start_idx,
        end_idx: order.len(),
    });
    spans
}

#[allow(clippy::too_many_arguments)]
fn score_pread_spans<F>(
    file: &File,
    order: &[(usize, f32)],
    spans: &[ReadSpan],
    data_offset: usize,
    bpv: usize,
    score_row: F,
) -> std::io::Result<Vec<(usize, f32)>>
where
    F: Fn(&[u8], f32) -> f32 + Sync,
{
    use std::os::unix::fs::FileExt;
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    // 1T sequential fast path (or single coalesced span): avoid Rayon dispatch overhead.
    if rayon::current_num_threads() <= 1 || spans.len() <= 1 {
        let mut buf = Vec::new();
        let mut out = Vec::with_capacity(order.len());
        for span in spans {
            if buf.len() < span.byte_len {
                buf.resize(span.byte_len, 0u8);
            }
            let off = (data_offset + span.start_row * bpv) as u64;
            file.read_exact_at(&mut buf[..span.byte_len], off)?;
            for &(id, prefix_ip) in &order[span.start_idx..span.end_idx] {
                let rel = (id - span.start_row) * bpv;
                out.push((id, score_row(&buf[rel..rel + bpv], prefix_ip)));
            }
        }
        return Ok(out);
    }

    let chunks: Vec<Vec<(usize, f32)>> = spans
        .par_iter()
        .try_fold(
            || (Vec::<u8>::new(), Vec::<(usize, f32)>::new()),
            |(mut buf, mut local), span| -> std::io::Result<_> {
                if buf.len() < span.byte_len {
                    buf.resize(span.byte_len, 0u8);
                }
                let off = (data_offset + span.start_row * bpv) as u64;
                file.read_exact_at(&mut buf[..span.byte_len], off)?;
                for &(id, prefix_ip) in &order[span.start_idx..span.end_idx] {
                    let rel = (id - span.start_row) * bpv;
                    local.push((id, score_row(&buf[rel..rel + bpv], prefix_ip)));
                }
                Ok((buf, local))
            },
        )
        .map(|res| res.map(|(_, local)| local))
        .collect::<std::io::Result<Vec<_>>>()?;

    let mut out = Vec::with_capacity(order.len());
    for mut chunk in chunks {
        out.append(&mut chunk);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn score_pread_monomorphic(
    file: &File,
    order: &[(usize, f32)],
    data_offset: usize,
    bpv: usize,
    q_eff: &[f32],
    qsum: f32,
    mode: Stage2QuantMode,
    bits: Stage2Bits,
) -> std::io::Result<Vec<(usize, f32)>> {
    let spans = coalesce_sorted_spans(order, bpv);
    match (mode, bits) {
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit8) => {
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, _| {
                let min_val = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                let scale = f16::from_le_bytes([buf[2], buf[3]]).to_f32();
                score_bit8_with_qsum(q_eff, &buf[4..], min_val, scale, qsum)
            })
        }
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit4) => {
            let half = Stage2Bits::Bit4.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, _| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                score_bit4_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
        (Stage2QuantMode::Full4Bit, Stage2Bits::Bit2) => {
            let half = Stage2Bits::Bit2.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, _| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                score_bit2_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
        (Stage2QuantMode::Residual4Bit, Stage2Bits::Bit8)
        | (Stage2QuantMode::Residual2Bit, Stage2Bits::Bit8) => {
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, prefix_ip| {
                let min_val = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                let scale = f16::from_le_bytes([buf[2], buf[3]]).to_f32();
                prefix_ip + score_bit8_with_qsum(q_eff, &buf[4..], min_val, scale, qsum)
            })
        }
        (Stage2QuantMode::Residual4Bit, _) => {
            let half = Stage2Bits::Bit4.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, prefix_ip| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                prefix_ip + score_bit4_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
        (Stage2QuantMode::Residual2Bit, _) => {
            let half = Stage2Bits::Bit2.half_levels();
            score_pread_spans(file, order, &spans, data_offset, bpv, |buf, prefix_ip| {
                let scale = f16::from_le_bytes([buf[0], buf[1]]).to_f32();
                prefix_ip + score_bit2_with_qsum(q_eff, &buf[2..], scale, half, qsum)
            })
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_u8_neon(query: &[f32], codes: &[u8]) -> f32 {
    use std::arch::aarch64::*;
    let len = query.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let qp = query.as_ptr();
    let cp = codes.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let b16 = vld1q_u8(cp.add(i));
        let lo8 = vmovl_u8(vget_low_u8(b16));
        let hi8 = vmovl_high_u8(b16);
        let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo8)));
        let f1 = vcvtq_f32_u32(vmovl_high_u16(lo8));
        let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi8)));
        let f3 = vcvtq_f32_u32(vmovl_high_u16(hi8));
        acc0 = vfmaq_f32(acc0, vld1q_f32(qp.add(i)), f0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(qp.add(i + 4)), f1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(qp.add(i + 8)), f2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(qp.add(i + 12)), f3);
        i += 16;
    }
    let sum4 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut acc = vaddvq_f32(sum4);
    while i < len {
        acc += *qp.add(i) * (*cp.add(i) as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_u8_avx2(query: &[f32], codes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = query.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let qp = query.as_ptr();
    let cp = codes.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let b0 = _mm_loadl_epi64(cp.add(i) as *const __m128i);
        let b1 = _mm_loadl_epi64(cp.add(i + 8) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), f0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), f1, acc1);
        i += 16;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum);
    let lo = _mm256_castps256_ps128(sum);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    while i < len {
        acc += *qp.add(i) * (*cp.add(i) as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_u8_avx512(query: &[f32], codes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let len = query.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let qp = query.as_ptr();
    let cp = codes.as_ptr();
    let mut i = 0usize;
    while i + 32 <= len {
        let b0 = _mm_loadu_si128(cp.add(i) as *const __m128i);
        let b1 = _mm_loadu_si128(cp.add(i + 16) as *const __m128i);
        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b0));
        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b1));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(i)), f0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(i + 16)), f1, acc1);
        i += 32;
    }
    if i + 16 <= len {
        let b0 = _mm_loadu_si128(cp.add(i) as *const __m128i);
        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b0));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(i)), f0, acc0);
        i += 16;
    }
    let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < len {
        acc += *qp.add(i) * (*cp.add(i) as f32);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit8SimdKind {
    Avx512,
    Avx2Fma,
    Scalar,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn bit8_simd_kind() -> Bit8SimdKind {
    static KIND: std::sync::OnceLock<Bit8SimdKind> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| {
        if is_x86_feature_detected!("avx512f") {
            Bit8SimdKind::Avx512
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            Bit8SimdKind::Avx2Fma
        } else {
            Bit8SimdKind::Scalar
        }
    })
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline]
fn dot_f32_u8_scalar(query: &[f32], codes: &[u8]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let chunks = query.len() / 4;
    for i in 0..chunks {
        let j = i * 4;
        acc0 += query[j] * (codes[j] as f32);
        acc1 += query[j + 1] * (codes[j + 1] as f32);
        acc2 += query[j + 2] * (codes[j + 2] as f32);
        acc3 += query[j + 3] * (codes[j + 3] as f32);
    }
    let mut acc = (acc0 + acc1) + (acc2 + acc3);
    for j in (chunks * 4)..query.len() {
        acc += query[j] * (codes[j] as f32);
    }
    acc
}

/// Asymmetric Int8 dot-product score (`min_val * qsum + scale * dot(query, codes)`).
///
/// Dispatches via a process-wide [`std::sync::OnceLock`] to AVX-512 (`avx512f`),
/// AVX2+FMA, NEON (`aarch64`), or scalar fallback. Note that 32-lane AVX-512 FMA
/// reduction order may differ from 16-lane AVX2 or 4-lane scalar by `< 1e-5`
/// relative FP32 rounding error.
#[inline]
fn score_bit8_with_qsum(query: &[f32], codes: &[u8], min_val: f32, scale: f32, qsum: f32) -> f32 {
    debug_assert!(codes.len() >= query.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        let acc = unsafe { dot_f32_u8_neon(query, codes) };
        min_val * qsum + scale * acc
    }
    #[cfg(target_arch = "x86_64")]
    {
        let acc = match bit8_simd_kind() {
            Bit8SimdKind::Avx512 => {
                // SAFETY: runtime-detected `avx512f` cached via `OnceLock`.
                unsafe { dot_f32_u8_avx512(query, codes) }
            }
            Bit8SimdKind::Avx2Fma => {
                // SAFETY: runtime-detected `avx2` + `fma` cached via `OnceLock`.
                unsafe { dot_f32_u8_avx2(query, codes) }
            }
            Bit8SimdKind::Scalar => dot_f32_u8_scalar(query, codes),
        };
        min_val * qsum + scale * acc
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let acc = dot_f32_u8_scalar(query, codes);
        min_val * qsum + scale * acc
    }
}

#[inline]
fn score_bit4_with_qsum(query: &[f32], codes: &[u8], scale: f32, half: f32, qsum: f32) -> f32 {
    let dims = query.len();
    let mut acc = 0.0f32;
    let n_full = dims / 2;
    for i in 0..n_full {
        let b = codes[i];
        let c0 = (b & 0x0f) as f32;
        let c1 = ((b >> 4) & 0x0f) as f32;
        let j = i * 2;
        acc += query[j] * c0 + query[j + 1] * c1;
    }
    if dims % 2 == 1 {
        let j = dims - 1;
        let c0 = (codes[n_full] & 0x0f) as f32;
        acc += query[j] * c0;
    }
    scale * (acc - half * qsum)
}

#[inline]
fn score_bit2_with_qsum(query: &[f32], codes: &[u8], scale: f32, half: f32, qsum: f32) -> f32 {
    let dims = query.len();
    let mut acc = 0.0f32;
    for i in 0..dims {
        let b = codes[i / 4];
        let shift = (i % 4) * 2;
        let c = ((b >> shift) & 0x03) as f32;
        acc += query[i] * c;
    }
    scale * (acc - half * qsum)
}

/// Direct raw-`f16` Stage-2 reranker backed by a headerless corpus file
/// (`n × dims × 2` bytes of little-endian `f16`, e.g. `corpus.f16`).
///
/// Uses `ParallelPread` (sorted-ID `pread` via `rayon`) for `0 GiB` extra RAM.
pub struct Stage2Fp16Store {
    file: File,
    n: usize,
    dims: usize,
    bytes_per_vec: usize,
    file_bytes: u64,
}

impl Stage2Fp16Store {
    pub fn open(path: impl AsRef<Path>, dims: usize) -> std::io::Result<Self> {
        let file = File::open(path.as_ref())?;
        let file_bytes = file.metadata()?.len();
        let bytes_per_vec = dims * 2;
        if bytes_per_vec == 0 || !file_bytes.is_multiple_of(bytes_per_vec as u64) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("raw f16 size {file_bytes} not a multiple of {bytes_per_vec}"),
            ));
        }
        let n = (file_bytes / bytes_per_vec as u64) as usize;
        Ok(Self {
            file,
            n,
            dims,
            bytes_per_vec,
            file_bytes,
        })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn bytes_per_vec(&self) -> usize {
        self.bytes_per_vec
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn drop_page_cache(&self) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            fadvise_dontneed(&self.file)?;
        }
        Ok(())
    }

    /// Score `ids` via sorted-ID parallel `pread` against raw `f16` rows and return top-`k`.
    pub fn rerank_top_k(
        &self,
        query: &[f32],
        ids: &[usize],
        k: usize,
    ) -> std::io::Result<Vec<(usize, f32)>> {
        use std::os::unix::fs::FileExt;
        let k = k.min(ids.len()).max(1);
        let bpv = self.bytes_per_vec;
        let dims = self.dims;
        let n = self.n;
        let mut order: Vec<usize> = ids.iter().copied().filter(|&id| id < n).collect();
        order.sort_unstable();
        let mut scored: Vec<(usize, f32)> = if rayon::current_num_threads() <= 1 {
            let mut buf = vec![0u8; bpv];
            let mut out = Vec::with_capacity(order.len());
            for id in order {
                self.file.read_exact_at(&mut buf, id as u64 * bpv as u64)?;
                let mut dot = 0.0f32;
                for d in 0..dims {
                    let bits = u16::from_le_bytes([buf[d * 2], buf[d * 2 + 1]]);
                    dot += query[d] * f16::from_bits(bits).to_f32();
                }
                out.push((id, dot));
            }
            out
        } else {
            order
                .par_iter()
                .map_init(
                    || vec![0u8; bpv],
                    |buf, &id| -> std::io::Result<(usize, f32)> {
                        self.file.read_exact_at(buf, id as u64 * bpv as u64)?;
                        let mut dot = 0.0f32;
                        for d in 0..dims {
                            let bits = u16::from_le_bytes([buf[d * 2], buf[d * 2 + 1]]);
                            dot += query[d] * f16::from_bits(bits).to_f32();
                        }
                        Ok((id, dot))
                    },
                )
                .collect::<std::io::Result<Vec<_>>>()?
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(scored)
    }
}

/// Disk overhead helpers for reports.
pub fn stage2_overhead_bytes(n: usize, quant_mode: Stage2QuantMode, dims: usize) -> (usize, f64) {
    let bpv = quant_mode.bytes_per_vec(dims, quant_mode.bits());
    let total = STAGE2_HEADER_BYTES + n * bpv;
    (bpv, total as f64 / (1024.0 * 1024.0))
}

pub fn stage2_overhead_bytes_bits(n: usize, bits: Stage2Bits, dims: usize) -> (usize, f64) {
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
        let top = store
            .rerank_top_k(&q, &(0..8).collect::<Vec<_>>(), 1)
            .unwrap();
        assert_eq!(top[0].0, 3);
        assert!(top[0].1 > 0.5, "score={}", top[0].1);
    }

    #[test]
    fn bit2_bytes_per_vec() {
        assert_eq!(Stage2Bits::Bit2.bytes_per_vec(768), 2 + 192);
        assert_eq!(Stage2Bits::Bit4.bytes_per_vec(768), 2 + 384);
        assert_eq!(Stage2Bits::Bit8.bytes_per_vec(768), 4 + 768);
    }

    #[test]
    fn bit8_roundtrip_and_bit_exact_across_io_modes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2_int8.bin");
        let rows: Vec<Vec<f32>> = (0..64)
            .map(|r| {
                (0..EMBED_DIMS_768)
                    .map(|d| (((r * 31 + d * 17) % 1000) as f32 / 500.0) - 1.0)
                    .collect()
            })
            .collect();
        Stage2Store::build_from_f32(
            &path,
            |i| rows[i].as_slice(),
            64,
            EMBED_DIMS_768,
            Stage2Bits::Bit8,
        )
        .unwrap();
        let q = &rows[19];
        let ids: Vec<usize> = (0..64).collect();
        let modes = [
            Stage2IoMode::Mmap,
            Stage2IoMode::MmapPrefault,
            Stage2IoMode::ParallelPread,
            Stage2IoMode::IoUring,
        ];
        let mut baselines: Option<Vec<(usize, f32)>> = None;
        for mode in modes {
            let store = Stage2Store::open_with_mode(&path, mode, 0).unwrap();
            assert_eq!(store.io_mode(), mode);
            assert_eq!(store.meta().bits, Stage2Bits::Bit8);
            assert_eq!(store.bytes_per_vec(), 772);
            let top = store.rerank_top_k(q, &ids, 16).unwrap();
            assert_eq!(top[0].0, 19, "self-match must rank #1 under {mode:?}");
            let exact_self: f32 = q.iter().map(|x| x * x).sum();
            assert!(
                (top[0].1 - exact_self).abs() / exact_self < 0.01,
                "bit8 score {} too far from exact {}",
                top[0].1,
                exact_self
            );
            if let Some(ref base) = baselines {
                assert_eq!(top.len(), base.len());
                for (a, b) in top.iter().zip(base.iter()) {
                    assert_eq!(a.0, b.0, "id mismatch under {mode:?}");
                    assert_eq!(
                        a.1.to_bits(),
                        b.1.to_bits(),
                        "score bits mismatch under {mode:?}: {} vs {}",
                        a.1,
                        b.1
                    );
                }
            } else {
                baselines = Some(top);
            }
        }
    }

    #[test]
    fn stage2_dims_512_int8_roundtrip_and_full_query_scoring() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2_int8_512.bin");
        let rows: Vec<Vec<f32>> = (0..32)
            .map(|r| {
                (0..EMBED_DIMS_768)
                    .map(|d| {
                        if d < 512 {
                            (((r * 29 + d * 13) % 700) as f32 / 350.0) - 1.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        Stage2Store::build_from_f32_with_dims(
            &path,
            |i| rows[i].as_slice(),
            32,
            EMBED_DIMS_768,
            Some(512),
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .unwrap();

        let store = Stage2Store::open_with_mode(&path, Stage2IoMode::ParallelPread, 0).unwrap();
        assert_eq!(store.stage2_dims(), 512);
        assert_eq!(store.meta().stage2_dims, 512);
        assert_eq!(store.bytes_per_vec(), 516);
        let ids: Vec<usize> = (0..32).collect();
        // Pass full 768-d query; Stage2Store auto-slices &query[..512]
        let top = store.rerank_top_k(&rows[11], &ids, 5).unwrap();
        assert_eq!(top[0].0, 11);

        // Out-of-range stage2_dims must be rejected
        assert!(Stage2Store::build_from_f32_with_dims(
            dir.path().join("bad_lo.bin"),
            |i| rows[i].as_slice(),
            32,
            EMBED_DIMS_768,
            Some(32),
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .is_err());
        assert!(Stage2Store::build_from_f32_with_dims(
            dir.path().join("bad_hi.bin"),
            |i| rows[i].as_slice(),
            32,
            EMBED_DIMS_768,
            Some(1024),
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .is_err());
    }

    #[test]
    fn fp16_store_roundtrip_prefers_matching_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.f16");
        let rows: Vec<Vec<f32>> = (0..16)
            .map(|r| {
                (0..EMBED_DIMS_768)
                    .map(|d| (((r * 23 + d * 13) % 500) as f32 / 250.0) - 1.0)
                    .collect()
            })
            .collect();
        let mut raw = Vec::with_capacity(16 * EMBED_DIMS_768 * 2);
        for row in &rows {
            for &x in row {
                raw.extend_from_slice(&f16::from_f32(x).to_le_bytes());
            }
        }
        std::fs::write(&path, &raw).unwrap();
        let store = Stage2Fp16Store::open(&path, EMBED_DIMS_768).unwrap();
        assert_eq!(store.n(), 16);
        assert_eq!(store.bytes_per_vec(), 1536);
        let ids: Vec<usize> = (0..16).collect();
        let top = store.rerank_top_k(&rows[7], &ids, 5).unwrap();
        assert_eq!(top[0].0, 7);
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

    #[test]
    fn bit_exact_scores_across_io_modes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2.bin");
        let rows: Vec<Vec<f32>> = (0..64).map(unit_vec).collect();
        Stage2Store::build_from_f32(
            &path,
            |i| rows[i].as_slice(),
            64,
            EMBED_DIMS_768,
            Stage2Bits::Bit4,
        )
        .unwrap();
        let q = unit_vec(17);
        let ids: Vec<usize> = (0..64).collect();
        let modes = [
            Stage2IoMode::Mmap,
            Stage2IoMode::MmapPrefault,
            Stage2IoMode::ParallelPread,
            Stage2IoMode::IoUring,
        ];
        let mut baselines: Option<Vec<(usize, f32)>> = None;
        for mode in modes {
            let store = Stage2Store::open_with_mode(&path, mode, 0).unwrap();
            assert_eq!(store.io_mode(), mode);
            let top = store.rerank_top_k(&q, &ids, 16).unwrap();
            if let Some(ref base) = baselines {
                assert_eq!(top.len(), base.len());
                for (a, b) in top.iter().zip(base.iter()) {
                    assert_eq!(a.0, b.0, "id mismatch under {mode:?}");
                    assert_eq!(
                        a.1.to_bits(),
                        b.1.to_bits(),
                        "score bits mismatch under {mode:?}: {} vs {}",
                        a.1,
                        b.1
                    );
                }
            } else {
                baselines = Some(top);
            }
        }
    }

    #[test]
    fn auto_resolves_by_file_size() {
        assert_eq!(
            Stage2Store::resolve_mode(Stage2IoMode::Auto, 100, 2 << 30),
            Stage2IoMode::MmapPrefault
        );
        assert_eq!(
            Stage2Store::resolve_mode(Stage2IoMode::Auto, (2 << 30) + 1, 2 << 30),
            Stage2IoMode::ParallelPread
        );
    }

    #[test]
    fn residual_bytes_per_vec() {
        assert_eq!(
            Stage2QuantMode::Residual4Bit.bytes_per_vec(768, Stage2Bits::Bit4),
            354
        );
        assert_eq!(
            Stage2QuantMode::Residual2Bit.bytes_per_vec(768, Stage2Bits::Bit2),
            178
        );
        assert!(Stage2QuantMode::Residual4Bit.bytes_per_vec(768, Stage2Bits::Bit4) <= 356);
    }

    #[test]
    fn residual_bit_exact_across_io_modes() {
        for mode_q in [Stage2QuantMode::Residual4Bit, Stage2QuantMode::Residual2Bit] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("s2_res.bin");
            let rows: Vec<Vec<f32>> = (0..64).map(unit_vec).collect();
            Stage2Store::build_from_f32_quant(
                &path,
                |i| rows[i].as_slice(),
                64,
                EMBED_DIMS_768,
                mode_q,
            )
            .unwrap();
            let q = unit_vec(17);
            let pairs: Vec<(usize, f32)> = (0..64).map(|i| (i, 0.123 * i as f32)).collect();
            let io_modes = [
                Stage2IoMode::Mmap,
                Stage2IoMode::MmapPrefault,
                Stage2IoMode::ParallelPread,
            ];
            let mut baselines: Option<Vec<(usize, f32)>> = None;
            for io in io_modes {
                let store = Stage2Store::open_with_mode(&path, io, 0).unwrap();
                assert_eq!(store.meta().quant_mode, mode_q);
                let top = store.rerank_top_k_with_prefix(&q, &pairs, 16).unwrap();
                if let Some(ref base) = baselines {
                    assert_eq!(top.len(), base.len());
                    for (a, b) in top.iter().zip(base.iter()) {
                        assert_eq!(a.0, b.0, "id mismatch {mode_q:?}/{io:?}");
                        assert_eq!(
                            a.1.to_bits(),
                            b.1.to_bits(),
                            "score bits mismatch {mode_q:?}/{io:?}"
                        );
                    }
                } else {
                    baselines = Some(top);
                }
            }
        }
    }

    #[test]
    fn append_rows_overwrites_orphaned_trailing_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s2_append_seek.bin");
        let rows: Vec<Vec<f32>> = (0..20).map(unit_vec).collect();
        Stage2Store::build_from_f32(
            &path,
            |i| rows[i].as_slice(),
            16,
            EMBED_DIMS_768,
            Stage2Bits::Bit8,
        )
        .unwrap();

        // Simulate a crash mid-append that left 200 garbage bytes past `64 + 16 * bpv`
        // without updating header `n`.
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(&[0xABu8; 200]).unwrap();
            f.sync_all().unwrap();
        }

        let mut store = Stage2Store::open(&path).unwrap();
        assert_eq!(store.meta().n, 16);
        store
            .append_rows(|i| rows[16 + i].as_slice(), 4, Stage2Bits::Bit8)
            .unwrap();
        assert_eq!(store.meta().n, 20);

        let expected_len = STAGE2_HEADER_BYTES as u64 + 20 * store.meta().bytes_per_vec as u64;
        assert_eq!(std::fs::metadata(&path).unwrap().len(), expected_len);

        // Every newly appended row must score ~1.0 against itself (no offset shift).
        for idx in 16..20 {
            let top = store
                .rerank_top_k(&rows[idx], &(0..20).collect::<Vec<_>>(), 1)
                .unwrap();
            assert_eq!(top[0].0, idx, "row {idx} misaligned after append");
            assert!(
                (top[0].1 - 1.0).abs() < 0.03,
                "row {idx} score={} expected ~1.0",
                top[0].1
            );
        }
    }

    #[test]
    fn stage2_v3_page_aligned_zero_split_reads_and_parity() {
        let dir = tempfile::tempdir().unwrap();
        let path_builder = dir.path().join("s2_v3_build.bin");
        let path_writer = dir.path().join("s2_v3_writer.bin");
        let n = 40;
        let dims = STAGE2_V3_BIT8_512B_DIMS; // 508 dims + 4B header = exact 512 B/vec (8 per 4 KiB page)
        let rows: Vec<Vec<f32>> = (0..n + 8)
            .map(|i| {
                let mut v = unit_vec(i);
                v.truncate(dims);
                let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                for x in &mut v {
                    *x /= norm;
                }
                v
            })
            .collect();

        // Build via Stage2Store::build_from_f32_v3_aligned
        let store = Stage2Store::build_from_f32_v3_aligned(
            &path_builder,
            |i| rows[i].as_slice(),
            n,
            dims,
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .unwrap();
        assert_eq!(store.meta().version, STAGE2_VERSION_V3);
        assert_eq!(store.meta().data_offset, STAGE2_V3_HEADER_BYTES);
        assert_eq!(store.meta().bytes_per_vec, 512);
        assert!(store.meta().is_page_aligned());

        // Verify zero rows cross a 4 KiB page boundary.
        for r in 0..n {
            let start = store.row_offset(r);
            let end = start + store.meta().bytes_per_vec as u64 - 1;
            assert_eq!(start / 4096, end / 4096, "row {r} crossed 4 KiB page");
        }

        // Build identical file via streaming Stage2Writer::create_v3_aligned
        let mut flat = Vec::with_capacity(n * dims);
        for row in &rows[..n] {
            flat.extend_from_slice(row);
        }
        let mut writer = Stage2Writer::create_v3_aligned(
            &path_writer,
            n,
            dims,
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .unwrap();
        writer.write_batch(&flat, n, dims).unwrap();
        let wmeta = writer.finish().unwrap();
        assert_eq!(wmeta.version, STAGE2_VERSION_V3);
        assert_eq!(wmeta.bytes_per_vec, 512);
        assert_eq!(
            std::fs::read(&path_builder).unwrap(),
            std::fs::read(&path_writer).unwrap(),
            "Stage2Store and Stage2Writer v3 outputs must be byte-identical"
        );

        // Verify Mmap vs ParallelPread bit-exact parity
        let s_mmap = Stage2Store::open_with_mode(&path_builder, Stage2IoMode::Mmap, 0).unwrap();
        let s_pread =
            Stage2Store::open_with_mode(&path_builder, Stage2IoMode::ParallelPread, 0).unwrap();
        let ids: Vec<usize> = (0..n).collect();
        let q = &rows[7];
        let r_mmap = s_mmap.rerank_top_k(q, &ids, 10).unwrap();
        let r_pread = s_pread.rerank_top_k(q, &ids, 10).unwrap();
        assert_eq!(r_mmap[0].0, 7);
        assert!((r_mmap[0].1 - 1.0).abs() < 0.02);
        assert_eq!(r_mmap.len(), r_pread.len());
        for (a, b) in r_mmap.iter().zip(&r_pread) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }

        // Verify append_rows preserves 4 KiB alignment and exact scoring
        let mut s_mut =
            Stage2Store::open_with_mode(&path_builder, Stage2IoMode::ParallelPread, 0).unwrap();
        s_mut
            .append_rows(|i| rows[n + i].as_slice(), 8, Stage2Bits::Bit8)
            .unwrap();
        assert_eq!(s_mut.meta().n, n + 8);
        assert_eq!(
            std::fs::metadata(&path_builder).unwrap().len(),
            STAGE2_V3_HEADER_BYTES as u64 + ((n + 8) * 512) as u64
        );
        let top_new = s_mut
            .rerank_top_k(&rows[n + 5], &(0..n + 8).collect::<Vec<_>>(), 1)
            .unwrap();
        assert_eq!(top_new[0].0, n + 5);
        assert!((top_new[0].1 - 1.0).abs() < 0.02);
    }

    #[test]
    fn bit8_simd_matches_scalar_across_aligned_and_unaligned_dims() {
        for dims in [64usize, 256, 384, 508, 512, 640, 768, 773] {
            let q: Vec<f32> = (0..dims)
                .map(|i| (((i * 37 + 11) % 997) as f32 / 498.5) - 1.0)
                .collect();
            let codes: Vec<u8> = (0..dims).map(|i| ((i * 73 + 19) % 256) as u8).collect();
            let qsum: f32 = q.iter().copied().sum();
            let min_val = -0.35f32;
            let scale = 0.0028f32;

            let ref_dot = dot_f32_u8_scalar(&q, &codes);
            let ref_score = min_val * qsum + scale * ref_dot;
            let dispatched = score_bit8_with_qsum(&q, &codes, min_val, scale, qsum);
            let tol = 1e-5 * ref_score.abs().max(1.0);
            assert!(
                (dispatched - ref_score).abs() <= tol,
                "dims={dims}: dispatched={dispatched} ref={ref_score} diff={}",
                (dispatched - ref_score).abs()
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    let avx2 = unsafe { dot_f32_u8_avx2(&q, &codes) };
                    let dtol = 1e-5 * ref_dot.abs().max(1.0);
                    assert!(
                        (avx2 - ref_dot).abs() <= dtol,
                        "dims={dims}: avx2={avx2} scalar={ref_dot}"
                    );
                }
                if is_x86_feature_detected!("avx512f") {
                    let avx512 = unsafe { dot_f32_u8_avx512(&q, &codes) };
                    let dtol = 1e-5 * ref_dot.abs().max(1.0);
                    assert!(
                        (avx512 - ref_dot).abs() <= dtol,
                        "dims={dims}: avx512={avx512} scalar={ref_dot}"
                    );
                }
            }
        }
    }
}
