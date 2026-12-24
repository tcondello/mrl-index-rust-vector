//! Binary length-prefixed passage store: `passages.bin` + packed `passages.idx`.
//!
//! ## v2 layout (Step 5)
//! Record header (28 B):
//!   `[id: u64, timestamp: u32, source: u32, text_len: u32, meta_len: u32,
//!     token_len: u16, flags: u16]`
//! Payload: `text_bytes[text_len]` + `meta_bytes[meta_len]` + `tokens[token_len] as u16 LE`.
//!
//! `PassageIndexEntry` (24 B) stores text + optional token span offsets so
//! `fetch_tokens_many` can read compact `u16` IDs without touching UTF-8, while
//! `fetch_many` / `fetch_text` still serve raw text for the final `top_k` hits.
//!
//! ## Opt-in text codecs (Exp05 Zstd-dict / Exp FSST)
//! When `manifest.json` has `passages_zstd: true` (or `codec: "zstd_dict_*"`),
//! UTF-8 text payloads use a shared Zstd dictionary (`zstd.dict`), optionally
//! packed into ~4 KiB chunks.
//!
//! When `codec: "fsst"` (and `passages_fsst: true`), each passage is compressed
//! independently with a ~2 KiB FSST symbol table (`fsst.table`) — no chunk
//! framing, so fetching N winners reads and decompresses only those passages.
//! Index semantics for per-passage FSST / non-chunk Zstd:
//! - `file_offset` → compressed blob (FSST: `[comp_len:u32][bytes…]`)
//! - `text_len` → uncompressed UTF-8 length
//! - `token_len` / `token_offset` → optional token span (unchanged for FSST)
//!
//! Uncompressed stores remain the default and stay fully readable.
//!
//! Segment / token slabs may be padded to Apple Silicon's 16 KiB VM page size
//! via [`align_page`] / [`PAGE_ALIGN`].

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use bytemuck::{Pod, Zeroable};
use fsst::{Compressor as FsstCompressor, Symbol as FsstSymbol};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zstd::bulk::{Compressor, Decompressor};

use crate::block::VectorId;

/// Apple Silicon VM page size (`4 × PaxBlock64`).
pub const PAGE_ALIGN: usize = 16_384;

/// Round `n` up to the next multiple of [`PAGE_ALIGN`].
#[inline]
pub fn align_page(n: usize) -> usize {
    align(n, PAGE_ALIGN)
}

/// Generic power-of-two (or arbitrary) alignment helper.
#[inline]
pub fn align(n: usize, alignment: usize) -> usize {
    debug_assert!(alignment > 0);
    n.div_ceil(alignment) * alignment
}

const RECORD_HEADER_BYTES: u64 = 28;
const AUTO_FLUSH_BYTES: usize = 256 * 1024;
const INDEX_ENTRY_BYTES: usize = 24;

/// Flag bit: record carries a non-empty token span.
pub const FLAG_HAS_TOKENS: u16 = 1;
/// Flag bit: token span is stored as little-endian `u32` (for Gemma-2 262,144 vocab).
pub const FLAG_TOKENS_U32: u16 = 2;
/// Flag bit: text payload is Zstd-dict compressed (Exp05).
pub const FLAG_TEXT_ZSTD: u16 = 4;
/// Flag bit: text payload is per-passage FSST compressed.
pub const FLAG_TEXT_FSST: u16 = 8;

/// Default Zstd dictionary size (64 KiB).
pub const DEFAULT_ZSTD_DICT_BYTES: usize = 64 * 1024;
/// Zstd compression level for per-passage / chunk frames.
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;
/// Pack passages into ~4 KiB uncompressed chunks before Zstd (better ratio on short text).
pub const DEFAULT_ZSTD_CHUNK_TARGET: usize = 4096;
/// Default FSST training sample size (passages).
pub const DEFAULT_FSST_SAMPLE_N: usize = 8_192;
/// On-disk FSST symbol-table filename.
pub const FSST_TABLE_FILE: &str = "fsst.table";

/// High bit in `PassageIndexEntry::token_len` indicating 4-byte `u32` token storage.
const TOKEN_LEN_U32_BIT: u32 = 1 << 31;
const TOKEN_LEN_MASK: u32 = 0x7fff_ffff;

/// Contiguous ragged `u32` token batch read in LBA order (`cu_seqlens` layout).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwnedPackedTokenBatch {
    /// Passage IDs corresponding to each sequence `i` in `0..num_sequences()`.
    pub ids: Vec<u64>,
    /// Flattened 1D token stream across all sequences (zero `<pad>` tokens).
    pub tokens: Vec<u32>,
    /// Cumulative sequence offsets of length `ids.len() + 1`:
    /// sequence `i` spans `tokens[cu_seqlens[i] as usize .. cu_seqlens[i+1] as usize]`.
    pub cu_seqlens: Vec<u32>,
}

impl OwnedPackedTokenBatch {
    pub fn num_sequences(&self) -> usize {
        self.ids.len()
    }

    pub fn sequence(&self, i: usize) -> &[u32] {
        let start = self.cu_seqlens[i] as usize;
        let end = self.cu_seqlens[i + 1] as usize;
        &self.tokens[start..end]
    }

    pub fn as_view(&self) -> crate::rerank::PackedTokenBatch<'_> {
        crate::rerank::PackedTokenBatch {
            tokens: &self.tokens,
            cu_seqlens: &self.cu_seqlens,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PassageIndexEntry {
    /// Absolute file offset of UTF-8 text bytes.
    pub file_offset: u64,
    pub text_len: u32,
    /// Number of token IDs (low 31 bits); bit 31 = 1 if stored as `u32`, 0 if `u16`.
    pub token_len: u32,
    /// Absolute file offset of the token span (0 if `token_count() == 0`).
    pub token_offset: u64,
}

impl PassageIndexEntry {
    #[inline]
    pub fn token_count(self) -> usize {
        (self.token_len & TOKEN_LEN_MASK) as usize
    }

    #[inline]
    pub fn is_u32_tokens(self) -> bool {
        (self.token_len & TOKEN_LEN_U32_BIT) != 0
    }
}

const _: () = assert!(std::mem::size_of::<PassageIndexEntry>() == INDEX_ENTRY_BYTES);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageRecord {
    pub id: u64,
    pub text: String,
    pub timestamp: u32,
    pub source: u32,
    #[serde(default)]
    pub meta: serde_json::Value,
    /// Optional pre-tokenized `u16` IDs (SentencePiece / BPE / hashing vocab).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<u16>,
}

#[derive(Debug, Error)]
pub enum PassageError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("utf8: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    #[error("missing passage for vector {0:?}")]
    Missing(VectorId),
    #[error("corrupt index: entry {0}")]
    CorruptIndex(u64),
    #[error("corrupt token span for passage {0}")]
    CorruptTokens(u64),
    #[error("zstd: {0}")]
    Zstd(String),
    #[error("fsst: {0}")]
    Fsst(String),
}

/// On-disk passage-store manifest (optional; absent ⇒ uncompressed v2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageManifest {
    #[serde(default)]
    pub passages_zstd: bool,
    /// Opt-in FSST per-passage text codec.
    #[serde(default)]
    pub passages_fsst: bool,
    #[serde(default = "default_dict_file")]
    pub dict_file: String,
    #[serde(default)]
    pub dict_bytes: usize,
    #[serde(default)]
    pub n: usize,
    #[serde(default = "default_zstd_level")]
    pub zstd_level: i32,
    #[serde(default)]
    pub codec: Option<String>,
    /// When set, texts are packed into ~`chunk_target` byte chunks before Zstd.
    #[serde(default)]
    pub chunk_target: Option<usize>,
    /// Wall time to train the FSST symbol table (milliseconds), when applicable.
    #[serde(default)]
    pub fsst_train_ms: Option<f64>,
    /// Number of symbols in the FSST table (≤ 255).
    #[serde(default)]
    pub fsst_n_symbols: Option<usize>,
    /// Wall time to train the Zstd dictionary (milliseconds), when applicable.
    #[serde(default)]
    pub zstd_train_ms: Option<f64>,
}

fn default_dict_file() -> String {
    "zstd.dict".into()
}

fn default_zstd_level() -> i32 {
    DEFAULT_ZSTD_LEVEL
}

struct ZstdCodec {
    /// Raw dictionary bytes (also on disk as `zstd.dict`).
    dict_bytes: Vec<u8>,
    encoder: Mutex<Compressor<'static>>,
    decoder: Mutex<Decompressor<'static>>,
}

impl ZstdCodec {
    fn from_dict_bytes(dict: Vec<u8>, level: i32) -> Result<Self, PassageError> {
        let encoder = Compressor::with_dictionary(level, &dict)
            .map_err(|e| PassageError::Zstd(e.to_string()))?;
        let decoder =
            Decompressor::with_dictionary(&dict).map_err(|e| PassageError::Zstd(e.to_string()))?;
        Ok(Self {
            dict_bytes: dict,
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
        })
    }

    fn compress(&self, plain: &[u8]) -> Result<Vec<u8>, PassageError> {
        let mut enc = self.encoder.lock().unwrap();
        enc.compress(plain)
            .map_err(|e| PassageError::Zstd(e.to_string()))
    }

    fn new_decompressor(&self) -> Result<Decompressor<'static>, PassageError> {
        Decompressor::with_dictionary(&self.dict_bytes)
            .map_err(|e| PassageError::Zstd(e.to_string()))
    }

    fn decompress_with(
        dec: &mut Decompressor<'static>,
        compressed: &[u8],
        uncompressed_len: usize,
    ) -> Result<Vec<u8>, PassageError> {
        let out = dec
            .decompress(compressed, uncompressed_len.max(1))
            .map_err(|e| PassageError::Zstd(e.to_string()))?;
        if out.len() != uncompressed_len {
            return Err(PassageError::Zstd(format!(
                "decompressed len {} != expected {uncompressed_len}",
                out.len()
            )));
        }
        Ok(out)
    }

    fn decompress(
        &self,
        compressed: &[u8],
        uncompressed_len: usize,
    ) -> Result<Vec<u8>, PassageError> {
        let mut dec = self.decoder.lock().unwrap();
        Self::decompress_with(&mut dec, compressed, uncompressed_len)
    }
}

/// FSST symbol table + compressor (owned; ~2 KiB on disk).
struct FsstCodec {
    compressor: FsstCompressor,
}

impl FsstCodec {
    fn train(samples: &[&[u8]]) -> Result<(Self, f64), PassageError> {
        if samples.is_empty() {
            return Err(PassageError::Fsst("no samples for FSST training".into()));
        }
        let sample_owned: Vec<&[u8]> = samples.to_vec();
        let t0 = std::time::Instant::now();
        let compressor = FsstCompressor::train(&sample_owned);
        let train_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((Self { compressor }, train_ms))
    }

    fn from_table_bytes(bytes: &[u8]) -> Result<Self, PassageError> {
        if bytes.is_empty() {
            return Err(PassageError::Fsst("fsst.table is empty".into()));
        }
        let n = bytes[0] as usize;
        if n > 255 {
            return Err(PassageError::Fsst(format!("invalid n_symbols {n}")));
        }
        let need = 1 + n * 8 + n;
        if bytes.len() < need {
            return Err(PassageError::Fsst(format!(
                "fsst.table len {} < expected {need}",
                bytes.len()
            )));
        }
        let mut symbols = Vec::with_capacity(n);
        let mut lengths = Vec::with_capacity(n);
        let mut off = 1;
        for _ in 0..n {
            let mut word = [0u8; 8];
            word.copy_from_slice(&bytes[off..off + 8]);
            symbols.push(FsstSymbol::from_slice(&word));
            off += 8;
        }
        lengths.extend_from_slice(&bytes[off..off + n]);
        let compressor = FsstCompressor::rebuild_from(&symbols, &lengths);
        Ok(Self { compressor })
    }

    fn to_table_bytes(&self) -> Vec<u8> {
        let n = self.compressor.n_symbols();
        let symbols = self.compressor.symbol_table();
        let lengths = self.compressor.symbol_lengths();
        let mut out = Vec::with_capacity(1 + n * 8 + n);
        out.push(n as u8);
        for sym in symbols {
            out.extend_from_slice(&sym.to_u64().to_le_bytes());
        }
        out.extend_from_slice(lengths);
        out
    }

    fn compress(&self, plain: &[u8]) -> Vec<u8> {
        self.compressor.compress(plain)
    }

    fn decompress(
        &self,
        compressed: &[u8],
        uncompressed_len: usize,
    ) -> Result<Vec<u8>, PassageError> {
        let out = self.compressor.decompressor().decompress(compressed);
        if out.len() != uncompressed_len {
            return Err(PassageError::Fsst(format!(
                "decompressed len {} != expected {uncompressed_len}",
                out.len()
            )));
        }
        Ok(out)
    }

    fn n_symbols(&self) -> usize {
        self.compressor.n_symbols()
    }
}

/// Default per-passage byte ceiling (`16 MiB`) guarding against crafted `u32` lengths
/// in untrusted `passages.idx` / `passages.bin` files.
pub const DEFAULT_MAX_PASSAGE_BYTES: usize = 16 * 1024 * 1024;

/// Reject any manifest `dict_file` that escapes the `passages/` directory (absolute paths,
/// `..` parent traversal, Windows prefixes, or nested path separators).
fn validate_confined_filename(name: &str) -> Result<&str, PassageError> {
    if name.is_empty() || name.contains('/') || name.contains('\\') {
        return Err(PassageError::Fsst(format!(
            "untrusted manifest dict_file '{name}' must be a single filename inside passages/"
        )));
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(name),
        _ => Err(PassageError::Fsst(format!(
            "untrusted manifest dict_file '{name}' escapes passages/ directory"
        ))),
    }
}

pub struct PassageStore {
    dir: PathBuf,
    data: File,
    idx: File,
    entries: Vec<PassageIndexEntry>,
    flushed_offset: u64,
    unflushed_data: Vec<u8>,
    unflushed_idx: Vec<u8>,
    /// Present when this store uses Zstd-dict text payloads.
    zstd: Option<ZstdCodec>,
    /// Present when this store uses per-passage FSST text payloads.
    fsst: Option<FsstCodec>,
    /// Target uncompressed chunk size (None ⇒ one frame per passage).
    zstd_chunk_target: Option<usize>,
    /// Tiny LRU of recently decompressed chunks: (file_offset → plain bytes).
    chunk_cache: Mutex<std::collections::HashMap<u64, Vec<u8>>>,
    /// Per-passage allocation / decompression ceiling (defaults to [`DEFAULT_MAX_PASSAGE_BYTES`]).
    max_passage_bytes: usize,
    /// True when opened read-only (no `create(true)` or write handle).
    read_only: bool,
}

/// Streaming per-passage FSST writer for multi-million-document builds where the full
/// text corpus is never materialized in RAM.
pub struct FsstPassageWriter {
    dir: PathBuf,
    codec: FsstCodec,
    table_bytes_len: usize,
    train_ms: f64,
    data_writer: BufWriter<File>,
    idx_writer: BufWriter<File>,
    file_offset: u64,
    written: usize,
}

impl FsstPassageWriter {
    /// Train an FSST symbol table on `samples` and open buffered `passages.bin` + `passages.idx`.
    pub fn create(dir: impl AsRef<Path>, samples: &[&[u8]]) -> Result<Self, PassageError> {
        let dir = dir.as_ref().to_path_buf();
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir)?;

        let (codec, train_ms) = FsstCodec::train(samples)?;
        let table_bytes = codec.to_table_bytes();
        std::fs::write(dir.join(FSST_TABLE_FILE), &table_bytes)?;

        let data_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(dir.join("passages.bin"))?;
        let idx_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(dir.join("passages.idx"))?;

        Ok(Self {
            dir,
            codec,
            table_bytes_len: table_bytes.len(),
            train_ms,
            data_writer: BufWriter::with_capacity(4 * 1024 * 1024, data_file),
            idx_writer: BufWriter::with_capacity(1024 * 1024, idx_file),
            file_offset: 0,
            written: 0,
        })
    }

    pub fn n_symbols(&self) -> usize {
        self.codec.n_symbols()
    }

    pub fn train_ms(&self) -> f64 {
        self.train_ms
    }

    /// Compress and append one UTF-8 passage.
    pub fn write_text(&mut self, text: &str) -> Result<(), PassageError> {
        let plain = text.as_bytes();
        let compressed = self.codec.compress(plain);
        let comp_len = compressed.len() as u32;
        let text_len = plain.len() as u32;
        self.data_writer.write_all(&comp_len.to_le_bytes())?;
        self.data_writer.write_all(&compressed)?;
        let entry = PassageIndexEntry {
            file_offset: self.file_offset,
            text_len,
            token_len: 0,
            token_offset: 0,
        };
        self.idx_writer.write_all(bytemuck::bytes_of(&entry))?;
        self.file_offset += 4 + compressed.len() as u64;
        self.written += 1;
        Ok(())
    }

    /// Flush, sync, and write `manifest.json` compatible with [`PassageStore::open`].
    pub fn finish(mut self) -> Result<usize, PassageError> {
        self.data_writer.flush()?;
        self.idx_writer.flush()?;
        self.data_writer.get_ref().sync_all()?;
        self.idx_writer.get_ref().sync_all()?;

        let manifest = PassageManifest {
            passages_zstd: false,
            passages_fsst: true,
            dict_file: FSST_TABLE_FILE.into(),
            dict_bytes: self.table_bytes_len,
            n: self.written,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            codec: Some("fsst".into()),
            chunk_target: None,
            fsst_train_ms: Some(self.train_ms),
            fsst_n_symbols: Some(self.codec.n_symbols()),
            zstd_train_ms: None,
        };
        std::fs::write(
            self.dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(self.written)
    }
}

const DEFAULT_FSST_BOOTSTRAP_SAMPLES: &[&str] = &[
    "The quick brown fox jumps over the lazy dog in local disk-backed vector search.",
    "Retrieval-augmented generation with bitplane-transposed PaxBlock64 and Int8 Stage-2.",
    "{\"uri\":\"file:///data/docs/notes.md\",\"modality\":\"text\",\"tags\":[\"architecture\",\"rust\"]}",
    "fn query_vector_scored(&self, query: &[f32], nprobe: usize, shortlist_cand: usize) -> Result<ScoredQueryResult>",
    "SIMD FastScan lookup tables with FP32 accumulation and ragged token batching.",
    "According to the quarterly report, operating margin expanded by 240 basis points year over year.",
    "How do I configure authentication, rate limiting, and structured JSON logging in an HTTP service?",
    "Multimodal image, audio, video, and document embeddings indexed in a unified vector collection.",
    "Matryoshka representation learning concentrates semantic variance into leading prefix coordinates.",
    "Background delta compaction promotes WAL-backed vectors into coarse IVF clusters without blocking readers.",
    "Applications and services query local vector indexes over embedded Rust APIs or Python bindings.",
    "Timestamp filtering, URI prefixes, and metadata predicates prune macro-blocks before Stage-2 rescoring.",
];

impl PassageStore {
    /// Open an existing [`PassageStore`], or initialize per-passage `FSST` compression
    /// (`fsst.table` + `manifest.json` with `passages_fsst: true`) when creating a new store
    /// so every passage from ordinal `0` onward is FSST-compressed with 28-byte v2 metadata headers.
    pub fn open_or_init_fsst(
        dir: impl AsRef<Path>,
        sample_texts: &[&str],
    ) -> Result<Self, PassageError> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let manifest_path = dir.join("manifest.json");
        let idx_path = dir.join("passages.idx");
        let already_has_rows = idx_path
            .metadata()
            .map(|m| m.len() >= INDEX_ENTRY_BYTES as u64)
            .unwrap_or(false);
        if !manifest_path.exists() && !already_has_rows {
            let mut train_slices: Vec<&[u8]> = sample_texts
                .iter()
                .filter(|s| !s.is_empty())
                .take(DEFAULT_FSST_SAMPLE_N)
                .map(|s| s.as_bytes())
                .collect();
            if train_slices.len() < 8 {
                for &seed in DEFAULT_FSST_BOOTSTRAP_SAMPLES {
                    train_slices.push(seed.as_bytes());
                }
            }
            let (codec, train_ms) = FsstCodec::train(&train_slices)?;
            let table_bytes = codec.to_table_bytes();
            std::fs::write(dir.join(FSST_TABLE_FILE), &table_bytes)?;
            let manifest = PassageManifest {
                passages_zstd: false,
                passages_fsst: true,
                dict_file: FSST_TABLE_FILE.into(),
                dict_bytes: table_bytes.len(),
                n: 0,
                zstd_level: DEFAULT_ZSTD_LEVEL,
                codec: Some("fsst".into()),
                chunk_target: None,
                fsst_train_ms: Some(train_ms),
                fsst_n_symbols: Some(codec.n_symbols()),
                zstd_train_ms: None,
            };
            std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;
        }
        Self::open(dir)
    }

    /// Flush buffered bytes and `sync_data` both `passages.bin` and `passages.idx`.
    pub fn sync_all(&mut self) -> Result<(), PassageError> {
        self.flush()?;
        self.data.sync_data()?;
        self.idx.sync_data()?;
        Ok(())
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PassageError> {
        let dir = dir.as_ref().to_path_buf();
        let data_path = dir.join("passages.bin");
        let idx_path = dir.join("passages.idx");

        // If both files already exist and the directory is read-only (e.g. downloaded/mounted
        // read-only index), fall back cleanly to read-only open without mutating the directory.
        let (data, idx, read_only) = if data_path.is_file() && idx_path.is_file() {
            match (
                OpenOptions::new().append(true).read(true).open(&data_path),
                OpenOptions::new().append(true).read(true).open(&idx_path),
            ) {
                (Ok(d), Ok(i)) => (d, i, false),
                (Err(e), _) | (_, Err(e)) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                    let d = OpenOptions::new().read(true).open(&data_path)?;
                    let i = OpenOptions::new().read(true).open(&idx_path)?;
                    (d, i, true)
                }
                (Err(e), _) | (_, Err(e)) => return Err(PassageError::Io(e)),
            }
        } else {
            std::fs::create_dir_all(&dir)?;
            let d = OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(&data_path)?;
            let i = OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(&idx_path)?;
            (d, i, false)
        };
        Self::finish_open(dir, data, idx, read_only)
    }

    /// Open an existing passage store strictly read-only without `create(true)` or any
    /// filesystem mutations. Returns `Err` if `passages.bin` or `passages.idx` is missing.
    pub fn open_readonly(dir: impl AsRef<Path>) -> Result<Self, PassageError> {
        let dir = dir.as_ref().to_path_buf();
        let data_path = dir.join("passages.bin");
        let idx_path = dir.join("passages.idx");
        let data = OpenOptions::new().read(true).open(&data_path)?;
        let idx = OpenOptions::new().read(true).open(&idx_path)?;
        Self::finish_open(dir, data, idx, true)
    }

    fn finish_open(
        dir: PathBuf,
        data: File,
        mut idx: File,
        read_only: bool,
    ) -> Result<Self, PassageError> {
        let flushed_offset = data.metadata()?.len();
        let mut idx_bytes = Vec::new();
        idx.seek(SeekFrom::Start(0))?;
        idx.read_to_end(&mut idx_bytes)?;
        if idx_bytes.len() % INDEX_ENTRY_BYTES != 0 {
            return Err(PassageError::CorruptIndex(u64::MAX));
        }
        let n_entries = idx_bytes.len() / INDEX_ENTRY_BYTES;
        let mut entries = Vec::with_capacity(n_entries);
        for i in 0..n_entries {
            let start = i * INDEX_ENTRY_BYTES;
            let entry: PassageIndexEntry =
                *bytemuck::from_bytes(&idx_bytes[start..start + INDEX_ENTRY_BYTES]);
            entries.push(entry);
        }

        let (zstd, chunk_target, fsst) = Self::load_codecs(&dir)?;

        Ok(Self {
            dir,
            data,
            idx,
            entries,
            flushed_offset,
            unflushed_data: Vec::with_capacity(if read_only { 0 } else { 64 * 1024 }),
            unflushed_idx: Vec::with_capacity(if read_only { 0 } else { 4 * 1024 }),
            zstd,
            fsst,
            zstd_chunk_target: chunk_target,
            chunk_cache: Mutex::new(std::collections::HashMap::new()),
            max_passage_bytes: DEFAULT_MAX_PASSAGE_BYTES,
            read_only,
        })
    }

    /// Override the per-passage read/decompression byte ceiling (default `16 MiB`).
    pub fn set_max_passage_bytes(&mut self, max_bytes: usize) {
        self.max_passage_bytes = max_bytes;
    }

    /// Current per-passage read/decompression byte ceiling.
    pub fn max_passage_bytes(&self) -> usize {
        self.max_passage_bytes
    }

    /// Whether this store was opened strictly read-only.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    #[allow(clippy::type_complexity)]
    fn load_codecs(
        dir: &Path,
    ) -> Result<(Option<ZstdCodec>, Option<usize>, Option<FsstCodec>), PassageError> {
        let manifest_path = dir.join("manifest.json");
        if !manifest_path.exists() {
            return Ok((None, None, None));
        }
        let manifest: PassageManifest =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
        let codec = manifest.codec.as_deref().unwrap_or("");
        let want_fsst = manifest.passages_fsst || codec == "fsst";
        let want_zstd = manifest.passages_zstd || codec.starts_with("zstd");
        if want_fsst && want_zstd {
            return Err(PassageError::Fsst(
                "manifest requests both FSST and Zstd".into(),
            ));
        }
        if want_fsst {
            let safe_name = if manifest.dict_file == "zstd.dict" {
                FSST_TABLE_FILE
            } else {
                validate_confined_filename(&manifest.dict_file)?
            };
            let table_path = dir.join(safe_name);
            let table_path = if table_path.exists() {
                table_path
            } else {
                dir.join(FSST_TABLE_FILE)
            };
            let bytes = std::fs::read(&table_path)?;
            return Ok((None, None, Some(FsstCodec::from_table_bytes(&bytes)?)));
        }
        if want_zstd {
            let safe_name = validate_confined_filename(&manifest.dict_file)?;
            let dict_path = dir.join(safe_name);
            let dict = std::fs::read(&dict_path)?;
            return Ok((
                Some(ZstdCodec::from_dict_bytes(dict, manifest.zstd_level)?),
                manifest.chunk_target,
                None,
            ));
        }
        Ok((None, None, None))
    }

    /// Whether this store serves Zstd-dict compressed text payloads.
    pub fn is_zstd(&self) -> bool {
        self.zstd.is_some()
    }

    /// Whether this store serves per-passage FSST compressed text payloads.
    pub fn is_fsst(&self) -> bool {
        self.fsst.is_some()
    }

    pub fn zstd_dict_len(&self) -> Option<usize> {
        self.zstd.as_ref().map(|z| z.dict_bytes.len())
    }

    pub fn fsst_table_len(&self) -> Option<usize> {
        self.fsst.as_ref().map(|f| f.to_table_bytes().len())
    }

    pub fn fsst_n_symbols(&self) -> Option<usize> {
        self.fsst.as_ref().map(|f| f.n_symbols())
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }

    pub fn len(&self) -> u64 {
        self.entries.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Flush buffered passage and index records to the OS file descriptors.
    pub fn flush(&mut self) -> Result<(), PassageError> {
        if !self.unflushed_data.is_empty() {
            self.data.write_all(&self.unflushed_data)?;
            self.flushed_offset += self.unflushed_data.len() as u64;
            self.unflushed_data.clear();
        }
        if !self.unflushed_idx.is_empty() {
            self.idx.write_all(&self.unflushed_idx)?;
            self.unflushed_idx.clear();
        }
        Ok(())
    }

    /// Pad the data file to the next 16 KiB boundary (segment / token slab helper).
    pub fn pad_to_page(&mut self) -> Result<(), PassageError> {
        self.flush()?;
        let cur = self.flushed_offset as usize;
        let target = align_page(cur);
        if target > cur {
            let pad = vec![0u8; target - cur];
            self.data.write_all(&pad)?;
            self.flushed_offset = target as u64;
        }
        Ok(())
    }

    /// Append a passage; returns the sequential passage id (= vector ordinal).
    pub fn append(&mut self, record: PassageRecord) -> Result<u64, PassageError> {
        let tokens = record.tokens.clone();
        self.append_with_tokens(record, &tokens)
    }

    /// Append with an explicit token span (preferred ingest path for Step 5).
    ///
    /// When this store has a loaded FSST symbol table, the UTF-8 text is compressed
    /// immediately (WAL / delta ingest path) as `[comp_len:u32][fsst…]`.
    pub fn append_with_tokens(
        &mut self,
        mut record: PassageRecord,
        tokens: &[u16],
    ) -> Result<u64, PassageError> {
        if self.read_only {
            return Err(PassageError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "cannot append to read-only PassageStore",
            )));
        }
        if self.zstd.is_some() {
            return Err(PassageError::Zstd(
                "append_with_tokens is unsupported on Zstd-compressed passage stores; rebuild via build_zstd_texts_chunked".into(),
            ));
        }
        let id = self.entries.len() as u64;
        record.id = id;

        let record_offset = self.flushed_offset + self.unflushed_data.len() as u64;
        let text_offset = record_offset + RECORD_HEADER_BYTES;
        let text_bytes = record.text.as_bytes();
        let text_len = text_bytes.len() as u32;

        let meta_empty =
            record.meta.is_null() || record.meta.as_object().is_some_and(|obj| obj.is_empty());
        let meta_bytes = if meta_empty {
            Vec::new()
        } else {
            serde_json::to_vec(&record.meta)?
        };
        let meta_len = meta_bytes.len() as u32;
        let token_len = tokens.len() as u16;
        let mut flags = if token_len > 0 { FLAG_HAS_TOKENS } else { 0 };

        let payload_text: Vec<u8> = if let Some(fsst) = &self.fsst {
            flags |= FLAG_TEXT_FSST;
            let compressed = fsst.compress(text_bytes);
            let mut buf = Vec::with_capacity(4 + compressed.len());
            buf.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            buf.extend_from_slice(&compressed);
            buf
        } else {
            text_bytes.to_vec()
        };

        self.unflushed_data.extend_from_slice(&id.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&record.timestamp.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&record.source.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&text_len.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&meta_len.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&token_len.to_le_bytes());
        self.unflushed_data.extend_from_slice(&flags.to_le_bytes());
        self.unflushed_data.extend_from_slice(&payload_text);
        if !meta_bytes.is_empty() {
            self.unflushed_data.extend_from_slice(&meta_bytes);
        }
        let token_offset = if tokens.is_empty() {
            0
        } else {
            let off = self.flushed_offset + self.unflushed_data.len() as u64;
            for &t in tokens {
                self.unflushed_data.extend_from_slice(&t.to_le_bytes());
            }
            off
        };

        let entry = PassageIndexEntry {
            file_offset: text_offset,
            text_len,
            token_len: tokens.len() as u32,
            token_offset,
        };
        self.entries.push(entry);
        self.unflushed_idx
            .extend_from_slice(bytemuck::bytes_of(&entry));

        if self.unflushed_data.len() >= AUTO_FLUSH_BYTES {
            self.flush()?;
        }

        Ok(id)
    }

    /// Append with an explicit `u32` token span (supports Gemma-2's 262,144 SentencePiece vocabulary).
    pub fn append_with_tokens_u32(
        &mut self,
        mut record: PassageRecord,
        tokens: &[u32],
    ) -> Result<u64, PassageError> {
        if self.read_only {
            return Err(PassageError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "cannot append to read-only PassageStore",
            )));
        }
        if self.zstd.is_some() {
            return Err(PassageError::Zstd(
                "append_with_tokens_u32 is unsupported on Zstd-compressed passage stores; rebuild via build_zstd_texts_chunked".into(),
            ));
        }
        let id = self.entries.len() as u64;
        record.id = id;

        let record_offset = self.flushed_offset + self.unflushed_data.len() as u64;
        let text_offset = record_offset + RECORD_HEADER_BYTES;
        let text_bytes = record.text.as_bytes();
        let text_len = text_bytes.len() as u32;

        let meta_empty =
            record.meta.is_null() || record.meta.as_object().is_some_and(|obj| obj.is_empty());
        let meta_bytes = if meta_empty {
            Vec::new()
        } else {
            serde_json::to_vec(&record.meta)?
        };
        let meta_len = meta_bytes.len() as u32;
        let token_len_u16 = tokens.len().min(u16::MAX as usize) as u16;
        let mut flags = if !tokens.is_empty() {
            FLAG_HAS_TOKENS | FLAG_TOKENS_U32
        } else {
            0
        };

        let payload_text: Vec<u8> = if let Some(fsst) = &self.fsst {
            flags |= FLAG_TEXT_FSST;
            let compressed = fsst.compress(text_bytes);
            let mut buf = Vec::with_capacity(4 + compressed.len());
            buf.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            buf.extend_from_slice(&compressed);
            buf
        } else {
            text_bytes.to_vec()
        };

        self.unflushed_data.extend_from_slice(&id.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&record.timestamp.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&record.source.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&text_len.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&meta_len.to_le_bytes());
        self.unflushed_data
            .extend_from_slice(&token_len_u16.to_le_bytes());
        self.unflushed_data.extend_from_slice(&flags.to_le_bytes());
        self.unflushed_data.extend_from_slice(&payload_text);
        if !meta_bytes.is_empty() {
            self.unflushed_data.extend_from_slice(&meta_bytes);
        }
        let token_offset = if tokens.is_empty() {
            0
        } else {
            let off = self.flushed_offset + self.unflushed_data.len() as u64;
            for &t in tokens {
                self.unflushed_data.extend_from_slice(&t.to_le_bytes());
            }
            off
        };

        let encoded_token_len = if tokens.is_empty() {
            0
        } else {
            (tokens.len() as u32 & TOKEN_LEN_MASK) | TOKEN_LEN_U32_BIT
        };

        let entry = PassageIndexEntry {
            file_offset: text_offset,
            text_len,
            token_len: encoded_token_len,
            token_offset,
        };
        self.entries.push(entry);
        self.unflushed_idx
            .extend_from_slice(bytemuck::bytes_of(&entry));

        if self.unflushed_data.len() >= AUTO_FLUSH_BYTES {
            self.flush()?;
        }

        Ok(id)
    }

    #[inline]
    pub fn entry(&self, id: u64) -> Result<PassageIndexEntry, PassageError> {
        self.entries
            .get(id as usize)
            .copied()
            .ok_or(PassageError::CorruptIndex(id))
    }

    #[inline]
    fn check_passage_len(&self, len: usize, context_offset: u64) -> Result<(), PassageError> {
        if len > self.max_passage_bytes {
            return Err(PassageError::CorruptIndex(context_offset));
        }
        Ok(())
    }

    #[inline]
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>, PassageError> {
        self.check_passage_len(len, offset)?;
        if offset >= self.flushed_offset {
            let local_start = (offset - self.flushed_offset) as usize;
            let local_end = local_start
                .checked_add(len)
                .ok_or(PassageError::CorruptIndex(offset))?;
            if local_end <= self.unflushed_data.len() {
                return Ok(self.unflushed_data[local_start..local_end].to_vec());
            }
            return Err(PassageError::CorruptIndex(offset));
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or(PassageError::CorruptIndex(offset))?;
        if end > self.flushed_offset {
            return Err(PassageError::CorruptIndex(offset));
        }
        let mut buf = vec![0u8; len];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.data.read_exact_at(&mut buf, offset)?;
        }
        #[cfg(not(unix))]
        {
            let mut file = &self.data;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut buf)?;
        }
        Ok(buf)
    }

    pub fn fetch_text(&self, id: u64) -> Result<String, PassageError> {
        let entry = self.entry(id)?;
        self.decode_text_entry(entry)
    }

    #[inline]
    fn read_range_into(&self, offset: u64, buf: &mut [u8]) -> Result<(), PassageError> {
        let len = buf.len();
        if offset >= self.flushed_offset {
            let local_start = (offset - self.flushed_offset) as usize;
            let local_end = local_start + len;
            if local_end <= self.unflushed_data.len() {
                buf.copy_from_slice(&self.unflushed_data[local_start..local_end]);
                return Ok(());
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.data.read_exact_at(buf, offset)?;
        }
        #[cfg(not(unix))]
        {
            let mut file = &self.data;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(buf)?;
        }
        Ok(())
    }

    #[inline]
    fn decode_text_entry(&self, entry: PassageIndexEntry) -> Result<String, PassageError> {
        self.decode_text_entry_with_zstd(entry, None)
    }

    #[inline]
    fn decode_text_entry_with_zstd(
        &self,
        entry: PassageIndexEntry,
        mut zstd_dec: Option<&mut Decompressor<'static>>,
    ) -> Result<String, PassageError> {
        self.check_passage_len(entry.text_len as usize, entry.file_offset)?;
        if let Some(fsst) = &self.fsst {
            // Per-passage FSST: file_offset → [comp_len:u32][fsst…]; text_len = unc len.
            // Speculative single stack pread (coalesces 2 syscalls into 1 for <= 2044 B payloads).
            #[cfg(unix)]
            if entry.file_offset < self.flushed_offset {
                use std::os::unix::fs::FileExt;
                let mut stack = [0u8; 2048];
                let n = self.data.read_at(&mut stack, entry.file_offset)?;
                if n >= 4 {
                    let comp_len = u32::from_le_bytes(stack[0..4].try_into().unwrap()) as usize;
                    self.check_passage_len(comp_len, entry.file_offset)?;
                    if 4 + comp_len <= n {
                        let plain =
                            fsst.decompress(&stack[4..4 + comp_len], entry.text_len as usize)?;
                        return Ok(String::from_utf8(plain)?);
                    }
                    let compressed = self.read_range(entry.file_offset + 4, comp_len)?;
                    let plain = fsst.decompress(&compressed, entry.text_len as usize)?;
                    return Ok(String::from_utf8(plain)?);
                }
            }
            let header = self.read_range(entry.file_offset, 4)?;
            let comp_len = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
            self.check_passage_len(comp_len, entry.file_offset)?;
            let compressed = self.read_range(entry.file_offset + 4, comp_len)?;
            let plain = fsst.decompress(&compressed, entry.text_len as usize)?;
            return Ok(String::from_utf8(plain)?);
        }
        if let Some(zstd) = &self.zstd {
            if self.zstd_chunk_target.is_some() {
                // 4 KiB chunk mode: file_offset → [unc_len:u32][comp_len:u32][zstd…];
                // token_offset = byte offset of this passage within the uncompressed chunk;
                // text_len = passage UTF-8 length; token_len unused (0).
                let header = self.read_range(entry.file_offset, 8)?;
                let unc_len = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
                let comp_len = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
                self.check_passage_len(unc_len, entry.file_offset)?;
                self.check_passage_len(comp_len, entry.file_offset)?;
                let plain = {
                    let cache = self.chunk_cache.lock().unwrap();
                    if let Some(p) = cache.get(&entry.file_offset) {
                        p.clone()
                    } else {
                        drop(cache);
                        let compressed = self.read_range(entry.file_offset + 8, comp_len)?;
                        let p = match zstd_dec.as_deref_mut() {
                            Some(dec) => ZstdCodec::decompress_with(dec, &compressed, unc_len)?,
                            None => zstd.decompress(&compressed, unc_len)?,
                        };
                        let mut cache = self.chunk_cache.lock().unwrap();
                        if cache.len() > 256 {
                            cache.clear();
                        }
                        cache.insert(entry.file_offset, p.clone());
                        p
                    }
                };
                let start = entry.token_offset as usize;
                let end = start + entry.text_len as usize;
                if end > plain.len() {
                    return Err(PassageError::CorruptIndex(entry.file_offset));
                }
                Ok(String::from_utf8(plain[start..end].to_vec())?)
            } else {
                // One Zstd frame per passage: token_len = compressed length.
                let clen = entry.token_len as usize;
                let compressed = self.read_range(entry.file_offset, clen)?;
                let plain = match zstd_dec {
                    Some(dec) => {
                        ZstdCodec::decompress_with(dec, &compressed, entry.text_len as usize)?
                    }
                    None => zstd.decompress(&compressed, entry.text_len as usize)?,
                };
                Ok(String::from_utf8(plain)?)
            }
        } else {
            let buf = self.read_range(entry.file_offset, entry.text_len as usize)?;
            Ok(String::from_utf8(buf)?)
        }
    }

    /// Fetch pre-tokenized `u16` IDs for one passage (empty if none stored).
    pub fn fetch_tokens(&self, id: u64) -> Result<Vec<u16>, PassageError> {
        let entry = self.entry(id)?;
        let count = entry.token_count();
        if count == 0 {
            return Ok(Vec::new());
        }
        if entry.is_u32_tokens() {
            let nbytes = count * 4;
            let buf = self.read_range(entry.token_offset, nbytes)?;
            if buf.len() != nbytes {
                return Err(PassageError::CorruptTokens(id));
            }
            let mut out = Vec::with_capacity(count);
            for chunk in buf.as_chunks::<4>().0 {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push((v & 0xffff) as u16);
            }
            return Ok(out);
        }
        let nbytes = count * 2;
        let buf = self.read_range(entry.token_offset, nbytes)?;
        if buf.len() != nbytes {
            return Err(PassageError::CorruptTokens(id));
        }
        let mut out = Vec::with_capacity(count);
        for chunk in buf.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    }

    /// Fetch pre-tokenized `u32` IDs for one passage (seamlessly promotes `u16` spans if stored as v2 `u16`).
    pub fn fetch_tokens_u32(&self, id: u64) -> Result<Vec<u32>, PassageError> {
        let entry = self.entry(id)?;
        self.read_entry_tokens_u32(id, entry)
    }

    #[inline]
    fn read_entry_tokens_u32(
        &self,
        id: u64,
        entry: PassageIndexEntry,
    ) -> Result<Vec<u32>, PassageError> {
        let count = entry.token_count();
        if count == 0 {
            return Ok(Vec::new());
        }
        if entry.is_u32_tokens() {
            let nbytes = count * 4;
            let buf = self.read_range(entry.token_offset, nbytes)?;
            if buf.len() != nbytes {
                return Err(PassageError::CorruptTokens(id));
            }
            let mut out = Vec::with_capacity(count);
            for chunk in buf.as_chunks::<4>().0 {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        } else {
            let nbytes = count * 2;
            let buf = self.read_range(entry.token_offset, nbytes)?;
            if buf.len() != nbytes {
                return Err(PassageError::CorruptTokens(id));
            }
            let mut out = Vec::with_capacity(count);
            for chunk in buf.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]) as u32);
            }
            Ok(out)
        }
    }

    /// Batch fetch token spans sorted by ascending `token_offset` (LBA order).
    pub fn fetch_tokens_many(&self, ids: &[u64]) -> Result<Vec<(u64, Vec<u16>)>, PassageError> {
        let mut reqs: Vec<(usize, u64, PassageIndexEntry)> = Vec::with_capacity(ids.len());
        for (orig_idx, &id) in ids.iter().enumerate() {
            reqs.push((orig_idx, id, self.entry(id)?));
        }
        reqs.sort_unstable_by_key(|r| r.2.token_offset);

        let mut results: Vec<(usize, u64, Vec<u16>)> = Vec::with_capacity(reqs.len());
        for (orig_idx, id, entry) in reqs {
            let count = entry.token_count();
            let tokens = if count == 0 {
                Vec::new()
            } else if entry.is_u32_tokens() {
                let nbytes = count * 4;
                let buf = self.read_range(entry.token_offset, nbytes)?;
                let mut out = Vec::with_capacity(count);
                for chunk in buf.as_chunks::<4>().0 {
                    let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push((v & 0xffff) as u16);
                }
                out
            } else {
                let nbytes = count * 2;
                let buf = self.read_range(entry.token_offset, nbytes)?;
                let mut out = Vec::with_capacity(count);
                for chunk in buf.as_chunks::<2>().0 {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                out
            };
            results.push((orig_idx, id, tokens));
        }
        results.sort_unstable_by_key(|r| r.0);
        Ok(results.into_iter().map(|(_, id, t)| (id, t)).collect())
    }

    /// Batch fetch `u32` token spans in LBA order and pack them into a single zero-padding
    /// [`OwnedPackedTokenBatch`] (`tokens` + `cu_seqlens`) in caller ID order.
    pub fn fetch_tokens_packed(&self, ids: &[u64]) -> Result<OwnedPackedTokenBatch, PassageError> {
        let mut reqs: Vec<(usize, u64, PassageIndexEntry)> = Vec::with_capacity(ids.len());
        let mut total_tokens = 0usize;
        for (orig_idx, &id) in ids.iter().enumerate() {
            let entry = self.entry(id)?;
            total_tokens += entry.token_count();
            reqs.push((orig_idx, id, entry));
        }
        reqs.sort_unstable_by_key(|r| r.2.token_offset);

        let mut scratch: Vec<u8> = Vec::new();
        let mut results: Vec<(usize, u64, Vec<u32>)> = Vec::with_capacity(reqs.len());
        for (orig_idx, id, entry) in reqs {
            let count = entry.token_count();
            let toks = if count == 0 {
                Vec::new()
            } else if entry.is_u32_tokens() {
                let nbytes = count * 4;
                scratch.resize(nbytes, 0);
                self.read_range_into(entry.token_offset, &mut scratch)?;
                let mut out = Vec::with_capacity(count);
                for chunk in scratch.as_chunks::<4>().0 {
                    out.push(u32::from_le_bytes(*chunk));
                }
                out
            } else {
                let nbytes = count * 2;
                scratch.resize(nbytes, 0);
                self.read_range_into(entry.token_offset, &mut scratch)?;
                let mut out = Vec::with_capacity(count);
                for chunk in scratch.as_chunks::<2>().0 {
                    out.push(u16::from_le_bytes(*chunk) as u32);
                }
                out
            };
            results.push((orig_idx, id, toks));
        }
        results.sort_unstable_by_key(|r| r.0);

        let mut out_ids = Vec::with_capacity(ids.len());
        let mut tokens = Vec::with_capacity(total_tokens);
        let mut cu_seqlens = Vec::with_capacity(ids.len() + 1);
        cu_seqlens.push(0);
        for (_, id, toks) in results {
            out_ids.push(id);
            tokens.extend_from_slice(&toks);
            cu_seqlens.push(tokens.len() as u32);
        }

        Ok(OwnedPackedTokenBatch {
            ids: out_ids,
            tokens,
            cu_seqlens,
        })
    }

    pub fn fetch_record(&self, id: u64) -> Result<PassageRecord, PassageError> {
        let entry = self.entry(id)?;
        // Text-only Zstd stores have no 28 B record header; decode text directly.
        if self.read_only {
            return Err(PassageError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "cannot append to read-only PassageStore",
            )));
        }
        if self.zstd.is_some() {
            return Ok(PassageRecord {
                id,
                text: self.decode_text_entry(entry)?,
                timestamp: 0,
                source: 0,
                meta: serde_json::json!({}),
                tokens: Vec::new(),
            });
        }
        // Text-only FSST stores (`build_fsst_texts`) also omit 28 B record headers,
        // whereas WAL-appended FSST records include a 28 B header with FLAG_TEXT_FSST.
        if self.fsst.is_some() {
            let has_header = entry
                .file_offset
                .checked_sub(RECORD_HEADER_BYTES)
                .and_then(|off| self.read_range(off, RECORD_HEADER_BYTES as usize).ok())
                .filter(|hdr| {
                    let rec_id = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                    let flags = u16::from_le_bytes(hdr[26..28].try_into().unwrap());
                    rec_id == id && (flags & FLAG_TEXT_FSST) != 0
                });
            let Some(header) = has_header else {
                return Ok(PassageRecord {
                    id,
                    text: self.decode_text_entry(entry)?,
                    timestamp: 0,
                    source: 0,
                    meta: serde_json::json!({}),
                    tokens: Vec::new(),
                });
            };
            let timestamp = u32::from_le_bytes(header[8..12].try_into().unwrap());
            let source = u32::from_le_bytes(header[12..16].try_into().unwrap());
            let meta_len = u32::from_le_bytes(header[20..24].try_into().unwrap()) as usize;
            let text = self.decode_text_entry(entry)?;
            let meta = if meta_len == 0 {
                serde_json::json!({})
            } else {
                let comp_hdr = self.read_range(entry.file_offset, 4)?;
                let comp_len = u32::from_le_bytes(comp_hdr[0..4].try_into().unwrap()) as u64;
                let meta_buf = self.read_range(entry.file_offset + 4 + comp_len, meta_len)?;
                serde_json::from_slice(&meta_buf)?
            };
            // Do not silently truncate u32 SentencePiece tokens to u16; callers needing
            // u32 tokens should use `fetch_tokens_u32`.
            let tokens = if entry.token_count() == 0 || entry.is_u32_tokens() {
                Vec::new()
            } else {
                self.fetch_tokens(id)?
            };
            return Ok(PassageRecord {
                id,
                text,
                timestamp,
                source,
                meta,
                tokens,
            });
        }

        let record_offset = entry
            .file_offset
            .checked_sub(RECORD_HEADER_BYTES)
            .ok_or(PassageError::CorruptIndex(id))?;
        let header = self.read_range(record_offset, RECORD_HEADER_BYTES as usize)?;
        let rec_id = u64::from_le_bytes(header[0..8].try_into().unwrap());
        let timestamp = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let source = u32::from_le_bytes(header[12..16].try_into().unwrap());
        let text_len = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
        let meta_len = u32::from_le_bytes(header[20..24].try_into().unwrap()) as usize;

        let payload = self.read_range(entry.file_offset, text_len + meta_len)?;
        let text = String::from_utf8(payload[..text_len].to_vec())?;
        let meta = if meta_len == 0 {
            serde_json::json!({})
        } else {
            serde_json::from_slice(&payload[text_len..text_len + meta_len])?
        };
        // Avoid silently truncating u32 tokens to u16; use `fetch_tokens_u32` for u32 spans.
        let tokens = if entry.token_count() == 0 || entry.is_u32_tokens() {
            Vec::new()
        } else {
            self.fetch_tokens(id)?
        };

        Ok(PassageRecord {
            id: rec_id,
            text,
            timestamp,
            source,
            meta,
            tokens,
        })
    }

    /// Batch fetch texts for shortlist vector ordinals, sorted by ascending file offset (LBA order).
    pub fn fetch_many(&self, ids: &[u64]) -> Result<Vec<(u64, String)>, PassageError> {
        let mut reqs: Vec<(usize, u64, PassageIndexEntry)> = Vec::with_capacity(ids.len());
        for (orig_idx, &id) in ids.iter().enumerate() {
            reqs.push((orig_idx, id, self.entry(id)?));
        }
        reqs.sort_unstable_by_key(|r| r.2.file_offset);

        let mut results: Vec<(usize, u64, String)> = Vec::with_capacity(reqs.len());
        for (orig_idx, id, entry) in reqs {
            let text = self.decode_text_entry(entry)?;
            results.push((orig_idx, id, text));
        }
        results.sort_unstable_by_key(|r| r.0);
        Ok(results
            .into_iter()
            .map(|(_, id, text)| (id, text))
            .collect())
    }

    /// Parallel batch fetch using `workers` threads (maps to `EngineConfig::io_read_workers`).
    ///
    /// Reuses a cached per-worker-count Rayon pool (instead of spawning threads per query)
    /// and initializes per-worker Zstd decompressors via `map_init` to avoid `Mutex` contention.
    pub fn fetch_many_parallel(
        &self,
        ids: &[u64],
        workers: usize,
    ) -> Result<Vec<(u64, String)>, PassageError> {
        let workers = workers.max(1);
        let pool = cached_io_pool(workers)?;
        pool.install(|| {
            let out: Result<Vec<(usize, u64, String)>, PassageError> = ids
                .par_iter()
                .enumerate()
                .map_init(
                    || self.zstd.as_ref().and_then(|z| z.new_decompressor().ok()),
                    |zstd_dec, (orig_idx, &id)| {
                        let entry = self.entry(id)?;
                        let text = self.decode_text_entry_with_zstd(entry, zstd_dec.as_mut())?;
                        Ok((orig_idx, id, text))
                    },
                )
                .collect();
            let mut ok = out?;
            ok.sort_unstable_by_key(|r| r.0);
            Ok(ok.into_iter().map(|(_, id, text)| (id, text)).collect())
        })
    }

    /// Train a Zstd dictionary from UTF-8 samples (max `dict_bytes`).
    pub fn train_zstd_dict(
        samples: &[Vec<u8>],
        dict_bytes: usize,
    ) -> Result<Vec<u8>, PassageError> {
        if samples.is_empty() {
            return Err(PassageError::Zstd("no samples for dict training".into()));
        }
        zstd::dict::from_samples(samples, dict_bytes).map_err(|e| PassageError::Zstd(e.to_string()))
    }

    /// Build an uncompressed text-only passage store from UTF-8 strings (Exp05 baseline).
    pub fn build_uncompressed_texts(
        dir: impl AsRef<Path>,
        texts: impl IntoIterator<Item = String>,
    ) -> Result<Self, PassageError> {
        let dir = dir.as_ref();
        if dir.exists() {
            let _ = std::fs::remove_dir_all(dir);
        }
        std::fs::create_dir_all(dir)?;
        let mut store = Self::open(dir)?;
        let mut n = 0usize;
        for text in texts {
            let rec = PassageRecord {
                id: 0,
                text,
                timestamp: 0,
                source: 0,
                meta: serde_json::json!({}),
                tokens: Vec::new(),
            };
            store.append(rec)?;
            n += 1;
            if n.is_multiple_of(100_000) {
                eprintln!("  uncompressed passages {n} …");
            }
        }
        store.flush()?;
        let manifest = PassageManifest {
            passages_zstd: false,
            passages_fsst: false,
            dict_file: default_dict_file(),
            dict_bytes: 0,
            n,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            codec: Some("raw".into()),
            chunk_target: None,
            fsst_train_ms: None,
            fsst_n_symbols: None,
            zstd_train_ms: None,
        };
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        // Re-open to drop append-only buffers into a clean reader.
        Self::open(dir)
    }

    /// Build a per-passage FSST compressed text-only store.
    ///
    /// Trains a ~2 KiB symbol table on a sample, then compresses each passage
    /// independently as `[comp_len:u32][fsst…]` with O(1) `passages.idx` lookup.
    pub fn build_fsst_texts(
        dir: impl AsRef<Path>,
        texts: &[String],
        sample_n: usize,
    ) -> Result<(Self, f64), PassageError> {
        let dir = dir.as_ref();
        if dir.exists() {
            let _ = std::fs::remove_dir_all(dir);
        }
        std::fs::create_dir_all(dir)?;

        let sample_n = sample_n.min(texts.len()).max(1);
        let step = (texts.len() / sample_n).max(1);
        let samples: Vec<&[u8]> = (0..sample_n)
            .map(|i| texts[(i * step) % texts.len()].as_bytes())
            .collect();
        eprintln!(
            "training FSST symbol table: samples={sample_n} corpus={} …",
            texts.len()
        );
        let (codec, train_ms) = FsstCodec::train(&samples)?;
        eprintln!(
            "  FSST train {train_ms:.2} ms, n_symbols={}",
            codec.n_symbols()
        );
        let table_bytes = codec.to_table_bytes();
        std::fs::write(dir.join(FSST_TABLE_FILE), &table_bytes)?;

        let manifest = PassageManifest {
            passages_zstd: false,
            passages_fsst: true,
            dict_file: FSST_TABLE_FILE.into(),
            dict_bytes: table_bytes.len(),
            n: texts.len(),
            zstd_level: DEFAULT_ZSTD_LEVEL,
            codec: Some("fsst".into()),
            chunk_target: None,
            fsst_train_ms: Some(train_ms),
            fsst_n_symbols: Some(codec.n_symbols()),
            zstd_train_ms: None,
        };
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        let mut data_file = BufWriter::with_capacity(
            8 * 1024 * 1024,
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(dir.join("passages.bin"))?,
        );
        let mut idx_file = BufWriter::with_capacity(
            8 * 1024 * 1024,
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(dir.join("passages.idx"))?,
        );

        // Text-only FSST layout: contiguous `[comp_len:u32][fsst…]` blobs (no 28 B
        // record headers). `passages.idx` provides O(1) (offset, unc_len); WAL
        // append still writes full headers when tokens/meta are needed.
        let mut file_offset = 0u64;
        let mut entries_buf: Vec<PassageIndexEntry> = Vec::with_capacity(texts.len());
        let progress = (texts.len() / 20).max(1);
        for (i, text) in texts.iter().enumerate() {
            let plain = text.as_bytes();
            let compressed = codec.compress(plain);
            let comp_len = compressed.len() as u32;
            let text_len = plain.len() as u32;
            data_file.write_all(&comp_len.to_le_bytes())?;
            data_file.write_all(&compressed)?;
            entries_buf.push(PassageIndexEntry {
                file_offset,
                text_len,
                token_len: 0,
                token_offset: 0,
            });
            file_offset += 4 + compressed.len() as u64;
            if (i + 1) % progress == 0 || i + 1 == texts.len() {
                eprintln!(
                    "  fsst passages {}/{} ({:.0}%)",
                    i + 1,
                    texts.len(),
                    100.0 * (i + 1) as f64 / texts.len() as f64
                );
            }
        }
        idx_file.write_all(bytemuck::cast_slice(&entries_buf))?;
        data_file.flush()?;
        idx_file.flush()?;
        data_file.get_ref().sync_all()?;
        idx_file.get_ref().sync_all()?;
        drop(data_file);
        drop(idx_file);
        drop(codec);

        Ok((Self::open(dir)?, train_ms))
    }

    /// Build a Zstd-dict compressed text-only passage store (Exp05).
    ///
    /// Trains a dictionary, packs passages into ~4 KiB uncompressed chunks, then
    /// Zstd-compresses each chunk. `passages.idx` retains O(1) lookup via
    /// `(chunk_offset, local_offset, text_len)`.
    pub fn build_zstd_texts(
        dir: impl AsRef<Path>,
        texts: &[String],
        dict_bytes: usize,
        dict_sample_n: usize,
        level: i32,
    ) -> Result<Self, PassageError> {
        Self::build_zstd_texts_chunked(
            dir,
            texts,
            dict_bytes,
            dict_sample_n,
            level,
            DEFAULT_ZSTD_CHUNK_TARGET,
        )
    }

    pub fn build_zstd_texts_chunked(
        dir: impl AsRef<Path>,
        texts: &[String],
        dict_bytes: usize,
        dict_sample_n: usize,
        level: i32,
        chunk_target: usize,
    ) -> Result<Self, PassageError> {
        let dir = dir.as_ref();
        if dir.exists() {
            let _ = std::fs::remove_dir_all(dir);
        }
        std::fs::create_dir_all(dir)?;

        let sample_n = dict_sample_n.min(texts.len()).max(1);
        let step = (texts.len() / sample_n).max(1);
        // Train on packed ~chunk_target windows for better dict coverage.
        let mut samples: Vec<Vec<u8>> = Vec::with_capacity(sample_n);
        for i in 0..sample_n {
            let mut buf = Vec::with_capacity(chunk_target);
            let mut j = (i * step) % texts.len();
            while buf.len() < chunk_target && samples.len() <= sample_n {
                buf.extend_from_slice(texts[j].as_bytes());
                buf.push(b'\n');
                j = (j + 1) % texts.len();
                if j == (i * step) % texts.len() {
                    break;
                }
            }
            samples.push(buf);
        }
        eprintln!(
            "training Zstd dict: samples={sample_n} dict_bytes={dict_bytes} level={level} chunk={chunk_target} …"
        );
        let t_dict = std::time::Instant::now();
        let dict = Self::train_zstd_dict(&samples, dict_bytes)?;
        let zstd_train_ms = t_dict.elapsed().as_secs_f64() * 1000.0;
        std::fs::write(dir.join("zstd.dict"), &dict)?;

        let manifest = PassageManifest {
            passages_zstd: true,
            passages_fsst: false,
            dict_file: "zstd.dict".into(),
            dict_bytes: dict.len(),
            n: texts.len(),
            zstd_level: level,
            codec: Some("zstd_dict_chunk4k".into()),
            chunk_target: Some(chunk_target),
            fsst_train_ms: None,
            fsst_n_symbols: None,
            zstd_train_ms: Some(zstd_train_ms),
        };
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;

        let codec = ZstdCodec::from_dict_bytes(dict, level)?;

        let mut data_file = BufWriter::with_capacity(
            8 * 1024 * 1024,
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(dir.join("passages.bin"))?,
        );
        let mut idx_file = BufWriter::with_capacity(
            8 * 1024 * 1024,
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(dir.join("passages.idx"))?,
        );

        let mut file_offset = 0u64;
        let mut chunk_plain = Vec::with_capacity(chunk_target + 1024);
        let mut chunk_meta: Vec<(u32, u32)> = Vec::new(); // (local_off, text_len)
        let mut pending_ids: Vec<usize> = Vec::new();
        let mut entries_buf: Vec<PassageIndexEntry> = Vec::with_capacity(texts.len());
        let progress = (texts.len() / 20).max(1);

        let flush_chunk = |chunk_plain: &mut Vec<u8>,
                           chunk_meta: &mut Vec<(u32, u32)>,
                           pending_ids: &mut Vec<usize>,
                           entries_buf: &mut Vec<PassageIndexEntry>,
                           data_file: &mut BufWriter<File>,
                           file_offset: &mut u64,
                           codec: &ZstdCodec|
         -> Result<(), PassageError> {
            if chunk_plain.is_empty() {
                return Ok(());
            }
            let unc_len = chunk_plain.len() as u32;
            let compressed = codec.compress(chunk_plain)?;
            let comp_len = compressed.len() as u32;
            let chunk_off = *file_offset;
            data_file.write_all(&unc_len.to_le_bytes())?;
            data_file.write_all(&comp_len.to_le_bytes())?;
            data_file.write_all(&compressed)?;
            *file_offset += 8 + compressed.len() as u64;
            for (&(local_off, text_len), _) in chunk_meta.iter().zip(pending_ids.iter()) {
                entries_buf.push(PassageIndexEntry {
                    file_offset: chunk_off,
                    text_len,
                    token_len: 0,
                    token_offset: local_off as u64,
                });
            }
            chunk_plain.clear();
            chunk_meta.clear();
            pending_ids.clear();
            Ok(())
        };

        for (i, text) in texts.iter().enumerate() {
            let plain = text.as_bytes();
            if !chunk_plain.is_empty() && chunk_plain.len() + plain.len() > chunk_target {
                flush_chunk(
                    &mut chunk_plain,
                    &mut chunk_meta,
                    &mut pending_ids,
                    &mut entries_buf,
                    &mut data_file,
                    &mut file_offset,
                    &codec,
                )?;
            }
            let local_off = chunk_plain.len() as u32;
            chunk_plain.extend_from_slice(plain);
            chunk_meta.push((local_off, plain.len() as u32));
            pending_ids.push(i);
            if (i + 1) % progress == 0 || i + 1 == texts.len() {
                eprintln!(
                    "  zstd passages {}/{} ({:.0}%)",
                    i + 1,
                    texts.len(),
                    100.0 * (i + 1) as f64 / texts.len() as f64
                );
            }
        }
        flush_chunk(
            &mut chunk_plain,
            &mut chunk_meta,
            &mut pending_ids,
            &mut entries_buf,
            &mut data_file,
            &mut file_offset,
            &codec,
        )?;

        // Write index in passage-id order (entries_buf already sequential).
        idx_file.write_all(bytemuck::cast_slice(&entries_buf))?;
        data_file.flush()?;
        idx_file.flush()?;
        data_file.get_ref().sync_all()?;
        idx_file.get_ref().sync_all()?;
        drop(data_file);
        drop(idx_file);
        drop(codec);

        Self::open(dir)
    }
}

fn cached_io_pool(workers: usize) -> Result<Arc<rayon::ThreadPool>, PassageError> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    if let Some(p) = guard.get(&workers) {
        return Ok(Arc::clone(p));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| PassageError::Io(std::io::Error::other(e)))?,
    );
    guard.insert(workers, Arc::clone(&pool));
    Ok(pool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_align_16kib() {
        assert_eq!(align_page(0), 0);
        assert_eq!(align_page(1), PAGE_ALIGN);
        assert_eq!(align_page(PAGE_ALIGN), PAGE_ALIGN);
        assert_eq!(align_page(PAGE_ALIGN + 1), PAGE_ALIGN * 2);
        assert_eq!(align(100, 64), 128);
    }

    #[test]
    fn zstd_roundtrip_exact_parity() {
        let texts: Vec<String> = (0..64)
            .map(|i| {
                format!(
                    "passage {i}: the quick brown fox jumps over the lazy dog near the river bank"
                )
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let zdir = dir.path().join("zstd");
        let store =
            PassageStore::build_zstd_texts(&zdir, &texts, 32 * 1024, 32, DEFAULT_ZSTD_LEVEL)
                .unwrap();
        assert!(store.is_zstd());
        for (i, t) in texts.iter().enumerate() {
            assert_eq!(&store.fetch_text(i as u64).unwrap(), t);
        }
        let ids: Vec<u64> = (0..64).collect();
        let fetched = store.fetch_many_parallel(&ids, 4).unwrap();
        assert_eq!(fetched.len(), 64);
        for (id, text) in fetched {
            assert_eq!(&text, &texts[id as usize]);
        }
    }

    #[test]
    fn uncompressed_open_without_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = PassageStore::open(dir.path()).unwrap();
        assert!(!store.is_zstd());
        store
            .append(PassageRecord {
                id: 0,
                text: "hello".into(),
                timestamp: 1,
                source: 2,
                meta: serde_json::json!({}),
                tokens: Vec::new(),
            })
            .unwrap();
        store.flush().unwrap();
        assert_eq!(store.fetch_text(0).unwrap(), "hello");
    }

    #[test]
    fn fsst_roundtrip_exact_parity() {
        let texts: Vec<String> = (0..128)
            .map(|i| {
                format!(
                    "passage {i}: the quick brown fox jumps over the lazy dog near the river bank #{i}"
                )
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let fdir = dir.path().join("fsst");
        let (store, train_ms) = PassageStore::build_fsst_texts(&fdir, &texts, 64).unwrap();
        assert!(store.is_fsst());
        assert!(train_ms < 5_000.0, "train_ms={train_ms}");
        for (i, t) in texts.iter().enumerate() {
            assert_eq!(&store.fetch_text(i as u64).unwrap(), t);
        }
        let ids: Vec<u64> = (0..128).collect();
        let fetched = store.fetch_many_parallel(&ids, 4).unwrap();
        assert_eq!(fetched.len(), 128);
        for (id, text) in fetched {
            assert_eq!(&text, &texts[id as usize]);
        }
    }

    #[test]
    fn fsst_thousand_passage_byte_exact_parity() {
        let texts: Vec<String> = (0..1_000)
            .map(|i| {
                format!(
                    "doc-{i}: MS MARCO style passage with repeated tokens tokens tokens {i} end"
                )
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let fdir = dir.path().join("fsst1k");
        let (store, _) = PassageStore::build_fsst_texts(&fdir, &texts, 256).unwrap();
        let mut ok = 0usize;
        for (i, t) in texts.iter().enumerate() {
            if store.fetch_text(i as u64).unwrap() == *t {
                ok += 1;
            }
        }
        assert_eq!(ok, 1_000);
    }

    #[test]
    fn fsst_wal_append_uses_loaded_symbol_table() {
        let train_texts: Vec<String> = (0..64)
            .map(|i| format!("train sample {i} the quick brown fox"))
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let fdir = dir.path().join("fsst_wal");
        let (store, _) = PassageStore::build_fsst_texts(&fdir, &train_texts, 32).unwrap();
        drop(store);

        // Re-open and append a new passage — must compress with loaded table.
        let mut store = PassageStore::open(&fdir).unwrap();
        assert!(store.is_fsst());
        let new_id = store
            .append(PassageRecord {
                id: 0,
                text: "wal ingested passage the quick brown fox".into(),
                timestamp: 9,
                source: 1,
                meta: serde_json::json!({}),
                tokens: Vec::new(),
            })
            .unwrap();
        store.flush().unwrap();
        assert_eq!(
            store.fetch_text(new_id).unwrap(),
            "wal ingested passage the quick brown fox"
        );
        // Codec-aware fetch_record works for both text-only FSST and WAL-appended FSST.
        assert_eq!(store.fetch_record(0).unwrap().text, train_texts[0]);
        let wal_rec = store.fetch_record(new_id).unwrap();
        assert_eq!(wal_rec.text, "wal ingested passage the quick brown fox");
        assert_eq!(wal_rec.timestamp, 9);
        assert_eq!(wal_rec.source, 1);
    }

    #[test]
    fn zstd_rejects_append_and_supports_fetch_record() {
        let texts: Vec<String> = (0..32)
            .map(|i| format!("zstd passage {i} quick brown fox"))
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let zdir = dir.path().join("zstd_cross");
        let mut store =
            PassageStore::build_zstd_texts(&zdir, &texts, 32 * 1024, 16, DEFAULT_ZSTD_LEVEL)
                .unwrap();
        assert_eq!(store.fetch_record(0).unwrap().text, texts[0]);
        assert!(store
            .append(PassageRecord {
                id: 0,
                text: "fail".into(),
                timestamp: 0,
                source: 0,
                meta: serde_json::json!({}),
                tokens: Vec::new(),
            })
            .is_err());
    }

    #[test]
    fn fsst_empty_table_roundtrip() {
        let texts: Vec<String> = vec![String::new(); 8];
        let dir = tempfile::tempdir().unwrap();
        let fdir = dir.path().join("fsst_empty");
        let (store, _) = PassageStore::build_fsst_texts(&fdir, &texts, 8).unwrap();
        drop(store);

        let reopened = PassageStore::open(&fdir).unwrap();
        assert!(reopened.is_fsst());
        assert_eq!(reopened.len(), 8);
        assert_eq!(reopened.fetch_text(0).unwrap(), "");
    }

    #[test]
    fn open_or_init_fsst_compresses_from_ordinal_zero_and_sync_all_persists() {
        let dir = tempfile::tempdir().unwrap();
        let fdir = dir.path().join("fsst_init");

        // Empty store initialized with default bootstrap samples compresses ordinal 0 via FSST.
        let mut store = PassageStore::open_or_init_fsst(&fdir, &[]).unwrap();
        assert!(store.is_fsst());
        assert!(store.fsst_n_symbols().unwrap_or(0) > 0);
        let orig_table_len = store.fsst_table_len().unwrap();

        let id0 = store
            .append(PassageRecord {
                id: 0,
                text: "ordinal zero passage compressed immediately with FSST symbol table".into(),
                timestamp: 1_700_000_000,
                source: crate::block::source::IMAGE,
                meta: serde_json::json!({"uri": "file:///data/img0.png"}),
                tokens: vec![10, 20, 30],
            })
            .unwrap();
        assert_eq!(id0, 0);
        let id1 = store
            .append(PassageRecord {
                id: 0,
                text: "second multimodal record with audio source bit".into(),
                timestamp: 1_700_000_005,
                source: crate::block::source::AUDIO | crate::block::source::VIDEO,
                meta: serde_json::json!({"duration_ms": 2500}),
                tokens: Vec::new(),
            })
            .unwrap();
        assert_eq!(id1, 1);
        store.sync_all().unwrap();
        drop(store);

        // Reopen via `open_or_init_fsst` with different samples — existing manifest/table must win.
        let reopened =
            PassageStore::open_or_init_fsst(&fdir, &["ignored sample on existing store"]).unwrap();
        assert!(reopened.is_fsst());
        assert_eq!(reopened.fsst_table_len().unwrap(), orig_table_len);
        assert_eq!(reopened.len(), 2);

        let rec0 = reopened.fetch_record(0).unwrap();
        assert_eq!(
            rec0.text,
            "ordinal zero passage compressed immediately with FSST symbol table"
        );
        assert_eq!(rec0.timestamp, 1_700_000_000);
        assert_eq!(rec0.source, crate::block::source::IMAGE);
        assert_eq!(rec0.meta["uri"], "file:///data/img0.png");
        assert_eq!(rec0.tokens, vec![10, 20, 30]);

        let rec1 = reopened.fetch_record(1).unwrap();
        assert_eq!(rec1.text, "second multimodal record with audio source bit");
        assert_eq!(
            rec1.source,
            crate::block::source::AUDIO | crate::block::source::VIDEO
        );
        assert_eq!(rec1.meta["duration_ms"], 2500);
    }
}
