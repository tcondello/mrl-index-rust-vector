//! Zero-config & zero-OOM streaming index builders (`IndexBuilder`).
//!
//! Consolidates the canonical Pass-1 / Pass-2 build pipeline for `mrl-index` inside the core
//! crate so Rust applications, CLI tools, and Python bindings share one implementation:
//!
//! - **Pass 1:** Bounded-RAM reservoir sample → mandatory `OrthogonalRotation` SVD (`Q_init` +
//!   rotated corpus mean `μ_rot`, v2) → auto-rank `stage2_dims` → centered document projection →
//!   `EdenFit` 4-bit prefix quantizer → `e-means` IVF centroids.
//! - **Pass 2:** Streaming chunked centered projection → `stage2.bin` (`Int8`) + `PaxBlock64` v2
//!   IVF cluster slabs + optional `FSST` compressed `PassageStore`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use half::f16;

use crate::block::{source, PaxBlock64, MRL_PREFIX_DIMS, RABITQ_DIMS, VECTORS_PER_BLOCK};
use crate::config::{EngineConfig, PassageCompression, Stage2IoMode};
use crate::eden::EdenFit;
use crate::encoder::{EdenPrefixEncoder, Encoder};
use crate::ivf::{
    assign_centroids_auto_batch, fit_emeans_assign_opts, save_ivf_index, FitEmeansOpts, IvfIndex,
};
use crate::live_ivf::LiveIvfIndex;
use crate::metadata::{MetadataDoc, MetadataIndex};
use crate::passage::{FsstPassageWriter, PassageStore, DEFAULT_FSST_SAMPLE_N};
use crate::rotation::OrthogonalRotation;
use crate::stage2::{Stage2Bits, Stage2QuantMode, Stage2Writer};

const SLICE_PASS1_SAMPLE: usize = 250_000;
const STREAM_SVD_SAMPLE_CAP: usize = 50_000;
const STREAM_BATCH_ROWS: usize = 8_192;
const DEFAULT_SEED: u64 = 42;

/// Binary element type for streaming vector files (`build_from_files`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDtype {
    F32,
    F16,
}

impl StreamDtype {
    /// Parse a dtype string (`"f32"`, `"float32"`, `"f16"`, `"float16"`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(Self::F32),
            "f16" | "float16" => Ok(Self::F16),
            other => Err(format!(
                "unsupported dtype '{other}' (expected 'f32'/'float32' or 'f16'/'float16')"
            )),
        }
    }

    /// Bytes per scalar element.
    #[inline]
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    /// Decode little-endian raw bytes into `f32` output slice.
    pub fn decode_into(self, raw: &[u8], out: &mut [f32]) {
        match self {
            Self::F32 => {
                for (slot, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *slot = f32::from_le_bytes(*chunk);
                }
            }
            Self::F16 => {
                for (slot, chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *slot = f16::from_le_bytes(*chunk).to_f32();
                }
            }
        }
    }
}

/// Line format for optional streaming payload/text files (`build_from_files`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextsFormat {
    Tsv,
    Jsonl,
    Txt,
}

impl TextsFormat {
    /// Resolve format from string (`"auto"`, `"tsv"`, `"jsonl"`, `"txt"`) and file extension.
    pub fn resolve(fmt: &str, path: &Path) -> Result<Self, String> {
        match fmt.to_ascii_lowercase().as_str() {
            "auto" => {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                match ext.as_str() {
                    "tsv" => Ok(Self::Tsv),
                    "jsonl" | "ndjson" => Ok(Self::Jsonl),
                    _ => Ok(Self::Txt),
                }
            }
            "tsv" => Ok(Self::Tsv),
            "jsonl" | "ndjson" => Ok(Self::Jsonl),
            "txt" | "lines" => Ok(Self::Txt),
            other => Err(format!(
                "unsupported texts_format '{other}' (expected 'auto', 'tsv', 'jsonl', or 'txt')"
            )),
        }
    }

    /// Parse a single text/payload line according to `self`.
    pub fn parse_line(self, line: &str) -> Result<String, String> {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        match self {
            Self::Txt => Ok(trimmed.to_string()),
            Self::Tsv => match trimmed.split_once('\t') {
                Some((_, text)) => Ok(text.to_string()),
                None => Ok(trimmed.to_string()),
            },
            Self::Jsonl => {
                let val: serde_json::Value = serde_json::from_str(trimmed)
                    .map_err(|e| format!("parse texts JSONL row failed: {e}"))?;
                let title = val
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                let text = val
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if title.is_empty() {
                    Ok(text.to_string())
                } else if text.is_empty() {
                    Ok(title.to_string())
                } else {
                    Ok(format!("{title} — {text}"))
                }
            }
        }
    }
}

/// Options for [`IndexBuilder::build_from_files`].
#[derive(Debug, Clone, Copy)]
pub struct BuildFromFilesOpts<'a> {
    /// Optional line-delimited text/payload file (`tsv`, `jsonl`, or `txt`).
    pub texts_path: Option<&'a Path>,
    /// Resolved text format (required when `texts_path` is `Some`).
    pub texts_format: TextsFormat,
    /// Optional explicit IVF cluster count (`None` selects `sqrt(N)` clamped to `[16, 4096]`).
    pub nlist: Option<usize>,
    /// Pass-1 reservoir sample size (defaults to `250_000`).
    pub sample_size: usize,
}

impl Default for BuildFromFilesOpts<'_> {
    fn default() -> Self {
        Self {
            texts_path: None,
            texts_format: TextsFormat::Txt,
            nlist: None,
            sample_size: 250_000,
        }
    }
}

/// Result returned by [`IndexBuilder`] containing the opened live IVF index and optional FSST store.
pub struct BuiltIndex {
    pub live: LiveIvfIndex,
    pub passages: Option<PassageStore>,
}

fn build_sample(vectors: &[f32], n: usize, dims: usize, max_sample: usize) -> (Vec<f32>, usize) {
    let take = n.min(max_sample);
    if take == n {
        return (vectors.to_vec(), n);
    }
    let step = (n / take).max(1);
    let mut sample = Vec::with_capacity(take * dims);
    for i in 0..take {
        let idx = (i * step) % n;
        sample.extend_from_slice(&vectors[idx * dims..(idx + 1) * dims]);
    }
    (sample, take)
}

fn sample_embeddings_from_file(
    emb_path: &Path,
    total_rows: usize,
    dims: usize,
    dtype: StreamDtype,
    target_sample: usize,
) -> Result<(Vec<f32>, usize), String> {
    let n_sample = target_sample.min(total_rows).max(1);
    let step = (total_rows / n_sample).max(1);
    let row_bytes = dims * dtype.elem_bytes();
    let mut f = File::open(emb_path)
        .map_err(|e| format!("open vectors file {} failed: {e}", emb_path.display()))?;
    let mut out = vec![0.0f32; n_sample * dims];
    let mut raw_row = vec![0u8; row_bytes];
    for i in 0..n_sample {
        let row_idx = (i * step).min(total_rows - 1);
        f.seek(SeekFrom::Start((row_idx * row_bytes) as u64))
            .map_err(|e| format!("seek vectors file failed: {e}"))?;
        f.read_exact(&mut raw_row)
            .map_err(|e| format!("read vectors sample row {row_idx} failed: {e}"))?;
        dtype.decode_into(&raw_row, &mut out[i * dims..(i + 1) * dims]);
    }
    Ok((out, n_sample))
}

fn sample_texts_from_file(
    texts_path: &Path,
    fmt: TextsFormat,
    max_samples: usize,
) -> Result<Vec<String>, String> {
    let f = File::open(texts_path)
        .map_err(|e| format!("open texts file {} failed: {e}", texts_path.display()))?;
    let reader = BufReader::with_capacity(2 * 1024 * 1024, f);
    let mut samples = Vec::with_capacity(max_samples);
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("read texts sample failed: {e}"))?;
        if fmt == TextsFormat::Jsonl && line.trim().is_empty() {
            continue;
        }
        samples.push(fmt.parse_line(&line)?);
        if samples.len() >= max_samples {
            break;
        }
    }
    if samples.is_empty() {
        return Err(format!("texts file {} is empty", texts_path.display()));
    }
    Ok(samples)
}

/// Canonical zero-config index builder for `mrl-index`.
pub struct IndexBuilder;

impl IndexBuilder {
    /// Build a zero-config index from an in-memory row-major `n × dims` `f32` slice.
    pub fn build_from_slice(
        dir: impl AsRef<Path>,
        vectors: &[f32],
        n: usize,
        dims: usize,
        texts: Option<&[String]>,
        nlist: Option<usize>,
    ) -> Result<BuiltIndex, String> {
        Self::build_from_slice_with_metadata(dir, vectors, n, dims, texts, None, nlist)
    }

    /// Build a zero-config index from an in-memory row-major `n × dims` `f32` slice with
    /// optional per-document [`MetadataDoc`]s persisted as physical-slot-aligned `metadata.bin`.
    pub fn build_from_slice_with_metadata(
        dir: impl AsRef<Path>,
        vectors: &[f32],
        n: usize,
        dims: usize,
        texts: Option<&[String]>,
        metadata: Option<&[MetadataDoc]>,
        nlist: Option<usize>,
    ) -> Result<BuiltIndex, String> {
        let min_dims = MRL_PREFIX_DIMS + RABITQ_DIMS;
        if dims < min_dims {
            return Err(format!(
                "embedding dims must be >= {min_dims} (prefix + mid-band), got {dims}"
            ));
        }
        if n == 0 {
            return Err("vectors must be non-empty".into());
        }
        if vectors.len() != n * dims {
            return Err(format!(
                "vectors len ({}) != n*dims ({n}*{dims}={})",
                vectors.len(),
                n * dims
            ));
        }
        if let Some(ts) = texts {
            if ts.len() != n {
                return Err(format!(
                    "texts length ({}) must match vectors rows ({n})",
                    ts.len()
                ));
            }
        }
        if let Some(ms) = metadata {
            if ms.len() != n {
                return Err(format!(
                    "metadata length ({}) must match vectors rows ({n})",
                    ms.len()
                ));
            }
        }
        if let Some(nl) = nlist {
            if nl == 0 {
                return Err("nlist must be >= 1".into());
            }
        }

        let dir = dir.as_ref();
        fs::create_dir_all(dir).map_err(|e| format!("create dir failed: {e}"))?;
        // Remove stale delta/passages/metadata from any previous build in the same directory so
        // `LiveIvfIndex::open` or `MrlIndex.open` never replays obsolete WAL, text, or metadata rows.
        for stale in ["delta", "passages"] {
            let p = dir.join(stale);
            if p.exists() {
                fs::remove_dir_all(&p)
                    .map_err(|e| format!("clean stale {} failed: {e}", p.display()))?;
            }
        }
        let stale_meta = dir.join("metadata.bin");
        if stale_meta.exists() {
            let _ = fs::remove_file(&stale_meta);
        }

        // --- Pass 1: Bounded-RAM sampling (SVD + auto-rank stage2_dims + EDEN + e-means) ---
        let t_p1 = Instant::now();
        let (sample_raw, n_sample) = build_sample(vectors, n, dims, SLICE_PASS1_SAMPLE);
        let svd_n = n_sample.min(STREAM_SVD_SAMPLE_CAP);
        let svd_stride = (n_sample / svd_n).max(1);
        let mut svd_sample = Vec::with_capacity(svd_n * dims);
        for i in 0..svd_n {
            let src_i = (i * svd_stride).min(n_sample - 1);
            svd_sample.extend_from_slice(&sample_raw[src_i * dims..(src_i + 1) * dims]);
        }
        let rot = OrthogonalRotation::fit_svd_from_sample(&svd_sample, svd_n, dims)
            .map_err(|e| format!("SVD rotation fit failed: {e}"))?;
        drop(svd_sample);
        let stage2_dims = rot.recommended_stage2_dims();
        rot.save_dir(dir)
            .map_err(|e| format!("save rotation.f32 failed: {e}"))?;

        let sample_rot = rot.rotate_batch(&sample_raw, n_sample);
        drop(sample_raw);

        let eden = EdenFit::fit_prefix(
            (0..n_sample).map(|i| &sample_rot[i * dims..(i + 1) * dims]),
            4,
            DEFAULT_SEED,
        );
        eden.save_json(dir.join("eden_prefix.json"))
            .map_err(|e| format!("save eden_prefix.json failed: {e}"))?;

        let requested_nlist = nlist
            .unwrap_or_else(|| ((n as f64).sqrt().round() as usize).clamp(16, 4096))
            .min(n)
            .min(n_sample);
        let use_bootstrap = n < 16 || requested_nlist < 16;

        let (ivf_nlist, ivf_nprobe) = if use_bootstrap {
            (Some(0), Some(1))
        } else {
            (Some(requested_nlist), Some(64.min(requested_nlist)))
        };

        let cfg = EngineConfig {
            embed_dims: dims,
            ivf_nlist,
            ivf_nprobe,
            stage2_rerank: true,
            stage2_bits: 8,
            stage2_dims: Some(stage2_dims),
            stage2_top_k: 256,
            stage2_io_mode: Stage2IoMode::ParallelPread,
            passage_compression: PassageCompression::Fsst,
            temporal_filter_enable: false,
            ..EngineConfig::default()
        };
        cfg.validate()
            .map_err(|e| format!("invalid engine config: {e}"))?;
        let cfg_json = serde_json::to_string_pretty(&cfg)
            .map_err(|e| format!("serialize config.json failed: {e}"))?;
        fs::write(dir.join("config.json"), cfg_json)
            .map_err(|e| format!("write config.json failed: {e}"))?;

        // Optional per-passage FSST text store.
        let passages = if let Some(ts) = texts {
            let (ps, _build_ms) =
                PassageStore::build_fsst_texts(dir.join("passages"), ts, DEFAULT_FSST_SAMPLE_N)
                    .map_err(|e| format!("build FSST passages failed: {e}"))?;
            Some(ps)
        } else {
            None
        };

        if use_bootstrap {
            drop(sample_rot);
            let mut s2_writer = Stage2Writer::create(
                dir.join("stage2.bin"),
                n,
                stage2_dims,
                Stage2QuantMode::Full4Bit,
                Stage2Bits::Bit8,
            )
            .map_err(|e| format!("create stage2.bin failed: {e}"))?;
            let mut live =
                LiveIvfIndex::create_bootstrap(dir, cfg.clone(), eden.clone(), rot.clone())
                    .map_err(|e| format!("create bootstrap index failed: {e}"))?;
            let mut rot_row = vec![0.0f32; dims];
            for i in 0..n {
                rot.rotate_query_into(&vectors[i * dims..(i + 1) * dims], &mut rot_row);
                s2_writer
                    .write_batch(&rot_row, 1, dims)
                    .map_err(|e| format!("write stage2.bin failed: {e}"))?;
                live.delta
                    .append(i as u64, &rot_row, 0, source::DOC)
                    .map_err(|e| format!("bootstrap delta append failed: {e}"))?;
            }
            if let Some(ms) = metadata {
                let mut dm = MetadataIndex::new();
                for (i, doc) in ms.iter().enumerate() {
                    if !doc.is_empty() {
                        dm.insert_doc(i as u32, doc);
                    }
                }
                if !dm.is_empty() {
                    dm.save(dir.join("delta").join("delta_metadata.bin"))
                        .map_err(|e| format!("save delta_metadata.bin failed: {e}"))?;
                }
            }
            live.next_id = n as u64;
            drop(live);
            s2_writer
                .finish()
                .map_err(|e| format!("finish stage2.bin failed: {e}"))?;
            let live = LiveIvfIndex::open(dir, cfg, eden)
                .map_err(|e| format!("open bootstrap index failed: {e}"))?;
            return Ok(BuiltIndex { live, passages });
        }

        // Fit IVF centroids on bounded Pass-1 sample before freeing `sample_rot`.
        let nlist_eff = requested_nlist;
        let emeans_opts = FitEmeansOpts::from_engine(&cfg);
        let fit = fit_emeans_assign_opts(
            |i| &sample_rot[i * dims..(i + 1) * dims],
            n_sample,
            nlist_eff,
            dims,
            DEFAULT_SEED,
            emeans_opts,
        );
        drop(sample_rot);
        let pass1_s = t_p1.elapsed().as_secs_f64();

        // --- Pass 2: Chunked rotate + Stage-2 write + PaxBlock64 v2 IVF encode ---
        let encoder = EdenPrefixEncoder::new(dims, eden.clone());
        let mut s2_writer = Stage2Writer::create(
            dir.join("stage2.bin"),
            n,
            stage2_dims,
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .map_err(|e| format!("create stage2.bin failed: {e}"))?;

        struct Pending {
            ids: Vec<u32>,
            f32s: Vec<f32>,
            max_r2: f32,
        }
        let mut pending: Vec<Option<Pending>> = (0..nlist_eff).map(|_| None).collect();
        let mut cluster_blocks: Vec<Vec<PaxBlock64>> = vec![Vec::new(); nlist_eff];
        let mut cluster_perms: Vec<Vec<[u32; VECTORS_PER_BLOCK]>> = vec![Vec::new(); nlist_eff];
        let mut cluster_radius = vec![0.0f32; nlist_eff];

        let flush_pending = |c: usize,
                             p: &mut Pending,
                             cluster_blocks: &mut [Vec<PaxBlock64>],
                             cluster_perms: &mut [Vec<[u32; VECTORS_PER_BLOCK]>],
                             cluster_radius: &mut [f32]| {
            let count = p.ids.len();
            if count == 0 {
                return;
            }
            let mut refs: Vec<&[f32]> = Vec::with_capacity(count);
            for i in 0..count {
                refs.push(&p.f32s[i * dims..(i + 1) * dims]);
            }
            let ts = p.ids.clone();
            let src = vec![source::DOC; count];
            let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
            slot_rows[..count].copy_from_slice(&p.ids);
            let mut block = encoder.encode_block(&refs, &ts, &src);
            block.header.coarse_cluster_id = c as u16;
            let radius = p.max_r2.sqrt();
            block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
            block.recompute_crc();
            cluster_blocks[c].push(block);
            cluster_perms[c].push(slot_rows);
            cluster_radius[c] = cluster_radius[c].max(radius);
            p.ids.clear();
            p.f32s.clear();
            p.max_r2 = 0.0;
        };

        let mut rot_buf = vec![0.0f32; STREAM_BATCH_ROWS.min(n) * dims];
        let mut done = 0usize;
        while done < n {
            let take = (n - done).min(STREAM_BATCH_ROWS);
            rot.rotate_batch_into(
                &vectors[done * dims..(done + take) * dims],
                take,
                &mut rot_buf[..take * dims],
            );
            s2_writer
                .write_batch(&rot_buf[..take * dims], take, dims)
                .map_err(|e| format!("write stage2.bin failed: {e}"))?;

            let assigns = assign_centroids_auto_batch(
                &rot_buf[..take * dims],
                take,
                dims,
                &fit.centroids,
                &fit.centroids_mrl,
                nlist_eff,
                fit.omeans.as_ref(),
                cfg.omeans_probe_cells.max(1),
            );
            for (r, &c_u16) in assigns.iter().enumerate() {
                let c = c_u16 as usize;
                let row = &rot_buf[r * dims..(r + 1) * dims];
                let cbase = c * dims;
                let mut r2 = 0.0f32;
                for (v, &cval) in row.iter().zip(&fit.centroids[cbase..cbase + dims]) {
                    let diff = v - cval;
                    r2 += diff * diff;
                }
                if pending[c].is_none() {
                    pending[c] = Some(Pending {
                        ids: Vec::with_capacity(VECTORS_PER_BLOCK),
                        f32s: Vec::with_capacity(VECTORS_PER_BLOCK * dims),
                        max_r2: 0.0,
                    });
                }
                let p = pending[c].as_mut().unwrap();
                p.ids.push((done + r) as u32);
                p.f32s.extend_from_slice(row);
                p.max_r2 = p.max_r2.max(r2);
                if p.ids.len() == VECTORS_PER_BLOCK {
                    flush_pending(
                        c,
                        p,
                        &mut cluster_blocks,
                        &mut cluster_perms,
                        &mut cluster_radius,
                    );
                }
            }
            done += take;
        }
        drop(rot_buf);

        for (c, slot) in pending.iter_mut().enumerate() {
            if let Some(p) = slot.as_mut() {
                flush_pending(
                    c,
                    p,
                    &mut cluster_blocks,
                    &mut cluster_perms,
                    &mut cluster_radius,
                );
            }
        }
        drop(pending);
        s2_writer
            .finish()
            .map_err(|e| format!("finish stage2.bin failed: {e}"))?;

        let mut all_blocks = Vec::new();
        let mut row_perm = Vec::new();
        let mut cluster_ranges = Vec::with_capacity(nlist_eff);
        for c in 0..nlist_eff {
            let start = all_blocks.len() as u32;
            all_blocks.append(&mut cluster_blocks[c]);
            for perm in cluster_perms[c].drain(..) {
                row_perm.extend_from_slice(&perm);
            }
            cluster_ranges.push((start, all_blocks.len() as u32));
        }
        let active_per_block = if all_blocks.is_empty() {
            0.0
        } else {
            n as f64 / all_blocks.len() as f64
        };
        let ivf = IvfIndex {
            nlist: nlist_eff,
            cluster_dims: dims,
            centroids: fit.centroids,
            centroids_mrl: fit.centroids_mrl,
            omeans: fit.omeans,
            cluster_ranges,
            row_perm,
            cluster_radius,
            pass1_secs: pass1_s,
            active_per_block,
            next_id: n as u64,
        };
        save_ivf_index(dir, &all_blocks, &ivf)
            .map_err(|e| format!("save IVF index failed: {e}"))?;
        if let Some(ms) = metadata {
            let mut logical_meta = MetadataIndex::new();
            for (i, doc) in ms.iter().enumerate() {
                if !doc.is_empty() {
                    logical_meta.insert_doc(i as u32, doc);
                }
            }
            if !logical_meta.is_empty() {
                let mut phys_meta = logical_meta.remap_by_row_perm(&ivf.row_perm);
                phys_meta
                    .save(dir.join("metadata.bin"))
                    .map_err(|e| format!("save metadata.bin failed: {e}"))?;
            }
        }
        drop((all_blocks, ivf));

        let live = LiveIvfIndex::open(dir, cfg, eden)
            .map_err(|e| format!("open built index failed: {e}"))?;

        Ok(BuiltIndex { live, passages })
    }

    /// Zero-OOM streaming index builder directly from raw binary embeddings (`f32`/`f16`) and
    /// optional line-delimited text file (`tsv`, `jsonl`, or `txt`).
    pub fn build_from_files(
        dir: impl AsRef<Path>,
        vectors_path: impl AsRef<Path>,
        dims: usize,
        dtype: StreamDtype,
        opts: BuildFromFilesOpts<'_>,
    ) -> Result<BuiltIndex, String> {
        let min_dims = MRL_PREFIX_DIMS + RABITQ_DIMS;
        if dims < min_dims {
            return Err(format!(
                "embedding dims must be >= {min_dims} (prefix + mid-band), got {dims}"
            ));
        }
        if let Some(nl) = opts.nlist {
            if nl == 0 {
                return Err("nlist must be >= 1".into());
            }
        }
        if opts.sample_size == 0 {
            return Err("sample_size must be >= 1".into());
        }

        let dir = dir.as_ref();
        let emb_path = vectors_path.as_ref();
        let row_bytes = dims * dtype.elem_bytes();
        let emb_bytes = fs::metadata(emb_path)
            .map_err(|e| format!("missing vectors file {}: {e}", emb_path.display()))?
            .len() as usize;
        if emb_bytes == 0 {
            return Err(format!("vectors file {} is empty", emb_path.display()));
        }
        if !emb_bytes.is_multiple_of(row_bytes) {
            return Err(format!(
                "vectors file size ({emb_bytes} B) is not divisible by row size ({row_bytes} B for dims={dims})"
            ));
        }
        let total_rows = emb_bytes / row_bytes;
        if let Some(tp) = opts.texts_path {
            if !tp.is_file() {
                return Err(format!("missing texts file {}", tp.display()));
            }
        }

        fs::create_dir_all(dir).map_err(|e| format!("create dir failed: {e}"))?;
        // Remove stale delta/passages from any previous build in the same directory so
        // `LiveIvfIndex::open` or `MrlIndex.open` never replays obsolete WAL or text rows.
        for stale in ["delta", "passages"] {
            let p = dir.join(stale);
            if p.exists() {
                fs::remove_dir_all(&p)
                    .map_err(|e| format!("clean stale {} failed: {e}", p.display()))?;
            }
        }

        // --- Pass 1: Bounded-RAM sampling (SVD + auto-rank stage2_dims + EDEN + e-means + FSST) ---
        let t_p1 = Instant::now();
        let (sample_raw, n_sample) =
            sample_embeddings_from_file(emb_path, total_rows, dims, dtype, opts.sample_size)?;

        let svd_n = n_sample.min(STREAM_SVD_SAMPLE_CAP);
        let svd_stride = (n_sample / svd_n).max(1);
        let mut svd_sample = Vec::with_capacity(svd_n * dims);
        for i in 0..svd_n {
            let src_i = (i * svd_stride).min(n_sample - 1);
            svd_sample.extend_from_slice(&sample_raw[src_i * dims..(src_i + 1) * dims]);
        }
        let rotation = OrthogonalRotation::fit_svd_from_sample(&svd_sample, svd_n, dims)
            .map_err(|e| format!("SVD rotation fit failed: {e}"))?;
        drop(svd_sample);
        let auto_stage2_dims = rotation.recommended_stage2_dims();
        rotation
            .save_dir(dir)
            .map_err(|e| format!("save rotation.f32 failed: {e}"))?;

        let sample_rot = rotation.rotate_batch(&sample_raw, n_sample);
        drop(sample_raw);

        let eden = EdenFit::fit_prefix(
            (0..n_sample).map(|i| &sample_rot[i * dims..(i + 1) * dims]),
            4,
            DEFAULT_SEED,
        );
        eden.save_json(dir.join("eden_prefix.json"))
            .map_err(|e| format!("save eden_prefix.json failed: {e}"))?;

        let requested_nlist = opts
            .nlist
            .unwrap_or_else(|| ((total_rows as f64).sqrt().round() as usize).clamp(16, 4096))
            .min(total_rows)
            .min(n_sample);
        let use_bootstrap = total_rows < 16 || requested_nlist < 16;

        let (ivf_nlist, ivf_nprobe) = if use_bootstrap {
            (Some(0), Some(1))
        } else {
            (Some(requested_nlist), Some(64.min(requested_nlist)))
        };

        let cfg = EngineConfig {
            embed_dims: dims,
            ivf_nlist,
            ivf_nprobe,
            stage2_rerank: true,
            stage2_bits: 8,
            stage2_dims: Some(auto_stage2_dims),
            stage2_top_k: 256,
            stage2_io_mode: Stage2IoMode::ParallelPread,
            passage_compression: PassageCompression::Fsst,
            temporal_filter_enable: false,
            ..EngineConfig::default()
        };
        cfg.validate()
            .map_err(|e| format!("invalid engine config: {e}"))?;
        let cfg_json = serde_json::to_string_pretty(&cfg)
            .map_err(|e| format!("serialize config.json failed: {e}"))?;
        fs::write(dir.join("config.json"), cfg_json)
            .map_err(|e| format!("write config.json failed: {e}"))?;

        let mut fsst_writer = if let Some(tp) = opts.texts_path {
            let samples = sample_texts_from_file(tp, opts.texts_format, DEFAULT_FSST_SAMPLE_N)?;
            let refs: Vec<&[u8]> = samples.iter().map(|s| s.as_bytes()).collect();
            let w = FsstPassageWriter::create(dir.join("passages"), &refs)
                .map_err(|e| format!("create FSST passage writer failed: {e}"))?;
            Some(w)
        } else {
            None
        };

        if use_bootstrap {
            let mut s2_writer = Stage2Writer::create(
                dir.join("stage2.bin"),
                total_rows,
                auto_stage2_dims,
                Stage2QuantMode::Full4Bit,
                Stage2Bits::Bit8,
            )
            .map_err(|e| format!("create stage2.bin failed: {e}"))?;
            let mut live =
                LiveIvfIndex::create_bootstrap(dir, cfg.clone(), eden.clone(), rotation.clone())
                    .map_err(|e| format!("create bootstrap index failed: {e}"))?;
            let mut emb_reader = BufReader::new(
                File::open(emb_path).map_err(|e| format!("open vectors file failed: {e}"))?,
            );
            let mut text_reader = match opts.texts_path {
                Some(tp) => Some(BufReader::new(
                    File::open(tp).map_err(|e| format!("open texts file failed: {e}"))?,
                )),
                None => None,
            };
            let mut raw_row = vec![0u8; row_bytes];
            let mut f32_row = vec![0.0f32; dims];
            let mut rot_row = vec![0.0f32; dims];
            let mut line_buf = String::new();
            for i in 0..total_rows {
                emb_reader
                    .read_exact(&mut raw_row)
                    .map_err(|e| format!("read vector row {i} failed: {e}"))?;
                dtype.decode_into(&raw_row, &mut f32_row);
                rotation.rotate_query_into(&f32_row, &mut rot_row);
                s2_writer
                    .write_batch(&rot_row, 1, dims)
                    .map_err(|e| format!("write stage2.bin failed: {e}"))?;
                live.delta
                    .append(i as u64, &rot_row, 0, source::DOC)
                    .map_err(|e| format!("bootstrap delta append failed: {e}"))?;
                if let (Some(tr), Some(fw)) = (text_reader.as_mut(), fsst_writer.as_mut()) {
                    loop {
                        line_buf.clear();
                        let nread = tr
                            .read_line(&mut line_buf)
                            .map_err(|e| format!("read texts line {i} failed: {e}"))?;
                        if nread == 0 {
                            return Err(format!(
                                "texts file ended early at row {i} (expected {total_rows})"
                            ));
                        }
                        if opts.texts_format != TextsFormat::Jsonl || !line_buf.trim().is_empty() {
                            break;
                        }
                    }
                    let txt = opts.texts_format.parse_line(&line_buf)?;
                    fw.write_text(&txt)
                        .map_err(|e| format!("write FSST passage {i} failed: {e}"))?;
                }
            }
            if let Some(tr) = text_reader.as_mut() {
                ensure_no_extra_text_lines(tr, opts.texts_format, total_rows)?;
            }
            live.next_id = total_rows as u64;
            drop(live);
            s2_writer
                .finish()
                .map_err(|e| format!("finish stage2.bin failed: {e}"))?;
            let passages = if let Some(fw) = fsst_writer {
                let n_passages = fw
                    .finish()
                    .map_err(|e| format!("finish FSST passages failed: {e}"))?;
                if n_passages != total_rows {
                    return Err(format!(
                        "FSST passages written ({n_passages}) != total_rows ({total_rows})"
                    ));
                }
                Some(
                    PassageStore::open(dir.join("passages"))
                        .map_err(|e| format!("open PassageStore failed: {e}"))?,
                )
            } else {
                None
            };
            let live = LiveIvfIndex::open(dir, cfg, eden)
                .map_err(|e| format!("open bootstrap index failed: {e}"))?;
            return Ok(BuiltIndex { live, passages });
        }

        let nlist_eff = requested_nlist;
        let emeans_opts = FitEmeansOpts::from_engine(&cfg);
        let fit = fit_emeans_assign_opts(
            |i| &sample_rot[i * dims..(i + 1) * dims],
            n_sample,
            nlist_eff,
            dims,
            DEFAULT_SEED,
            emeans_opts,
        );
        drop(sample_rot);
        let pass1_s = t_p1.elapsed().as_secs_f64();

        // --- Pass 2: Streaming encode (`PaxBlock64` v2 + `stage2.bin` + optional `FSST`) ---
        let encoder = EdenPrefixEncoder::new(dims, eden.clone());
        let mut s2_writer = Stage2Writer::create(
            dir.join("stage2.bin"),
            total_rows,
            auto_stage2_dims,
            Stage2QuantMode::Full4Bit,
            Stage2Bits::Bit8,
        )
        .map_err(|e| format!("create stage2.bin failed: {e}"))?;

        struct Pending {
            ids: Vec<u32>,
            f32s: Vec<f32>,
            max_r2: f32,
        }
        let mut pending: Vec<Option<Pending>> = (0..nlist_eff).map(|_| None).collect();
        let mut cluster_blocks: Vec<Vec<PaxBlock64>> = vec![Vec::new(); nlist_eff];
        let mut cluster_perms: Vec<Vec<[u32; VECTORS_PER_BLOCK]>> = vec![Vec::new(); nlist_eff];
        let mut cluster_radius = vec![0.0f32; nlist_eff];

        let flush_pending = |c: usize,
                             p: &mut Pending,
                             cluster_blocks: &mut [Vec<PaxBlock64>],
                             cluster_perms: &mut [Vec<[u32; VECTORS_PER_BLOCK]>],
                             cluster_radius: &mut [f32]| {
            let n = p.ids.len();
            if n == 0 {
                return;
            }
            let mut refs: Vec<&[f32]> = Vec::with_capacity(n);
            for i in 0..n {
                refs.push(&p.f32s[i * dims..(i + 1) * dims]);
            }
            let ts = p.ids.clone();
            let src = vec![source::DOC; n];
            let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
            slot_rows[..n].copy_from_slice(&p.ids);
            let mut block = encoder.encode_block(&refs, &ts, &src);
            block.header.coarse_cluster_id = c as u16;
            let radius = p.max_r2.sqrt();
            block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
            block.recompute_crc();
            cluster_blocks[c].push(block);
            cluster_perms[c].push(slot_rows);
            cluster_radius[c] = cluster_radius[c].max(radius);
            p.ids.clear();
            p.f32s.clear();
            p.max_r2 = 0.0;
        };

        let mut emb_reader = BufReader::with_capacity(
            8 * 1024 * 1024,
            File::open(emb_path).map_err(|e| format!("open vectors file failed: {e}"))?,
        );
        let mut text_reader = match opts.texts_path {
            Some(tp) => Some(BufReader::with_capacity(
                4 * 1024 * 1024,
                File::open(tp).map_err(|e| format!("open texts file failed: {e}"))?,
            )),
            None => None,
        };

        let mut raw_buf = vec![0u8; STREAM_BATCH_ROWS * row_bytes];
        let mut f32_buf = vec![0.0f32; STREAM_BATCH_ROWS * dims];
        let mut rot_buf = vec![0.0f32; STREAM_BATCH_ROWS * dims];
        let mut line_buf = String::new();
        let mut done = 0usize;

        while done < total_rows {
            let take = (total_rows - done).min(STREAM_BATCH_ROWS);
            emb_reader
                .read_exact(&mut raw_buf[..take * row_bytes])
                .map_err(|e| format!("read vectors batch at row {done} failed: {e}"))?;
            dtype.decode_into(&raw_buf[..take * row_bytes], &mut f32_buf[..take * dims]);
            rotation.rotate_batch_into(&f32_buf[..take * dims], take, &mut rot_buf[..take * dims]);

            s2_writer
                .write_batch(&rot_buf[..take * dims], take, dims)
                .map_err(|e| format!("write stage2.bin failed: {e}"))?;

            let assigns = assign_centroids_auto_batch(
                &rot_buf[..take * dims],
                take,
                dims,
                &fit.centroids,
                &fit.centroids_mrl,
                nlist_eff,
                fit.omeans.as_ref(),
                cfg.omeans_probe_cells.max(1),
            );
            for (r, &c_u16) in assigns.iter().enumerate() {
                let c = c_u16 as usize;
                let row = &rot_buf[r * dims..(r + 1) * dims];
                let cbase = c * dims;
                let mut r2 = 0.0f32;
                for (v, &cval) in row.iter().zip(&fit.centroids[cbase..cbase + dims]) {
                    let diff = v - cval;
                    r2 += diff * diff;
                }
                if pending[c].is_none() {
                    pending[c] = Some(Pending {
                        ids: Vec::with_capacity(VECTORS_PER_BLOCK),
                        f32s: Vec::with_capacity(VECTORS_PER_BLOCK * dims),
                        max_r2: 0.0,
                    });
                }
                let p = pending[c].as_mut().unwrap();
                p.ids.push((done + r) as u32);
                p.f32s.extend_from_slice(row);
                p.max_r2 = p.max_r2.max(r2);
                if p.ids.len() == VECTORS_PER_BLOCK {
                    flush_pending(
                        c,
                        p,
                        &mut cluster_blocks,
                        &mut cluster_perms,
                        &mut cluster_radius,
                    );
                }

                if let (Some(tr), Some(fw)) = (text_reader.as_mut(), fsst_writer.as_mut()) {
                    loop {
                        line_buf.clear();
                        let nread = tr
                            .read_line(&mut line_buf)
                            .map_err(|e| format!("read texts line {} failed: {e}", done + r))?;
                        if nread == 0 {
                            return Err(format!(
                                "texts file ended early at row {} (expected {total_rows})",
                                done + r
                            ));
                        }
                        if opts.texts_format != TextsFormat::Jsonl || !line_buf.trim().is_empty() {
                            break;
                        }
                    }
                    let txt = opts.texts_format.parse_line(&line_buf)?;
                    fw.write_text(&txt)
                        .map_err(|e| format!("write FSST passage {} failed: {e}", done + r))?;
                }
            }
            done += take;
        }
        if let Some(tr) = text_reader.as_mut() {
            ensure_no_extra_text_lines(tr, opts.texts_format, total_rows)?;
        }

        for (c, slot) in pending.iter_mut().enumerate() {
            if let Some(p) = slot.as_mut() {
                flush_pending(
                    c,
                    p,
                    &mut cluster_blocks,
                    &mut cluster_perms,
                    &mut cluster_radius,
                );
            }
        }
        drop(pending);
        s2_writer
            .finish()
            .map_err(|e| format!("finish stage2.bin failed: {e}"))?;

        let passages = if let Some(fw) = fsst_writer {
            let n_passages = fw
                .finish()
                .map_err(|e| format!("finish FSST passages failed: {e}"))?;
            if n_passages != total_rows {
                return Err(format!(
                    "FSST passages written ({n_passages}) != total_rows ({total_rows})"
                ));
            }
            Some(
                PassageStore::open(dir.join("passages"))
                    .map_err(|e| format!("open PassageStore failed: {e}"))?,
            )
        } else {
            None
        };

        let mut all_blocks = Vec::new();
        let mut row_perm = Vec::new();
        let mut cluster_ranges = Vec::with_capacity(nlist_eff);
        for c in 0..nlist_eff {
            let start = all_blocks.len() as u32;
            all_blocks.append(&mut cluster_blocks[c]);
            for perm in cluster_perms[c].drain(..) {
                row_perm.extend_from_slice(&perm);
            }
            cluster_ranges.push((start, all_blocks.len() as u32));
        }
        let active_per_block = if all_blocks.is_empty() {
            0.0
        } else {
            total_rows as f64 / all_blocks.len() as f64
        };
        let ivf = IvfIndex {
            nlist: nlist_eff,
            cluster_dims: dims,
            centroids: fit.centroids,
            centroids_mrl: fit.centroids_mrl,
            omeans: fit.omeans,
            cluster_ranges,
            row_perm,
            cluster_radius,
            pass1_secs: pass1_s,
            active_per_block,
            next_id: total_rows as u64,
        };
        save_ivf_index(dir, &all_blocks, &ivf)
            .map_err(|e| format!("save IVF index failed: {e}"))?;
        // Free build-time slabs and per-cluster buffers BEFORE reopening so peak build RAM
        // stays bounded (avoids 2x-3x RAM duplication during `LiveIvfIndex::open`).
        drop((all_blocks, ivf, cluster_blocks, cluster_perms));

        let live = LiveIvfIndex::open(dir, cfg, eden)
            .map_err(|e| format!("open built index failed: {e}"))?;
        Ok(BuiltIndex { live, passages })
    }
}

/// Fail fast if `texts_path` contains extra data lines beyond `total_rows` (e.g. an unstripped
/// TSV header row), preventing silent 1-row passage/vector misalignment.
fn ensure_no_extra_text_lines(
    reader: &mut BufReader<File>,
    fmt: TextsFormat,
    total_rows: usize,
) -> Result<(), String> {
    let mut line = String::new();
    loop {
        line.clear();
        let nread = reader
            .read_line(&mut line)
            .map_err(|e| format!("read trailing texts line failed: {e}"))?;
        if nread == 0 {
            return Ok(());
        }
        if fmt == TextsFormat::Jsonl && line.trim().is_empty() {
            continue;
        }
        return Err(format!(
            "texts file has extra lines beyond total_rows ({total_rows}); check for an unstripped header or row mismatch"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(prefix: &str) -> std::path::PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("mrl_builder_{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_unit_vecs(n: usize, dims: usize, seed: u64) -> Vec<f32> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * dims];
        for i in 0..n {
            let row = &mut out[i * dims..(i + 1) * dims];
            let mut norm2 = 0.0f32;
            for (d, v) in row.iter_mut().enumerate() {
                // Inject anisotropic cone offset + signal so centering is exercised.
                let val = rng.gen_range(-1.0f32..1.0f32) + if d < 64 { 0.35 } else { 0.1 };
                *v = val;
                norm2 += val * val;
            }
            let inv = 1.0 / norm2.sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        out
    }

    #[test]
    fn build_from_slice_and_query_self_match() {
        let dir = temp_dir("slice");
        let n = 300;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 7);
        let texts: Vec<String> = (0..n).map(|i| format!("passage number {i}")).collect();

        let built =
            IndexBuilder::build_from_slice(&dir, &vecs, n, dims, Some(&texts), Some(16)).unwrap();
        assert_eq!(built.live.live_count(), n);
        let ps = built.passages.as_ref().unwrap();
        assert_eq!(ps.len() as usize, n);

        let q = &vecs[17 * dims..18 * dims];
        let res = built.live.query_vector_scored(q, 16, 256, 10).unwrap();
        assert_eq!(res.hits[0].0, 17);
        assert!((res.hits[0].1 - 1.0).abs() < 0.05);
        assert_eq!(ps.fetch_record(17).unwrap().text, "passage number 17");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_from_files_f16_with_tsv_roundtrip() {
        let dir = temp_dir("files_f16");
        let data_dir = temp_dir("files_f16_data");
        let n = 96;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 11);

        let vec_path = data_dir.join("docs.f16bin");
        {
            let mut f = File::create(&vec_path).unwrap();
            for &v in &vecs {
                f.write_all(&f16::from_f32(v).to_le_bytes()).unwrap();
            }
        }
        let tsv_path = data_dir.join("docs.tsv");
        {
            let mut f = File::create(&tsv_path).unwrap();
            for i in 0..n {
                writeln!(f, "{i}\trow text {i}").unwrap();
            }
        }

        let built = IndexBuilder::build_from_files(
            &dir,
            &vec_path,
            dims,
            StreamDtype::F16,
            BuildFromFilesOpts {
                texts_path: Some(&tsv_path),
                texts_format: TextsFormat::Tsv,
                nlist: Some(16),
                sample_size: 96,
            },
        )
        .unwrap();
        assert_eq!(built.live.live_count(), n);
        let ps = built.passages.as_ref().unwrap();
        assert_eq!(ps.len() as usize, n);

        let q = &vecs[42 * dims..43 * dims];
        let res = built.live.query_vector_scored(q, 16, 256, 5).unwrap();
        assert_eq!(res.hits[0].0, 42);
        assert_eq!(ps.fetch_record(42).unwrap().text, "row text 42");

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn build_from_files_rejects_extra_text_lines_and_handles_small_sample_size() {
        let dir = temp_dir("files_hardening");
        let data_dir = temp_dir("files_hardening_data");
        let n = 64;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 23);

        let vec_path = data_dir.join("docs.f32bin");
        {
            let mut f = File::create(&vec_path).unwrap();
            for &v in &vecs {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        // TSV with 1 extra line (e.g. unstripped header) must be rejected.
        let bad_tsv = data_dir.join("bad.tsv");
        {
            let mut f = File::create(&bad_tsv).unwrap();
            writeln!(f, "id\ttext").unwrap();
            for i in 0..n {
                writeln!(f, "{i}\trow {i}").unwrap();
            }
        }
        let err = IndexBuilder::build_from_files(
            &dir,
            &vec_path,
            dims,
            StreamDtype::F32,
            BuildFromFilesOpts {
                texts_path: Some(&bad_tsv),
                texts_format: TextsFormat::Tsv,
                nlist: Some(32),
                sample_size: 20, // smaller than requested nlist=32: must clamp, not panic
            },
        )
        .err()
        .expect("extra TSV line must error");
        assert!(err.contains("extra lines"), "unexpected err: {err}");

        // Without texts, sample_size=20 < nlist=32 must succeed cleanly by clamping nlist.
        let built = IndexBuilder::build_from_files(
            &dir,
            &vec_path,
            dims,
            StreamDtype::F32,
            BuildFromFilesOpts {
                texts_path: None,
                texts_format: TextsFormat::Txt,
                nlist: Some(32),
                sample_size: 20,
            },
        )
        .unwrap();
        assert_eq!(built.live.live_count(), n);
        assert!(built.live.ivf.nlist <= 20);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn rebuild_in_existing_dir_clears_stale_delta_and_passages() {
        let dir = temp_dir("rebuild_clean");
        let n = 32;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 31);
        let texts: Vec<String> = (0..n).map(|i| format!("old passage {i}")).collect();

        let mut built1 =
            IndexBuilder::build_from_slice(&dir, &vecs, n, dims, Some(&texts), Some(16)).unwrap();
        built1
            .live
            .insert_vector(&vecs[0..dims], 99, source::DOC)
            .unwrap();
        assert_eq!(built1.live.delta_len(), 1);
        assert!(dir.join("passages").exists());
        drop(built1);

        // Rebuild in the exact same directory WITHOUT texts; stale delta & passages must be cleared.
        let built2 = IndexBuilder::build_from_slice(&dir, &vecs, n, dims, None, Some(16)).unwrap();
        assert_eq!(built2.live.live_count(), n);
        assert_eq!(built2.live.delta_len(), 0);
        assert!(!dir.join("passages").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
