//! PyO3 + rust-numpy bindings for `mrl-index`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;
use mrl_index::block::{source, PaxBlock64, VECTORS_PER_BLOCK};
use mrl_index::config::{EngineConfig, PassageCompression, Stage2IoMode};
use mrl_index::eden::EdenFit;
use mrl_index::encoder::{EdenPrefixEncoder, Encoder};
use mrl_index::ivf::{
    assign_centroids_auto_batch, encode_ivf_packed, fit_emeans_assign_opts, save_ivf_index,
    FitEmeansOpts, IvfIndex,
};
use mrl_index::live_ivf::LiveIvfIndex;
use mrl_index::passage::{FsstPassageWriter, PassageRecord, PassageStore, DEFAULT_FSST_SAMPLE_N};
use mrl_index::rotation::OrthogonalRotation;
use mrl_index::stage2::{Stage2Bits, Stage2QuantMode, Stage2Writer};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;

const DEFAULT_SVD_SAMPLE: usize = 8_192;
const STREAM_SVD_SAMPLE_CAP: usize = 50_000;
const STREAM_BATCH_ROWS: usize = 8_192;
const DEFAULT_SEED: u64 = 42;
const STAGE2_WRITE_CHUNK: usize = 16_384;

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamDtype {
    F32,
    F16,
}

impl StreamDtype {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(Self::F32),
            "f16" | "float16" => Ok(Self::F16),
            other => Err(format!(
                "unsupported dtype '{other}' (expected 'f32'/'float32' or 'f16'/'float16')"
            )),
        }
    }

    fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }

    fn decode_into(self, raw: &[u8], out: &mut [f32]) {
        match self {
            Self::F32 => {
                for (slot, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            Self::F16 => {
                for (slot, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *slot = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextsFormat {
    Tsv,
    Jsonl,
    Txt,
}

impl TextsFormat {
    fn resolve(fmt: &str, path: &Path) -> Result<Self, String> {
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

    fn parse_line(self, line: &str) -> Result<String, String> {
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

/// Raw extracted float32 or float16 buffer (f16 conversion runs outside the GIL).
enum RawVectors {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

impl RawVectors {
    fn into_f32(self) -> Vec<f32> {
        match self {
            Self::F32(v) => v,
            Self::F16(v) => v.par_iter().map(|x| x.to_f32()).collect(),
        }
    }
}

/// Extract a 2D `(N, D)` `float32` or `float16` NumPy array without holding the GIL for f16 conversion.
fn extract_vectors_2d_raw(obj: &Bound<'_, PyAny>) -> PyResult<(RawVectors, usize, usize)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = arr.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "expected 2D float32/float16 array (N, D), got {}D array",
                shape.len()
            )));
        }
        let (n, d) = (shape[0], shape[1]);
        if n == 0 || d == 0 {
            return Err(PyValueError::new_err(format!(
                "vectors must be non-empty, got shape ({n}, {d})"
            )));
        }
        let data = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        return Ok((RawVectors::F32(data), n, d));
    }

    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f16>>() {
        let shape = arr.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "expected 2D float32/float16 array (N, D), got {}D array",
                shape.len()
            )));
        }
        let (n, d) = (shape[0], shape[1]);
        if n == 0 || d == 0 {
            return Err(PyValueError::new_err(format!(
                "vectors must be non-empty, got shape ({n}, {d})"
            )));
        }
        let data = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        return Ok((RawVectors::F16(data), n, d));
    }

    Err(PyValueError::new_err(
        "expected a NumPy ndarray with dtype float32 or float16",
    ))
}

/// Extract a 1D `(D,)` or 2D `(Q, D)` `float32`/`float16` NumPy query array.
fn extract_queries_raw(obj: &Bound<'_, PyAny>) -> PyResult<(RawVectors, usize, usize, bool)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = arr.shape();
        return match shape.len() {
            1 => {
                let d = shape[0];
                let data = match arr.as_slice() {
                    Ok(s) => s.to_vec(),
                    Err(_) => arr.as_array().iter().copied().collect(),
                };
                Ok((RawVectors::F32(data), 1, d, true))
            }
            2 => {
                let (q, d) = (shape[0], shape[1]);
                let data = match arr.as_slice() {
                    Ok(s) => s.to_vec(),
                    Err(_) => arr.as_array().iter().copied().collect(),
                };
                Ok((RawVectors::F32(data), q, d, false))
            }
            other => Err(PyValueError::new_err(format!(
                "query must be 1D (D,) or 2D (Q, D), got {other}D array"
            ))),
        };
    }

    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f16>>() {
        let shape = arr.shape();
        return match shape.len() {
            1 => {
                let d = shape[0];
                let data = match arr.as_slice() {
                    Ok(s) => s.to_vec(),
                    Err(_) => arr.as_array().iter().copied().collect(),
                };
                Ok((RawVectors::F16(data), 1, d, true))
            }
            2 => {
                let (q, d) = (shape[0], shape[1]);
                let data = match arr.as_slice() {
                    Ok(s) => s.to_vec(),
                    Err(_) => arr.as_array().iter().copied().collect(),
                };
                Ok((RawVectors::F16(data), q, d, false))
            }
            other => Err(PyValueError::new_err(format!(
                "query must be 1D (D,) or 2D (Q, D), got {other}D array"
            ))),
        };
    }

    Err(PyValueError::new_err(
        "query must be a NumPy ndarray with dtype float32 or float16",
    ))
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

#[pyclass(name = "MrlIndex")]
pub struct PyMrlIndex {
    live: LiveIvfIndex,
    passages: Option<PassageStore>,
}

#[pymethods]
impl PyMrlIndex {
    /// Build a zero-config index (SVD rotation + auto-rank Int8 Stage-2 + PaxBlock64 v2 + optional FSST).
    #[classmethod]
    #[pyo3(signature = (path, vectors, texts=None, nlist=None))]
    fn build(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        path: String,
        vectors: &Bound<'_, PyAny>,
        texts: Option<Vec<String>>,
        nlist: Option<usize>,
    ) -> PyResult<Self> {
        let (raw_vecs, n, dims) = extract_vectors_2d_raw(vectors)?;
        let min_dims = mrl_index::block::MRL_PREFIX_DIMS + mrl_index::block::RABITQ_DIMS;
        if dims < min_dims {
            return Err(PyValueError::new_err(format!(
                "embedding dims must be >= {min_dims} (prefix + mid-band), got {dims}"
            )));
        }
        if let Some(ref ts) = texts {
            if ts.len() != n {
                return Err(PyValueError::new_err(format!(
                    "texts length ({}) must match vectors rows ({n})",
                    ts.len()
                )));
            }
        }
        if let Some(nl) = nlist {
            if nl == 0 {
                return Err(PyValueError::new_err("nlist must be >= 1"));
            }
        }

        let dir = PathBuf::from(&path);
        let result: Result<(LiveIvfIndex, Option<PassageStore>), String> = py.detach(move || {
            fs::create_dir_all(&dir).map_err(|e| format!("create dir failed: {e}"))?;
            let vecs = raw_vecs.into_f32();

            // 1. Mandatory orthogonal SVD rotation + auto-rank stage2_dims.
            let (raw_sample, sample_n) = build_sample(&vecs, n, dims, DEFAULT_SVD_SAMPLE);
            let rot = OrthogonalRotation::fit_svd_from_sample(&raw_sample, sample_n, dims)
                .map_err(|e| format!("SVD rotation fit failed: {e}"))?;
            drop(raw_sample);
            let stage2_dims = rot.recommended_stage2_dims();
            rot.save_dir(&dir)
                .map_err(|e| format!("save rotation.f32 failed: {e}"))?;

            // 2. Rotate all corpus vectors via SGEMM, then drop unrotated copy immediately.
            let rotated = rot.rotate_batch_centered(&vecs, n);
            drop(vecs);

            // 3. Fit EDEN-prod 4-bit prefix quantizer on rotated sample.
            let (rot_sample, rot_sample_n) = build_sample(&rotated, n, dims, DEFAULT_SVD_SAMPLE);
            let eden = EdenFit::fit_prefix(
                (0..rot_sample_n).map(|i| &rot_sample[i * dims..(i + 1) * dims]),
                4,
                DEFAULT_SEED,
            );
            drop(rot_sample);
            eden.save_json(dir.join("eden_prefix.json"))
                .map_err(|e| format!("save eden_prefix.json failed: {e}"))?;

            // 4. Build Int8 Stage-2 store at auto-ranked stage2_dims via chunked Stage2Writer.
            {
                let mut writer = Stage2Writer::create(
                    dir.join("stage2.bin"),
                    n,
                    stage2_dims,
                    Stage2QuantMode::Full4Bit,
                    Stage2Bits::Bit8,
                )
                .map_err(|e| format!("create stage2.bin failed: {e}"))?;
                let mut off = 0usize;
                while off < n {
                    let take = (n - off).min(STAGE2_WRITE_CHUNK);
                    writer
                        .write_batch(&rotated[off * dims..(off + take) * dims], take, dims)
                        .map_err(|e| format!("write stage2.bin failed: {e}"))?;
                    off += take;
                }
                writer
                    .finish()
                    .map_err(|e| format!("finish stage2.bin failed: {e}"))?;
            }

            // 5. Optional per-passage FSST text store.
            let passages = if let Some(ts) = texts {
                let (ps, _build_ms) = PassageStore::build_fsst_texts(
                    dir.join("passages"),
                    &ts,
                    DEFAULT_FSST_SAMPLE_N,
                )
                .map_err(|e| format!("build FSST passages failed: {e}"))?;
                Some(ps)
            } else {
                None
            };

            // 6. Build IVF + PaxBlock64 v2 slab (or zero-centroid bootstrap for small corpora n < 16).
            let requested_nlist = nlist
                .unwrap_or_else(|| ((n as f64).sqrt().round() as usize).clamp(16, 16_384))
                .min(n);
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

            let live = if use_bootstrap {
                let mut live = LiveIvfIndex::create_bootstrap(&dir, cfg.clone(), eden.clone(), rot)
                    .map_err(|e| format!("create bootstrap index failed: {e}"))?;
                for i in 0..n {
                    live.delta
                        .append(i as u64, &rotated[i * dims..(i + 1) * dims], 0, source::DOC)
                        .map_err(|e| format!("bootstrap delta append failed: {e}"))?;
                }
                live.next_id = n as u64;
                drop(live);
                LiveIvfIndex::open(&dir, cfg, eden)
                    .map_err(|e| format!("open bootstrap index failed: {e}"))?
            } else {
                let encoder = EdenPrefixEncoder::new(dims, eden.clone());
                let (blocks, ivf) = encode_ivf_packed(
                    &encoder,
                    |i| &rotated[i * dims..(i + 1) * dims],
                    n,
                    requested_nlist,
                    dims,
                    DEFAULT_SEED,
                    source::DOC,
                );
                save_ivf_index(&dir, &blocks, &ivf)
                    .map_err(|e| format!("save IVF index failed: {e}"))?;
                LiveIvfIndex::open(&dir, cfg, eden)
                    .map_err(|e| format!("open built index failed: {e}"))?
            };
            Ok((live, passages))
        });

        let (live, passages) = result.map_err(PyRuntimeError::new_err)?;
        Ok(Self { live, passages })
    }

    /// Zero-OOM streaming index builder directly from raw binary embeddings (`f32`/`f16`) and
    /// optional text file (`tsv`, `jsonl`, or `txt`), keeping peak build RSS under ~1.5 GiB even
    /// for multi-million-vector corpora.
    #[classmethod]
    #[pyo3(signature = (
        path,
        vectors_path,
        dims,
        dtype="f32",
        texts_path=None,
        texts_format="auto",
        nlist=None,
        sample_size=250_000
    ))]
    #[allow(clippy::too_many_arguments)]
    fn build_from_files(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        path: String,
        vectors_path: String,
        dims: usize,
        dtype: &str,
        texts_path: Option<String>,
        texts_format: &str,
        nlist: Option<usize>,
        sample_size: usize,
    ) -> PyResult<Self> {
        let min_dims = mrl_index::block::MRL_PREFIX_DIMS + mrl_index::block::RABITQ_DIMS;
        if dims < min_dims {
            return Err(PyValueError::new_err(format!(
                "embedding dims must be >= {min_dims} (prefix + mid-band), got {dims}"
            )));
        }
        let stream_dtype = StreamDtype::parse(dtype).map_err(PyValueError::new_err)?;
        if let Some(nl) = nlist {
            if nl == 0 {
                return Err(PyValueError::new_err("nlist must be >= 1"));
            }
        }
        if sample_size == 0 {
            return Err(PyValueError::new_err("sample_size must be >= 1"));
        }

        let dir = PathBuf::from(&path);
        let emb_path = PathBuf::from(&vectors_path);
        let text_spec = match texts_path {
            Some(tp) => {
                let p = PathBuf::from(tp);
                let fmt = TextsFormat::resolve(texts_format, &p).map_err(PyValueError::new_err)?;
                Some((p, fmt))
            }
            None => None,
        };

        let result: Result<(LiveIvfIndex, Option<PassageStore>), String> = py.detach(move || {
            let row_bytes = dims * stream_dtype.elem_bytes();
            let emb_bytes = fs::metadata(&emb_path)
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
            if let Some((ref tp, _)) = text_spec {
                if !tp.is_file() {
                    return Err(format!("missing texts file {}", tp.display()));
                }
            }

            fs::create_dir_all(&dir).map_err(|e| format!("create dir failed: {e}"))?;

            // --- Pass 1: Bounded-RAM sampling (SVD + auto-rank stage2_dims + EDEN + e-means + FSST) ---
            let t_p1 = Instant::now();
            let (sample_raw, n_sample) =
                sample_embeddings_from_file(&emb_path, total_rows, dims, stream_dtype, sample_size)?;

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
                .save_dir(&dir)
                .map_err(|e| format!("save rotation.f32 failed: {e}"))?;

            let sample_rot = rotation.rotate_batch_centered(&sample_raw, n_sample);
            drop(sample_raw);

            let eden = EdenFit::fit_prefix(
                (0..n_sample).map(|i| &sample_rot[i * dims..(i + 1) * dims]),
                4,
                DEFAULT_SEED,
            );
            eden.save_json(dir.join("eden_prefix.json"))
                .map_err(|e| format!("save eden_prefix.json failed: {e}"))?;

            let requested_nlist = nlist
                .unwrap_or_else(|| ((total_rows as f64).sqrt().round() as usize).clamp(16, 4096))
                .min(total_rows);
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

            let mut fsst_writer = if let Some((ref tp, fmt)) = text_spec {
                let samples = sample_texts_from_file(tp, fmt, DEFAULT_FSST_SAMPLE_N)?;
                let refs: Vec<&[u8]> = samples.iter().map(|s| s.as_bytes()).collect();
                let w = FsstPassageWriter::create(dir.join("passages"), &refs)
                    .map_err(|e| format!("create FSST passage writer failed: {e}"))?;
                Some(w)
            } else {
                None
            };

            if use_bootstrap {
                // Small corpus (< 16 rows): stream into stage2, FSST, and bootstrap delta.
                let mut s2_writer = Stage2Writer::create(
                    dir.join("stage2.bin"),
                    total_rows,
                    auto_stage2_dims,
                    Stage2QuantMode::Full4Bit,
                    Stage2Bits::Bit8,
                )
                .map_err(|e| format!("create stage2.bin failed: {e}"))?;
                let mut live =
                    LiveIvfIndex::create_bootstrap(&dir, cfg.clone(), eden.clone(), rotation.clone())
                        .map_err(|e| format!("create bootstrap index failed: {e}"))?;
                let mut emb_reader = BufReader::new(
                    File::open(&emb_path)
                        .map_err(|e| format!("open vectors file failed: {e}"))?,
                );
                let mut text_reader = match text_spec {
                    Some((ref tp, _)) => Some(BufReader::new(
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
                    stream_dtype.decode_into(&raw_row, &mut f32_row);
                    rotation.rotate_doc_centered_into(&f32_row, &mut rot_row);
                    s2_writer
                        .write_batch(&rot_row, 1, dims)
                        .map_err(|e| format!("write stage2.bin failed: {e}"))?;
                    live.delta
                        .append(i as u64, &rot_row, 0, source::DOC)
                        .map_err(|e| format!("bootstrap delta append failed: {e}"))?;
                    if let (Some(tr), Some((_, fmt)), Some(fw)) =
                        (text_reader.as_mut(), text_spec.as_ref(), fsst_writer.as_mut())
                    {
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
                            if *fmt != TextsFormat::Jsonl || !line_buf.trim().is_empty() {
                                break;
                            }
                        }
                        let txt = fmt.parse_line(&line_buf)?;
                        fw.write_text(&txt)
                            .map_err(|e| format!("write FSST passage {i} failed: {e}"))?;
                    }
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
                let live = LiveIvfIndex::open(&dir, cfg, eden)
                    .map_err(|e| format!("open bootstrap index failed: {e}"))?;
                return Ok((live, passages));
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
                File::open(&emb_path).map_err(|e| format!("open vectors file failed: {e}"))?,
            );
            let mut text_reader = match text_spec {
                Some((ref tp, _)) => Some(BufReader::with_capacity(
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
                stream_dtype.decode_into(&raw_buf[..take * row_bytes], &mut f32_buf[..take * dims]);
                rotation.rotate_batch_centered_into(
                    &f32_buf[..take * dims],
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

                    if let (Some(tr), Some((_, fmt)), Some(fw)) =
                        (text_reader.as_mut(), text_spec.as_ref(), fsst_writer.as_mut())
                    {
                        loop {
                            line_buf.clear();
                            let nread = tr.read_line(&mut line_buf).map_err(|e| {
                                format!("read texts line {} failed: {e}", done + r)
                            })?;
                            if nread == 0 {
                                return Err(format!(
                                    "texts file ended early at row {} (expected {total_rows})",
                                    done + r
                                ));
                            }
                            if *fmt != TextsFormat::Jsonl || !line_buf.trim().is_empty() {
                                break;
                            }
                        }
                        let txt = fmt.parse_line(&line_buf)?;
                        fw.write_text(&txt)
                            .map_err(|e| format!("write FSST passage {} failed: {e}", done + r))?;
                    }
                }
                done += take;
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
            };
            save_ivf_index(&dir, &all_blocks, &ivf)
                .map_err(|e| format!("save IVF index failed: {e}"))?;

            let live = LiveIvfIndex::open(&dir, cfg, eden)
                .map_err(|e| format!("open built index failed: {e}"))?;
            Ok((live, passages))
        });

        let (live, passages) = result.map_err(PyRuntimeError::new_err)?;
        Ok(Self { live, passages })
    }

    /// Open an existing index directory (instant zero-copy mmap / ParallelPread load).
    #[classmethod]
    fn open(_cls: &Bound<'_, pyo3::types::PyType>, py: Python<'_>, path: String) -> PyResult<Self> {
        let dir = PathBuf::from(&path);
        let result: Result<(LiveIvfIndex, Option<PassageStore>), String> = py.detach(move || {
            let cfg_bytes = fs::read_to_string(dir.join("config.json"))
                .map_err(|e| format!("read config.json in {}: {e}", dir.display()))?;
            let cfg: EngineConfig =
                serde_json::from_str(&cfg_bytes).map_err(|e| format!("parse config.json: {e}"))?;
            let eden = EdenFit::load_json(dir.join("eden_prefix.json"))
                .map_err(|e| format!("load eden_prefix.json: {e}"))?;
            let live = LiveIvfIndex::open(&dir, cfg, eden)
                .map_err(|e| format!("open LiveIvfIndex: {e}"))?;
            let pdir = dir.join("passages");
            let passages = if pdir.join("passages.idx").is_file() {
                Some(PassageStore::open(&pdir).map_err(|e| format!("open PassageStore: {e}"))?)
            } else {
                None
            };
            Ok((live, passages))
        });

        let (live, passages) = result.map_err(PyIOError::new_err)?;
        Ok(Self { live, passages })
    }

    /// Live-append a 2D `(M, D)` batch into the WAL-backed delta buffer (`<10 ms` TTFQ).
    #[pyo3(signature = (vectors, texts=None))]
    fn add(
        &mut self,
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        texts: Option<Vec<String>>,
    ) -> PyResult<Vec<u64>> {
        let (raw_vecs, m, d) = extract_vectors_2d_raw(vectors)?;
        let expected = self.live.rotation.cols();
        if d != expected {
            return Err(PyValueError::new_err(format!(
                "vector dim {d} does not match index dims {expected}"
            )));
        }
        if self.passages.is_some() {
            match texts.as_ref() {
                Some(ts) if ts.len() == m => {}
                Some(ts) => {
                    return Err(PyValueError::new_err(format!(
                        "texts length ({}) must match vectors rows ({m})",
                        ts.len()
                    )));
                }
                None => {
                    return Err(PyValueError::new_err(
                        "index was built with texts; `texts` must be provided to add()",
                    ));
                }
            }
        } else if texts.is_some() {
            return Err(PyValueError::new_err(
                "index was built without texts; cannot attach texts in add()",
            ));
        }

        let live = &mut self.live;
        let passages = &mut self.passages;
        let ids: Result<Vec<u64>, String> = py.detach(move || {
            let vecs = raw_vecs.into_f32();
            let out = live
                .insert_vectors_batch(&vecs, m, 0, source::DOC)
                .map_err(|e| format!("insert_vectors_batch failed: {e}"))?;
            if let (Some(ps), Some(ts)) = (passages.as_mut(), texts.as_ref()) {
                for (&id, text) in out.iter().zip(ts.iter()) {
                    ps.append(PassageRecord {
                        id,
                        text: text.clone(),
                        timestamp: 0,
                        source: source::DOC,
                        meta: serde_json::Value::Null,
                        tokens: Vec::new(),
                    })
                    .map_err(|e| format!("passage append failed: {e}"))?;
                }
                ps.flush()
                    .map_err(|e| format!("passage flush failed: {e}"))?;
            }
            Ok(out)
        });

        ids.map_err(PyRuntimeError::new_err)
    }

    /// Search with a 1D `(D,)` single query or 2D `(Q, D)` batch query.
    #[pyo3(signature = (query, k=10, nprobe=64, shortlist=1024))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
        k: usize,
        nprobe: usize,
        shortlist: usize,
    ) -> PyResult<Py<PyAny>> {
        if k == 0 {
            return Err(PyValueError::new_err("k must be >= 1"));
        }
        let (raw_q, nq, d, is_1d) = extract_queries_raw(query)?;
        let expected = self.live.rotation.cols();
        if d != expected {
            return Err(PyValueError::new_err(format!(
                "query dim {d} does not match index dims {expected}"
            )));
        }
        if nq == 0 {
            return Err(PyValueError::new_err("query batch must be non-empty"));
        }

        // Enforce locked shortlist floor (>= 256) and scale Stage-2 top-k with k.
        let sl = shortlist.max(k).max(256);
        let stage2_k = k.max(256);
        let live = &self.live;
        let passages = self.passages.as_ref();

        let batch_res: Result<Vec<(Vec<i64>, Vec<f32>, Option<Vec<String>>)>, String> =
            py.detach(move || {
                let q_data = raw_q.into_f32();
                let run_one =
                    |qi: usize| -> Result<(Vec<i64>, Vec<f32>, Option<Vec<String>>), String> {
                        let q = &q_data[qi * d..(qi + 1) * d];
                        let res = live
                            .query_vector_scored(q, nprobe, sl, stage2_k)
                            .map_err(|e| format!("query_vector_scored failed: {e}"))?;
                        let take_n = res.hits.len().min(k);
                        let mut ids_out = Vec::with_capacity(k);
                        let mut scores_out = Vec::with_capacity(k);
                        let mut fetch_ids: Vec<u64> = if passages.is_some() {
                            Vec::with_capacity(take_n)
                        } else {
                            Vec::new()
                        };

                        for &(id, sc) in res.hits.iter().take(k) {
                            ids_out.push(id as i64);
                            scores_out.push(sc);
                            if passages.is_some() {
                                fetch_ids.push(id as u64);
                            }
                        }

                        let mut texts_out = if let Some(ps) = passages {
                            let fetched = ps
                                .fetch_many(&fetch_ids)
                                .map_err(|e| format!("fetch_many failed: {e}"))?;
                            Some(fetched.into_iter().map(|(_, t)| t).collect::<Vec<_>>())
                        } else {
                            None
                        };

                        // Pad batch outputs to uniform width `k` when corpus has < k vectors.
                        if !is_1d {
                            while ids_out.len() < k {
                                ids_out.push(-1);
                                scores_out.push(f32::NEG_INFINITY);
                                if let Some(tout) = texts_out.as_mut() {
                                    tout.push(String::new());
                                }
                            }
                        }
                        Ok((ids_out, scores_out, texts_out))
                    };

                if nq == 1 {
                    Ok(vec![run_one(0)?])
                } else {
                    (0..nq).into_par_iter().map(run_one).collect()
                }
            });

        let batch = batch_res.map_err(PyRuntimeError::new_err)?;

        if is_1d {
            let (ids, scores, maybe_texts) = batch.into_iter().next().unwrap();
            let ids_arr = PyArray1::from_vec(py, ids);
            let scores_arr = PyArray1::from_vec(py, scores);
            if let Some(ts) = maybe_texts {
                let tup = PyTuple::new(
                    py,
                    [
                        ids_arr.into_any(),
                        scores_arr.into_any(),
                        ts.into_pyobject(py)?.into_any(),
                    ],
                )?;
                Ok(tup.into_any().unbind())
            } else {
                let tup = PyTuple::new(py, [ids_arr.into_any(), scores_arr.into_any()])?;
                Ok(tup.into_any().unbind())
            }
        } else {
            let mut ids_flat = Vec::with_capacity(nq * k);
            let mut scores_flat = Vec::with_capacity(nq * k);
            let mut texts_2d: Option<Vec<Vec<String>>> =
                self.passages.as_ref().map(|_| Vec::with_capacity(nq));
            for (ids, scores, maybe_texts) in batch {
                ids_flat.extend_from_slice(&ids);
                scores_flat.extend_from_slice(&scores);
                if let (Some(t2), Some(ts)) = (texts_2d.as_mut(), maybe_texts) {
                    t2.push(ts);
                }
            }
            let ids_arr = PyArray1::from_vec(py, ids_flat)
                .reshape((nq, k))
                .map_err(|e| PyRuntimeError::new_err(format!("ids reshape failed: {e}")))?;
            let scores_arr = PyArray1::from_vec(py, scores_flat)
                .reshape((nq, k))
                .map_err(|e| PyRuntimeError::new_err(format!("scores reshape failed: {e}")))?;
            if let Some(t2) = texts_2d {
                let tup = PyTuple::new(
                    py,
                    [
                        ids_arr.into_any(),
                        scores_arr.into_any(),
                        t2.into_pyobject(py)?.into_any(),
                    ],
                )?;
                Ok(tup.into_any().unbind())
            } else {
                let tup = PyTuple::new(py, [ids_arr.into_any(), scores_arr.into_any()])?;
                Ok(tup.into_any().unbind())
            }
        }
    }

    /// Total number of live vectors (base IVF + WAL delta).
    fn len(&self) -> usize {
        self.live.live_count()
    }

    fn __len__(&self) -> usize {
        self.live.live_count()
    }

    /// Input embedding dimensionality `D`.
    #[getter]
    fn dims(&self) -> usize {
        self.live.rotation.cols()
    }

    /// Effective Stage-2 dimensionality (auto-ranked via SVD).
    #[getter]
    fn stage2_dims(&self) -> usize {
        self.live
            .stage2
            .as_ref()
            .map(|s2| s2.stage2_dims())
            .unwrap_or_else(|| self.live.rotation.recommended_stage2_dims())
    }
}

#[pymodule]
fn _mrl_index(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMrlIndex>()?;
    Ok(())
}
