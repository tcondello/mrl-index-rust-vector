//! PyO3 + rust-numpy bindings for `mrl-index`.

use std::fs;
use std::path::PathBuf;

use half::f16;
use mrl_index::block::source;
use mrl_index::config::{EngineConfig, PassageCompression, Stage2IoMode};
use mrl_index::eden::EdenFit;
use mrl_index::encoder::EdenPrefixEncoder;
use mrl_index::ivf::{encode_ivf_packed, save_ivf_index};
use mrl_index::live_ivf::LiveIvfIndex;
use mrl_index::passage::{PassageRecord, PassageStore, DEFAULT_FSST_SAMPLE_N};
use mrl_index::rotation::OrthogonalRotation;
use mrl_index::stage2::{Stage2Bits, Stage2QuantMode, Stage2Store};
use numpy::{PyArray1, PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;

const DEFAULT_SVD_SAMPLE: usize = 8_192;
const DEFAULT_SEED: u64 = 42;

/// Extract a 2D `(N, D)` `float32` or `float16` NumPy array into a contiguous `Vec<f32>`.
fn extract_vectors_2d(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, usize, usize)> {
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
        return Ok((data, n, d));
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
        let data: Vec<f32> = match arr.as_slice() {
            Ok(s) => s.iter().map(|v| v.to_f32()).collect(),
            Err(_) => arr.as_array().iter().map(|v| v.to_f32()).collect(),
        };
        return Ok((data, n, d));
    }

    Err(PyValueError::new_err(
        "expected a NumPy ndarray with dtype float32 or float16",
    ))
}

/// Extract a 1D `(D,)` or 2D `(Q, D)` `float32`/`float16` NumPy query array.
fn extract_queries(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, usize, usize, bool)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = arr.shape();
        return match shape.len() {
            1 => {
                let d = shape[0];
                let data = match arr.as_slice() {
                    Ok(s) => s.to_vec(),
                    Err(_) => arr.as_array().iter().copied().collect(),
                };
                Ok((data, 1, d, true))
            }
            2 => {
                let (q, d) = (shape[0], shape[1]);
                let data = match arr.as_slice() {
                    Ok(s) => s.to_vec(),
                    Err(_) => arr.as_array().iter().copied().collect(),
                };
                Ok((data, q, d, false))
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
                let data: Vec<f32> = match arr.as_slice() {
                    Ok(s) => s.iter().map(|v| v.to_f32()).collect(),
                    Err(_) => arr.as_array().iter().map(|v| v.to_f32()).collect(),
                };
                Ok((data, 1, d, true))
            }
            2 => {
                let (q, d) = (shape[0], shape[1]);
                let data: Vec<f32> = match arr.as_slice() {
                    Ok(s) => s.iter().map(|v| v.to_f32()).collect(),
                    Err(_) => arr.as_array().iter().map(|v| v.to_f32()).collect(),
                };
                Ok((data, q, d, false))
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
        let (vecs, n, dims) = extract_vectors_2d(vectors)?;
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
        let result: Result<(LiveIvfIndex, Option<PassageStore>), String> =
            py.allow_threads(move || {
                fs::create_dir_all(&dir).map_err(|e| format!("create dir failed: {e}"))?;

                // 1. Mandatory orthogonal SVD rotation + auto-rank stage2_dims.
                let (raw_sample, sample_n) = build_sample(&vecs, n, dims, DEFAULT_SVD_SAMPLE);
                let rot = OrthogonalRotation::fit_svd_from_sample(&raw_sample, sample_n, dims)
                    .map_err(|e| format!("SVD rotation fit failed: {e}"))?;
                let stage2_dims = rot.recommended_stage2_dims();
                rot.save_dir(&dir)
                    .map_err(|e| format!("save rotation.f32 failed: {e}"))?;

                // 2. Rotate all corpus vectors via SGEMM.
                let rotated = rot.rotate_batch(&vecs, n);

                // 3. Fit EDEN-prod 4-bit prefix quantizer on rotated sample.
                let (rot_sample, rot_sample_n) =
                    build_sample(&rotated, n, dims, DEFAULT_SVD_SAMPLE);
                let eden = EdenFit::fit_prefix(
                    (0..rot_sample_n).map(|i| &rot_sample[i * dims..(i + 1) * dims]),
                    4,
                    DEFAULT_SEED,
                );
                eden.save_json(dir.join("eden_prefix.json"))
                    .map_err(|e| format!("save eden_prefix.json failed: {e}"))?;

                // 4. Build IVF + PaxBlock64 v2 slab.
                let resolved_nlist = nlist
                    .unwrap_or_else(|| ((n as f64).sqrt().round() as usize).clamp(16, 16_384))
                    .min(n)
                    .max(1);
                let encoder = EdenPrefixEncoder::new(dims, eden.clone());
                let (blocks, ivf) = encode_ivf_packed(
                    &encoder,
                    |i| &rotated[i * dims..(i + 1) * dims],
                    n,
                    resolved_nlist,
                    dims,
                    DEFAULT_SEED,
                    source::DOC,
                );
                save_ivf_index(&dir, &blocks, &ivf)
                    .map_err(|e| format!("save IVF index failed: {e}"))?;

                // 5. Build Int8 Stage-2 store at auto-ranked stage2_dims.
                Stage2Store::build_from_f32_with_dims(
                    dir.join("stage2.bin"),
                    |i| &rotated[i * dims..(i + 1) * dims],
                    n,
                    dims,
                    Some(stage2_dims),
                    Stage2QuantMode::Full4Bit,
                    Stage2Bits::Bit8,
                )
                .map_err(|e| format!("build stage2.bin failed: {e}"))?;

                // 6. Save EngineConfig so MrlIndex.open(path) is zero-config.
                let cfg = EngineConfig {
                    embed_dims: dims,
                    ivf_nlist: Some(resolved_nlist),
                    ivf_nprobe: Some(64.min(resolved_nlist)),
                    stage2_rerank: true,
                    stage2_bits: 8,
                    stage2_dims: Some(stage2_dims),
                    stage2_top_k: 256,
                    stage2_io_mode: Stage2IoMode::Auto,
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

                // 7. Optional per-passage FSST text store.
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
        let result: Result<(LiveIvfIndex, Option<PassageStore>), String> =
            py.allow_threads(move || {
                let cfg_bytes = fs::read_to_string(dir.join("config.json"))
                    .map_err(|e| format!("read config.json in {}: {e}", dir.display()))?;
                let cfg: EngineConfig = serde_json::from_str(&cfg_bytes)
                    .map_err(|e| format!("parse config.json: {e}"))?;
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
        let (vecs, m, d) = extract_vectors_2d(vectors)?;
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
        let ids: Result<Vec<u64>, String> = py.allow_threads(move || {
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                let row = &vecs[i * d..(i + 1) * d];
                let id = live
                    .insert_vector(row, 0, source::DOC)
                    .map_err(|e| format!("insert_vector failed: {e}"))?;
                if let (Some(ps), Some(ts)) = (passages.as_mut(), texts.as_ref()) {
                    ps.append(PassageRecord {
                        id,
                        text: ts[i].clone(),
                        timestamp: 0,
                        source: source::DOC,
                        meta: serde_json::Value::Null,
                        tokens: Vec::new(),
                    })
                    .map_err(|e| format!("passage append failed: {e}"))?;
                }
                out.push(id);
            }
            if let Some(ps) = passages.as_mut() {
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
        let (q_data, nq, d, is_1d) = extract_queries(query)?;
        let expected = self.live.rotation.cols();
        if d != expected {
            return Err(PyValueError::new_err(format!(
                "query dim {d} does not match index dims {expected}"
            )));
        }
        if nq == 0 {
            return Err(PyValueError::new_err("query batch must be non-empty"));
        }

        let sl = shortlist.max(k);
        let live = &self.live;
        let passages = self.passages.as_ref();

        let batch_res: Result<Vec<(Vec<i64>, Vec<f32>, Option<Vec<String>>)>, String> = py
            .allow_threads(move || {
                let run_one =
                    |qi: usize| -> Result<(Vec<i64>, Vec<f32>, Option<Vec<String>>), String> {
                        let q = &q_data[qi * d..(qi + 1) * d];
                        let res = live
                            .query_vector(q, nprobe, sl)
                            .map_err(|e| format!("query_vector failed: {e}"))?;
                        let q_rot = live.rotation.rotate_query(q);
                        let mut ids_out = Vec::with_capacity(k);
                        let mut scores_out = Vec::with_capacity(k);
                        let mut texts_out = passages.map(|_| Vec::with_capacity(k));

                        for &id in res.ids.iter().take(k) {
                            let sc = match live.stage2.as_ref() {
                                Some(s2) if id < s2.meta().n => s2.score_one(&q_rot, id),
                                _ => 0.0,
                            };
                            ids_out.push(id as i64);
                            scores_out.push(sc);
                            if let (Some(ps), Some(tout)) = (passages, texts_out.as_mut()) {
                                let txt = ps
                                    .fetch_text(id as u64)
                                    .map_err(|e| format!("fetch_text({id}) failed: {e}"))?;
                                tout.push(txt);
                            }
                        }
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
            let mut ids_2d = Vec::with_capacity(nq);
            let mut scores_2d = Vec::with_capacity(nq);
            let mut texts_2d: Option<Vec<Vec<String>>> =
                self.passages.as_ref().map(|_| Vec::with_capacity(nq));
            for (ids, scores, maybe_texts) in batch {
                ids_2d.push(ids);
                scores_2d.push(scores);
                if let (Some(t2), Some(ts)) = (texts_2d.as_mut(), maybe_texts) {
                    t2.push(ts);
                }
            }
            let ids_arr = PyArray2::from_vec2(py, &ids_2d)
                .map_err(|e| PyRuntimeError::new_err(format!("ids array failed: {e}")))?;
            let scores_arr = PyArray2::from_vec2(py, &scores_2d)
                .map_err(|e| PyRuntimeError::new_err(format!("scores array failed: {e}")))?;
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
