//! PyO3 + rust-numpy bindings for `mrl-index`.

use std::fs;
use std::path::PathBuf;

use half::f16;
use mrl_index::block::source;
use mrl_index::builder::{BuildFromFilesOpts, BuiltIndex, IndexBuilder, StreamDtype, TextsFormat};
use mrl_index::config::EngineConfig;
use mrl_index::eden::EdenFit;
use mrl_index::live_ivf::LiveIvfIndex;
use mrl_index::passage::{PassageRecord, PassageStore};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;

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
        let result: Result<BuiltIndex, String> = py.detach(move || {
            let vecs = raw_vecs.into_f32();
            IndexBuilder::build_from_slice(&dir, &vecs, n, dims, texts.as_deref(), nlist)
        });

        let built = result.map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            live: built.live,
            passages: built.passages,
        })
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

        let result: Result<BuiltIndex, String> = py.detach(move || {
            let opts = BuildFromFilesOpts {
                texts_path: text_spec.as_ref().map(|(p, _)| p.as_path()),
                texts_format: text_spec
                    .as_ref()
                    .map(|(_, f)| *f)
                    .unwrap_or(TextsFormat::Txt),
                nlist,
                sample_size,
            };
            IndexBuilder::build_from_files(&dir, &emb_path, dims, stream_dtype, opts)
        });

        let built = result.map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            live: built.live,
            passages: built.passages,
        })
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
                    if let Err(e) = ps.append(PassageRecord {
                        id,
                        text: text.clone(),
                        timestamp: 0,
                        source: source::DOC,
                        meta: serde_json::Value::Null,
                        tokens: Vec::new(),
                    }) {
                        for &rid in &out {
                            let _ = live.tombstone(rid);
                        }
                        return Err(format!("passage append failed: {e}"));
                    }
                }
                if let Err(e) = ps.flush() {
                    for &rid in &out {
                        let _ = live.tombstone(rid);
                    }
                    return Err(format!("passage flush failed: {e}"));
                }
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
