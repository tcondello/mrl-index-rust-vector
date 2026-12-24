//! PyO3 + rust-numpy bindings for `mrl-index`.

use std::path::PathBuf;

use half::f16;
use mrl_index::block::source;
use mrl_index::builder::{BuildFromFilesOpts, StreamDtype, TextsFormat};
use mrl_index::db::{MrlDatabase, SearchOpts};
use mrl_index::metadata::{FilterExpr, MetadataDoc, MetadataValue};
use mrl_index::scan::BlockFilter;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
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
    db: MrlDatabase,
}

fn py_to_metadata_value(obj: &Bound<'_, PyAny>) -> PyResult<MetadataValue> {
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(MetadataValue::Bool(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(MetadataValue::Int(i));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(MetadataValue::Str(s));
    }
    Err(PyValueError::new_err(
        "metadata values must be str, int, or bool",
    ))
}

fn py_to_metadata_docs(
    meta: Option<&Bound<'_, PyAny>>,
    expected_n: usize,
) -> PyResult<Option<Vec<MetadataDoc>>> {
    let Some(obj) = meta else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let list = obj
        .cast::<pyo3::types::PyList>()
        .map_err(|_| PyValueError::new_err("metadata must be a list of dicts"))?;
    if list.len() != expected_n {
        return Err(PyValueError::new_err(format!(
            "metadata length ({}) must match vectors rows ({expected_n})",
            list.len()
        )));
    }
    let mut docs = Vec::with_capacity(expected_n);
    for item in list.iter() {
        let mut doc = MetadataDoc::new();
        if !item.is_none() {
            let dict = item
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("each metadata element must be a dict"))?;
            for (k, v) in dict.iter() {
                let key: String = k
                    .extract()
                    .map_err(|_| PyValueError::new_err("metadata keys must be str"))?;
                doc.insert(key, py_to_metadata_value(&v)?);
            }
        }
        docs.push(doc);
    }
    Ok(Some(docs))
}

fn py_to_filter_expr(obj: &Bound<'_, PyAny>) -> PyResult<FilterExpr> {
    if let Ok(json_str) = obj.extract::<String>() {
        return serde_json::from_str::<FilterExpr>(&json_str)
            .map_err(|e| PyValueError::new_err(format!("invalid JSON filter expression: {e}")));
    }
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("filter must be a dict or JSON string"))?;
    if dict.len() == 1 {
        let (k_any, v_any) = dict.iter().next().unwrap();
        let op: String = k_any
            .extract()
            .map_err(|_| PyValueError::new_err("filter dict keys must be str"))?;
        match op.as_str() {
            "eq" => {
                let seq: Vec<Bound<'_, PyAny>> = v_any
                    .extract()
                    .map_err(|_| PyValueError::new_err("'eq' expects [field, value]"))?;
                if seq.len() != 2 {
                    return Err(PyValueError::new_err("'eq' expects [field, value]"));
                }
                let field: String = seq[0].extract()?;
                let value = py_to_metadata_value(&seq[1])?;
                return Ok(FilterExpr::Eq { field, value });
            }
            "in" => {
                let seq: Vec<Bound<'_, PyAny>> = v_any
                    .extract()
                    .map_err(|_| PyValueError::new_err("'in' expects [field, [values...]]"))?;
                if seq.len() != 2 {
                    return Err(PyValueError::new_err("'in' expects [field, [values...]]"));
                }
                let field: String = seq[0].extract()?;
                let raw_vals: Vec<Bound<'_, PyAny>> = seq[1].extract()?;
                let mut values = Vec::with_capacity(raw_vals.len());
                for rv in raw_vals {
                    values.push(py_to_metadata_value(&rv)?);
                }
                return Ok(FilterExpr::In { field, values });
            }
            "range" => {
                let seq: Vec<Bound<'_, PyAny>> = v_any
                    .extract()
                    .map_err(|_| PyValueError::new_err("'range' expects [field, min, max]"))?;
                if seq.len() != 3 {
                    return Err(PyValueError::new_err("'range' expects [field, min, max]"));
                }
                let field: String = seq[0].extract()?;
                let min: Option<i64> = if seq[1].is_none() {
                    None
                } else {
                    Some(seq[1].extract()?)
                };
                let max: Option<i64> = if seq[2].is_none() {
                    None
                } else {
                    Some(seq[2].extract()?)
                };
                return Ok(FilterExpr::Range { field, min, max });
            }
            "and" => {
                let seq: Vec<Bound<'_, PyAny>> = v_any
                    .extract()
                    .map_err(|_| PyValueError::new_err("'and' expects a list of filters"))?;
                let mut exprs = Vec::with_capacity(seq.len());
                for sub in seq {
                    exprs.push(py_to_filter_expr(&sub)?);
                }
                return Ok(FilterExpr::And(exprs));
            }
            "or" => {
                let seq: Vec<Bound<'_, PyAny>> = v_any
                    .extract()
                    .map_err(|_| PyValueError::new_err("'or' expects a list of filters"))?;
                let mut exprs = Vec::with_capacity(seq.len());
                for sub in seq {
                    exprs.push(py_to_filter_expr(&sub)?);
                }
                return Ok(FilterExpr::Or(exprs));
            }
            "not" => {
                return Ok(FilterExpr::Not(Box::new(py_to_filter_expr(&v_any)?)));
            }
            _ => {}
        }
    }
    // Shorthand equality dict: {"category": "sci", "year": 2024}
    let mut clauses = Vec::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        let field: String = k
            .extract()
            .map_err(|_| PyValueError::new_err("filter keys must be str"))?;
        let value = py_to_metadata_value(&v)?;
        clauses.push(FilterExpr::Eq { field, value });
    }
    if clauses.len() == 1 {
        Ok(clauses.into_iter().next().unwrap())
    } else {
        Ok(FilterExpr::And(clauses))
    }
}

#[pymethods]
impl PyMrlIndex {
    /// Build a zero-config index (SVD rotation + auto-rank Int8 Stage-2 + PaxBlock64 v2 + optional FSST).
    #[classmethod]
    #[pyo3(signature = (path, vectors, texts=None, nlist=None, metadata=None))]
    fn build(
        _cls: &Bound<'_, pyo3::types::PyType>,
        py: Python<'_>,
        path: String,
        vectors: &Bound<'_, PyAny>,
        texts: Option<Vec<String>>,
        nlist: Option<usize>,
        metadata: Option<&Bound<'_, PyAny>>,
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
        let meta_docs = py_to_metadata_docs(metadata, n)?;

        let dir = PathBuf::from(&path);
        let result: Result<MrlDatabase, String> = py.detach(move || {
            let vecs = raw_vecs.into_f32();
            MrlDatabase::build_from_slice_with_metadata(
                &dir,
                &vecs,
                n,
                dims,
                texts.as_deref(),
                meta_docs.as_deref(),
                nlist,
            )
            .map_err(|e| e.to_string())
        });

        let db = result.map_err(PyRuntimeError::new_err)?;
        Ok(Self { db })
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

        let result: Result<MrlDatabase, String> = py.detach(move || {
            let opts = BuildFromFilesOpts {
                texts_path: text_spec.as_ref().map(|(p, _)| p.as_path()),
                texts_format: text_spec
                    .as_ref()
                    .map(|(_, f)| *f)
                    .unwrap_or(TextsFormat::Txt),
                nlist,
                sample_size,
            };
            MrlDatabase::build_from_files(&dir, &emb_path, dims, stream_dtype, opts)
                .map_err(|e| e.to_string())
        });

        let db = result.map_err(PyRuntimeError::new_err)?;
        Ok(Self { db })
    }

    /// Open an existing index directory (instant zero-copy mmap / ParallelPread load).
    #[classmethod]
    fn open(_cls: &Bound<'_, pyo3::types::PyType>, py: Python<'_>, path: String) -> PyResult<Self> {
        let dir = PathBuf::from(&path);
        let result: Result<MrlDatabase, String> =
            py.detach(move || MrlDatabase::open(&dir).map_err(|e| e.to_string()));
        let db = result.map_err(PyIOError::new_err)?;
        Ok(Self { db })
    }

    /// Live-append a 2D `(M, D)` batch into the WAL-backed delta buffer (`<10 ms` TTFQ).
    #[pyo3(signature = (vectors, texts=None, timestamp=0, source_mask=0, metadata=None))]
    fn add(
        &mut self,
        py: Python<'_>,
        vectors: &Bound<'_, PyAny>,
        texts: Option<Vec<String>>,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<u64>> {
        let (raw_vecs, m, d) = extract_vectors_2d_raw(vectors)?;
        let expected = self.db.dims();
        if d != expected {
            return Err(PyValueError::new_err(format!(
                "vector dim {d} does not match index dims {expected}"
            )));
        }
        if self.db.has_texts() {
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
        let meta_docs = py_to_metadata_docs(metadata, m)?;

        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };
        let db = &mut self.db;
        let ids: Result<Vec<u64>, String> = py.detach(move || {
            let vecs = raw_vecs.into_f32();
            db.add_batch_with_metadata(
                &vecs,
                m,
                texts.as_deref(),
                timestamp,
                src,
                meta_docs.as_deref(),
            )
            .map_err(|e| e.to_string())
        });

        ids.map_err(PyRuntimeError::new_err)
    }

    /// Soft-delete a vector by corpus ID (durable via WAL tombstone).
    fn delete(&mut self, id: u64) -> PyResult<bool> {
        self.db
            .delete(id)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Compact buffered delta rows into the main IVF slab + Stage-2 store.
    fn compact<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let db = &mut self.db;
        let stats = py
            .detach(move || db.compact().map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("n_compacted", stats.n_compacted)?;
        d.set_item("secs", stats.secs)?;
        Ok(d)
    }

    /// Search with a 1D `(D,)` single query or 2D `(Q, D)` batch query.
    #[pyo3(signature = (query, k=10, nprobe=64, shortlist=1024, time_lo=None, time_hi=None, source_mask=None, filter=None))]
    #[allow(clippy::too_many_arguments)]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
        k: usize,
        nprobe: usize,
        shortlist: usize,
        time_lo: Option<u32>,
        time_hi: Option<u32>,
        source_mask: Option<u32>,
        filter: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if k == 0 {
            return Err(PyValueError::new_err("k must be >= 1"));
        }
        let (raw_q, nq, d, is_1d) = extract_queries_raw(query)?;
        let expected = self.db.dims();
        if d != expected {
            return Err(PyValueError::new_err(format!(
                "query dim {d} does not match index dims {expected}"
            )));
        }
        if nq == 0 {
            return Err(PyValueError::new_err("query batch must be non-empty"));
        }
        let metadata_filter: Option<FilterExpr> = match filter {
            Some(f) if !f.is_none() => Some(py_to_filter_expr(f)?),
            _ => None,
        };

        // Enforce locked shortlist floor (>= 256) and scale Stage-2 top-k with k.
        let sl = shortlist.max(k).max(256);
        let stage2_k = k.max(256);
        let block_filter = BlockFilter {
            time_lo,
            time_hi,
            source_mask,
        };
        let live = self.db.live();
        let passages = self.db.passages();

        let batch_res: Result<Vec<(Vec<i64>, Vec<f32>, Option<Vec<String>>)>, String> =
            py.detach(move || {
                let q_data = raw_q.into_f32();
                let run_one =
                    |qi: usize| -> Result<(Vec<i64>, Vec<f32>, Option<Vec<String>>), String> {
                        let q = &q_data[qi * d..(qi + 1) * d];
                        let res = if let Some(ref mf) = metadata_filter {
                            live.query_vector_scored_with_metadata(
                                q,
                                nprobe,
                                sl,
                                stage2_k,
                                block_filter,
                                Some(mf),
                            )
                            .map_err(|e| format!("query_vector_scored_with_metadata failed: {e}"))?
                        } else {
                            live.query_vector_scored_filtered(q, nprobe, sl, stage2_k, block_filter)
                                .map_err(|e| format!("query_vector_scored_filtered failed: {e}"))?
                        };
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
                self.db.passages().map(|_| Vec::with_capacity(nq));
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

    /// Run a diagnostic 1D search exposing per-stage microsecond timings and optional recall ceilings.
    #[pyo3(signature = (query, k=10, nprobe=64, shortlist=1024, time_lo=None, time_hi=None, source_mask=None, ground_truth=None))]
    #[allow(clippy::too_many_arguments)]
    fn explain_search<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
        k: usize,
        nprobe: usize,
        shortlist: usize,
        time_lo: Option<u32>,
        time_hi: Option<u32>,
        source_mask: Option<u32>,
        ground_truth: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if k == 0 {
            return Err(PyValueError::new_err("k must be >= 1"));
        }
        let (raw_q, nq, d, is_1d) = extract_queries_raw(query)?;
        if !is_1d || nq != 1 {
            return Err(PyValueError::new_err(
                "explain_search expects a 1D query vector (D,)",
            ));
        }
        let expected = self.db.dims();
        if d != expected {
            return Err(PyValueError::new_err(format!(
                "query dim {d} does not match index dims {expected}"
            )));
        }
        let opts = SearchOpts {
            k,
            nprobe,
            shortlist: shortlist.max(k).max(256),
            filter: BlockFilter {
                time_lo,
                time_hi,
                source_mask,
            },
            metadata_filter: None,
        };
        let db = &self.db;
        let diag = py
            .detach(move || {
                let q = raw_q.into_f32();
                db.explain_search(&q, opts, ground_truth.as_deref())
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;

        let out = PyDict::new(py);
        out.set_item("probed_clusters", diag.probed_clusters)?;
        out.set_item("blocks_scanned", diag.blocks_scanned)?;
        out.set_item(
            "vectors_in_probed_clusters",
            diag.vectors_in_probed_clusters,
        )?;
        out.set_item("shortlist_len", diag.shortlist_ids.len())?;
        out.set_item("rotate_us", diag.rotate_us)?;
        out.set_item("centroid_us", diag.centroid_us)?;
        out.set_item("scan_us", diag.scan_us)?;
        out.set_item("stage2_us", diag.stage2_us)?;
        out.set_item("total_us", diag.total_us)?;
        if let Some(c) = diag.ceiling {
            let cd = PyDict::new(py);
            cd.set_item("k", c.k)?;
            cd.set_item("cluster_cov_at_k", c.cluster_cov_at_k)?;
            cd.set_item("shortlist_cov_at_k", c.shortlist_cov_at_k)?;
            cd.set_item("recall_at_k", c.recall_at_k)?;
            cd.set_item("stage2_retention_at_k", c.stage2_retention_at_k)?;
            cd.set_item("bottleneck", c.bottleneck())?;
            out.set_item("ceiling", cd)?;
        } else {
            out.set_item("ceiling", py.None())?;
        }
        Ok(out)
    }

    /// Total number of live vectors (base IVF + WAL delta).
    fn len(&self) -> usize {
        self.db.len()
    }

    fn __len__(&self) -> usize {
        self.db.len()
    }

    /// Input embedding dimensionality `D`.
    #[getter]
    fn dims(&self) -> usize {
        self.db.dims()
    }

    /// Effective Stage-2 dimensionality (auto-ranked via SVD).
    #[getter]
    fn stage2_dims(&self) -> usize {
        self.db
            .live()
            .stage2
            .as_ref()
            .map(|s2| s2.stage2_dims())
            .unwrap_or_else(|| self.db.live().rotation.recommended_stage2_dims())
    }
}

#[pymodule]
fn _mrl_index(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMrlIndex>()?;
    Ok(())
}
