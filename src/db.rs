//! Unified [`MrlDatabase`] facade and modality-agnostic [`VectorEmbedder`] trait.
//!
//! Combines [`LiveIvfIndex`] (mandatory `Q_init` SVD + IVF + `PaxBlock64` v2 + `DeltaBuffer` WAL +
//! auto-rank `Int8` Stage-2), optional [`PassageStore`] (`FSST` UTF-8 payloads), and an optional
//! pluggable [`VectorEmbedder`] behind a single ergonomic Rust API shared by applications, CLI,
//! and Python bindings.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use parking_lot::{Condvar, Mutex, RwLock};

use crate::block::{source, MRL_PREFIX_DIMS, RABITQ_DIMS};
use crate::builder::{BuildFromFilesOpts, BuiltIndex, IndexBuilder, StreamDtype};
use crate::config::{EngineConfig, PassageCompression, Stage2IoMode};
use crate::eden::EdenFit;
use crate::embed::HashingEmbedder;
use crate::live_ivf::{CompactStats, LiveIvfError, LiveIvfIndex, QueryDiagnostics};
use crate::metadata::{FilterExpr, MetadataDoc};
use crate::passage::{FsstPassageWriter, PassageError, PassageRecord, PassageStore};
use crate::rotation::OrthogonalRotation;
use crate::scan::BlockFilter;

/// Errors returned by [`MrlDatabase`] and [`VectorEmbedder`].
#[derive(Debug, thiserror::Error)]
pub enum DbError {
    #[error(transparent)]
    Live(#[from] LiveIvfError),
    #[error(transparent)]
    Passage(#[from] PassageError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("embedder: {0}")]
    Embedder(String),
    #[error("db: {0}")]
    Msg(String),
}

/// Modality-agnostic input payload accepted by [`VectorEmbedder`].
#[derive(Debug, Clone, Copy)]
pub enum EmbedInput<'a> {
    /// UTF-8 text (query, passage, caption, transcript, or JSON metadata).
    Text(&'a str),
    /// Encoded image bytes (PNG, JPEG, WebP, etc.).
    ImageBytes(&'a [u8]),
    /// Mono/interleaved PCM audio samples with sample rate in Hz.
    AudioPcm {
        samples: &'a [f32],
        sample_rate: u32,
    },
    /// Encoded video frame bytes with presentation timestamp in milliseconds.
    VideoFrame { bytes: &'a [u8], timestamp_ms: u64 },
    /// Arbitrary modality payload identified by MIME type.
    Custom { mime: &'a str, bytes: &'a [u8] },
}

/// Pluggable modality-agnostic embedding adapter for [`MrlDatabase`].
///
/// The core index only speaks `f32`/`f16` vectors and opaque UTF-8 payloads; any encoder
/// (EmbeddingGemma-2, Jina v5.1 Omni, SigLIP 2, Qwen3, ONNX, or remote API) plugs in by
/// implementing this trait without touching indexing, storage, or search internals.
pub trait VectorEmbedder: Send + Sync {
    /// Output embedding dimensionality (must match the index's `dims()`).
    fn dims(&self) -> usize;

    /// Human-readable model identifier (e.g. `"google/embeddinggemma-2"`).
    fn name(&self) -> &str;

    /// Embed a query input into a normalized `f32` vector of length [`Self::dims`].
    fn embed_query(&self, input: &EmbedInput<'_>) -> Result<Vec<f32>, DbError>;

    /// Embed a document/item input into a normalized `f32` vector of length [`Self::dims`].
    fn embed_doc(&self, input: &EmbedInput<'_>) -> Result<Vec<f32>, DbError>;

    /// Embed a batch of documents/items (override for batched GPU/AMX/Metal inference).
    fn embed_docs_batch(&self, inputs: &[EmbedInput<'_>]) -> Result<Vec<Vec<f32>>, DbError> {
        let mut out = Vec::with_capacity(inputs.len());
        for input in inputs {
            out.push(self.embed_doc(input)?);
        }
        Ok(out)
    }
}

impl VectorEmbedder for HashingEmbedder {
    fn dims(&self) -> usize {
        HashingEmbedder::dims(self)
    }

    fn name(&self) -> &str {
        "hashing-embedder"
    }

    fn embed_query(&self, input: &EmbedInput<'_>) -> Result<Vec<f32>, DbError> {
        match input {
            EmbedInput::Text(s) => Ok(crate::rerank::Embedder::embed(self, &[(*s).to_string()])
                .into_iter()
                .next()
                .unwrap()),
            _ => Err(DbError::Embedder(
                "HashingEmbedder only supports EmbedInput::Text".into(),
            )),
        }
    }

    fn embed_doc(&self, input: &EmbedInput<'_>) -> Result<Vec<f32>, DbError> {
        self.embed_query(input)
    }
}

/// Query-time tuning and filtering knobs for [`MrlDatabase::search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOpts {
    /// Number of final top-k results to return (default `10`).
    pub k: usize,
    /// Number of IVF clusters to probe (default `64`).
    pub nprobe: usize,
    /// Stage-1 shortlist capacity forwarded to Stage-2 reranking (default `1024`).
    pub shortlist: usize,
    /// Optional block-level temporal and `source_mask` filter.
    pub filter: BlockFilter,
    /// Optional exact single-stage Roaring-bitmap metadata filter expression.
    pub metadata_filter: Option<FilterExpr>,
}

impl Default for SearchOpts {
    fn default() -> Self {
        Self {
            k: 10,
            nprobe: 64,
            shortlist: 1024,
            filter: BlockFilter::default(),
            metadata_filter: None,
        }
    }
}

/// One ranked search hit returned by [`MrlDatabase::search`].
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub id: u64,
    pub score: f32,
    pub text: Option<String>,
}

/// Ranked hits plus per-stage wall-clock latency breakdown (ms).
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub hits: Vec<SearchHit>,
    pub scan_ms: f64,
    pub stage2_ms: f64,
    pub centroid_ms: f64,
    pub fetch_ms: f64,
}

/// Unified local vector database owning [`LiveIvfIndex`], optional [`PassageStore`],
/// and optional [`VectorEmbedder`].
pub struct MrlDatabase {
    live: LiveIvfIndex,
    passages: Option<PassageStore>,
    embedder: Option<Arc<dyn VectorEmbedder>>,
}

impl MrlDatabase {
    /// Wrap a freshly built [`BuiltIndex`].
    pub fn from_built(built: BuiltIndex) -> Self {
        Self {
            live: built.live,
            passages: built.passages,
            embedder: None,
        }
    }

    /// Create an empty bootstrap database ready for incremental `add()` / `add_input()` inserts.
    ///
    /// Automatically promotes to IVF + Stage-2 on `compact()` or once `ivf_auto_promote_threshold`
    /// is reached.
    pub fn create_bootstrap(
        dir: impl AsRef<Path>,
        dims: usize,
        with_texts: bool,
        use_gemma2: bool,
    ) -> Result<Self, DbError> {
        let min_dims = MRL_PREFIX_DIMS + RABITQ_DIMS;
        if dims < min_dims {
            return Err(DbError::Msg(format!(
                "embedding dims must be >= {min_dims}, got {dims}"
            )));
        }
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        for stale in ["delta", "passages"] {
            let p = dir.join(stale);
            if p.exists() {
                fs::remove_dir_all(&p)?;
            }
        }
        let cfg = EngineConfig {
            embed_dims: dims,
            use_gemma2,
            ivf_nlist: Some(0),
            ivf_nprobe: Some(1),
            stage2_rerank: true,
            stage2_bits: 8,
            stage2_top_k: 256,
            stage2_io_mode: Stage2IoMode::ParallelPread,
            passage_compression: PassageCompression::Fsst,
            ..EngineConfig::default()
        };
        cfg.validate().map_err(DbError::Msg)?;
        let cfg_json = serde_json::to_string_pretty(&cfg)
            .map_err(|e| DbError::Msg(format!("serialize config.json: {e}")))?;
        fs::write(dir.join("config.json"), cfg_json)?;

        let eden = EdenFit::default_prefix(cfg.eden_seed);
        eden.save_json(dir.join("eden_prefix.json"))
            .map_err(|e| DbError::Msg(format!("save eden_prefix.json: {e}")))?;
        let mut eye = vec![0.0f32; dims * dims];
        for i in 0..dims {
            eye[i * dims + i] = 1.0;
        }
        let rot = OrthogonalRotation::from_row_major(dims, dims, eye).map_err(DbError::Msg)?;
        let live = LiveIvfIndex::create_bootstrap(dir, cfg, eden, rot)?;

        let passages = if with_texts {
            let pdir = dir.join("passages");
            let seed_samples: &[&[u8]] = &[
                b"the quick brown fox jumps over the lazy dog",
                b"local vector database retrieval passage text",
                b"rust embedding index search query document",
            ];
            let writer = FsstPassageWriter::create(&pdir, seed_samples)?;
            writer.finish()?;
            Some(PassageStore::open(&pdir)?)
        } else {
            None
        };

        Ok(Self {
            live,
            passages,
            embedder: None,
        })
    }

    /// Build a zero-config index from an in-memory row-major `n × dims` `f32` slice.
    pub fn build_from_slice(
        dir: impl AsRef<Path>,
        vectors: &[f32],
        n: usize,
        dims: usize,
        texts: Option<&[String]>,
        nlist: Option<usize>,
    ) -> Result<Self, DbError> {
        Self::build_from_slice_with_metadata(dir, vectors, n, dims, texts, None, nlist)
    }

    /// Build a zero-config index from an in-memory row-major `n × dims` `f32` slice with
    /// optional per-document structured metadata (`metadata.bin`).
    pub fn build_from_slice_with_metadata(
        dir: impl AsRef<Path>,
        vectors: &[f32],
        n: usize,
        dims: usize,
        texts: Option<&[String]>,
        metadata: Option<&[MetadataDoc]>,
        nlist: Option<usize>,
    ) -> Result<Self, DbError> {
        let built = IndexBuilder::build_from_slice_with_metadata(
            dir, vectors, n, dims, texts, metadata, nlist,
        )
        .map_err(DbError::Msg)?;
        Ok(Self::from_built(built))
    }

    /// Build a zero-OOM streaming index directly from raw binary embeddings (`f32`/`f16`)
    /// and an optional line-delimited text file (`tsv`, `jsonl`, or `txt`).
    pub fn build_from_files(
        dir: impl AsRef<Path>,
        vectors_path: impl AsRef<Path>,
        dims: usize,
        dtype: StreamDtype,
        opts: BuildFromFilesOpts<'_>,
    ) -> Result<Self, DbError> {
        let built = IndexBuilder::build_from_files(dir, vectors_path, dims, dtype, opts)
            .map_err(DbError::Msg)?;
        Ok(Self::from_built(built))
    }

    /// Open an existing index directory (`config.json` + `eden_prefix.json` + `LiveIvfIndex` +
    /// optional `passages/`). Validates `config.json` before loading index structures.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, DbError> {
        Self::open_verified(dir, false)
    }

    /// Open an existing index directory with optional full `PaxBlock64` CRC32 verification
    /// (`verify_crcs = true` verifies every block checksum in parallel and opens passages
    /// strictly read-only without filesystem mutations).
    pub fn open_verified(dir: impl AsRef<Path>, verify_crcs: bool) -> Result<Self, DbError> {
        let dir = dir.as_ref();
        let cfg_bytes = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| DbError::Msg(format!("read config.json in {}: {e}", dir.display())))?;
        let cfg: EngineConfig = serde_json::from_str(&cfg_bytes)
            .map_err(|e| DbError::Msg(format!("parse config.json: {e}")))?;
        cfg.validate()
            .map_err(|e| DbError::Msg(format!("invalid config.json: {e}")))?;
        let eden = EdenFit::load_json(dir.join("eden_prefix.json"))
            .map_err(|e| DbError::Msg(format!("load eden_prefix.json: {e}")))?;
        let live = LiveIvfIndex::open_verified(dir, cfg, eden, verify_crcs)?;
        let pdir = dir.join("passages");
        let passages = if pdir.join("passages.idx").is_file() {
            if verify_crcs {
                Some(PassageStore::open_readonly(&pdir)?)
            } else {
                Some(PassageStore::open(&pdir)?)
            }
        } else {
            None
        };
        Ok(Self {
            live,
            passages,
            embedder: None,
        })
    }

    /// Attach a [`VectorEmbedder`] for [`Self::add_input`] and [`Self::search_input`].
    pub fn with_embedder(mut self, embedder: Arc<dyn VectorEmbedder>) -> Result<Self, DbError> {
        let expected = self.dims();
        if embedder.dims() != expected {
            return Err(DbError::Embedder(format!(
                "embedder '{}' dims ({}) != index dims ({expected})",
                embedder.name(),
                embedder.dims()
            )));
        }
        self.embedder = Some(embedder);
        Ok(self)
    }

    /// Input embedding dimensionality expected by this index.
    pub fn dims(&self) -> usize {
        self.live.rotation.cols()
    }

    /// Number of live (non-tombstoned) vectors across main IVF slab + delta buffer.
    pub fn len(&self) -> usize {
        self.live.live_count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of live vectors currently buffered in the WAL-backed delta buffer.
    pub fn delta_len(&self) -> usize {
        self.live.delta_len()
    }

    /// Whether this database stores UTF-8 passage/payload strings.
    pub fn has_texts(&self) -> bool {
        self.passages.is_some()
    }

    pub fn live(&self) -> &LiveIvfIndex {
        &self.live
    }

    pub fn live_mut(&mut self) -> &mut LiveIvfIndex {
        &mut self.live
    }

    pub fn passages(&self) -> Option<&PassageStore> {
        self.passages.as_ref()
    }

    pub fn passages_mut(&mut self) -> Option<&mut PassageStore> {
        self.passages.as_mut()
    }

    pub fn embedder(&self) -> Option<&Arc<dyn VectorEmbedder>> {
        self.embedder.as_ref()
    }

    /// Fetch a stored UTF-8 text/payload by corpus ID.
    ///
    /// Returns `Ok(None)` if no passage store is attached or if `id` has been soft-deleted
    /// (tombstoned). Physical erasure of deleted payloads from append-only `passages.bin`
    /// requires rebuilding/vacuuming the index.
    pub fn fetch_text(&self, id: u64) -> Result<Option<String>, DbError> {
        if !self.live.is_live_id(id) {
            return Ok(None);
        }
        match self.passages.as_ref() {
            Some(ps) => Ok(Some(ps.fetch_text(id)?)),
            None => Ok(None),
        }
    }

    /// Live-append a single precomputed embedding (and optional UTF-8 text payload).
    ///
    /// WAL frames are flushed to the OS page cache by default (`EngineConfig::wal_sync_all = false`);
    /// enable `wal_sync_all = true` or call `self.live().sync_delta()` for power-loss durability.
    pub fn add(
        &mut self,
        vector: &[f32],
        text: Option<&str>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, DbError> {
        self.add_with_metadata(vector, text, timestamp, source_mask, None)
    }

    /// Live-append a single precomputed embedding with optional text and structured metadata.
    pub fn add_with_metadata(
        &mut self,
        vector: &[f32],
        text: Option<&str>,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&MetadataDoc>,
    ) -> Result<u64, DbError> {
        let texts_owned = text.map(|t| vec![t.to_string()]);
        let meta_owned = metadata.map(|m| vec![m.clone()]);
        let ids = self.add_batch_with_metadata(
            vector,
            1,
            texts_owned.as_deref(),
            timestamp,
            source_mask,
            meta_owned.as_deref(),
        )?;
        Ok(ids[0])
    }

    /// Live-append a row-major `n × dims` batch of precomputed embeddings (and optional texts).
    ///
    /// WAL frames are flushed to the OS page cache by default (`EngineConfig::wal_sync_all = false`);
    /// enable `wal_sync_all = true` or call `self.live().sync_delta()` for power-loss durability.
    /// If `PassageStore` append or flush fails after vector insertion, newly inserted delta IDs
    /// are tombstoned so vector and passage stores remain consistent.
    pub fn add_batch(
        &mut self,
        vectors: &[f32],
        n: usize,
        texts: Option<&[String]>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<Vec<u64>, DbError> {
        self.add_batch_with_metadata(vectors, n, texts, timestamp, source_mask, None)
    }

    /// Live-append a batch of precomputed embeddings with optional texts and per-doc metadata.
    pub fn add_batch_with_metadata(
        &mut self,
        vectors: &[f32],
        n: usize,
        texts: Option<&[String]>,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&[MetadataDoc]>,
    ) -> Result<Vec<u64>, DbError> {
        let expected = self.dims();
        if vectors.len() != n * expected {
            return Err(DbError::Msg(format!(
                "vectors len ({}) != n*dims ({n}*{expected}={})",
                vectors.len(),
                n * expected
            )));
        }
        if self.passages.is_some() {
            match texts {
                Some(ts) if ts.len() == n => {}
                Some(ts) => {
                    return Err(DbError::Msg(format!(
                        "texts length ({}) must match vectors rows ({n})",
                        ts.len()
                    )));
                }
                None => {
                    return Err(DbError::Msg(
                        "index was built with texts; `texts` must be provided to add_batch()"
                            .into(),
                    ));
                }
            }
        } else if texts.is_some() {
            return Err(DbError::Msg(
                "index was built without texts; cannot attach texts in add_batch()".into(),
            ));
        }

        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };
        let ids = self
            .live
            .insert_vectors_batch_with_metadata(vectors, n, timestamp, src, metadata)?;
        if let (Some(ps), Some(ts)) = (self.passages.as_mut(), texts) {
            for (&id, text) in ids.iter().zip(ts.iter()) {
                if let Err(e) = ps.append(PassageRecord {
                    id,
                    text: text.clone(),
                    timestamp,
                    source: src,
                    meta: serde_json::Value::Null,
                    tokens: Vec::new(),
                }) {
                    for &rid in &ids {
                        let _ = self.live.tombstone(rid);
                    }
                    return Err(DbError::Passage(e));
                }
            }
            if let Err(e) = ps.flush() {
                for &rid in &ids {
                    let _ = self.live.tombstone(rid);
                }
                return Err(DbError::Passage(e));
            }
        }
        Ok(ids)
    }

    /// Embed a modality input via the attached [`VectorEmbedder`] and live-append it.
    pub fn add_input(
        &mut self,
        input: &EmbedInput<'_>,
        payload: Option<&str>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, DbError> {
        let emb = {
            let embedder = self.embedder.as_ref().ok_or_else(|| {
                DbError::Embedder("no VectorEmbedder attached to MrlDatabase".into())
            })?;
            embedder.embed_doc(input)?
        };
        self.add(&emb, payload, timestamp, source_mask)
    }

    /// Soft-delete a vector by corpus ID (logged to `delta.wal`).
    ///
    /// WAL frames are flushed to the OS page cache by default (`EngineConfig::wal_sync_all = false`);
    /// enable `wal_sync_all = true` or call `self.live().sync_delta()` for power-loss durability.
    /// Tombstoned IDs are immediately hidden from search and [`Self::fetch_text`]; physical erasure
    /// from append-only `passages.bin` requires rebuilding/vacuuming the index.
    pub fn delete(&mut self, id: u64) -> Result<bool, DbError> {
        Ok(self.live.tombstone(id)?)
    }

    /// Compact buffered delta rows into the main IVF slab + Stage-2 store.
    pub fn compact(&mut self) -> Result<CompactStats, DbError> {
        Ok(self.live.compact_delta()?)
    }

    /// Search with a precomputed query embedding, returning ranked [`SearchHit`]s and timings.
    pub fn search(&self, query: &[f32], opts: SearchOpts) -> Result<SearchResult, DbError> {
        let expected = self.dims();
        if query.len() != expected {
            return Err(DbError::Msg(format!(
                "query dim ({}) != index dims ({expected})",
                query.len()
            )));
        }
        let k = opts.k.max(1);
        let eff_sl = opts.shortlist.max(k);
        let res = if let Some(ref mf) = opts.metadata_filter {
            self.live.query_vector_scored_with_metadata(
                query,
                opts.nprobe.max(1),
                eff_sl,
                k,
                opts.filter,
                Some(mf),
            )?
        } else {
            self.live.query_vector_scored_filtered(
                query,
                opts.nprobe.max(1),
                eff_sl,
                k,
                opts.filter,
            )?
        };
        let t_fetch = Instant::now();
        let top_hits = &res.hits[..res.hits.len().min(k)];
        let hits = if let Some(ps) = self.passages.as_ref() {
            let fetch_ids: Vec<u64> = top_hits.iter().map(|&(id, _)| id as u64).collect();
            let fetched = ps.fetch_many(&fetch_ids)?;
            top_hits
                .iter()
                .zip(fetched)
                .map(|(&(id, score), (_, text))| SearchHit {
                    id: id as u64,
                    score,
                    text: Some(text),
                })
                .collect()
        } else {
            top_hits
                .iter()
                .map(|&(id, score)| SearchHit {
                    id: id as u64,
                    score,
                    text: None,
                })
                .collect()
        };
        let fetch_ms = t_fetch.elapsed().as_secs_f64() * 1000.0;
        Ok(SearchResult {
            hits,
            scan_ms: res.scan_ms,
            stage2_ms: res.stage2_ms,
            centroid_ms: res.centroid_ms,
            fetch_ms,
        })
    }

    /// Run a diagnostic search exposing probed IVF clusters, shortlist IDs, microsecond
    /// per-stage timings, and optional per-stage recall ceilings (`cluster_cov@k`,
    /// `shortlist_cov@k`, `recall@k`, `stage2_retention@k`).
    pub fn explain_search(
        &self,
        query: &[f32],
        opts: SearchOpts,
        ground_truth: Option<&[usize]>,
    ) -> Result<QueryDiagnostics, DbError> {
        let expected = self.dims();
        if query.len() != expected {
            return Err(DbError::Msg(format!(
                "query dim ({}) != index dims ({expected})",
                query.len()
            )));
        }
        let k = opts.k.max(1);
        let eff_sl = opts.shortlist.max(k);
        Ok(self.live.explain_query_vector(
            query,
            opts.nprobe.max(1),
            eff_sl,
            k,
            opts.filter,
            ground_truth,
        )?)
    }

    /// Embed a modality query via the attached [`VectorEmbedder`] and run [`Self::search`].
    pub fn search_input(
        &self,
        input: &EmbedInput<'_>,
        opts: SearchOpts,
    ) -> Result<SearchResult, DbError> {
        let embedder = self
            .embedder
            .as_ref()
            .ok_or_else(|| DbError::Embedder("no VectorEmbedder attached to MrlDatabase".into()))?;
        let q = embedder.embed_query(input)?;
        self.search(&q, opts)
    }
}

struct CompactionState {
    pending: bool,
    shutdown: bool,
    in_progress: bool,
    compactions_completed: u64,
    last_error: Option<String>,
}

/// Thread-safe [`MrlDatabase`] wrapper with opt-in non-blocking background compaction.
///
/// Concurrent `search()` / `search_input()` / `explain_search()` calls acquire shared read locks
/// (`parking_lot::RwLock`) while `add()` / `add_batch()` / `add_input()` append directly to the
/// WAL-backed delta buffer and return immediately (`< 1 ms`) without blocking on IVF compaction.
/// By default (`EngineConfig::wal_sync_all = false`), WAL frames are flushed to the OS page cache;
/// enable `wal_sync_all = true` or call `LiveIvfIndex::sync_delta()` for power-loss durability.
/// Once `delta_len() >= compact_threshold`, a dedicated background worker thread compacts buffered
/// delta rows into the main IVF slab + Stage-2 store.
pub struct ConcurrentMrlDatabase {
    inner: Arc<RwLock<MrlDatabase>>,
    embedder: Option<Arc<dyn VectorEmbedder>>,
    compact_threshold: usize,
    state: Arc<(Mutex<CompactionState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl ConcurrentMrlDatabase {
    /// Wrap an existing [`MrlDatabase`] with a background compaction worker that triggers
    /// whenever `delta_len() >= compact_threshold`.
    ///
    /// Synchronous auto-compaction inside the wrapped `LiveIvfIndex` is disabled so foreground
    /// inserts never stall on compaction.
    pub fn new(mut db: MrlDatabase, compact_threshold: usize) -> Self {
        let compact_threshold = compact_threshold.max(1);
        // Disable synchronous auto-compaction inside foreground insert_vectors_batch().
        db.live_mut().config.delta_compact_threshold = usize::MAX;
        let embedder = db.embedder().cloned();
        let inner = Arc::new(RwLock::new(db));
        let state = Arc::new((
            Mutex::new(CompactionState {
                pending: false,
                shutdown: false,
                in_progress: false,
                compactions_completed: 0,
                last_error: None,
            }),
            Condvar::new(),
        ));

        let worker_inner = Arc::clone(&inner);
        let worker_state = Arc::clone(&state);
        let worker = thread::Builder::new()
            .name("mrl-bg-compact".into())
            .spawn(move || {
                let (lock, cvar) = &*worker_state;
                loop {
                    {
                        let mut st = lock.lock();
                        while !st.pending && !st.shutdown {
                            cvar.wait(&mut st);
                        }
                        if st.shutdown && !st.pending {
                            break;
                        }
                        st.pending = false;
                        st.in_progress = true;
                    }

                    // Shadow compaction:
                    // 1. Brief read lock to snapshot delta rows & IVF routing metadata.
                    // 2. Lock-free centroid assignment + PaxBlock64 encoding (readers & writers unblocked).
                    // 3. Brief write lock to reconcile concurrent inserts/deletes, append Stage-2, and swap.
                    let res = {
                        let (needs_bootstrap, snap) = {
                            let db = worker_inner.read();
                            let live = db.live();
                            if live.ivf.nlist == 0 && !live.delta.is_empty() {
                                (true, None)
                            } else {
                                (false, live.snapshot_for_shadow_compaction())
                            }
                        };
                        if needs_bootstrap {
                            let mut db = worker_inner.write();
                            if db.delta_len() > 0 {
                                Some(db.compact())
                            } else {
                                None
                            }
                        } else if let Some(snapshot) = snap {
                            let plan = snapshot.build_plan();
                            let mut db = worker_inner.write();
                            Some(
                                db.live_mut()
                                    .apply_shadow_compaction(plan)
                                    .map_err(DbError::from),
                            )
                        } else {
                            None
                        }
                    };

                    {
                        let mut st = lock.lock();
                        st.in_progress = false;
                        match res {
                            Some(Ok(_)) => {
                                st.compactions_completed += 1;
                                st.last_error = None;
                            }
                            Some(Err(e)) => {
                                st.last_error = Some(e.to_string());
                            }
                            None => {}
                        }
                        cvar.notify_all();
                        if st.shutdown && !st.pending {
                            break;
                        }
                    }
                }
            })
            .expect("spawn mrl-bg-compact worker thread");

        Self {
            inner,
            embedder,
            compact_threshold,
            state,
            worker: Some(worker),
        }
    }

    /// Open an existing index directory and wrap it with background compaction.
    pub fn open(dir: impl AsRef<Path>, compact_threshold: usize) -> Result<Self, DbError> {
        let db = MrlDatabase::open(dir)?;
        Ok(Self::new(db, compact_threshold))
    }

    /// Attach a [`VectorEmbedder`] for [`Self::add_input`] and [`Self::search_input`].
    pub fn with_embedder(mut self, embedder: Arc<dyn VectorEmbedder>) -> Result<Self, DbError> {
        let expected = self.dims();
        if embedder.dims() != expected {
            return Err(DbError::Embedder(format!(
                "embedder '{}' dims ({}) != index dims ({expected})",
                embedder.name(),
                embedder.dims()
            )));
        }
        {
            let mut db = self.inner.write();
            db.embedder = Some(Arc::clone(&embedder));
        }
        self.embedder = Some(embedder);
        Ok(self)
    }

    pub fn dims(&self) -> usize {
        self.inner.read().dims()
    }

    pub fn len(&self) -> usize {
        self.inner.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn delta_len(&self) -> usize {
        self.inner.read().delta_len()
    }

    pub fn has_texts(&self) -> bool {
        self.inner.read().has_texts()
    }

    pub fn compact_threshold(&self) -> usize {
        self.compact_threshold
    }

    pub fn fetch_text(&self, id: u64) -> Result<Option<String>, DbError> {
        self.inner.read().fetch_text(id)
    }

    /// Non-blocking single-vector insert into the WAL-backed delta buffer.
    /// Signals the background compaction worker once `delta_len() >= compact_threshold`.
    pub fn add(
        &self,
        vector: &[f32],
        text: Option<&str>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, DbError> {
        let (id, should_compact) = {
            let mut db = self.inner.write();
            let id = db.add(vector, text, timestamp, source_mask)?;
            let should_compact = db.delta_len() >= self.compact_threshold;
            (id, should_compact)
        };
        if should_compact {
            self.trigger_compact();
        }
        Ok(id)
    }

    /// Non-blocking batch insert into the WAL-backed delta buffer.
    /// Signals the background compaction worker once `delta_len() >= compact_threshold`.
    pub fn add_batch(
        &self,
        vectors: &[f32],
        n: usize,
        texts: Option<&[String]>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<Vec<u64>, DbError> {
        let (ids, should_compact) = {
            let mut db = self.inner.write();
            let ids = db.add_batch(vectors, n, texts, timestamp, source_mask)?;
            let should_compact = db.delta_len() >= self.compact_threshold;
            (ids, should_compact)
        };
        if should_compact {
            self.trigger_compact();
        }
        Ok(ids)
    }

    /// Non-blocking single-vector insert with optional structured metadata.
    pub fn add_with_metadata(
        &self,
        vector: &[f32],
        text: Option<&str>,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&MetadataDoc>,
    ) -> Result<u64, DbError> {
        let (id, should_compact) = {
            let mut db = self.inner.write();
            let id = db.add_with_metadata(vector, text, timestamp, source_mask, metadata)?;
            let should_compact = db.delta_len() >= self.compact_threshold;
            (id, should_compact)
        };
        if should_compact {
            self.trigger_compact();
        }
        Ok(id)
    }

    /// Non-blocking batch insert with optional structured metadata.
    pub fn add_batch_with_metadata(
        &self,
        vectors: &[f32],
        n: usize,
        texts: Option<&[String]>,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&[MetadataDoc]>,
    ) -> Result<Vec<u64>, DbError> {
        let (ids, should_compact) = {
            let mut db = self.inner.write();
            let ids =
                db.add_batch_with_metadata(vectors, n, texts, timestamp, source_mask, metadata)?;
            let should_compact = db.delta_len() >= self.compact_threshold;
            (ids, should_compact)
        };
        if should_compact {
            self.trigger_compact();
        }
        Ok(ids)
    }

    /// Embed a modality input outside the database lock and live-append it.
    pub fn add_input(
        &self,
        input: &EmbedInput<'_>,
        payload: Option<&str>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, DbError> {
        let embedder = self.embedder.as_ref().ok_or_else(|| {
            DbError::Embedder("no VectorEmbedder attached to ConcurrentMrlDatabase".into())
        })?;
        let emb = embedder.embed_doc(input)?;
        self.add(&emb, payload, timestamp, source_mask)
    }

    /// Soft-delete a vector by corpus ID (durable via WAL tombstone).
    pub fn delete(&self, id: u64) -> Result<bool, DbError> {
        self.inner.write().delete(id)
    }

    /// Concurrent read-locked search with a precomputed query embedding.
    pub fn search(&self, query: &[f32], opts: SearchOpts) -> Result<SearchResult, DbError> {
        self.inner.read().search(query, opts)
    }

    /// Embed a modality query outside the database lock and run [`Self::search`].
    pub fn search_input(
        &self,
        input: &EmbedInput<'_>,
        opts: SearchOpts,
    ) -> Result<SearchResult, DbError> {
        let embedder = self.embedder.as_ref().ok_or_else(|| {
            DbError::Embedder("no VectorEmbedder attached to ConcurrentMrlDatabase".into())
        })?;
        let q = embedder.embed_query(input)?;
        self.search(&q, opts)
    }

    /// Concurrent read-locked diagnostic search.
    pub fn explain_search(
        &self,
        query: &[f32],
        opts: SearchOpts,
        ground_truth: Option<&[usize]>,
    ) -> Result<QueryDiagnostics, DbError> {
        self.inner.read().explain_search(query, opts, ground_truth)
    }

    /// Signal the background worker to run a compaction pass asynchronously.
    pub fn trigger_compact(&self) {
        let (lock, cvar) = &*self.state;
        let mut st = lock.lock();
        st.pending = true;
        cvar.notify_one();
    }

    /// Block until any pending or in-flight background compaction pass finishes.
    ///
    /// Returns the total number of completed background compactions, or the last compaction error.
    pub fn wait_for_compaction(&self) -> Result<u64, DbError> {
        let (lock, cvar) = &*self.state;
        let mut st = lock.lock();
        while st.pending || st.in_progress {
            cvar.wait(&mut st);
        }
        if let Some(err) = &st.last_error {
            return Err(DbError::Msg(format!("background compaction failed: {err}")));
        }
        Ok(st.compactions_completed)
    }

    /// Number of background compaction passes completed so far.
    pub fn compactions_completed(&self) -> u64 {
        self.state.0.lock().compactions_completed
    }

    /// Last background compaction error, if any.
    pub fn last_compaction_error(&self) -> Option<String> {
        self.state.0.lock().last_error.clone()
    }
}

impl Drop for ConcurrentMrlDatabase {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.state;
            let mut st = lock.lock();
            st.shutdown = true;
            st.pending = false;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use tempfile::tempdir;

    fn make_unit_vecs(n: usize, dims: usize, seed: u64) -> Vec<f32> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * dims];
        for row in out.chunks_exact_mut(dims) {
            let mut n2 = 0.0f32;
            for v in row.iter_mut() {
                let x = rng.gen::<f32>() * 2.0 - 1.0;
                *v = x;
                n2 += x * x;
            }
            let inv = 1.0 / n2.sqrt().max(1e-12);
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        out
    }

    #[test]
    fn mrl_database_build_open_add_delete_compact_search_roundtrip() {
        let dir = tempdir().unwrap();
        let n = 64;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 42);
        let texts: Vec<String> = (0..n).map(|i| format!("doc payload {i}")).collect();

        let db = MrlDatabase::build_from_slice(dir.path(), &vecs, n, dims, Some(&texts), Some(16))
            .unwrap();
        assert_eq!(db.len(), n);
        assert!(db.has_texts());
        drop(db);

        let mut db = MrlDatabase::open(dir.path()).unwrap();
        assert_eq!(db.len(), n);

        // Search existing doc
        let res = db
            .search(
                &vecs[12 * dims..13 * dims],
                SearchOpts {
                    k: 5,
                    nprobe: 16,
                    shortlist: 64,
                    filter: BlockFilter::default(),
                    metadata_filter: None,
                },
            )
            .unwrap();
        assert_eq!(res.hits[0].id, 12);
        assert_eq!(res.hits[0].text.as_deref(), Some("doc payload 12"));

        // Live add + immediate search + source filter
        let extra = make_unit_vecs(1, dims, 999);
        let new_id = db
            .add(&extra, Some("live code snippet"), 5000, source::CODE)
            .unwrap();
        assert_eq!(new_id, n as u64);
        assert_eq!(db.delta_len(), 1);

        let code_res = db
            .search(
                &extra,
                SearchOpts {
                    k: 5,
                    nprobe: 16,
                    shortlist: 64,
                    filter: BlockFilter {
                        time_lo: Some(4000),
                        time_hi: Some(6000),
                        source_mask: Some(source::CODE),
                    },
                    metadata_filter: None,
                },
            )
            .unwrap();
        assert_eq!(code_res.hits.len(), 1);
        assert_eq!(code_res.hits[0].id, new_id);
        assert_eq!(code_res.hits[0].text.as_deref(), Some("live code snippet"));

        // Delete doc 12, compact, reopen
        assert!(db.delete(12).unwrap());
        let stats = db.compact().unwrap();
        assert_eq!(stats.n_compacted, 1);
        drop(db);

        let db2 = MrlDatabase::open(dir.path()).unwrap();
        assert_eq!(db2.len(), n); // 64 - 1 + 1
        assert_eq!(
            db2.fetch_text(new_id).unwrap().as_deref(),
            Some("live code snippet")
        );
    }

    #[test]
    fn mrl_database_pluggable_vector_embedder_end_to_end() {
        let dir = tempdir().unwrap();
        let dims = 256;
        let embedder = Arc::new(HashingEmbedder::new(dims));
        let docs: Vec<String> = (0..32)
            .map(|i| format!("rust vector database article topic_{i} retrieval"))
            .collect();
        let mut flat = Vec::with_capacity(docs.len() * dims);
        for d in &docs {
            flat.extend_from_slice(&embedder.embed_doc(&EmbedInput::Text(d)).unwrap());
        }

        let mut db = MrlDatabase::build_from_slice(
            dir.path(),
            &flat,
            docs.len(),
            dims,
            Some(&docs),
            Some(16),
        )
        .unwrap()
        .with_embedder(embedder.clone())
        .unwrap();

        let new_id = db
            .add_input(
                &EmbedInput::Text("apple silicon metal flashattention omni nano"),
                Some("apple silicon metal flashattention omni nano"),
                100,
                source::DOC,
            )
            .unwrap();
        assert_eq!(new_id, 32);

        let res = db
            .search_input(
                &EmbedInput::Text("apple silicon metal flashattention omni nano"),
                SearchOpts {
                    k: 3,
                    nprobe: 16,
                    shortlist: 64,
                    filter: BlockFilter::default(),
                    metadata_filter: None,
                },
            )
            .unwrap();
        assert_eq!(res.hits[0].id, 32);
        assert_eq!(
            res.hits[0].text.as_deref(),
            Some("apple silicon metal flashattention omni nano")
        );

        // Wrong-dim embedder must be rejected
        let bad = Arc::new(HashingEmbedder::new(384));
        assert!(db.with_embedder(bad).is_err());
    }

    #[test]
    fn mrl_database_explain_search_reports_stage_ceilings_and_timings() {
        let dir = tempdir().unwrap();
        let n = 128;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 777);

        let db = MrlDatabase::build_from_slice(dir.path(), &vecs, n, dims, None, Some(16)).unwrap();
        let q = &vecs[5 * dims..6 * dims];

        // Compute exact top-10 ground truth by brute-force FP32 dot product.
        let mut exact: Vec<(usize, f32)> = (0..n)
            .map(|i| {
                let sc: f32 = q
                    .iter()
                    .zip(&vecs[i * dims..(i + 1) * dims])
                    .map(|(a, b)| a * b)
                    .sum();
                (i, sc)
            })
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1));
        let gt: Vec<usize> = exact.iter().take(10).map(|&(id, _)| id).collect();

        // Exhaustive nprobe=16 should hit 100% cluster_cov@10 and near-100% recall@10.
        let diag = db
            .explain_search(
                q,
                SearchOpts {
                    k: 10,
                    nprobe: 16,
                    shortlist: 128,
                    filter: BlockFilter::default(),
                    metadata_filter: None,
                },
                Some(&gt),
            )
            .unwrap();
        assert_eq!(diag.probed_clusters.len(), 16);
        assert!(diag.blocks_scanned > 0);
        assert_eq!(diag.vectors_in_probed_clusters, n);
        assert!(diag.total_us > 0.0);
        assert_eq!(diag.final_hits[0].0, 5);
        let c = diag.ceiling.expect("ceiling must be computed");
        assert!((c.cluster_cov_at_k - 1.0).abs() < 1e-9);
        assert!(c.cluster_cov_at_k >= c.shortlist_cov_at_k);
        assert!(c.shortlist_cov_at_k >= c.recall_at_k);
        assert!(c.stage2_retention_at_k > 0.8);
        assert_eq!(c.bottleneck(), "at_ceiling");

        // Tight nprobe=1 should identify ivf_routing when cluster coverage drops.
        let tight = db
            .explain_search(
                q,
                SearchOpts {
                    k: 10,
                    nprobe: 1,
                    shortlist: 128,
                    filter: BlockFilter::default(),
                    metadata_filter: None,
                },
                Some(&gt),
            )
            .unwrap();
        let ct = tight.ceiling.unwrap();
        assert!(ct.cluster_cov_at_k >= ct.shortlist_cov_at_k);
        assert!(ct.shortlist_cov_at_k >= ct.recall_at_k);
    }

    #[test]
    fn concurrent_mrl_database_background_compaction_and_parallel_readers() {
        let dir = tempdir().unwrap();
        let n = 64;
        let dims = 256;
        let vecs = make_unit_vecs(n, dims, 123);
        let texts: Vec<String> = (0..n).map(|i| format!("initial doc {i}")).collect();

        let base =
            MrlDatabase::build_from_slice(dir.path(), &vecs, n, dims, Some(&texts), Some(16))
                .unwrap();
        // Trigger background compaction after 8 delta inserts.
        let cdb = Arc::new(ConcurrentMrlDatabase::new(base, 8));

        // Spawn 4 concurrent reader threads while inserting 12 live docs on the main thread.
        let mut readers = Vec::new();
        for t in 0..4usize {
            let db_r = Arc::clone(&cdb);
            let q = vecs[t * dims..(t + 1) * dims].to_vec();
            readers.push(thread::spawn(move || {
                for _ in 0..20 {
                    let res = db_r
                        .search(
                            &q,
                            SearchOpts {
                                k: 5,
                                nprobe: 16,
                                shortlist: 64,
                                filter: BlockFilter::default(),
                                metadata_filter: None,
                            },
                        )
                        .unwrap();
                    assert_eq!(res.hits[0].id, t as u64);
                }
            }));
        }

        let extras = make_unit_vecs(12, dims, 9999);
        for i in 0..12 {
            let id = cdb
                .add(
                    &extras[i * dims..(i + 1) * dims],
                    Some(&format!("streamed doc {i}")),
                    1000 + i as u32,
                    source::DOC,
                )
                .unwrap();
            assert_eq!(id, (n + i) as u64);
        }

        for r in readers {
            r.join().unwrap();
        }

        // Wait for background compaction triggered at delta_len == 8, then flush remaining 4.
        let done = cdb.wait_for_compaction().unwrap();
        assert!(
            done >= 1,
            "expected at least 1 background compaction, got {done}"
        );
        if cdb.delta_len() > 0 {
            cdb.trigger_compact();
            cdb.wait_for_compaction().unwrap();
        }
        assert_eq!(cdb.delta_len(), 0);
        assert_eq!(cdb.len(), n + 12);

        // Verify all 12 newly compacted docs are searchable and persist across reopen.
        let last_q = &extras[11 * dims..12 * dims];
        let res = cdb
            .search(
                last_q,
                SearchOpts {
                    k: 3,
                    nprobe: 16,
                    shortlist: 64,
                    filter: BlockFilter::default(),
                    metadata_filter: None,
                },
            )
            .unwrap();
        assert_eq!(res.hits[0].id, (n + 11) as u64);
        assert_eq!(res.hits[0].text.as_deref(), Some("streamed doc 11"));

        drop(cdb);
        let reopened = MrlDatabase::open(dir.path()).unwrap();
        assert_eq!(reopened.len(), n + 12);
        assert_eq!(reopened.delta_len(), 0);
        assert_eq!(
            reopened.fetch_text((n + 11) as u64).unwrap().as_deref(),
            Some("streamed doc 11")
        );
    }
}
