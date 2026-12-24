//! End-to-end flat-segment mrl-index engine: ingest → PaxBlock64 → scan → fetch → rerank.
//!
//! `IndexEngine` manages a flat `000001.pax` segment + `PassageStore` + in-memory `RingBuffer`
//! (used by the `mrl-index` CLI and unified Gemma-2 text-rerank workflows). For large-scale
//! vector retrieval with mandatory `OrthogonalRotation` (`rotation.f32`), IVF coarse routing,
//! and Stage-2 quantized refinement, use [`crate::live_ivf::LiveIvfIndex`].

use std::path::{Path, PathBuf};
use std::time::Instant;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::block::{source, VectorId, VECTORS_PER_BLOCK};
use crate::config::{EngineConfig, PrefixCodec};
use crate::eden::EdenFit;
use crate::embed::HashingEmbedder;
use crate::encoder::FusedPackedEncoder;
#[cfg(feature = "embed-gemma")]
use crate::gemma_embed::Gemma2Embedder;
use crate::passage::{PassageManifest, PassageRecord, PassageStore};
use crate::pipeline::QueryPipeline;
use crate::rerank::{
    rerank_with_query_vec, Embedder, PackedTokenBatch, RerankHit, UnifiedEmbedder,
};
use crate::ring::{PendingVector, RingBuffer};
use crate::scan::Shortlist;
use crate::segment::{SegmentReader, SegmentWriter};

const EDEN_PREFIX_FILE: &str = "eden_prefix.json";

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("config: {0}")]
    Config(String),
    #[error(transparent)]
    Passage(#[from] crate::passage::PassageError),
    #[error(transparent)]
    Segment(#[from] crate::segment::SegmentError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct IndexManifest {
    version: String,
    config: EngineConfig,
    next_passage_id: u64,
    blocks_written: u32,
    /// Preserves `PassageStore` codec metadata (`passages_fsst`, `passages_zstd`, `codec`,
    /// `dict_file`, etc.) so `write_manifest` never clobbers an FSST/Zstd passage store.
    #[serde(flatten)]
    passage: Option<PassageManifest>,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryStats {
    /// Query embedding (or plan build when embeddings are precomputed).
    #[serde(alias = "query_embed_ms")]
    pub embed_ms: f64,
    /// PaxBlock64 bitplane scan.
    #[serde(alias = "paxblock64_scan_ms")]
    pub scan_ms: f64,
    /// Passage text I/O from NVMe/mmap.
    #[serde(alias = "passages_io_ms")]
    pub fetch_ms: f64,
    /// JIT CPU text-embedding rerank.
    #[serde(alias = "jit_text_rerank_ms")]
    pub rerank_ms: f64,
    pub total_ms: f64,
    pub blocks_scanned: usize,
    pub shortlist: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryResult {
    pub hits: Vec<RerankHit>,
    pub stats: QueryStats,
}

#[deprecated(
    since = "0.4.0",
    note = "Legacy flat-segment engine without IVF, Q_init, or Stage-2; use `MrlDatabase` / `LiveIvfIndex` instead."
)]
pub struct IndexEngine {
    dir: PathBuf,
    config: EngineConfig,
    passages: PassageStore,
    segment_writer: Mutex<SegmentWriter>,
    segment_reader: SegmentReader,
    ring: Mutex<RingBuffer>,
    /// Maps (block, slot) → passage_id for flushed vectors.
    id_map: Mutex<Vec<u64>>,
    embedder: Box<dyn Embedder>,
    unified_embedder: Option<Box<dyn UnifiedEmbedder>>,
    /// Shared EDEN-prod prefix fit (persisted as `eden_prefix.json`).
    eden_fit: Mutex<Option<EdenFit>>,
}

#[allow(deprecated)]
impl IndexEngine {
    pub fn create(dir: impl AsRef<Path>, config: EngineConfig) -> Result<Self, EngineError> {
        config.validate().map_err(EngineError::Config)?;
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;

        let passages = PassageStore::open(&dir)?;
        let seg_path = dir.join("segments").join("000001.pax");
        let segment_writer = SegmentWriter::create(&seg_path)?;
        let segment_reader = SegmentReader::open_with_prefault(
            &seg_path,
            config.slab_residency,
            config.prefault_pax,
        )?;
        let ring = RingBuffer::new(config.ring_buffer_size);
        let embedder = Box::new(HashingEmbedder::new(config.embed_dims));

        let eden_fit = if matches!(config.prefix_codec, PrefixCodec::EdenProd) {
            Some(EdenFit::default_prefix(config.eden_seed))
        } else {
            None
        };
        let engine = Self {
            dir: dir.clone(),
            config: config.clone(),
            passages,
            segment_writer: Mutex::new(segment_writer),
            segment_reader,
            ring: Mutex::new(ring),
            id_map: Mutex::new(Vec::new()),
            embedder,
            unified_embedder: None,
            eden_fit: Mutex::new(eden_fit),
        };
        engine.write_manifest(0)?;
        engine.write_eden_fit()?;
        Ok(engine)
    }

    /// Attach a fused [`UnifiedEmbedder`] (e.g., [`Gemma2Embedder`]) to this engine.
    ///
    /// When attached, `ingest_batch_unified` and `query_unified` (as well as standard
    /// `query_filtered`) automatically use offline-folded `PaxBlock64` encoding,
    /// `u32` token persistence, ragged `cu_seqlens` token-only shortlist reranking,
    /// and deferred UTF-8 text loading for only the final `top_k` hits.
    pub fn with_unified_embedder(mut self, embedder: Box<dyn UnifiedEmbedder>) -> Self {
        self.unified_embedder = Some(embedder);
        self
    }

    /// Attach a local Apple Silicon [`Gemma2Embedder`] to this engine.
    #[cfg(feature = "embed-gemma")]
    pub fn with_gemma2_embedder(mut self, embedder: Gemma2Embedder) -> Self {
        self.embedder = Box::new(embedder.clone());
        self.unified_embedder = Some(Box::new(embedder));
        self
    }

    pub fn open(dir: impl AsRef<Path>) -> Result<Self, EngineError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest: IndexManifest =
            serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json"))?)?;
        let config = manifest.config;
        config.validate().map_err(EngineError::Config)?;

        let passages = PassageStore::open(&dir)?;
        let seg_path = dir.join("segments").join("000001.pax");
        let segment_writer = SegmentWriter::open_append(&seg_path)?;
        let segment_reader = SegmentReader::open_with_prefault(
            &seg_path,
            config.slab_residency,
            config.prefault_pax,
        )?;
        let ring = RingBuffer::new(config.ring_buffer_size);
        let embedder = Box::new(HashingEmbedder::new(config.embed_dims));

        // Rebuild id_map from live slots: passages are assigned in flush order.
        let mut id_map = Vec::with_capacity(segment_reader.block_count() * VECTORS_PER_BLOCK);
        let mut next_pid = 0u64;
        for i in 0..segment_reader.block_count() {
            let block = segment_reader.block(i).expect("block in range");
            for slot in 0..VECTORS_PER_BLOCK {
                if block.is_tombstoned(slot) {
                    id_map.push(u64::MAX);
                } else {
                    id_map.push(next_pid);
                    next_pid += 1;
                }
            }
        }
        if next_pid > passages.len() {
            return Err(EngineError::Config(format!(
                "segment/passage mismatch: {next_pid} live slots vs {} passages",
                passages.len()
            )));
        }

        let eden_path = dir.join(EDEN_PREFIX_FILE);
        let eden_fit = if matches!(config.prefix_codec, PrefixCodec::EdenProd) {
            Some(if eden_path.exists() {
                EdenFit::load_json(&eden_path)?
            } else {
                EdenFit::default_prefix(config.eden_seed)
            })
        } else {
            None
        };

        Ok(Self {
            dir,
            config,
            passages,
            segment_writer: Mutex::new(segment_writer),
            segment_reader,
            ring: Mutex::new(ring),
            id_map: Mutex::new(id_map),
            embedder,
            unified_embedder: None,
            eden_fit: Mutex::new(eden_fit),
        })
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    fn write_eden_fit(&self) -> Result<(), EngineError> {
        let guard = self.eden_fit.lock();
        if let Some(fit) = guard.as_ref() {
            fit.save_json(self.dir.join(EDEN_PREFIX_FILE))?;
        }
        Ok(())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn passage_count(&self) -> u64 {
        self.passages.len()
    }

    pub fn block_count(&self) -> usize {
        self.segment_reader.block_count()
    }

    fn write_manifest(&self, blocks_written: u32) -> Result<(), EngineError> {
        let manifest_path = self.dir.join("manifest.json");
        // Preserve any existing PassageManifest fields (e.g. FSST/Zstd codec metadata).
        let existing_passage = std::fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str::<PassageManifest>(&s).ok())
            .filter(|pm| {
                pm.passages_fsst
                    || pm.passages_zstd
                    || pm.codec.is_some()
                    || pm.chunk_target.is_some()
            });
        let m = IndexManifest {
            version: "3.5.0".into(),
            config: self.config.clone(),
            next_passage_id: self.passages.len(),
            blocks_written,
            passage: existing_passage,
        };
        std::fs::write(manifest_path, serde_json::to_string_pretty(&m)?)?;
        Ok(())
    }

    /// Ingest a text passage. Instantly searchable via ring; flushes every 64.
    pub fn ingest(
        &mut self,
        text: impl Into<String>,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, EngineError> {
        let text = text.into();
        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };

        let (id, embedding) = if let Some(ref u_embed) = self.unified_embedder {
            let tokens_u32 = u_embed.tokenize_u32(&text);
            let id = self.passages.append_with_tokens_u32(
                PassageRecord {
                    id: 0,
                    text: text.clone(),
                    timestamp,
                    source: src,
                    meta: serde_json::json!({}),
                    tokens: Vec::new(),
                },
                &tokens_u32,
            )?;
            let cu_seqlens = [0u32, tokens_u32.len() as u32];
            let packed = PackedTokenBatch {
                tokens: &tokens_u32,
                cu_seqlens: &cu_seqlens,
            };
            let embedding = u_embed
                .embed_packed(packed)
                .into_iter()
                .next()
                .expect("embed_packed returns one vector per input sequence")
                .to_vec();
            (id, embedding)
        } else {
            let tokens = crate::embed::tokenize_u16(&text);
            let id = self.passages.append_with_tokens(
                PassageRecord {
                    id: 0,
                    text: text.clone(),
                    timestamp,
                    source: src,
                    meta: serde_json::json!({}),
                    tokens: Vec::new(),
                },
                &tokens,
            )?;
            // Borrow the owned `text` for embed — avoid a third `String` clone.
            let embeds = self.embedder.embed(std::slice::from_ref(&text));
            let embedding = embeds
                .into_iter()
                .next()
                .expect("embedder returns one vector per input text");
            (id, embedding)
        };

        let pending = PendingVector::new(id, embedding, timestamp, src, text);

        let maybe_block = {
            let fit = self.eden_fit.get_mut();
            if let Some(f) = fit.as_mut() {
                f.observe_prefix(&pending.embedding);
            }
            let ring = self.ring.get_mut();
            ring.push(pending, fit.as_ref())
        };

        if let Some(block) = maybe_block {
            self.commit_block_inner(block, true)?;
        }
        Ok(id)
    }

    pub fn ingest_batch(&mut self, items: &[(String, u32, u32)]) -> Result<Vec<u64>, EngineError> {
        if self.unified_embedder.is_some() {
            return self.ingest_batch_unified(items);
        }
        let mut ids = Vec::with_capacity(items.len());
        let batch_sz = self.config.jit_batch_size.max(64);
        let mut committed_any = false;

        for chunk in items.chunks(batch_sz) {
            let texts: Vec<String> = chunk.iter().map(|(t, _, _)| t.clone()).collect();
            let embeds = self.embedder.embed(&texts);
            for ((text, ts, src_raw), embedding) in chunk.iter().zip(embeds) {
                let src = if *src_raw == 0 { source::DOC } else { *src_raw };
                let tokens = crate::embed::tokenize_u16(text);
                let id = self.passages.append_with_tokens(
                    PassageRecord {
                        id: 0,
                        text: text.clone(),
                        timestamp: *ts,
                        source: src,
                        meta: serde_json::Value::Null,
                        tokens: Vec::new(),
                    },
                    &tokens,
                )?;
                ids.push(id);

                let pending = PendingVector::new(id, embedding.to_vec(), *ts, src, text.clone());
                let maybe_block = {
                    let fit = self.eden_fit.get_mut();
                    if let Some(f) = fit.as_mut() {
                        f.observe_prefix(&pending.embedding);
                    }
                    let ring = self.ring.get_mut();
                    ring.push(pending, fit.as_ref())
                };
                if let Some(block) = maybe_block {
                    self.commit_block_inner(block, false)?;
                    committed_any = true;
                }
            }
        }

        if committed_any {
            self.passages.flush()?;
            let blocks_written = self.segment_writer.get_mut().block_count();
            self.write_manifest(blocks_written)?;
            self.write_eden_fit()?;
        }
        Ok(ids)
    }

    /// Fused batch ingestion using the attached [`UnifiedEmbedder`]:
    ///
    /// - Persists `u32` SentencePiece token spans (`FLAG_TOKENS_U32`) in `passages.bin`
    /// - When the ring buffer is empty, full 64-passage blocks are encoded directly
    ///   from ragged `cu_seqlens` batches via `ingest_packed_to_paxblocks` (zero
    ///   runtime FWHT, zero intermediate `Vec<f32>` heap allocations).
    pub fn ingest_batch_unified(
        &mut self,
        items: &[(String, u32, u32)],
    ) -> Result<Vec<u64>, EngineError> {
        let mut ids = Vec::with_capacity(items.len());
        let mut committed_any = false;

        // If ring has partial items, flush or top up via standard ring path first
        let ring_is_empty = self.ring.get_mut().pending.is_empty();
        if !ring_is_empty {
            let b = {
                let fit = self.eden_fit.get_mut();
                let ring = self.ring.get_mut();
                ring.flush_partial(fit.as_ref())
            };
            if let Some(block) = b {
                self.commit_block_inner(block, false)?;
                committed_any = true;
            }
        }

        let full_blocks = (items.len() / VECTORS_PER_BLOCK) * VECTORS_PER_BLOCK;
        for block_chunk in items[..full_blocks].as_chunks::<VECTORS_PER_BLOCK>().0 {
            let mut tokens_flat = Vec::with_capacity(VECTORS_PER_BLOCK * 32);
            let mut cu_seqlens = Vec::with_capacity(VECTORS_PER_BLOCK + 1);
            let mut ts64 = [0u32; VECTORS_PER_BLOCK];
            let mut src64 = [0u32; VECTORS_PER_BLOCK];
            cu_seqlens.push(0u32);

            for (slot, (text, ts, src_raw)) in block_chunk.iter().enumerate() {
                let src = if *src_raw == 0 { source::DOC } else { *src_raw };
                ts64[slot] = *ts;
                src64[slot] = src;

                let toks = self
                    .unified_embedder
                    .as_ref()
                    .expect("unified_embedder attached")
                    .tokenize_u32(text);

                let id = self.passages.append_with_tokens_u32(
                    PassageRecord {
                        id: 0,
                        text: text.clone(),
                        timestamp: *ts,
                        source: src,
                        meta: serde_json::Value::Null,
                        tokens: Vec::new(),
                    },
                    &toks,
                )?;
                ids.push(id);
                tokens_flat.extend_from_slice(&toks);
                cu_seqlens.push(tokens_flat.len() as u32);
            }

            let packed_view = PackedTokenBatch {
                tokens: &tokens_flat,
                cu_seqlens: &cu_seqlens,
            };
            let mut out_blocks = vec![crate::block::PaxBlock64::zeroed(); 1];
            // FusedPackedEncoder is implemented for UnifiedEmbedder.
            self.unified_embedder
                .as_ref()
                .expect("unified_embedder attached")
                .encode_packed_blocks(packed_view, &ts64, &src64, &mut out_blocks);

            for block in out_blocks {
                self.commit_block_inner(block, false)?;
                committed_any = true;
            }
        }

        // Tail (< 64 items) goes into the ring buffer for instant 0 ms visibility
        let tail = &items[full_blocks..];
        if !tail.is_empty() {
            let mut tail_tokens_flat = Vec::with_capacity(tail.len() * 32);
            let mut tail_cu_seqlens = Vec::with_capacity(tail.len() + 1);
            tail_cu_seqlens.push(0u32);
            let mut tail_ids = Vec::with_capacity(tail.len());
            for (text, ts, src_raw) in tail {
                let src = if *src_raw == 0 { source::DOC } else { *src_raw };
                let toks = self
                    .unified_embedder
                    .as_ref()
                    .expect("unified_embedder attached")
                    .tokenize_u32(text);
                let id = self.passages.append_with_tokens_u32(
                    PassageRecord {
                        id: 0,
                        text: text.clone(),
                        timestamp: *ts,
                        source: src,
                        meta: serde_json::Value::Null,
                        tokens: Vec::new(),
                    },
                    &toks,
                )?;
                tail_ids.push((id, src));
                ids.push(id);
                tail_tokens_flat.extend_from_slice(&toks);
                tail_cu_seqlens.push(tail_tokens_flat.len() as u32);
            }
            let packed_tail = PackedTokenBatch {
                tokens: &tail_tokens_flat,
                cu_seqlens: &tail_cu_seqlens,
            };
            let embeds = self
                .unified_embedder
                .as_ref()
                .expect("unified_embedder attached")
                .embed_packed(packed_tail);
            for (((text, ts, _), (id, src)), embedding) in tail.iter().zip(tail_ids).zip(embeds) {
                let pending = PendingVector::new(id, embedding.to_vec(), *ts, src, text.clone());
                let maybe_block = {
                    let fit = self.eden_fit.get_mut();
                    if let Some(f) = fit.as_mut() {
                        f.observe_prefix(&pending.embedding);
                    }
                    let ring = self.ring.get_mut();
                    ring.push(pending, fit.as_ref())
                };
                if let Some(block) = maybe_block {
                    self.commit_block_inner(block, false)?;
                    committed_any = true;
                }
            }
        }

        if committed_any {
            self.passages.flush()?;
            let blocks_written = self.segment_writer.get_mut().block_count();
            self.write_manifest(blocks_written)?;
            self.write_eden_fit()?;
        }
        Ok(ids)
    }

    fn commit_block_inner(
        &mut self,
        block: crate::block::PaxBlock64,
        sync_metadata: bool,
    ) -> Result<(), EngineError> {
        let active = block.active_count() as usize;
        // Passage ids for this block are the last `active` passages written.
        let end = self.passages.len();
        let start = end - active as u64;
        {
            let map = self.id_map.get_mut();
            for pid in start..end {
                map.push(pid);
            }
            // Tombstoned slots still occupy layout positions — pad map to 64-aligned.
            while !map.len().is_multiple_of(VECTORS_PER_BLOCK) {
                map.push(u64::MAX);
            }
        }

        let blocks_written = {
            let w = self.segment_writer.get_mut();
            w.append_block(&block)?;
            w.block_count()
        };

        // O(1) live append — do not remap/recopy the whole segment (was O(N²)).
        self.segment_reader.append_live(block);
        if sync_metadata {
            self.passages.flush()?;
            self.write_manifest(blocks_written)?;
            self.write_eden_fit()?;
        }
        Ok(())
    }

    /// Flush any partial ring contents into a tombstone-padded block.
    pub fn flush(&mut self) -> Result<(), EngineError> {
        let block = {
            let fit = self.eden_fit.get_mut();
            let ring = self.ring.get_mut();
            ring.flush_partial(fit.as_ref())
        };
        if let Some(block) = block {
            self.commit_block_inner(block, true)?;
        } else {
            self.passages.flush()?;
            let blocks_written = self.segment_writer.get_mut().block_count();
            self.write_manifest(blocks_written)?;
            self.write_eden_fit()?;
        }
        Ok(())
    }

    pub fn query(&self, query_text: &str) -> Result<QueryResult, EngineError> {
        self.query_filtered(query_text, None, None)
    }

    pub fn query_filtered(
        &self,
        query_text: &str,
        time_lo: Option<u32>,
        time_hi: Option<u32>,
    ) -> Result<QueryResult, EngineError> {
        if self.unified_embedder.is_some() {
            return self.query_unified(query_text, time_lo, time_hi);
        }
        let t0 = Instant::now();

        let q_embed = self.embedder.embed(&[query_text.to_string()]);
        let query = &q_embed[0];
        let embed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_scan = Instant::now();
        let plan = {
            let eden_guard = self.eden_fit.lock();
            let pipe = match eden_guard.as_ref() {
                Some(fit) if self.config.prefix_codec == PrefixCodec::EdenProd => {
                    QueryPipeline::with_eden(&self.config, fit)
                }
                _ => QueryPipeline::new(&self.config),
            };
            pipe.build_plan(query)
        };
        let mut shortlist = Shortlist::new(self.config.shortlist_cand);
        let n_blocks = QueryPipeline::new(&self.config).scan_segments_into(
            &plan,
            &self.segment_reader,
            &mut shortlist,
            time_lo,
            time_hi,
        );

        // Merge exact ring hits (0 ms index latency path), honoring temporal filters.
        {
            let ring = self.ring.lock();
            let (r_lo, r_hi) = if self.config.temporal_filter_enable {
                (time_lo, time_hi)
            } else {
                (None, None)
            };
            for (local_i, score, pending) in
                ring.search_exact_filtered(query, self.config.shortlist_cand, r_lo, r_hi, None)
            {
                // Encode ring hits with high block id sentinel via passage id path later.
                shortlist.push(crate::scan::ScoredHit {
                    id: VectorId::new(u32::MAX, local_i as u16),
                    score,
                    // Exact ring IP — residual Stage-2 not applied to these hits.
                    prefix_ip: score,
                });
                let _ = pending; // used via ring index
            }
        }

        let scanned = shortlist.into_sorted();
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

        let t_fetch = Instant::now();
        let id_map = self.id_map.lock();
        let ring = self.ring.lock();

        let mut candidates: Vec<(u64, String, f32)> = Vec::with_capacity(scanned.len());
        let mut disk_pids: Vec<u64> = Vec::with_capacity(scanned.len());
        let mut disk_scores: Vec<f32> = Vec::with_capacity(scanned.len());

        for hit in &scanned {
            if hit.id.block == u32::MAX {
                if let Some(p) = ring.pending.get(hit.id.slot as usize) {
                    candidates.push((p.passage_id, p.text.clone(), hit.score));
                }
                continue;
            }
            let ord = hit.id.block as usize * VECTORS_PER_BLOCK + hit.id.slot as usize;
            let Some(&pid) = id_map.get(ord) else {
                continue;
            };
            if pid == u64::MAX {
                continue;
            }
            disk_pids.push(pid);
            disk_scores.push(hit.score);
        }
        drop(ring);
        drop(id_map);

        if !disk_pids.is_empty() {
            let fetched = self.passages.fetch_many(&disk_pids)?;
            for ((pid, text), score) in fetched.into_iter().zip(disk_scores) {
                candidates.push((pid, text, score));
            }
        }
        let fetch_ms = t_fetch.elapsed().as_secs_f64() * 1000.0;

        let t_rr = Instant::now();
        let hits = rerank_with_query_vec(
            self.embedder.as_ref(),
            query,
            &candidates,
            self.config.final_top_k,
        );
        let rerank_ms = t_rr.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(QueryResult {
            hits,
            stats: QueryStats {
                embed_ms,
                scan_ms,
                fetch_ms,
                rerank_ms,
                total_ms,
                blocks_scanned: n_blocks,
                shortlist: candidates.len(),
            },
        })
    }

    /// Unified zero-copy token shortlist query path:
    ///
    /// 1. `begin_query(query_text)` produces a [`crate::rerank::QuerySession`] (using
    ///    the pinned `PrefixKVCache` for `task: search result | query: `).
    /// 2. Scans `PaxBlock64` segments using `&session.query_f32`.
    /// 3. Fetches **only** compact `u32` token spans (`fetch_tokens_packed`) for the
    ///    shortlist candidates (`K <= 1024`), sorted by disk offset (`offset_tokens`).
    /// 4. Runs 2-stage cascaded shortlist reranking (`score_shortlist_packed`) over the
    ///    ragged `cu_seqlens` batch with zero pad tokens and zero raw UTF-8 text reads.
    /// 5. Reads raw UTF-8 text from `passages.bin` **only** for the final `top_k` winners!
    pub fn query_unified(
        &self,
        query_text: &str,
        time_lo: Option<u32>,
        time_hi: Option<u32>,
    ) -> Result<QueryResult, EngineError> {
        let u_embed = self
            .unified_embedder
            .as_ref()
            .ok_or_else(|| EngineError::Config("no UnifiedEmbedder attached".into()))?;
        let t0 = Instant::now();

        let session = u_embed.begin_query(query_text);
        let query = &session.query_f32;
        let embed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_scan = Instant::now();
        let plan = {
            let eden_guard = self.eden_fit.lock();
            let pipe = match eden_guard.as_ref() {
                Some(fit) if self.config.prefix_codec == PrefixCodec::EdenProd => {
                    QueryPipeline::with_eden(&self.config, fit)
                }
                _ => QueryPipeline::new(&self.config),
            };
            pipe.build_plan(query)
        };
        let mut shortlist = Shortlist::new(self.config.shortlist_cand);
        let n_blocks = QueryPipeline::new(&self.config).scan_segments_into(
            &plan,
            &self.segment_reader,
            &mut shortlist,
            time_lo,
            time_hi,
        );

        // Merge exact ring hits (0 ms index latency path), honoring temporal filters.
        {
            let ring = self.ring.lock();
            let (r_lo, r_hi) = if self.config.temporal_filter_enable {
                (time_lo, time_hi)
            } else {
                (None, None)
            };
            for (local_i, score, _pending) in
                ring.search_exact_filtered(query, self.config.shortlist_cand, r_lo, r_hi, None)
            {
                shortlist.push(crate::scan::ScoredHit {
                    id: VectorId::new(u32::MAX, local_i as u16),
                    score,
                    prefix_ip: score,
                });
            }
        }

        let scanned = shortlist.into_sorted();
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

        let t_fetch = Instant::now();
        let id_map = self.id_map.lock();
        let ring = self.ring.lock();

        // Ring hits already have exact embeddings in memory
        let mut scored_all: Vec<(u64, f32, f32, Option<String>)> =
            Vec::with_capacity(scanned.len());
        // Parallel arrays keep disk shortlist order (fetch_tokens_packed may reorder
        // by LBA; we rebuild priors via a compact pid→score map only when needed).
        let mut disk_pids: Vec<u64> = Vec::with_capacity(scanned.len());
        let mut disk_scores: Vec<f32> = Vec::with_capacity(scanned.len());

        for hit in &scanned {
            if hit.id.block == u32::MAX {
                if let Some(p) = ring.pending.get(hit.id.slot as usize) {
                    let exact = crate::embed::dot(query, &p.embedding);
                    scored_all.push((p.passage_id, exact, hit.score, Some(p.text.clone())));
                }
                continue;
            }
            let ord = hit.id.block as usize * VECTORS_PER_BLOCK + hit.id.slot as usize;
            let Some(&pid) = id_map.get(ord) else {
                continue;
            };
            if pid == u64::MAX {
                continue;
            }
            disk_pids.push(pid);
            disk_scores.push(hit.score);
        }
        drop(ring);
        drop(id_map);

        // Fetch ONLY compact u32 token spans for disk shortlist candidates (LBA-sorted)
        let packed_tokens = if !disk_pids.is_empty() {
            Some(self.passages.fetch_tokens_packed(&disk_pids)?)
        } else {
            None
        };
        let fetch_ms = t_fetch.elapsed().as_secs_f64() * 1000.0;

        let t_rr = Instant::now();
        let shortlist_len = scored_all.len()
            + packed_tokens
                .as_ref()
                .map(|p| p.num_sequences())
                .unwrap_or(0);
        if let Some(ref packed) = packed_tokens {
            // `fetch_tokens_packed` may reorder by disk offset; rebuild priors by pid.
            let prior_by_pid: std::collections::HashMap<u64, f32> = disk_pids
                .iter()
                .copied()
                .zip(disk_scores.iter().copied())
                .collect();
            let prior_scores: Vec<f32> = packed
                .ids
                .iter()
                .map(|pid| prior_by_pid.get(pid).copied().unwrap_or(0.0))
                .collect();
            let exact_scores = u_embed.score_shortlist_packed(
                &session,
                packed.as_view(),
                &prior_scores,
                self.config.final_top_k,
            );
            for (cand_idx, exact) in exact_scores {
                let pid = packed.ids[cand_idx];
                let scan_score = prior_scores[cand_idx];
                scored_all.push((pid, exact, scan_score, None));
            }
        }

        scored_all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored_all.truncate(self.config.final_top_k);

        // Fetch raw UTF-8 strings ONLY for the final top_k winners that came from disk!
        let top_k_disk_pids: Vec<u64> = scored_all
            .iter()
            .filter_map(|(pid, _, _, txt)| if txt.is_none() { Some(*pid) } else { None })
            .collect();
        let mut text_map: std::collections::HashMap<u64, String> =
            std::collections::HashMap::with_capacity(top_k_disk_pids.len());
        if !top_k_disk_pids.is_empty() {
            for (pid, text) in self.passages.fetch_many(&top_k_disk_pids)? {
                text_map.insert(pid, text);
            }
        }

        let hits: Vec<RerankHit> = scored_all
            .into_iter()
            .map(|(pid, exact_score, scan_score, maybe_text)| {
                let text = maybe_text
                    .or_else(|| text_map.remove(&pid))
                    .unwrap_or_default();
                RerankHit {
                    passage_id: pid,
                    text,
                    scan_score,
                    exact_score,
                }
            })
            .collect();

        let rerank_ms = t_rr.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(QueryResult {
            hits,
            stats: QueryStats {
                embed_ms,
                scan_ms,
                fetch_ms,
                rerank_ms,
                total_ms,
                blocks_scanned: n_blocks,
                shortlist: shortlist_len,
            },
        })
    }
}
