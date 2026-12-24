//! Live IVF index with append-only [`crate::delta::DeltaBuffer`].
//!
//! Scans main IVF clusters and the flat delta Pax ring into one [`Shortlist`],
//! with optional Stage-2 rerank. `compact_delta` assigns buffered vectors via
//! [`crate::ivf::assign_centroids_auto_batch`] and appends them into cluster slabs.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::block::{source, PaxBlock64, VECTORS_PER_BLOCK};
use crate::config::EngineConfig;
use crate::delta::{DeltaBuffer, DeltaError};
use crate::eden::EdenFit;
use crate::ivf::{assign_centroids_auto_batch, BlockSlab, IvfIndex, ASSIGN_BATCH};
use crate::metadata::{
    block_mask_u64, count_matching_blocks, iter_block_masks, FilterExpr, MetadataDoc, MetadataIndex,
};
use crate::pipeline::QueryPipeline;
use crate::quantize::encode_block_with_fit;
use crate::rotation::OrthogonalRotation;
use crate::scan::{BlockFilter, ScoredHit, Shortlist};
use crate::stage2::{Stage2Bits, Stage2Store};

/// Reusable per-thread scratch buffers for [`LiveIvfIndex`] queries.
///
/// Acquired via [`QueryScratchGuard`] which takes ownership out of the `RefCell`
/// and restores it on drop, making it both panic-safe and re-entrancy-safe.
#[derive(Default)]
struct QueryScratch {
    q_rot: Vec<f32>,
    candidates: Vec<(usize, f32, f32)>,
    in_range: Vec<(usize, f32)>,
    pending_new: Vec<(usize, f32)>,
    seen_clusters: Vec<bool>,
}

thread_local! {
    static LIVE_QUERY_SCRATCH: RefCell<Option<QueryScratch>> = const { RefCell::new(None) };
}

struct QueryScratchGuard {
    scratch: Option<QueryScratch>,
}

impl QueryScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let scratch = LIVE_QUERY_SCRATCH
            .try_with(|cell| cell.borrow_mut().take())
            .ok()
            .flatten()
            .unwrap_or_default();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut QueryScratch {
        self.scratch.as_mut().unwrap()
    }
}

impl Drop for QueryScratchGuard {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take() {
            let _ = LIVE_QUERY_SCRATCH.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    if slot.is_none() {
                        *slot = Some(scratch);
                    }
                }
            });
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LiveIvfError {
    #[error(transparent)]
    Delta(#[from] DeltaError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("live ivf: {0}")]
    Msg(String),
}

/// IVF main slab + WAL delta + optional Stage-2.
pub struct LiveIvfIndex {
    pub dir: PathBuf,
    pub config: EngineConfig,
    pub dims: usize,
    pub blocks: BlockSlab,
    pub ivf: IvfIndex,
    pub stage2: Option<Stage2Store>,
    pub delta: DeltaBuffer,
    pub eden: EdenFit,
    /// Mandatory orthogonal SVD rotation applied at insert and query time.
    pub rotation: OrthogonalRotation,
    /// Next corpus-row id for inserts.
    pub next_id: u64,
    /// Lazily populated `O(1)` reverse map (`corpus_id -> packed_slot` in `ivf.row_perm`).
    ///
    /// Remains `None` on `open()` and pure-search workloads (`0 B` read-only Query RAM),
    /// populated on first main-slab `tombstone()`, and invalidated whenever `row_perm`
    /// is repacked or rebuilt.
    id_to_packed: Option<HashMap<u32, usize>>,
    /// Optional compacted IVF metadata index keyed by physical slot (`block_idx * 64 + slot`).
    /// `None` when `metadata.bin` is absent (`0 B` extra Query RAM).
    pub ivf_meta: Option<MetadataIndex>,
    /// Optional live delta metadata index keyed by logical `row_id`.
    /// `None` when `delta/delta_metadata.bin` is absent.
    pub delta_meta: Option<MetadataIndex>,
}

impl LiveIvfIndex {
    /// Load IVF (`blocks.bin` via `MAP_PRIVATE` mmap + binary `ivf.bin` with `ivf.json` fallback),
    /// mandatory `rotation.f32`, optional `stage2.bin`, and delta under `dir`.
    pub fn open(
        dir: impl AsRef<Path>,
        config: EngineConfig,
        eden: EdenFit,
    ) -> Result<Self, LiveIvfError> {
        Self::open_verified(dir, config, eden, false)
    }

    /// Like [`Self::open`], optionally verifying every `PaxBlock64` CRC32 checksum in `blocks.bin`
    /// when `verify_crcs` is `true` (recommended for downloaded/untrusted indexes).
    pub fn open_verified(
        dir: impl AsRef<Path>,
        mut config: EngineConfig,
        eden: EdenFit,
        verify_crcs: bool,
    ) -> Result<Self, LiveIvfError> {
        let dir = dir.as_ref().to_path_buf();
        let (mut blocks, mut ivf) = if dir.join("ivf.bin").exists() || dir.join("ivf.json").exists()
        {
            crate::ivf::load_ivf_index_mmap_verified(&dir, config.slab_residency, verify_crcs)?
        } else {
            (
                BlockSlab::empty(),
                IvfIndex::empty(config.embed_dims.max(crate::ivf::MRL_CENTROID_DIMS)),
            )
        };
        ivf.try_ensure_mrl_prefix()?;
        let dims = if ivf.cluster_dims > 0 {
            config.embed_dims = ivf.cluster_dims;
            ivf.cluster_dims
        } else {
            config.embed_dims
        };
        if dims == 0 || dims > crate::ivf::MAX_EMBED_DIMS {
            return Err(LiveIvfError::Msg(format!(
                "index dims {dims} out of allowed bounds [1, {}]",
                crate::ivf::MAX_EMBED_DIMS
            )));
        }
        let stage2 = if config.stage2_rerank {
            let p = dir.join("stage2.bin");
            if p.exists() {
                let s2 = Stage2Store::open_with_mode(
                    p,
                    config.stage2_io_mode,
                    config.stage2_auto_mmap_bytes,
                )?;
                if s2.meta().dims > dims || s2.meta().stage2_dims > dims {
                    return Err(LiveIvfError::Msg(format!(
                        "stage2 dims ({}/{}) exceed index dims ({dims})",
                        s2.meta().dims,
                        s2.meta().stage2_dims
                    )));
                }
                Some(s2)
            } else {
                None
            }
        } else {
            None
        };
        let mut delta = DeltaBuffer::open_or_create(dir.join("delta"), dims, Some(eden.clone()))?;
        delta.set_wal_sync_all(config.wal_sync_all);
        let mut ivf_meta = {
            let mp = dir.join("metadata.bin");
            if mp.is_file() {
                Some(MetadataIndex::load(&mp)?)
            } else {
                None
            }
        };
        let delta_meta = {
            let dmp = dir.join("delta").join("delta_metadata.bin");
            if dmp.is_file() {
                Some(MetadataIndex::load(&dmp)?)
            } else {
                None
            }
        };
        // Replay durable main-slab tombstones persisted in delta WAL.
        if !delta.external_tombstones().is_empty() && !ivf.row_perm.is_empty() {
            let ext: HashSet<u64> = delta.external_tombstones().iter().copied().collect();
            for (packed, rid) in ivf.row_perm.iter_mut().enumerate() {
                if *rid != u32::MAX && ext.contains(&(*rid as u64)) {
                    *rid = u32::MAX;
                    let bi = packed / VECTORS_PER_BLOCK;
                    let slot = packed % VECTORS_PER_BLOCK;
                    if let Some(b) = blocks.get_mut(bi) {
                        b.set_tombstone(slot);
                    }
                    if let Some(im) = ivf_meta.as_mut() {
                        im.remove_id(packed as u32);
                    }
                }
            }
        }
        // Deduplicate any replayed delta rows already committed to the main IVF slab
        // (crash recovery window between `save_main()` and `delta.clear_atomic()`).
        if !delta.is_empty() && !ivf.row_perm.is_empty() {
            let main_live_ids: HashSet<u64> = ivf
                .row_perm
                .iter()
                .copied()
                .filter(|&r| r != u32::MAX)
                .map(|r| r as u64)
                .collect();
            delta.remove_already_compacted(&main_live_ids)?;
        }
        let rotation = match OrthogonalRotation::load_dir(&dir)? {
            Some(rot) => {
                if rot.rows() != dims || rot.cols() != dims {
                    return Err(LiveIvfError::Msg(format!(
                        "rotation shape {}x{} != index dims {dims}x{dims}",
                        rot.rows(),
                        rot.cols()
                    )));
                }
                rot
            }
            None => {
                #[cfg(feature = "ablation")]
                {
                    OrthogonalRotation::identity(dims)
                }
                #[cfg(not(feature = "ablation"))]
                {
                    return Err(LiveIvfError::Msg(format!(
                        "rotation.f32 missing in {}; mandatory orthogonal SVD rotation is required (fit via OrthogonalRotation::fit_svd_from_sample or pass a pre-computed rotation.f32)",
                        dir.display()
                    )));
                }
            }
        };
        let next_id = ivf
            .next_id
            .max(
                ivf.row_perm
                    .iter()
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .map(|r| r as u64 + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(
                delta
                    .live_rows()
                    .0
                    .iter()
                    .map(|&x| x + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(
                delta
                    .external_tombstones()
                    .iter()
                    .map(|&x| x + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(stage2.as_ref().map(|s| s.meta().n as u64).unwrap_or(0));
        ivf.next_id = next_id;
        Ok(Self {
            dir,
            config,
            dims,
            blocks,
            ivf,
            stage2,
            delta,
            eden,
            rotation,
            next_id,
            id_to_packed: None,
            ivf_meta,
            delta_meta,
        })
    }

    /// Create a zero-centroid bootstrap index (all inserts → flat delta) with a mandatory
    /// [`OrthogonalRotation`] persisted as `rotation.f32` + `rotation.json`.
    pub fn create_bootstrap(
        dir: impl AsRef<Path>,
        config: EngineConfig,
        eden: EdenFit,
        rotation: OrthogonalRotation,
    ) -> Result<Self, LiveIvfError> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let dims = config.embed_dims;
        if rotation.rows() != dims {
            return Err(LiveIvfError::Msg(format!(
                "rotation rows {} != index dims {}",
                rotation.rows(),
                dims
            )));
        }
        rotation.save_dir(&dir)?;
        let mut delta = DeltaBuffer::create(dir.join("delta"), dims, Some(eden.clone()))?;
        delta.set_wal_sync_all(config.wal_sync_all);
        let ivf = IvfIndex::empty(dims);
        crate::ivf::save_ivf_index(&dir, &[], &ivf)?;
        Ok(Self {
            dir,
            config,
            dims,
            blocks: BlockSlab::empty(),
            ivf,
            stage2: None,
            delta,
            eden,
            rotation,
            next_id: 0,
            id_to_packed: None,
            ivf_meta: None,
            delta_meta: None,
        })
    }

    /// Replace and persist an [`OrthogonalRotation`] (`rotation.f32`) in this index directory.
    pub fn with_rotation(mut self, rot: OrthogonalRotation) -> Result<Self, LiveIvfError> {
        if rot.rows() != self.dims {
            return Err(LiveIvfError::Msg(format!(
                "rotation rows {} != index dims {}",
                rot.rows(),
                self.dims
            )));
        }
        rot.save_dir(&self.dir)?;
        self.rotation = rot;
        Ok(self)
    }

    pub fn delta_len(&self) -> usize {
        self.delta.len()
    }

    /// Synchronize buffered delta WAL frames to stable storage.
    pub fn sync_delta(&self) -> Result<(), LiveIvfError> {
        self.delta.sync_wal()?;
        Ok(())
    }

    pub fn live_count(&self) -> usize {
        let main = self.ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count();
        main + self.delta.len()
    }

    /// Insert a precomputed embedding (TTFQ path — excludes text embedding time).
    ///
    /// Durably appends to the WAL-backed delta buffer (immediately queryable with exact
    /// fp32 scoring for fresh rows). Stage-2 file appends are batched at `compact_delta`
    /// to avoid per-vector `sync_all` + mmap reopen overhead.
    pub fn insert_vector(
        &mut self,
        emb: &[f32],
        timestamp: u32,
        source_mask: u32,
    ) -> Result<u64, LiveIvfError> {
        self.insert_vector_with_metadata(emb, timestamp, source_mask, None)
    }

    /// Insert a single embedding with optional structured metadata.
    pub fn insert_vector_with_metadata(
        &mut self,
        emb: &[f32],
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&MetadataDoc>,
    ) -> Result<u64, LiveIvfError> {
        let expected_in_dims = self.rotation.cols();
        if emb.len() != expected_in_dims {
            return Err(LiveIvfError::Msg(format!(
                "emb len {} != {}",
                emb.len(),
                expected_in_dims
            )));
        }
        let emb_rot = self.rotation.rotate_query(emb);
        let id = self.insert_rotated_single(&emb_rot, timestamp, source_mask, metadata)?;
        if metadata.is_some_and(|m| !m.is_empty()) {
            self.save_delta_metadata()?;
        }
        Ok(id)
    }

    /// Insert a batch of precomputed (unrotated) embeddings using batched rotation.
    pub fn insert_vectors_batch(
        &mut self,
        embs: &[f32],
        n: usize,
        timestamp: u32,
        source_mask: u32,
    ) -> Result<Vec<u64>, LiveIvfError> {
        self.insert_vectors_batch_with_metadata(embs, n, timestamp, source_mask, None)
    }

    /// Insert a batch of precomputed (unrotated) embeddings with optional per-doc metadata.
    pub fn insert_vectors_batch_with_metadata(
        &mut self,
        embs: &[f32],
        n: usize,
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&[MetadataDoc]>,
    ) -> Result<Vec<u64>, LiveIvfError> {
        let in_dims = self.rotation.cols();
        if embs.len() != n * in_dims {
            return Err(LiveIvfError::Msg(format!(
                "batch len {} != {} * {}",
                embs.len(),
                n,
                in_dims
            )));
        }
        if let Some(ms) = metadata {
            if ms.len() != n {
                return Err(LiveIvfError::Msg(format!(
                    "metadata len {} != batch n {}",
                    ms.len(),
                    n
                )));
            }
        }
        let rotated = self.rotation.rotate_batch(embs, n);
        let d = self.dims;
        let mut ids = Vec::with_capacity(n);
        let mut any_meta = false;
        for i in 0..n {
            let doc_opt = metadata.map(|ms| &ms[i]);
            if doc_opt.is_some_and(|m| !m.is_empty()) {
                any_meta = true;
            }
            let id = self.insert_rotated_single(
                &rotated[i * d..(i + 1) * d],
                timestamp,
                source_mask,
                doc_opt,
            )?;
            ids.push(id);
        }
        if any_meta {
            self.save_delta_metadata()?;
        }
        Ok(ids)
    }

    fn save_delta_metadata(&mut self) -> Result<(), LiveIvfError> {
        let path = self.dir.join("delta").join("delta_metadata.bin");
        if let Some(dm) = self.delta_meta.as_mut() {
            if dm.is_empty() {
                let _ = std::fs::remove_file(&path);
            } else {
                dm.save(&path)?;
            }
        } else if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        Ok(())
    }

    fn insert_rotated_single(
        &mut self,
        emb_rot: &[f32],
        timestamp: u32,
        source_mask: u32,
        metadata: Option<&MetadataDoc>,
    ) -> Result<u64, LiveIvfError> {
        let id = self.next_id;
        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };
        self.delta.append(id, emb_rot, timestamp, src)?;
        if let Some(doc) = metadata {
            if !doc.is_empty() {
                self.delta_meta
                    .get_or_insert_with(MetadataIndex::new)
                    .insert_doc(id as u32, doc);
            }
        }
        self.next_id += 1;
        if self.ivf.nlist == 0 {
            if self.live_count() >= self.config.ivf_auto_promote_threshold {
                let nlist = self
                    .config
                    .ivf_nlist
                    .filter(|&n| n >= 16)
                    .unwrap_or_else(|| {
                        ((self.live_count() as f64).sqrt() as usize).clamp(16, 4096)
                    });
                self.build_ivf(nlist, 1)?;
            }
        } else if self.delta.len() >= self.config.delta_compact_threshold {
            self.compact_delta()?;
        }
        Ok(id)
    }

    /// Returns `true` if the lazy `O(1)` reverse ID map (`corpus_id -> packed_slot`)
    /// has been initialized. Always `false` on read-only / pure-search workloads.
    pub fn has_reverse_id_map(&self) -> bool {
        self.id_to_packed.is_some()
    }

    fn ensure_reverse_id_map(&mut self) -> &mut HashMap<u32, usize> {
        let row_perm = &self.ivf.row_perm;
        self.id_to_packed.get_or_insert_with(|| {
            let mut map = HashMap::with_capacity(row_perm.len());
            for (packed, &rid) in row_perm.iter().enumerate() {
                if rid != u32::MAX {
                    map.insert(rid, packed);
                }
            }
            map
        })
    }

    pub fn tombstone(&mut self, id: u64) -> Result<bool, LiveIvfError> {
        if self.delta.tombstone(id)? {
            if let Some(dm) = self.delta_meta.as_mut() {
                dm.remove_id(id as u32);
                self.save_delta_metadata()?;
            }
            return Ok(true);
        }
        let Ok(id_u32) = u32::try_from(id) else {
            return Ok(false);
        };
        let Some(packed) = self.ensure_reverse_id_map().remove(&id_u32) else {
            return Ok(false);
        };
        if let Some(rid) = self.ivf.row_perm.get_mut(packed) {
            if *rid == id_u32 {
                *rid = u32::MAX;
                let bi = packed / VECTORS_PER_BLOCK;
                let slot = packed % VECTORS_PER_BLOCK;
                if let Some(b) = self.blocks.get_mut(bi) {
                    b.set_tombstone(slot);
                }
                if let Some(im) = self.ivf_meta.as_mut() {
                    im.remove_id(packed as u32);
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Scan IVF + delta; optional Stage-2; return corpus ids + timers.
    pub fn query_vector(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
    ) -> Result<QueryVectorResult, LiveIvfError> {
        let res =
            self.query_vector_scored(query, nprobe, shortlist_cand, self.config.stage2_top_k)?;
        Ok(QueryVectorResult {
            ids: res.hits.into_iter().map(|(id, _)| id).collect(),
            scan_ms: res.scan_ms,
            stage2_ms: res.stage2_ms,
            centroid_ms: res.centroid_ms,
        })
    }

    /// Scan IVF + delta; optional Stage-2; return `(corpus_id, score)` pairs + timers.
    ///
    /// Wires `prefix_ip` into `rerank_top_k_with_prefix` (supporting `Residual4Bit`/`Residual2Bit`)
    /// and scores fresh un-compacted delta rows (`id >= stage2.meta().n`) via exact fp32 dot
    /// product against the rotated query.
    pub fn query_vector_scored(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
    ) -> Result<ScoredQueryResult, LiveIvfError> {
        self.query_vector_scored_filtered(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            BlockFilter::default(),
        )
    }

    /// Scan IVF + delta with optional temporal (`time_lo`/`time_hi`) and `source_mask` filtering;
    /// optional Stage-2; return `(corpus_id, score)` pairs + timers.
    pub fn query_vector_scored_filtered(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
    ) -> Result<ScoredQueryResult, LiveIvfError> {
        let out = self.run_query_internal(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            false,
            None,
            false,
        )?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    /// Scan IVF + delta with optional [`BlockFilter`] and exact Roaring-bitmap [`FilterExpr`]
    /// using 3-regime selectivity-adaptive routing:
    /// - **Regime A (Ultra-Low Selectivity):** `phys_matches.len() <= shortlist_cand` — skips
    ///   Stage-1 completely and scores matching physical slots directly in Stage-2 `Int8`.
    /// - **Regime B (Low Selectivity):** `matching_blocks <= nprobe_blocks` — skips IVF centroid
    ///   pruning and iterates `iter_block_masks(&phys_matches)` with `scan_block_masked`.
    /// - **Regime C (Medium/High Selectivity):** normal IVF `nprobe` routing + `block_mask_u64`
    ///   skip-or-scan with `scan_block_masked`.
    ///
    /// When `metadata_filter` is `None`, delegates directly to [`Self::query_vector_scored_filtered`]
    /// with zero overhead.
    pub fn query_vector_scored_with_metadata(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        metadata_filter: Option<&FilterExpr>,
    ) -> Result<ScoredQueryResult, LiveIvfError> {
        let Some(expr) = metadata_filter else {
            return self.query_vector_scored_filtered(
                query,
                nprobe,
                shortlist_cand,
                stage2_top_k,
                filter,
            );
        };

        let q_rot = self.rotation.rotate_query(query);
        let q: &[f32] = &q_rot;
        let eff_k = stage2_top_k.max(1);
        let s2_dims = self
            .stage2
            .as_ref()
            .map(|s| s.meta().dims)
            .unwrap_or(self.dims)
            .min(q.len());

        let t_scan = Instant::now();
        let mut centroid_ms = 0.0;
        let mut stage2_ms = 0.0;
        let mut hits: Vec<(usize, f32)> = Vec::new();

        // --- 1. Compacted IVF tier (zero logical->physical projection at query time) ---
        if !self.blocks.is_empty() && !self.ivf.row_perm.is_empty() {
            let universe_len = self.ivf.row_perm.len() as u32;
            let phys_matches = match self.ivf_meta.as_ref() {
                Some(im) => im.evaluate(expr, universe_len),
                None => MetadataIndex::new().evaluate(expr, universe_len),
            };
            let n_phys = phys_matches.len();

            if n_phys > 0 {
                let mut cfg = self.config.clone();
                cfg.shortlist_cand = shortlist_cand;
                if filter.time_lo.is_some() || filter.time_hi.is_some() {
                    cfg.temporal_filter_enable = true;
                }

                if let (true, Some(s2)) = (
                    n_phys <= shortlist_cand as u64 && self.config.stage2_rerank,
                    self.stage2.as_ref(),
                ) {
                    // Regime A — Ultra-Low Selectivity: skip Stage-1, score matching slots directly in Stage-2.
                    let n_s2 = s2.meta().n;
                    let mut in_range: Vec<(usize, f32)> = Vec::with_capacity(n_phys as usize);
                    for phys_slot in phys_matches.iter() {
                        let p = phys_slot as usize;
                        let bi = p / VECTORS_PER_BLOCK;
                        let slot = p % VECTORS_PER_BLOCK;
                        let Some(blk) = self.blocks.get(bi) else {
                            continue;
                        };
                        if (blk.header.tombstone_mask & (1u64 << slot)) != 0 {
                            continue;
                        }
                        if cfg.temporal_filter_enable {
                            if let Some(lo) = filter.time_lo {
                                if blk.header.max_timestamp < lo {
                                    continue;
                                }
                            }
                            if let Some(hi) = filter.time_hi {
                                if blk.header.min_timestamp > hi {
                                    continue;
                                }
                            }
                        }
                        if let Some(mask) = filter.source_mask {
                            if mask != 0 && (blk.header.source_mask & mask) == 0 {
                                continue;
                            }
                        }
                        if let Some(&rid) = self.ivf.row_perm.get(p) {
                            if rid != u32::MAX && (rid as usize) < n_s2 {
                                in_range.push((rid as usize, 0.0));
                            }
                        }
                    }
                    if !in_range.is_empty() {
                        let t1 = Instant::now();
                        hits = s2.rerank_top_k_with_prefix(q, &in_range, eff_k)?;
                        stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    }
                } else {
                    let matching_blocks = count_matching_blocks(&phys_matches);
                    let nprobe_eff = nprobe.min(self.ivf.nlist.max(1));
                    let nprobe_blocks = if self.ivf.nlist > 0 {
                        (self.blocks.len() * nprobe_eff).div_ceil(self.ivf.nlist)
                    } else {
                        0
                    };

                    let pipe = QueryPipeline::with_eden(&cfg, &self.eden);
                    let plan = pipe.build_plan(q);
                    let mut shortlist = Shortlist::new(shortlist_cand);

                    if matching_blocks <= nprobe_blocks || self.ivf.nlist == 0 {
                        // Regime B — Low Selectivity: bypass IVF centroids and scan matching blocks directly.
                        for (bi, mask) in iter_block_masks(&phys_matches) {
                            if let Some(blk) = self.blocks.get(bi as usize) {
                                crate::scan::scan_block_masked(
                                    blk,
                                    bi,
                                    &plan,
                                    &cfg,
                                    &mut shortlist,
                                    filter,
                                    mask,
                                    None,
                                );
                            }
                        }
                    } else {
                        // Regime C — Medium/High Selectivity: normal IVF nprobe + per-block mask skip-or-scan.
                        let (probed_clusters, c_ms) = self.ivf.select_clusters_timed_with_probe(
                            q,
                            nprobe,
                            self.config.omeans_probe_cells,
                        );
                        centroid_ms = c_ms;
                        let mut seen = vec![false; self.ivf.cluster_ranges.len()];
                        for &c in &probed_clusters {
                            if c >= seen.len() || seen[c] {
                                continue;
                            }
                            seen[c] = true;
                            let (lo, hi) = self.ivf.cluster_ranges[c];
                            if lo >= hi {
                                continue;
                            }
                            let lo_i = lo as usize;
                            let hi_i = (hi as usize).min(self.blocks.len());
                            for bi in lo_i..hi_i {
                                let mask = block_mask_u64(&phys_matches, bi as u32);
                                if mask == 0 {
                                    continue;
                                }
                                crate::scan::scan_block_masked(
                                    &self.blocks[bi],
                                    bi as u32,
                                    &plan,
                                    &cfg,
                                    &mut shortlist,
                                    filter,
                                    mask,
                                    None,
                                );
                            }
                        }
                    }

                    let scanned = shortlist.into_sorted();
                    let mut candidates: Vec<(usize, f32, f32)> = Vec::with_capacity(scanned.len());
                    for h in &scanned {
                        let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                        if let Some(&rid) = self.ivf.row_perm.get(packed) {
                            if rid != u32::MAX {
                                candidates.push((rid as usize, h.score, h.prefix_ip));
                            }
                        }
                    }
                    if self.config.stage2_rerank {
                        if let Some(s2) = self.stage2.as_ref() {
                            let t1 = Instant::now();
                            let n_s2 = s2.meta().n;
                            let in_range: Vec<(usize, f32)> = candidates
                                .iter()
                                .filter(|&&(id, _, _)| id < n_s2)
                                .map(|&(id, _, pip)| (id, pip))
                                .collect();
                            if !in_range.is_empty() {
                                hits = s2.rerank_top_k_with_prefix(q, &in_range, eff_k)?;
                            }
                            stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                        } else {
                            hits = candidates
                                .into_iter()
                                .take(eff_k)
                                .map(|(id, sc, _)| (id, sc))
                                .collect();
                        }
                    } else {
                        hits = candidates
                            .into_iter()
                            .take(eff_k)
                            .map(|(id, sc, _)| (id, sc))
                            .collect();
                    }
                }
            }
        }
        let scan_ms = (t_scan.elapsed().as_secs_f64() * 1000.0 - stage2_ms).max(0.0);

        // --- 2. Live Delta tier (keyed by logical row_id, scored aligned to stage2_dims) ---
        if !self.delta.is_empty() {
            let universe_len = self.next_id.min(u32::MAX as u64) as u32;
            let delta_matches = match self.delta_meta.as_ref() {
                Some(dm) => dm.evaluate(expr, universe_len),
                None => MetadataIndex::new().evaluate(expr, universe_len),
            };
            if !delta_matches.is_empty() {
                let (d_ids, d_embs, d_ts, d_src) = self.delta.live_rows_with_meta();
                let check_filter = !filter.is_empty();
                let d_full = self.dims;
                let mut delta_hits = Vec::new();
                for (i, &id) in d_ids.iter().enumerate() {
                    if id <= u32::MAX as u64 && delta_matches.contains(id as u32) {
                        if check_filter && !filter.matches_row(d_ts[i], d_src[i]) {
                            continue;
                        }
                        let emb = &d_embs[i * d_full..(i + 1) * d_full];
                        let d_eff = s2_dims.min(emb.len());
                        let sc = crate::embed::dot(&q[..d_eff], &emb[..d_eff]);
                        delta_hits.push((id as usize, sc));
                    }
                }
                if !delta_hits.is_empty() {
                    hits.extend(delta_hits);
                    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    hits.truncate(eff_k);
                }
            }
        }

        Ok(ScoredQueryResult {
            hits,
            scan_ms,
            stage2_ms,
            centroid_ms,
        })
    }

    /// Scan IVF + delta with optional [`BlockFilter`] and an optional row-ID `predicate`
    /// evaluated on candidate corpus IDs before Stage-2/delta rescoring.
    pub fn query_vector_scored_with_predicate<F>(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        predicate: Option<F>,
    ) -> Result<ScoredQueryResult, LiveIvfError>
    where
        F: Fn(usize) -> bool + Sync,
    {
        let pred_ref: Option<&dyn Fn(usize) -> bool> =
            predicate.as_ref().map(|f| f as &dyn Fn(usize) -> bool);
        let out = self.run_query_internal(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            false,
            pred_ref,
            false,
        )?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    /// Scan IVF + delta directly on a pre-rotated query (`rotated_query = Q * query`),
    /// skipping [`OrthogonalRotation::rotate_query`], with optional [`BlockFilter`] and row-ID `predicate`.
    pub fn query_prerotated_scored_with_predicate<F>(
        &self,
        rotated_query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        predicate: Option<F>,
    ) -> Result<ScoredQueryResult, LiveIvfError>
    where
        F: Fn(usize) -> bool + Sync,
    {
        let pred_ref: Option<&dyn Fn(usize) -> bool> =
            predicate.as_ref().map(|f| f as &dyn Fn(usize) -> bool);
        let out = self.run_query_internal(
            rotated_query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            true,
            pred_ref,
            false,
        )?;
        Ok(ScoredQueryResult {
            hits: out.hits,
            scan_ms: out.scan_ms,
            stage2_ms: out.stage2_ms,
            centroid_ms: out.centroid_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_query_internal(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        already_rotated: bool,
        row_predicate: Option<&dyn Fn(usize) -> bool>,
        collect_diag: bool,
    ) -> Result<InternalQueryOutput, LiveIvfError> {
        let mut scratch_guard = QueryScratchGuard::acquire();
        let scratch = scratch_guard.get_mut();
        let t_rot = if collect_diag && !already_rotated {
            Some(Instant::now())
        } else {
            None
        };
        let query: &[f32] = if already_rotated {
            if query.len() != self.dims {
                return Err(LiveIvfError::Msg(format!(
                    "rotated query len {} != index dims {}",
                    query.len(),
                    self.dims
                )));
            }
            query
        } else {
            scratch.q_rot.resize(self.rotation.rows(), 0.0);
            self.rotation.rotate_query_into(query, &mut scratch.q_rot);
            &scratch.q_rot
        };
        let rotate_us = t_rot
            .map(|t| t.elapsed().as_secs_f64() * 1e6)
            .unwrap_or(0.0);
        let mut scan_cfg = self.config.scan_config();
        scan_cfg.shortlist_cand = shortlist_cand;
        if filter.time_lo.is_some() || filter.time_hi.is_some() {
            scan_cfg.temporal_filter_enable = true;
        }
        let pipe = QueryPipeline::with_eden(&self.config, &self.eden);
        let plan = pipe.build_plan(query);

        // Scan timer matches retrieval-bench: excludes plan build, includes centroid select.
        let t_scan = Instant::now();
        let (probed_clusters, centroid_ms) = if self.ivf.nlist > 0 && !self.blocks.is_empty() {
            self.ivf
                .select_clusters_timed_with_probe(query, nprobe, self.config.omeans_probe_cells)
        } else {
            (Vec::new(), 0.0)
        };
        // (corpus_id, scan_score, prefix_ip)
        scratch.candidates.clear();
        if let Some(pred) = row_predicate {
            let mut shortlist = Shortlist::new(shortlist_cand);
            let mut per_blk_scan = scan_cfg;
            per_blk_scan.shortlist_cand = VECTORS_PER_BLOCK;
            if !probed_clusters.is_empty() {
                scratch.seen_clusters.clear();
                scratch
                    .seen_clusters
                    .resize(self.ivf.cluster_ranges.len(), false);
                for &c in &probed_clusters {
                    if c >= scratch.seen_clusters.len() || scratch.seen_clusters[c] {
                        continue;
                    }
                    scratch.seen_clusters[c] = true;
                    let (lo, hi) = self.ivf.cluster_ranges[c];
                    if lo >= hi {
                        continue;
                    }
                    let lo_i = lo as usize;
                    let hi_i = (hi as usize).min(self.blocks.len());
                    for bi in lo_i..hi_i {
                        if bi + 1 < hi_i {
                            crate::scan::prefetch_block(&self.blocks[bi + 1]);
                        }
                        let mut blk_sl =
                            Shortlist::with_floor(VECTORS_PER_BLOCK, shortlist.threshold());
                        crate::scan::scan_block_filtered_with_scan_cfg(
                            &self.blocks[bi],
                            bi as u32,
                            &plan,
                            per_blk_scan,
                            &mut blk_sl,
                            filter,
                            None,
                        );
                        for h in blk_sl.into_sorted() {
                            let packed = bi * VECTORS_PER_BLOCK + h.id.slot as usize;
                            if let Some(&r) = self.ivf.row_perm.get(packed) {
                                if r != u32::MAX && pred(r as usize) {
                                    shortlist.push(h);
                                }
                            }
                        }
                    }
                }
            }
            if !self.delta.is_empty() {
                let sealed = self.delta.sealed_blocks();
                let sealed_count = sealed.len() as u32;
                let delta_base = self.blocks.len() as u32;
                let slot_ids = self.delta.slot_ids();
                let open_ids = self.delta.open_ids();
                let check_row_filter = !filter.is_empty();
                for (bi, blk) in sealed.iter().enumerate() {
                    if let Some(next) = sealed.get(bi + 1) {
                        crate::scan::prefetch_block(next);
                    }
                    let mut blk_sl =
                        Shortlist::with_floor(VECTORS_PER_BLOCK, shortlist.threshold());
                    crate::scan::scan_block_filtered_with_scan_cfg(
                        blk,
                        bi as u32,
                        &plan,
                        per_blk_scan,
                        &mut blk_sl,
                        filter,
                        None,
                    );
                    for h in blk_sl.into_sorted() {
                        let packed = bi * VECTORS_PER_BLOCK + h.id.slot as usize;
                        let Some(&id) = slot_ids.get(packed) else {
                            continue;
                        };
                        if id == u64::MAX {
                            continue;
                        }
                        if check_row_filter {
                            if let Some((ts, src)) = self.delta.meta_for_id(id) {
                                if !filter.matches_row(ts, src) {
                                    continue;
                                }
                            }
                        }
                        if !pred(id as usize) {
                            continue;
                        }
                        shortlist.push(ScoredHit {
                            id: crate::block::VectorId::new(delta_base + bi as u32, h.id.slot),
                            score: h.score,
                            prefix_ip: h.prefix_ip,
                        });
                    }
                }
                if let Some(open_blk) = self.delta.encode_open_block_opt() {
                    let mut open_sl =
                        Shortlist::with_floor(VECTORS_PER_BLOCK, shortlist.threshold());
                    crate::scan::scan_block_filtered_with_scan_cfg(
                        &open_blk,
                        0,
                        &plan,
                        per_blk_scan,
                        &mut open_sl,
                        filter,
                        None,
                    );
                    for h in open_sl.into_sorted() {
                        let Some(&id) = open_ids.get(h.id.slot as usize) else {
                            continue;
                        };
                        if id == u64::MAX {
                            continue;
                        }
                        if check_row_filter {
                            if let Some((ts, src)) = self.delta.meta_for_id(id) {
                                if !filter.matches_row(ts, src) {
                                    continue;
                                }
                            }
                        }
                        if !pred(id as usize) {
                            continue;
                        }
                        shortlist.push(ScoredHit {
                            id: crate::block::VectorId::new(delta_base + sealed_count, h.id.slot),
                            score: h.score,
                            prefix_ip: h.prefix_ip,
                        });
                    }
                }
            }
            let delta_base = self.blocks.len() as u32;
            let sealed_len = self.delta.sealed_blocks().len();
            let slot_ids = self.delta.slot_ids();
            let open_ids = self.delta.open_ids();
            let scanned = shortlist.into_sorted();
            scratch.candidates.reserve(scanned.len());
            for h in &scanned {
                if h.id.block >= delta_base {
                    let local = (h.id.block - delta_base) as usize;
                    let id_opt = if local < sealed_len {
                        let packed = local * VECTORS_PER_BLOCK + h.id.slot as usize;
                        slot_ids.get(packed).copied()
                    } else {
                        open_ids.get(h.id.slot as usize).copied()
                    };
                    if let Some(id) = id_opt {
                        if id != u64::MAX {
                            scratch.candidates.push((id as usize, h.score, h.prefix_ip));
                        }
                    }
                } else {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            scratch.candidates.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
        } else if self.delta.is_empty() {
            // Fast path: identical to retrieval-bench IVF scan (no shortlist merge).
            if !probed_clusters.is_empty() {
                let hits = crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                    &self.blocks,
                    &plan,
                    scan_cfg,
                    &self.ivf,
                    &probed_clusters,
                    filter,
                );
                scratch.candidates.reserve(hits.len());
                for h in &hits {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            scratch.candidates.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
        } else {
            let mut shortlist = Shortlist::new(shortlist_cand);
            if !probed_clusters.is_empty() {
                for h in crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                    &self.blocks,
                    &plan,
                    scan_cfg,
                    &self.ivf,
                    &probed_clusters,
                    filter,
                ) {
                    shortlist.push(h);
                }
            }
            // Scan sealed delta blocks by reference (zero clone) + optional stack open block.
            let sealed = self.delta.sealed_blocks();
            let sealed_count = sealed.len() as u32;
            let delta_base = self.blocks.len() as u32;
            if !sealed.is_empty() {
                let mut delta_sl = Shortlist::new(shortlist_cand);
                crate::scan::scan_blocks_into_filtered_with_scan_cfg(
                    sealed,
                    &plan,
                    scan_cfg,
                    &mut delta_sl,
                    filter,
                );
                for h in delta_sl.into_sorted() {
                    shortlist.push(ScoredHit {
                        id: crate::block::VectorId::new(delta_base + h.id.block, h.id.slot),
                        score: h.score,
                        prefix_ip: h.prefix_ip,
                    });
                }
            }
            if let Some(open_blk) = self.delta.encode_open_block_opt() {
                let mut open_sl = Shortlist::new(shortlist_cand);
                crate::scan::scan_blocks_into_filtered_with_scan_cfg(
                    std::slice::from_ref(&open_blk),
                    &plan,
                    scan_cfg,
                    &mut open_sl,
                    filter,
                );
                for h in open_sl.into_sorted() {
                    shortlist.push(ScoredHit {
                        id: crate::block::VectorId::new(delta_base + sealed_count, h.id.slot),
                        score: h.score,
                        prefix_ip: h.prefix_ip,
                    });
                }
            }
            let scanned = shortlist.into_sorted();
            let slot_ids = self.delta.slot_ids();
            let open_ids = self.delta.open_ids();
            let check_row_filter = !filter.is_empty();
            scratch.candidates.reserve(scanned.len());
            for h in &scanned {
                if h.id.block >= delta_base {
                    let local = (h.id.block - delta_base) as usize;
                    let id_opt = if local < sealed.len() {
                        let packed = local * VECTORS_PER_BLOCK + h.id.slot as usize;
                        slot_ids.get(packed).copied()
                    } else {
                        open_ids.get(h.id.slot as usize).copied()
                    };
                    if let Some(id) = id_opt {
                        if id != u64::MAX {
                            if check_row_filter {
                                if let Some((ts, src)) = self.delta.meta_for_id(id) {
                                    if !filter.matches_row(ts, src) {
                                        continue;
                                    }
                                }
                            }
                            scratch.candidates.push((id as usize, h.score, h.prefix_ip));
                        }
                    }
                } else {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            scratch.candidates.push((r as usize, h.score, h.prefix_ip));
                        }
                    }
                }
            }
        }
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;
        let shortlist_ids = if collect_diag {
            scratch.candidates.iter().map(|&(id, _, _)| id).collect()
        } else {
            Vec::new()
        };

        let mut hits: Vec<(usize, f32)> = Vec::new();
        let mut stage2_ms = 0.0;
        let eff_k = stage2_top_k.max(1);
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_ref() {
                let t1 = Instant::now();
                let n_s2 = s2.meta().n;
                let s2_dims = s2.meta().dims.min(query.len());
                scratch.pending_new.clear();
                scratch.in_range.clear();
                scratch.in_range.reserve(scratch.candidates.len());
                for &(id, scan_sc, prefix_ip) in &scratch.candidates {
                    if id < n_s2 {
                        scratch.in_range.push((id, prefix_ip));
                    } else {
                        let exact_sc = self
                            .delta
                            .embedding_for_id(id as u64)
                            .map(|emb| {
                                let d = s2_dims.min(emb.len());
                                crate::embed::dot(&query[..d], &emb[..d])
                            })
                            .unwrap_or(scan_sc);
                        scratch.pending_new.push((id, exact_sc));
                    }
                }
                let mut top = s2.rerank_top_k_with_prefix(query, &scratch.in_range, eff_k)?;
                stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                if !scratch.pending_new.is_empty() {
                    top.extend(scratch.pending_new.iter().copied());
                    top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    top.truncate(eff_k);
                }
                hits = top;
            } else if !self.delta.is_empty() {
                let t1 = Instant::now();
                let mut top: Vec<(usize, f32)> = scratch
                    .candidates
                    .iter()
                    .map(|&(id, scan_sc, _)| {
                        let exact_sc = self
                            .delta
                            .embedding_for_id(id as u64)
                            .map(|emb| {
                                let d = query.len().min(emb.len());
                                crate::embed::dot(&query[..d], &emb[..d])
                            })
                            .unwrap_or(scan_sc);
                        (id, exact_sc)
                    })
                    .collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                top.truncate(eff_k);
                stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                hits = top;
            }
        }
        if hits.is_empty() && !scratch.candidates.is_empty() {
            hits = if collect_diag {
                scratch
                    .candidates
                    .iter()
                    .take(eff_k)
                    .map(|&(id, sc, _)| (id, sc))
                    .collect()
            } else {
                scratch
                    .candidates
                    .iter()
                    .map(|&(id, sc, _)| (id, sc))
                    .collect()
            };
        }

        Ok(InternalQueryOutput {
            probed_clusters: if collect_diag {
                probed_clusters
            } else {
                Vec::new()
            },
            shortlist_ids,
            hits,
            rotate_us,
            centroid_ms,
            scan_ms,
            stage2_ms,
        })
    }

    /// Two-wave Stage-1 / Stage-2 lookahead pipeline (`io_uring` overlap on Linux).
    ///
    /// Splits `nprobe` into Wave 1 (top ~20 nearest clusters) and Wave 2 (remaining clusters).
    /// Immediately submits Wave-1 provisional candidates via non-blocking `io_uring` *before*
    /// scanning Wave 2, then drains Wave-1 completions and fetches only newly discovered Wave-2
    /// candidates — guaranteeing 100% exact shortlist and Stage-2 score parity.
    pub fn query_vector_lookahead(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
    ) -> Result<QueryVectorResult, LiveIvfError> {
        #[cfg(not(target_os = "linux"))]
        {
            self.query_vector(query, nprobe, shortlist_cand)
        }
        #[cfg(target_os = "linux")]
        {
            let s2 = match self.stage2.as_ref() {
                Some(s2)
                    if self.config.stage2_rerank
                        && self.delta.is_empty()
                        && self.ivf.nlist > 0
                        && !self.blocks.is_empty()
                        && s2.io_mode() == crate::config::Stage2IoMode::IoUring =>
                {
                    s2
                }
                _ => return self.query_vector(query, nprobe, shortlist_cand),
            };

            let mut scratch_guard = QueryScratchGuard::acquire();
            let scratch = scratch_guard.get_mut();
            scratch.q_rot.resize(self.rotation.rows(), 0.0);
            self.rotation.rotate_query_into(query, &mut scratch.q_rot);
            let query: &[f32] = &scratch.q_rot;
            let mut scan_cfg = self.config.scan_config();
            scan_cfg.shortlist_cand = shortlist_cand;
            let pipe = QueryPipeline::with_eden(&self.config, &self.eden);
            let plan = pipe.build_plan(query);

            let t_scan = Instant::now();
            let (clusters, centroid_ms) = self.ivf.select_clusters_timed_with_probe(
                query,
                nprobe,
                self.config.omeans_probe_cells,
            );
            let wave1_n = (clusters.len() / 3).clamp(1, 24).min(clusters.len());
            let (w1_clusters, w2_clusters) = clusters.split_at(wave1_n);

            // Wave 1 Stage-1 scan on closest clusters.
            let w1_hits = crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                &self.blocks,
                &plan,
                scan_cfg,
                &self.ivf,
                w1_clusters,
                BlockFilter::default(),
            );
            let mut prefetch_pairs: Vec<(usize, f32)> = Vec::with_capacity(w1_hits.len().min(256));
            for h in w1_hits.iter().take(256) {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                if let Some(&r) = self.ivf.row_perm.get(packed) {
                    if r != u32::MAX {
                        prefetch_pairs.push((r as usize, h.prefix_ip));
                    }
                }
            }
            prefetch_pairs.sort_unstable_by_key(|&(id, _)| id);
            prefetch_pairs.dedup_by_key(|p| p.0);
            let inflight = s2.iouring_submit_wave(&prefetch_pairs)?;

            // Wave 2 Stage-1 scan overlaps with in-flight Wave-1 NVMe I/O!
            let mut merged_hits = w1_hits;
            if !w2_clusters.is_empty() {
                let w2_hits = crate::ivf::scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
                    &self.blocks,
                    &plan,
                    scan_cfg,
                    &self.ivf,
                    w2_clusters,
                    BlockFilter::default(),
                );
                merged_hits.extend(w2_hits);
                if merged_hits.len() > shortlist_cand {
                    merged_hits.select_nth_unstable_by(shortlist_cand, |a, b| {
                        b.score
                            .total_cmp(&a.score)
                            .then_with(|| (a.id.block, a.id.slot).cmp(&(b.id.block, b.id.slot)))
                    });
                    merged_hits.truncate(shortlist_cand);
                }
                merged_hits.sort_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| (a.id.block, a.id.slot).cmp(&(b.id.block, b.id.slot)))
                });
            }
            let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

            let mut final_pairs: Vec<(usize, f32, f32)> = Vec::with_capacity(merged_hits.len());
            for h in &merged_hits {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                if let Some(&r) = self.ivf.row_perm.get(packed) {
                    if r != u32::MAX {
                        final_pairs.push((r as usize, h.score, h.prefix_ip));
                    }
                }
            }
            let t_s2 = Instant::now();
            let n_s2 = s2.meta().n;
            let final_set: HashSet<usize> = final_pairs
                .iter()
                .map(|&(id, _, _)| id)
                .filter(|&id| id < n_s2)
                .collect();

            // Drain Wave-1 completions (already serviced during Wave-2 scan!).
            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(final_pairs.len());
            let mut already_scored: HashSet<usize> = HashSet::with_capacity(prefetch_pairs.len());
            if let Some(wave) = inflight {
                let w1_scored = s2.iouring_finish_wave(query, wave)?;
                for (id, sc) in w1_scored {
                    if final_set.contains(&id) {
                        scored.push((id, sc));
                        already_scored.insert(id);
                    }
                }
            }

            // Submit io_uring reads ONLY for newly discovered Wave-2 shortlist candidates.
            let mut remaining: Vec<(usize, f32)> = Vec::new();
            for &(id, scan_sc, prefix_ip) in &final_pairs {
                if id < n_s2 {
                    if !already_scored.contains(&id) {
                        remaining.push((id, prefix_ip));
                    }
                } else {
                    // Preserve fallback scoring for any compacted row beyond `stage2.meta().n`,
                    // matching `query_vector_scored`.
                    scored.push((id, scan_sc));
                }
            }
            if !remaining.is_empty() {
                scored.extend(s2.score_pairs_all(query, &remaining)?);
            }

            let k = self.config.stage2_top_k.min(scored.len()).max(1);
            if scored.len() > k {
                scored.select_nth_unstable_by(k, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                scored.truncate(k);
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let stage2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let ids = scored.into_iter().map(|(i, _)| i).collect();

            Ok(QueryVectorResult {
                ids,
                scan_ms,
                stage2_ms,
                centroid_ms,
            })
        }
    }

    /// Fit IVF on all live rows (main + delta) and replace the slab.
    pub fn build_ivf(&mut self, nlist: usize, seed: u64) -> Result<(), LiveIvfError> {
        if !(16..=16_384).contains(&nlist) {
            return Err(LiveIvfError::Msg(format!(
                "build_ivf nlist {nlist} out of range"
            )));
        }
        // Reconstruct fp32 rows from delta (always available) + require delta-only
        // bootstrap OR that all live rows are already in delta after a full reload.
        let (ids, embs, ts_vec, src_vec) = self.delta.live_rows_with_meta();
        if self.ivf.nlist > 0 && !self.blocks.is_empty() {
            return Err(LiveIvfError::Msg(
                "build_ivf on non-empty IVF requires a fp32 corpus reload; use compact_delta for delta-only promotion".into(),
            ));
        }
        if ids.is_empty() {
            return Err(LiveIvfError::Msg("build_ivf: no live rows".into()));
        }
        let n = ids.len();
        let d = self.dims;
        let encoder = crate::encoder::EdenPrefixEncoder::new(d, self.eden.clone());
        let (blocks, ivf) = crate::ivf::encode_ivf_packed_with_meta_and_opts(
            &encoder,
            |i| &embs[i * d..(i + 1) * d],
            n,
            nlist,
            d,
            seed,
            Some(&ts_vec),
            Some(&src_vec),
            source::DOC,
            crate::ivf::FitEmeansOpts::from_engine(&self.config),
        );
        // Remap row_perm to corpus ids (encode_ivf_packed uses 0..n indices).
        let mut remapped = ivf;
        for slot in remapped.row_perm.iter_mut() {
            if *slot != u32::MAX {
                *slot = ids[*slot as usize] as u32;
            }
        }
        let max_id = ids.iter().copied().max().unwrap_or(0);
        remapped.next_id = self.next_id.max(max_id + 1);

        // Build Stage-2 aligned by dense corpus-id ordinal (0..=max_id) BEFORE committing
        // main slab or clearing `delta.wal`, so any failure leaves the WAL intact.
        let new_stage2 = if self.config.stage2_rerank {
            let bits = Stage2Bits::from_u8(self.config.stage2_bits).ok_or_else(|| {
                LiveIvfError::Msg(format!("bad stage2 bits {}", self.config.stage2_bits))
            })?;
            let total_slots = max_id as usize + 1;
            let mut id_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n);
            for (idx, &id) in ids.iter().enumerate() {
                id_to_idx.insert(id as usize, idx);
            }
            let zero = vec![0.0f32; d];
            let path = self.dir.join("stage2.bin");
            let s2_dims = self.config.resolve_stage2_dims(&self.rotation);
            let store = Stage2Store::build_from_f32_with_dims(
                &path,
                |slot| match id_to_idx.get(&slot) {
                    Some(&idx) => &embs[idx * d..(idx + 1) * d],
                    None => &zero,
                },
                total_slots,
                d,
                Some(s2_dims),
                self.config.stage2_quant_mode,
                bits,
            )?;
            Some(store)
        } else {
            None
        };

        self.blocks = BlockSlab::from(blocks);
        self.ivf = remapped;
        self.stage2 = new_stage2;
        if let Some(dm) = self.delta_meta.take() {
            let mut new_ivf_meta = dm.remap_by_row_perm(&self.ivf.row_perm);
            if !new_ivf_meta.is_empty() {
                new_ivf_meta.save(self.dir.join("metadata.bin"))?;
                self.ivf_meta = Some(new_ivf_meta);
            }
        }
        // Persist main slab atomically BEFORE clearing delta WAL for crash safety.
        self.id_to_packed = None;
        self.save_main()?;
        self.delta.clear_atomic()?;
        let _ = std::fs::remove_file(self.dir.join("delta").join("delta_metadata.bin"));
        Ok(())
    }

    /// Whether `id` is currently live (not tombstoned) in either the delta buffer or main IVF slab.
    pub fn is_live_id(&self, id: u64) -> bool {
        if self.delta.contains_live_id(id) {
            return true;
        }
        if let Ok(id_u32) = u32::try_from(id) {
            if id_u32 != u32::MAX && self.ivf.row_perm.contains(&id_u32) {
                return true;
            }
        }
        false
    }

    /// Promote delta into main IVF clusters (+ Stage-2 append).
    ///
    /// Rollback-safe: persists `blocks.bin` + `ivf.json` into locals before swapping onto `self`,
    /// deduplicates any delta IDs already committed to `row_perm` (on compaction retry), and
    /// returns an explicit error if any uncompacted delta ID precedes `stage2.meta().n`.
    pub fn compact_delta(&mut self) -> Result<CompactStats, LiveIvfError> {
        let t0 = Instant::now();
        if self.ivf.nlist == 0 {
            let nlist = self
                .config
                .ivf_nlist
                .filter(|&n| n >= 16)
                .unwrap_or_else(|| ((self.live_count() as f64).sqrt() as usize).clamp(16, 4096));
            self.build_ivf(nlist, 1)?;
            return Ok(CompactStats {
                n_compacted: self.ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count(),
                secs: t0.elapsed().as_secs_f64(),
            });
        }
        let (raw_ids, raw_embs, raw_ts, raw_src) = self.delta.live_rows_with_meta();
        let d = self.dims;
        // Filter out any delta IDs already committed in `row_perm` (idempotent compaction retry).
        let existing_main: HashSet<u64> = self
            .ivf
            .row_perm
            .iter()
            .copied()
            .filter(|&r| r != u32::MAX)
            .map(|r| r as u64)
            .collect();
        let mut ids = Vec::with_capacity(raw_ids.len());
        let mut embs = Vec::with_capacity(raw_embs.len());
        let mut ts_vec = Vec::with_capacity(raw_ts.len());
        let mut src_vec = Vec::with_capacity(raw_src.len());
        for (i, &id) in raw_ids.iter().enumerate() {
            if existing_main.contains(&id) {
                continue;
            }
            ids.push(id);
            embs.extend_from_slice(&raw_embs[i * d..(i + 1) * d]);
            ts_vec.push(raw_ts[i]);
            src_vec.push(raw_src[i]);
        }
        if ids.is_empty() {
            // Persist any main-slab tombstones and updated `next_id` before clearing WAL.
            if !self.delta.external_tombstones().is_empty() || self.ivf.next_id < self.next_id {
                let mut next_ivf = self.ivf.clone();
                next_ivf.next_id = next_ivf.next_id.max(self.next_id);
                crate::ivf::save_ivf_index(&self.dir, &self.blocks, &next_ivf)?;
                self.ivf = next_ivf;
            }
            self.delta.clear_atomic()?;
            return Ok(CompactStats {
                n_compacted: 0,
                secs: 0.0,
            });
        }
        let n = ids.len();
        let nlist = self.ivf.nlist;

        let mut assigns = vec![0u16; n];
        let mut i = 0;
        while i < n {
            let bsz = (n - i).min(ASSIGN_BATCH);
            let batch = &embs[i * d..(i + bsz) * d];
            let a = assign_centroids_auto_batch(
                batch,
                bsz,
                d,
                &self.ivf.centroids,
                &self.ivf.centroids_mrl,
                nlist,
                self.ivf.omeans.as_ref(),
                self.config.omeans_probe_cells.max(1),
            );
            assigns[i..i + bsz].copy_from_slice(&a);
            i += bsz;
        }

        // Strict Stage-2 ordinal check & append FIRST (using the on-disk store's own `bits`)
        // before mutating `self.blocks`/`self.ivf` or clearing `delta.wal`.
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_mut() {
                let bits = s2.meta().bits;
                let expected_start = s2.meta().n as u64;
                if let Some(&bad_id) = ids.iter().find(|&&id| id < expected_start) {
                    return Err(LiveIvfError::Msg(format!(
                        "compact_delta: uncompacted delta id {bad_id} < stage2.meta().n ({expected_start}); rebuild stage2.bin to restore ordinal alignment"
                    )));
                }
                let max_id = ids.iter().copied().max().unwrap();
                let n_append = (max_id - expected_start) as usize + 1;
                let mut off_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n);
                for (idx, &id) in ids.iter().enumerate() {
                    off_to_idx.insert((id - expected_start) as usize, idx);
                }
                let zero = vec![0.0f32; d];
                s2.append_rows(
                    |off| match off_to_idx.get(&off) {
                        Some(&idx) => &embs[idx * d..(idx + 1) * d],
                        None => &zero,
                    },
                    n_append,
                    bits,
                )?;
            }
        }

        // Build new blocks + repacked IVF into locals and persist to disk BEFORE swapping onto
        // `self`, so a failed `save_ivf_index` leaves in-memory state consistent with disk.
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nlist];
        for (j, &c) in assigns.iter().enumerate() {
            buckets[c as usize].push(j);
        }
        let mut staged_blocks = self.blocks.clone();
        let mut staged_ivf = self.ivf.clone();
        let old_perm_for_meta = if self.ivf_meta.is_some() || self.delta_meta.is_some() {
            Some(self.ivf.row_perm.clone())
        } else {
            None
        };
        for (c, bucket) in buckets.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            for chunk in bucket.chunks(VECTORS_PER_BLOCK) {
                let mut refs: Vec<&[f32]> = Vec::with_capacity(chunk.len());
                let mut ts = Vec::with_capacity(chunk.len());
                let mut src = Vec::with_capacity(chunk.len());
                let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
                for (s, &ji) in chunk.iter().enumerate() {
                    refs.push(&embs[ji * d..(ji + 1) * d]);
                    ts.push(ts_vec[ji]);
                    src.push(src_vec[ji]);
                    slot_rows[s] = ids[ji] as u32;
                }
                let mut block = encode_block_with_fit(&refs, &ts, &src, d, Some(&self.eden));
                block.header.coarse_cluster_id = c as u16;
                block.recompute_crc();
                staged_blocks.push(block);
                staged_ivf.row_perm.extend_from_slice(&slot_rows);
            }
        }
        Self::repack_blocks_by_cluster_in(staged_blocks.make_owned(), &mut staged_ivf);
        staged_ivf.next_id = staged_ivf.next_id.max(self.next_id);

        // Persist the staged slab, then remap physical-slot metadata before swapping,
        // so a failed save leaves in-memory state consistent with the previous disk image.
        crate::ivf::save_ivf_index(&self.dir, &staged_blocks, &staged_ivf)?;
        if let Some(old_perm) = old_perm_for_meta {
            let mut logical_to_new_phys: HashMap<u32, u32> =
                HashMap::with_capacity(staged_ivf.row_perm.len());
            for (packed, &rid) in staged_ivf.row_perm.iter().enumerate() {
                if rid != u32::MAX {
                    logical_to_new_phys.insert(rid, packed as u32);
                }
            }
            let mut merged = if let Some(ref existing) = self.ivf_meta {
                let mut old_to_new_phys: HashMap<u32, u32> = HashMap::with_capacity(old_perm.len());
                for (old_packed, &rid) in old_perm.iter().enumerate() {
                    if rid != u32::MAX {
                        if let Some(&new_packed) = logical_to_new_phys.get(&rid) {
                            old_to_new_phys.insert(old_packed as u32, new_packed);
                        }
                    }
                }
                existing.remap_ids(&old_to_new_phys)
            } else {
                MetadataIndex::new()
            };
            if let Some(dm) = self.delta_meta.take() {
                let remapped_delta = dm.remap_ids(&logical_to_new_phys);
                merged.merge_from(&remapped_delta);
            }
            if !merged.is_empty() {
                merged.save(self.dir.join("metadata.bin"))?;
                self.ivf_meta = Some(merged);
            } else {
                self.ivf_meta = None;
                let _ = std::fs::remove_file(self.dir.join("metadata.bin"));
            }
        }
        self.blocks = staged_blocks;
        self.ivf = staged_ivf;
        self.id_to_packed = None;
        self.delta.clear_atomic()?;
        let _ = std::fs::remove_file(self.dir.join("delta").join("delta_metadata.bin"));
        Ok(CompactStats {
            n_compacted: n,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    fn repack_blocks_by_cluster_in(blocks: &mut Vec<PaxBlock64>, ivf: &mut IvfIndex) {
        let nlist = ivf.nlist;
        let mut buckets: Vec<Vec<(PaxBlock64, [u32; VECTORS_PER_BLOCK])>> = vec![Vec::new(); nlist];
        for (bi, block) in blocks.iter().enumerate() {
            let c = block.header.coarse_cluster_id as usize;
            if c >= nlist {
                continue;
            }
            let mut slots = [u32::MAX; VECTORS_PER_BLOCK];
            let base = bi * VECTORS_PER_BLOCK;
            for s in 0..VECTORS_PER_BLOCK {
                if let Some(&r) = ivf.row_perm.get(base + s) {
                    slots[s] = r;
                }
            }
            buckets[c].push((*block, slots));
        }
        let mut new_blocks = Vec::with_capacity(blocks.len());
        let mut new_perm = Vec::with_capacity(ivf.row_perm.len());
        let mut ranges = Vec::with_capacity(nlist);
        for bucket in buckets {
            let start = new_blocks.len() as u32;
            for (b, slots) in bucket {
                new_blocks.push(b);
                new_perm.extend_from_slice(&slots);
            }
            ranges.push((start, new_blocks.len() as u32));
        }
        *blocks = new_blocks;
        ivf.row_perm = new_perm;
        ivf.cluster_ranges = ranges;
    }

    /// Snapshot delta rows and read-only IVF routing metadata under a shared read lock
    /// so heavy centroid assignment and `PaxBlock64` encoding can run lock-free off to
    /// the side during background shadow compaction.
    ///
    /// Returns `Ok(None)` when there is nothing to compact, or `Err` is not used here:
    /// if the index is still in bootstrap mode (`ivf.nlist == 0`), returns `None` so
    /// the caller falls back to synchronous `compact_delta()`.
    pub(crate) fn snapshot_for_shadow_compaction(&self) -> Option<ShadowCompactionSnapshot> {
        if self.ivf.nlist == 0 {
            return None;
        }
        let (ids, embs, ts_vec, src_vec) = self.delta.live_rows_with_meta();
        let ext_tombstones: HashSet<u64> =
            self.delta.external_tombstones().iter().copied().collect();
        if ids.is_empty() && ext_tombstones.is_empty() {
            return None;
        }
        Some(ShadowCompactionSnapshot {
            ids,
            embs,
            ts_vec,
            src_vec,
            ext_tombstones,
            dims: self.dims,
            nlist: self.ivf.nlist,
            centroids: self.ivf.centroids.clone(),
            centroids_mrl: self.ivf.centroids_mrl.clone(),
            omeans: self.ivf.omeans.clone(),
            omeans_probe_cells: self.config.omeans_probe_cells.max(1),
            eden: self.eden.clone(),
        })
    }

    /// Apply a lock-free [`ShadowCompactionPlan`] under a brief write lock, reconciling
    /// any foreground tombstones or new inserts that arrived while the shadow plan was
    /// being built.
    pub(crate) fn apply_shadow_compaction(
        &mut self,
        plan: ShadowCompactionPlan,
    ) -> Result<CompactStats, LiveIvfError> {
        let t0 = plan.started_at;
        if self.ivf.nlist == 0 || self.ivf.nlist != plan.nlist {
            return self.compact_delta();
        }
        let d = self.dims;
        // Identify which snapshotted IDs are still live in delta (not tombstoned mid-flight).
        let mut surviving_indices: Vec<usize> = Vec::with_capacity(plan.ids.len());
        let mut compacted_ids: HashSet<u64> = HashSet::with_capacity(plan.ids.len());
        for (idx, &id) in plan.ids.iter().enumerate() {
            if self.delta.embedding_for_id(id).is_some() {
                surviving_indices.push(idx);
                compacted_ids.insert(id);
            }
        }
        let n_surviving = surviving_indices.len();

        // Append Stage-2 rows FIRST (before mutating main slab or WAL) for crash safety.
        if self.config.stage2_rerank && n_surviving > 0 {
            if let Some(s2) = self.stage2.as_mut() {
                let bits = s2.meta().bits;
                let expected_start = s2.meta().n as u64;
                if let Some(bad_id) = surviving_indices
                    .iter()
                    .map(|&idx| plan.ids[idx])
                    .find(|&id| id < expected_start)
                {
                    return Err(LiveIvfError::Msg(format!(
                        "apply_shadow_compaction: uncompacted delta id {bad_id} < stage2.meta().n ({expected_start}); rebuild stage2.bin to restore ordinal alignment"
                    )));
                }
                let max_id = surviving_indices
                    .iter()
                    .map(|&idx| plan.ids[idx])
                    .max()
                    .unwrap();
                let n_append = (max_id - expected_start) as usize + 1;
                let mut off_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n_surviving);
                for &idx in &surviving_indices {
                    off_to_idx.insert((plan.ids[idx] - expected_start) as usize, idx);
                }
                let zero = vec![0.0f32; d];
                s2.append_rows(
                    |off| match off_to_idx.get(&off) {
                        Some(&idx) => &plan.embs[idx * d..(idx + 1) * d],
                        None => &zero,
                    },
                    n_append,
                    bits,
                )?;
            }
        }

        // Stage the spliced slab and persist it before swapping, so a failed save
        // leaves in-memory state consistent with disk.
        let mut staged_blocks = self.blocks.clone();
        let mut staged_ivf = self.ivf.clone();
        for (mut block, mut slot_rows) in plan.new_blocks {
            let mut any_live = false;
            let mut mutated = false;
            for (s, rid) in slot_rows.iter_mut().enumerate() {
                if *rid != u32::MAX {
                    if !compacted_ids.contains(&(*rid as u64)) {
                        *rid = u32::MAX;
                        block.set_tombstone(s);
                        mutated = true;
                    } else {
                        any_live = true;
                    }
                }
            }
            if !any_live {
                continue;
            }
            if mutated {
                block.recompute_crc();
            }
            staged_blocks.push(block);
            staged_ivf.row_perm.extend_from_slice(&slot_rows);
        }

        if n_surviving > 0 {
            Self::repack_blocks_by_cluster_in(staged_blocks.make_owned(), &mut staged_ivf);
        }
        if n_surviving > 0 || !plan.ext_tombstones.is_empty() || staged_ivf.next_id < self.next_id {
            staged_ivf.next_id = staged_ivf.next_id.max(self.next_id);
            let old_perm = self.ivf.row_perm.clone();
            crate::ivf::save_ivf_index(&self.dir, &staged_blocks, &staged_ivf)?;
            if self.ivf_meta.is_some() || self.delta_meta.is_some() {
                let mut logical_to_new_phys: HashMap<u32, u32> =
                    HashMap::with_capacity(staged_ivf.row_perm.len());
                for (packed, &rid) in staged_ivf.row_perm.iter().enumerate() {
                    if rid != u32::MAX {
                        logical_to_new_phys.insert(rid, packed as u32);
                    }
                }
                let mut merged = if let Some(ref existing) = self.ivf_meta {
                    let mut old_to_new_phys: HashMap<u32, u32> =
                        HashMap::with_capacity(old_perm.len());
                    for (old_packed, &rid) in old_perm.iter().enumerate() {
                        if rid != u32::MAX {
                            if let Some(&new_packed) = logical_to_new_phys.get(&rid) {
                                old_to_new_phys.insert(old_packed as u32, new_packed);
                            }
                        }
                    }
                    existing.remap_ids(&old_to_new_phys)
                } else {
                    MetadataIndex::new()
                };
                if let Some(dm) = self.delta_meta.as_ref() {
                    let mut compacted_to_phys: HashMap<u32, u32> =
                        HashMap::with_capacity(compacted_ids.len());
                    for &id in &compacted_ids {
                        if let Ok(id_u32) = u32::try_from(id) {
                            if let Some(&phys) = logical_to_new_phys.get(&id_u32) {
                                compacted_to_phys.insert(id_u32, phys);
                            }
                        }
                    }
                    let remapped_delta = dm.remap_ids(&compacted_to_phys);
                    merged.merge_from(&remapped_delta);
                }
                if !merged.is_empty() {
                    merged.save(self.dir.join("metadata.bin"))?;
                    self.ivf_meta = Some(merged);
                } else {
                    self.ivf_meta = None;
                    let _ = std::fs::remove_file(self.dir.join("metadata.bin"));
                }
            }
            self.blocks = staged_blocks;
            self.ivf = staged_ivf;
            self.id_to_packed = None;
        }

        // Remove only the compacted IDs and already-persisted external tombstones so any
        // foreground inserts/deletes that arrived during Phase 2 remain intact in delta.
        self.delta
            .remove_compacted_and_tombstones(&compacted_ids, &plan.ext_tombstones)?;
        if let Some(dm) = self.delta_meta.as_mut() {
            for &id in &compacted_ids {
                if let Ok(id_u32) = u32::try_from(id) {
                    dm.remove_id(id_u32);
                }
            }
            self.save_delta_metadata()?;
        }
        Ok(CompactStats {
            n_compacted: n_surviving,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    pub fn save_main(&self) -> Result<(), LiveIvfError> {
        crate::ivf::save_ivf_index(&self.dir, &self.blocks, &self.ivf)?;
        Ok(())
    }

    /// Run a diagnostic search that records per-stage microsecond timings, probed IVF clusters,
    /// Stage-1 shortlist IDs, Stage-2 hits, and—when `ground_truth` is provided—exact per-stage
    /// coverage ceilings (`cluster_cov@k`, `shortlist_cov@k`, `recall@k`, `stage2_retention@k`).
    pub fn explain_query_vector(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
        stage2_top_k: usize,
        filter: BlockFilter,
        ground_truth: Option<&[usize]>,
    ) -> Result<QueryDiagnostics, LiveIvfError> {
        let t_total = Instant::now();
        let out = self.run_query_internal(
            query,
            nprobe,
            shortlist_cand,
            stage2_top_k,
            filter,
            false,
            None,
            true,
        )?;
        let total_us = t_total.elapsed().as_secs_f64() * 1e6;

        let probed_clusters = out.probed_clusters;
        let shortlist_ids = out.shortlist_ids;
        let final_hits = out.hits;
        let centroid_us = out.centroid_ms * 1000.0;
        let scan_us = (out.scan_ms * 1000.0 - centroid_us).max(0.0);
        let stage2_us = out.stage2_ms * 1000.0;
        let eff_k = stage2_top_k.max(1);

        let mut blocks_scanned = 0usize;
        let mut vectors_in_probed_clusters = 0usize;
        let mut seen_clusters = vec![false; self.ivf.cluster_ranges.len()];
        for &c in &probed_clusters {
            if c >= seen_clusters.len() || seen_clusters[c] {
                continue;
            }
            seen_clusters[c] = true;
            let (lo, hi) = self.ivf.cluster_ranges[c];
            if lo < hi {
                let lo_i = lo as usize;
                let hi_i = (hi as usize).min(self.blocks.len());
                blocks_scanned += hi_i - lo_i;
                for bi in lo_i..hi_i {
                    vectors_in_probed_clusters += self.blocks[bi].active_count() as usize;
                }
            }
        }
        blocks_scanned += self.delta.sealed_blocks().len();
        if !self.delta.open_ids().is_empty() {
            blocks_scanned += 1;
        }
        vectors_in_probed_clusters += self.delta.len();

        let ceiling = ground_truth.and_then(|gt| {
            let k = eff_k.min(gt.len());
            if k == 0 {
                return None;
            }
            let gt_set: HashSet<usize> = gt[..k].iter().copied().collect();
            let mut in_cluster: HashSet<usize> = HashSet::with_capacity(k);
            let mut seen_c = vec![false; self.ivf.cluster_ranges.len()];
            for &c in &probed_clusters {
                if c >= seen_c.len() || seen_c[c] {
                    continue;
                }
                seen_c[c] = true;
                let (lo, hi) = self.ivf.cluster_ranges[c];
                if lo < hi {
                    let start = lo as usize * VECTORS_PER_BLOCK;
                    let end = (hi as usize * VECTORS_PER_BLOCK).min(self.ivf.row_perm.len());
                    for &r in &self.ivf.row_perm[start..end] {
                        if r != u32::MAX && gt_set.contains(&(r as usize)) {
                            in_cluster.insert(r as usize);
                        }
                    }
                }
            }
            for &id in self.delta.slot_ids() {
                if id != u64::MAX && gt_set.contains(&(id as usize)) {
                    in_cluster.insert(id as usize);
                }
            }
            for &id in self.delta.open_ids() {
                if gt_set.contains(&(id as usize)) {
                    in_cluster.insert(id as usize);
                }
            }
            let sl_hits = shortlist_ids
                .iter()
                .filter(|id| gt_set.contains(id))
                .collect::<HashSet<_>>()
                .len();
            let final_gt_hits = final_hits
                .iter()
                .take(k)
                .filter(|&&(id, _)| gt_set.contains(&id))
                .count();
            let cluster_cov_at_k = in_cluster.len() as f64 / k as f64;
            let shortlist_cov_at_k = sl_hits as f64 / k as f64;
            let recall_at_k = final_gt_hits as f64 / k as f64;
            let stage2_retention_at_k = if shortlist_cov_at_k > 0.0 {
                recall_at_k / shortlist_cov_at_k
            } else {
                0.0
            };
            Some(StageCeiling {
                k,
                cluster_cov_at_k,
                shortlist_cov_at_k,
                recall_at_k,
                stage2_retention_at_k,
            })
        });

        Ok(QueryDiagnostics {
            probed_clusters,
            blocks_scanned,
            vectors_in_probed_clusters,
            shortlist_ids,
            final_hits,
            rotate_us: out.rotate_us,
            centroid_us,
            scan_us,
            stage2_us,
            total_us,
            ceiling,
        })
    }
}

struct InternalQueryOutput {
    probed_clusters: Vec<usize>,
    shortlist_ids: Vec<usize>,
    hits: Vec<(usize, f32)>,
    rotate_us: f64,
    centroid_ms: f64,
    scan_ms: f64,
    stage2_ms: f64,
}

/// Per-stage recall ceiling breakdown against exact ground truth (`cluster_cov >= shortlist_cov >= recall`).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct StageCeiling {
    pub k: usize,
    /// Fraction of true top-`k` present in the probed IVF clusters (+ live delta).
    pub cluster_cov_at_k: f64,
    /// Fraction of true top-`k` surviving Stage-1 `PaxBlock64` shortlist filtering.
    pub shortlist_cov_at_k: f64,
    /// Final `Recall@k` after Stage-2 reranking.
    pub recall_at_k: f64,
    /// Fraction of shortlisted true top-`k` retained by Stage-2 (`recall@k / shortlist_cov@k`).
    pub stage2_retention_at_k: f64,
}

impl StageCeiling {
    /// Identify which compartment is currently losing the most recall (`ivf_routing`,
    /// `stage1_shortlist`, `stage2_quantization`, or `at_ceiling`).
    pub fn bottleneck(&self) -> &'static str {
        let ivf_loss = (1.0 - self.cluster_cov_at_k).max(0.0);
        let stage1_loss = (self.cluster_cov_at_k - self.shortlist_cov_at_k).max(0.0);
        let stage2_loss = (self.shortlist_cov_at_k - self.recall_at_k).max(0.0);
        if ivf_loss <= 0.01 && stage1_loss <= 0.01 && stage2_loss <= 0.01 {
            "at_ceiling"
        } else if ivf_loss >= stage1_loss && ivf_loss >= stage2_loss {
            "ivf_routing"
        } else if stage1_loss >= stage2_loss {
            "stage1_shortlist"
        } else {
            "stage2_quantization"
        }
    }
}

/// Full per-stage telemetry returned by [`LiveIvfIndex::explain_query_vector`] and
/// [`crate::db::MrlDatabase::explain_search`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QueryDiagnostics {
    pub probed_clusters: Vec<usize>,
    pub blocks_scanned: usize,
    pub vectors_in_probed_clusters: usize,
    pub shortlist_ids: Vec<usize>,
    pub final_hits: Vec<(usize, f32)>,
    pub rotate_us: f64,
    pub centroid_us: f64,
    pub scan_us: f64,
    pub stage2_us: f64,
    pub total_us: f64,
    pub ceiling: Option<StageCeiling>,
}

#[derive(Debug, Clone)]
pub struct QueryVectorResult {
    pub ids: Vec<usize>,
    pub scan_ms: f64,
    pub stage2_ms: f64,
    pub centroid_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ScoredQueryResult {
    pub hits: Vec<(usize, f32)>,
    pub scan_ms: f64,
    pub stage2_ms: f64,
    pub centroid_ms: f64,
}

#[derive(Debug, Clone)]
pub struct CompactStats {
    pub n_compacted: usize,
    pub secs: f64,
}

/// Read-only snapshot of delta rows and IVF routing metadata for lock-free shadow compaction.
pub(crate) struct ShadowCompactionSnapshot {
    ids: Vec<u64>,
    embs: Vec<f32>,
    ts_vec: Vec<u32>,
    src_vec: Vec<u32>,
    ext_tombstones: HashSet<u64>,
    dims: usize,
    nlist: usize,
    centroids: Vec<f32>,
    centroids_mrl: Vec<f32>,
    omeans: Option<crate::ivf::OMeansCoarse>,
    omeans_probe_cells: usize,
    eden: EdenFit,
}

/// Pre-assigned, pre-encoded shadow compaction output ready to be spliced under a brief write lock.
pub(crate) struct ShadowCompactionPlan {
    started_at: Instant,
    nlist: usize,
    ids: Vec<u64>,
    embs: Vec<f32>,
    ext_tombstones: HashSet<u64>,
    new_blocks: Vec<(PaxBlock64, [u32; VECTORS_PER_BLOCK])>,
}

impl ShadowCompactionSnapshot {
    /// Run centroid assignment and `PaxBlock64` v2 encoding completely lock-free.
    pub(crate) fn build_plan(self) -> ShadowCompactionPlan {
        let started_at = Instant::now();
        let n = self.ids.len();
        let d = self.dims;
        let nlist = self.nlist;
        let mut new_blocks = Vec::new();
        if n > 0 {
            let mut assigns = vec![0u16; n];
            let mut i = 0;
            while i < n {
                let bsz = (n - i).min(ASSIGN_BATCH);
                let batch = &self.embs[i * d..(i + bsz) * d];
                let a = assign_centroids_auto_batch(
                    batch,
                    bsz,
                    d,
                    &self.centroids,
                    &self.centroids_mrl,
                    nlist,
                    self.omeans.as_ref(),
                    self.omeans_probe_cells,
                );
                assigns[i..i + bsz].copy_from_slice(&a);
                i += bsz;
            }
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nlist];
            for (j, &c) in assigns.iter().enumerate() {
                buckets[c as usize].push(j);
            }
            for (c, bucket) in buckets.iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                for chunk in bucket.chunks(VECTORS_PER_BLOCK) {
                    let mut refs: Vec<&[f32]> = Vec::with_capacity(chunk.len());
                    let mut ts = Vec::with_capacity(chunk.len());
                    let mut src = Vec::with_capacity(chunk.len());
                    let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
                    for (s, &ji) in chunk.iter().enumerate() {
                        refs.push(&self.embs[ji * d..(ji + 1) * d]);
                        ts.push(self.ts_vec[ji]);
                        src.push(self.src_vec[ji]);
                        slot_rows[s] = self.ids[ji] as u32;
                    }
                    let mut block = encode_block_with_fit(&refs, &ts, &src, d, Some(&self.eden));
                    block.header.coarse_cluster_id = c as u16;
                    block.recompute_crc();
                    new_blocks.push((block, slot_rows));
                }
            }
        }
        ShadowCompactionPlan {
            started_at,
            nlist,
            ids: self.ids,
            embs: self.embs,
            ext_tombstones: self.ext_tombstones,
            new_blocks,
        }
    }
}

/// Eval ANN recall for [`LiveIvfIndex`] against neighbor lists.
///
/// Matches the retrieval-bench protocol: Stage-2 refine then exact fp32 IP
/// rerank over corpus rows.
pub fn eval_live_ivf_recall(
    live: &LiveIvfIndex,
    queries: impl Fn(usize) -> Vec<f32>,
    corpus: impl Fn(usize) -> Vec<f32>,
    neighbors: &[Vec<usize>],
    n_queries: usize,
    nprobe: usize,
    shortlist: usize,
) -> (f64, f64, f64, f64) {
    let mut r10 = 0.0;
    let mut r100 = 0.0;
    let mut scan = 0.0;
    let mut s2 = 0.0;
    for qi in 0..n_queries {
        let q = queries(qi);
        let res = live.query_vector(&q, nprobe, shortlist).expect("query");
        let mut ranked: Vec<(usize, f32)> = res
            .ids
            .iter()
            .copied()
            .map(|i| {
                let row = corpus(i);
                (i, crate::embed::dot(&q, &row))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let ids: Vec<usize> = ranked.into_iter().map(|(i, _)| i).collect();
        let truth10: HashSet<usize> = neighbors[qi].iter().take(10).copied().collect();
        let truth100: HashSet<usize> = neighbors[qi].iter().take(100).copied().collect();
        r10 += recall_at(&truth10, &ids, 10);
        r100 += recall_at(&truth100, &ids, 100);
        scan += res.scan_ms;
        s2 += res.stage2_ms;
    }
    let n = n_queries as f64;
    (r10 / n, r100 / n, scan / n, s2 / n)
}

fn recall_at(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let denom = k.min(truth.len()) as f64;
    pred.iter().take(k).filter(|id| truth.contains(id)).count() as f64 / denom
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;
    use crate::eden::EdenFit;
    use tempfile::tempdir;

    fn unit_cfg(dims: usize) -> EngineConfig {
        EngineConfig {
            embed_dims: dims,
            shortlist_cand: 64,
            final_top_k: 10,
            delta_compact_threshold: 10_000,
            ivf_auto_promote_threshold: 50_000,
            ivf_nlist: Some(0),
            ivf_nprobe: Some(1),
            ..EngineConfig::default()
        }
    }

    fn rand_emb(dims: usize, seed: u64) -> Vec<f32> {
        let mut v = vec![0.0f32; dims];
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for x in &mut v {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *x = ((s >> 33) as f32 / u32::MAX as f32) - 0.5;
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= n;
        }
        v
    }

    /// Deterministic non-trivial orthogonal permutation matrix for unit tests.
    fn test_orthogonal(dims: usize) -> OrthogonalRotation {
        let mut mat = vec![0.0f32; dims * dims];
        for i in 0..dims {
            mat[i * dims + (dims - 1 - i)] = 1.0;
        }
        OrthogonalRotation::from_row_major(dims, dims, mat).unwrap()
    }

    #[test]
    fn insert_immediately_queryable() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden, test_orthogonal(dims))
                .unwrap();
        let emb = rand_emb(dims, 7);
        let id = live.insert_vector(&emb, 0, 0).unwrap();
        let res = live.query_vector(&emb, 1, 64).unwrap();
        assert!(
            res.ids.contains(&(id as usize)),
            "inserted id {id} missing from {:?}",
            res.ids
        );
    }

    #[test]
    fn tombstone_hides_from_query() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden, test_orthogonal(dims))
                .unwrap();
        let emb = rand_emb(dims, 9);
        let id = live.insert_vector(&emb, 0, 0).unwrap();
        assert!(live.tombstone(id).unwrap());
        let res = live.query_vector(&emb, 1, 64).unwrap();
        assert!(!res.ids.contains(&(id as usize)));
    }

    #[test]
    fn wal_replay_after_reopen() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let emb = rand_emb(dims, 11);
        let id = {
            let mut live = LiveIvfIndex::create_bootstrap(
                dir.path(),
                unit_cfg(dims),
                eden.clone(),
                test_orthogonal(dims),
            )
            .unwrap();
            live.insert_vector(&emb, 0, 0).unwrap()
        };
        let live = LiveIvfIndex::open(dir.path(), unit_cfg(dims), eden).unwrap();
        assert_eq!(live.delta_len(), 1);
        let res = live.query_vector(&emb, 1, 64).unwrap();
        assert!(res.ids.contains(&(id as usize)));
    }

    #[test]
    fn compact_delta_promotes_bootstrap() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(4);
        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
        let mut target = None;
        for i in 0..128 {
            let emb = rand_emb(dims, 100 + i);
            let id = live.insert_vector(&emb, 0, 0).unwrap();
            if i == 0 {
                target = Some((id, emb));
            }
        }
        assert_eq!(live.ivf.nlist, 0);
        let stats = live.compact_delta().unwrap();
        assert!(stats.n_compacted >= 128);
        assert!(live.ivf.nlist >= 16);
        assert_eq!(live.delta_len(), 0);
        let (id, emb) = target.unwrap();
        let res = live.query_vector(&emb, 8, 64).unwrap();
        assert!(
            res.ids.contains(&(id as usize)),
            "post-compact missing {id} in {:?}",
            res.ids
        );
    }

    #[test]
    fn rotation_persists_across_reopen_and_preserves_search() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let rot = test_orthogonal(dims);
        let emb = rand_emb(dims, 77);
        let id = {
            let mut live =
                LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden.clone(), rot)
                    .unwrap();
            live.insert_vector(&emb, 0, 0).unwrap()
        };
        let reopened = LiveIvfIndex::open(dir.path(), unit_cfg(dims), eden).unwrap();
        assert_eq!(reopened.rotation.rows(), dims);
        let res = reopened.query_vector(&emb, 1, 64).unwrap();
        assert!(res.ids.contains(&(id as usize)));
    }

    #[cfg(not(feature = "ablation"))]
    #[test]
    fn open_requires_rotation_in_production() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let err = LiveIvfIndex::open(dir.path(), unit_cfg(dims), eden)
            .err()
            .expect("production open must reject missing rotation.f32");
        assert!(err.to_string().contains("rotation.f32"));
    }

    #[test]
    fn query_vector_lookahead_matches_query_vector() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(8);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 20;
        cfg.stage2_io_mode = crate::config::Stage2IoMode::IoUring;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();
        let mut queries = Vec::new();
        for i in 0..256u64 {
            let emb = rand_emb(dims, 1000 + i);
            live.insert_vector(&emb, 0, 0).unwrap();
            if i < 4 {
                queries.push(emb);
            }
        }
        live.compact_delta().unwrap();
        assert_eq!(live.delta_len(), 0);

        // Reopen with Stage2IoMode::IoUring active and verify exact top-k parity across nprobe values.
        let mut reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        for q in &queries {
            for &nprobe in &[2usize, 12] {
                let baseline = reopened.query_vector(q, nprobe, 64).unwrap();
                let lookahead = reopened.query_vector_lookahead(q, nprobe, 64).unwrap();
                assert_eq!(
                    baseline.ids, lookahead.ids,
                    "lookahead mismatch at nprobe={nprobe}"
                );
            }
        }

        // Non-empty delta must also match baseline via fallback.
        let extra = rand_emb(dims, 9999);
        reopened.insert_vector(&extra, 0, 0).unwrap();
        let baseline = reopened.query_vector(&extra, 8, 64).unwrap();
        let lookahead = reopened.query_vector_lookahead(&extra, 8, 64).unwrap();
        assert_eq!(baseline.ids, lookahead.ids);
    }

    #[test]
    fn sparse_delta_tombstones_preserve_stage2_alignment_and_meta() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 16;

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();

        let mut embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 2000 + i);
            let ts = 10_000 + i as u32;
            let src_mask = 1u32 << (i % 3); // Text (1) | Image (2) | Audio (4)
            let id = live.insert_vector(&e, ts, src_mask).unwrap();
            assert_eq!(id, i);
            embs.push(e);
        }

        // Tombstone rows 5 and 17 BEFORE initial build_ivf promotion.
        assert!(live.tombstone(5).unwrap());
        assert!(live.tombstone(17).unwrap());
        live.build_ivf(16, 1).unwrap();

        // Stage-2 must be built and ordinal-aligned up to max_id + 1 (64).
        let s2 = live
            .stage2
            .as_ref()
            .expect("stage2 must exist after sparse build_ivf");
        assert_eq!(s2.meta().n, 64);

        // Verify live row 20 ranks #1, tombstones absent, and timestamp/source_mask preserved.
        let res = live.query_vector_scored(&embs[20], 16, 64, 10).unwrap();
        assert_eq!(res.hits[0].0, 20);
        assert!(res.hits.iter().all(|&(id, _)| id != 5 && id != 17));
        let packed_pos = live
            .ivf
            .row_perm
            .iter()
            .position(|&r| r == 20)
            .expect("row 20 must be in row_perm");
        let blk = &live.blocks[packed_pos / VECTORS_PER_BLOCK];
        assert!(
            blk.header.min_timestamp >= 10_000 && blk.header.min_timestamp <= 10_020,
            "min_timestamp={}",
            blk.header.min_timestamp
        );
        assert!(
            blk.header.max_timestamp >= 10_020 && blk.header.max_timestamp <= 10_063,
            "max_timestamp={}",
            blk.header.max_timestamp
        );
        assert_ne!(
            blk.header.source_mask & (1u32 << (20 % 3)),
            0,
            "source_mask={:#x}",
            blk.header.source_mask
        );

        // Now append 10 delta rows (64..73), tombstone row 66 BEFORE compact_delta, and compact.
        for i in 64..74u64 {
            let e = rand_emb(dims, 2000 + i);
            let id = live
                .insert_vector(&e, 10_000 + i as u32, 1u32 << (i % 3))
                .unwrap();
            assert_eq!(id, i);
            embs.push(e);
        }
        assert!(live.tombstone(66).unwrap());
        live.compact_delta().unwrap();

        let s2_after = live.stage2.as_ref().unwrap();
        assert_eq!(s2_after.meta().n, 74);
        let res2 = live.query_vector_scored(&embs[70], 16, 64, 10).unwrap();
        assert_eq!(res2.hits[0].0, 70);
        assert!(res2.hits.iter().all(|&(id, _)| id != 66));
    }

    #[test]
    fn uncentered_stage2_and_delta_scores_align() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 10;

        // Low-rank corpus (256-d active subspace + zero tail, n > 256 so SVD spans all 256 dims)
        // where Stage-2 (256-d) and Delta (384-d) both score exact uncentered `⟨Q q, Q x⟩ == 1.0`.
        let n = 300usize;
        let mut raw_sample = Vec::with_capacity(n * dims);
        let mut corpus = Vec::with_capacity(n);
        for i in 0..n as u64 {
            let mut v = rand_emb(dims, 4000 + i);
            for slot in &mut v[256..dims] {
                *slot = 0.0;
            }
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            raw_sample.extend_from_slice(&v);
            corpus.push(v);
        }
        let rot = OrthogonalRotation::fit_svd_from_sample(&raw_sample, n, dims).unwrap();

        let mut live = LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, rot).unwrap();
        for (i, e) in corpus.iter().enumerate() {
            live.insert_vector(e, i as u32, source::DOC).unwrap();
        }
        live.build_ivf(16, 1).unwrap();

        let delta_id = live
            .insert_vector(&corpus[0], n as u32, source::DOC)
            .unwrap();
        assert_eq!(delta_id, n as u64);

        let q = &corpus[0];
        let res = live.query_vector_scored(q, 16, 64, 10).unwrap();
        let s2_sc = res.hits.iter().find(|&&(id, _)| id == 0).unwrap().1;
        let delta_sc = res.hits.iter().find(|&&(id, _)| id == n).unwrap().1;
        assert!((delta_sc - 1.0).abs() < 1e-3, "delta_sc={delta_sc}");
        assert!(
            (s2_sc - delta_sc).abs() < 0.05,
            "Stage-2 ({s2_sc}) and Delta ({delta_sc}) must align on uncentered inner product"
        );
    }

    #[test]
    fn tombstone_max_id_reopen_never_reuses_id_or_corrupts_stage2() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 16;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();

        let mut embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 5000 + i);
            assert_eq!(live.insert_vector(&e, i as u32, source::DOC).unwrap(), i);
            embs.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Tombstone the current max ID (63), drop, reopen, and insert a brand new vector.
        assert!(live.tombstone(63).unwrap());
        drop(live);

        let mut reopened = LiveIvfIndex::open(dir.path(), cfg.clone(), eden.clone()).unwrap();
        let new_vec = rand_emb(dims, 99_999);
        let new_id = reopened.insert_vector(&new_vec, 100, source::DOC).unwrap();
        assert_eq!(
            new_id, 64,
            "must never reuse tombstoned max ID 63 after reopen"
        );

        let res = reopened.query_vector_scored(&new_vec, 16, 64, 10).unwrap();
        assert_eq!(res.hits[0].0, 64);
        assert!(res.hits.iter().all(|&(id, _)| id != 63));

        // Second and third reopens must retain ID 64 and keep ID 63 tombstoned.
        drop(reopened);
        let reopened2 = LiveIvfIndex::open(dir.path(), cfg.clone(), eden.clone()).unwrap();
        assert_eq!(reopened2.live_count(), 64);
        drop(reopened2);
        let reopened3 = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened3.live_count(), 64);
        let res3 = reopened3.query_vector_scored(&new_vec, 16, 64, 10).unwrap();
        assert_eq!(res3.hits[0].0, 64);
        assert!(res3.hits.iter().all(|&(id, _)| id != 63));
    }

    #[test]
    fn crash_between_save_main_and_wal_clear_recovers_without_duplicates() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.stage2_top_k = 16;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();

        let mut embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 6000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            embs.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Insert 8 delta rows and snapshot `delta.wal` BEFORE `compact_delta` clears it.
        for i in 64..72u64 {
            let e = rand_emb(dims, 6000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            embs.push(e);
        }
        let wal_path = dir.path().join("delta").join("delta.wal");
        let pre_clear_wal = std::fs::read(&wal_path).unwrap();

        live.compact_delta().unwrap();
        drop(live);

        // Simulate a crash right after `save_main()` and before `delta.clear_atomic()`.
        std::fs::write(&wal_path, &pre_clear_wal).unwrap();

        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert_eq!(reopened.live_count(), 72);
        assert_eq!(reopened.delta_len(), 0);
        let res = reopened.query_vector_scored(&embs[70], 16, 64, 16).unwrap();
        assert_eq!(res.hits[0].0, 70);
        let count_70 = res.hits.iter().filter(|&&(id, _)| id == 70).count();
        assert_eq!(count_70, 1, "reopened index must not emit duplicate hits");
    }

    #[test]
    fn truncated_stage2_and_delta_scores_do_not_invert() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256); // Truncates 384-d -> 256-d in Stage-2
        cfg.stage2_top_k = 10;

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();

        // Full-rank 384-d unit vectors where dims 256..384 carry ~1/3 of the L2 norm.
        let mut corpus = Vec::new();
        for i in 0..80u64 {
            let e = rand_emb(dims, 7000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            corpus.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Construct a delta vector with true inner product ~0.95 with corpus[3] (< 1.0 self-hit).
        let target = &corpus[3];
        let noise = rand_emb(dims, 7999);
        let mut near: Vec<f32> = target
            .iter()
            .zip(noise.iter())
            .map(|(&a, &b)| 0.95 * a + 0.312 * b)
            .collect();
        let norm = near.iter().map(|&x| x * x).sum::<f32>().sqrt();
        for x in &mut near {
            *x /= norm;
        }
        let delta_id = live.insert_vector(&near, 80, source::DOC).unwrap();
        assert_eq!(delta_id, 80);

        let res = live.query_vector_scored(target, 16, 64, 10).unwrap();
        assert_eq!(
            res.hits[0].0, 3,
            "exact self-match in Stage-2 (row 3) must beat lower-similarity delta row 80; hits={:?}",
            &res.hits[..3]
        );
    }

    #[test]
    fn compact_delta_uses_existing_stage2_bits_not_config() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_bits = 8;
        cfg.stage2_dims = Some(256);

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();
        for i in 0..64u64 {
            let e = rand_emb(dims, 8000 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
        }
        live.build_ivf(16, 1).unwrap();
        drop(live);

        // Reopen with a mismatched config.stage2_bits (4 vs on-disk 8); compact_delta must
        // use the on-disk Stage2Store's bits rather than failing.
        cfg.stage2_bits = 4;
        let mut reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        let extra = rand_emb(dims, 8999);
        let id = reopened.insert_vector(&extra, 64, source::DOC).unwrap();
        assert_eq!(id, 64);
        reopened.compact_delta().unwrap();
        assert_eq!(reopened.stage2.as_ref().unwrap().meta().n, 65);
        let res = reopened.query_vector_scored(&extra, 16, 64, 5).unwrap();
        assert_eq!(res.hits[0].0, 64);
    }

    #[test]
    fn filtered_query_enforces_source_mask_temporal_and_wal_sync_all() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);
        cfg.wal_sync_all = true;

        let mut live = LiveIvfIndex::create_bootstrap(
            dir.path(),
            cfg.clone(),
            eden.clone(),
            test_orthogonal(dims),
        )
        .unwrap();
        assert!(live.delta.wal_sync_all());

        // 64 compacted CODE rows with timestamps 1000..1063
        let mut code_embs = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 9000 + i);
            live.insert_vector(&e, 1000 + i as u32, source::CODE)
                .unwrap();
            code_embs.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // 8 delta DOC rows with timestamps 2000..2007
        let mut doc_embs = Vec::new();
        for i in 0..8u64 {
            let e = rand_emb(dims, 9500 + i);
            live.insert_vector(&e, 2000 + i as u32, source::DOC)
                .unwrap();
            doc_embs.push(e);
        }

        // Filter to DOC only: must exclude all compacted CODE blocks (0..64).
        let doc_res = live
            .query_vector_scored_filtered(
                &doc_embs[3],
                16,
                64,
                10,
                BlockFilter {
                    time_lo: None,
                    time_hi: None,
                    source_mask: Some(source::DOC),
                },
            )
            .unwrap();
        assert!(!doc_res.hits.is_empty());
        assert_eq!(doc_res.hits[0].0, 67);
        assert!(doc_res.hits.iter().all(|&(id, _)| id >= 64));

        // Filter to temporal window [1000, 1063] + CODE: must exclude all delta CHAT rows (64..72).
        let code_res = live
            .query_vector_scored_filtered(
                &code_embs[10],
                16,
                64,
                10,
                BlockFilter {
                    time_lo: Some(1000),
                    time_hi: Some(1063),
                    source_mask: Some(source::CODE),
                },
            )
            .unwrap();
        assert!(!code_res.hits.is_empty());
        assert_eq!(code_res.hits[0].0, 10);
        assert!(code_res.hits.iter().all(|&(id, _)| id < 64));

        // Reopen with wal_sync_all=true and verify delta rows survived.
        drop(live);
        let reopened = LiveIvfIndex::open(dir.path(), cfg, eden).unwrap();
        assert!(reopened.delta.wal_sync_all());
        assert_eq!(reopened.live_count(), 72);
    }

    #[test]
    fn bootstrap_delta_rescoring_uses_exact_fp32_and_truncates_top_k() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.stage2_rerank = true;
        cfg.stage2_top_k = 5;

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
        assert!(live.stage2.is_none());
        assert_eq!(live.ivf.nlist, 0);

        // Insert 80 rows (1 sealed 64-row delta block + 16-row open delta block), including
        // fine-grained angular perturbations around query vector `q` that 4-bit prefix alone
        // cannot order exactly.
        let q = rand_emb(dims, 12_000);
        let mut corpus = Vec::with_capacity(80);
        for i in 0..76u64 {
            let e = rand_emb(dims, 12_100 + i);
            live.insert_vector(&e, i as u32, source::DOC).unwrap();
            corpus.push(e);
        }
        // Append 4 closely spaced high-similarity neighbors in the open partial delta block
        // whose differences live strictly in tail dimensions (dims 256..384).
        let tail_noise_a = rand_emb(dims, 12_901);
        let tail_noise_b = rand_emb(dims, 12_902);
        for &alpha in &[0.94_f32, 0.985, 0.96, 0.995] {
            let mut v = q.clone();
            for d in 256..dims {
                v[d] = alpha * q[d] + (1.0 - alpha) * (tail_noise_a[d] - tail_noise_b[d]) * 4.0;
            }
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            live.insert_vector(&v, 99, source::DOC).unwrap();
            corpus.push(v);
        }
        live.sync_delta().unwrap();

        let mut expected: Vec<(usize, f32)> = corpus
            .iter()
            .enumerate()
            .map(|(id, emb)| (id, crate::embed::dot(&q, emb)))
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let res = live.query_vector_scored(&q, 1, 80, 5).unwrap();
        assert_eq!(res.hits.len(), 5, "must truncate to stage2_top_k=5");
        assert!(res.stage2_ms >= 0.0);
        for (rank, &(got_id, got_sc)) in res.hits.iter().enumerate() {
            let (exp_id, exp_sc) = expected[rank];
            assert_eq!(got_id, exp_id, "rank {rank} id mismatch");
            assert!(
                (got_sc - exp_sc).abs() < 1e-5,
                "rank {rank} score {got_sc} != exact FP32 dot {exp_sc}"
            );
        }
    }

    #[test]
    fn row_predicate_filters_across_ivf_and_delta_rows() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(dims);

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
        let mut corpus = Vec::new();
        for i in 0..64u64 {
            let e = rand_emb(dims, 13_000 + i);
            live.insert_vector(&e, 100 + i as u32, source::DOC).unwrap();
            corpus.push(e);
        }
        live.build_ivf(16, 1).unwrap();

        // Add 70 delta rows (64 sealed + 6 open) so all 3 storage tiers are exercised.
        for i in 64..134u64 {
            let e = rand_emb(dims, 13_000 + i);
            live.insert_vector(&e, 100 + i as u32, source::DOC).unwrap();
            corpus.push(e);
        }

        // Query using non-matching row 0 with a small shortlist (16) and selective predicate
        // `id % 29 == 7 || id == 130` (matches IDs 7 & 36 in IVF, IDs 65, 94 & 123 in sealed
        // delta, and ID 130 in open delta).
        let q = &corpus[0];
        let pred = |id: usize| id % 29 == 7 || id == 130;
        let res = live
            .query_vector_scored_with_predicate(q, 16, 16, 10, BlockFilter::default(), Some(pred))
            .unwrap();
        assert_eq!(
            res.hits.len(),
            6,
            "all 6 matching rows across IVF + sealed delta + open delta must be returned"
        );
        let returned_ids: HashSet<usize> = res.hits.iter().map(|&(id, _)| id).collect();
        assert_eq!(returned_ids, HashSet::from([7, 36, 65, 94, 123, 130]));
        assert!(res.hits.windows(2).all(|w| w[0].1 >= w[1].1));

        // `predicate: None` must match `query_vector_scored_filtered` identically.
        let unfiltered = live
            .query_vector_scored_filtered(q, 16, 64, 10, BlockFilter::default())
            .unwrap();
        let none_pred = live
            .query_vector_scored_with_predicate(
                q,
                16,
                64,
                10,
                BlockFilter::default(),
                None::<fn(usize) -> bool>,
            )
            .unwrap();
        assert_eq!(unfiltered.hits, none_pred.hits);
    }

    #[test]
    fn prerotated_query_matches_unrotated_query_and_diagnostics_roundtrip_json() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let mut cfg = unit_cfg(dims);
        cfg.ivf_nlist = Some(16);
        cfg.ivf_nprobe = Some(16);
        cfg.stage2_rerank = true;
        cfg.stage2_dims = Some(256);

        let mut live =
            LiveIvfIndex::create_bootstrap(dir.path(), cfg, eden, test_orthogonal(dims)).unwrap();
        let mut corpus = Vec::new();
        for i in 0..80u64 {
            let e = rand_emb(dims, 14_000 + i);
            let src = if i % 2 == 0 {
                source::CODE
            } else {
                source::DOC
            };
            live.insert_vector(&e, 500 + i as u32, src).unwrap();
            corpus.push(e);
            if i == 63 {
                live.build_ivf(16, 1).unwrap();
            }
        }

        let q = &corpus[12];
        let q_rot = live.rotation.rotate_query(q);
        let filter = BlockFilter {
            time_lo: Some(500),
            time_hi: Some(590),
            source_mask: Some(source::CODE),
        };

        let unrot_none = live
            .query_vector_scored_with_predicate(q, 16, 64, 10, filter, None::<fn(usize) -> bool>)
            .unwrap();
        let prerot_none = live
            .query_prerotated_scored_with_predicate(
                &q_rot,
                16,
                64,
                10,
                filter,
                None::<fn(usize) -> bool>,
            )
            .unwrap();
        assert_eq!(unrot_none.hits, prerot_none.hits);

        let pred = |id: usize| (id & 3) == 0;
        let unrot_pred = live
            .query_vector_scored_with_predicate(q, 16, 64, 10, filter, Some(pred))
            .unwrap();
        let prerot_pred = live
            .query_prerotated_scored_with_predicate(&q_rot, 16, 64, 10, filter, Some(pred))
            .unwrap();
        assert_eq!(unrot_pred.hits, prerot_pred.hits);
        assert!(prerot_pred.hits.iter().all(|&(id, _)| (id & 3) == 0));

        // Dimension mismatch on pre-rotated query returns a clean error instead of panicking.
        assert!(live
            .query_prerotated_scored_with_predicate(
                &q_rot[..64],
                16,
                64,
                10,
                BlockFilter::default(),
                None::<fn(usize) -> bool>,
            )
            .is_err());

        // Verify `QueryDiagnostics` and `StageCeiling` serde_json round-trip.
        let mut exact: Vec<(usize, f32)> = corpus
            .iter()
            .enumerate()
            .map(|(id, e)| (id, crate::embed::dot(q, e)))
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1));
        let gt: Vec<usize> = exact.iter().take(10).map(|&(id, _)| id).collect();

        let diag = live
            .explain_query_vector(q, 16, 64, 10, BlockFilter::default(), Some(&gt))
            .unwrap();
        let json = serde_json::to_string(&diag).unwrap();
        let decoded: QueryDiagnostics = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.probed_clusters, diag.probed_clusters);
        assert_eq!(decoded.blocks_scanned, diag.blocks_scanned);
        assert_eq!(
            decoded.vectors_in_probed_clusters,
            diag.vectors_in_probed_clusters
        );
        assert_eq!(decoded.shortlist_ids, diag.shortlist_ids);
        assert_eq!(decoded.final_hits, diag.final_hits);
        let c_orig = diag.ceiling.unwrap();
        let c_dec = decoded.ceiling.unwrap();
        assert_eq!(c_dec.k, c_orig.k);
        assert_eq!(c_dec.bottleneck(), c_orig.bottleneck());
        assert!((c_dec.recall_at_k - c_orig.recall_at_k).abs() < 1e-12);
    }
}
