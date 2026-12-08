//! Live IVF index with append-only [`crate::delta::DeltaBuffer`].
//!
//! Scans main IVF clusters and the flat delta Pax ring into one [`Shortlist`],
//! with optional Stage-2 rerank. `compact_delta` assigns buffered vectors via
//! [`crate::ivf::assign_centroids_auto_batch`] and appends them into cluster slabs.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::block::{source, PaxBlock64, VECTORS_PER_BLOCK};
use crate::config::EngineConfig;
use crate::delta::{DeltaBuffer, DeltaError};
use crate::eden::EdenFit;
use crate::ivf::{
    assign_centroids_auto_batch, scan_ivf_blocks_with_clusters, IvfIndex, ASSIGN_BATCH,
};
use crate::pipeline::QueryPipeline;
use crate::quantize::encode_block_with_fit;
use crate::rotation::OrthogonalRotation;
use crate::scan::{scan_blocks_into, ScoredHit, Shortlist};
use crate::stage2::{Stage2Bits, Stage2Store};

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
    pub blocks: Vec<PaxBlock64>,
    pub ivf: IvfIndex,
    pub stage2: Option<Stage2Store>,
    pub delta: DeltaBuffer,
    pub eden: EdenFit,
    /// Mandatory orthogonal SVD rotation applied at insert and query time.
    pub rotation: OrthogonalRotation,
    /// Next corpus-row id for inserts.
    pub next_id: u64,
}

impl LiveIvfIndex {
    /// Load IVF (`blocks.bin` + `ivf.json`), mandatory `rotation.f32`, optional `stage2.bin`,
    /// and delta under `dir`.
    pub fn open(
        dir: impl AsRef<Path>,
        config: EngineConfig,
        eden: EdenFit,
    ) -> Result<Self, LiveIvfError> {
        let dir = dir.as_ref().to_path_buf();
        let (blocks, mut ivf) = if dir.join("ivf.json").exists() {
            crate::ivf::load_ivf_index(&dir)?
        } else {
            (
                Vec::new(),
                IvfIndex::empty(config.embed_dims.max(crate::ivf::MRL_CENTROID_DIMS)),
            )
        };
        ivf.ensure_mrl_prefix();
        let dims = if ivf.cluster_dims > 0 {
            ivf.cluster_dims
        } else {
            config.embed_dims
        };
        let stage2 = if config.stage2_rerank {
            let p = dir.join("stage2.bin");
            if p.exists() {
                let s2 = Stage2Store::open_with_mode(
                    p,
                    config.stage2_io_mode,
                    config.stage2_auto_mmap_bytes,
                )?;
                if s2.meta().quant_mode.residual_encoding() {
                    return Err(LiveIvfError::Msg(format!(
                        "LiveIvfIndex does not support residual Stage-2 mode {:?} (requires full-width Stage-2 such as Int8/Full4Bit)",
                        s2.meta().quant_mode
                    )));
                }
                Some(s2)
            } else {
                None
            }
        } else {
            None
        };
        let delta = DeltaBuffer::open_or_create(dir.join("delta"), dims, Some(eden.clone()))?;
        let rotation = match OrthogonalRotation::load_dir(&dir)? {
            Some(rot) => {
                if rot.rows() != dims {
                    return Err(LiveIvfError::Msg(format!(
                        "rotation rows {} != index dims {}",
                        rot.rows(),
                        dims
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
            .row_perm
            .iter()
            .copied()
            .filter(|&r| r != u32::MAX)
            .map(|r| r as u64 + 1)
            .max()
            .unwrap_or(0)
            .max(delta.live_rows().0.iter().map(|x| x + 1).max().unwrap_or(0));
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
        let delta = DeltaBuffer::create(dir.join("delta"), dims, Some(eden.clone()))?;
        let ivf = IvfIndex::empty(dims);
        crate::ivf::save_ivf_index(&dir, &[], &ivf)?;
        Ok(Self {
            dir,
            config,
            dims,
            blocks: Vec::new(),
            ivf,
            stage2: None,
            delta,
            eden,
            rotation,
            next_id: 0,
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

    pub fn live_count(&self) -> usize {
        let main = self.ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count();
        main + self.delta.len()
    }

    /// Insert a precomputed embedding (TTFQ path — excludes text embedding time).
    pub fn insert_vector(
        &mut self,
        emb: &[f32],
        timestamp: u32,
        source_mask: u32,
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
        let id = self.next_id;
        self.next_id += 1;
        let src = if source_mask == 0 {
            source::DOC
        } else {
            source_mask
        };
        self.delta.append(id, &emb_rot, timestamp, src)?;
        // Keep Stage-2 contiguous for ids that continue from `meta.n`.
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_mut() {
                if id == s2.meta().n as u64 {
                    let bits = Stage2Bits::from_u8(self.config.stage2_bits).ok_or_else(|| {
                        LiveIvfError::Msg(format!("bad stage2 bits {}", self.config.stage2_bits))
                    })?;
                    s2.append_rows(|_| emb_rot.as_slice(), 1, bits)?;
                }
            }
        }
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

    pub fn tombstone(&mut self, id: u64) -> Result<bool, LiveIvfError> {
        if self.delta.tombstone(id)? {
            return Ok(true);
        }
        let mut found = false;
        for (packed, rid) in self.ivf.row_perm.iter_mut().enumerate() {
            if *rid as u64 == id {
                *rid = u32::MAX;
                let bi = packed / VECTORS_PER_BLOCK;
                let slot = packed % VECTORS_PER_BLOCK;
                if let Some(b) = self.blocks.get_mut(bi) {
                    b.set_tombstone(slot);
                }
                found = true;
            }
        }
        Ok(found)
    }

    /// Scan IVF + delta; optional Stage-2; return corpus ids + timers.
    pub fn query_vector(
        &self,
        query: &[f32],
        nprobe: usize,
        shortlist_cand: usize,
    ) -> Result<QueryVectorResult, LiveIvfError> {
        let q_rot = self.rotation.rotate_query(query);
        let query: &[f32] = &q_rot;
        let mut cfg = self.config.clone();
        cfg.shortlist_cand = shortlist_cand;
        let pipe = QueryPipeline::with_eden(&cfg, &self.eden);
        let plan = pipe.build_plan(query);

        // Scan timer matches retrieval-bench: excludes plan build, includes centroid select.
        let t_scan = Instant::now();
        let (ids, centroid_ms) = if self.delta.is_empty() {
            // Fast path: identical to retrieval-bench IVF scan (no shortlist merge).
            if self.ivf.nlist > 0 && !self.blocks.is_empty() {
                let (clusters, centroid_ms) = self.ivf.select_clusters_timed(query, nprobe);
                let hits =
                    scan_ivf_blocks_with_clusters(&self.blocks, &plan, &cfg, &self.ivf, &clusters);
                (self.ivf.remap_hits(&hits), centroid_ms)
            } else {
                (Vec::new(), 0.0)
            }
        } else {
            let mut shortlist = Shortlist::new(shortlist_cand);
            let centroid_ms = if self.ivf.nlist > 0 && !self.blocks.is_empty() {
                let (clusters, centroid_ms) = self.ivf.select_clusters_timed(query, nprobe);
                for h in
                    scan_ivf_blocks_with_clusters(&self.blocks, &plan, &cfg, &self.ivf, &clusters)
                {
                    shortlist.push(h);
                }
                centroid_ms
            } else {
                0.0
            };
            let delta_blocks = self.delta.query_blocks();
            let delta_id_map = self.delta.query_id_map();
            let delta_base = self.blocks.len() as u32;
            let mut delta_sl = Shortlist::new(shortlist_cand);
            scan_blocks_into(&delta_blocks, &plan, &cfg, &mut delta_sl, None, None);
            for h in delta_sl.into_sorted() {
                shortlist.push(ScoredHit {
                    id: crate::block::VectorId::new(delta_base + h.id.block, h.id.slot),
                    score: h.score,
                    prefix_ip: h.prefix_ip,
                });
            }
            let scanned = shortlist.into_sorted();
            let mut ids = Vec::with_capacity(scanned.len());
            for h in &scanned {
                if h.id.block >= delta_base {
                    let local = (h.id.block - delta_base) as usize;
                    let packed = local * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&id) = delta_id_map.get(packed) {
                        if id != u64::MAX {
                            ids.push(id as usize);
                        }
                    }
                } else {
                    let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                    if let Some(&r) = self.ivf.row_perm.get(packed) {
                        if r != u32::MAX {
                            ids.push(r as usize);
                        }
                    }
                }
            }
            (ids, centroid_ms)
        };
        let scan_ms = t_scan.elapsed().as_secs_f64() * 1000.0;

        let mut ids = ids;
        let mut stage2_ms = 0.0;
        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_ref() {
                if s2.meta().quant_mode.residual_encoding() {
                    return Err(LiveIvfError::Msg(format!(
                        "LiveIvfIndex does not support residual Stage-2 mode {:?}",
                        s2.meta().quant_mode
                    )));
                }
                let t1 = Instant::now();
                let n_s2 = s2.meta().n;
                // Rows beyond Stage-2 (fresh delta inserts) keep scan order and
                // are merged back after quantized refine of in-range ids.
                let mut pending_new: Vec<usize> = Vec::new();
                let mut in_range: Vec<usize> = Vec::with_capacity(ids.len());
                for &id in &ids {
                    if id < n_s2 {
                        in_range.push(id);
                    } else {
                        pending_new.push(id);
                    }
                }
                let top = s2.rerank_top_k(query, &in_range, self.config.stage2_top_k);
                stage2_ms = t1.elapsed().as_secs_f64() * 1000.0;
                ids = top.into_iter().map(|(i, _)| i).collect();
                // Fresh delta ids first so TTFQ visibility is immediate.
                if !pending_new.is_empty() {
                    pending_new.append(&mut ids);
                    ids = pending_new;
                }
            }
        }

        Ok(QueryVectorResult {
            ids,
            scan_ms,
            stage2_ms,
            centroid_ms,
        })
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
        let (ids, embs) = self.delta.live_rows();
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
        let (blocks, ivf) = crate::ivf::encode_ivf_packed(
            &encoder,
            |i| &embs[i * d..(i + 1) * d],
            n,
            nlist,
            d,
            seed,
            source::DOC,
        );
        // Remap row_perm to corpus ids (encode_ivf_packed uses 0..n indices).
        let mut remapped = ivf;
        for slot in remapped.row_perm.iter_mut() {
            if *slot != u32::MAX {
                *slot = ids[*slot as usize] as u32;
            }
        }
        self.blocks = blocks;
        self.ivf = remapped;
        self.delta.clear_atomic()?;
        // Optional stage2 rebuild for contiguous ids.
        if self.config.stage2_rerank {
            let bits = Stage2Bits::from_u8(self.config.stage2_bits).ok_or_else(|| {
                LiveIvfError::Msg(format!("bad stage2 bits {}", self.config.stage2_bits))
            })?;
            // Rebuild in corpus-id order only if ids are dense 0..n.
            if ids.iter().enumerate().all(|(i, &id)| id == i as u64) {
                let path = self.dir.join("stage2.bin");
                let s2_dims = self.config.resolve_stage2_dims(&self.rotation);
                let store = Stage2Store::build_from_f32_with_dims(
                    &path,
                    |i| &embs[i * d..(i + 1) * d],
                    n,
                    d,
                    Some(s2_dims),
                    self.config.stage2_quant_mode,
                    bits,
                )?;
                self.stage2 = Some(store);
            }
        }
        self.save_main()?;
        Ok(())
    }

    /// Promote delta into main IVF clusters (+ Stage-2 append).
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
        let (ids, embs) = self.delta.live_rows();
        if ids.is_empty() {
            self.delta.clear_atomic()?;
            return Ok(CompactStats {
                n_compacted: 0,
                secs: 0.0,
            });
        }
        let n = ids.len();
        let d = self.dims;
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
                    refs.push(&embs[ji * d..(ji + 1) * d]);
                    ts.push(ids[ji] as u32);
                    src.push(source::DOC);
                    slot_rows[s] = ids[ji] as u32;
                }
                let mut block = encode_block_with_fit(&refs, &ts, &src, d, Some(&self.eden));
                block.header.coarse_cluster_id = c as u16;
                block.recompute_crc();
                self.blocks.push(block);
                self.ivf.row_perm.extend_from_slice(&slot_rows);
            }
        }

        self.repack_blocks_by_cluster();

        if self.config.stage2_rerank {
            if let Some(s2) = self.stage2.as_mut() {
                let bits = Stage2Bits::from_u8(self.config.stage2_bits).ok_or_else(|| {
                    LiveIvfError::Msg(format!("bad stage2 bits {}", self.config.stage2_bits))
                })?;
                // Append only works when new ids continue from s2.meta.n.
                let expected_start = s2.meta().n as u64;
                if ids
                    .iter()
                    .enumerate()
                    .all(|(i, &id)| id == expected_start + i as u64)
                {
                    s2.append_rows(|i| &embs[i * d..(i + 1) * d], n, bits)?;
                } else {
                    // Fall back: leave stage2 short (new ids unscored → filtered out).
                    // Caller should rebuild stage2 for full parity when ids are sparse.
                }
            }
        }

        self.delta.clear_atomic()?;
        self.save_main()?;
        Ok(CompactStats {
            n_compacted: n,
            secs: t0.elapsed().as_secs_f64(),
        })
    }

    fn repack_blocks_by_cluster(&mut self) {
        let nlist = self.ivf.nlist;
        let mut buckets: Vec<Vec<(PaxBlock64, [u32; VECTORS_PER_BLOCK])>> = vec![Vec::new(); nlist];
        for (bi, block) in self.blocks.iter().enumerate() {
            let c = block.header.coarse_cluster_id as usize;
            if c >= nlist {
                continue;
            }
            let mut slots = [u32::MAX; VECTORS_PER_BLOCK];
            let base = bi * VECTORS_PER_BLOCK;
            for s in 0..VECTORS_PER_BLOCK {
                if let Some(&r) = self.ivf.row_perm.get(base + s) {
                    slots[s] = r;
                }
            }
            buckets[c].push((*block, slots));
        }
        let mut new_blocks = Vec::new();
        let mut new_perm = Vec::new();
        let mut ranges = Vec::with_capacity(nlist);
        for bucket in buckets {
            let start = new_blocks.len() as u32;
            for (b, slots) in bucket {
                new_blocks.push(b);
                new_perm.extend_from_slice(&slots);
            }
            ranges.push((start, new_blocks.len() as u32));
        }
        self.blocks = new_blocks;
        self.ivf.row_perm = new_perm;
        self.ivf.cluster_ranges = ranges;
    }

    pub fn save_main(&self) -> Result<(), LiveIvfError> {
        crate::ivf::save_ivf_index(&self.dir, &self.blocks, &self.ivf)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct QueryVectorResult {
    pub ids: Vec<usize>,
    pub scan_ms: f64,
    pub stage2_ms: f64,
    pub centroid_ms: f64,
}

#[derive(Debug, Clone)]
pub struct CompactStats {
    pub n_compacted: usize,
    pub secs: f64,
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
    fn open_rejects_residual_stage2_mode() {
        let dir = tempdir().unwrap();
        let dims = 384;
        let eden = EdenFit::default_prefix(1);
        let rot = test_orthogonal(dims);
        {
            let mut live =
                LiveIvfIndex::create_bootstrap(dir.path(), unit_cfg(dims), eden.clone(), rot)
                    .unwrap();
            let emb = rand_emb(dims, 11);
            live.insert_vector(&emb, 0, 0).unwrap();
        }
        // Write a Residual4Bit stage2.bin into the index directory.
        let rows: Vec<Vec<f32>> = (0..4).map(|i| rand_emb(dims, i + 1)).collect();
        Stage2Store::build_from_f32_quant(
            dir.path().join("stage2.bin"),
            |i| rows[i].as_slice(),
            rows.len(),
            dims,
            crate::stage2::Stage2QuantMode::Residual4Bit,
        )
        .unwrap();

        let mut cfg = unit_cfg(dims);
        cfg.stage2_rerank = true;
        let err = LiveIvfIndex::open(dir.path(), cfg, eden)
            .err()
            .expect("LiveIvfIndex::open must reject Residual4Bit Stage-2");
        assert!(
            err.to_string().contains("residual Stage-2"),
            "unexpected error: {err}"
        );
    }
}
