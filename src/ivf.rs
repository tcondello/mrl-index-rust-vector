//! IVF coarse centroid routing over [`crate::block::BlockHeader::coarse_cluster_id`].
//!
//! **Mandatory MRL layout:** every IVF build requires `cluster_dims >= 64` and
//! maintains a contiguous `nlist × 64` centroid-prefix table beside the full
//! `nlist × D` matrix. Assignment and (when `nlist > 256`) query routing use a
//! two-stage MRL cascade:
//!
//! 1. **Stage A (64-d):** score against all prefixes via `matrixmultiply::sgemm`
//! 2. **Stage B (full D):** refine only the top-`M` candidates at full width
//!
//! When `nlist > `[`OMEANS_NLIST_THRESHOLD`], assignment and query routing
//! upgrade to **o-means** three-stage filtering:
//!
//! 1. **Stage A (coarse cells, 64-d):** score `n_coarse` cells, keep top
//!    `probe_cells` (default 16)
//! 2. **Stage B (fine centroids, 64-d):** score only member centroids inside
//!    those cells, keep top `M = 64`
//! 3. **Stage C (exact refine, full D):** identical to the flat MRL Stage B
//!
//! Pass-1 training is pure-Rust **e-means** (arXiv:2611.09501): mini-batch EMA
//! updates with cosine-annealed step, dead-cluster revival, and last-epoch-mean
//! finalization. Peak build RSS stays under 4 GiB by streaming batches (no full
//! distance matrix).

use rand::seq::SliceRandom;
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use std::fs::{self, File};
use std::io::{Read, Write};
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::time::Instant;

use crate::block::{PaxBlock64, BLOCK_BYTES, VECTORS_PER_BLOCK};
use crate::config::{EngineConfig, SlabResidency};
use crate::encoder::Encoder;
use crate::scan::{QueryPlan, ScoredHit, Shortlist};

/// Mandatory MRL centroid-prefix width (always scored in Stage A).
pub const MRL_CENTROID_DIMS: usize = 64;
/// Default Stage-A/B assign batch size (SGEMM left dimension).
pub const ASSIGN_BATCH: usize = 256;
/// Full-dim refine shortlist size during assignment.
pub const ASSIGN_REFINE_M: usize = 64;
/// Default e-means epochs.
pub const EMEANS_EPOCHS: usize = 3;
/// Query-time two-stage gate: below this, score full-dim against all centroids.
pub const QUERY_TWOSTAGE_NLIST: usize = 256;
/// Enable o-means two-level assignment when `nlist` exceeds this.
pub const OMEANS_NLIST_THRESHOLD: usize = 2048;
/// Default coarse cells probed in o-means Stage A (~128 centroids/cell × 16).
pub const OMEANS_PROBE_CELLS: usize = 16;
/// Target fine centroids per coarse cell (`n_coarse = nlist / this`).
pub const OMEANS_CENTROIDS_PER_CELL: usize = 128;
/// Refresh coarse-cell grouping every N mini-batches during e-means.
pub const OMEANS_REFRESH_EVERY: usize = 10;
/// Few-iteration 64-d k-means for coarse cell centroids.
const OMEANS_COARSE_ITERS: usize = 5;

/// Coarse-cell grouping over 64-d MRL centroid prefixes for o-means routing.
///
/// Layout: contiguous `n_coarse × 64` cell centroids + CSR member centroid ids,
/// plus a CSR-ordered packed copy of fine MRL prefixes for gather-free Stage B.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OMeansCoarse {
    pub n_coarse: usize,
    /// Row-major `n_coarse × 64` L2-normalized coarse-cell centroids.
    pub coarse_centroids: Vec<f32>,
    /// CSR offsets into [`Self::cell_members`] (`len = n_coarse + 1`).
    pub cell_offsets: Vec<u32>,
    /// Packed fine-centroid ids per coarse cell.
    pub cell_members: Vec<u16>,
    /// Fine MRL prefixes in CSR member order (`nlist × 64`) for Stage B SGEMM.
    #[serde(default)]
    pub members_mrl: Vec<f32>,
}

impl OMeansCoarse {
    pub fn is_valid(&self, nlist: usize) -> bool {
        self.n_coarse > 0
            && self.coarse_centroids.len() == self.n_coarse * MRL_CENTROID_DIMS
            && self.cell_offsets.len() == self.n_coarse + 1
            && self.cell_members.len() == nlist
            && self.cell_offsets.last().copied().unwrap_or(0) as usize == nlist
            && (self.members_mrl.is_empty() || self.members_mrl.len() == nlist * MRL_CENTROID_DIMS)
    }

    #[inline]
    pub fn cell_members(&self, cell: usize) -> &[u16] {
        let lo = self.cell_offsets[cell] as usize;
        let hi = self.cell_offsets[cell + 1] as usize;
        &self.cell_members[lo..hi]
    }

    #[inline]
    pub fn cell_members_mrl(&self, cell: usize) -> &[f32] {
        let lo = self.cell_offsets[cell] as usize;
        let hi = self.cell_offsets[cell + 1] as usize;
        &self.members_mrl[lo * MRL_CENTROID_DIMS..hi * MRL_CENTROID_DIMS]
    }
}

/// Persisted / in-memory IVF routing table for a packed PaxBlock slab.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvfIndex {
    pub nlist: usize,
    pub cluster_dims: usize,
    /// Row-major `nlist × cluster_dims` L2-normalized centroids (full width).
    pub centroids: Vec<f32>,
    /// Contiguous cache-hot `nlist × 64` MRL prefixes (L2-normalized on 64-d).
    #[serde(default)]
    pub centroids_mrl: Vec<f32>,
    /// Per-cluster `[start_block, end_block)` ranges into the packed slab.
    pub cluster_ranges: Vec<(u32, u32)>,
    /// `packed_row → original corpus row` (length = n_vectors).
    pub row_perm: Vec<u32>,
    /// Per-cluster max ‖x − c‖ on the clustering subspace.
    pub cluster_radius: Vec<f32>,
    /// Pass-1 (e-means) wall time in seconds (0 when loaded from cache).
    #[serde(default)]
    pub pass1_secs: f64,
    /// Mean active vectors per packed PaxBlock64 after encode.
    #[serde(default)]
    pub active_per_block: f64,
    /// o-means coarse cells (present when `nlist > `[`OMEANS_NLIST_THRESHOLD`]).
    #[serde(default)]
    pub omeans: Option<OMeansCoarse>,
    /// High-water mark for monotonically allocated corpus IDs (including tombstoned IDs).
    #[serde(default)]
    pub next_id: u64,
}

/// Maximum supported embedding dimensionality for untrusted index loading (`16,384`).
pub const MAX_EMBED_DIMS: usize = 16_384;
/// Maximum supported IVF `nlist` for untrusted index loading (`1,048,576`).
pub const MAX_IVF_NLIST: usize = 1_048_576;

impl IvfIndex {
    /// Empty (0-centroid) routing table for flat delta-only bootstrap indexes.
    pub fn empty(cluster_dims: usize) -> Self {
        Self {
            nlist: 0,
            cluster_dims,
            centroids: Vec::new(),
            centroids_mrl: Vec::new(),
            cluster_ranges: Vec::new(),
            row_perm: Vec::new(),
            cluster_radius: Vec::new(),
            pass1_secs: 0.0,
            active_per_block: 0.0,
            omeans: None,
            next_id: 0,
        }
    }

    /// Validate internal invariants of `ivf.json` against `n_blocks` from `blocks.bin`
    /// before allocating `centroids_mrl` or indexing into `blocks` / `row_perm`.
    pub fn validate_against_blocks(&self, n_blocks: usize) -> std::io::Result<()> {
        let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        if self.nlist > MAX_IVF_NLIST {
            return Err(bad(format!(
                "ivf nlist {} exceeds maximum allowed {}",
                self.nlist, MAX_IVF_NLIST
            )));
        }
        if self.nlist > 0 {
            if self.cluster_dims < MRL_CENTROID_DIMS || self.cluster_dims > MAX_EMBED_DIMS {
                return Err(bad(format!(
                    "ivf cluster_dims {} out of allowed bounds [{}, {}]",
                    self.cluster_dims, MRL_CENTROID_DIMS, MAX_EMBED_DIMS
                )));
            }
            let expected_centroids = self
                .nlist
                .checked_mul(self.cluster_dims)
                .ok_or_else(|| bad("ivf nlist * cluster_dims overflow".into()))?;
            if self.centroids.len() != expected_centroids {
                return Err(bad(format!(
                    "ivf centroids len {} != nlist ({}) * cluster_dims ({}) = {}",
                    self.centroids.len(),
                    self.nlist,
                    self.cluster_dims,
                    expected_centroids
                )));
            }
            if !self.centroids_mrl.is_empty() {
                let expected_mrl = self
                    .nlist
                    .checked_mul(MRL_CENTROID_DIMS)
                    .ok_or_else(|| bad("ivf centroids_mrl size overflow".into()))?;
                if self.centroids_mrl.len() != expected_mrl {
                    return Err(bad(format!(
                        "ivf centroids_mrl len {} != expected {}",
                        self.centroids_mrl.len(),
                        expected_mrl
                    )));
                }
            }
            if self.cluster_ranges.len() != self.nlist {
                return Err(bad(format!(
                    "ivf cluster_ranges len {} != nlist {}",
                    self.cluster_ranges.len(),
                    self.nlist
                )));
            }
            for (c, &(lo, hi)) in self.cluster_ranges.iter().enumerate() {
                if lo > hi || (hi as usize) > n_blocks {
                    return Err(bad(format!(
                        "ivf cluster_ranges[{c}] = ({lo}, {hi}) out of bounds for n_blocks={n_blocks}"
                    )));
                }
            }
        } else if self.cluster_dims > MAX_EMBED_DIMS {
            return Err(bad(format!(
                "ivf cluster_dims {} exceeds maximum allowed {}",
                self.cluster_dims, MAX_EMBED_DIMS
            )));
        }
        let expected_perm = n_blocks
            .checked_mul(VECTORS_PER_BLOCK)
            .ok_or_else(|| bad("ivf row_perm size overflow".into()))?;
        if n_blocks > 0 && self.row_perm.len() != expected_perm {
            return Err(bad(format!(
                "ivf row_perm len {} != n_blocks ({n_blocks}) * {VECTORS_PER_BLOCK} ({expected_perm})",
                self.row_perm.len()
            )));
        }
        Ok(())
    }

    /// Fallible version of [`Self::ensure_mrl_prefix`] for untrusted index loading.
    pub fn try_ensure_mrl_prefix(&mut self) -> std::io::Result<()> {
        if self.nlist == 0 {
            self.centroids_mrl.clear();
            return Ok(());
        }
        if self.cluster_dims < MRL_CENTROID_DIMS || self.cluster_dims > MAX_EMBED_DIMS {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "IVF cluster_dims {} out of allowed bounds [{}, {}]",
                    self.cluster_dims, MRL_CENTROID_DIMS, MAX_EMBED_DIMS
                ),
            ));
        }
        let expected_centroids = self.nlist.checked_mul(self.cluster_dims).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "IVF nlist * cluster_dims overflow",
            )
        })?;
        if self.centroids.len() != expected_centroids {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "IVF centroids len {} != expected {}",
                    self.centroids.len(),
                    expected_centroids
                ),
            ));
        }
        if self.centroids_mrl.len() == self.nlist * MRL_CENTROID_DIMS {
            return Ok(());
        }
        self.centroids_mrl = extract_mrl_prefixes(&self.centroids, self.nlist, self.cluster_dims);
        Ok(())
    }

    /// Rebuild `centroids_mrl` from the leading 64 dims of `centroids` if missing.
    pub fn ensure_mrl_prefix(&mut self) {
        self.try_ensure_mrl_prefix()
            .expect("invalid IvfIndex dimensions in ensure_mrl_prefix");
    }

    /// Build / refresh o-means coarse cells when `nlist` exceeds `OMEANS_NLIST_THRESHOLD`.
    pub fn ensure_omeans(&mut self, seed: u64) {
        self.ensure_omeans_with_threshold(seed, OMEANS_NLIST_THRESHOLD);
    }

    /// Build / refresh o-means coarse cells when `nlist` exceeds `threshold`.
    pub fn ensure_omeans_with_threshold(&mut self, seed: u64, threshold: usize) {
        if self.nlist <= threshold {
            self.omeans = None;
            return;
        }
        self.ensure_mrl_prefix();
        if self.omeans.as_ref().is_some_and(|c| c.is_valid(self.nlist)) {
            return;
        }
        self.omeans = Some(build_omeans_coarse(&self.centroids_mrl, self.nlist, seed));
    }

    /// Whether query/assign should use the o-means coarse-cell filter.
    pub fn uses_omeans(&self) -> bool {
        self.omeans.as_ref().is_some_and(|c| c.is_valid(self.nlist))
    }

    pub fn nprobe_clamped(&self, nprobe: usize) -> usize {
        if self.nlist == 0 {
            return 0;
        }
        nprobe.clamp(1, self.nlist)
    }

    /// Rank centroids by inner product with the query; return top-`nprobe` ids.
    pub fn select_clusters(&self, query: &[f32], nprobe: usize) -> Vec<usize> {
        self.select_clusters_timed(query, nprobe).0
    }

    /// Like [`Self::select_clusters`], also returning wall time in milliseconds.
    ///
    /// When `nlist > `[`OMEANS_NLIST_THRESHOLD`] and coarse cells are present,
    /// uses the three-stage o-means cascade. Otherwise when `nlist > 256`,
    /// scores all centroids on the 64-d MRL prefix first, then refines the top
    /// `M = (nprobe * 4).clamp(256, nlist)` at full width.
    pub fn select_clusters_timed(&self, query: &[f32], nprobe: usize) -> (Vec<usize>, f64) {
        self.select_clusters_timed_with_probe(query, nprobe, OMEANS_PROBE_CELLS)
    }

    /// Like [`Self::select_clusters_timed`], honoring a caller-specified `omeans_probe_cells`.
    pub fn select_clusters_timed_with_probe(
        &self,
        query: &[f32],
        nprobe: usize,
        omeans_probe_cells: usize,
    ) -> (Vec<usize>, f64) {
        let t0 = Instant::now();
        if self.nlist == 0 {
            return (Vec::new(), t0.elapsed().as_secs_f64() * 1000.0);
        }
        let nprobe = self.nprobe_clamped(nprobe);
        let d = self.cluster_dims.min(query.len());
        assert!(
            d >= MRL_CENTROID_DIMS,
            "query/cluster dims {d} < mandatory MRL {MRL_CENTROID_DIMS}"
        );
        let mrl = if self.centroids_mrl.len() == self.nlist * MRL_CENTROID_DIMS {
            &self.centroids_mrl
        } else {
            // Fallback for legacy ivf.json without prefixes.
            return self.select_clusters_full_only(query, nprobe, t0);
        };

        let m_lo = 256usize.min(self.nlist);
        let m_refine = (nprobe.saturating_mul(4)).clamp(m_lo, self.nlist);
        let ids = if self.uses_omeans() {
            let coarse = self.omeans.as_ref().unwrap();
            select_clusters_omeans(
                query,
                self.cluster_dims,
                d,
                &self.centroids,
                mrl,
                coarse,
                nprobe,
                m_refine,
                omeans_probe_cells.max(1),
            )
        } else if self.nlist > QUERY_TWOSTAGE_NLIST && m_refine * 2 < self.nlist {
            // Flat two-stage when the refine shortlist is a proper subset of nlist.
            let mut coarse = score_mrl_prefix_all(query, mrl, self.nlist);
            let k = m_refine.min(coarse.len());
            if k < coarse.len() {
                coarse.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                coarse.truncate(k);
            }
            let stride = self.cluster_dims;
            let mut refined: Vec<(f32, usize)> = coarse
                .into_iter()
                .map(|(_, c)| {
                    let ip = dot_full(query, &self.centroids[c * stride..c * stride + d], d);
                    (ip, c)
                })
                .collect();
            let k2 = nprobe.min(refined.len());
            if k2 < refined.len() {
                refined.select_nth_unstable_by(k2, |a, b| b.0.total_cmp(&a.0));
                refined.truncate(k2);
            }
            refined.sort_by(|a, b| b.0.total_cmp(&a.0));
            refined.into_iter().map(|(_, c)| c).collect()
        } else {
            self.select_top_full(query, nprobe, d)
        };
        (ids, t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn select_clusters_full_only(
        &self,
        query: &[f32],
        nprobe: usize,
        t0: Instant,
    ) -> (Vec<usize>, f64) {
        let d = self.cluster_dims.min(query.len());
        let ids = self.select_top_full(query, nprobe, d);
        (ids, t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn select_top_full(&self, query: &[f32], nprobe: usize, d: usize) -> Vec<usize> {
        let stride = self.cluster_dims;
        let mut scores: Vec<(f32, usize)> = (0..self.nlist)
            .into_par_iter()
            .map(|c| {
                let ip = dot_full(query, &self.centroids[c * stride..c * stride + d], d);
                (ip, c)
            })
            .collect();
        let k = nprobe.min(scores.len());
        if k < scores.len() {
            scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            scores.truncate(k);
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        scores.into_iter().map(|(_, c)| c).collect()
    }

    /// Map packed scan hits back to original corpus row ids.
    pub fn remap_hits(&self, hits: &[ScoredHit]) -> Vec<usize> {
        hits.iter()
            .filter(|h| h.id.block != u32::MAX)
            .filter_map(|h| {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                self.row_perm
                    .get(packed)
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .map(|r| r as usize)
            })
            .collect()
    }

    /// Like [`Self::remap_hits`], preserving Stage-1 `prefix_ip` for residual Stage-2.
    pub fn remap_hits_with_prefix(&self, hits: &[ScoredHit]) -> Vec<(usize, f32)> {
        hits.iter()
            .filter(|h| h.id.block != u32::MAX)
            .filter_map(|h| {
                let packed = h.id.block as usize * VECTORS_PER_BLOCK + h.id.slot as usize;
                self.row_perm
                    .get(packed)
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .map(|r| (r as usize, h.prefix_ip))
            })
            .collect()
    }

    /// Per-cluster live vector counts (non-tombstone slots).
    pub fn cluster_vec_counts(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.nlist];
        for (c, &(lo, hi)) in self.cluster_ranges.iter().enumerate() {
            let mut n = 0u32;
            for bi in lo..hi {
                let base = bi as usize * VECTORS_PER_BLOCK;
                for s in 0..VECTORS_PER_BLOCK {
                    if self.row_perm.get(base + s).copied().unwrap_or(u32::MAX) != u32::MAX {
                        n += 1;
                    }
                }
            }
            counts[c] = n;
        }
        counts
    }
}

/// Scan only the probed IVF cluster block ranges into a shared shortlist.
pub fn scan_ivf_blocks(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    ivf: &IvfIndex,
    nprobe: usize,
    query: &[f32],
) -> Vec<ScoredHit> {
    let clusters = ivf.select_clusters(query, nprobe);
    scan_ivf_blocks_with_clusters(blocks, plan, cfg, ivf, &clusters)
}

/// Scan using a precomputed cluster list (avoids double centroid scoring).
pub fn scan_ivf_blocks_with_clusters(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    ivf: &IvfIndex,
    clusters: &[usize],
) -> Vec<ScoredHit> {
    scan_ivf_blocks_with_clusters_filtered(
        blocks,
        plan,
        cfg,
        ivf,
        clusters,
        crate::scan::BlockFilter::default(),
    )
}

/// Scan using a precomputed cluster list with optional temporal and `source_mask` pruning.
pub fn scan_ivf_blocks_with_clusters_filtered(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    ivf: &IvfIndex,
    clusters: &[usize],
    filter: crate::scan::BlockFilter,
) -> Vec<ScoredHit> {
    scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        ivf,
        clusters,
        filter,
    )
}

/// Scan using a precomputed cluster list and a `Copy` [`crate::config::ScanConfig`].
pub(crate) fn scan_ivf_blocks_with_clusters_filtered_with_scan_cfg(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    scan: crate::config::ScanConfig,
    ivf: &IvfIndex,
    clusters: &[usize],
    filter: crate::scan::BlockFilter,
) -> Vec<ScoredHit> {
    let n_ranges = ivf.cluster_ranges.len();
    let mut shortlist = Shortlist::new(scan.shortlist_cand);
    if n_ranges == 0 || clusters.is_empty() {
        return shortlist.into_sorted();
    }

    // Stack bitset avoids a 4–16 KiB per-query heap allocation for all standard nlist <= 16_384.
    const STACK_WORDS: usize = 256; // 16,384 bits
    let mut stack_seen = [0u64; STACK_WORDS];
    let mut heap_seen: Vec<u64> = if n_ranges > STACK_WORDS * 64 {
        vec![0u64; n_ranges.div_ceil(64)]
    } else {
        Vec::new()
    };
    let seen_words: &mut [u64] = if heap_seen.is_empty() {
        &mut stack_seen
    } else {
        &mut heap_seen
    };

    let n_threads = rayon::current_num_threads();
    if n_threads <= 1 {
        // Zero-allocation 1T fast path: iterate cluster block ranges directly without
        // materializing an intermediate `idxs: Vec<usize>`.
        for &c in clusters {
            if c >= n_ranges {
                continue;
            }
            let word = &mut seen_words[c >> 6];
            let bit = 1u64 << (c & 63);
            if (*word & bit) != 0 {
                continue;
            }
            *word |= bit;
            let (lo, hi) = ivf.cluster_ranges[c];
            if lo >= hi {
                continue;
            }
            let lo_i = lo as usize;
            let hi_i = (hi as usize).min(blocks.len());
            for bi in lo_i..hi_i {
                if bi + 1 < hi_i {
                    crate::scan::prefetch_block(&blocks[bi + 1]);
                }
                crate::scan::scan_block_filtered_with_scan_cfg(
                    &blocks[bi],
                    bi as u32,
                    plan,
                    scan,
                    &mut shortlist,
                    filter,
                    None,
                );
            }
        }
        return shortlist.into_sorted();
    }

    // Preserve closest-centroid-first order so `Shortlist::threshold()` rises
    // within the first few clusters; deduplicate clusters without sorting blocks.
    let mut idxs: Vec<usize> = Vec::with_capacity(clusters.len() * 24);
    for &c in clusters {
        if c >= n_ranges {
            continue;
        }
        let word = &mut seen_words[c >> 6];
        let bit = 1u64 << (c & 63);
        if (*word & bit) != 0 {
            continue;
        }
        *word |= bit;
        let (lo, hi) = ivf.cluster_ranges[c];
        if lo >= hi {
            continue;
        }
        let lo_i = lo as usize;
        let hi_i = (hi as usize).min(blocks.len());
        idxs.extend(lo_i..hi_i);
    }

    if idxs.is_empty() {
        return shortlist.into_sorted();
    }
    if idxs.len() <= 64 {
        for (i, &bi) in idxs.iter().enumerate() {
            if let Some(&next) = idxs.get(i + 1) {
                crate::scan::prefetch_block(&blocks[next]);
            }
            crate::scan::scan_block_filtered_with_scan_cfg(
                &blocks[bi],
                bi as u32,
                plan,
                scan,
                &mut shortlist,
                filter,
                None,
            );
        }
        return shortlist.into_sorted();
    }

    // Warm up `tau` on the closest-centroid blocks before sharding across threads.
    let warmup = (scan.shortlist_cand / VECTORS_PER_BLOCK)
        .clamp(4, 16)
        .min(idxs.len());
    let (head, tail) = idxs.split_at(warmup);
    for (i, &bi) in head.iter().enumerate() {
        if let Some(&next) = head.get(i + 1) {
            crate::scan::prefetch_block(&blocks[next]);
        }
        crate::scan::scan_block_filtered_with_scan_cfg(
            &blocks[bi],
            bi as u32,
            plan,
            scan,
            &mut shortlist,
            filter,
            None,
        );
    }
    if tail.is_empty() {
        return shortlist.into_sorted();
    }

    let floor_tau = shortlist.threshold();
    let chunk = tail.len().div_ceil((n_threads * 2).max(1)).max(1);
    let partials: Vec<Shortlist> = tail
        .par_chunks(chunk)
        .map(|chunk_idxs| {
            let mut local = Shortlist::with_floor(scan.shortlist_cand, floor_tau);
            for (i, &bi) in chunk_idxs.iter().enumerate() {
                if let Some(&next) = chunk_idxs.get(i + 1) {
                    crate::scan::prefetch_block(&blocks[next]);
                }
                crate::scan::scan_block_filtered_with_scan_cfg(
                    &blocks[bi],
                    bi as u32,
                    plan,
                    scan,
                    &mut local,
                    filter,
                    None,
                );
            }
            local
        })
        .collect();
    for p in &partials {
        shortlist.merge(p);
    }
    shortlist.into_sorted()
}

/// Result of Pass-1 e-means + Pass-2 assignment.
pub struct FitAssignResult {
    pub centroids: Vec<f32>,
    pub centroids_mrl: Vec<f32>,
    pub assignments: Vec<u16>,
    pub pass1_secs: f64,
    pub pass2_secs: f64,
    /// o-means coarse cells when `nlist > `[`OMEANS_NLIST_THRESHOLD`].
    pub omeans: Option<OMeansCoarse>,
}

/// Optional knobs for [`fit_emeans_assign_opts`].
#[derive(Debug, Clone, Copy)]
pub struct FitEmeansOpts {
    pub epochs: usize,
    pub omeans_threshold: usize,
    pub omeans_probe_cells: usize,
    pub omeans_refresh_every: usize,
}

impl Default for FitEmeansOpts {
    fn default() -> Self {
        Self {
            epochs: EMEANS_EPOCHS,
            omeans_threshold: OMEANS_NLIST_THRESHOLD,
            omeans_probe_cells: OMEANS_PROBE_CELLS,
            omeans_refresh_every: OMEANS_REFRESH_EVERY,
        }
    }
}

impl FitEmeansOpts {
    pub fn from_engine(cfg: &EngineConfig) -> Self {
        Self {
            epochs: EMEANS_EPOCHS,
            omeans_threshold: cfg.omeans_nlist_threshold,
            omeans_probe_cells: cfg.omeans_probe_cells.max(1),
            omeans_refresh_every: OMEANS_REFRESH_EVERY,
        }
    }
}

/// Fit e-means on the full `cluster_dims` subspace; assign all rows via MRL cascade.
pub fn fit_assign_prefix<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    _sample_n: usize,
    _iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u16>)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let r = fit_emeans_assign(rows, n_rows, nlist, cluster_dims, EMEANS_EPOCHS, seed);
    (r.centroids, r.assignments)
}

/// Pure-Rust e-means (arXiv:2611.09501) + batched MRL / o-means assignment.
pub fn fit_emeans_assign<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    epochs: usize,
    seed: u64,
) -> FitAssignResult
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    fit_emeans_assign_opts(
        rows,
        n_rows,
        nlist,
        cluster_dims,
        seed,
        FitEmeansOpts {
            epochs,
            ..FitEmeansOpts::default()
        },
    )
}

/// Pure-Rust e-means with explicit o-means threshold / probe knobs.
pub fn fit_emeans_assign_opts<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    opts: FitEmeansOpts,
) -> FitAssignResult
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    assert!(n_rows > 0, "e-means requires n_rows > 0");
    let nlist = nlist.clamp(1, n_rows);
    let d = cluster_dims.min(rows(0).len());
    assert!(
        d >= MRL_CENTROID_DIMS,
        "IVF cluster_dims {d} < mandatory MRL {MRL_CENTROID_DIMS}"
    );
    let epochs = opts.epochs.max(1);
    let use_omeans = nlist > opts.omeans_threshold;
    let probe_cells = opts.omeans_probe_cells.max(1);
    let refresh_every = opts.omeans_refresh_every.max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // --- init centroids from strided sample ---
    let mut centroids = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        let ri = (c * n_rows / nlist).min(n_rows - 1);
        let row = rows(ri);
        let base = c * d;
        centroids[base..base + d].copy_from_slice(&row[..d]);
        l2_normalize_inplace(&mut centroids[base..base + d]);
    }
    let mut centroids_mrl = extract_mrl_prefixes(&centroids, nlist, d);
    let mut omeans = if use_omeans {
        Some(build_omeans_coarse(
            &centroids_mrl,
            nlist,
            seed ^ 0x0A5E_u64,
        ))
    } else {
        None
    };

    // EMA state: S_j, N_j
    let mut n_ema = vec![1e-10f32; nlist];
    let mut s_ema = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        let base = c * d;
        for i in 0..d {
            s_ema[base + i] = n_ema[c] * centroids[base + i];
        }
    }

    let (batch_b, alpha0) = emeans_hyperparams(n_rows, nlist, epochs);
    let batches_per_epoch = (n_rows / batch_b).max(1);
    let m_updates = epochs * batches_per_epoch;
    eprintln!(
        "e-means: n={n_rows} k={nlist} d={d} epochs={epochs} B={batch_b} α0={alpha0:.4} M={m_updates} omeans={}",
        if use_omeans {
            format!(
                "on(n_coarse={}, probe={probe_cells})",
                omeans.as_ref().map(|c| c.n_coarse).unwrap_or(0)
            )
        } else {
            "off".into()
        }
    );

    let mut order: Vec<usize> = (0..n_rows).collect();
    let mut last_epoch_assign = vec![0u16; n_rows];
    let t_pass1 = Instant::now();
    let mut update_t = 0usize;

    for epoch in 0..epochs {
        order.shuffle(&mut rng);
        let usable = batches_per_epoch * batch_b;
        for bi in 0..batches_per_epoch {
            let start = bi * batch_b;
            let end = start + batch_b;
            let batch_idx = &order[start..end.min(usable)];

            // Materialize batch rows for SGEMM (B × d, but Stage A uses 64).
            let bsz = batch_idx.len();
            let mut batch_full = vec![0.0f32; bsz * d];
            for (i, &ri) in batch_idx.iter().enumerate() {
                batch_full[i * d..i * d + d].copy_from_slice(&rows(ri)[..d]);
            }
            let assigns = assign_centroids_auto_batch(
                &batch_full,
                bsz,
                d,
                &centroids,
                &centroids_mrl,
                nlist,
                omeans.as_ref(),
                probe_cells,
            );

            // Batch contributions n_j, s_j
            let mut n_batch = vec![0.0f32; nlist];
            let mut s_batch = vec![0.0f32; nlist * d];
            for (i, &c) in assigns.iter().enumerate() {
                let c = c as usize;
                n_batch[c] += 1.0;
                let base = c * d;
                let row = &batch_full[i * d..i * d + d];
                for j in 0..d {
                    s_batch[base + j] += row[j];
                }
                if epoch + 1 == epochs {
                    last_epoch_assign[batch_idx[i]] = c as u16;
                }
            }

            let alpha = cosine_alpha(alpha0, update_t, m_updates);
            let gamma = 1.0 - alpha;
            for c in 0..nlist {
                n_ema[c] = gamma * n_ema[c] + alpha * n_batch[c];
                let base = c * d;
                for j in 0..d {
                    s_ema[base + j] = gamma * s_ema[base + j] + alpha * s_batch[base + j];
                }
            }
            // Refresh centroids = S/N (normalized for IP assign)
            for c in 0..nlist {
                let base = c * d;
                let inv = 1.0 / n_ema[c].max(1e-12);
                for j in 0..d {
                    centroids[base + j] = s_ema[base + j] * inv;
                }
                l2_normalize_inplace(&mut centroids[base..base + d]);
            }
            refresh_mrl_prefixes(&centroids, nlist, d, &mut centroids_mrl);

            update_t += 1;
            // Paper default is every 5 batches; revive more often to limit
            // SuperEMeans-style dense-cluster bloat on the IVF scan path.
            let mut revived = false;
            if update_t.is_multiple_of(3) {
                revive_dead_clusters(
                    &mut n_ema,
                    &mut s_ema,
                    &mut centroids,
                    &mut centroids_mrl,
                    nlist,
                    d,
                    &mut rng,
                );
                revived = true;
            }
            if use_omeans && (revived || update_t.is_multiple_of(refresh_every)) {
                omeans = Some(build_omeans_coarse(
                    &centroids_mrl,
                    nlist,
                    seed ^ update_t as u64,
                ));
            }
        }
        // Points beyond floor(n/B)*B in the last partial slice: assign for final epoch bookkeeping.
        if epoch + 1 == epochs && usable < n_rows {
            for &ri in &order[usable..] {
                let row = rows(ri);
                let mut tmp = vec![0.0f32; d];
                tmp.copy_from_slice(&row[..d]);
                let a = assign_centroids_auto_batch(
                    &tmp,
                    1,
                    d,
                    &centroids,
                    &centroids_mrl,
                    nlist,
                    omeans.as_ref(),
                    probe_cells,
                );
                last_epoch_assign[ri] = a[0];
            }
        }
        eprintln!(
            "  e-means epoch {}/{} done ({:.1}s)",
            epoch + 1,
            epochs,
            t_pass1.elapsed().as_secs_f64()
        );
    }

    // Final coarse refresh for Pass-2 / query routing.
    if use_omeans {
        omeans = Some(build_omeans_coarse(
            &centroids_mrl,
            nlist,
            seed ^ 0xF1A1_u64,
        ));
    }

    // Last-epoch-mean finalization: full assignment over training set, then exact means.
    let t_fin = Instant::now();
    last_epoch_assign = assign_all_auto(
        &rows,
        n_rows,
        d,
        &centroids,
        &centroids_mrl,
        nlist,
        omeans.as_ref(),
        probe_cells,
    );
    let mut sums = vec![0.0f32; nlist * d];
    let mut counts = vec![0u32; nlist];
    for (ri, &c) in last_epoch_assign.iter().enumerate() {
        let c = c as usize;
        counts[c] += 1;
        let row = rows(ri);
        let base = c * d;
        for j in 0..d {
            sums[base + j] += row[j];
        }
    }
    for c in 0..nlist {
        let base = c * d;
        if counts[c] == 0 {
            continue;
        }
        let inv = 1.0 / counts[c] as f32;
        for j in 0..d {
            centroids[base + j] = sums[base + j] * inv;
        }
        l2_normalize_inplace(&mut centroids[base..base + d]);
    }
    refresh_mrl_prefixes(&centroids, nlist, d, &mut centroids_mrl);
    if use_omeans {
        omeans = Some(build_omeans_coarse(
            &centroids_mrl,
            nlist,
            seed ^ 0xF1A1_u64,
        ));
    }
    let pass1_secs = t_pass1.elapsed().as_secs_f64();
    eprintln!(
        "e-means finalize ({:.1}s) pass1_total={pass1_secs:.1}s",
        t_fin.elapsed().as_secs_f64()
    );

    // Pass-2: full corpus assignment with MRL cascade (may reuse finalize assigns).
    let t_pass2 = Instant::now();
    let assignments = last_epoch_assign; // already full assign from finalize
    let pass2_secs = t_pass2.elapsed().as_secs_f64();

    FitAssignResult {
        centroids,
        centroids_mrl,
        assignments,
        pass1_secs,
        pass2_secs,
        omeans,
    }
}

/// Dispatch flat MRL or o-means assignment based on whether coarse cells are supplied.
#[allow(clippy::too_many_arguments)]
pub fn assign_centroids_auto_batch(
    batch_full: &[f32],
    bsz: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
    omeans: Option<&OMeansCoarse>,
    probe_cells: usize,
) -> Vec<u16> {
    if let Some(coarse) = omeans {
        if coarse.is_valid(nlist) {
            return assign_centroids_omeans_batch(
                batch_full,
                bsz,
                d,
                centroids,
                centroids_mrl,
                nlist,
                coarse,
                probe_cells,
            );
        }
    }
    assign_centroids_mrl_batch(batch_full, bsz, d, centroids, centroids_mrl, nlist)
}

/// Batched two-stage MRL assignment for `bsz` packed rows (`row-major bsz × d`).
///
/// Stage A: SGEMM `[B × 64] × [64 × nlist]` against MRL prefixes.
/// Stage B: refine top `M = 64.min(nlist)` at full `d`.
pub fn assign_centroids_mrl_batch(
    batch_full: &[f32],
    bsz: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
) -> Vec<u16> {
    assert_eq!(batch_full.len(), bsz * d);
    assert!(d >= MRL_CENTROID_DIMS);
    assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    assert_eq!(centroids.len(), nlist * d);

    let m_refine = ASSIGN_REFINE_M.min(nlist);
    // Stage A scores: bsz × nlist
    let mut scores = vec![0.0f32; bsz * nlist];
    // Pack 64-d prefixes of the batch.
    let mut batch_mrl = vec![0.0f32; bsz * MRL_CENTROID_DIMS];
    for i in 0..bsz {
        batch_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS]
            .copy_from_slice(&batch_full[i * d..i * d + MRL_CENTROID_DIMS]);
    }
    sgemm_mrl_scores(&batch_mrl, bsz, centroids_mrl, nlist, &mut scores);

    let k = m_refine.min(nlist);
    let dot_fn = resolve_dot_full();
    // Parallel Stage-B: top-M then full-dim refine per row (reusing worker scratch).
    let out: Vec<u16> = (0..bsz)
        .into_par_iter()
        .map_init(
            || Vec::<(f32, usize)>::with_capacity(nlist),
            |row_scores, i| {
                row_scores.clear();
                let s_row = &scores[i * nlist..(i + 1) * nlist];
                row_scores.extend((0..nlist).map(|c| (s_row[c], c)));
                if k < nlist {
                    row_scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }
                let row = &batch_full[i * d..i * d + d];
                let mut best = 0usize;
                let mut best_ip = f32::NEG_INFINITY;
                for &(_, c) in row_scores.iter().take(k) {
                    let ip = dot_fn(row, &centroids[c * d..c * d + d], d);
                    if ip > best_ip {
                        best_ip = ip;
                        best = c;
                    }
                }
                best as u16
            },
        )
        .collect();
    out
}

/// Three-stage o-means assignment: coarse cells → fine 64-d → full-d refine.
#[allow(clippy::too_many_arguments)]
pub fn assign_centroids_omeans_batch(
    batch_full: &[f32],
    bsz: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
    coarse: &OMeansCoarse,
    probe_cells: usize,
) -> Vec<u16> {
    assert_eq!(batch_full.len(), bsz * d);
    assert!(d >= MRL_CENTROID_DIMS);
    assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    assert_eq!(centroids.len(), nlist * d);
    assert!(coarse.is_valid(nlist));

    let n_coarse = coarse.n_coarse;
    let probe = probe_cells.clamp(1, n_coarse);
    let m_refine = ASSIGN_REFINE_M.min(nlist);
    let use_packed = coarse.members_mrl.len() == nlist * MRL_CENTROID_DIMS;

    let mut batch_mrl = vec![0.0f32; bsz * MRL_CENTROID_DIMS];
    for i in 0..bsz {
        batch_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS]
            .copy_from_slice(&batch_full[i * d..i * d + MRL_CENTROID_DIMS]);
    }

    // Stage A: [B × 64] × [64 × n_coarse]
    let mut cell_scores = vec![0.0f32; bsz * n_coarse];
    sgemm_mrl_scores(
        &batch_mrl,
        bsz,
        &coarse.coarse_centroids,
        n_coarse,
        &mut cell_scores,
    );

    let dot_fn = resolve_dot_full();
    let fine_cap = probe.saturating_mul(OMEANS_CENTROIDS_PER_CELL + 8);
    (0..bsz)
        .into_par_iter()
        .map_init(
            || {
                (
                    Vec::<(f32, usize)>::with_capacity(n_coarse),
                    Vec::<(f32, usize)>::with_capacity(fine_cap),
                )
            },
            |(cells, fine), i| {
                cells.clear();
                let cs_row = &cell_scores[i * n_coarse..(i + 1) * n_coarse];
                cells.extend((0..n_coarse).map(|c| (cs_row[c], c)));
                if probe < n_coarse {
                    cells.select_nth_unstable_by(probe, |a, b| b.0.total_cmp(&a.0));
                }
                cells.truncate(probe);

                // Stage B: score CSR-contiguous member MRL prefixes (gather-free,
                // sequential reads — faster than tiny 1×Mc SGEMMs at Mc≈128).
                let q_mrl = &batch_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS];
                fine.clear();
                for &(_, cell) in cells.iter() {
                    let members = coarse.cell_members(cell);
                    let n_mem = members.len();
                    if n_mem == 0 {
                        continue;
                    }
                    if use_packed {
                        let mem_mrl = coarse.cell_members_mrl(cell);
                        for (k, &cid) in members.iter().enumerate() {
                            let ip = dot_fn(
                                q_mrl,
                                &mem_mrl[k * MRL_CENTROID_DIMS..(k + 1) * MRL_CENTROID_DIMS],
                                MRL_CENTROID_DIMS,
                            );
                            fine.push((ip, cid as usize));
                        }
                    } else {
                        for &cid in members {
                            let c = cid as usize;
                            let ip = dot_fn(
                                q_mrl,
                                &centroids_mrl[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS],
                                MRL_CENTROID_DIMS,
                            );
                            fine.push((ip, c));
                        }
                    }
                }
                if fine.is_empty() {
                    return 0;
                }
                let k = m_refine.min(fine.len());
                if k < fine.len() {
                    fine.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }

                // Stage C: exact full-d refine.
                let row = &batch_full[i * d..i * d + d];
                let mut best = fine[0].1;
                let mut best_ip = f32::NEG_INFINITY;
                for &(_, c) in fine.iter().take(k) {
                    let ip = dot_fn(row, &centroids[c * d..c * d + d], d);
                    if ip > best_ip {
                        best_ip = ip;
                        best = c;
                    }
                }
                best as u16
            },
        )
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn assign_all_auto<'a, F>(
    rows: &F,
    n_rows: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    nlist: usize,
    omeans: Option<&OMeansCoarse>,
    probe_cells: usize,
) -> Vec<u16>
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let batch = ASSIGN_BATCH;
    let mut out = vec![0u16; n_rows];
    out.par_chunks_mut(batch)
        .enumerate()
        .for_each(|(chunk_i, chunk)| {
            let start = chunk_i * batch;
            let bsz = chunk.len();
            let mut batch_full = vec![0.0f32; bsz * d];
            for i in 0..bsz {
                let row = rows(start + i);
                batch_full[i * d..i * d + d].copy_from_slice(&row[..d]);
            }
            let assigns = assign_centroids_auto_batch(
                &batch_full,
                bsz,
                d,
                centroids,
                centroids_mrl,
                nlist,
                omeans,
                probe_cells,
            );
            chunk.copy_from_slice(&assigns);
        });
    out
}

/// Encode corpus rows packed by IVF assignment; stamp `coarse_cluster_id` + radius.
pub fn encode_ivf_packed<'a, F>(
    encoder: &dyn Encoder,
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    default_source: u32,
) -> (Vec<PaxBlock64>, IvfIndex)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    encode_ivf_packed_with_opts(
        encoder,
        rows,
        n_rows,
        nlist,
        cluster_dims,
        seed,
        default_source,
        FitEmeansOpts::default(),
    )
}

/// Like [`encode_ivf_packed`], honoring caller-configured [`FitEmeansOpts`].
#[allow(clippy::too_many_arguments)]
pub fn encode_ivf_packed_with_opts<'a, F>(
    encoder: &dyn Encoder,
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    default_source: u32,
    opts: FitEmeansOpts,
) -> (Vec<PaxBlock64>, IvfIndex)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    encode_ivf_packed_with_meta_and_opts(
        encoder,
        rows,
        n_rows,
        nlist,
        cluster_dims,
        seed,
        None,
        None,
        default_source,
        opts,
    )
}

/// Like [`encode_ivf_packed_with_opts`], preserving optional per-row `timestamps` and
/// `sources` (`source_mask`, e.g., `Text | Image | Audio`) inside encoded `PaxBlock64` headers.
#[allow(clippy::too_many_arguments)]
pub fn encode_ivf_packed_with_meta_and_opts<'a, F>(
    encoder: &dyn Encoder,
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    seed: u64,
    timestamps: Option<&[u32]>,
    sources: Option<&[u32]>,
    default_source: u32,
    opts: FitEmeansOpts,
) -> (Vec<PaxBlock64>, IvfIndex)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let row0 = rows(0);
    let d = cluster_dims
        .min(row0.len())
        .min(encoder.embed_dims())
        .max(1);
    assert!(
        d >= MRL_CENTROID_DIMS,
        "IVF cluster_dims {d} < mandatory MRL {MRL_CENTROID_DIMS}"
    );
    eprintln!("IVF e-means fit: nlist={nlist} dims={d} n_rows={n_rows} …");
    let fit = fit_emeans_assign_opts(&rows, n_rows, nlist, d, seed, opts);
    let nlist = fit.centroids.len() / d;
    let centroids = fit.centroids;
    let centroids_mrl = fit.centroids_mrl;
    let assign = fit.assignments;
    let pass1_secs = fit.pass1_secs;
    let omeans = fit.omeans;

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nlist];
    for (i, &c) in assign.iter().enumerate() {
        buckets[c as usize].push(i as u32);
    }

    // Parallelize per-cluster block encoding across Rayon workers, preserving exact cluster order.
    let per_cluster: Vec<(Vec<PaxBlock64>, Vec<u32>, f32, u64)> = buckets
        .par_iter()
        .enumerate()
        .map(|(c, bucket)| {
            let n_blk = bucket.len().div_ceil(VECTORS_PER_BLOCK);
            let mut c_blocks = Vec::with_capacity(n_blk);
            let mut c_perm = Vec::with_capacity(n_blk * VECTORS_PER_BLOCK);
            let mut max_r2 = 0.0f32;
            let mut c_active = 0u64;
            let cbase = c * d;
            let mut refs: Vec<&[f32]> = Vec::with_capacity(VECTORS_PER_BLOCK);
            let mut ts: Vec<u32> = Vec::with_capacity(VECTORS_PER_BLOCK);
            let mut src: Vec<u32> = Vec::with_capacity(VECTORS_PER_BLOCK);
            for chunk in bucket.chunks(VECTORS_PER_BLOCK) {
                refs.clear();
                ts.clear();
                src.clear();
                let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
                for (s, &ri) in chunk.iter().enumerate() {
                    let row = rows(ri as usize);
                    let mut r2 = 0.0f32;
                    for i in 0..d {
                        let diff = row[i] - centroids[cbase + i];
                        r2 += diff * diff;
                    }
                    max_r2 = max_r2.max(r2);
                    refs.push(row);
                    ts.push(
                        timestamps
                            .and_then(|v| v.get(ri as usize))
                            .copied()
                            .unwrap_or(ri),
                    );
                    src.push(
                        sources
                            .and_then(|v| v.get(ri as usize))
                            .copied()
                            .unwrap_or(default_source),
                    );
                    slot_rows[s] = ri;
                }
                let mut block = encoder.encode_block(&refs, &ts, &src);
                block.header.coarse_cluster_id = c as u16;
                let radius = max_r2.sqrt();
                block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
                block.recompute_crc();
                c_active += block.active_count() as u64;
                c_blocks.push(block);
                c_perm.extend_from_slice(&slot_rows);
            }
            (c_blocks, c_perm, max_r2.sqrt(), c_active)
        })
        .collect();

    let total_blocks: usize = per_cluster.iter().map(|(b, _, _, _)| b.len()).sum();
    let mut blocks = Vec::with_capacity(total_blocks);
    let mut row_perm: Vec<u32> = Vec::with_capacity(total_blocks * VECTORS_PER_BLOCK);
    let mut cluster_ranges = Vec::with_capacity(nlist);
    let mut cluster_radius = Vec::with_capacity(nlist);
    let mut active_sum = 0u64;
    for (c_blocks, c_perm, radius, c_active) in per_cluster {
        let start_block = blocks.len() as u32;
        blocks.extend(c_blocks);
        row_perm.extend(c_perm);
        cluster_ranges.push((start_block, blocks.len() as u32));
        cluster_radius.push(radius);
        active_sum += c_active;
    }
    let block_count = blocks.len() as u64;

    let active_per_block = if block_count > 0 {
        active_sum as f64 / block_count as f64
    } else {
        0.0
    };

    eprintln!(
        "IVF packed: {} blocks, nlist={nlist}, avg_blocks/cluster={:.1}, active/block={:.2}, pass1={:.1}s",
        blocks.len(),
        blocks.len() as f64 / nlist.max(1) as f64,
        active_per_block,
        pass1_secs
    );

    (
        blocks,
        IvfIndex {
            nlist,
            cluster_dims: d,
            centroids,
            centroids_mrl,
            cluster_ranges,
            row_perm,
            cluster_radius,
            pass1_secs,
            active_per_block,
            omeans,
            next_id: n_rows as u64,
        },
    )
}

/// Backing storage for packed [`PaxBlock64`] blocks: either an owned heap `Vec` or a
/// `MAP_PRIVATE` copy-on-write memory mapping over `blocks.bin`.
///
/// Using `MAP_PRIVATE` (`MmapOptions::map_copy`) makes `open()` sub-millisecond with zero
/// upfront heap copy, respects [`SlabResidency`] (`MADV_WILLNEED` vs lazy paging), and ensures
/// in-memory `tombstone_mask` flips never mutate `blocks.bin` on disk outside atomic compaction.
pub enum BlockSlab {
    Owned(Vec<PaxBlock64>),
    MmapCopy { mmap: memmap2::MmapMut, len: usize },
}

impl Clone for BlockSlab {
    /// Clone into owned storage so rollback-safe staging never aliases a live `MAP_PRIVATE` slab.
    fn clone(&self) -> Self {
        Self::Owned(self.deref().to_vec())
    }
}

impl std::fmt::Debug for BlockSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(v) => f.debug_tuple("BlockSlab::Owned").field(&v.len()).finish(),
            Self::MmapCopy { len, .. } => f.debug_tuple("BlockSlab::MmapCopy").field(len).finish(),
        }
    }
}

impl BlockSlab {
    pub fn empty() -> Self {
        Self::Owned(Vec::new())
    }

    pub fn is_mmap(&self) -> bool {
        matches!(self, Self::MmapCopy { .. })
    }

    pub fn push(&mut self, block: PaxBlock64) {
        self.make_owned().push(block);
    }

    /// Ensure backing storage is an owned `Vec<PaxBlock64>` (used during compaction repack).
    pub fn make_owned(&mut self) -> &mut Vec<PaxBlock64> {
        if !matches!(self, Self::Owned(_)) {
            let owned = self.deref().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v,
            Self::MmapCopy { .. } => unreachable!(),
        }
    }

    /// Map `blocks.bin` with `MAP_PRIVATE` copy-on-write semantics and apply `residency` advice.
    pub fn open_mmap(path: impl AsRef<Path>, residency: SlabResidency) -> std::io::Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let size = file.metadata()?.len() as usize;
        if !size.is_multiple_of(BLOCK_BYTES) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("blocks.bin size {size} not multiple of {BLOCK_BYTES}"),
            ));
        }
        let n = size / BLOCK_BYTES;
        if n == 0 {
            return Ok(Self::Owned(Vec::new()));
        }
        // SAFETY: `blocks.bin` is only replaced atomically via temp+rename (never truncated in
        // place while open), and `map_copy` uses `MAP_PRIVATE` copy-on-write so in-memory
        // tombstone writes never modify the underlying file.
        let mmap = unsafe { memmap2::MmapOptions::new().map_copy(&file)? };
        if !(mmap.as_ptr() as usize).is_multiple_of(std::mem::align_of::<PaxBlock64>()) {
            let mut blocks = vec![PaxBlock64::zeroed(); n];
            bytemuck::cast_slice_mut::<PaxBlock64, u8>(&mut blocks).copy_from_slice(&mmap);
            return Ok(Self::Owned(blocks));
        }
        match residency {
            SlabResidency::RamLocked | SlabResidency::MmapWillneed => {
                let _ = mmap.advise(memmap2::Advice::WillNeed);
            }
            SlabResidency::DirectNvme => {
                let _ = mmap.advise(memmap2::Advice::Random);
            }
        }
        Ok(Self::MmapCopy { mmap, len: n })
    }
}

impl From<Vec<PaxBlock64>> for BlockSlab {
    fn from(v: Vec<PaxBlock64>) -> Self {
        Self::Owned(v)
    }
}

impl Deref for BlockSlab {
    type Target = [PaxBlock64];

    #[inline]
    fn deref(&self) -> &[PaxBlock64] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::MmapCopy { mmap, len } => {
                // SAFETY: alignment (`align_of::<PaxBlock64>()`) and exact length (`len * 4096`)
                // are verified in `BlockSlab::open_mmap`, and `PaxBlock64` is `bytemuck::Pod`.
                unsafe { std::slice::from_raw_parts(mmap.as_ptr() as *const PaxBlock64, *len) }
            }
        }
    }
}

impl DerefMut for BlockSlab {
    #[inline]
    fn deref_mut(&mut self) -> &mut [PaxBlock64] {
        match self {
            Self::Owned(v) => v.as_mut_slice(),
            Self::MmapCopy { mmap, len } => {
                // SAFETY: `mmap` is exclusively owned (`&mut self`) and `MAP_PRIVATE` COW.
                unsafe {
                    std::slice::from_raw_parts_mut(mmap.as_mut_ptr() as *mut PaxBlock64, *len)
                }
            }
        }
    }
}

const IVF_BIN_MAGIC: [u8; 4] = *b"IVF1";
const IVF_BIN_VERSION: u32 = 1;
const IVF_BIN_HEADER_BYTES: usize = 64;
const IVF_FLAG_HAS_MRL: u32 = 1 << 0;
const IVF_FLAG_HAS_OMEANS: u32 = 1 << 1;
const IVF_FLAG_OMEANS_HAS_MEMBERS_MRL: u32 = 1 << 2;
const IVF_MAX_DIMS: usize = 16_384;
const IVF_MAX_NLIST: usize = 1_048_576;

fn encode_ivf_bin(ivf: &IvfIndex) -> std::io::Result<Vec<u8>> {
    let has_mrl = ivf.nlist > 0 && ivf.centroids_mrl.len() == ivf.nlist * MRL_CENTROID_DIMS;
    let omeans_ref = ivf.omeans.as_ref().filter(|o| o.is_valid(ivf.nlist));
    let omeans_has_members_mrl =
        omeans_ref.is_some_and(|o| o.members_mrl.len() == ivf.nlist * MRL_CENTROID_DIMS);
    let mut flags = 0u32;
    if has_mrl {
        flags |= IVF_FLAG_HAS_MRL;
    }
    if omeans_ref.is_some() {
        flags |= IVF_FLAG_HAS_OMEANS;
    }
    if omeans_has_members_mrl {
        flags |= IVF_FLAG_OMEANS_HAS_MEMBERS_MRL;
    }
    let n_coarse = omeans_ref.map_or(0u32, |o| o.n_coarse as u32);

    let mut payload = Vec::new();
    payload.extend_from_slice(bytemuck::cast_slice(&ivf.centroids));
    if has_mrl {
        payload.extend_from_slice(bytemuck::cast_slice(&ivf.centroids_mrl));
    }
    for &(lo, hi) in &ivf.cluster_ranges {
        payload.extend_from_slice(&lo.to_le_bytes());
        payload.extend_from_slice(&hi.to_le_bytes());
    }
    payload.extend_from_slice(bytemuck::cast_slice(&ivf.row_perm));
    payload.extend_from_slice(bytemuck::cast_slice(&ivf.cluster_radius));
    if let Some(o) = omeans_ref {
        payload.extend_from_slice(bytemuck::cast_slice(&o.coarse_centroids));
        payload.extend_from_slice(bytemuck::cast_slice(&o.cell_offsets));
        payload.extend_from_slice(bytemuck::cast_slice(&o.cell_members));
        if omeans_has_members_mrl {
            payload.extend_from_slice(bytemuck::cast_slice(&o.members_mrl));
        }
    }

    let crc = crc32fast::hash(&payload);
    let mut out = Vec::with_capacity(IVF_BIN_HEADER_BYTES + payload.len());
    let mut hdr = [0u8; IVF_BIN_HEADER_BYTES];
    hdr[0..4].copy_from_slice(&IVF_BIN_MAGIC);
    hdr[4..8].copy_from_slice(&IVF_BIN_VERSION.to_le_bytes());
    hdr[8..12].copy_from_slice(&(ivf.nlist as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(ivf.cluster_dims as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&(ivf.row_perm.len() as u64).to_le_bytes());
    hdr[24..32].copy_from_slice(&ivf.next_id.to_le_bytes());
    hdr[32..40].copy_from_slice(&ivf.pass1_secs.to_le_bytes());
    hdr[40..48].copy_from_slice(&ivf.active_per_block.to_le_bytes());
    hdr[48..52].copy_from_slice(&flags.to_le_bytes());
    hdr[52..56].copy_from_slice(&n_coarse.to_le_bytes());
    hdr[56..60].copy_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode_ivf_bin(path: &Path) -> std::io::Result<IvfIndex> {
    let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < IVF_BIN_HEADER_BYTES as u64 {
        return Err(bad(format!(
            "truncated ivf.bin: {file_len} bytes < {IVF_BIN_HEADER_BYTES}"
        )));
    }
    let mut hdr = [0u8; IVF_BIN_HEADER_BYTES];
    f.read_exact(&mut hdr)?;
    if hdr[0..4] != IVF_BIN_MAGIC {
        return Err(bad("bad ivf.bin magic (expected IVF1)".into()));
    }
    let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    if version != IVF_BIN_VERSION {
        return Err(bad(format!("unsupported ivf.bin version {version}")));
    }
    let nlist = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let cluster_dims = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let row_perm_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    let next_id = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let pass1_secs = f64::from_le_bytes(hdr[32..40].try_into().unwrap());
    let active_per_block = f64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let flags = u32::from_le_bytes(hdr[48..52].try_into().unwrap());
    let n_coarse = u32::from_le_bytes(hdr[52..56].try_into().unwrap()) as usize;
    let expected_crc = u32::from_le_bytes(hdr[56..60].try_into().unwrap());

    if nlist > IVF_MAX_NLIST || cluster_dims > IVF_MAX_DIMS {
        return Err(bad(format!(
            "ivf.bin dims/nlist out of bounds (nlist={nlist}, cluster_dims={cluster_dims})"
        )));
    }
    let has_mrl = (flags & IVF_FLAG_HAS_MRL) != 0;
    let has_omeans = (flags & IVF_FLAG_HAS_OMEANS) != 0;
    let omeans_has_members_mrl = (flags & IVF_FLAG_OMEANS_HAS_MEMBERS_MRL) != 0;

    // Checked exact byte-size calculation BEFORE allocating any payload buffer.
    let mut need: u64 = 0;
    let add = |acc: &mut u64, count: usize, elem: usize| -> std::io::Result<()> {
        let bytes = (count as u64)
            .checked_mul(elem as u64)
            .ok_or_else(|| bad("ivf.bin section size overflow".into()))?;
        *acc = acc
            .checked_add(bytes)
            .ok_or_else(|| bad("ivf.bin total size overflow".into()))?;
        Ok(())
    };
    let centroids_elems = nlist
        .checked_mul(cluster_dims)
        .ok_or_else(|| bad("ivf.bin centroids overflow".into()))?;
    add(&mut need, centroids_elems, 4)?;
    let mrl_elems = if has_mrl {
        nlist
            .checked_mul(MRL_CENTROID_DIMS)
            .ok_or_else(|| bad("ivf.bin centroids_mrl overflow".into()))?
    } else {
        0
    };
    add(&mut need, mrl_elems, 4)?;
    add(&mut need, nlist, 8)?;
    add(&mut need, row_perm_len, 4)?;
    add(&mut need, nlist, 4)?;
    if has_omeans {
        if n_coarse == 0 || n_coarse > IVF_MAX_NLIST {
            return Err(bad(format!("ivf.bin invalid n_coarse {n_coarse}")));
        }
        let cc_elems = n_coarse
            .checked_mul(MRL_CENTROID_DIMS)
            .ok_or_else(|| bad("ivf.bin coarse_centroids overflow".into()))?;
        add(&mut need, cc_elems, 4)?;
        add(&mut need, n_coarse + 1, 4)?;
        add(&mut need, nlist, 2)?;
        if omeans_has_members_mrl {
            let mm_elems = nlist
                .checked_mul(MRL_CENTROID_DIMS)
                .ok_or_else(|| bad("ivf.bin members_mrl overflow".into()))?;
            add(&mut need, mm_elems, 4)?;
        }
    }
    let expected_file_len = (IVF_BIN_HEADER_BYTES as u64)
        .checked_add(need)
        .ok_or_else(|| bad("ivf.bin file length overflow".into()))?;
    if file_len != expected_file_len {
        return Err(bad(format!(
            "ivf.bin size mismatch: file_len={file_len} != expected={expected_file_len}"
        )));
    }

    let mut payload = vec![0u8; need as usize];
    f.read_exact(&mut payload)?;
    let actual_crc = crc32fast::hash(&payload);
    if actual_crc != expected_crc {
        return Err(bad(format!(
            "ivf.bin CRC32 mismatch: got {actual_crc:#x}, expected {expected_crc:#x}"
        )));
    }

    let mut pos = 0usize;
    let take_f32 = |pos: &mut usize, count: usize| -> Vec<f32> {
        let bytes = &payload[*pos..*pos + count * 4];
        *pos += count * 4;
        let mut out = vec![0.0_f32; count];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(bytes);
        out
    };
    let take_u32 = |pos: &mut usize, count: usize| -> Vec<u32> {
        let bytes = &payload[*pos..*pos + count * 4];
        *pos += count * 4;
        let mut out = vec![0u32; count];
        bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(bytes);
        out
    };
    let take_u16 = |pos: &mut usize, count: usize| -> Vec<u16> {
        let bytes = &payload[*pos..*pos + count * 2];
        *pos += count * 2;
        let mut out = vec![0u16; count];
        bytemuck::cast_slice_mut::<u16, u8>(&mut out).copy_from_slice(bytes);
        out
    };

    let centroids = take_f32(&mut pos, centroids_elems);
    let centroids_mrl = if has_mrl {
        take_f32(&mut pos, mrl_elems)
    } else {
        Vec::new()
    };
    let ranges_flat = take_u32(&mut pos, nlist * 2);
    let cluster_ranges: Vec<(u32, u32)> = (0..ranges_flat.len() / 2)
        .map(|i| (ranges_flat[i * 2], ranges_flat[i * 2 + 1]))
        .collect();
    let row_perm = take_u32(&mut pos, row_perm_len);
    let cluster_radius = take_f32(&mut pos, nlist);
    let omeans = if has_omeans {
        let coarse_centroids = take_f32(&mut pos, n_coarse * MRL_CENTROID_DIMS);
        let cell_offsets = take_u32(&mut pos, n_coarse + 1);
        let cell_members = take_u16(&mut pos, nlist);
        let members_mrl = if omeans_has_members_mrl {
            take_f32(&mut pos, nlist * MRL_CENTROID_DIMS)
        } else {
            Vec::new()
        };
        Some(OMeansCoarse {
            n_coarse,
            coarse_centroids,
            cell_offsets,
            cell_members,
            members_mrl,
        })
    } else {
        None
    };

    Ok(IvfIndex {
        nlist,
        cluster_dims,
        centroids,
        centroids_mrl,
        cluster_ranges,
        row_perm,
        cluster_radius,
        pass1_secs,
        active_per_block,
        omeans,
        next_id,
    })
}

/// Persist IVF slab + binary routing table atomically under `dir` (`blocks.bin` + `ivf.bin`).
pub fn save_ivf_index(
    dir: impl AsRef<Path>,
    blocks: &[PaxBlock64],
    ivf: &IvfIndex,
) -> std::io::Result<()> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;

    let blocks_tmp = dir.join("blocks.bin.tmp");
    let blocks_path = dir.join("blocks.bin");
    {
        let mut f = File::create(&blocks_tmp)?;
        f.write_all(bytemuck::cast_slice(blocks))?;
        f.sync_all()?;
    }
    fs::rename(&blocks_tmp, &blocks_path)?;

    let bin_bytes = encode_ivf_bin(ivf)?;
    let ivf_tmp = dir.join("ivf.bin.tmp");
    let ivf_path = dir.join("ivf.bin");
    {
        let mut f = File::create(&ivf_tmp)?;
        f.write_all(&bin_bytes)?;
        f.sync_all()?;
    }
    fs::rename(&ivf_tmp, &ivf_path)?;
    let legacy_json = dir.join("ivf.json");
    if legacy_json.exists() {
        let _ = fs::remove_file(&legacy_json);
    }
    Ok(())
}

/// Load `IvfIndex` routing metadata preferentially from binary `ivf.bin`, falling back to
/// legacy `ivf.json` for 100% compatibility with `v0.4.0` indexes.
pub fn load_ivf_meta(dir: impl AsRef<Path>) -> std::io::Result<IvfIndex> {
    let dir = dir.as_ref();
    let bin_path = dir.join("ivf.bin");
    let ivf = if bin_path.is_file() {
        decode_ivf_bin(&bin_path)?
    } else {
        let meta = fs::read_to_string(dir.join("ivf.json"))?;
        serde_json::from_str(&meta)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
    };
    // Prefix repair happens only after cross-file validation in the slab loaders.
    // `load_ivf_meta` still repairs a missing prefix so direct metadata callers keep
    // the previous `ensure_mrl_prefix` behavior, without panicking on bad dims.
    let mut ivf = ivf;
    ivf.try_ensure_mrl_prefix()?;
    ivf.ensure_omeans(1);
    Ok(ivf)
}

fn decode_ivf_meta_raw(dir: &Path) -> std::io::Result<IvfIndex> {
    let bin_path = dir.join("ivf.bin");
    if bin_path.is_file() {
        decode_ivf_bin(&bin_path)
    } else {
        let meta = fs::read_to_string(dir.join("ivf.json"))?;
        serde_json::from_str(&meta)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

fn finish_loaded_ivf(mut ivf: IvfIndex, n_blocks: usize) -> std::io::Result<IvfIndex> {
    ivf.validate_against_blocks(n_blocks)?;
    ivf.try_ensure_mrl_prefix()?;
    ivf.ensure_omeans(1);
    Ok(ivf)
}

fn verify_block_crcs(blocks: &[PaxBlock64]) -> std::io::Result<()> {
    if let Some(bad_idx) = blocks
        .par_iter()
        .enumerate()
        .find_map_first(|(i, b)| (!b.verify_crc()).then_some(i))
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("corrupt PaxBlock64 CRC32 at block {bad_idx}"),
        ));
    }
    Ok(())
}

/// Load IVF slab via `MAP_PRIVATE` mmap (`blocks.bin`) + binary `ivf.bin` (with `ivf.json` fallback).
pub fn load_ivf_index_mmap(
    dir: impl AsRef<Path>,
    residency: SlabResidency,
) -> std::io::Result<(BlockSlab, IvfIndex)> {
    load_ivf_index_mmap_verified(dir, residency, false)
}

/// Like [`load_ivf_index_mmap`], optionally verifying every `PaxBlock64` CRC32 checksum.
/// Cross-file validation from untrusted-index hardening applies to both `ivf.bin` and `ivf.json`.
pub fn load_ivf_index_mmap_verified(
    dir: impl AsRef<Path>,
    residency: SlabResidency,
    verify_crcs: bool,
) -> std::io::Result<(BlockSlab, IvfIndex)> {
    let dir = dir.as_ref();
    let blocks = BlockSlab::open_mmap(dir.join("blocks.bin"), residency)?;
    if blocks.first().is_some_and(|b| !b.is_v2_fastscan()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "legacy v1 PaxBlock64 slab detected (missing BLOCK_FLAG_V2_FASTSCAN); rebuild index for v2 FastScan",
        ));
    }
    if verify_crcs {
        verify_block_crcs(&blocks)?;
    }
    let mut ivf = finish_loaded_ivf(decode_ivf_meta_raw(dir)?, blocks.len())?;
    if ivf.active_per_block == 0.0 && !blocks.is_empty() {
        let active: u64 = blocks.iter().map(|b| b.active_count() as u64).sum();
        ivf.active_per_block = active as f64 / blocks.len() as f64;
    }
    Ok((blocks, ivf))
}

/// Load IVF slab + routing table previously written by [`save_ivf_index`] into an owned `Vec`.
pub fn load_ivf_index(dir: impl AsRef<Path>) -> std::io::Result<(Vec<PaxBlock64>, IvfIndex)> {
    load_ivf_index_verified(dir, false)
}

/// Like [`load_ivf_index`], optionally verifying every `PaxBlock64` CRC32 checksum in parallel
/// when `verify_crcs` is `true` (recommended when opening downloaded/untrusted indexes).
pub fn load_ivf_index_verified(
    dir: impl AsRef<Path>,
    verify_crcs: bool,
) -> std::io::Result<(Vec<PaxBlock64>, IvfIndex)> {
    let dir = dir.as_ref();
    let meta = fs::metadata(dir.join("blocks.bin"))?;
    let size = meta.len() as usize;
    if !size.is_multiple_of(BLOCK_BYTES) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("blocks.bin size {size} not multiple of {BLOCK_BYTES}"),
        ));
    }
    let n = size / BLOCK_BYTES;
    let mut blocks = vec![PaxBlock64::zeroed(); n];
    {
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        File::open(dir.join("blocks.bin"))?.read_exact(dst)?;
    }
    if blocks.first().is_some_and(|b| !b.is_v2_fastscan()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "legacy v1 PaxBlock64 slab detected (missing BLOCK_FLAG_V2_FASTSCAN); rebuild index for v2 FastScan",
        ));
    }
    if verify_crcs {
        verify_block_crcs(&blocks)?;
    }
    let mut ivf = finish_loaded_ivf(decode_ivf_meta_raw(dir)?, blocks.len())?;
    if ivf.active_per_block == 0.0 && !blocks.is_empty() {
        let active: u64 = blocks.iter().map(|b| b.active_count() as u64).sum();
        ivf.active_per_block = active as f64 / blocks.len() as f64;
    }
    Ok((blocks, ivf))
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

fn emeans_hyperparams(n: usize, k: usize, t: usize) -> (usize, f32) {
    // Table 2 (arXiv:2611.09501): B = b_c * k^{b_k} * n^{b_n} * T^{b_t}
    // b_c=0.035, b_k=0.13, b_n=0.88, b_t=0.81  (n ≤ 2M)
    let n_f = n as f64;
    let k_f = k as f64;
    let t_f = t.max(1) as f64;
    let mut b = 0.035 * k_f.powf(0.13) * n_f.powf(0.88) * t_f.powf(0.81);
    if n > 2_000_000 {
        b /= 8.0;
    }
    let mut batch = nearest_pow2(b.round().max(1.0) as usize);
    // Cap batch for CPU refine cost: Stage-B is O(B·M·D). Keep SGEMM-friendly
    // multiples of ASSIGN_BATCH without blowing the 4-core host.
    let max_b = (n / 4).clamp(1, 8192);
    let min_b = 32usize.min(max_b).max(1);
    batch = batch.clamp(min_b, max_b);
    if batch >= ASSIGN_BATCH {
        batch = (batch / ASSIGN_BATCH) * ASSIGN_BATCH;
        batch = batch.max(ASSIGN_BATCH).min(max_b);
    }

    // α0 = min(a_c * k^{a_k} * B^{a_B} * n^{a_n} * T^{a_T}, 1)
    // a_c=0.824, a_k=-0.46, a_B=0.90, a_n=-0.45, a_T=-0.11
    let alpha0 =
        (0.824 * k_f.powf(-0.46) * (batch as f64).powf(0.90) * n_f.powf(-0.45) * t_f.powf(-0.11))
            .clamp(1e-4, 1.0) as f32;
    (batch, alpha0)
}

fn nearest_pow2(x: usize) -> usize {
    if x <= 1 {
        return 1;
    }
    let lo = 1usize << x.ilog2();
    let hi = lo << 1;
    if x - lo <= hi - x {
        lo
    } else {
        hi
    }
}

fn cosine_alpha(alpha0: f32, t: usize, m: usize) -> f32 {
    // α(t) = α0 * (ε + (1-ε) * ½ (1 + cos(π t / M))), ε = 0.1
    let m = m.max(1) as f64;
    let t = (t as f64).min(m - 1.0);
    let eps = 0.1;
    let frac = eps + (1.0 - eps) * 0.5 * (1.0 + (std::f64::consts::PI * t / m).cos());
    (alpha0 as f64 * frac).clamp(1e-6, 1.0) as f32
}

fn revive_dead_clusters(
    n_ema: &mut [f32],
    s_ema: &mut [f32],
    centroids: &mut [f32],
    centroids_mrl: &mut [f32],
    nlist: usize,
    d: usize,
    rng: &mut ChaCha8Rng,
) {
    let mean_n = n_ema.iter().sum::<f32>() / nlist.max(1) as f32;
    let thresh = 0.15 * mean_n;
    let dead: Vec<usize> = (0..nlist).filter(|&c| n_ema[c] < thresh).collect();
    if dead.is_empty() {
        return;
    }
    // Donor sampled proportional to N_j among healthy clusters.
    let mut donor_ids: Vec<usize> = (0..nlist).filter(|&c| n_ema[c] >= thresh).collect();
    if donor_ids.is_empty() {
        donor_ids = (0..nlist).collect();
    }
    let delta = 1e-3f32; // slightly above bf16 eps for f32 stability
    for &dead_c in &dead {
        let total: f32 = donor_ids.iter().map(|&c| n_ema[c].max(1e-12)).sum();
        let mut r = rng.gen::<f32>() * total;
        let mut donor = donor_ids[0];
        for &c in &donor_ids {
            r -= n_ema[c].max(1e-12);
            if r <= 0.0 {
                donor = c;
                break;
            }
        }
        let db = donor * d;
        let zb = dead_c * d;
        // Child centroids via alternating ±δ (Faiss-style).
        for j in 0..d {
            let v = centroids[db + j];
            let s = if j % 2 == 0 { 1.0 + delta } else { 1.0 - delta };
            let t = if j % 2 == 0 { 1.0 - delta } else { 1.0 + delta };
            centroids[zb + j] = v * s;
            centroids[db + j] = v * t;
        }
        l2_normalize_inplace(&mut centroids[zb..zb + d]);
        l2_normalize_inplace(&mut centroids[db..db + d]);
        let half = (n_ema[donor] * 0.5).max(1e-10);
        n_ema[dead_c] = half;
        n_ema[donor] = half;
        for j in 0..d {
            s_ema[zb + j] = n_ema[dead_c] * centroids[zb + j];
            s_ema[db + j] = n_ema[donor] * centroids[db + j];
        }
    }
    refresh_mrl_prefixes(centroids, nlist, d, centroids_mrl);
}

fn extract_mrl_prefixes(centroids: &[f32], nlist: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nlist * MRL_CENTROID_DIMS];
    refresh_mrl_prefixes(centroids, nlist, d, &mut out);
    out
}

fn refresh_mrl_prefixes(centroids: &[f32], nlist: usize, d: usize, out: &mut [f32]) {
    debug_assert_eq!(out.len(), nlist * MRL_CENTROID_DIMS);
    for c in 0..nlist {
        let src = &centroids[c * d..c * d + MRL_CENTROID_DIMS];
        let dst = &mut out[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS];
        dst.copy_from_slice(src);
        l2_normalize_inplace(dst);
    }
}

fn l2_normalize_inplace(v: &mut [f32]) {
    let mut n2 = 0.0f32;
    for &x in v.iter() {
        n2 += x * x;
    }
    let inv = 1.0 / n2.sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
fn resolve_dot_full() -> fn(&[f32], &[f32], usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        |a, b, d| unsafe { dot_full_neon(a, b, d) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return |a, b, d| unsafe { dot_full_avx512(a, b, d) };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return |a, b, d| unsafe { dot_full_avx2(a, b, d) };
        }
        dot_full_scalar
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_full_scalar
    }
}

#[inline]
fn dot_full(a: &[f32], b: &[f32], d: usize) -> f32 {
    debug_assert!(a.len() >= d && b.len() >= d);
    resolve_dot_full()(a, b, d)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_full_neon(a: &[f32], b: &[f32], d: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= d {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
        i += 16;
    }
    while i + 4 <= d {
        acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        i += 4;
    }
    let mut ip = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < d {
        ip += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    ip
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn dot_full_scalar(a: &[f32], b: &[f32], d: usize) -> f32 {
    let mut ip = 0.0f32;
    let mut i = 0;
    while i + 4 <= d {
        ip += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < d {
        ip += a[i] * b[i];
        i += 1;
    }
    ip
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_full_avx512(a: &[f32], b: &[f32], d: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let mut acc = _mm512_setzero_ps();
    while i + 16 <= d {
        let va = _mm512_loadu_ps(a.as_ptr().add(i));
        let vb = _mm512_loadu_ps(b.as_ptr().add(i));
        acc = _mm512_fmadd_ps(va, vb, acc);
        i += 16;
    }
    let mut ip = _mm512_reduce_add_ps(acc);
    while i < d {
        ip += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    ip
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_full_avx2(a: &[f32], b: &[f32], d: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    while i + 8 <= d {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    // Horizontal sum of AVX2 register.
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let sumss = _mm_add_ss(sums, shuf2);
    let mut ip = _mm_cvtss_f32(sumss);
    while i < d {
        ip += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    ip
}

fn score_mrl_prefix_all(query: &[f32], centroids_mrl: &[f32], nlist: usize) -> Vec<(f32, usize)> {
    let mut batch = [0.0f32; MRL_CENTROID_DIMS];
    batch.copy_from_slice(&query[..MRL_CENTROID_DIMS]);
    let mut scores = vec![0.0f32; nlist];
    sgemm_mrl_scores(&batch, 1, centroids_mrl, nlist, &mut scores);
    scores
        .into_iter()
        .enumerate()
        .map(|(c, s)| (s, c))
        .collect()
}

/// `scores[bsz, nlist] = batch_mrl[bsz, 64] * centroids_mrl^T[64, nlist]` via sgemm.
fn sgemm_mrl_scores(
    batch_mrl: &[f32],
    bsz: usize,
    centroids_mrl: &[f32],
    nlist: usize,
    scores: &mut [f32],
) {
    debug_assert_eq!(batch_mrl.len(), bsz * MRL_CENTROID_DIMS);
    debug_assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    debug_assert_eq!(scores.len(), bsz * nlist);
    // C = A * B, A: bsz×64, B: 64×nlist (centroids row-major nlist×64 → transpose view)
    unsafe {
        matrixmultiply::sgemm(
            bsz,
            MRL_CENTROID_DIMS,
            nlist,
            1.0,
            batch_mrl.as_ptr(),
            MRL_CENTROID_DIMS as isize,
            1,
            centroids_mrl.as_ptr(),
            1,
            MRL_CENTROID_DIMS as isize,
            0.0,
            scores.as_mut_ptr(),
            nlist as isize,
            1,
        );
    }
}

/// `n_coarse = (nlist / 128).max(16)`, capped at `nlist`.
pub fn omeans_n_coarse(nlist: usize) -> usize {
    (nlist / OMEANS_CENTROIDS_PER_CELL)
        .max(16)
        .min(nlist)
        .max(1)
}

/// Few-iteration 64-d k-means over MRL prefixes → CSR coarse cells.
pub fn build_omeans_coarse(centroids_mrl: &[f32], nlist: usize, seed: u64) -> OMeansCoarse {
    assert_eq!(centroids_mrl.len(), nlist * MRL_CENTROID_DIMS);
    let n_coarse = omeans_n_coarse(nlist);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    // Init coarse centroids from strided fine prefixes.
    let mut coarse = vec![0.0f32; n_coarse * MRL_CENTROID_DIMS];
    for c in 0..n_coarse {
        let src = (c * nlist / n_coarse).min(nlist - 1);
        let dst = c * MRL_CENTROID_DIMS;
        coarse[dst..dst + MRL_CENTROID_DIMS].copy_from_slice(
            &centroids_mrl[src * MRL_CENTROID_DIMS..(src + 1) * MRL_CENTROID_DIMS],
        );
        l2_normalize_inplace(&mut coarse[dst..dst + MRL_CENTROID_DIMS]);
    }

    let mut assign = vec![0u16; nlist];
    for _ in 0..OMEANS_COARSE_ITERS {
        // Assign each fine centroid to nearest coarse cell (SGEMM  nlist×n_coarse).
        let mut scores = vec![0.0f32; nlist * n_coarse];
        sgemm_mrl_scores(centroids_mrl, nlist, &coarse, n_coarse, &mut scores);
        for i in 0..nlist {
            let mut best = 0usize;
            let mut best_ip = f32::NEG_INFINITY;
            for c in 0..n_coarse {
                let s = scores[i * n_coarse + c];
                if s > best_ip {
                    best_ip = s;
                    best = c;
                }
            }
            assign[i] = best as u16;
        }

        // Update means.
        let mut sums = vec![0.0f32; n_coarse * MRL_CENTROID_DIMS];
        let mut counts = vec![0u32; n_coarse];
        for i in 0..nlist {
            let c = assign[i] as usize;
            counts[c] += 1;
            let base = c * MRL_CENTROID_DIMS;
            let src = &centroids_mrl[i * MRL_CENTROID_DIMS..(i + 1) * MRL_CENTROID_DIMS];
            for j in 0..MRL_CENTROID_DIMS {
                sums[base + j] += src[j];
            }
        }
        for c in 0..n_coarse {
            let base = c * MRL_CENTROID_DIMS;
            if counts[c] == 0 {
                // Revive empty cell from a random fine centroid.
                let src = rng.gen_range(0..nlist);
                coarse[base..base + MRL_CENTROID_DIMS].copy_from_slice(
                    &centroids_mrl[src * MRL_CENTROID_DIMS..(src + 1) * MRL_CENTROID_DIMS],
                );
            } else {
                let inv = 1.0 / counts[c] as f32;
                for j in 0..MRL_CENTROID_DIMS {
                    coarse[base + j] = sums[base + j] * inv;
                }
            }
            l2_normalize_inplace(&mut coarse[base..base + MRL_CENTROID_DIMS]);
        }
    }

    // Final assign + CSR pack (stable order by cell, then fine id).
    let mut scores = vec![0.0f32; nlist * n_coarse];
    sgemm_mrl_scores(centroids_mrl, nlist, &coarse, n_coarse, &mut scores);
    for i in 0..nlist {
        let mut best = 0usize;
        let mut best_ip = f32::NEG_INFINITY;
        for c in 0..n_coarse {
            let s = scores[i * n_coarse + c];
            if s > best_ip {
                best_ip = s;
                best = c;
            }
        }
        assign[i] = best as u16;
    }

    let mut buckets: Vec<Vec<u16>> = vec![Vec::new(); n_coarse];
    for (i, &c) in assign.iter().enumerate() {
        buckets[c as usize].push(i as u16);
    }
    let mut cell_offsets = Vec::with_capacity(n_coarse + 1);
    let mut cell_members = Vec::with_capacity(nlist);
    let mut members_mrl = vec![0.0f32; nlist * MRL_CENTROID_DIMS];
    cell_offsets.push(0);
    for b in &buckets {
        for &cid in b {
            let dst = cell_members.len() * MRL_CENTROID_DIMS;
            let c = cid as usize;
            members_mrl[dst..dst + MRL_CENTROID_DIMS].copy_from_slice(
                &centroids_mrl[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS],
            );
            cell_members.push(cid);
        }
        cell_offsets.push(cell_members.len() as u32);
    }

    OMeansCoarse {
        n_coarse,
        coarse_centroids: coarse,
        cell_offsets,
        cell_members,
        members_mrl,
    }
}

#[allow(clippy::too_many_arguments)]
fn select_clusters_omeans(
    query: &[f32],
    centroid_stride: usize,
    d: usize,
    centroids: &[f32],
    centroids_mrl: &[f32],
    coarse: &OMeansCoarse,
    nprobe: usize,
    m_refine: usize,
    probe_cells: usize,
) -> Vec<usize> {
    let n_coarse = coarse.n_coarse;
    let probe = probe_cells.clamp(1, n_coarse);

    let mut batch_mrl = [0.0f32; MRL_CENTROID_DIMS];
    batch_mrl.copy_from_slice(&query[..MRL_CENTROID_DIMS]);
    let mut cell_scores = vec![0.0f32; n_coarse];
    sgemm_mrl_scores(
        &batch_mrl,
        1,
        &coarse.coarse_centroids,
        n_coarse,
        &mut cell_scores,
    );

    let mut cells: Vec<(f32, usize)> = cell_scores
        .into_iter()
        .enumerate()
        .map(|(c, s)| (s, c))
        .collect();
    if probe < n_coarse {
        cells.select_nth_unstable_by(probe, |a, b| b.0.total_cmp(&a.0));
    }
    cells.truncate(probe);

    let mut fine: Vec<(f32, usize)> = Vec::with_capacity(probe * OMEANS_CENTROIDS_PER_CELL);
    let use_packed = !coarse.members_mrl.is_empty();
    for &(_, cell) in &cells {
        let members = coarse.cell_members(cell);
        if use_packed {
            // Contiguous CSR member prefixes: sequential L1/L2 cache-line scan.
            let mem_mrl = coarse.cell_members_mrl(cell);
            for (j, &cid) in members.iter().enumerate() {
                let ip = dot_full(
                    &batch_mrl,
                    &mem_mrl[j * MRL_CENTROID_DIMS..(j + 1) * MRL_CENTROID_DIMS],
                    MRL_CENTROID_DIMS,
                );
                fine.push((ip, cid as usize));
            }
        } else {
            for &cid in members {
                let c = cid as usize;
                let ip = dot_full(
                    &batch_mrl,
                    &centroids_mrl[c * MRL_CENTROID_DIMS..(c + 1) * MRL_CENTROID_DIMS],
                    MRL_CENTROID_DIMS,
                );
                fine.push((ip, c));
            }
        }
    }
    if fine.is_empty() {
        return Vec::new();
    }
    let k = m_refine.min(fine.len());
    if k < fine.len() {
        fine.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
    }

    let mut refined: Vec<(f32, usize)> = fine
        .into_iter()
        .take(k)
        .map(|(_, c)| {
            let ip = dot_full(
                query,
                &centroids[c * centroid_stride..c * centroid_stride + d],
                d,
            );
            (ip, c)
        })
        .collect();
    let k2 = nprobe.min(refined.len());
    if k2 < refined.len() {
        refined.select_nth_unstable_by(k2, |a, b| b.0.total_cmp(&a.0));
        refined.truncate(k2);
    }
    refined.sort_by(|a, b| b.0.total_cmp(&a.0));
    refined.into_iter().map(|(_, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emeans_separates_two_blobs() {
        let mut data = Vec::new();
        for _ in 0..50 {
            let mut a = vec![0.0f32; 64];
            a[0] = 1.0;
            data.push(a);
            let mut b = vec![0.0f32; 64];
            b[1] = 1.0;
            data.push(b);
        }
        let fit = fit_emeans_assign(|i| data[i].as_slice(), data.len(), 2, 64, 3, 7);
        assert_eq!(fit.centroids.len(), 2 * 64);
        assert_eq!(fit.centroids_mrl.len(), 2 * 64);
        let c0 = fit.assignments.iter().filter(|&&c| c == 0).count();
        let c1 = fit.assignments.iter().filter(|&&c| c == 1).count();
        assert!(c0 > 20 && c1 > 20, "c0={c0} c1={c1}");
    }

    #[test]
    fn assign_batch_prefers_matching_prefix() {
        let nlist = 4;
        let d = 64;
        let mut centroids = vec![0.0f32; nlist * d];
        for c in 0..nlist {
            centroids[c * d + c] = 1.0;
            l2_normalize_inplace(&mut centroids[c * d..c * d + d]);
        }
        let mrl = extract_mrl_prefixes(&centroids, nlist, d);
        let mut batch = vec![0.0f32; 2 * d];
        batch[0] = 1.0; // → cluster 0
        batch[d + 2] = 1.0; // → cluster 2
        let a = assign_centroids_mrl_batch(&batch, 2, d, &centroids, &mrl, nlist);
        assert_eq!(a[0], 0);
        assert_eq!(a[1], 2);
    }

    #[test]
    fn select_clusters_twostage_returns_nprobe() {
        let nlist = 300;
        let d = 64;
        let mut centroids = vec![0.0f32; nlist * d];
        for c in 0..nlist {
            centroids[c * d] = (c as f32).sin();
            centroids[c * d + 1] = (c as f32).cos();
            l2_normalize_inplace(&mut centroids[c * d..c * d + d]);
        }
        let centroids_mrl = extract_mrl_prefixes(&centroids, nlist, d);
        let ivf = IvfIndex {
            nlist,
            cluster_dims: d,
            centroids,
            centroids_mrl,
            cluster_ranges: (0..nlist as u32).map(|i| (i, i + 1)).collect(),
            row_perm: (0..nlist as u32).collect(),
            cluster_radius: vec![0.0; nlist],
            pass1_secs: 0.0,
            active_per_block: 64.0,
            omeans: None,
            next_id: nlist as u64,
        };
        let mut q = vec![0.0f32; d];
        q[0] = 1.0;
        let sel = ivf.select_clusters(&q, 8);
        assert_eq!(sel.len(), 8);
    }

    #[test]
    fn select_clusters_returns_nprobe() {
        let ivf = IvfIndex {
            nlist: 4,
            cluster_dims: 64,
            centroids: {
                let mut c = vec![0.0f32; 4 * 64];
                c[0] = 1.0;
                c[64 + 1] = 1.0;
                c[128] = -1.0;
                c[192 + 1] = -1.0;
                for i in 0..4 {
                    l2_normalize_inplace(&mut c[i * 64..(i + 1) * 64]);
                }
                c
            },
            centroids_mrl: Vec::new(),
            cluster_ranges: vec![(0, 1), (1, 2), (2, 3), (3, 4)],
            row_perm: (0..4).collect(),
            cluster_radius: vec![0.0; 4],
            pass1_secs: 0.0,
            active_per_block: 1.0,
            omeans: None,
            next_id: 4,
        };
        let mut ivf = ivf;
        ivf.ensure_mrl_prefix();
        let mut q = vec![0.0f32; 64];
        q[0] = 0.9;
        q[1] = 0.1;
        let sel = ivf.select_clusters(&q, 2);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0], 0);
    }

    #[test]
    fn hyperparams_reasonable_for_1m_1024() {
        let (b, a) = emeans_hyperparams(1_000_000, 1024, 3);
        assert!(b >= 256, "B={b}");
        assert!(a > 0.0 && a <= 1.0, "alpha0={a}");
    }

    fn synthetic_centroids(nlist: usize, d: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        // Hierarchical: n_coarse hubs + noisy children — matches o-means coarse geometry.
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n_coarse = omeans_n_coarse(nlist);
        let mut hubs = vec![0.0f32; n_coarse * d];
        for c in 0..n_coarse {
            let base = c * d;
            for j in 0..d {
                hubs[base + j] = rng.gen::<f32>() * 2.0 - 1.0;
            }
            l2_normalize_inplace(&mut hubs[base..base + d]);
        }
        let mut centroids = vec![0.0f32; nlist * d];
        for c in 0..nlist {
            let hub = c % n_coarse;
            let base = c * d;
            let hbase = hub * d;
            for j in 0..d {
                centroids[base + j] = hubs[hbase + j] + 0.05 * (rng.gen::<f32>() * 2.0 - 1.0);
            }
            l2_normalize_inplace(&mut centroids[base..base + d]);
        }
        let mrl = extract_mrl_prefixes(&centroids, nlist, d);
        (centroids, mrl)
    }

    fn synthetic_queries_near_centroids(
        centroids: &[f32],
        nlist: usize,
        d: usize,
        n: usize,
        seed: u64,
    ) -> Vec<f32> {
        // Pass-2-like vectors: near some centroid (not uniform on the sphere).
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut out = vec![0.0f32; n * d];
        for i in 0..n {
            let c = rng.gen_range(0..nlist);
            let base = i * d;
            let cbase = c * d;
            for j in 0..d {
                out[base + j] = centroids[cbase + j] + 0.08 * (rng.gen::<f32>() * 2.0 - 1.0);
            }
            l2_normalize_inplace(&mut out[base..base + d]);
        }
        out
    }

    fn agreement_rate(flat: &[u16], omeans: &[u16]) -> f64 {
        assert_eq!(flat.len(), omeans.len());
        let agree = flat
            .iter()
            .zip(omeans.iter())
            .filter(|(a, b)| a == b)
            .count();
        agree as f64 / flat.len() as f64
    }

    #[test]
    fn omeans_n_coarse_for_16384() {
        assert_eq!(omeans_n_coarse(16_384), 128);
        assert_eq!(omeans_n_coarse(4_096), 32);
        assert_eq!(omeans_n_coarse(2_000), 16);
    }

    #[test]
    fn omeans_agreement_vs_flat_k4096() {
        let nlist = 4_096;
        let d = 768;
        let nq = 2_048;
        let (centroids, mrl) = synthetic_centroids(nlist, d, 11);
        let coarse = build_omeans_coarse(&mrl, nlist, 22);
        assert!(coarse.is_valid(nlist));
        let queries = synthetic_queries_near_centroids(&centroids, nlist, d, nq, 33);
        let flat = assign_centroids_mrl_batch(&queries, nq, d, &centroids, &mrl, nlist);
        let om = assign_centroids_omeans_batch(
            &queries,
            nq,
            d,
            &centroids,
            &mrl,
            nlist,
            &coarse,
            OMEANS_PROBE_CELLS,
        );
        let rate = agreement_rate(&flat, &om);
        assert!(
            rate >= 0.98,
            "o-means agreement {rate:.4} < 0.98 at k={nlist}"
        );
    }

    #[test]
    fn omeans_agreement_vs_flat_k16384() {
        let nlist = 16_384;
        let d = 768;
        let nq = 2_048;
        let (centroids, mrl) = synthetic_centroids(nlist, d, 44);
        let coarse = build_omeans_coarse(&mrl, nlist, 55);
        assert_eq!(coarse.n_coarse, 128);
        let queries = synthetic_queries_near_centroids(&centroids, nlist, d, nq, 66);
        let flat = assign_centroids_mrl_batch(&queries, nq, d, &centroids, &mrl, nlist);
        let om = assign_centroids_omeans_batch(
            &queries,
            nq,
            d,
            &centroids,
            &mrl,
            nlist,
            &coarse,
            OMEANS_PROBE_CELLS,
        );
        let rate = agreement_rate(&flat, &om);
        assert!(
            rate >= 0.98,
            "o-means agreement {rate:.4} < 0.98 at k={nlist}"
        );
    }

    #[test]
    fn omeans_threshold_keeps_flat_at_nlist_1024() {
        // nlist=1024 <= 2048 → auto path must stay flat MRL (bit-exact).
        let nlist = 1_024;
        let d = 64;
        let nq = 256;
        let (centroids, mrl) = synthetic_centroids(nlist, d, 77);
        let coarse = build_omeans_coarse(&mrl, nlist, 88);
        let queries = synthetic_queries_near_centroids(&centroids, nlist, d, nq, 99);
        let flat = assign_centroids_mrl_batch(&queries, nq, d, &centroids, &mrl, nlist);
        let auto = assign_centroids_auto_batch(
            &queries,
            nq,
            d,
            &centroids,
            &mrl,
            nlist,
            Some(&coarse),
            OMEANS_PROBE_CELLS,
        );
        assert_eq!(flat, auto);
    }

    #[test]
    fn select_clusters_omeans_returns_nprobe() {
        let nlist = 4_096;
        let d = 64;
        let (centroids, centroids_mrl) = synthetic_centroids(nlist, d, 101);
        let omeans = Some(build_omeans_coarse(&centroids_mrl, nlist, 102));
        let ivf = IvfIndex {
            nlist,
            cluster_dims: d,
            centroids,
            centroids_mrl,
            cluster_ranges: (0..nlist as u32).map(|i| (i, i + 1)).collect(),
            row_perm: (0..nlist as u32).collect(),
            cluster_radius: vec![0.0; nlist],
            pass1_secs: 0.0,
            active_per_block: 64.0,
            omeans,
            next_id: nlist as u64,
        };
        assert!(ivf.uses_omeans());
        let mut q = vec![0.0f32; d];
        q[0] = 1.0;
        let sel = ivf.select_clusters(&q, 64);
        assert_eq!(sel.len(), 64);
    }

    #[test]
    fn select_clusters_uses_cluster_dims_stride_for_prefix_query() {
        let nlist = 8;
        let cluster_dims = 256;
        let mut centroids = vec![0.0f32; nlist * cluster_dims];
        for c in 0..nlist {
            // Put distinct orthogonal unit spikes in dims 0..8 of each 256-d centroid.
            centroids[c * cluster_dims + c] = 1.0;
        }
        let centroids_mrl = extract_mrl_prefixes(&centroids, nlist, cluster_dims);
        let ivf = IvfIndex {
            nlist,
            cluster_dims,
            centroids,
            centroids_mrl,
            cluster_ranges: (0..nlist as u32).map(|i| (i, i + 1)).collect(),
            row_perm: (0..nlist as u32).collect(),
            cluster_radius: vec![0.0; nlist],
            pass1_secs: 0.0,
            active_per_block: 1.0,
            omeans: None,
            next_id: nlist as u64,
        };
        // Query with only 128 dims (< cluster_dims=256) matching centroid 5.
        let mut q = vec![0.0f32; 128];
        q[5] = 1.0;
        let sel = ivf.select_clusters(&q, 1);
        assert_eq!(sel, vec![5]);
    }
}
