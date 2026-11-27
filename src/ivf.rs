//! IVF coarse centroid routing over [`BlockHeader::coarse_cluster_id`].
//!
//! At ingest: CPU k-means on a configurable subspace (`cluster_dims`: 64-d MRL
//! prefix or full 768-d) → pack same-cluster vectors into contiguous
//! [`PaxBlock64`] ranges. At query: rank centroids, probe the top-`nprobe`
//! cluster slices through the existing scan kernel.

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crate::block::{PaxBlock64, BLOCK_BYTES, VECTORS_PER_BLOCK};
use crate::config::EngineConfig;
use crate::encoder::Encoder;
use crate::scan::{scan_block, QueryPlan, ScoredHit, Shortlist};

/// Persisted / in-memory IVF routing table for a packed PaxBlock slab.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvfIndex {
    pub nlist: usize,
    pub cluster_dims: usize,
    /// Row-major `nlist × cluster_dims` L2-normalized centroids.
    pub centroids: Vec<f32>,
    /// Per-cluster `[start_block, end_block)` ranges into the packed slab.
    pub cluster_ranges: Vec<(u32, u32)>,
    /// `packed_row → original corpus row` (length = n_vectors).
    pub row_perm: Vec<u32>,
    /// Per-cluster max ‖x − c‖ on the clustering subspace.
    pub cluster_radius: Vec<f32>,
}

impl IvfIndex {
    pub fn nprobe_clamped(&self, nprobe: usize) -> usize {
        nprobe.clamp(1, self.nlist.max(1))
    }

    /// Rank centroids by inner product with the query; return top-`nprobe` ids.
    ///
    /// Uses the full [`Self::cluster_dims`] (64-d prefix or full embed width).
    pub fn select_clusters(&self, query: &[f32], nprobe: usize) -> Vec<usize> {
        self.select_clusters_timed(query, nprobe).0
    }

    /// Like [`Self::select_clusters`], also returning wall time in milliseconds.
    pub fn select_clusters_timed(&self, query: &[f32], nprobe: usize) -> (Vec<usize>, f64) {
        use std::time::Instant;
        let t0 = Instant::now();
        let d = self.cluster_dims.min(query.len());
        let nprobe = self.nprobe_clamped(nprobe);
        let q = &query[..d];
        let cd = self.cluster_dims;
        // Parallel GEMV over centroids — 1024×768 is L3-resident but serial IP is ~0.6 ms.
        let mut scores: Vec<(f32, usize)> = (0..self.nlist)
            .into_par_iter()
            .map(|c| {
                let base = c * cd;
                let cent = &self.centroids[base..base + d];
                let mut ip = 0.0f32;
                let mut i = 0;
                while i + 4 <= d {
                    ip += q[i] * cent[i]
                        + q[i + 1] * cent[i + 1]
                        + q[i + 2] * cent[i + 2]
                        + q[i + 3] * cent[i + 3];
                    i += 4;
                }
                while i < d {
                    ip += q[i] * cent[i];
                    i += 1;
                }
                (ip, c)
            })
            .collect();
        let k = nprobe.min(scores.len());
        if k < scores.len() {
            scores.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            scores.truncate(k);
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        let ids = scores.into_iter().map(|(_, c)| c).collect();
        (ids, t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Map packed scan hits back to original corpus row ids.
    ///
    /// `row_perm` is block-major (`blocks × 64`), with `u32::MAX` for tombstoned slots.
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
    // Gather probed absolute block indices (deduped, sorted for prefetch locality).
    let mut idxs: Vec<usize> = Vec::new();
    for &c in clusters {
        let (lo, hi) = ivf.cluster_ranges[c];
        if lo >= hi {
            continue;
        }
        let lo_i = lo as usize;
        let hi_i = (hi as usize).min(blocks.len());
        for i in lo_i..hi_i {
            idxs.push(i);
        }
    }
    idxs.sort_unstable();
    idxs.dedup();

    let mut shortlist = Shortlist::new(cfg.shortlist_cand);
    if idxs.is_empty() {
        return shortlist.into_sorted();
    }

    // Parallel over probed blocks (same kernel as flat scan, sparse index set).
    let floor_tau = shortlist.threshold();
    let shards = (rayon::current_num_threads() * 2).max(8);
    let chunk = idxs.len().div_ceil(shards).max(1);
    let partials: Vec<Shortlist> = idxs
        .par_chunks(chunk)
        .map(|chunk_idxs| {
            let mut local = Shortlist::with_floor(cfg.shortlist_cand, floor_tau);
            for &bi in chunk_idxs {
                scan_block(
                    &blocks[bi],
                    bi as u32,
                    plan,
                    cfg,
                    &mut local,
                    None,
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

/// Fit k-means on `cluster_dims`-prefix of corpus rows; return centroids + assignments.
pub fn fit_assign_prefix<'a, F>(
    rows: F,
    n_rows: usize,
    nlist: usize,
    cluster_dims: usize,
    sample_n: usize,
    iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<u16>)
where
    F: Sync + Fn(usize) -> &'a [f32],
{
    let nlist = nlist.clamp(1, n_rows.max(1));
    let d = if n_rows == 0 {
        cluster_dims.max(1)
    } else {
        cluster_dims.min(rows(0).len()).max(1)
    };
    let sample_n = sample_n.min(n_rows).max(nlist);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut sample_idx: Vec<usize> = (0..sample_n)
        .map(|i| i * n_rows / sample_n)
        .collect();
    for i in 0..sample_n.min(1024) {
        let j = rng.gen_range(0..sample_n);
        sample_idx.swap(i % sample_n, j);
    }

    let mut centroids = vec![0.0f32; nlist * d];
    for c in 0..nlist {
        let row = rows(sample_idx[c % sample_n]);
        let base = c * d;
        let mut n2 = 0.0f32;
        for i in 0..d {
            centroids[base + i] = row[i];
            n2 += row[i] * row[i];
        }
        let inv = 1.0 / n2.sqrt().max(1e-12);
        for i in 0..d {
            centroids[base + i] *= inv;
        }
    }

    let mut assign_sample = vec![0u16; sample_n];
    for _ in 0..iters {
        for (si, &ri) in sample_idx.iter().enumerate() {
            assign_sample[si] = nearest_centroid(rows(ri), &centroids, nlist, d) as u16;
        }
        let mut sums = vec![0.0f32; nlist * d];
        let mut counts = vec![0u32; nlist];
        for (si, &ri) in sample_idx.iter().enumerate() {
            let c = assign_sample[si] as usize;
            counts[c] += 1;
            let row = rows(ri);
            let base = c * d;
            for i in 0..d {
                sums[base + i] += row[i];
            }
        }
        for c in 0..nlist {
            if counts[c] == 0 {
                let ri = sample_idx[rng.gen_range(0..sample_n)];
                let row = rows(ri);
                let base = c * d;
                let mut n2 = 0.0f32;
                for i in 0..d {
                    centroids[base + i] = row[i];
                    n2 += row[i] * row[i];
                }
                let inv = 1.0 / n2.sqrt().max(1e-12);
                for i in 0..d {
                    centroids[base + i] *= inv;
                }
                continue;
            }
            let base = c * d;
            let inv_n = 1.0 / counts[c] as f32;
            let mut n2 = 0.0f32;
            for i in 0..d {
                let v = sums[base + i] * inv_n;
                centroids[base + i] = v;
                n2 += v * v;
            }
            let inv = 1.0 / n2.sqrt().max(1e-12);
            for i in 0..d {
                centroids[base + i] *= inv;
            }
        }
    }

    let assignments: Vec<u16> = (0..n_rows)
        .into_par_iter()
        .map(|i| nearest_centroid(rows(i), &centroids, nlist, d) as u16)
        .collect();

    (centroids, assignments)
}

fn nearest_centroid(row: &[f32], centroids: &[f32], nlist: usize, d: usize) -> usize {
    let mut best = 0usize;
    let mut best_ip = f32::NEG_INFINITY;
    for c in 0..nlist {
        let base = c * d;
        let mut ip = 0.0f32;
        for i in 0..d {
            ip += row[i] * centroids[base + i];
        }
        if ip > best_ip {
            best_ip = ip;
            best = c;
        }
    }
    best
}

/// Encode corpus rows packed by IVF assignment; stamp `coarse_cluster_id` + radius.
///
/// `cluster_dims` selects the k-means subspace (e.g. 64 = MRL prefix, 768 = full Gemma).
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
    let row0 = rows(0);
    let d = cluster_dims
        .min(row0.len())
        .min(encoder.embed_dims())
        .max(1);
    let sample_n = (n_rows / 8).clamp(nlist.max(4096), 65_536);
    eprintln!("IVF fit: nlist={nlist} dims={d} sample={sample_n} n_rows={n_rows} …");
    let (centroids, assign) = fit_assign_prefix(&rows, n_rows, nlist, d, sample_n, 12, seed);
    let nlist = centroids.len() / d;

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nlist];
    for (i, &c) in assign.iter().enumerate() {
        buckets[c as usize].push(i as u32);
    }

    let mut blocks = Vec::new();
    // Block-major perm: index = block_idx * 64 + slot (u32::MAX = tombstone).
    let mut row_perm: Vec<u32> = Vec::new();
    let mut cluster_ranges = Vec::with_capacity(nlist);
    let mut cluster_radius = vec![0.0f32; nlist];

    for (c, bucket) in buckets.iter().enumerate() {
        let start_block = blocks.len() as u32;
        let mut max_r2 = 0.0f32;
        let cbase = c * d;
        for chunk in bucket.chunks(VECTORS_PER_BLOCK) {
            let mut refs: Vec<&[f32]> = Vec::with_capacity(chunk.len());
            let mut ts = Vec::with_capacity(chunk.len());
            let mut src = Vec::with_capacity(chunk.len());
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
                ts.push(ri);
                src.push(default_source);
                slot_rows[s] = ri;
            }
            let mut block = encoder.encode_block(&refs, &ts, &src);
            block.header.coarse_cluster_id = c as u16;
            let radius = max_r2.sqrt();
            block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
            block.recompute_crc();
            blocks.push(block);
            row_perm.extend_from_slice(&slot_rows);
        }
        cluster_ranges.push((start_block, blocks.len() as u32));
        cluster_radius[c] = max_r2.sqrt();
    }

    eprintln!(
        "IVF packed: {} blocks, nlist={nlist}, avg_blocks/cluster={:.1}",
        blocks.len(),
        blocks.len() as f64 / nlist.max(1) as f64
    );

    (
        blocks,
        IvfIndex {
            nlist,
            cluster_dims: d,
            centroids,
            cluster_ranges,
            row_perm,
            cluster_radius,
        },
    )
}

/// Persist IVF slab + routing table under `dir` (`blocks.bin` + `ivf.json`).
pub fn save_ivf_index(
    dir: impl AsRef<Path>,
    blocks: &[PaxBlock64],
    ivf: &IvfIndex,
) -> std::io::Result<()> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    let mut f = File::create(dir.join("blocks.bin"))?;
    for b in blocks {
        f.write_all(b.as_bytes())?;
    }
    let meta = serde_json::to_vec_pretty(ivf).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e)
    })?;
    fs::write(dir.join("ivf.json"), meta)?;
    Ok(())
}

/// Load IVF slab + routing table previously written by [`save_ivf_index`].
pub fn load_ivf_index(
    dir: impl AsRef<Path>,
) -> std::io::Result<(Vec<PaxBlock64>, IvfIndex)> {
    let dir = dir.as_ref();
    let meta = fs::metadata(dir.join("blocks.bin"))?;
    let size = meta.len() as usize;
    if size % BLOCK_BYTES != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("blocks.bin size {size} not multiple of {BLOCK_BYTES}"),
        ));
    }
    let n = size / BLOCK_BYTES;
    // `PaxBlock64` is `align(4096)`; allocate typed storage then read into it
    // (a `Vec<u8>` slice is not page-aligned, so `from_bytes` would fail).
    let mut blocks = vec![PaxBlock64::zeroed(); n];
    {
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        File::open(dir.join("blocks.bin"))?.read_exact(dst)?;
    }
    let meta = fs::read_to_string(dir.join("ivf.json"))?;
    let ivf: IvfIndex = serde_json::from_str(&meta).map_err(|e| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e)
    })?;
    Ok((blocks, ivf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_two_blobs() {
        let mut data = Vec::new();
        for _ in 0..50 {
            let mut a = vec![0.0f32; 64];
            a[0] = 1.0;
            data.push(a);
            let mut b = vec![0.0f32; 64];
            b[1] = 1.0;
            data.push(b);
        }
        let (centroids, assign) =
            fit_assign_prefix(|i| data[i].as_slice(), data.len(), 2, 64, 80, 8, 7);
        assert_eq!(centroids.len(), 2 * 64);
        let c0 = assign.iter().filter(|&&c| c == 0).count();
        let c1 = assign.iter().filter(|&&c| c == 1).count();
        assert!(c0 > 20 && c1 > 20, "c0={c0} c1={c1}");
    }

    #[test]
    fn select_clusters_returns_nprobe() {
        let ivf = IvfIndex {
            nlist: 4,
            cluster_dims: 2,
            centroids: vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0],
            cluster_ranges: vec![(0, 1), (1, 2), (2, 3), (3, 4)],
            row_perm: (0..4).collect(),
            cluster_radius: vec![0.0; 4],
        };
        let q = [0.9f32, 0.1];
        let sel = ivf.select_clusters(&q, 2);
        assert_eq!(sel.len(), 2);
        assert_eq!(sel[0], 0);
    }
}
