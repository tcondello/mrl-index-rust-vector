//! Streaming 37M FineWeb-Edu (`google/embeddinggemma-2`, 768-d) benchmark harness.
//!
//! Uses the locked zero-config production default stack (`EngineConfig::default()`):
//! - Mandatory zero-mean covariance SVD rotation (`OrthogonalRotation::fit_svd_from_sample`)
//! - `PaxBlock64` v2 (`64 B/vec`) + `e-means` / `o-means` IVF
//! - Auto-rank `Int8` Stage-2 (`512-d`, `516 B/vec`, `-33%` disk) under `ParallelPread` & `MmapPrefault`
//! - Clean-process Query RSS measurement across `1T` and `12T` (or `--mt-threads`)

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::Parser;
use half::f16;
use mrl_benchmarks::usearchwiki_e2e::rss_gb;
use mrl_index::block::{PaxBlock64, VECTORS_PER_BLOCK};
use mrl_index::eden::EdenFit;
use mrl_index::encoder::{EdenPrefixEncoder, Encoder};
use mrl_index::ivf::{
    assign_centroids_auto_batch, fit_emeans_assign_opts, load_ivf_index, save_ivf_index,
    scan_ivf_blocks_with_clusters, FitEmeansOpts, IvfIndex,
};
use mrl_index::pipeline::QueryPipeline;
use mrl_index::stage2::{Stage2Bits, Stage2Store, Stage2Writer};
use mrl_index::{EngineConfig, OrthogonalRotation, Stage2IoMode};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const DIMS: usize = 768;
const F16_ROW_BYTES: usize = DIMS * 2;
const BATCH_ROWS: usize = 8192;
const GT_K: usize = 100;
const WARMUP_QUERIES: usize = 50;
const SVD_SAMPLE_CAP: usize = 50_000;
const STAGE2_FILE: &str = "stage2_int8.bin";
const BUILD_META_FILE: &str = "build_meta.json";

#[derive(Parser, Debug)]
#[command(name = "fineweb_37m_bench")]
struct Cli {
    /// Directory containing `shard_000.f16bin .. shard_{N-1:03}.f16bin`.
    #[arg(long, default_value = "bench_data/fineweb_37m/shards")]
    shards_dir: PathBuf,

    /// Directory containing `queries.f32bin` and optional `gt_top100.ibin` / `gt_ids.i32bin`.
    #[arg(long, default_value = "bench_data/fineweb_37m")]
    data_dir: PathBuf,

    /// Output index directory (`blocks.bin`, `ivf.json`, `rotation.f32`, `stage2_int8.bin`).
    #[arg(long, default_value = "bench_indexes/fineweb_37m")]
    index_dir: PathBuf,

    /// Number of shards to ingest (`37` for 37M, `1` for dry run).
    #[arg(long, default_value_t = 37)]
    num_shards: usize,

    /// IVF cluster count (`8192` for 37M, `1024` for 1-shard dry run).
    #[arg(long, default_value_t = 8192)]
    nlist: usize,

    /// Pass-1 reservoir sample size across all shards.
    #[arg(long, default_value_t = 250_000)]
    sample_size: usize,

    /// Compute exact local top-100 ground truth if no GT file is present.
    #[arg(long)]
    compute_local_gt: bool,

    /// Skip index build and only run the retrieval benchmark sweep.
    #[arg(long)]
    bench_only: bool,

    /// Only build the index (and optional local GT); skip retrieval sweep.
    #[arg(long)]
    build_only: bool,

    /// Multi-thread count for MT sweep (defaults to available parallelism, e.g. 12 on M3 Pro).
    #[arg(long)]
    mt_threads: Option<usize>,

    /// Structured JSON report output path.
    #[arg(long, default_value = "bench_results/fineweb_37m_m3pro.json")]
    out_json: PathBuf,

    /// Markdown report output path.
    #[arg(long, default_value = "bench_results/fineweb_37m_m3pro.md")]
    out_md: PathBuf,

    /// Internal flag: run a single clean-process benchmark cell (`parallel_pread` or `mmap_prefault`).
    #[arg(long, hide = true)]
    internal_bench_mode: Option<String>,

    /// Internal flag: thread count label for the clean-process child cell.
    #[arg(long, hide = true)]
    internal_threads: Option<usize>,

    /// Internal flag: path where the child writes its JSON cell report.
    #[arg(long, hide = true)]
    internal_cell_out: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct ShardInfo {
    path: PathBuf,
    n_rows: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BuildReport {
    n_shards: usize,
    n_vectors: usize,
    nlist: usize,
    sample_size: usize,
    auto_stage2_dims: usize,
    stage2_bytes_per_vec: usize,
    svd_fit_s: f64,
    pass1_s: f64,
    pass2_s: f64,
    total_build_s: f64,
    peak_build_rss_gib: f64,
    pax_bytes: u64,
    stage2_bytes: u64,
    rotation_bytes: u64,
    ivf_meta_bytes: u64,
    uses_omeans: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SweepPoint {
    mode: String,
    threads: usize,
    nprobe: usize,
    shortlist: usize,
    funnel: usize,
    mean_ms: f64,
    p99_ms: f64,
    qps: f64,
    rotate_query_ms: f64,
    sl_cov_at_10: f64,
    r_at_10: f64,
    r_at_100: f64,
    query_rss_mib: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FullReport {
    build: BuildReport,
    n_queries: usize,
    gt_source: String,
    sweep: Vec<SweepPoint>,
}

fn discover_shards(shards_dir: &Path, num_shards: usize) -> Result<Vec<ShardInfo>> {
    let mut shards = Vec::with_capacity(num_shards);
    for i in 0..num_shards {
        let path = shards_dir.join(format!("shard_{i:03}.f16bin"));
        let meta = fs::metadata(&path)
            .with_context(|| format!("missing shard file {}", path.display()))?;
        let bytes = meta.len() as usize;
        if !bytes.is_multiple_of(F16_ROW_BYTES) {
            bail!(
                "shard {} size ({bytes} B) not divisible by {F16_ROW_BYTES}",
                path.display()
            );
        }
        shards.push(ShardInfo {
            path,
            n_rows: bytes / F16_ROW_BYTES,
        });
    }
    Ok(shards)
}

fn decode_f16_batch(raw: &[u8], out: &mut [f32]) {
    let n_elems = raw.len() / 2;
    assert_eq!(out.len(), n_elems);
    out.par_chunks_mut(DIMS * 64)
        .enumerate()
        .for_each(|(ci, dst)| {
            let start = ci * DIMS * 64;
            for (k, slot) in dst.iter_mut().enumerate() {
                let off = (start + k) * 2;
                let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
                *slot = f16::from_bits(bits).to_f32();
            }
        });
}

fn load_queries(path: &Path) -> Result<(Vec<f32>, usize)> {
    let bytes = fs::read(path).with_context(|| format!("read queries {}", path.display()))?;
    if bytes.len() % (DIMS * 4) != 0 {
        bail!(
            "queries file {} size {} not divisible by {}",
            path.display(),
            bytes.len(),
            DIMS * 4
        );
    }
    let nq = bytes.len() / (DIMS * 4);
    let mut out = vec![0.0f32; nq * DIMS];
    for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok((out, nq))
}

fn resolve_gt_path(data_dir: &Path, index_dir: &Path) -> Option<PathBuf> {
    [
        data_dir.join("gt_top100.ibin"),
        data_dir.join("gt_ids.i32bin"),
        index_dir.join("gt_top100.ibin"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

fn load_gt(path: &Path, nq: usize) -> Result<Vec<Vec<usize>>> {
    let bytes = fs::read(path).with_context(|| format!("read GT {}", path.display()))?;
    if bytes.len() < nq * GT_K * 4 {
        bail!(
            "GT file {} too small: {} bytes < {} ({nq} × {GT_K} × 4)",
            path.display(),
            bytes.len(),
            nq * GT_K * 4
        );
    }
    let mut gt = Vec::with_capacity(nq);
    for qi in 0..nq {
        let mut row = Vec::with_capacity(GT_K);
        let base = qi * GT_K * 4;
        for j in 0..GT_K {
            let off = base + j * 4;
            let id =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as usize;
            row.push(id);
        }
        gt.push(row);
    }
    Ok(gt)
}

#[derive(Clone, Copy)]
struct MinHeapItem(f32, u32);

impl PartialEq for MinHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits() && self.1 == other.1
    }
}
impl Eq for MinHeapItem {}
impl PartialOrd for MinHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so BinaryHeap acts as a min-heap on score.
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| self.1.cmp(&other.1))
    }
}

/// Compute exact top-100 inner-product ground truth across the streamed shards using `sgemm`.
fn compute_local_gt(
    shards: &[ShardInfo],
    queries: &[f32],
    nq: usize,
    out_path: &Path,
) -> Result<()> {
    let t0 = Instant::now();
    eprintln!(
        "[gt] Computing exact top-{GT_K} ground truth for {nq} queries across {} shard(s)...",
        shards.len()
    );
    let mut heaps: Vec<BinaryHeap<MinHeapItem>> = (0..nq)
        .map(|_| BinaryHeap::with_capacity(GT_K + 1))
        .collect();

    let mut raw_buf = vec![0u8; BATCH_ROWS * F16_ROW_BYTES];
    let mut f32_buf = vec![0.0f32; BATCH_ROWS * DIMS];
    let mut scores = vec![0.0f32; nq * BATCH_ROWS];
    let mut global_id = 0usize;

    for (si, shard) in shards.iter().enumerate() {
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, File::open(&shard.path)?);
        let mut rem = shard.n_rows;
        while rem > 0 {
            let take = rem.min(BATCH_ROWS);
            reader.read_exact(&mut raw_buf[..take * F16_ROW_BYTES])?;
            decode_f16_batch(
                &raw_buf[..take * F16_ROW_BYTES],
                &mut f32_buf[..take * DIMS],
            );

            // scores[nq × take] = queries[nq × DIMS] · f32_buf^T[DIMS × take]
            let q_ptr = queries.as_ptr() as usize;
            let x_ptr = f32_buf.as_ptr() as usize;
            const Q_BLK: usize = 64;
            scores[..nq * take]
                .par_chunks_mut(Q_BLK * take)
                .enumerate()
                .for_each(|(bi, s_chunk)| {
                    let q0 = bi * Q_BLK;
                    let m = s_chunk.len() / take;
                    unsafe {
                        matrixmultiply::sgemm(
                            m,
                            DIMS,
                            take,
                            1.0,
                            (q_ptr as *const f32).add(q0 * DIMS),
                            DIMS as isize,
                            1,
                            x_ptr as *const f32,
                            1,
                            DIMS as isize,
                            0.0,
                            s_chunk.as_mut_ptr(),
                            take as isize,
                            1,
                        );
                    }
                });

            heaps.par_iter_mut().enumerate().for_each(|(qi, heap)| {
                let row = &scores[qi * take..(qi + 1) * take];
                for (j, &sc) in row.iter().enumerate() {
                    let id = (global_id + j) as u32;
                    if heap.len() < GT_K {
                        heap.push(MinHeapItem(sc, id));
                    } else if let Some(&top) = heap.peek() {
                        if sc > top.0 {
                            heap.pop();
                            heap.push(MinHeapItem(sc, id));
                        }
                    }
                }
            });

            global_id += take;
            rem -= take;
        }
        eprintln!(
            "[gt] shard {}/{} done ({global_id} vecs, {:.1}s)",
            si + 1,
            shards.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    // Headerless raw little-endian u32 matrix (`nq * GT_K * 4` bytes; distinct from FAISS `.ibin`
    // which prepends an 8-byte `(n, k)` header).
    let mut out_bytes = Vec::with_capacity(nq * GT_K * 4);
    for heap in heaps {
        let mut items: Vec<MinHeapItem> = heap.into_vec();
        items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for item in items.iter().take(GT_K) {
            out_bytes.extend_from_slice(&item.1.to_le_bytes());
        }
    }
    fs::write(out_path, &out_bytes)?;
    eprintln!(
        "[gt] Wrote {} ({:.2} MiB) in {:.1}s",
        out_path.display(),
        out_bytes.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Pass-1 reservoir sample: deterministic uniform stride across all shards.
fn sample_shards(
    shards: &[ShardInfo],
    total_rows: usize,
    target_sample: usize,
) -> Result<(Vec<f32>, usize)> {
    let n_sample = target_sample.min(total_rows);
    let mut out = vec![0.0f32; n_sample * DIMS];
    let mut raw_row = [0u8; F16_ROW_BYTES];
    let mut written = 0usize;
    let mut shard_start = 0usize;

    // Distribute sample counts proportionally per shard.
    for shard in shards {
        let shard_end = shard_start + shard.n_rows;
        let target_end = ((shard_end as u128 * n_sample as u128) / total_rows as u128) as usize;
        let take = target_end.saturating_sub(written);
        if let Some(step) = shard.n_rows.checked_div(take) {
            let mut f = File::open(&shard.path)?;
            let step = step.max(1);
            for k in 0..take {
                let row_idx = (k * step).min(shard.n_rows - 1);
                f.seek(SeekFrom::Start((row_idx * F16_ROW_BYTES) as u64))?;
                f.read_exact(&mut raw_row)?;
                let dst = &mut out[written * DIMS..(written + 1) * DIMS];
                for d in 0..DIMS {
                    let bits = u16::from_le_bytes([raw_row[d * 2], raw_row[d * 2 + 1]]);
                    dst[d] = f16::from_bits(bits).to_f32();
                }
                written += 1;
            }
        }
        shard_start = shard_end;
    }
    out.truncate(written * DIMS);
    Ok((out, written))
}

fn build_index(cli: &Cli, shards: &[ShardInfo]) -> Result<BuildReport> {
    let t_total = Instant::now();
    let total_rows: usize = shards.iter().map(|s| s.n_rows).sum();
    fs::create_dir_all(&cli.index_dir)?;

    // Zero-config production default stack!
    let cfg = EngineConfig {
        stage2_rerank: true,
        shortlist_cand: 1024,
        stage2_top_k: 256,
        ivf_nlist: Some(cli.nlist),
        ivf_nprobe: Some(64.min(cli.nlist)),
        ..EngineConfig::default()
    };
    cfg.validate().map_err(|e| anyhow::anyhow!(e))?;
    assert_eq!(cfg.embed_dims, DIMS);
    assert_eq!(cfg.stage2_bits, 8);
    assert_eq!(cfg.stage2_io_mode, Stage2IoMode::ParallelPread);
    assert_eq!(cfg.stage2_dims, None);

    let mut peak_rss = rss_gb();

    // --- Pass 1: Sample → Covariance SVD → Auto-rank stage2_dims → EDEN → e-means/o-means ---
    let t_p1 = Instant::now();
    eprintln!(
        "[build] Pass 1: sampling {} rows across {} shard(s) (total N={total_rows}, nlist={})...",
        cli.sample_size.min(total_rows),
        shards.len(),
        cli.nlist
    );
    let (sample_raw, n_sample) = sample_shards(shards, total_rows, cli.sample_size)?;
    peak_rss = peak_rss.max(rss_gb());

    let svd_n = n_sample.min(SVD_SAMPLE_CAP);
    let svd_stride = (n_sample / svd_n).max(1);
    let mut svd_sample = Vec::with_capacity(svd_n * DIMS);
    for i in 0..svd_n {
        let src_i = (i * svd_stride).min(n_sample - 1);
        svd_sample.extend_from_slice(&sample_raw[src_i * DIMS..(src_i + 1) * DIMS]);
    }
    let t_svd = Instant::now();
    let rotation = OrthogonalRotation::fit_svd_from_sample(&svd_sample, svd_n, DIMS)
        .map_err(|e| anyhow::anyhow!(e))?;
    let svd_fit_s = t_svd.elapsed().as_secs_f64();
    let auto_stage2_dims = cfg.resolve_stage2_dims(&rotation);
    rotation.save_dir(&cli.index_dir)?;
    drop(svd_sample);
    eprintln!(
        "[build] SVD fit done in {svd_fit_s:.3}s -> auto stage2_dims = {auto_stage2_dims} ({} B/vec)",
        auto_stage2_dims + 4
    );

    let sample_rot = rotation.rotate_batch(&sample_raw, n_sample);
    drop(sample_raw);
    peak_rss = peak_rss.max(rss_gb());

    let eden = EdenFit::fit_prefix(
        (0..n_sample).map(|i| &sample_rot[i * DIMS..(i + 1) * DIMS]),
        4,
        cfg.eden_seed,
    );
    eden.save_json(cli.index_dir.join("eden_prefix.json"))?;

    let emeans_opts = FitEmeansOpts::from_engine(&cfg);
    let fit = fit_emeans_assign_opts(
        |i| &sample_rot[i * DIMS..(i + 1) * DIMS],
        n_sample,
        cli.nlist,
        DIMS,
        1,
        emeans_opts,
    );
    drop(sample_rot);
    let pass1_s = t_p1.elapsed().as_secs_f64();
    peak_rss = peak_rss.max(rss_gb());
    eprintln!(
        "[build] Pass 1 done in {pass1_s:.1}s (uses_omeans={}, peak_rss={peak_rss:.2} GiB)",
        fit.omeans.is_some()
    );

    // --- Pass 2: Stream shards → rotate_batch → assign → Stage2Writer + PaxBlock64 packing ---
    let t_p2 = Instant::now();
    let encoder = EdenPrefixEncoder::new(DIMS, eden);
    let bits = Stage2Bits::from_u8(cfg.stage2_bits).unwrap();
    let s2_path = cli.index_dir.join(STAGE2_FILE);
    let mut s2_writer = Stage2Writer::create(
        &s2_path,
        total_rows,
        auto_stage2_dims,
        cfg.stage2_quant_mode,
        bits,
    )?;
    let stage2_bpv = s2_writer.meta().bytes_per_vec;

    struct Pending {
        ids: Vec<u32>,
        f32s: Vec<f32>,
        max_r2: f32,
    }
    let mut pending: Vec<Option<Pending>> = (0..cli.nlist).map(|_| None).collect();
    let mut cluster_blocks: Vec<Vec<PaxBlock64>> = vec![Vec::new(); cli.nlist];
    let mut cluster_perms: Vec<Vec<[u32; VECTORS_PER_BLOCK]>> = vec![Vec::new(); cli.nlist];
    let mut cluster_radius = vec![0.0f32; cli.nlist];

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
            refs.push(&p.f32s[i * DIMS..(i + 1) * DIMS]);
        }
        let ts = p.ids.clone();
        let src = vec![0u32; n];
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

    let mut raw_buf = vec![0u8; BATCH_ROWS * F16_ROW_BYTES];
    let mut f32_buf = vec![0.0f32; BATCH_ROWS * DIMS];
    let mut rot_buf = vec![0.0f32; BATCH_ROWS * DIMS];
    let mut global_id = 0usize;

    for (si, shard) in shards.iter().enumerate() {
        let mut reader = BufReader::with_capacity(8 * 1024 * 1024, File::open(&shard.path)?);
        let mut rem = shard.n_rows;
        while rem > 0 {
            let take = rem.min(BATCH_ROWS);
            reader.read_exact(&mut raw_buf[..take * F16_ROW_BYTES])?;
            decode_f16_batch(
                &raw_buf[..take * F16_ROW_BYTES],
                &mut f32_buf[..take * DIMS],
            );
            rotation.rotate_batch_into(&f32_buf[..take * DIMS], take, &mut rot_buf[..take * DIMS]);

            // 1. Stream auto-rank Int8 Stage-2 rows directly to disk.
            s2_writer.write_batch(&rot_buf[..take * DIMS], take, DIMS)?;

            // 2. Assign rotated rows to centroids and pack PaxBlock64 v2 blocks per cluster.
            let assigns = assign_centroids_auto_batch(
                &rot_buf[..take * DIMS],
                take,
                DIMS,
                &fit.centroids,
                &fit.centroids_mrl,
                cli.nlist,
                fit.omeans.as_ref(),
                cfg.omeans_probe_cells.max(1),
            );
            for (r, &c_u16) in assigns.iter().enumerate() {
                let c = c_u16 as usize;
                let row = &rot_buf[r * DIMS..(r + 1) * DIMS];
                let cbase = c * DIMS;
                let mut r2 = 0.0f32;
                for (v, &cval) in row.iter().zip(&fit.centroids[cbase..cbase + DIMS]) {
                    let diff = v - cval;
                    r2 += diff * diff;
                }
                if pending[c].is_none() {
                    pending[c] = Some(Pending {
                        ids: Vec::with_capacity(VECTORS_PER_BLOCK),
                        f32s: Vec::with_capacity(VECTORS_PER_BLOCK * DIMS),
                        max_r2: 0.0,
                    });
                }
                let p = pending[c].as_mut().unwrap();
                p.ids.push((global_id + r) as u32);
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
            }
            global_id += take;
            rem -= take;
        }
        peak_rss = peak_rss.max(rss_gb());
        eprintln!(
            "[build] Pass 2 shard {}/{} done ({global_id}/{total_rows}, {:.1}s, rss={:.2} GiB)",
            si + 1,
            shards.len(),
            t_p2.elapsed().as_secs_f64(),
            rss_gb()
        );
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
    s2_writer.finish()?;

    let mut all_blocks = Vec::new();
    let mut row_perm = Vec::new();
    let mut cluster_ranges = Vec::with_capacity(cli.nlist);
    for c in 0..cli.nlist {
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
        nlist: cli.nlist,
        cluster_dims: DIMS,
        centroids: fit.centroids,
        centroids_mrl: fit.centroids_mrl,
        omeans: fit.omeans,
        cluster_ranges,
        row_perm,
        cluster_radius,
        pass1_secs: pass1_s,
        active_per_block,
        next_id: total_rows as u64,
    };
    save_ivf_index(&cli.index_dir, &all_blocks, &ivf)?;
    let pass2_s = t_p2.elapsed().as_secs_f64();
    peak_rss = peak_rss.max(rss_gb());

    let report = BuildReport {
        n_shards: shards.len(),
        n_vectors: total_rows,
        nlist: cli.nlist,
        sample_size: n_sample,
        auto_stage2_dims,
        stage2_bytes_per_vec: stage2_bpv,
        svd_fit_s,
        pass1_s,
        pass2_s,
        total_build_s: t_total.elapsed().as_secs_f64(),
        peak_build_rss_gib: peak_rss,
        pax_bytes: fs::metadata(cli.index_dir.join("blocks.bin"))?.len(),
        stage2_bytes: fs::metadata(&s2_path)?.len(),
        rotation_bytes: fs::metadata(cli.index_dir.join("rotation.f32"))?.len(),
        ivf_meta_bytes: fs::metadata(cli.index_dir.join("ivf.json"))?.len(),
        uses_omeans: ivf.uses_omeans(),
    };
    fs::write(
        cli.index_dir.join(BUILD_META_FILE),
        serde_json::to_string_pretty(&report)?,
    )?;
    eprintln!(
        "[build] Complete: N={total_rows}, auto_stage2_dims={auto_stage2_dims} ({stage2_bpv} B/vec), pass1={pass1_s:.1}s, pass2={pass2_s:.1}s, total={:.1}s, peak_rss={peak_rss:.2} GiB",
        report.total_build_s
    );
    Ok(report)
}

fn canonical_recall(truth: &[usize], pred: &[usize], k: usize) -> f64 {
    let t: HashSet<usize> = truth.iter().take(k).copied().collect();
    if t.is_empty() {
        return 1.0;
    }
    let denom = k.min(t.len()) as f64;
    let mut seen = HashSet::with_capacity(k);
    let mut hits = 0usize;
    for &id in pred.iter().take(k) {
        if seen.insert(id) && t.contains(&id) {
            hits += 1;
        }
    }
    hits as f64 / denom
}

fn shortlist_cov_at_10(truth: &[usize], shortlist: &[usize]) -> f64 {
    let t: HashSet<usize> = truth.iter().take(10).copied().collect();
    if t.is_empty() {
        return 1.0;
    }
    let mut seen = HashSet::with_capacity(10);
    let mut hits = 0usize;
    for &id in shortlist {
        if t.contains(&id) && seen.insert(id) {
            hits += 1;
        }
    }
    hits as f64 / 10.0f64.min(t.len() as f64)
}

fn run_clean_bench_cell(cli: &Cli, mode_str: &str, threads: usize) -> Result<Vec<SweepPoint>> {
    let mode = match mode_str {
        "parallel_pread" => Stage2IoMode::ParallelPread,
        "mmap_prefault" => Stage2IoMode::MmapPrefault,
        other => bail!("unknown bench mode: {other}"),
    };

    let rss_before_mib = rss_gb() * 1024.0;
    let (queries, nq) = load_queries(&cli.data_dir.join("queries.f32bin"))?;
    let gt_path = resolve_gt_path(&cli.data_dir, &cli.index_dir).context(
        "no ground truth file found (pass --compute-local-gt or download gt_top100.ibin)",
    )?;
    let gt = load_gt(&gt_path, nq)?;

    let (blocks, mut ivf) = load_ivf_index(&cli.index_dir)?;
    ivf.ensure_mrl_prefix();
    let eden = EdenFit::load_json(cli.index_dir.join("eden_prefix.json"))?;
    let rotation = OrthogonalRotation::load_dir(&cli.index_dir)?
        .context("rotation.f32 missing from index_dir")?;
    let stage2 = Stage2Store::open_with_mode(cli.index_dir.join(STAGE2_FILE), mode, u64::MAX)?;

    let mut cfg = EngineConfig {
        stage2_rerank: true,
        stage2_top_k: 256,
        stage2_io_mode: mode,
        shortlist_cand: 1024,
        ..EngineConfig::default()
    };

    // Warmup 50 queries before measuring Query RSS & latency.
    let mut q_buf = vec![0.0f32; DIMS];
    let n_warm = WARMUP_QUERIES.min(nq);
    {
        let pipe = QueryPipeline::with_eden(&cfg, &eden);
        for qi in 0..n_warm {
            let q = &queries[qi * DIMS..(qi + 1) * DIMS];
            rotation.rotate_query_into(q, &mut q_buf);
            let plan = pipe.build_plan(&q_buf);
            let (clusters, _) = ivf.select_clusters_timed(&q_buf, 64.min(ivf.nlist));
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let ids = ivf.remap_hits(&hits);
            let _ = stage2
                .rerank_top_k(&q_buf, &ids, cfg.stage2_top_k)
                .expect("stage2 warmup rerank");
        }
    }
    let query_rss_mib = (rss_gb() * 1024.0 - rss_before_mib).max(0.0);

    let sweep_cfgs = [(64usize, 1024usize), (64, 2048), (128, 1024)];
    let mut points = Vec::with_capacity(sweep_cfgs.len());
    for (nprobe, shortlist) in sweep_cfgs {
        cfg.shortlist_cand = shortlist;
        let pipe = QueryPipeline::with_eden(&cfg, &eden);
        let np = nprobe.min(ivf.nlist);
        let mut times_ms = Vec::with_capacity(nq);
        let mut rot_ms_sum = 0.0;
        let mut sl_cov_sum = 0.0;
        let mut r10_sum = 0.0;
        let mut r100_sum = 0.0;

        for qi in 0..nq {
            let q = &queries[qi * DIMS..(qi + 1) * DIMS];
            let t_all = Instant::now();
            let t_rot = Instant::now();
            rotation.rotate_query_into(q, &mut q_buf);
            rot_ms_sum += t_rot.elapsed().as_secs_f64() * 1000.0;

            let plan = pipe.build_plan(&q_buf);
            let (clusters, _) = ivf.select_clusters_timed(&q_buf, np);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let ids = ivf.remap_hits(&hits);
            let top = stage2
                .rerank_top_k(&q_buf, &ids, cfg.stage2_top_k)
                .expect("stage2 rerank");
            times_ms.push(t_all.elapsed().as_secs_f64() * 1000.0);

            let pred: Vec<usize> = top.into_iter().map(|(id, _)| id).collect();
            sl_cov_sum += shortlist_cov_at_10(&gt[qi], &ids);
            r10_sum += canonical_recall(&gt[qi], &pred, 10);
            r100_sum += canonical_recall(&gt[qi], &pred, 100);
        }

        let mean_ms = times_ms.iter().sum::<f64>() / nq as f64;
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let p99_idx = ((nq as f64) * 0.99).floor() as usize;
        let p99_ms = times_ms[p99_idx.min(nq - 1)];
        let qps = 1000.0 / mean_ms;

        points.push(SweepPoint {
            mode: mode_str.to_string(),
            threads,
            nprobe: np,
            shortlist,
            funnel: cfg.stage2_top_k,
            mean_ms,
            p99_ms,
            qps,
            rotate_query_ms: rot_ms_sum / nq as f64,
            sl_cov_at_10: sl_cov_sum / nq as f64,
            r_at_10: r10_sum / nq as f64,
            r_at_100: r100_sum / nq as f64,
            query_rss_mib,
        });
    }
    Ok(points)
}

fn spawn_bench_cell(cli: &Cli, mode_str: &str, threads: usize) -> Result<Vec<SweepPoint>> {
    let exe = std::env::current_exe()?;
    let tmp_out = cli
        .index_dir
        .join(format!("_tmp_cell_{mode_str}_{threads}t.json"));
    let status = Command::new(exe)
        .env("RAYON_NUM_THREADS", threads.to_string())
        .env("OMP_NUM_THREADS", threads.to_string())
        .env("OPENBLAS_NUM_THREADS", threads.to_string())
        .env("MKL_NUM_THREADS", threads.to_string())
        .arg("--bench-only")
        .arg("--data-dir")
        .arg(&cli.data_dir)
        .arg("--index-dir")
        .arg(&cli.index_dir)
        .arg("--internal-bench-mode")
        .arg(mode_str)
        .arg("--internal-threads")
        .arg(threads.to_string())
        .arg("--internal-cell-out")
        .arg(&tmp_out)
        .status()
        .with_context(|| format!("spawn child bench cell {mode_str} {threads}T"))?;
    if !status.success() {
        bail!("child bench cell {mode_str} {threads}T failed with {status}");
    }
    let pts: Vec<SweepPoint> = serde_json::from_str(&fs::read_to_string(&tmp_out)?)?;
    let _ = fs::remove_file(&tmp_out);
    Ok(pts)
}

fn write_reports(report: &FullReport, out_json: &Path, out_md: &Path) -> Result<()> {
    for p in [out_json, out_md] {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out_json, serde_json::to_string_pretty(report)?)?;

    let b = &report.build;
    let mut md = String::new();
    md.push_str("# FineWeb-Edu (`google/embeddinggemma-2`) Benchmark Report\n\n");
    md.push_str(&format!(
        "> **Scale:** `N = {}` (`{} shard(s)`, `d = 768`, `nlist = {}`, `uses_omeans = {}`) · **Queries:** `Q = {}` · **GT:** `{}`\n",
        b.n_vectors, b.n_shards, b.nlist, b.uses_omeans, report.n_queries, report.gt_source
    ));
    md.push_str(&format!(
        "> **Zero-Config Auto-Rank:** `stage2_dims = {}` (`{} B/vec`) · **SVD Fit:** `{:.3} s` · **Pass-1:** `{:.1} s` · **Pass-2:** `{:.1} s` · **Total Build:** `{:.1} s` · **Peak Build RSS:** `{:.2} GiB`\n",
        b.auto_stage2_dims, b.stage2_bytes_per_vec, b.svd_fit_s, b.pass1_s, b.pass2_s, b.total_build_s, b.peak_build_rss_gib
    ));
    md.push_str(&format!(
        "> **On-Disk Sizes:** `blocks.bin` = `{:.2} MiB` · `stage2_int8.bin` = `{:.2} MiB` · `rotation.f32` = `{:.2} MiB` · `ivf.json` = `{:.2} MiB`\n\n",
        b.pax_bytes as f64 / (1024.0 * 1024.0),
        b.stage2_bytes as f64 / (1024.0 * 1024.0),
        b.rotation_bytes as f64 / (1024.0 * 1024.0),
        b.ivf_meta_bytes as f64 / (1024.0 * 1024.0),
    ));

    md.push_str("| Mode | Threads | `nprobe` | `shortlist` | `R@10` | `R@100` | `sl_cov@10` | `rotate_ms` | Mean (ms) | p99 (ms) | QPS | Query RSS (MiB) |\n");
    md.push_str("| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for s in &report.sweep {
        md.push_str(&format!(
            "| `{}` | `{}T` | `{}` | `{}` | **`{:.4}`** | `{:.4}` | `{:.4}` | `{:.4}` | `{:.3}` | `{:.3}` | `{:.1}` | `{:.1}` |\n",
            s.mode,
            s.threads,
            s.nprobe,
            s.shortlist,
            s.r_at_10,
            s.r_at_100,
            s.sl_cov_at_10,
            s.rotate_query_ms,
            s.mean_ms,
            s.p99_ms,
            s.qps,
            s.query_rss_mib
        ));
    }
    fs::write(out_md, &md)?;
    eprintln!(
        "[report] Wrote {} and {}",
        out_json.display(),
        out_md.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Child clean-process benchmark cell entrypoint.
    if let Some(mode_str) = cli.internal_bench_mode.as_deref() {
        let threads = cli.internal_threads.unwrap_or(1);
        let pts = run_clean_bench_cell(&cli, mode_str, threads)?;
        let out_path = cli
            .internal_cell_out
            .as_ref()
            .context("--internal-cell-out required")?;
        fs::write(out_path, serde_json::to_string_pretty(&pts)?)?;
        return Ok(());
    }

    let shards = if !cli.bench_only || cli.compute_local_gt {
        discover_shards(&cli.shards_dir, cli.num_shards)?
    } else {
        Vec::new()
    };

    let build = if cli.bench_only {
        serde_json::from_str(&fs::read_to_string(cli.index_dir.join(BUILD_META_FILE))?)?
    } else {
        build_index(&cli, &shards)?
    };

    let (queries, nq) = load_queries(&cli.data_dir.join("queries.f32bin"))?;
    let gt_path = match resolve_gt_path(&cli.data_dir, &cli.index_dir) {
        Some(p) => p,
        None if cli.compute_local_gt => {
            let p = cli.index_dir.join("gt_top100.ibin");
            compute_local_gt(&shards, &queries, nq, &p)?;
            p
        }
        None => {
            if cli.build_only {
                return Ok(());
            }
            bail!(
                "ground truth missing in {} and {}; pass --compute-local-gt to generate exact local top-100 GT",
                cli.data_dir.display(),
                cli.index_dir.display()
            );
        }
    };

    if cli.build_only {
        return Ok(());
    }

    let mt = cli.mt_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(12)
    });
    let mut thread_counts = vec![1usize];
    if mt > 1 {
        thread_counts.push(mt);
    }

    let mut sweep = Vec::new();
    for mode in ["parallel_pread", "mmap_prefault"] {
        for &t in &thread_counts {
            eprintln!("[bench] Running clean-process cell: mode={mode} threads={t}T...");
            let pts = spawn_bench_cell(&cli, mode, t)?;
            for p in &pts {
                println!(
                    "CELL mode={} threads={}T np={} sl={} R@10={:.4} R@100={:.4} sl_cov@10={:.4} rot_ms={:.4} mean_ms={:.3} p99_ms={:.3} QPS={:.1} rss_mib={:.1}",
                    p.mode, p.threads, p.nprobe, p.shortlist, p.r_at_10, p.r_at_100, p.sl_cov_at_10, p.rotate_query_ms, p.mean_ms, p.p99_ms, p.qps, p.query_rss_mib
                );
            }
            sweep.extend(pts);
        }
    }

    let report = FullReport {
        build,
        n_queries: nq,
        gt_source: gt_path.display().to_string(),
        sweep,
    };
    write_reports(&report, &cli.out_json, &cli.out_md)?;
    Ok(())
}
