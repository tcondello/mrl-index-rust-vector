//! Cold/Warm Stage-2 I/O benchmark for `mrl-index` (ParallelPread vs io_uring vs Lookahead).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use mrl_index::config::{EngineConfig, Stage2IoMode};
use mrl_index::eden::EdenFit;
use mrl_index::live_ivf::LiveIvfIndex;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

#[derive(Parser, Debug)]
#[command(name = "stage2_iouring_bench")]
struct Args {
    #[arg(long, default_value = "bench_indexes/enwiki_gemma2_mrl")]
    index_dir: PathBuf,
    #[arg(long, default_value = "pread")]
    backend: String,
    #[arg(long, default_value_t = 64)]
    nprobe: usize,
    #[arg(long, default_value_t = 1024)]
    shortlist: usize,
    #[arg(long, default_value_t = 1000)]
    num_queries: usize,
    /// Number of queries for single-stream Cold latency pass (subset of num_queries).
    #[arg(long, default_value_t = 100)]
    cold_lat_queries: usize,
    /// Number of queries for Max QPS sweep per concurrency level.
    #[arg(long, default_value_t = 200)]
    qps_queries: usize,
}

#[derive(Deserialize)]
struct EvalNeighbor {
    neighbor_row_ids: Vec<usize>,
}

fn read_vm_rss_mib() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

#[cfg(target_os = "linux")]
fn measure_page_cache_residency_pct(path: &Path) -> f64 {
    use memmap2::MmapOptions;
    use std::fs::File;
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return -1.0,
    };
    let len = match file.metadata() {
        Ok(m) => m.len() as usize,
        Err(_) => return -1.0,
    };
    if len == 0 {
        return 0.0;
    }
    let mmap = match unsafe { MmapOptions::new().map(&file) } {
        Ok(m) => m,
        Err(_) => return -1.0,
    };
    let page_size = 4096usize;
    let n_pages = len.div_ceil(page_size);
    let mut vec = vec![0u8; n_pages];
    extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, length: usize, vec: *mut u8)
            -> std::os::raw::c_int;
    }
    let rc = unsafe {
        mincore(
            mmap.as_ptr() as *mut std::ffi::c_void,
            len,
            vec.as_mut_ptr(),
        )
    };
    drop(mmap);
    if rc != 0 {
        return -1.0;
    }
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    100.0 * (resident as f64) / (n_pages as f64)
}

#[cfg(not(target_os = "linux"))]
fn measure_page_cache_residency_pct(_path: &Path) -> f64 {
    -1.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn load_eval_queries(index_dir: &Path, dims: usize) -> (Vec<Vec<f32>>, Vec<Vec<usize>>) {
    let eval_dir = index_dir.join("eval");
    let q_path = eval_dir.join("query_embeddings.bin");
    let nb_path = eval_dir.join("neighbors.jsonl");
    if !q_path.is_file() || !nb_path.is_file() {
        eprintln!(
            "[warn] eval/query_embeddings.bin or eval/neighbors.jsonl missing under {}; skipping recall eval",
            index_dir.display()
        );
        return (Vec::new(), Vec::new());
    }
    let raw = fs::read(&q_path).expect("read eval/query_embeddings.bin");
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    let nq = floats.len() / dims;
    let queries: Vec<Vec<f32>> = (0..nq)
        .map(|i| floats[i * dims..(i + 1) * dims].to_vec())
        .collect();
    let nb_txt = fs::read_to_string(&nb_path).expect("read eval/neighbors.jsonl");
    let neighbors: Vec<Vec<usize>> = nb_txt
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let e: EvalNeighbor = serde_json::from_str(l).expect("parse neighbors.jsonl");
            e.neighbor_row_ids
        })
        .collect();
    (queries, neighbors)
}

/// Generate `num_queries` distinct realistic queries spread across the IVF centroids
/// (centroid mapped back to raw space via Q^T + small Gaussian perturbation, unit-normalized).
fn generate_distinct_queries(live: &LiveIvfIndex, num_queries: usize) -> Vec<Vec<f32>> {
    let dims = live.dims;
    let nlist = live.ivf.nlist;
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_2026);
    // Rotation matrix Q is orthogonal (rows x cols): raw = Q^T * rot.
    let q_mat = live.rotation.as_slice();
    let mut out = Vec::with_capacity(num_queries);
    for qi in 0..num_queries {
        let cid = (qi * 997) % nlist;
        let c_rot = &live.ivf.centroids[cid * dims..(cid + 1) * dims];
        // raw[j] = sum_i Q[i, j] * c_rot[i]
        let mut raw = vec![0.0f32; dims];
        for i in 0..dims {
            let ci = c_rot[i];
            let row = &q_mat[i * dims..(i + 1) * dims];
            for j in 0..dims {
                raw[j] += row[j] * ci;
            }
        }
        // Add small noise so queries are distinct even if num_queries > nlist.
        let mut norm2 = 0.0f32;
        for v in raw.iter_mut() {
            let noise: f32 = rng.gen_range(-0.04..0.04);
            *v += noise;
            norm2 += *v * *v;
        }
        let inv = 1.0 / norm2.sqrt().max(1e-12);
        for v in raw.iter_mut() {
            *v *= inv;
        }
        out.push(raw);
    }
    out
}

fn run_query(
    live: &LiveIvfIndex,
    q: &[f32],
    nprobe: usize,
    shortlist: usize,
    use_lookahead: bool,
) -> mrl_index::live_ivf::QueryVectorResult {
    if use_lookahead {
        live.query_vector_lookahead(q, nprobe, shortlist)
            .expect("query_vector_lookahead")
    } else {
        live.query_vector(q, nprobe, shortlist)
            .expect("query_vector")
    }
}

fn run_single_stream(
    live: &LiveIvfIndex,
    queries: &[Vec<f32>],
    nprobe: usize,
    shortlist: usize,
    use_lookahead: bool,
) -> (f64, f64, f64, f64, f64) {
    let mut s2_ms = Vec::with_capacity(queries.len());
    let mut tot_ms = Vec::with_capacity(queries.len());
    let mut split_pages = 0usize;
    let mut total_reads = 0usize;
    let bpv = live.stage2.as_ref().unwrap().meta().bytes_per_vec;

    for q in queries {
        let t0 = Instant::now();
        let res = run_query(live, q, nprobe, shortlist, use_lookahead);
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        s2_ms.push(res.stage2_ms);
        tot_ms.push(elapsed);
        for &id in res.ids.iter().take(shortlist) {
            let off = 64 + id * bpv;
            if (off / 4096) != ((off + bpv - 1) / 4096) {
                split_pages += 1;
            }
            total_reads += 1;
        }
    }
    s2_ms.sort_by(|a, b| a.total_cmp(b));
    tot_ms.sort_by(|a, b| a.total_cmp(b));
    let split_pct = if total_reads > 0 {
        100.0 * split_pages as f64 / total_reads as f64
    } else {
        0.0
    };
    (
        percentile(&s2_ms, 0.50),
        percentile(&s2_ms, 0.99),
        percentile(&tot_ms, 0.50),
        percentile(&tot_ms, 0.99),
        split_pct,
    )
}

fn run_paced_qps(
    live: &LiveIvfIndex,
    queries: &[Vec<f32>],
    target_qps: f64,
    nprobe: usize,
    shortlist: usize,
    use_lookahead: bool,
) -> f64 {
    let interval = Duration::from_secs_f64(1.0 / target_qps);
    let start = Instant::now();
    let mut lats = Vec::with_capacity(queries.len());
    for (i, q) in queries.iter().enumerate() {
        let target_t = start + interval.mul_f64(i as f64);
        let now = Instant::now();
        if target_t > now {
            std::thread::sleep(target_t - now);
        }
        let t0 = Instant::now();
        let _ = run_query(live, q, nprobe, shortlist, use_lookahead);
        lats.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    lats.sort_by(|a, b| a.total_cmp(b));
    percentile(&lats, 0.99)
}

fn run_max_qps_sweep(
    live: &Arc<LiveIvfIndex>,
    queries: &[Vec<f32>],
    nprobe: usize,
    shortlist: usize,
    use_lookahead: bool,
    cold: bool,
    stage2_path: &Path,
) -> (f64, usize) {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    let mut levels = vec![1usize];
    if cores >= 2 {
        levels.push(cores);
    }
    levels.push(cores * 2);
    levels.sort();
    levels.dedup();

    let mut best_qps = 0.0f64;
    let mut best_c = 1usize;

    for c in levels {
        if cold {
            live.stage2.as_ref().unwrap().drop_page_cache().unwrap();
            let res = measure_page_cache_residency_pct(stage2_path);
            eprintln!("  [cold sweep c={c}] mincore residency={res:.2}%");
        }
        let t0 = Instant::now();
        if c == 1 {
            for q in queries {
                let _ = run_query(live, q, nprobe, shortlist, use_lookahead);
            }
        } else {
            let chunk_size = queries.len().div_ceil(c);
            std::thread::scope(|s| {
                for chunk in queries.chunks(chunk_size) {
                    let idx = Arc::clone(live);
                    s.spawn(move || {
                        for q in chunk {
                            let _ = run_query(&idx, q, nprobe, shortlist, use_lookahead);
                        }
                    });
                }
            });
        }
        let secs = t0.elapsed().as_secs_f64();
        let qps = queries.len() as f64 / secs;
        eprintln!(
            "  [sweep c={c}] {:.2} QPS ({:.2}s for {} queries)",
            qps,
            secs,
            queries.len()
        );
        if qps > best_qps {
            best_qps = qps;
            best_c = c;
        }
    }
    (best_qps, best_c)
}

fn main() {
    let args = Args::parse();
    let cfg_bytes = fs::read_to_string(args.index_dir.join("config.json")).expect("config.json");
    let mut cfg: EngineConfig = serde_json::from_str(&cfg_bytes).expect("parse config.json");
    cfg.stage2_rerank = true;
    let use_lookahead = args.backend == "lookahead";
    cfg.stage2_io_mode = match args.backend.as_str() {
        "pread" => Stage2IoMode::ParallelPread,
        "iouring" | "lookahead" => Stage2IoMode::IoUring,
        other => panic!("unsupported backend '{other}' (use pread|iouring|lookahead)"),
    };
    let eden = EdenFit::load_json(args.index_dir.join("eden_prefix.json")).expect("eden_prefix");
    let live = Arc::new(LiveIvfIndex::open(&args.index_dir, cfg, eden).expect("open LiveIvfIndex"));
    let stage2_path = args.index_dir.join("stage2.bin");

    let rss_mib = read_vm_rss_mib();
    eprintln!(
        "Loaded index: n={} dims={} stage2_dims={} io_mode={:?} lookahead={} VmRSS={:.1} MiB",
        live.live_count(),
        live.dims,
        live.stage2.as_ref().unwrap().stage2_dims(),
        live.stage2.as_ref().unwrap().io_mode(),
        use_lookahead,
        rss_mib
    );

    // 1. Exact R@10 & R@100 on real 12 Wikipedia eval queries.
    let (eval_q, eval_nb) = load_eval_queries(&args.index_dir, live.dims);
    let mut r10_sum = 0.0;
    let mut r100_sum = 0.0;
    for (q, nb) in eval_q.iter().zip(eval_nb.iter()) {
        let res = run_query(&live, q, args.nprobe, args.shortlist, use_lookahead);
        let gt10: HashSet<usize> = nb.iter().take(10).copied().collect();
        let got10: HashSet<usize> = res.ids.iter().take(10).copied().collect();
        r10_sum += (gt10.intersection(&got10).count() as f64) / 10.0;

        let k100 = nb.len().min(100);
        let gt100: HashSet<usize> = nb.iter().take(k100).copied().collect();
        let got100: HashSet<usize> = res.ids.iter().take(k100).copied().collect();
        r100_sum += (gt100.intersection(&got100).count() as f64) / (k100 as f64);
    }
    let r10 = r10_sum / eval_q.len() as f64;
    let r100 = r100_sum / eval_q.len() as f64;
    eprintln!(
        "Eval ({} queries): R@10={:.4} R@100={:.4}",
        eval_q.len(),
        r10,
        r100
    );

    // 2. Generate Q distinct realistic queries across the 6.41M corpus.
    let queries = generate_distinct_queries(&live, args.num_queries);
    let cold_lat_q = &queries[..args.cold_lat_queries.min(queries.len())];
    let qps_q = &queries[..args.qps_queries.min(queries.len())];

    // === COLD PASS ===
    live.stage2.as_ref().unwrap().drop_page_cache().unwrap();
    let cold_residency = measure_page_cache_residency_pct(&stage2_path);
    eprintln!("\n=== COLD STAGE-2 PASS (mincore residency={cold_residency:.2}%) ===");
    let (c_s2_p50, c_s2_p99, c_tot_p50, c_tot_p99, split_pct) = run_single_stream(
        &live,
        cold_lat_q,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );
    eprintln!("  split-4KiB-page reads: {split_pct:.2}%");

    live.stage2.as_ref().unwrap().drop_page_cache().unwrap();
    let cold_1qps_p99 = run_paced_qps(
        &live,
        &queries[..6.min(queries.len())],
        1.0,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );

    live.stage2.as_ref().unwrap().drop_page_cache().unwrap();
    let cold_10qps_p99 = run_paced_qps(
        &live,
        &queries[..25.min(queries.len())],
        10.0,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );

    let (cold_max_qps, cold_best_c) = run_max_qps_sweep(
        &live,
        qps_q,
        args.nprobe,
        args.shortlist,
        use_lookahead,
        true,
        &stage2_path,
    );
    let cold_rss_mib = read_vm_rss_mib();

    // === WARM PASS ===
    eprintln!("\n=== WARM STAGE-2 PASS ===");
    let _ = run_single_stream(
        &live,
        cold_lat_q,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );
    let warm_residency = measure_page_cache_residency_pct(&stage2_path);
    eprintln!("  warm mincore residency={warm_residency:.2}%");
    let (w_s2_p50, w_s2_p99, w_tot_p50, w_tot_p99, _) = run_single_stream(
        &live,
        cold_lat_q,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );
    let warm_1qps_p99 = run_paced_qps(
        &live,
        &queries[..6.min(queries.len())],
        1.0,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );
    let warm_10qps_p99 = run_paced_qps(
        &live,
        &queries[..25.min(queries.len())],
        10.0,
        args.nprobe,
        args.shortlist,
        use_lookahead,
    );
    let (warm_max_qps, warm_best_c) = run_max_qps_sweep(
        &live,
        qps_q,
        args.nprobe,
        args.shortlist,
        use_lookahead,
        false,
        &stage2_path,
    );
    let warm_rss_mib = read_vm_rss_mib();

    println!(
        "\nSUMMARY_ROW|{}|Cold|{:.4}|{:.4}|{:.2} / {:.2}|{:.2} / {:.2}|{:.2} ms|{:.2} ms|{:.1} (c={})|{:.0} MiB",
        args.backend, r10, r100, c_s2_p50, c_s2_p99, c_tot_p50, c_tot_p99, cold_1qps_p99, cold_10qps_p99, cold_max_qps, cold_best_c, cold_rss_mib
    );
    println!(
        "SUMMARY_ROW|{}|Warm|{:.4}|{:.4}|{:.2} / {:.2}|{:.2} / {:.2}|{:.2} ms|{:.2} ms|{:.1} (c={})|{:.0} MiB",
        args.backend, r10, r100, w_s2_p50, w_s2_p99, w_tot_p50, w_tot_p99, warm_1qps_p99, warm_10qps_p99, warm_max_qps, warm_best_c, warm_rss_mib
    );
}
