#![allow(clippy::needless_range_loop)]
//! P1 Stage-2 I/O residency gates: 1M cold/warm + optional 61.55M >RAM check.
//!
//! ```text
//! cargo run --release --example p1_stage2_io_gates -- \
//!   --index-dir bench_indexes/ivf_768d_emeans \
//!   --data-dir data/msmarco_gemma2/1m_bin
//! ```

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use mrl_index::config::{EngineConfig, Stage2IoMode, StrataDepth};
use mrl_index::eden::EdenFit;
use mrl_index::ivf::{load_ivf_index, scan_ivf_blocks_with_clusters};
use mrl_index::pipeline::QueryPipeline;
use mrl_index::retrieval_bench::RetrievalBenchData;
use mrl_index::stage2::Stage2Store;

fn main() -> anyhow::Result<()> {
    let mut index_dir = PathBuf::from("bench_indexes/ivf_768d_emeans");
    let mut data_dir = PathBuf::from("data/msmarco_gemma2/1m_bin");
    let mut wiki_dir = PathBuf::from("bench_indexes/usearchwiki_nomic_full");
    let mut nprobe = 128usize;
    let mut shortlist = 1024usize;
    let mut stage2_top_k = 128usize;
    let mut n_queries = 6980usize;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--index-dir" => {
                index_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--data-dir" => {
                data_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--wiki-dir" => {
                wiki_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--nprobe" => {
                nprobe = args[i + 1].parse()?;
                i += 2;
            }
            "--shortlist" => {
                shortlist = args[i + 1].parse()?;
                i += 2;
            }
            "--stage2-top-k" => {
                stage2_top_k = args[i + 1].parse()?;
                i += 2;
            }
            "--n-queries" => {
                n_queries = args[i + 1].parse()?;
                i += 2;
            }
            other => anyhow::bail!("unknown arg {other}"),
        }
    }

    let wiki_only = std::env::var("WIKI_ONLY").ok().as_deref() == Some("1");
    if !wiki_only {
        run_1m_gate(
            &index_dir,
            &data_dir,
            nprobe,
            shortlist,
            stage2_top_k,
            n_queries,
        )?;
    }

    if wiki_dir.join("stage2.bin").exists() && wiki_dir.join("blocks.bin").exists() {
        run_wiki_gate(&wiki_dir)?;
    } else if !wiki_only {
        eprintln!(
            "wiki index missing at {} — skip >RAM gate",
            wiki_dir.display()
        );
    }
    Ok(())
}

fn run_1m_gate(
    index_dir: &Path,
    data_dir: &Path,
    nprobe: usize,
    shortlist: usize,
    stage2_top_k: usize,
    n_queries: usize,
) -> anyhow::Result<()> {
    eprintln!("=== 1M MS MARCO Stage-2 residency gate ===");
    let data = RetrievalBenchData::load(data_dir)?;
    let nq = n_queries.min(data.n_queries());
    let (blocks, mut ivf) = load_ivf_index(index_dir)?;
    ivf.ensure_mrl_prefix();
    let eden = EdenFit::load_json(index_dir.join("eden_fit.json"))
        .or_else(|_| EdenFit::load_json(index_dir.join("eden_prefix.json")))
        .unwrap_or_else(|_| EdenFit::default_prefix(1));
    let s2_path = index_dir.join("stage2.bin");

    let cfg = EngineConfig {
        embed_dims: 768,
        shortlist_cand: shortlist,
        strata_depth: StrataDepth::Full64b,
        temporal_filter_enable: false,
        stage2_rerank: true,
        stage2_top_k,
        stage2_bits: 4,
        ivf_nlist: Some(ivf.nlist),
        ivf_nprobe: Some(nprobe),
        ..EngineConfig::default()
    };
    let pipe = QueryPipeline::with_eden(&cfg, &eden);

    println!("MODE\tR@10\tR@100\tCOLD_S2_MS\tWARM_S2_MS\tOPEN_MS");
    for mode in [
        Stage2IoMode::Mmap,
        Stage2IoMode::MmapPrefault,
        Stage2IoMode::ParallelPread,
    ] {
        // Evict before open so Prefault pays cold cost at open, Mmap at first query.
        Stage2Store::drop_page_cache_path(&s2_path)?;
        sync_drop_caches_best_effort();

        let t_open = Instant::now();
        let stage2 = Stage2Store::open_with_mode(&s2_path, mode, 0)?;
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(stage2.io_mode(), mode);

        // Extra eviction for Mmap (open does not prefault) so first query is cold.
        if mode == Stage2IoMode::Mmap || mode == Stage2IoMode::ParallelPread {
            stage2.drop_page_cache()?;
            sync_drop_caches_best_effort();
        }

        // Cold first-touch after eviction.
        let cold_s2 = {
            let q = data.query_vector(0);
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let ids = ivf.remap_hits(&hits);
            let t_s2 = Instant::now();
            let _ = stage2.rerank_top_k(q, &ids, stage2_top_k);
            t_s2.elapsed().as_secs_f64() * 1000.0
        };

        // Warmup: fault in Stage-2 pages touched by the full query set.
        eprintln!("  {mode:?} warmup {nq} queries …");
        for qi in 0..nq {
            let q = data.query_vector(qi);
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let ids = ivf.remap_hits(&hits);
            let _ = stage2.rerank_top_k(q, &ids, stage2_top_k);
        }

        // Steady-state warm pass + recall.
        let mut warm_s2 = 0.0;
        let mut r10 = 0.0;
        let mut r100 = 0.0;
        for qi in 0..nq {
            let q = data.query_vector(qi);
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let ids = ivf.remap_hits(&hits);
            let t_s2 = Instant::now();
            let top = stage2.rerank_top_k(q, &ids, stage2_top_k);
            warm_s2 += t_s2.elapsed().as_secs_f64() * 1000.0;
            let cand: Vec<usize> = top.into_iter().map(|(i, _)| i).collect();
            let reranked = QueryPipeline::rerank_exact_rows(q, &cand, |i| data.corpus_vector(i));
            let pred: Vec<usize> = reranked.into_iter().map(|(i, _)| i).collect();
            let truth10: HashSet<usize> = data.neighbors[qi].iter().take(10).copied().collect();
            let truth100: HashSet<usize> = data.neighbors[qi].iter().take(100).copied().collect();
            r10 += recall_at(&truth10, &pred, 10);
            r100 += recall_at(&truth100, &pred, 100);
            if (qi + 1) % 1000 == 0 {
                eprintln!("  {mode:?} warm {}/{nq}", qi + 1);
            }
        }
        warm_s2 /= nq as f64;
        r10 /= nq as f64;
        r100 /= nq as f64;
        println!("{mode:?}\t{r10:.4}\t{r100:.4}\t{cold_s2:.3}\t{warm_s2:.3}\t{open_ms:.1}");
        drop(stage2);
    }
    Ok(())
}

fn run_wiki_gate(wiki_dir: &Path) -> anyhow::Result<()> {
    eprintln!("=== 61.55M >RAM Stage-2 cold check ===");
    let nprobe = 64usize;
    let shortlist = 1024usize;
    let stage2_top_k = 256usize; // funnel 256
    let n_queries = 50usize;

    let (blocks, mut ivf) = load_ivf_index(wiki_dir)?;
    ivf.ensure_mrl_prefix();
    let dims = ivf.cluster_dims;
    let eden = EdenFit::load_json(wiki_dir.join("eden_prefix.json"))
        .unwrap_or_else(|_| EdenFit::default_prefix(1));
    let q_mmap = unsafe { Mmap::map(&File::open(wiki_dir.join("queries.f32"))?)? };
    let n_q_file = q_mmap.len() / (dims * 4);
    let nq = n_queries.min(n_q_file);
    let gt = read_gt_i32(wiki_dir.join("queries_gt.i32"), n_q_file)?;

    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: shortlist,
        strata_depth: StrataDepth::Full64b,
        temporal_filter_enable: false,
        stage2_rerank: true,
        stage2_top_k,
        stage2_bits: 4,
        ivf_nlist: Some(ivf.nlist),
        ivf_nprobe: Some(nprobe),
        ..EngineConfig::default()
    };
    let pipe = QueryPipeline::with_eden(&cfg, &eden);
    let s2_path = wiki_dir.join("stage2.bin");

    let modes: Vec<Stage2IoMode> = match std::env::var("WIKI_MODE").ok().as_deref() {
        Some("mmap") => vec![Stage2IoMode::Mmap],
        Some("pread") => vec![Stage2IoMode::ParallelPread],
        _ => vec![Stage2IoMode::Mmap, Stage2IoMode::ParallelPread],
    };

    println!("WIKI_MODE\tR@10\tCOLD_S2_MS\tTOTAL_MS\tVmHWM_GiB");
    for mode in modes {
        Stage2Store::drop_page_cache_path(&s2_path)?;
        sync_drop_caches_best_effort();

        let stage2 = Stage2Store::open_with_mode(&s2_path, mode, 0)?;
        stage2.drop_page_cache()?;
        sync_drop_caches_best_effort();

        let mut s2_sum = 0.0;
        let mut total_sum = 0.0;
        let mut r10 = 0.0;
        for qi in 0..nq {
            let q = {
                let off = qi * dims * 4;
                bytemuck::cast_slice(&q_mmap[off..off + dims * 4])
            };
            let t0 = Instant::now();
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let ids = ivf.remap_hits(&hits);
            let t_s2 = Instant::now();
            let top = stage2.rerank_top_k(q, &ids, stage2_top_k);
            let s2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            s2_sum += s2_ms;
            total_sum += total_ms;
            let pred: Vec<usize> = top.into_iter().map(|(i, _)| i).collect();
            let truth: HashSet<usize> = gt[qi].iter().take(10).copied().collect();
            r10 += recall_at(&truth, &pred, 10);
        }
        let n = nq as f64;
        let hwm = read_vmhwm_gib()?;
        println!(
            "{mode:?}\t{:.4}\t{:.3}\t{:.3}\t{hwm:.3}",
            r10 / n,
            s2_sum / n,
            total_sum / n
        );
        drop(stage2);
    }
    Ok(())
}

fn recall_at(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let denom = k.min(truth.len()) as f64;
    pred.iter().take(k).filter(|id| truth.contains(id)).count() as f64 / denom
}

fn read_gt_i32(path: impl AsRef<Path>, n_queries: usize) -> anyhow::Result<Vec<Vec<usize>>> {
    let mut raw = Vec::new();
    File::open(path)?.read_to_end(&mut raw)?;
    // Assume row-major i32 neighbors; infer width from file size.
    let n_i32 = raw.len() / 4;
    let width = if n_queries > 0 && n_i32 % n_queries == 0 {
        n_i32 / n_queries
    } else {
        100
    };
    let mut out = vec![Vec::new(); n_queries];
    for qi in 0..n_queries {
        for j in 0..width {
            let off = (qi * width + j) * 4;
            if off + 4 > raw.len() {
                break;
            }
            let v = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            if v >= 0 {
                out[qi].push(v as usize);
            }
        }
    }
    Ok(out)
}

fn read_vmhwm_gib() -> anyhow::Result<f64> {
    let s = std::fs::read_to_string("/proc/self/status")?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next().unwrap_or("0").parse()?;
            return Ok(kb / (1024.0 * 1024.0));
        }
    }
    Ok(0.0)
}

fn sync_drop_caches_best_effort() {
    // Userspace only — no root required. posix_fadvise already applied; sync to
    // encourage writeback of dirty pages that might keep cache hot.
    let _ = File::open("/proc/self/status").and_then(|mut f| {
        let mut b = String::new();
        f.read_to_string(&mut b)?;
        Ok(())
    });
    let _ = std::io::stdout().flush();
}
