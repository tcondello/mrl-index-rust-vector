#![allow(clippy::needless_range_loop)]
//! P2 AVX2 FastScan gates: same-process scalar vs AVX2 on 1M MS MARCO + optional 61.55M wiki.
//!
//! ```text
//! cargo run --release --example p2_avx2_fastscan_gates -- \
//!   --index-dir bench_indexes/ivf_768d_emeans \
//!   --data-dir data/msmarco_gemma2/1m_bin \
//!   --wiki-dir bench_indexes/usearchwiki_e2e_v2
//! ```

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use mrl_index::config::{EngineConfig, Stage2IoMode, StrataDepth};
use mrl_index::eden::EdenFit;
use mrl_index::ivf::{load_ivf_index, scan_ivf_blocks_with_clusters};
use mrl_index::pipeline::QueryPipeline;
use mrl_index::retrieval_bench::RetrievalBenchData;
use mrl_index::stage2::Stage2Store;
use mrl_index::{avx2_prefix_fastscan_available, set_force_scalar_prefix_scan};

fn main() -> anyhow::Result<()> {
    let mut index_dir = PathBuf::from("bench_indexes/ivf_768d_emeans");
    let mut data_dir = PathBuf::from("data/msmarco_gemma2/1m_bin");
    let mut wiki_dir = PathBuf::from("bench_indexes/usearchwiki_e2e_v2");
    let mut nprobe = 128usize;
    let mut shortlist = 1024usize;
    let mut stage2_top_k = 128usize;
    let mut n_queries = 6980usize;
    let mut wiki_nprobe = 64usize;
    let mut wiki_funnel = 256usize;
    let mut wiki_queries = 50usize;
    let mut skip_1m = false;
    let mut skip_wiki = false;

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
            "--wiki-nprobe" => {
                wiki_nprobe = args[i + 1].parse()?;
                i += 2;
            }
            "--wiki-funnel" => {
                wiki_funnel = args[i + 1].parse()?;
                i += 2;
            }
            "--wiki-queries" => {
                wiki_queries = args[i + 1].parse()?;
                i += 2;
            }
            "--skip-1m" => {
                skip_1m = true;
                i += 1;
            }
            "--skip-wiki" => {
                skip_wiki = true;
                i += 1;
            }
            other => anyhow::bail!("unknown arg {other}"),
        }
    }

    println!(
        "AVX2 FastScan available: {}",
        avx2_prefix_fastscan_available()
    );

    if !skip_1m {
        run_1m(
            &index_dir,
            &data_dir,
            nprobe,
            shortlist,
            stage2_top_k,
            n_queries,
        )?;
    }

    if !skip_wiki {
        if wiki_dir.join("blocks.bin").exists() && wiki_dir.join("stage2.bin").exists() {
            run_wiki(&wiki_dir, wiki_nprobe, shortlist, wiki_funnel, wiki_queries)?;
        } else {
            eprintln!(
                "wiki index missing at {} — skip 61.55M gate",
                wiki_dir.display()
            );
        }
    }
    Ok(())
}

struct KernelStats {
    label: &'static str,
    r10: f64,
    r100: f64,
    scan_ms: f64,
    stage2_ms: f64,
    total_ms: f64,
}

fn run_1m(
    index_dir: &Path,
    data_dir: &Path,
    nprobe: usize,
    shortlist: usize,
    stage2_top_k: usize,
    n_queries: usize,
) -> anyhow::Result<()> {
    eprintln!(
        "=== 1M MS MARCO AVX2 FastScan gate (np={nprobe}, sl={shortlist}, s2={stage2_top_k}) ==="
    );
    let data = RetrievalBenchData::load(data_dir)?;
    let nq = n_queries.min(data.n_queries());
    let (blocks, mut ivf) = load_ivf_index(index_dir)?;
    ivf.ensure_mrl_prefix();
    let eden = EdenFit::load_json(index_dir.join("eden_fit.json"))
        .or_else(|_| EdenFit::load_json(index_dir.join("eden_prefix.json")))
        .unwrap_or_else(|_| EdenFit::default_prefix(1));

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
    let stage2 =
        Stage2Store::open_with_mode(index_dir.join("stage2.bin"), Stage2IoMode::MmapPrefault, 0)?;

    // Warm page cache once (shared by both kernels).
    eprintln!("  warmup {nq} queries (AVX2 path) …");
    set_force_scalar_prefix_scan(false);
    for qi in 0..nq {
        let q = data.query_vector(qi);
        let plan = pipe.build_plan(q);
        let clusters = ivf.select_clusters(q, nprobe);
        let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
        let ids = ivf.remap_hits(&hits);
        let _ = stage2.rerank_top_k(q, &ids, stage2_top_k);
    }

    let mut rows = Vec::new();
    for (label, force_scalar) in [("scalar", true), ("avx2_fastscan", false)] {
        set_force_scalar_prefix_scan(force_scalar);
        eprintln!("  measuring {label} …");
        let mut scan_sum = 0.0;
        let mut s2_sum = 0.0;
        let mut total_sum = 0.0;
        let mut r10 = 0.0;
        let mut r100 = 0.0;
        for qi in 0..nq {
            let q = data.query_vector(qi);
            let t0 = Instant::now();
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let t_scan = Instant::now();
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            scan_sum += t_scan.elapsed().as_secs_f64() * 1000.0;
            let ids = ivf.remap_hits(&hits);
            let t_s2 = Instant::now();
            let top = stage2.rerank_top_k(q, &ids, stage2_top_k);
            s2_sum += t_s2.elapsed().as_secs_f64() * 1000.0;
            total_sum += t0.elapsed().as_secs_f64() * 1000.0;
            let cand: Vec<usize> = top.into_iter().map(|(i, _)| i).collect();
            let reranked = QueryPipeline::rerank_exact_rows(q, &cand, |i| data.corpus_vector(i));
            let pred: Vec<usize> = reranked.into_iter().map(|(i, _)| i).collect();
            let truth10: HashSet<usize> = data.neighbors[qi].iter().take(10).copied().collect();
            let truth100: HashSet<usize> = data.neighbors[qi].iter().take(100).copied().collect();
            r10 += recall_at(&truth10, &pred, 10);
            r100 += recall_at(&truth100, &pred, 100);
            if (qi + 1) % 1000 == 0 {
                eprintln!("    {label} {}/{nq}", qi + 1);
            }
        }
        let n = nq as f64;
        rows.push(KernelStats {
            label,
            r10: r10 / n,
            r100: r100 / n,
            scan_ms: scan_sum / n,
            stage2_ms: s2_sum / n,
            total_ms: total_sum / n,
        });
    }
    set_force_scalar_prefix_scan(false);

    println!("BENCH\tKERNEL\tR@10\tR@100\tscan_ms\tstage2_ms\tTotal_ms\tScanSpeedup");
    let base_scan = rows[0].scan_ms.max(1e-9);
    for r in &rows {
        println!(
            "1M_MSMARCO\t{}\t{:.4}\t{:.4}\t{:.3}\t{:.3}\t{:.3}\t{:.2}×",
            r.label,
            r.r10,
            r.r100,
            r.scan_ms,
            r.stage2_ms,
            r.total_ms,
            base_scan / r.scan_ms.max(1e-9)
        );
    }
    Ok(())
}

fn run_wiki(
    wiki_dir: &Path,
    nprobe: usize,
    shortlist: usize,
    stage2_top_k: usize,
    n_queries: usize,
) -> anyhow::Result<()> {
    eprintln!("=== 61.55M Wiki warm scan (np={nprobe}, sl={shortlist}, funnel={stage2_top_k}) ===");
    let (blocks, mut ivf) = load_ivf_index(wiki_dir)?;
    ivf.ensure_mrl_prefix();
    let dims = ivf.cluster_dims;
    let eden = EdenFit::load_json(wiki_dir.join("eden_prefix.json"))
        .or_else(|_| EdenFit::load_json(wiki_dir.join("eden_fit.json")))
        .unwrap_or_else(|_| EdenFit::default_prefix(1));
    let q_mmap = unsafe { Mmap::map(&File::open(wiki_dir.join("queries.f32"))?)? };
    let n_q_file = q_mmap.len() / (dims * 4);
    let nq = n_queries.min(n_q_file);
    let gt = read_gt_i32(wiki_dir.join("queries_gt.i32"), n_q_file)?;
    let qids: Vec<u64> = {
        let bytes = std::fs::read(wiki_dir.join("query_ids.u64"))?;
        bytemuck::cast_slice::<u8, u64>(&bytes).to_vec()
    };
    anyhow::ensure!(qids.len() >= nq, "query_ids shorter than queries");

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
        // 61.55M Stage-2 (~23 GiB) exceeds typical Cloud Agent RAM; warm via query touch.
        stage2_io_mode: Stage2IoMode::Mmap,
        ..EngineConfig::default()
    };
    let pipe = QueryPipeline::with_eden(&cfg, &eden);
    let stage2 = Stage2Store::open_with_mode(wiki_dir.join("stage2.bin"), Stage2IoMode::Mmap, 0)?;

    eprintln!("  wiki warmup {nq} queries …");
    set_force_scalar_prefix_scan(false);
    for qi in 0..nq {
        let q = query_at(&q_mmap, qi, dims);
        let plan = pipe.build_plan(q);
        let clusters = ivf.select_clusters(q, nprobe);
        let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
        let mut ids = ivf.remap_hits(&hits);
        ids.truncate(shortlist);
        let _ = stage2.rerank_top_k(q, &ids, stage2_top_k);
    }

    println!("BENCH\tKERNEL\tR@10\tR@100\tscan_ms\tstage2_ms\tTotal_ms\tQPS_1T\tScanSpeedup");
    let mut base_scan = 0.0;
    for (label, force_scalar) in [("scalar", true), ("avx2_fastscan", false)] {
        set_force_scalar_prefix_scan(force_scalar);
        eprintln!("  measuring {label} …");
        let mut scan_sum = 0.0;
        let mut s2_sum = 0.0;
        let mut total_sum = 0.0;
        let mut r10 = 0.0;
        let mut r100 = 0.0;
        for qi in 0..nq {
            let q = query_at(&q_mmap, qi, dims);
            let self_id = qids[qi] as i32;
            let t0 = Instant::now();
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let t_scan = Instant::now();
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            scan_sum += t_scan.elapsed().as_secs_f64() * 1000.0;
            let mut ids = ivf.remap_hits(&hits);
            ids.truncate(shortlist);
            let t_s2 = Instant::now();
            let top = stage2.rerank_top_k(q, &ids, stage2_top_k);
            s2_sum += t_s2.elapsed().as_secs_f64() * 1000.0;
            total_sum += t0.elapsed().as_secs_f64() * 1000.0;
            let pred: Vec<usize> = top.into_iter().map(|(i, _)| i).collect();
            let truth: Vec<i32> = gt[qi]
                .iter()
                .map(|&x| x as i32)
                .filter(|&id| id != self_id && id >= 0)
                .take(100)
                .collect();
            r10 += wiki_recall_at_k(&pred, &truth, 10);
            r100 += wiki_recall_at_k(&pred, &truth, 100);
        }
        let n = nq as f64;
        let scan_ms = scan_sum / n;
        let stage2_ms = s2_sum / n;
        let total_ms = total_sum / n;
        if base_scan == 0.0 {
            base_scan = scan_ms;
        }
        let qps = 1000.0 / total_ms.max(1e-9);
        println!(
            "Wiki_61M\t{label}\t{:.4}\t{:.4}\t{:.3}\t{:.3}\t{:.3}\t{:.2}\t{:.2}×",
            r10 / n,
            r100 / n,
            scan_ms,
            stage2_ms,
            total_ms,
            qps,
            base_scan / scan_ms.max(1e-9)
        );
    }
    set_force_scalar_prefix_scan(false);
    Ok(())
}

fn query_at(mmap: &Mmap, qi: usize, dims: usize) -> &[f32] {
    let off = qi * dims * 4;
    bytemuck::cast_slice(&mmap[off..off + dims * 4])
}

fn read_gt_i32(path: impl AsRef<Path>, n_queries: usize) -> anyhow::Result<Vec<Vec<usize>>> {
    let bytes = std::fs::read(path.as_ref())?;
    let vals: &[i32] = bytemuck::cast_slice(&bytes);
    // Flat row-major: n_queries × k (infer k).
    anyhow::ensure!(!vals.is_empty(), "empty gt");
    anyhow::ensure!(
        vals.len().is_multiple_of(n_queries),
        "gt length not divisible by nq"
    );
    let k = vals.len() / n_queries;
    let mut out = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        let row = &vals[qi * k..(qi + 1) * k];
        out.push(
            row.iter()
                .copied()
                .filter(|&x| x >= 0)
                .map(|x| x as usize)
                .collect(),
        );
    }
    Ok(out)
}

fn recall_at(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let hit = pred.iter().take(k).filter(|i| truth.contains(i)).count();
    hit as f64 / truth.len().min(k) as f64
}

fn wiki_recall_at_k(pred: &[usize], truth: &[i32], k: usize) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    let hits = pred
        .iter()
        .take(k)
        .filter(|&&p| truth.contains(&(p as i32)))
        .count();
    hits as f64 / k.min(truth.len()) as f64
}
