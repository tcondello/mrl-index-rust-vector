//! P0 #2 gate measurements: TTFQ, 100k local build, IVF+delta compaction parity.
//!
//! ```text
//! cargo run --release --example p02_delta_gates -- \
//!   --index-dir bench_indexes/ivf_768d_emeans \
//!   --data-dir data/msmarco_gemma2/1m_bin \
//!   --work-dir /tmp/p02_delta_gates
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::Mmap;
use mrl_index::config::{EngineConfig, StrataDepth};
use mrl_index::eden::EdenFit;
use mrl_index::live_ivf::{eval_live_ivf_recall, LiveIvfIndex};
use mrl_index::retrieval_bench::{
    run_retrieval_bench_params_ex, RetrievalBenchData, RetrievalBenchParams,
};

fn main() -> anyhow::Result<()> {
    let mut index_dir = PathBuf::from("bench_indexes/ivf_768d_emeans");
    let mut data_dir = PathBuf::from("data/msmarco_gemma2/1m_bin");
    let mut work_dir = PathBuf::from("/tmp/p02_delta_gates");
    let mut nprobe = 128usize;
    let mut shortlist = 1024usize;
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
            "--work-dir" => {
                work_dir = PathBuf::from(&args[i + 1]);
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
            "--n-queries" => {
                n_queries = args[i + 1].parse()?;
                i += 2;
            }
            other => anyhow::bail!("unknown arg {other}"),
        }
    }

    let dims = 768usize;
    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: shortlist,
        final_top_k: 10,
        stage2_rerank: true,
        stage2_top_k: 128,
        stage2_bits: 4,
        ivf_nlist: Some(1024),
        ivf_nprobe: Some(nprobe),
        temporal_filter_enable: false, // match retrieval-bench / milestone-p0-1
        delta_compact_threshold: 100_000, // disable auto during gates
        ..EngineConfig::default()
    };

    eprintln!("=== 100k local build (flat delta bootstrap) ===");
    let build_dir = work_dir.join("build_100k");
    let _ = fs::remove_dir_all(&build_dir);
    let eden_build = EdenFit::default_prefix(1);
    let mut build_cfg = cfg.clone();
    build_cfg.stage2_rerank = false;
    build_cfg.ivf_auto_promote_threshold = 1_000_000; // stay flat for the gate
    build_cfg.delta_compact_threshold = 1_000_000;
    let emb_path = data_dir.join("embeddings.bin");
    let emb_mmap = unsafe { Mmap::map(&fs::File::open(&emb_path)?)? };
    assert_eq!(emb_mmap.len(), 1_000_000 * dims * 4);
    let row = |i: usize| -> &[f32] {
        let off = i * dims * 4;
        bytemuck::cast_slice(&emb_mmap[off..off + dims * 4])
    };
    let sample_n = 4096usize;
    let sample_slice: &[f32] = bytemuck::cast_slice(&emb_mmap[..sample_n * dims * 4]);
    let rot_build =
        mrl_index::OrthogonalRotation::fit_svd_from_sample(sample_slice, sample_n, dims)
            .map_err(|e| anyhow::anyhow!(e))?;
    let mut live_build =
        LiveIvfIndex::create_bootstrap(&build_dir, build_cfg, eden_build, rot_build)?;
    let t_build = Instant::now();
    for i in 0..100_000 {
        live_build.insert_vector(row(i), 0, 0)?;
    }
    let build_secs = t_build.elapsed().as_secs_f64();
    println!("BUILD_100K_SECS={build_secs:.4}");
    println!("BUILD_100K_DELTA_LEN={}", live_build.delta_len());
    println!("BUILD_100K_NLIST={}", live_build.ivf.nlist);

    eprintln!("=== Single-record TTFQ (100 trials) ===");
    // Fresh copy of IVF for TTFQ so we don't pollute parity workdir.
    let ttfq_dir = work_dir.join("ttfq");
    copy_index(&index_dir, &ttfq_dir)?;
    let eden = EdenFit::load_json(ttfq_dir.join("eden_fit.json"))?;
    let mut live_ttfq = LiveIvfIndex::open(&ttfq_dir, cfg.clone(), eden)?;
    let mut times = Vec::with_capacity(100);
    for trial in 0..100 {
        let emb = row(900_000 + trial);
        let t0 = Instant::now();
        let id = live_ttfq.insert_vector(emb, 0, 0)?;
        let res = live_ttfq.query_vector(emb, nprobe, shortlist)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        times.push(ms);
        if !res.ids.contains(&(id as usize)) {
            eprintln!(
                "WARN: trial {trial} id {id} not in top shortlist (len={})",
                res.ids.len()
            );
        }
        // Tombstone so next insert stays unique / delta doesn't grow forever.
        let _ = live_ttfq.tombstone(id)?;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = times[49];
    let p99 = times[98];
    println!("TTFQ_P50_MS={p50:.4}");
    println!("TTFQ_P99_MS={p99:.4}");

    eprintln!("=== Compaction parity (990k IVF + 10k delta) ===");
    let parity_dir = work_dir.join("parity");
    copy_index(&index_dir, &parity_dir)?;
    // Ensure stage2 present.
    if !parity_dir.join("stage2.bin").exists() {
        anyhow::bail!("stage2.bin missing in {}", parity_dir.display());
    }
    let eden = EdenFit::load_json(parity_dir.join("eden_fit.json"))?;
    let mut live = LiveIvfIndex::open(&parity_dir, cfg.clone(), eden)?;

    // Same-process `main` IVF path (retrieval-bench) vs LiveIvf 0-delta.
    let data = RetrievalBenchData::load(&data_dir)?;
    let nq = n_queries.min(data.n_queries());
    let main_params = RetrievalBenchParams {
        shortlist,
        strata: StrataDepth::Full64b,
        stratum4_weight: cfg.stratum4_weight,
        cs_tolerance: cfg.cs_tolerance,
        collect_scan_stats: false,
        ivf_nlist: Some(1024),
        ivf_nprobe: Some(nprobe),
        ivf_cluster_dims: Some(dims),
        stage2_rerank: true,
        stage2_top_k: 128,
        stage2_bits: 4,
        stage2_io_mode: mrl_index::Stage2IoMode::Auto,
    };
    let main_report = run_retrieval_bench_params_ex(
        "p02-main-ivf",
        &data_dir,
        Some(nq),
        main_params,
        Some(parity_dir.as_path()),
        Some(parity_dir.join("stage2.bin").as_path()),
    )?;
    let scan_main = main_report.mean_scan_ms;
    let s2_main = main_report.mean_stage2_ms.unwrap_or(0.0);
    println!(
        "MAIN_IVF R@10={:.4} R@100={:.4} scan_ms={scan_main:.3} stage2_ms={s2_main:.3}",
        main_report.reranked_recall_at_10, main_report.reranked_recall_at_100
    );

    let (r10_base, r100_base, scan_base, s2_base) = eval_live_ivf_recall(
        &live,
        |qi| data.query_vector(qi).to_vec(),
        |i| data.corpus_vector(i).to_vec(),
        &data.neighbors,
        nq,
        nprobe,
        shortlist,
    );
    println!(
        "BASELINE_0DELTA R@10={r10_base:.4} R@100={r100_base:.4} scan_ms={scan_base:.3} stage2_ms={s2_base:.3}"
    );
    let overhead_vs_main = (scan_base / scan_main - 1.0) * 100.0;
    let overhead_vs_4075 = (scan_base / 4.075 - 1.0) * 100.0;
    println!("SCAN_OVERHEAD_VS_MAIN_PCT={overhead_vs_main:.3}");
    println!("SCAN_OVERHEAD_VS_4p075_PCT={overhead_vs_4075:.3}");

    // Hold out last 10k: tombstone in IVF, append same ids into delta.
    let holdout_start = 990_000usize;
    let holdout_n = 10_000usize;
    for i in 0..holdout_n {
        let id = (holdout_start + i) as u64;
        let found = live.tombstone(id)?;
        if !found {
            // Still append — may already be absent.
        }
        live.delta.append(id, row(holdout_start + i), 0, 1)?;
        live.next_id = live.next_id.max(id + 1);
    }
    println!("PRE_COMPACT_DELTA_LEN={}", live.delta_len());

    let (r10_pre, r100_pre, scan_pre, s2_pre) = eval_live_ivf_recall(
        &live,
        |qi| data.query_vector(qi).to_vec(),
        |i| data.corpus_vector(i).to_vec(),
        &data.neighbors,
        nq,
        nprobe,
        shortlist,
    );
    println!(
        "PRE_COMPACT R@10={r10_pre:.4} R@100={r100_pre:.4} scan_ms={scan_pre:.3} stage2_ms={s2_pre:.3}"
    );

    let stats = live.compact_delta()?;
    println!("COMPACT n={} secs={:.3}", stats.n_compacted, stats.secs);
    println!("POST_COMPACT_DELTA_LEN={}", live.delta_len());

    let (r10_post, r100_post, scan_post, s2_post) = eval_live_ivf_recall(
        &live,
        |qi| data.query_vector(qi).to_vec(),
        |i| data.corpus_vector(i).to_vec(),
        &data.neighbors,
        nq,
        nprobe,
        shortlist,
    );
    println!(
        "POST_COMPACT R@10={r10_post:.4} R@100={r100_post:.4} scan_ms={scan_post:.3} stage2_ms={s2_post:.3}"
    );

    Ok(())
}

fn copy_index(src: &Path, dst: &Path) -> anyhow::Result<()> {
    let _ = fs::remove_dir_all(dst);
    fs::create_dir_all(dst)?;
    for name in ["blocks.bin", "ivf.json", "eden_fit.json", "stage2.bin"] {
        let s = src.join(name);
        if s.exists() {
            fs::copy(&s, dst.join(name))?;
        }
    }
    Ok(())
}
