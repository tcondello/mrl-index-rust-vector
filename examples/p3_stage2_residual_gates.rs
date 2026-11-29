#![allow(clippy::needless_range_loop)]
//! P3 Stage-2 residual compression gates (1M MS MARCO).
//!
//! Builds residual Stage-2 files beside a shared IVF Pax index and compares
//! Full4Bit / Residual4Bit / Residual2Bit warm + cold ParallelPread latency.

use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mrl_index::config::{EngineConfig, Stage2IoMode, StrataDepth};
use mrl_index::eden::EdenFit;
use mrl_index::ivf::{load_ivf_index, scan_ivf_blocks_with_clusters};
use mrl_index::pipeline::QueryPipeline;
use mrl_index::retrieval_bench::RetrievalBenchData;
use mrl_index::stage2::{Stage2QuantMode, Stage2Store};

fn main() -> anyhow::Result<()> {
    let src = PathBuf::from("bench_indexes/ivf_768d_emeans");
    let data_dir = PathBuf::from("data/msmarco_gemma2/1m_bin");
    let nprobe = 128usize;
    let shortlist = 1024usize;
    let stage2_top_k = 128usize;
    let n_queries = 6980usize;

    let data = RetrievalBenchData::load(&data_dir)?;
    let nq = n_queries.min(data.n_queries());
    let n_corpus = data.n_corpus();
    let dims = data.dims();

    eprintln!("=== build residual Stage-2 files (n={n_corpus}) ===");
    for (label, mode, out) in [
        (
            "Full4Bit",
            Stage2QuantMode::Full4Bit,
            PathBuf::from("bench_indexes/ivf_768d_s2_full4_gate"),
        ),
        (
            "Residual4Bit",
            Stage2QuantMode::Residual4Bit,
            PathBuf::from("bench_indexes/ivf_768d_s2_res4"),
        ),
        (
            "Residual2Bit",
            Stage2QuantMode::Residual2Bit,
            PathBuf::from("bench_indexes/ivf_768d_s2_res2"),
        ),
    ] {
        prepare_index_dir(&src, &out)?;
        let s2_path = out.join("stage2.bin");
        if !s2_path.exists() || mode != Stage2QuantMode::Full4Bit {
            // Always rebuild residual; for Full4Bit prefer symlink to source if present.
            if mode == Stage2QuantMode::Full4Bit && src.join("stage2.bin").exists() {
                let _ = fs::remove_file(&s2_path);
                symlink(src.join("stage2.bin").canonicalize()?, &s2_path)?;
                eprintln!("  {label}: symlinked existing Full4Bit stage2.bin");
            } else {
                eprintln!("  {label}: encoding {mode:?} …");
                let _ = fs::remove_file(&s2_path);
                Stage2Store::build_from_f32_quant(
                    &s2_path,
                    |i| data.corpus_vector(i),
                    n_corpus,
                    dims,
                    mode,
                )?;
            }
        }
        let store = Stage2Store::open(&s2_path)?;
        eprintln!(
            "  {label}: bpv={} file_mb={:.1}",
            store.bytes_per_vec(),
            store.file_bytes() as f64 / (1024.0 * 1024.0)
        );
    }

    let (blocks, mut ivf) = load_ivf_index(&src)?;
    ivf.ensure_mrl_prefix();
    let eden = EdenFit::load_json(src.join("eden_fit.json"))
        .or_else(|_| EdenFit::load_json(src.join("eden_prefix.json")))
        .unwrap_or_else(|_| EdenFit::default_prefix(1));

    println!("MODE\tB/vec\tFile_MB\tEst_61M_GB\tR@10\tR@100\tWarm_s2_ms\tCold_pread_s2_ms");

    for (label, mode, out) in [
        (
            "Full4Bit",
            Stage2QuantMode::Full4Bit,
            PathBuf::from("bench_indexes/ivf_768d_s2_full4_gate"),
        ),
        (
            "Residual4Bit",
            Stage2QuantMode::Residual4Bit,
            PathBuf::from("bench_indexes/ivf_768d_s2_res4"),
        ),
        (
            "Residual2Bit",
            Stage2QuantMode::Residual2Bit,
            PathBuf::from("bench_indexes/ivf_768d_s2_res2"),
        ),
    ] {
        let cfg = EngineConfig {
            embed_dims: dims,
            shortlist_cand: shortlist,
            strata_depth: StrataDepth::Full64b,
            temporal_filter_enable: false,
            stage2_rerank: true,
            stage2_top_k,
            stage2_bits: mode.bits().as_u8(),
            stage2_quant_mode: mode,
            ivf_nlist: Some(ivf.nlist),
            ivf_nprobe: Some(nprobe),
            ..EngineConfig::default()
        };
        let pipe = QueryPipeline::with_eden(&cfg, &eden);
        let s2_path = out.join("stage2.bin");

        // Warm MmapPrefault
        let warm_store = Stage2Store::open_with_mode(&s2_path, Stage2IoMode::MmapPrefault, 0)?;
        eprintln!("  {label} warm {nq} …");
        for qi in 0..nq.min(64) {
            let q = data.query_vector(qi);
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let pairs = ivf.remap_hits_with_prefix(&hits);
            let _ = warm_store.rerank_top_k_with_prefix(q, &pairs, stage2_top_k);
        }
        let mut warm_s2 = 0.0;
        let mut r10 = 0.0;
        let mut r100 = 0.0;
        for qi in 0..nq {
            let q = data.query_vector(qi);
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let pairs = ivf.remap_hits_with_prefix(&hits);
            let t = Instant::now();
            let top = warm_store.rerank_top_k_with_prefix(q, &pairs, stage2_top_k);
            warm_s2 += t.elapsed().as_secs_f64() * 1000.0;
            let cand: Vec<usize> = top.into_iter().map(|(i, _)| i).collect();
            let reranked = QueryPipeline::rerank_exact_rows(q, &cand, |i| data.corpus_vector(i));
            let pred: Vec<usize> = reranked.into_iter().map(|(i, _)| i).collect();
            let truth10: HashSet<usize> = data.neighbors[qi].iter().take(10).copied().collect();
            let truth100: HashSet<usize> = data.neighbors[qi].iter().take(100).copied().collect();
            r10 += recall_at(&truth10, &pred, 10);
            r100 += recall_at(&truth100, &pred, 100);
            if (qi + 1) % 1000 == 0 {
                eprintln!("    {label} warm {}/{nq}", qi + 1);
            }
        }
        warm_s2 /= nq as f64;
        r10 /= nq as f64;
        r100 /= nq as f64;
        drop(warm_store);

        // Cold ParallelPread
        Stage2Store::drop_page_cache_path(&s2_path)?;
        let cold_store = Stage2Store::open_with_mode(&s2_path, Stage2IoMode::ParallelPread, 0)?;
        cold_store.drop_page_cache()?;
        let mut cold_s2 = 0.0;
        let cold_n = nq.min(200);
        eprintln!("  {label} cold pread {cold_n} …");
        for qi in 0..cold_n {
            let q = data.query_vector(qi);
            let plan = pipe.build_plan(q);
            let clusters = ivf.select_clusters(q, nprobe);
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            let pairs = ivf.remap_hits_with_prefix(&hits);
            let t = Instant::now();
            let _ = cold_store.rerank_top_k_with_prefix(q, &pairs, stage2_top_k);
            cold_s2 += t.elapsed().as_secs_f64() * 1000.0;
        }
        cold_s2 /= cold_n as f64;

        let bpv = cold_store.bytes_per_vec();
        let file_mb = cold_store.file_bytes() as f64 / (1024.0 * 1024.0);
        let est_61 = (bpv as f64 * 61_550_610.0) / (1024.0 * 1024.0 * 1024.0);
        println!(
            "{label}\t{bpv}\t{file_mb:.1}\t{est_61:.2}\t{r10:.4}\t{r100:.4}\t{warm_s2:.3}\t{cold_s2:.3}"
        );
    }
    Ok(())
}

fn prepare_index_dir(src: &Path, out: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(out)?;
    for name in [
        "blocks.bin",
        "ivf.json",
        "eden_fit.json",
        "eden_prefix.json",
    ] {
        let s = src.join(name);
        let d = out.join(name);
        if s.exists() && !d.exists() {
            let _ = symlink(s.canonicalize()?, &d);
        }
    }
    Ok(())
}

fn recall_at(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let hit = pred.iter().take(k).filter(|i| truth.contains(i)).count();
    hit as f64 / truth.len().min(k) as f64
}
