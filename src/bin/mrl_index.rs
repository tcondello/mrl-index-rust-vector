//! CLI for mrl-index: init, ingest, query, demo, bench.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use mrl_index::block::source;
use mrl_index::config::{EngineConfig, PrefixCodec, SlabResidency, StrataDepth};
use mrl_index::gemma_embed::Gemma2Embedder;
use mrl_index::IndexEngine;

#[derive(Parser, Debug)]
#[command(
    name = "mrl-index",
    version,
    about = "Bitplane-transposed local vector retrieval engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Create a new index directory.
    Init {
        dir: PathBuf,
        #[arg(long)]
        dims: Option<usize>,
        #[arg(long, default_value = "full_64b")]
        strata: String,
        #[arg(long, default_value_t = 64)]
        shortlist: usize,
        /// Prefix codebook: `eden_prod` (default) or `minmax4` (legacy).
        #[arg(long, default_value = "eden_prod")]
        prefix_codec: String,
        /// Opt-in to local `google/embeddinggemma-2` (768-d) instead of the default demo `HashingEmbedder`.
        #[arg(long)]
        gemma2: bool,
    },
    /// Append a text passage (or lines from --file).
    Ingest {
        dir: PathBuf,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long, default_value = "doc")]
        source: String,
        #[arg(long, default_value_t = 0)]
        timestamp: u32,
        #[arg(long)]
        flush: bool,
        /// Opt-in to local `google/embeddinggemma-2` (768-d) + fused `PaxBlock64` ingestion.
        #[arg(long)]
        gemma2: bool,
        /// Optional path to `google/embeddinggemma-2` snapshot dir (overrides `GEMMA2_SNAPSHOT` / HF cache).
        #[arg(long)]
        gemma2_snapshot: Option<PathBuf>,
    },
    /// Run a retrieval query.
    Query {
        dir: PathBuf,
        query: String,
        #[arg(long)]
        time_lo: Option<u32>,
        #[arg(long)]
        time_hi: Option<u32>,
        /// Opt-in to local `google/embeddinggemma-2` (768-d) + `u32` token shortlist reranking.
        #[arg(long)]
        gemma2: bool,
        /// Optional path to `google/embeddinggemma-2` snapshot dir (overrides `GEMMA2_SNAPSHOT` / HF cache).
        #[arg(long)]
        gemma2_snapshot: Option<PathBuf>,
    },
    /// Synthetic end-to-end demo (ingest + query + timings).
    Demo {
        #[arg(long, default_value = "/tmp/mrl-index-demo")]
        dir: PathBuf,
        #[arg(long, default_value_t = 2_048)]
        docs: usize,
        #[arg(long)]
        dims: Option<usize>,
        /// Opt-in to local `google/embeddinggemma-2` (768-d) instead of the default demo `HashingEmbedder`.
        #[arg(long)]
        gemma2: bool,
        /// Optional path to `google/embeddinggemma-2` snapshot dir (overrides `GEMMA2_SNAPSHOT` / HF cache).
        #[arg(long)]
        gemma2_snapshot: Option<PathBuf>,
    },
    /// Micro-benchmark scan throughput on synthetic blocks.
    Bench {
        #[arg(long, default_value_t = 2_048)]
        blocks: usize,
        #[arg(long, default_value_t = 384)]
        dims: usize,
    },
    /// Full recall + ingest suite against Modal MRL embeddings (or --synthetic plumbing).
    BenchSuite {
        #[arg(long, default_value = "run")]
        label: String,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Directory with manifest.json + embeddings.bin + texts.jsonl from Modal.
        #[arg(long, default_value = "data/sec10k_mrl")]
        embeddings: PathBuf,
        /// Use isotropic random vectors (NOT an MRL evaluation — plumbing only).
        #[arg(long)]
        synthetic: bool,
    },
    /// Clean MS MARCO retrieval bench: query emb + exact neighbors + qrels (no self-retrieval).
    BenchRetrieval {
        #[arg(long, default_value = "msmarco")]
        label: String,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Binary bench dir from scripts/parquet_to_bench_bin.py
        #[arg(long, default_value = "data/msmarco_gemma2/smoke_bin")]
        data: PathBuf,
        /// Cap queries (default: all in suite).
        #[arg(long)]
        queries: Option<usize>,
        /// Candidate shortlist before exact-IP rerank. 64 under-recalls on Gemma2@768;
        /// 256–1024 is the quality operating range (see bench_results/ablation/).
        #[arg(long, default_value_t = 256)]
        shortlist: usize,
        #[arg(long, default_value = "full_64b")]
        strata: String,
        /// Query-side Stratum-4 MMSE weight (default 1/√9 ≈ 0.3333).
        #[arg(long, default_value_t = mrl_index::rotate::DEFAULT_STRATUM4_WEIGHT)]
        stratum4_weight: f32,
        /// Cauchy–Schwarz early-reject tolerance.
        #[arg(long, default_value_t = 1.0)]
        cs_tolerance: f32,
        /// Print CS prune keep-rates (forces serial scan).
        #[arg(long, default_value_t = false)]
        scan_stats: bool,
        /// IVF coarse lists (omit for flat scan).
        #[arg(long)]
        ivf_nlist: Option<usize>,
        /// IVF probes per query (requires --ivf-nlist).
        #[arg(long)]
        ivf_nprobe: Option<usize>,
        /// IVF k-means / scoring dims (default: full embed dims, e.g. 768).
        #[arg(long)]
        ivf_cluster_dims: Option<usize>,
        /// Directory to load/save IVF slab (`blocks.bin` + `ivf.json`).
        #[arg(long)]
        ivf_index_dir: Option<PathBuf>,
        /// Opt-in Stage-2 quantized refine after shortlist.
        #[arg(long, default_value_t = false)]
        stage2_rerank: bool,
        /// Keep top-K after Stage-2 (default 128).
        #[arg(long, default_value_t = 128)]
        stage2_top_k: usize,
        /// Stage-2 bits per dim (2 or 4).
        #[arg(long, default_value_t = 4)]
        stage2_bits: u8,
        /// Stage-2 codes path (default: `<ivf-index-dir>/stage2.bin`).
        #[arg(long)]
        stage2_path: Option<PathBuf>,
        /// Stage-2 I/O residency: `auto` | `mmap` | `mmap_prefault` | `parallel_pread`.
        #[arg(long, default_value = "auto")]
        stage2_io_mode: String,
    },
    /// Compare fp32 / fp16 / int8 shortlist rerank parity (Step 4).
    BenchPrecisionRerank {
        #[arg(long, default_value = "step4")]
        label: String,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        queries: Option<usize>,
        #[arg(long, default_value_t = 256)]
        shortlist: usize,
        #[arg(long, default_value = "full_64b")]
        strata: String,
    },
    /// Encode PaxBlocks once; sweep query-side `stratum4_weight` × `cs_tolerance` × shortlist.
    BenchRetrievalSweep {
        #[arg(long, default_value = "sweep")]
        label: String,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        queries: Option<usize>,
        #[arg(long, default_value = "full_64b")]
        strata: String,
        /// Comma-separated shortlists, e.g. `256` or `256,512`.
        #[arg(long, default_value = "256")]
        shortlists: String,
        /// Comma-separated Stratum-4 weights.
        #[arg(long, default_value = "0.20,0.25,0.30,0.3333,0.40")]
        w_s4: String,
        /// Comma-separated CS tolerances.
        #[arg(long, default_value = "1.00,1.05,1.10")]
        cs: String,
    },
    /// Exp05: Zstd-dict passages.bin disk / fetch latency / parity gate.
    BenchPassages {
        #[arg(long, default_value = "exp05-zstd")]
        label: String,
        /// Path to texts.jsonl (e.g. data/msmarco_gemma2/1m_bin/texts.jsonl).
        #[arg(long)]
        texts: PathBuf,
        /// Uncompressed store directory.
        #[arg(long, default_value = "bench_indexes/passages_raw")]
        raw_dir: PathBuf,
        /// Zstd-dict store directory.
        #[arg(long, default_value = "bench_indexes/passages_zstd")]
        zstd_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = mrl_index::passage::DEFAULT_ZSTD_DICT_BYTES)]
        dict_bytes: usize,
        /// Zstd compression level (3 default; 6–9 for higher ratio).
        #[arg(long, default_value_t = mrl_index::passage::DEFAULT_ZSTD_LEVEL)]
        zstd_level: i32,
        #[arg(long, default_value_t = 4)]
        io_workers: usize,
        /// Optional limit on passages (smoke).
        #[arg(long)]
        limit: Option<usize>,
    },
    /// FSST vs Zstd-dict vs uncompressed passages gate (1M MS MARCO).
    BenchPassagesFsst {
        #[arg(long, default_value = "exp-fsst")]
        label: String,
        #[arg(long)]
        texts: PathBuf,
        #[arg(long, default_value = "bench_indexes/passages_raw")]
        raw_dir: PathBuf,
        #[arg(long, default_value = "bench_indexes/passages_zstd")]
        zstd_dir: PathBuf,
        #[arg(long, default_value = "bench_indexes/passages_fsst")]
        fsst_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = mrl_index::passage::DEFAULT_ZSTD_DICT_BYTES)]
        dict_bytes: usize,
        #[arg(long, default_value_t = mrl_index::passage::DEFAULT_ZSTD_LEVEL)]
        zstd_level: i32,
        #[arg(long, default_value_t = mrl_index::passage::DEFAULT_FSST_SAMPLE_N)]
        fsst_sample_n: usize,
        #[arg(long, default_value_t = 4)]
        io_workers: usize,
        #[arg(long)]
        limit: Option<usize>,
    },
}

fn parse_strata(s: &str) -> Result<StrataDepth> {
    match s {
        #[cfg(feature = "ablation")]
        "l0_only" | "L0_ONLY" => Ok(StrataDepth::L0Only),
        #[cfg(not(feature = "ablation"))]
        "l0_only" | "L0_ONLY" => bail!("l0_only requires the `ablation` feature"),
        "l1_rabitq" | "L1_RABITQ" => Ok(StrataDepth::L1Rabitq),
        "full_64b" | "FULL_64B" => Ok(StrataDepth::Full64b),
        other => bail!("unknown strata depth: {other}"),
    }
}

fn parse_prefix_codec(s: &str) -> Result<PrefixCodec> {
    Ok(match s {
        "eden_prod" | "eden" | "EDEN_PROD" => PrefixCodec::EdenProd,
        "minmax4" | "minmax" | "MINMAX4" => PrefixCodec::MinMax4,
        other => bail!("unknown prefix codec: {other} (expected eden_prod|minmax4)"),
    })
}

fn parse_stage2_io_mode(s: &str) -> Result<mrl_index::Stage2IoMode> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "auto" => mrl_index::Stage2IoMode::Auto,
        "mmap" => mrl_index::Stage2IoMode::Mmap,
        "mmap_prefault" | "mmap-prefault" | "prefault" => mrl_index::Stage2IoMode::MmapPrefault,
        "parallel_pread" | "parallel-pread" | "pread" => mrl_index::Stage2IoMode::ParallelPread,
        other => bail!(
            "unknown stage2_io_mode: {other} (expected auto|mmap|mmap_prefault|parallel_pread)"
        ),
    })
}

fn parse_source(s: &str) -> u32 {
    match s.to_lowercase().as_str() {
        "slack" => source::SLACK,
        "email" | "mail" => source::EMAIL,
        "code" => source::CODE,
        _ => source::DOC,
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Init {
            dir,
            dims,
            strata,
            shortlist,
            prefix_codec,
            gemma2,
        } => {
            let strata_depth = parse_strata(&strata)?;
            let cfg = EngineConfig {
                embed_dims: dims.unwrap_or(if gemma2 { 768 } else { 384 }),
                strata_depth,
                #[cfg(feature = "ablation")]
                allow_l0_ablation: matches!(strata_depth, StrataDepth::L0Only),
                shortlist_cand: shortlist,
                prefix_codec: parse_prefix_codec(&prefix_codec)?,
                use_gemma2: gemma2,
                ..EngineConfig::default()
            };
            let dims_v = cfg.embed_dims;
            let prefix_v = cfg.prefix_codec;
            IndexEngine::create(&dir, cfg)?;
            println!(
                "initialized mrl-index at {} (dims={}, prefix={prefix_v:?}, embedder={})",
                dir.display(),
                dims_v,
                if gemma2 {
                    "google/embeddinggemma-2"
                } else {
                    "hashing-demo"
                }
            );
        }
        Cmd::Ingest {
            dir,
            text,
            file,
            source,
            timestamp,
            flush,
            gemma2,
            gemma2_snapshot,
        } => {
            let mut engine = IndexEngine::open(&dir)?;
            if gemma2 || engine.config().use_gemma2 {
                if engine.config().embed_dims != 768 {
                    bail!(
                        "--gemma2 requires a 768-d index (index at {} has embed_dims={}); initialize with `mrl-index init --gemma2`",
                        dir.display(),
                        engine.config().embed_dims
                    );
                }
                let embedder = Gemma2Embedder::from_default_or_path(gemma2_snapshot.as_deref())
                    .map_err(|e| anyhow::anyhow!(e))?;
                engine = engine.with_gemma2_embedder(embedder);
            }
            let src = parse_source(&source);
            let mut n = 0usize;
            if let Some(t) = text {
                engine.ingest(t, timestamp, src)?;
                n += 1;
            }
            if let Some(path) = file {
                let body = std::fs::read_to_string(&path)
                    .with_context(|| format!("read {}", path.display()))?;
                let mut batch_items: Vec<(String, u32, u32)> = Vec::new();
                for (i, line) in body.lines().enumerate() {
                    let line = line.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let ts = if timestamp == 0 {
                        (i + 1) as u32
                    } else {
                        timestamp
                    };
                    batch_items.push((line.to_string(), ts, src));
                }
                n += batch_items.len();
                if !batch_items.is_empty() {
                    engine.ingest_batch(&batch_items)?;
                }
            }
            if flush {
                engine.flush()?;
            }
            println!("ingested {n} passages (total {})", engine.passage_count());
        }
        Cmd::Query {
            dir,
            query,
            time_lo,
            time_hi,
            gemma2,
            gemma2_snapshot,
        } => {
            let mut engine = IndexEngine::open(&dir)?;
            if gemma2 || engine.config().use_gemma2 {
                if engine.config().embed_dims != 768 {
                    bail!(
                        "--gemma2 requires a 768-d index (index at {} has embed_dims={})",
                        dir.display(),
                        engine.config().embed_dims
                    );
                }
                let embedder = Gemma2Embedder::from_default_or_path(gemma2_snapshot.as_deref())
                    .map_err(|e| anyhow::anyhow!(e))?;
                engine = engine.with_gemma2_embedder(embedder);
            }
            let result = engine.query_filtered(&query, time_lo, time_hi)?;
            println!(
                "query ok — total {:.2} ms (embed {:.2} | scan {:.2} | fetch {:.2} | rerank {:.2})  blocks={} shortlist={}",
                result.stats.total_ms,
                result.stats.embed_ms,
                result.stats.scan_ms,
                result.stats.fetch_ms,
                result.stats.rerank_ms,
                result.stats.blocks_scanned,
                result.stats.shortlist
            );
            for (rank, hit) in result.hits.iter().enumerate() {
                let preview: String = hit.text.chars().take(96).collect();
                println!(
                    "{:>2}. id={}  exact={:.4}  scan={:.4}  {}",
                    rank + 1,
                    hit.passage_id,
                    hit.exact_score,
                    hit.scan_score,
                    preview
                );
            }
        }
        Cmd::Demo {
            dir,
            docs,
            dims,
            gemma2,
            gemma2_snapshot,
        } => {
            let resolved_dims = dims.unwrap_or(if gemma2 { 768 } else { 384 });
            run_demo(dir, docs, resolved_dims, gemma2, gemma2_snapshot)?;
        }
        Cmd::Bench { blocks, dims } => {
            run_bench(blocks, dims)?;
        }
        Cmd::BenchSuite {
            label,
            out,
            embeddings,
            synthetic,
        } => {
            let report = if synthetic {
                eprintln!(
                    "warning: --synthetic uses isotropic unit vectors; this is NOT an MRL evaluation"
                );
                let scan = mrl_index::benchmark::run_scan_recall_synthetic(
                    &label,
                    8_192,
                    32,
                    384,
                    64,
                    StrataDepth::Full64b,
                    42,
                );
                let ingest = mrl_index::benchmark::run_ingest_bench(&label, 4_096, 384);
                mrl_index::benchmark::BenchSuiteReport {
                    label: label.clone(),
                    scan,
                    ingest,
                }
            } else {
                mrl_index::benchmark::run_suite_mrl(&label, &embeddings).with_context(|| {
                    format!(
                        "load MRL embeddings from {} — run: modal run modal/embed_sec10k_mrl.py",
                        embeddings.display()
                    )
                })?
            };
            report.print_summary();
            if let Some(path) = out {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&path, report.to_json_pretty())?;
                println!("wrote {}", path.display());
            }
        }
        Cmd::BenchRetrieval {
            label,
            out,
            data,
            queries,
            shortlist,
            strata,
            stratum4_weight,
            cs_tolerance,
            scan_stats,
            ivf_nlist,
            ivf_nprobe,
            ivf_cluster_dims,
            ivf_index_dir,
            stage2_rerank,
            stage2_top_k,
            stage2_bits,
            stage2_path,
            stage2_io_mode,
        } => {
            let strata = parse_strata(&strata)?;
            let stage2_io_mode = parse_stage2_io_mode(&stage2_io_mode)?;
            let params = mrl_index::retrieval_bench::RetrievalBenchParams {
                shortlist,
                strata,
                stratum4_weight,
                cs_tolerance,
                collect_scan_stats: scan_stats,
                ivf_nlist,
                ivf_nprobe,
                ivf_cluster_dims,
                stage2_rerank,
                stage2_top_k,
                stage2_bits,
                stage2_io_mode,
            };
            let report = mrl_index::retrieval_bench::run_retrieval_bench_params_ex(
                &label,
                &data,
                queries,
                params,
                ivf_index_dir.as_deref(),
                stage2_path.as_deref(),
            )
            .with_context(|| {
                format!(
                    "load retrieval bench from {} — run: python3 scripts/parquet_to_bench_bin.py <parquet_suite> <bin_dir>",
                    data.display()
                )
            })?;
            report.print_summary();
            if let Some(path) = out {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&path, report.to_json_pretty())?;
                println!("wrote {}", path.display());
            }
        }
        Cmd::BenchPrecisionRerank {
            label,
            out_dir,
            data,
            queries,
            shortlist,
            strata,
        } => {
            let strata = parse_strata(&strata)?;
            std::fs::create_dir_all(&out_dir)?;
            let reports = mrl_index::retrieval_bench::run_precision_rerank_bench(
                &label, &data, queries, shortlist, strata,
            )
            .with_context(|| format!("precision bench from {}", data.display()))?;
            let mut summary = Vec::new();
            for report in &reports {
                report.print_summary();
                let path = out_dir.join(format!("{}.json", report.label));
                std::fs::write(&path, report.to_json_pretty())?;
                summary.push(serde_json::to_value(report)?);
            }
            let summary_path = out_dir.join("summary.json");
            std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;
            println!("wrote {} + {}", reports.len(), summary_path.display());
        }
        Cmd::BenchRetrievalSweep {
            label,
            out_dir,
            data,
            queries,
            strata,
            shortlists,
            w_s4,
            cs,
        } => {
            let strata = parse_strata(&strata)?;
            let parse_f32s = |s: &str| -> Result<Vec<f32>> {
                s.split(',')
                    .map(|p| p.trim().parse::<f32>().map_err(|e| anyhow::anyhow!("{e}")))
                    .collect()
            };
            let parse_usizes = |s: &str| -> Result<Vec<usize>> {
                s.split(',')
                    .map(|p| {
                        p.trim()
                            .parse::<usize>()
                            .map_err(|e| anyhow::anyhow!("{e}"))
                    })
                    .collect()
            };
            let shortlists = parse_usizes(&shortlists)?;
            let w_s4 = parse_f32s(&w_s4)?;
            let cs = parse_f32s(&cs)?;
            std::fs::create_dir_all(&out_dir)?;
            let reports = mrl_index::retrieval_bench::run_retrieval_sweep(
                mrl_index::retrieval_bench::RetrievalSweepArgs {
                    data_dir: &data,
                    n_queries: queries,
                    strata,
                    shortlists: &shortlists,
                    w_s4_values: &w_s4,
                    cs_values: &cs,
                    label_prefix: &label,
                    out_dir: Some(out_dir.as_path()),
                    collect_scan_stats: true,
                },
            )
            .with_context(|| format!("sweep from {}", data.display()))?;
            let mut summary = Vec::new();
            for report in &reports {
                summary.push(serde_json::json!({
                    "label": report.label,
                    "shortlist": report.shortlist,
                    "stratum4_weight": report.stratum4_weight,
                    "cs_tolerance": report.cs_tolerance,
                    "cov@10": report.shortlist_coverage_at_10,
                    "reranked_R@10": report.reranked_recall_at_10,
                    "reranked_R@100": report.reranked_recall_at_100,
                    "qrels_R@10": report.qrels_recall_at_10,
                    "qrels_nDCG@10": report.qrels_ndcg_at_10,
                    "mean_scan_ms": report.mean_scan_ms,
                    "mean_plan_ms": report.mean_plan_ms,
                    "mean_exact_rerank_ms": report.mean_exact_rerank_ms,
                    "keep_prefix": report.keep_prefix,
                    "keep_s1": report.keep_s1,
                    "keep_s4bud": report.keep_s4bud,
                    "pushed": report.pushed,
                }));
            }
            let summary_path = out_dir.join("sweep_summary.json");
            std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;
            println!("wrote {} cells + {}", reports.len(), summary_path.display());
        }
        Cmd::BenchPassages {
            label,
            texts,
            raw_dir,
            zstd_dir,
            out,
            dict_bytes,
            zstd_level,
            io_workers,
            limit,
        } => {
            let report = mrl_index::passage_bench::run_passage_zstd_bench_ex(
                mrl_index::passage_bench::PassageZstdBenchArgs {
                    label: &label,
                    texts_jsonl: &texts,
                    out_raw_dir: &raw_dir,
                    out_zstd_dir: &zstd_dir,
                    dict_bytes,
                    zstd_level,
                    io_workers,
                    n_limit: limit,
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            println!("=== passage zstd bench [{}] ===", report.label);
            println!(
                "n={}  dict={} KiB  ratio={:.2}×  (raw {:.1} MB → zstd {:.1} MB)",
                report.n_passages,
                report.dict_bytes as f64 / 1024.0,
                report.compression_ratio,
                report.raw_passages_mb,
                report.zstd_passages_mb
            );
            for c in &report.cells {
                println!(
                    "  {:12} train={:.1} ms  bin={:.1} MB  ratio={:.2}×  fetch10/128/256 p99={:.3}/{:.3}/{:.3} ms  parity={:.1}%",
                    c.mode,
                    c.train_ms,
                    c.passages_bin_mb,
                    c.compression_ratio,
                    c.fetch_10_p99_ms,
                    c.fetch_128_p99_ms,
                    c.fetch_256_p99_ms,
                    c.parity_pct
                );
            }
            println!(
                "gate: {} — {}",
                if report.gate_pass { "PASS" } else { "FAIL" },
                report.gate_notes.join("; ")
            );
            if let Some(path) = out {
                mrl_index::passage_bench::write_report(&path, &report)?;
                println!("wrote {}", path.display());
            }
        }
        Cmd::BenchPassagesFsst {
            label,
            texts,
            raw_dir,
            zstd_dir,
            fsst_dir,
            out,
            dict_bytes,
            zstd_level,
            fsst_sample_n,
            io_workers,
            limit,
        } => {
            let report = mrl_index::passage_bench::run_passage_fsst_bench_ex(
                mrl_index::passage_bench::PassageFsstBenchArgs {
                    label: &label,
                    texts_jsonl: &texts,
                    out_raw_dir: &raw_dir,
                    out_zstd_dir: &zstd_dir,
                    out_fsst_dir: &fsst_dir,
                    dict_bytes,
                    zstd_level,
                    fsst_sample_n,
                    io_workers,
                    n_limit: limit,
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            println!("=== passage FSST bench [{}] ===", report.label);
            println!(
                "n={}  fsst_table={} B  ratio={:.2}×  (raw {:.1} MB → fsst {:.1} MB)",
                report.n_passages,
                report.dict_bytes,
                report.compression_ratio,
                report.raw_passages_mb,
                report.fsst_passages_mb.unwrap_or(0.0)
            );
            println!("MODE\ttrain_ms\tbin_MB\tratio\tp10\tp128\tp256\tparity");
            for c in &report.cells {
                println!(
                    "{}\t{:.2}\t{:.1}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{:.1}%",
                    c.mode,
                    c.train_ms,
                    c.passages_bin_mb,
                    c.compression_ratio,
                    c.fetch_10_p99_ms,
                    c.fetch_128_p99_ms,
                    c.fetch_256_p99_ms,
                    c.parity_pct
                );
            }
            println!(
                "gate: {} — {}",
                if report.gate_pass { "PASS" } else { "FAIL" },
                report.gate_notes.join("; ")
            );
            if let Some(path) = out {
                mrl_index::passage_bench::write_report(&path, &report)?;
                println!("wrote {}", path.display());
            }
        }
    }
    Ok(())
}

fn demo_corpus(n: usize) -> Vec<(String, u32, u32)> {
    let topics = [
        ("rust ownership borrow checker lifetimes", source::CODE),
        ("slack standup yesterday blockers", source::SLACK),
        ("email invoice payment q3 budget", source::EMAIL),
        ("vector search bitplane popcnt simd", source::DOC),
        ("matryoshka representation learning mrl", source::DOC),
        ("apple silicon mlx embedding gemma", source::DOC),
        ("cauchy schwarz pruning upper bound", source::DOC),
        ("passage index jsonl zero copy fetch", source::CODE),
        ("ring buffer append only flush block", source::CODE),
        ("rag latency budget personal workstation", source::DOC),
    ];
    (0..n)
        .map(|i| {
            let (topic, src) = topics[i % topics.len()];
            let text = format!(
                "doc-{i}: {topic} — note {i} discusses practical details for local retrieval systems and workstation RAG."
            );
            (text, (1_700_000_000 + i) as u32, src)
        })
        .collect()
}

fn run_demo(
    dir: PathBuf,
    docs: usize,
    dims: usize,
    gemma2: bool,
    gemma2_snapshot: Option<PathBuf>,
) -> Result<()> {
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    let cfg = EngineConfig {
        embed_dims: dims,
        strata_depth: StrataDepth::Full64b,
        slab_residency: SlabResidency::RamLocked,
        shortlist_cand: 64,
        final_top_k: 5,
        use_gemma2: gemma2,
        ..EngineConfig::default()
    };

    println!(
        "mrl-index demo — {docs} docs, dims={dims}, embedder={}",
        if gemma2 {
            "google/embeddinggemma-2"
        } else {
            "hashing-demo"
        }
    );
    let mut engine = IndexEngine::create(&dir, cfg)?;
    if gemma2 {
        let embedder = Gemma2Embedder::from_default_or_path(gemma2_snapshot.as_deref())
            .map_err(|e| anyhow::anyhow!(e))?;
        engine = engine.with_gemma2_embedder(embedder);
    }

    let corpus = demo_corpus(docs);
    let t_ing = Instant::now();
    engine.ingest_batch(&corpus)?;
    engine.flush()?;
    let ingest_ms = t_ing.elapsed().as_secs_f64() * 1000.0;

    println!(
        "ingested {} passages into {} PaxBlock64 macro-blocks in {:.1} ms ({:.0} docs/s)",
        engine.passage_count(),
        engine.block_count(),
        ingest_ms,
        docs as f64 / (ingest_ms / 1000.0)
    );

    let queries = [
        "bitplane transposed vector scan popcnt",
        "rust borrow checker ownership",
        "mlx embedding on apple silicon",
        "slack standup blockers",
    ];

    for q in queries {
        let result = engine.query(q)?;
        println!();
        println!("Q: {q}");
        println!(
            "   {:.2} ms total  [embed {:.2} | scan {:.2} | fetch {:.2} | rerank {:.2}]  shortlist={}",
            result.stats.total_ms,
            result.stats.embed_ms,
            result.stats.scan_ms,
            result.stats.fetch_ms,
            result.stats.rerank_ms,
            result.stats.shortlist
        );
        for (i, hit) in result.hits.iter().enumerate() {
            let preview: String = hit.text.chars().take(72).collect();
            println!("   {:>2}. [{:.3}] {}", i + 1, hit.exact_score, preview);
        }
    }

    println!();
    println!("index path: {}", dir.display());
    Ok(())
}

fn run_bench(blocks: usize, dims: usize) -> Result<()> {
    use mrl_index::block::PaxBlock64;
    use mrl_index::config::EngineConfig;
    use mrl_index::quantize::encode_block;
    use mrl_index::scan::{scan_blocks, QueryPlan};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut data: Vec<PaxBlock64> = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut v = vec![0.0f32; dims];
            for x in &mut v {
                *x = rng.gen_range(-1.0..1.0);
            }
            // l2 normalize
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            for x in &mut v {
                *x /= n;
            }
            vecs.push(v);
        }
        let refs: Vec<&[f32]> = vecs.iter().map(|v| v.as_slice()).collect();
        let ts = vec![1u32; 64];
        let src = vec![source::DOC; 64];
        data.push(encode_block(&refs, &ts, &src, dims));
    }

    let mut q = vec![0.0f32; dims];
    for x in &mut q {
        *x = rng.gen_range(-1.0..1.0);
    }
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in &mut q {
        *x /= n;
    }

    let plan = QueryPlan::from_query(&q, dims);
    let cfg = EngineConfig {
        embed_dims: dims,
        strata_depth: StrataDepth::Full64b,
        shortlist_cand: 64,
        ..EngineConfig::default()
    };

    // Warmup
    let _ = scan_blocks(&data, &plan, &cfg, None, None);

    let t = Instant::now();
    let hits = scan_blocks(&data, &plan, &cfg, None, None);
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let rows = blocks * 64;
    println!(
        "scanned {rows} vectors ({blocks} blocks) in {ms:.3} ms  → {:.1} Mvecs/s  shortlist_top={}",
        (rows as f64 / (ms / 1000.0)) / 1e6,
        hits.first().map(|h| h.score).unwrap_or(0.0)
    );
    Ok(())
}
