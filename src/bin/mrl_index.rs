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
        #[arg(long, default_value_t = 256)]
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
        #[arg(long, default_value_t = 768)]
        dims: usize,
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
                embed_dims: dims.unwrap_or(768),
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
            let resolved_dims = dims.unwrap_or(768);
            run_demo(dir, docs, resolved_dims, gemma2, gemma2_snapshot)?;
        }
        Cmd::Bench { blocks, dims } => {
            run_bench(blocks, dims)?;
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
        slab_residency: SlabResidency::MmapWillneed,
        shortlist_cand: 256,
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
    use mrl_index::eden::EdenFit;
    use mrl_index::quantize::encode_block_with_fit;
    use mrl_index::scan::{scan_blocks, QueryPlan};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let cfg = EngineConfig {
        embed_dims: dims,
        strata_depth: StrataDepth::Full64b,
        shortlist_cand: 256,
        ..EngineConfig::default()
    };
    let eden = EdenFit::default_prefix(cfg.eden_seed);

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
        data.push(encode_block_with_fit(&refs, &ts, &src, dims, Some(&eden)));
    }

    let mut q = vec![0.0f32; dims];
    for x in &mut q {
        *x = rng.gen_range(-1.0..1.0);
    }
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in &mut q {
        *x /= n;
    }

    let plan = QueryPlan::from_query_with_eden(&q, dims, &eden);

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
