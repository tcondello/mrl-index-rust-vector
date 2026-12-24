//! CLI for mrl-index: init, ingest, query, demo, bench (backed by `MrlDatabase`).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use mrl_index::block::source;
use mrl_index::config::{EngineConfig, StrataDepth};
use mrl_index::gemma_embed::Gemma2Embedder;
use mrl_index::{
    BlockFilter, EmbedInput, HashingEmbedder, MrlDatabase, SearchOpts, VectorEmbedder,
};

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
    /// Create a new empty bootstrap `MrlDatabase` directory.
    Init {
        dir: PathBuf,
        #[arg(long)]
        dims: Option<usize>,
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
        /// Compact delta WAL into main IVF + Stage-2 slabs after ingesting.
        #[arg(long)]
        flush: bool,
        /// Opt-in to local `google/embeddinggemma-2` (768-d).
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
        #[arg(long, default_value_t = 10)]
        k: usize,
        #[arg(long, default_value_t = 64)]
        nprobe: usize,
        #[arg(long, default_value_t = 1024)]
        shortlist: usize,
        #[arg(long)]
        time_lo: Option<u32>,
        #[arg(long)]
        time_hi: Option<u32>,
        #[arg(long)]
        source: Option<String>,
        /// Opt-in to local `google/embeddinggemma-2` (768-d).
        #[arg(long)]
        gemma2: bool,
        /// Optional path to `google/embeddinggemma-2` snapshot dir (overrides `GEMMA2_SNAPSHOT` / HF cache).
        #[arg(long)]
        gemma2_snapshot: Option<PathBuf>,
    },
    /// Synthetic end-to-end demo (build + query + timings).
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

fn parse_source(s: &str) -> u32 {
    match s.to_lowercase().as_str() {
        "slack" => source::SLACK,
        "email" | "mail" => source::EMAIL,
        "code" => source::CODE,
        _ => source::DOC,
    }
}

fn build_embedder(
    dims: usize,
    use_gemma2: bool,
    gemma2_snapshot: Option<&std::path::Path>,
) -> Result<Arc<dyn VectorEmbedder>> {
    if use_gemma2 {
        if dims != 768 {
            bail!("--gemma2 requires a 768-d index (got dims={dims})");
        }
        let embedder = Gemma2Embedder::from_default_or_path(gemma2_snapshot)
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(Arc::new(embedder))
    } else {
        Ok(Arc::new(HashingEmbedder::new(dims)))
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Init { dir, dims, gemma2 } => {
            let dims_v = dims.unwrap_or(768);
            MrlDatabase::create_bootstrap(&dir, dims_v, true, gemma2)?;
            println!(
                "initialized mrl-index (MrlDatabase) at {} (dims={}, embedder={})",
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
            let mut db = MrlDatabase::open(&dir)?;
            let use_g2 = gemma2 || db.live().config.use_gemma2;
            let embedder = build_embedder(db.dims(), use_g2, gemma2_snapshot.as_deref())?;
            db = db.with_embedder(embedder)?;

            let src = parse_source(&source);
            let mut n = 0usize;
            if let Some(t) = text {
                db.add_input(&EmbedInput::Text(&t), Some(&t), timestamp, src)?;
                n += 1;
            }
            if let Some(path) = file {
                let body = std::fs::read_to_string(&path)
                    .with_context(|| format!("read {}", path.display()))?;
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
                    db.add_input(&EmbedInput::Text(line), Some(line), ts, src)?;
                    n += 1;
                }
            }
            if flush && db.delta_len() > 0 {
                db.compact()?;
            }
            println!("ingested {n} passages (total live={})", db.len());
        }
        Cmd::Query {
            dir,
            query,
            k,
            nprobe,
            shortlist,
            time_lo,
            time_hi,
            source,
            gemma2,
            gemma2_snapshot,
        } => {
            let mut db = MrlDatabase::open(&dir)?;
            let use_g2 = gemma2 || db.live().config.use_gemma2;
            let embedder = build_embedder(db.dims(), use_g2, gemma2_snapshot.as_deref())?;
            db = db.with_embedder(embedder)?;

            let opts = SearchOpts {
                k,
                nprobe,
                shortlist,
                filter: BlockFilter {
                    time_lo,
                    time_hi,
                    source_mask: source.as_deref().map(parse_source),
                },
                metadata_filter: None,
            };
            let t0 = Instant::now();
            let result = db.search_input(&EmbedInput::Text(&query), opts)?;
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "query ok — total {:.2} ms (centroid {:.2} | scan {:.2} | stage2 {:.2} | fetch {:.2})",
                total_ms, result.centroid_ms, result.scan_ms, result.stage2_ms, result.fetch_ms
            );
            for (rank, hit) in result.hits.iter().enumerate() {
                let preview: String = hit.text.as_deref().unwrap_or("").chars().take(96).collect();
                println!(
                    "{:>2}. id={}  score={:.4}  {}",
                    rank + 1,
                    hit.id,
                    hit.score,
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

fn demo_corpus(n: usize) -> Vec<String> {
    let topics = [
        "rust ownership borrow checker lifetimes",
        "slack standup yesterday blockers",
        "email invoice payment q3 budget",
        "vector search bitplane popcnt simd",
        "matryoshka representation learning mrl",
        "apple silicon mlx embedding gemma",
        "cauchy schwarz pruning upper bound",
        "passage index jsonl zero copy fetch",
        "ring buffer append only flush block",
        "rag latency budget personal workstation",
    ];
    (0..n)
        .map(|i| {
            let topic = topics[i % topics.len()];
            format!(
                "doc-{i}: {topic} — note {i} discusses practical details for local retrieval systems and workstation RAG."
            )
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
    let embedder = build_embedder(dims, gemma2, gemma2_snapshot.as_deref())?;
    println!(
        "mrl-index demo (MrlDatabase) — {docs} docs, dims={dims}, embedder={}",
        embedder.name()
    );

    let corpus = demo_corpus(docs);
    let t_ing = Instant::now();
    let inputs: Vec<EmbedInput<'_>> = corpus.iter().map(|s| EmbedInput::Text(s)).collect();
    let embs = embedder.embed_docs_batch(&inputs)?;
    let mut flat = Vec::with_capacity(docs * dims);
    for e in embs {
        flat.extend_from_slice(&e);
    }
    let db = MrlDatabase::build_from_slice(&dir, &flat, docs, dims, Some(&corpus), None)?
        .with_embedder(embedder)?;
    let build_ms = t_ing.elapsed().as_secs_f64() * 1000.0;

    println!(
        "built {} passages in {:.1} ms ({:.0} docs/s)",
        db.len(),
        build_ms,
        docs as f64 / (build_ms / 1000.0)
    );

    let queries = [
        "bitplane transposed vector scan popcnt",
        "rust borrow checker ownership",
        "mlx embedding on apple silicon",
        "slack standup blockers",
    ];
    for q in queries {
        let t0 = Instant::now();
        let result = db.search_input(
            &EmbedInput::Text(q),
            SearchOpts {
                k: 5,
                nprobe: 32,
                shortlist: 256,
                filter: BlockFilter::default(),
                metadata_filter: None,
            },
        )?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!();
        println!("Q: {q}");
        println!(
            "   {:.2} ms total  [centroid {:.2} | scan {:.2} | stage2 {:.2} | fetch {:.2}]",
            total_ms, result.centroid_ms, result.scan_ms, result.stage2_ms, result.fetch_ms
        );
        for (i, hit) in result.hits.iter().enumerate() {
            let preview: String = hit.text.as_deref().unwrap_or("").chars().take(72).collect();
            println!("   {:>2}. [{:.3}] {}", i + 1, hit.score, preview);
        }
    }

    println!();
    println!("index path: {}", dir.display());
    Ok(())
}

fn run_bench(blocks: usize, dims: usize) -> Result<()> {
    use mrl_index::block::PaxBlock64;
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

    let plan = QueryPlan::from_query_eden(&q, dims, &eden);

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
