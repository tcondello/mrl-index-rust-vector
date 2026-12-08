//! USearchWiki 61.55M o-means / e-means end-to-end harness (build + bench + TTFQ).
//!
//! ```text
//! cargo run --release --manifest-path benchmarks/Cargo.toml --bin omeans_usearchwiki_e2e -- --build
//! cargo run --release --manifest-path benchmarks/Cargo.toml --bin omeans_usearchwiki_e2e -- --bench
//! cargo run --release --manifest-path benchmarks/Cargo.toml --bin omeans_usearchwiki_e2e -- --ttfq
//! ```

use std::path::PathBuf;

use mrl_benchmarks::usearchwiki_e2e::{
    bench_cells_for_mode, encode_stage2_int8_from_corpus, run_omeans_e2e_bench_with_mode,
    run_omeans_e2e_build, run_omeans_e2e_ttfq, write_json_report, OmeansE2eBuildParams,
    Stage2BenchMode, DEFAULT_DATA_DIR, DEFAULT_INDEX_DIR, DEFAULT_LEGACY_QUERIES,
};

fn main() -> anyhow::Result<()> {
    let mut do_build = false;
    let mut do_encode_int8 = false;
    let mut do_bench = false;
    let mut do_ttfq = false;
    let mut data_dir = PathBuf::from(DEFAULT_DATA_DIR);
    let mut index_dir = PathBuf::from(DEFAULT_INDEX_DIR);
    let mut legacy_queries = Some(PathBuf::from(DEFAULT_LEGACY_QUERIES));
    let mut max_shards: Option<usize> = None;
    let mut max_vectors: Option<u64> = None;
    let mut skip_download = false;
    let mut resume_corpus = false;
    let mut force_nlist: Option<usize> = None;
    let mut ttfq_trials = 50usize;
    let mut stage2_mode = Stage2BenchMode::Int8;
    let mut report_out: Option<PathBuf> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--build" => {
                do_build = true;
                i += 1;
            }
            "--encode-stage2-int8" => {
                do_encode_int8 = true;
                i += 1;
            }
            "--bench" => {
                do_bench = true;
                i += 1;
            }
            "--ttfq" => {
                do_ttfq = true;
                i += 1;
            }
            "--stage2-mode" => {
                stage2_mode = Stage2BenchMode::parse(&args[i + 1]).map_err(anyhow::Error::msg)?;
                i += 2;
            }
            "--report-out" => {
                report_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--data-dir" => {
                data_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--index-dir" => {
                index_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--legacy-queries-dir" => {
                legacy_queries = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--no-legacy-queries" => {
                legacy_queries = None;
                i += 1;
            }
            "--max-shards" => {
                max_shards = Some(args[i + 1].parse()?);
                i += 2;
            }
            "--max-vectors" => {
                max_vectors = Some(args[i + 1].parse()?);
                i += 2;
            }
            "--skip-download" => {
                skip_download = true;
                i += 1;
            }
            "--resume-corpus" => {
                resume_corpus = true;
                i += 1;
            }
            "--force-nlist" => {
                force_nlist = Some(args[i + 1].parse()?);
                i += 2;
            }
            "--ttfq-trials" => {
                ttfq_trials = args[i + 1].parse()?;
                i += 2;
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => anyhow::bail!("unknown arg {other} (try --help)"),
        }
    }

    if !do_build && !do_encode_int8 && !do_bench && !do_ttfq {
        print_help();
        anyhow::bail!("specify at least one of --build, --encode-stage2-int8, --bench, --ttfq");
    }

    if do_build {
        let params = OmeansE2eBuildParams {
            data_dir,
            index_dir: index_dir.clone(),
            legacy_queries_dir: legacy_queries,
            max_shards,
            max_vectors,
            skip_download,
            resume_corpus,
            force_nlist,
            ..OmeansE2eBuildParams::default()
        };
        let report = run_omeans_e2e_build(&params).map_err(anyhow::Error::msg)?;
        write_json_report(&index_dir.join("build_meta.json"), &report)
            .map_err(anyhow::Error::msg)?;
        println!(
            "BUILD_OK N={} pass1={:.1}s pass2={:.1}s pack={:.1}s peak_rss={:.2}GiB omeans={}",
            report.n_vectors,
            report.pass1_wall_s,
            report.pass2_wall_s,
            report.pack_wall_s,
            report.peak_rss_gb,
            report.uses_omeans
        );
    }

    if do_encode_int8 {
        let enc = encode_stage2_int8_from_corpus(&index_dir).map_err(anyhow::Error::msg)?;
        println!(
            "STAGE2_INT8_OK N={} bpv={} size={:.1}MiB wall={:.1}s peak_rss={:.2}GiB threads={}",
            enc.n_vectors,
            enc.bytes_per_vec,
            enc.stage2_mib,
            enc.encode_wall_s,
            enc.peak_rss_gib,
            enc.threads
        );
    }

    if do_bench {
        let cells = bench_cells_for_mode(stage2_mode);
        let report = run_omeans_e2e_bench_with_mode(&index_dir, &cells, stage2_mode)
            .map_err(anyhow::Error::msg)?;
        let out_path = report_out.unwrap_or_else(|| index_dir.join("bench_report.json"));
        write_json_report(&out_path, &report).map_err(anyhow::Error::msg)?;
        for c in &report.cells {
            println!(
                "BENCH\t{}\t{}\tnprobe={}\tsl={}\tfunnel={}\tR@10={:.4}\tR@100={:.4}\tsl_cov@10={:.4}\ttotal_ms={:.3}\tqps={:.1}",
                c.stage2_mode,
                c.label,
                c.nprobe,
                c.shortlist,
                c.funnel,
                c.r_at_10,
                c.r_at_100,
                c.shortlist_cov_at_10,
                c.mean_total_ms,
                c.qps
            );
        }
    }

    if do_ttfq {
        let report =
            run_omeans_e2e_ttfq(&index_dir, ttfq_trials, 64, 1024).map_err(anyhow::Error::msg)?;
        write_json_report(&index_dir.join("ttfq_report.json"), &report)
            .map_err(anyhow::Error::msg)?;
        println!(
            "TTFQ_P50_MS={:.4}\tTTFQ_P99_MS={:.4}",
            report.p50_ms, report.p99_ms
        );
    }

    Ok(())
}

fn print_help() {
    eprintln!(
        r#"omeans_usearchwiki_e2e — USearchWiki o-means e2e harness

  --build              Stream/download shards, e-means fit, o-means assign, pack
  --encode-stage2-int8 Encode Stage-2 affine Int8 store (`stage2_int8.bin`) from corpus.f16
  --bench              Warm/cold query cells (np64/sl1024, np64/sl2048, np128/sl1024, cold pread)
  --ttfq               LiveIvf insert+query latency ({DEFAULT_INDEX_DIR}, 50 trials default)

  --stage2-mode MODE   int8 (default) | full_4bit | fp16
  --report-out PATH    override output JSON report path (default <index-dir>/bench_report.json)
  --data-dir PATH      default {DEFAULT_DATA_DIR}
  --index-dir PATH     default {DEFAULT_INDEX_DIR}
  --legacy-queries-dir PATH   copy queries from full build (default {DEFAULT_LEGACY_QUERIES})
  --no-legacy-queries  generate queries during ingest instead

  Smoke / resume:
  --max-shards N  --max-vectors N  --skip-download  --resume-corpus  --force-nlist N
  --ttfq-trials N
"#
    );
}
