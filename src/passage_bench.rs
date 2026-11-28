//! Exp05: Zstd-dict `passages.bin` disk / latency / parity gate.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::passage::{PassageStore, DEFAULT_ZSTD_DICT_BYTES, DEFAULT_ZSTD_LEVEL};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageBenchCell {
    pub mode: String,
    pub passages_bin_mb: f64,
    pub passages_idx_mb: f64,
    pub dict_kib: f64,
    pub total_mb: f64,
    pub fetch_128_mean_ms: f64,
    pub fetch_128_p99_ms: f64,
    pub fetch_256_mean_ms: f64,
    pub fetch_256_p99_ms: f64,
    pub parity_checked: usize,
    pub parity_ok: usize,
    pub parity_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageBenchReport {
    pub label: String,
    pub n_passages: usize,
    pub dict_bytes: usize,
    pub compression_ratio: f64,
    pub raw_passages_mb: f64,
    pub zstd_passages_mb: f64,
    pub cells: Vec<PassageBenchCell>,
    pub gate_pass: bool,
    pub gate_notes: Vec<String>,
}

fn dir_size_mb(path: &Path) -> f64 {
    path.metadata()
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p * (sorted.len() as f64 - 1.0)).round() as usize).min(sorted.len() - 1);
    sorted[idx]
}

fn load_texts_jsonl(path: &Path, limit: Option<usize>) -> Result<Vec<String>, String> {
    use std::io::{BufRead, BufReader};
    let f = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let text = v
            .get("text")
            .and_then(|t| t.as_str())
            .or_else(|| v.get("passage").and_then(|t| t.as_str()))
            .unwrap_or("")
            .to_string();
        out.push(text);
        if let Some(lim) = limit {
            if out.len() >= lim {
                break;
            }
        }
    }
    Ok(out)
}

fn measure_fetch(
    store: &PassageStore,
    n: usize,
    batch: usize,
    workers: usize,
    rounds: usize,
    seed: u64,
) -> (f64, f64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut times = Vec::with_capacity(rounds);
    // Warm
    let warm: Vec<u64> = (0..batch.min(n) as u64).collect();
    let _ = store.fetch_many_parallel(&warm, workers);

    for _ in 0..rounds {
        let mut ids = Vec::with_capacity(batch);
        for _ in 0..batch {
            ids.push(rng.gen_range(0..n as u64));
        }
        let t0 = Instant::now();
        let _ = store.fetch_many_parallel(&ids, workers).expect("fetch");
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let p99 = percentile(&times, 0.99);
    (mean, p99)
}

fn parity_check(
    raw: &PassageStore,
    zstd: &PassageStore,
    n: usize,
    sample: usize,
    seed: u64,
) -> (usize, usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut ids: Vec<u64> = (0..n as u64).collect();
    ids.shuffle(&mut rng);
    ids.truncate(sample.min(n));
    let mut ok = 0usize;
    for id in &ids {
        let a = raw.fetch_text(*id).expect("raw");
        let b = zstd.fetch_text(*id).expect("zstd");
        if a == b {
            ok += 1;
        }
    }
    (ids.len(), ok)
}

/// Build raw + zstd stores (if missing) and run the Exp05 gate bench.
pub fn run_passage_zstd_bench(
    label: &str,
    texts_jsonl: &Path,
    out_raw_dir: &Path,
    out_zstd_dir: &Path,
    dict_bytes: usize,
    io_workers: usize,
    n_limit: Option<usize>,
) -> Result<PassageBenchReport, String> {
    run_passage_zstd_bench_ex(PassageZstdBenchArgs {
        label,
        texts_jsonl,
        out_raw_dir,
        out_zstd_dir,
        dict_bytes,
        zstd_level: DEFAULT_ZSTD_LEVEL,
        io_workers,
        n_limit,
    })
}

/// Inputs for [`run_passage_zstd_bench_ex`].
pub struct PassageZstdBenchArgs<'a> {
    pub label: &'a str,
    pub texts_jsonl: &'a Path,
    pub out_raw_dir: &'a Path,
    pub out_zstd_dir: &'a Path,
    pub dict_bytes: usize,
    pub zstd_level: i32,
    pub io_workers: usize,
    pub n_limit: Option<usize>,
}

pub fn run_passage_zstd_bench_ex(
    args: PassageZstdBenchArgs<'_>,
) -> Result<PassageBenchReport, String> {
    let PassageZstdBenchArgs {
        label,
        texts_jsonl,
        out_raw_dir,
        out_zstd_dir,
        dict_bytes,
        zstd_level,
        io_workers,
        n_limit,
    } = args;
    eprintln!("loading texts from {} …", texts_jsonl.display());
    let texts = load_texts_jsonl(texts_jsonl, n_limit)?;
    let n = texts.len();
    eprintln!("loaded {n} passages");

    if !out_raw_dir.join("passages.bin").exists() {
        eprintln!("building uncompressed store → {} …", out_raw_dir.display());
        PassageStore::build_uncompressed_texts(out_raw_dir, texts.clone())
            .map_err(|e| e.to_string())?;
    } else {
        eprintln!("reusing uncompressed store at {}", out_raw_dir.display());
    }

    if !out_zstd_dir.join("passages.bin").exists() || !out_zstd_dir.join("zstd.dict").exists() {
        eprintln!("building zstd-dict store → {} …", out_zstd_dir.display());
        let sample_n = (n / 50).clamp(2_000, 20_000);
        PassageStore::build_zstd_texts(out_zstd_dir, &texts, dict_bytes, sample_n, zstd_level)
            .map_err(|e| e.to_string())?;
    } else {
        eprintln!("reusing zstd store at {}", out_zstd_dir.display());
    }

    let raw = PassageStore::open(out_raw_dir).map_err(|e| e.to_string())?;
    let zstd = PassageStore::open(out_zstd_dir).map_err(|e| e.to_string())?;
    assert!(!raw.is_zstd());
    assert!(zstd.is_zstd());

    let raw_bin = dir_size_mb(&out_raw_dir.join("passages.bin"));
    let raw_idx = dir_size_mb(&out_raw_dir.join("passages.idx"));
    let z_bin = dir_size_mb(&out_zstd_dir.join("passages.bin"));
    let z_idx = dir_size_mb(&out_zstd_dir.join("passages.idx"));
    let dict_b = zstd.zstd_dict_len().unwrap_or(0);
    let dict_kib = dict_b as f64 / 1024.0;
    let dict_mb = dict_b as f64 / (1024.0 * 1024.0);

    let rounds = 200;
    let (r128_mean, r128_p99) = measure_fetch(&raw, n, 128, io_workers, rounds, 7);
    let (r256_mean, r256_p99) = measure_fetch(&raw, n, 256, io_workers, rounds, 11);
    let (z128_mean, z128_p99) = measure_fetch(&zstd, n, 128, io_workers, rounds, 13);
    let (z256_mean, z256_p99) = measure_fetch(&zstd, n, 256, io_workers, rounds, 17);

    let (parity_n, parity_ok) = parity_check(&raw, &zstd, n, 1000, 42);
    let parity_pct = 100.0 * parity_ok as f64 / parity_n.max(1) as f64;

    let ratio = if z_bin > 0.0 { raw_bin / z_bin } else { 0.0 };

    let mut notes = Vec::new();
    let gate_ratio = ratio >= 2.5;
    let gate_lat = z128_p99 <= 2.0;
    let gate_parity = parity_ok == parity_n;
    if !gate_ratio {
        notes.push(format!("compression ratio {ratio:.3}× < 2.5×"));
    }
    if !gate_lat {
        notes.push(format!("128-doc p99 {z128_p99:.3} ms > 2.0 ms"));
    }
    if !gate_parity {
        notes.push(format!("parity {parity_ok}/{parity_n}"));
    }
    if notes.is_empty() {
        notes.push("all gates passed".into());
    }

    let cells = vec![
        PassageBenchCell {
            mode: "uncompressed".into(),
            passages_bin_mb: raw_bin,
            passages_idx_mb: raw_idx,
            dict_kib: 0.0,
            total_mb: raw_bin + raw_idx,
            fetch_128_mean_ms: r128_mean,
            fetch_128_p99_ms: r128_p99,
            fetch_256_mean_ms: r256_mean,
            fetch_256_p99_ms: r256_p99,
            parity_checked: parity_n,
            parity_ok: parity_n,
            parity_pct: 100.0,
        },
        PassageBenchCell {
            mode: "zstd_dict".into(),
            passages_bin_mb: z_bin,
            passages_idx_mb: z_idx,
            dict_kib,
            total_mb: z_bin + z_idx + dict_mb,
            fetch_128_mean_ms: z128_mean,
            fetch_128_p99_ms: z128_p99,
            fetch_256_mean_ms: z256_mean,
            fetch_256_p99_ms: z256_p99,
            parity_checked: parity_n,
            parity_ok,
            parity_pct,
        },
    ];

    Ok(PassageBenchReport {
        label: label.into(),
        n_passages: n,
        dict_bytes: dict_b,
        compression_ratio: ratio,
        raw_passages_mb: raw_bin,
        zstd_passages_mb: z_bin,
        cells,
        gate_pass: gate_ratio && gate_lat && gate_parity,
        gate_notes: notes,
    })
}

pub fn default_dict_bytes() -> usize {
    DEFAULT_ZSTD_DICT_BYTES
}

pub fn ensure_parent(path: &Path) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    Ok(())
}

pub fn write_report(path: &Path, report: &PassageBenchReport) -> std::io::Result<()> {
    ensure_parent(path)?;
    fs::write(path, serde_json::to_string_pretty(report).unwrap())
}

pub fn report_paths(base: &str) -> (PathBuf, PathBuf) {
    (
        PathBuf::from(format!("bench_indexes/{base}_raw")),
        PathBuf::from(format!("bench_indexes/{base}")),
    )
}
