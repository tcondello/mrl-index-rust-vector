//! Passage compression benches: uncompressed / Zstd-dict / FSST gates.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use mrl_index::passage::{
    PassageStore, DEFAULT_FSST_SAMPLE_N, DEFAULT_ZSTD_DICT_BYTES, DEFAULT_ZSTD_LEVEL,
    FSST_TABLE_FILE,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageBenchCell {
    pub mode: String,
    pub train_ms: f64,
    pub passages_bin_mb: f64,
    pub passages_idx_mb: f64,
    pub dict_kib: f64,
    pub total_mb: f64,
    pub compression_ratio: f64,
    pub fetch_10_mean_ms: f64,
    pub fetch_10_p99_ms: f64,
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
    pub fsst_passages_mb: Option<f64>,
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
    other: &PassageStore,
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
        let b = other.fetch_text(*id).expect("other");
        if a == b {
            ok += 1;
        }
    }
    (ids.len(), ok)
}

#[allow(clippy::too_many_arguments)]
fn cell_for(
    mode: &str,
    store: &PassageStore,
    bin_path: &Path,
    idx_path: &Path,
    dict_bytes: usize,
    train_ms: f64,
    raw_bin_mb: f64,
    n: usize,
    io_workers: usize,
    parity: (usize, usize),
    seed_base: u64,
) -> PassageBenchCell {
    let bin_mb = dir_size_mb(bin_path);
    let idx_mb = dir_size_mb(idx_path);
    let dict_kib = dict_bytes as f64 / 1024.0;
    let dict_mb = dict_bytes as f64 / (1024.0 * 1024.0);
    let rounds = 200;
    let (f10_mean, f10_p99) = measure_fetch(store, n, 10, io_workers, rounds, seed_base);
    let (f128_mean, f128_p99) = measure_fetch(store, n, 128, io_workers, rounds, seed_base + 1);
    let (f256_mean, f256_p99) = measure_fetch(store, n, 256, io_workers, rounds, seed_base + 2);
    let ratio = if bin_mb > 0.0 {
        raw_bin_mb / bin_mb
    } else {
        0.0
    };
    PassageBenchCell {
        mode: mode.into(),
        train_ms,
        passages_bin_mb: bin_mb,
        passages_idx_mb: idx_mb,
        dict_kib,
        total_mb: bin_mb + idx_mb + dict_mb,
        compression_ratio: ratio,
        fetch_10_mean_ms: f10_mean,
        fetch_10_p99_ms: f10_p99,
        fetch_128_mean_ms: f128_mean,
        fetch_128_p99_ms: f128_p99,
        fetch_256_mean_ms: f256_mean,
        fetch_256_p99_ms: f256_p99,
        parity_checked: parity.0,
        parity_ok: parity.1,
        parity_pct: 100.0 * parity.1 as f64 / parity.0.max(1) as f64,
    }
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

    let zstd_train_ms = if !out_zstd_dir.join("passages.bin").exists()
        || !out_zstd_dir.join("zstd.dict").exists()
    {
        eprintln!("building zstd-dict store → {} …", out_zstd_dir.display());
        let sample_n = (n / 50).clamp(2_000, 20_000);
        let t0 = Instant::now();
        PassageStore::build_zstd_texts(out_zstd_dir, &texts, dict_bytes, sample_n, zstd_level)
            .map_err(|e| e.to_string())?;
        t0.elapsed().as_secs_f64() * 1000.0
    } else {
        let train_ms = fs::read_to_string(out_zstd_dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<mrl_index::passage::PassageManifest>(&s).ok())
            .and_then(|m| m.zstd_train_ms)
            .unwrap_or(0.0);
        eprintln!(
            "reusing zstd store at {} (train_ms={train_ms:.2})",
            out_zstd_dir.display()
        );
        train_ms
    };

    let raw = PassageStore::open(out_raw_dir).map_err(|e| e.to_string())?;
    let zstd = PassageStore::open(out_zstd_dir).map_err(|e| e.to_string())?;
    assert!(!raw.is_zstd());
    assert!(zstd.is_zstd());

    let raw_bin = dir_size_mb(&out_raw_dir.join("passages.bin"));
    let dict_b = zstd.zstd_dict_len().unwrap_or(0);
    let (parity_n, parity_ok) = parity_check(&raw, &zstd, n, 1000, 42);

    let raw_cell = cell_for(
        "uncompressed",
        &raw,
        &out_raw_dir.join("passages.bin"),
        &out_raw_dir.join("passages.idx"),
        0,
        0.0,
        raw_bin,
        n,
        io_workers,
        (parity_n, parity_n),
        7,
    );
    let z_cell = cell_for(
        "zstd_dict",
        &zstd,
        &out_zstd_dir.join("passages.bin"),
        &out_zstd_dir.join("passages.idx"),
        dict_b,
        zstd_train_ms,
        raw_bin,
        n,
        io_workers,
        (parity_n, parity_ok),
        13,
    );

    let ratio = z_cell.compression_ratio;
    let mut notes = Vec::new();
    let gate_ratio = ratio >= 2.5;
    let gate_lat = z_cell.fetch_128_p99_ms <= 2.0;
    let gate_parity = parity_ok == parity_n;
    if !gate_ratio {
        notes.push(format!("compression ratio {ratio:.3}× < 2.5×"));
    }
    if !gate_lat {
        notes.push(format!(
            "128-doc p99 {:.3} ms > 2.0 ms",
            z_cell.fetch_128_p99_ms
        ));
    }
    if !gate_parity {
        notes.push(format!("parity {parity_ok}/{parity_n}"));
    }
    if notes.is_empty() {
        notes.push("all gates passed".into());
    }

    Ok(PassageBenchReport {
        label: label.into(),
        n_passages: n,
        dict_bytes: dict_b,
        compression_ratio: ratio,
        raw_passages_mb: raw_bin,
        zstd_passages_mb: z_cell.passages_bin_mb,
        fsst_passages_mb: None,
        cells: vec![raw_cell, z_cell],
        gate_pass: gate_ratio && gate_lat && gate_parity,
        gate_notes: notes,
    })
}

/// Inputs for the FSST vs Zstd-dict vs uncompressed gate.
pub struct PassageFsstBenchArgs<'a> {
    pub label: &'a str,
    pub texts_jsonl: &'a Path,
    pub out_raw_dir: &'a Path,
    pub out_zstd_dir: &'a Path,
    pub out_fsst_dir: &'a Path,
    pub dict_bytes: usize,
    pub zstd_level: i32,
    pub fsst_sample_n: usize,
    pub io_workers: usize,
    pub n_limit: Option<usize>,
}

/// Build raw / zstd / fsst stores and compare fetch latency + parity gates.
pub fn run_passage_fsst_bench_ex(
    args: PassageFsstBenchArgs<'_>,
) -> Result<PassageBenchReport, String> {
    let PassageFsstBenchArgs {
        label,
        texts_jsonl,
        out_raw_dir,
        out_zstd_dir,
        out_fsst_dir,
        dict_bytes,
        zstd_level,
        fsst_sample_n,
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
    }

    let zstd_train_ms = if !out_zstd_dir.join("passages.bin").exists()
        || !out_zstd_dir.join("zstd.dict").exists()
    {
        eprintln!("building zstd-dict store → {} …", out_zstd_dir.display());
        let sample_n = (n / 50).clamp(2_000, 20_000);
        let t0 = Instant::now();
        PassageStore::build_zstd_texts(out_zstd_dir, &texts, dict_bytes, sample_n, zstd_level)
            .map_err(|e| e.to_string())?;
        t0.elapsed().as_secs_f64() * 1000.0
    } else {
        let train_ms = fs::read_to_string(out_zstd_dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<mrl_index::passage::PassageManifest>(&s).ok())
            .and_then(|m| m.zstd_train_ms)
            .unwrap_or(0.0);
        eprintln!(
            "reusing zstd store at {} (train_ms={train_ms:.2})",
            out_zstd_dir.display()
        );
        train_ms
    };

    let fsst_train_ms = if !out_fsst_dir.join("passages.bin").exists()
        || !out_fsst_dir.join(FSST_TABLE_FILE).exists()
    {
        eprintln!("building FSST store → {} …", out_fsst_dir.display());
        let (_store, train_ms) =
            PassageStore::build_fsst_texts(out_fsst_dir, &texts, fsst_sample_n)
                .map_err(|e| e.to_string())?;
        train_ms
    } else {
        let manifest = fs::read_to_string(out_fsst_dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<mrl_index::passage::PassageManifest>(&s).ok());
        let train_ms = manifest.and_then(|m| m.fsst_train_ms).unwrap_or(0.0);
        eprintln!(
            "reusing FSST store at {} (train_ms={train_ms:.2})",
            out_fsst_dir.display()
        );
        train_ms
    };

    let raw = PassageStore::open(out_raw_dir).map_err(|e| e.to_string())?;
    let zstd = PassageStore::open(out_zstd_dir).map_err(|e| e.to_string())?;
    let fsst = PassageStore::open(out_fsst_dir).map_err(|e| e.to_string())?;
    assert!(fsst.is_fsst());

    let raw_bin = dir_size_mb(&out_raw_dir.join("passages.bin"));
    let (z_pn, z_pok) = parity_check(&raw, &zstd, n, 1000, 42);
    let (f_pn, f_pok) = parity_check(&raw, &fsst, n, 1000, 43);

    let raw_cell = cell_for(
        "uncompressed",
        &raw,
        &out_raw_dir.join("passages.bin"),
        &out_raw_dir.join("passages.idx"),
        0,
        0.0,
        raw_bin,
        n,
        io_workers,
        (z_pn, z_pn),
        7,
    );
    let z_cell = cell_for(
        "zstd_dict",
        &zstd,
        &out_zstd_dir.join("passages.bin"),
        &out_zstd_dir.join("passages.idx"),
        zstd.zstd_dict_len().unwrap_or(0),
        zstd_train_ms,
        raw_bin,
        n,
        io_workers,
        (z_pn, z_pok),
        13,
    );
    let f_cell = cell_for(
        "fsst",
        &fsst,
        &out_fsst_dir.join("passages.bin"),
        &out_fsst_dir.join("passages.idx"),
        fsst.fsst_table_len().unwrap_or(0),
        fsst_train_ms,
        raw_bin,
        n,
        io_workers,
        (f_pn, f_pok),
        19,
    );

    let mut notes = Vec::new();
    let gate_parity = f_pok == f_pn;
    // Scale the absolute MB budget proportionally to the corpus size (195 MB @ 1M passages).
    let max_fsst_mb = 195.0 * (n as f64 / 1_000_000.0).max(0.01);
    let gate_ratio = f_cell.compression_ratio >= 1.8 && f_cell.passages_bin_mb <= max_fsst_mb;
    let gate_lat = f_cell.fetch_128_p99_ms <= 0.60;
    let gate_train = fsst_train_ms < 100.0;
    if !gate_parity {
        notes.push(format!("FSST parity {f_pok}/{f_pn}"));
    }
    if !gate_ratio {
        notes.push(format!(
            "FSST ratio {:.3}× / {:.1} MB (need ≥1.8× and ≤{:.1} MB)",
            f_cell.compression_ratio, f_cell.passages_bin_mb, max_fsst_mb
        ));
    }
    if !gate_lat {
        notes.push(format!(
            "FSST 128-doc p99 {:.3} ms > 0.60 ms",
            f_cell.fetch_128_p99_ms
        ));
    }
    if !gate_train {
        notes.push(format!("FSST train {fsst_train_ms:.2} ms ≥ 100 ms"));
    }
    if notes.is_empty() {
        notes.push("all FSST gates passed".into());
    }

    Ok(PassageBenchReport {
        label: label.into(),
        n_passages: n,
        dict_bytes: fsst.fsst_table_len().unwrap_or(0),
        compression_ratio: f_cell.compression_ratio,
        raw_passages_mb: raw_bin,
        zstd_passages_mb: z_cell.passages_bin_mb,
        fsst_passages_mb: Some(f_cell.passages_bin_mb),
        cells: vec![raw_cell, z_cell, f_cell],
        gate_pass: gate_parity && gate_ratio && gate_lat && gate_train,
        gate_notes: notes,
    })
}

pub fn default_dict_bytes() -> usize {
    DEFAULT_ZSTD_DICT_BYTES
}

pub fn default_fsst_sample_n() -> usize {
    DEFAULT_FSST_SAMPLE_N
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
