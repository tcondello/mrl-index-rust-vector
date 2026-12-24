//! USearchWiki end-to-end build + query bench harness (o-means / e-means APIs).

#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::f16;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::usearchwiki::{
    hf_download_file, reservoir_update, try_remove, write_hub_catalog, F16BinBatchIter,
    F16BinReader, GroundTruthIbin, ShardCatalog, NOMIC_DIMS, VEC_BYTES,
};
use mrl_index::block::{PaxBlock64, EMBED_DIMS_768, VECTORS_PER_BLOCK};
use mrl_index::config::{EngineConfig, Stage2IoMode, StrataDepth};
use mrl_index::eden::EdenFit;
use mrl_index::encoder::{EdenPrefixEncoder, Encoder};
use mrl_index::ivf::{
    assign_centroids_auto_batch, fit_emeans_assign, load_ivf_index, save_ivf_index,
    scan_ivf_blocks_with_clusters, IvfIndex, ASSIGN_BATCH, OMEANS_PROBE_CELLS,
};
use mrl_index::live_ivf::LiveIvfIndex;
use mrl_index::scan::{avx2_prefix_fastscan_available, QueryPlan};
use mrl_index::stage2::{
    encode_row, Stage2Bits, Stage2Fp16Store, Stage2Meta, Stage2QuantMode, Stage2Store,
    STAGE2_HEADER_BYTES,
};

pub const DEFAULT_SAMPLE: usize = 200_000;
pub const DEFAULT_QUERIES: usize = 1_000;
pub const REPO: &str = "unum-cloud/USearchWiki";
pub const DEFAULT_DATA_DIR: &str = "bench_data/usearchwiki";
pub const DEFAULT_INDEX_DIR: &str = "bench_indexes/usearchwiki_e2e_v2";
pub const DEFAULT_LEGACY_QUERIES: &str = "bench_indexes/usearchwiki_nomic_full";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmeansE2eBuildReport {
    pub n_vectors: u64,
    pub ivf_nlist: usize,
    pub cluster_dims: usize,
    pub sample_n: usize,
    pub pass1_wall_s: f64,
    pub pass2_wall_s: f64,
    pub pack_wall_s: f64,
    pub build_wall_s: f64,
    pub peak_rss_gb: f64,
    pub pax_gb: f64,
    pub ivf_centroids_mb: f64,
    pub stage2_gb: Option<f64>,
    pub stage2_skipped: bool,
    pub stage2_skip_reason: Option<String>,
    pub avg_active_per_block: f64,
    pub n_blocks: usize,
    pub n_queries_saved: usize,
    pub index_dir: String,
    pub uses_omeans: bool,
}

/// Stage-2 precision mode for USearchWiki e2e benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage2BenchMode {
    /// 4-bit full-dim (`stage2.bin`, `386 B/vec`).
    Full4Bit,
    /// 8-bit per-row affine (`stage2_int8.bin`, `772 B/vec`).
    Int8,
    /// Exact raw `f16` (`corpus.f16`, `1,536 B/vec`, `ParallelPread`).
    Fp16,
}

impl Stage2BenchMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full4Bit => "full4bit",
            Self::Int8 => "int8",
            Self::Fp16 => "fp16",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "full4bit" | "4bit" | "bit4" => Ok(Self::Full4Bit),
            "int8" | "8bit" | "bit8" => Ok(Self::Int8),
            "fp16" | "f16" => Ok(Self::Fp16),
            other => Err(format!(
                "unknown --stage2-mode '{other}' (expected full4bit, int8, or fp16)"
            )),
        }
    }

    pub fn stage2_filename(self) -> &'static str {
        match self {
            Self::Full4Bit => "stage2.bin",
            Self::Int8 => "stage2_int8.bin",
            Self::Fp16 => "corpus.f16",
        }
    }
}

/// Hardware & reproducibility header per `benchmarking/SKILL.md` §7.1.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReproMeta {
    pub git_sha: String,
    pub dataset: String,
    pub n_vectors: u64,
    pub dims: usize,
    pub n_queries: usize,
    pub self_hit_filtered: bool,
    pub recall_def: String,
    pub cpu_model: String,
    pub vcpus: usize,
    pub ram_gib: f64,
    pub simd_kernel: String,
    pub simd_flags: Vec<String>,
    pub query_threads: usize,
    pub parallel_mode: String,
    pub stage2_mode: String,
}

/// Report produced when re-encoding `stage2_int8.bin` from `corpus.f16`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage2EncodeReport {
    pub n_vectors: u64,
    pub dims: usize,
    pub bits: u8,
    pub bytes_per_vec: usize,
    pub stage2_mib: f64,
    pub encode_wall_s: f64,
    pub peak_rss_gib: f64,
    pub threads: usize,
    pub out_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmeansE2eBenchCell {
    pub label: String,
    pub stage2_mode: String,
    pub nprobe: usize,
    pub shortlist: usize,
    pub funnel: usize,
    pub stage2_io: Option<String>,
    pub cold: bool,
    #[serde(default)]
    pub load_ms: f64,
    #[serde(default)]
    pub disk_mib: f64,
    #[serde(default)]
    pub disk_b_vec: f64,
    #[serde(default)]
    pub stage2_disk_mib: f64,
    #[serde(default)]
    pub stage2_b_vec: f64,
    #[serde(default)]
    pub query_ram_mib: f64,
    #[serde(default)]
    pub ram_b_vec: f64,
    pub r_at_10: f64,
    pub r_at_100: f64,
    #[serde(default)]
    pub shortlist_cov_at_10: f64,
    #[serde(default)]
    pub shortlist_cov_at_100: f64,
    #[serde(default)]
    pub exact_f16_rerank_r_at_10: Option<f64>,
    #[serde(default)]
    pub mean_plan_ms: f64,
    pub mean_centroid_ms: f64,
    pub mean_scan_ms: f64,
    pub mean_stage2_ms: Option<f64>,
    pub mean_total_ms: f64,
    #[serde(default)]
    pub p50_total_ms: f64,
    #[serde(default)]
    pub p95_total_ms: f64,
    #[serde(default)]
    pub p99_total_ms: f64,
    #[serde(default)]
    pub qps: f64,
    #[serde(default)]
    pub reads_per_query: Option<f64>,
    #[serde(default)]
    pub kb_read_per_query: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmeansE2eBenchReport {
    pub meta: BenchReproMeta,
    pub n_vectors: u64,
    pub n_queries: usize,
    pub ivf_nlist: usize,
    pub cells: Vec<OmeansE2eBenchCell>,
    pub build: Option<OmeansE2eBuildReport>,
    #[serde(default)]
    pub stage2_encode: Option<Stage2EncodeReport>,
    #[serde(default)]
    pub ttfq: Option<OmeansTtfqReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmeansTtfqReport {
    pub trials: usize,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

#[derive(Debug, Clone)]
pub struct OmeansE2eBuildParams {
    pub data_dir: PathBuf,
    pub index_dir: PathBuf,
    pub legacy_queries_dir: Option<PathBuf>,
    pub sample_n: usize,
    pub n_queries: usize,
    pub seed: u64,
    pub batch: usize,
    pub max_shards: Option<usize>,
    pub max_vectors: Option<u64>,
    pub force_nlist: Option<usize>,
    pub enable_stage2: bool,
    pub skip_download: bool,
    pub resume_corpus: bool,
}

impl Default for OmeansE2eBuildParams {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from(DEFAULT_DATA_DIR),
            index_dir: PathBuf::from(DEFAULT_INDEX_DIR),
            legacy_queries_dir: Some(PathBuf::from(DEFAULT_LEGACY_QUERIES)),
            sample_n: DEFAULT_SAMPLE,
            n_queries: DEFAULT_QUERIES,
            seed: 42,
            batch: 4096,
            max_shards: None,
            max_vectors: None,
            force_nlist: None,
            enable_stage2: true,
            skip_download: false,
            resume_corpus: false,
        }
    }
}

pub fn rss_gb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok();
        if let Some(out) = out {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Ok(kb) = s.trim().parse::<f64>() {
                return kb / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(not(target_os = "macos"))]
    {
        let Ok(s) = fs::read_to_string("/proc/self/status") else {
            return 0.0;
        };
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|x| x.parse().ok())
                    .unwrap_or(0.0);
                return kb / (1024.0 * 1024.0);
            }
        }
        0.0
    }
}

fn detect_git_sha() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
            } else {
                None
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn detect_cpu_model() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = fs::read_to_string("/proc/cpuinfo") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("model name") {
                    if let Some((_, val)) = rest.split_once(':') {
                        let v = val.trim();
                        if !v.is_empty() {
                            return v.to_string();
                        }
                    }
                }
            }
        }
    }
    std::env::consts::ARCH.to_string()
}

fn detect_ram_gib() -> f64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Ok(bytes) = s.trim().parse::<f64>() {
                return bytes / (1024.0 * 1024.0 * 1024.0);
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = fs::read_to_string("/proc/meminfo") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb: f64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|x| x.parse().ok())
                        .unwrap_or(0.0);
                    return kb / (1024.0 * 1024.0);
                }
            }
        }
    }
    0.0
}

fn detect_simd_info() -> (String, Vec<String>) {
    let avx2 = avx2_prefix_fastscan_available();
    let kernel = if avx2 { "avx2" } else { "scalar" }.to_string();
    let mut flags = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            flags.push("avx2".into());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            flags.push("fma".into());
        }
        if std::arch::is_x86_feature_detected!("f16c") {
            flags.push("f16c".into());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            flags.push("avx512f".into());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        flags.push("neon".into());
    }
    (kernel, flags)
}

fn build_repro_meta(n_vectors: u64, n_queries: usize, mode: Stage2BenchMode) -> BenchReproMeta {
    let vcpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let query_threads = rayon::current_num_threads();
    let parallel_mode = if query_threads == 1 {
        "1T".to_string()
    } else {
        format!("{query_threads}T intra-query")
    };
    let (simd_kernel, simd_flags) = detect_simd_info();
    BenchReproMeta {
        git_sha: detect_git_sha(),
        dataset: "usearchwiki-61.55m".into(),
        n_vectors,
        dims: NOMIC_DIMS,
        n_queries,
        self_hit_filtered: true,
        recall_def: "k-recall@k (truth[:k], deduped, symmetric self_id filter)".into(),
        cpu_model: detect_cpu_model(),
        vcpus,
        ram_gib: detect_ram_gib(),
        simd_kernel,
        simd_flags,
        query_threads,
        parallel_mode,
        stage2_mode: mode.as_str().into(),
    }
}

/// Re-encode `stage2_int8.bin` (`Stage2Bits::Bit8`, `772 B/vec` @ 768-d) directly from an
/// existing `corpus.f16` in `index_dir` (zero re-download, zero Stage-1 rebuild).
pub fn encode_stage2_int8_from_corpus(index_dir: &Path) -> Result<Stage2EncodeReport, String> {
    use rayon::prelude::*;
    let corpus_path = index_dir.join("corpus.f16");
    if !corpus_path.is_file() {
        return Err(format!("missing {}", corpus_path.display()));
    }
    let sz = fs::metadata(&corpus_path).map_err(|e| e.to_string())?.len();
    if !sz.is_multiple_of(VEC_BYTES as u64) {
        return Err(format!(
            "corpus.f16 size {sz} is not a multiple of {VEC_BYTES}"
        ));
    }
    let n_vectors = sz / VEC_BYTES as u64;
    let out_path = index_dir.join("stage2_int8.bin");
    let bits = Stage2Bits::Bit8;
    let bpv = bits.bytes_per_vec(NOMIC_DIMS);
    let t0 = Instant::now();
    let mut peak_rss = rss_gb();

    let mut reader = File::open(&corpus_path).map_err(|e| e.to_string())?;
    let file = File::create(&out_path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);

    let mut header = [0u8; STAGE2_HEADER_BYTES];
    header[0..4].copy_from_slice(&mrl_index::stage2::STAGE2_MAGIC.to_le_bytes());
    header[4..8].copy_from_slice(&mrl_index::stage2::STAGE2_VERSION.to_le_bytes());
    header[8..16].copy_from_slice(&n_vectors.to_le_bytes());
    header[16..20].copy_from_slice(&(NOMIC_DIMS as u32).to_le_bytes());
    header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
    header[24..28].copy_from_slice(&(bpv as u32).to_le_bytes());
    header[28..32].copy_from_slice(&Stage2QuantMode::Full4Bit.as_u32().to_le_bytes());
    writer.write_all(&header).map_err(|e| e.to_string())?;

    const CHUNK_ROWS: usize = 8_192;
    let mut in_buf = vec![0u8; CHUNK_ROWS * VEC_BYTES];
    let mut out_buf = vec![0u8; CHUNK_ROWS * bpv];
    let mut done = 0u64;
    let progress_step = (n_vectors / 20).max(1);
    let mut next_log = progress_step;

    while done < n_vectors {
        let take = ((n_vectors - done) as usize).min(CHUNK_ROWS);
        let in_slice = &mut in_buf[..take * VEC_BYTES];
        reader.read_exact(in_slice).map_err(|e| e.to_string())?;
        let out_slice = &mut out_buf[..take * bpv];

        out_slice
            .par_chunks_mut(bpv)
            .enumerate()
            .for_each(|(row_idx, dst)| {
                let src = &in_slice[row_idx * VEC_BYTES..(row_idx + 1) * VEC_BYTES];
                let mut f32_row = [0.0f32; NOMIC_DIMS];
                for d in 0..NOMIC_DIMS {
                    let u = u16::from_le_bytes([src[d * 2], src[d * 2 + 1]]);
                    f32_row[d] = f16::from_bits(u).to_f32();
                }
                encode_row(&f32_row, Stage2QuantMode::Full4Bit, bits, NOMIC_DIMS, dst);
            });

        writer.write_all(out_slice).map_err(|e| e.to_string())?;
        done += take as u64;
        if done >= next_log || done == n_vectors {
            peak_rss = peak_rss.max(rss_gb());
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "  stage2_int8 encode {done}/{n_vectors} ({:.0}%)  {:.0} vecs/s  rss={peak_rss:.2} GiB",
                100.0 * done as f64 / n_vectors as f64,
                done as f64 / dt.max(1e-6),
            );
            next_log = done.saturating_add(progress_step);
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    let encode_wall_s = t0.elapsed().as_secs_f64();
    peak_rss = peak_rss.max(rss_gb());
    let stage2_mib = fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let report = Stage2EncodeReport {
        n_vectors,
        dims: NOMIC_DIMS,
        bits: bits.as_u8(),
        bytes_per_vec: bpv,
        stage2_mib,
        encode_wall_s,
        peak_rss_gib: peak_rss,
        threads: rayon::current_num_threads(),
        out_path: out_path.display().to_string(),
    };
    write_json_report(&index_dir.join("stage2_int8_encode_meta.json"), &report)?;
    Ok(report)
}

fn file_gb(path: &Path) -> f64 {
    fs::metadata(path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn file_mb(path: &Path) -> f64 {
    fs::metadata(path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn disk_free_gb(path: &Path) -> f64 {
    #[cfg(target_os = "macos")]
    let out = std::process::Command::new("df")
        .args(["-k", path.to_str().unwrap_or("/")])
        .output()
        .ok();
    #[cfg(not(target_os = "macos"))]
    let out = std::process::Command::new("df")
        .args(["-BK", "--output=avail", path.to_str().unwrap_or("/")])
        .output()
        .ok();
    let Some(out) = out else {
        return 0.0;
    };
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().nth(1).unwrap_or("");
    #[cfg(target_os = "macos")]
    let kb: f64 = line
        .split_whitespace()
        .nth(3)
        .and_then(|tok| tok.parse::<f64>().ok())
        .unwrap_or(0.0);
    #[cfg(not(target_os = "macos"))]
    let kb: f64 = line.trim().trim_end_matches('K').parse().unwrap_or(0.0);
    kb / (1024.0 * 1024.0)
}

fn choose_nlist(n: u64) -> usize {
    if n > 60_000_000 {
        16_384
    } else if n > 1_000_000 {
        8_192
    } else {
        512
    }
    .min(n.max(1) as usize)
    .max(16)
}

fn copy_legacy_queries(legacy: &Path, index_dir: &Path) -> Result<bool, String> {
    let q_src = if legacy.join("queries.f32").is_file() {
        legacy.join("queries.f32")
    } else if legacy.join("queries.bin").is_file() {
        legacy.join("queries.bin")
    } else {
        return Ok(false);
    };
    let gt_src = legacy.join("queries_gt.i32");
    let ids_src = legacy.join("query_ids.u64");
    if !gt_src.is_file() || !ids_src.is_file() {
        return Ok(false);
    }
    fs::copy(&q_src, index_dir.join("queries.f32")).map_err(|e| e.to_string())?;
    fs::copy(&gt_src, index_dir.join("queries_gt.i32")).map_err(|e| e.to_string())?;
    fs::copy(&ids_src, index_dir.join("query_ids.u64")).map_err(|e| e.to_string())?;
    eprintln!(
        "reused queries from {} ({} bytes)",
        legacy.display(),
        fs::metadata(&q_src).map(|m| m.len()).unwrap_or(0)
    );
    Ok(true)
}

fn load_centroids_f32(path: &Path, nlist: usize, dims: usize) -> Result<Vec<f32>, String> {
    let expect = nlist * dims * 4;
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() != expect {
        return Err(format!(
            "centroids size {} != expected {expect}",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn save_centroids_f32(path: &Path, centroids: &[f32]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    #[cfg(target_endian = "little")]
    {
        f.write_all(bytemuck::cast_slice(centroids))
            .map_err(|e| e.to_string())?;
    }
    #[cfg(not(target_endian = "little"))]
    for &x in centroids {
        f.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn materialize_queries(
    params: &OmeansE2eBuildParams,
    shards: &[crate::usearchwiki::ShardRef],
    shard_offsets: &[(String, u64, u64)],
    query_ids: &[u64],
    corpus_path: &Path,
) -> Result<(), String> {
    let queries_path = params.index_dir.join("queries.f32");
    let gt_path = params.index_dir.join("queries_gt.i32");
    eprintln!(
        "materializing {} query vectors + ground truth …",
        query_ids.len()
    );
    let mut query_vecs = vec![0.0f32; query_ids.len() * NOMIC_DIMS];
    let mut query_gt = vec![0i32; query_ids.len() * 100];
    {
        let mut corpus_f = File::open(corpus_path).map_err(|e| e.to_string())?;
        let mut rowbuf = vec![0u8; VEC_BYTES];
        for (qi, &gid) in query_ids.iter().enumerate() {
            corpus_f
                .seek(SeekFrom::Start(gid * VEC_BYTES as u64))
                .map_err(|e| e.to_string())?;
            corpus_f
                .read_exact(&mut rowbuf)
                .map_err(|e| e.to_string())?;
            for d in 0..NOMIC_DIMS {
                let bits = u16::from_le_bytes([rowbuf[d * 2], rowbuf[d * 2 + 1]]);
                query_vecs[qi * NOMIC_DIMS + d] = f16::from_bits(bits).to_f32();
            }
        }
    }
    let mut q_by_shard: Vec<Vec<(usize, u64)>> = vec![Vec::new(); shard_offsets.len()];
    for (qi, &gid) in query_ids.iter().enumerate() {
        for (si, &(_, start, n)) in shard_offsets.iter().enumerate() {
            if gid >= start && gid < start + n {
                q_by_shard[si].push((qi, gid - start));
                break;
            }
        }
    }
    for (si, locals) in q_by_shard.into_iter().enumerate() {
        if locals.is_empty() {
            continue;
        }
        let shard = &shards[si];
        let gt_local = if params.skip_download {
            params.data_dir.join(&shard.ground_truth_ibin)
        } else {
            hf_download_file(REPO, &shard.ground_truth_ibin, &params.data_dir)?
        };
        let gt = GroundTruthIbin::open(&gt_local).map_err(|e| e.to_string())?;
        for (qi, local) in locals {
            let row = gt.row(local as usize);
            let k = row.len().min(100);
            query_gt[qi * 100..qi * 100 + k].copy_from_slice(&row[..k]);
        }
        if !params.skip_download {
            try_remove(&gt_local);
        }
    }
    fs::write(&queries_path, bytemuck::cast_slice(&query_vecs)).map_err(|e| e.to_string())?;
    fs::write(&gt_path, bytemuck::cast_slice(&query_gt)).map_err(|e| e.to_string())?;
    fs::write(
        params.index_dir.join("query_ids.u64"),
        bytemuck::cast_slice(query_ids),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// Pass 1+2+pack: stream shards → corpus.f16, e-means fit, o-means assign, Pax + Stage-2.
pub fn run_omeans_e2e_build(params: &OmeansE2eBuildParams) -> Result<OmeansE2eBuildReport, String> {
    let t_total = Instant::now();
    let mut peak_rss = rss_gb();
    let mut pass1_wall_s = 0.0;
    let mut pass2_wall_s = 0.0;
    let mut pack_wall_s = 0.0;

    fs::create_dir_all(&params.index_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&params.data_dir).map_err(|e| e.to_string())?;

    let catalog_path = params.index_dir.join("shard_catalog.json");
    let catalog = if catalog_path.is_file() {
        ShardCatalog::load(&catalog_path).map_err(|e| e.to_string())?
    } else if params.skip_download {
        let cat =
            crate::usearchwiki::build_catalog_from_local(&params.data_dir, "nomic-embed-text-v1.5")
                .map_err(|e| e.to_string())?;
        cat.save(&catalog_path).map_err(|e| e.to_string())?;
        cat
    } else {
        eprintln!("writing Hub shard catalog …");
        write_hub_catalog(&catalog_path)?
    };

    let mut shards = catalog.shards.clone();
    if let Some(m) = params.max_shards {
        shards.truncate(m);
    }

    let corpus_path = params.index_dir.join("corpus.f16");
    let meta_path = params.index_dir.join("build_meta.json");
    let mut rng = ChaCha8Rng::seed_from_u64(params.seed);
    let sample_cap = params.sample_n;
    let mut sample: Vec<f32> = Vec::with_capacity(sample_cap * NOMIC_DIMS);
    let mut sample_rows = 0usize;
    let mut seen = 0u64;
    let mut query_ids: Vec<u64> = Vec::with_capacity(params.n_queries);
    let mut query_seen = 0u64;
    let mut n_vectors = 0u64;
    let mut shard_offsets: Vec<(String, u64, u64)> = Vec::new();

    let queries_ok = params.index_dir.join("queries.f32").is_file()
        && params.index_dir.join("queries_gt.i32").is_file()
        && params.index_dir.join("query_ids.u64").is_file();

    if params.resume_corpus && corpus_path.is_file() {
        let sz = fs::metadata(&corpus_path).map_err(|e| e.to_string())?.len();
        if sz % VEC_BYTES as u64 != 0 {
            return Err(format!("corpus.f16 size {sz} not multiple of {VEC_BYTES}"));
        }
        n_vectors = sz / VEC_BYTES as u64;
        eprintln!(
            "resume: corpus.f16 has {n_vectors} vectors ({:.2} GB)",
            sz as f64 / 1e9
        );
        if !queries_ok {
            let mut offset = 0u64;
            for shard in &shards {
                let n = shard
                    .body_bytes
                    .saturating_sub(crate::usearchwiki::F16BIN_HEADER as u64)
                    / VEC_BYTES as u64;
                shard_offsets.push((format!("{}/{}", shard.wiki, shard.stem), offset, n));
                offset += n;
            }
            if let Some(legacy) = params.legacy_queries_dir.as_ref() {
                if !copy_legacy_queries(legacy, &params.index_dir)? {
                    return Err(
                        "resume corpus without queries: need legacy queries dir or pre-saved queries"
                            .into(),
                    );
                }
            } else {
                return Err("resume corpus missing queries".into());
            }
        }
    } else if !corpus_path.is_file() {
        let mut reused_queries = false;
        if let Some(legacy) = params.legacy_queries_dir.as_ref() {
            reused_queries = copy_legacy_queries(legacy, &params.index_dir)?;
        }
        let mut corpus = BufWriter::with_capacity(
            1 << 22,
            File::create(&corpus_path).map_err(|e| e.to_string())?,
        );
        for (si, shard) in shards.iter().enumerate() {
            if let Some(max_v) = params.max_vectors {
                if n_vectors >= max_v {
                    break;
                }
            }
            eprintln!(
                "[{}/{}] fetch {} …",
                si + 1,
                shards.len(),
                shard.body_f16bin
            );
            let body_path = if params.skip_download {
                let p = params.data_dir.join(&shard.body_f16bin);
                if !p.is_file() {
                    return Err(format!("missing local {}", p.display()));
                }
                p
            } else {
                hf_download_file(REPO, &shard.body_f16bin, &params.data_dir)?
            };
            let reader = F16BinReader::open(&body_path).map_err(|e| e.to_string())?;
            let mut shard_n = reader.n as u64;
            if let Some(max_v) = params.max_vectors {
                shard_n = shard_n.min(max_v.saturating_sub(n_vectors));
            }
            let start = n_vectors;
            let mut iter = F16BinBatchIter::new(
                F16BinReader::open(&body_path).map_err(|e| e.to_string())?,
                params.batch,
            );
            let mut local_row = 0u64;
            let mut taken = 0u64;
            while taken < shard_n {
                let Some(batch) = iter.next_batch().map_err(|e| e.to_string())? else {
                    break;
                };
                let dims = NOMIC_DIMS;
                let mut n_rows = batch.len() / dims;
                if taken + n_rows as u64 > shard_n {
                    n_rows = (shard_n - taken) as usize;
                }
                reservoir_update(
                    &mut sample,
                    &mut sample_rows,
                    sample_cap,
                    dims,
                    &batch[..n_rows * dims],
                    n_rows,
                    &mut seen,
                    &mut rng,
                );
                let mut f16bytes = vec![0u8; n_rows * VEC_BYTES];
                for i in 0..n_rows * dims {
                    let bits = f16::from_f32(batch[i]).to_bits().to_le_bytes();
                    f16bytes[i * 2] = bits[0];
                    f16bytes[i * 2 + 1] = bits[1];
                }
                corpus.write_all(&f16bytes).map_err(|e| e.to_string())?;
                if !reused_queries {
                    for _ in 0..n_rows {
                        let global = start + local_row;
                        query_seen += 1;
                        if query_ids.len() < params.n_queries {
                            query_ids.push(global);
                        } else {
                            let j = rng.gen_range(0..query_seen);
                            if j < params.n_queries as u64 {
                                query_ids[j as usize] = global;
                            }
                        }
                        local_row += 1;
                    }
                }
                taken += n_rows as u64;
                peak_rss = peak_rss.max(rss_gb());
            }
            n_vectors += taken;
            shard_offsets.push((format!("{}/{}", shard.wiki, shard.stem), start, taken));
            eprintln!(
                "  appended {taken} (total {n_vectors}); sample={sample_rows}; rss={:.2} GB",
                rss_gb()
            );
            if !params.skip_download {
                try_remove(&body_path);
            }
        }
        corpus.flush().map_err(|e| e.to_string())?;
        drop(corpus);
        if !reused_queries {
            query_ids.sort_unstable();
            materialize_queries(params, &shards, &shard_offsets, &query_ids, &corpus_path)?;
        }
    } else {
        let sz = fs::metadata(&corpus_path).map_err(|e| e.to_string())?.len();
        n_vectors = sz / VEC_BYTES as u64;
        if !queries_ok {
            return Err(format!(
                "corpus present at {} but queries missing",
                corpus_path.display()
            ));
        }
    }

    if queries_ok || params.index_dir.join("queries.f32").is_file() {
        let idbytes =
            fs::read(params.index_dir.join("query_ids.u64")).map_err(|e| e.to_string())?;
        query_ids = idbytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
    }

    let nlist = params
        .force_nlist
        .unwrap_or_else(|| choose_nlist(n_vectors));
    let centroids_path = params.index_dir.join("centroids.f32");
    let eden_path = params.index_dir.join("eden_prefix.json");

    let eden = if eden_path.is_file() {
        EdenFit::load_json(&eden_path).map_err(|e| e.to_string())?
    } else {
        eprintln!("fitting Eden prefix on sample={sample_rows} …");
        let fit = EdenFit::fit_prefix(
            (0..sample_rows).map(|i| &sample[i * NOMIC_DIMS..(i + 1) * NOMIC_DIMS]),
            4,
            params.seed,
        );
        fit.save_json(&eden_path).map_err(|e| e.to_string())?;
        fit
    };

    let (centroids, centroids_mrl, omeans, pass1_fit_s) = if centroids_path.is_file()
        && fs::metadata(&centroids_path).map(|m| m.len()).unwrap_or(0)
            == (nlist * NOMIC_DIMS * 4) as u64
    {
        eprintln!("resume: loading centroids.f32 (nlist={nlist}) …");
        let cents = load_centroids_f32(&centroids_path, nlist, NOMIC_DIMS)?;
        let mut tmp = IvfIndex {
            nlist,
            cluster_dims: NOMIC_DIMS,
            centroids: cents.clone(),
            centroids_mrl: Vec::new(),
            cluster_ranges: Vec::new(),
            row_perm: Vec::new(),
            cluster_radius: Vec::new(),
            pass1_secs: 0.0,
            active_per_block: 0.0,
            omeans: None,
            next_id: 0,
        };
        tmp.ensure_mrl_prefix();
        tmp.ensure_omeans(params.seed ^ 0x0C0A_85E5);
        (cents, tmp.centroids_mrl, tmp.omeans, 0.0)
    } else {
        eprintln!("Pass1 e-means: sample={sample_rows} nlist={nlist} dims=768 …");
        let t1 = Instant::now();
        let fit = fit_emeans_assign(
            |i| &sample[i * NOMIC_DIMS..(i + 1) * NOMIC_DIMS],
            sample_rows,
            nlist,
            NOMIC_DIMS,
            3,
            params.seed ^ 0xC0FFEE,
        );
        pass1_wall_s = t1.elapsed().as_secs_f64();
        eprintln!(
            "Pass1 done in {:.1} s (internal {:.3} s)",
            pass1_wall_s, fit.pass1_secs
        );
        save_centroids_f32(&centroids_path, &fit.centroids)?;
        (fit.centroids, fit.centroids_mrl, fit.omeans, fit.pass1_secs)
    };
    let _ = pass1_fit_s;
    drop(sample);
    peak_rss = peak_rss.max(rss_gb());

    let assign_path = params.index_dir.join("assign.u16");
    let stage2_path = params.index_dir.join("stage2.bin");
    let stage2_expect =
        STAGE2_HEADER_BYTES as u64 + n_vectors * Stage2Bits::Bit4.bytes_per_vec(NOMIC_DIMS) as u64;
    let assign_ready = assign_path.is_file()
        && fs::metadata(&assign_path).map(|m| m.len()).unwrap_or(0) == n_vectors * 2;
    let stage2_ready = stage2_path.is_file()
        && fs::metadata(&stage2_path).map(|m| m.len()).unwrap_or(0) == stage2_expect;

    let stage2_need_gb = (n_vectors as f64 * 386.0) / (1024.0 * 1024.0 * 1024.0) * 1.10;
    let pax_need_gb = (n_vectors as f64 * 64.0) / (1024.0 * 1024.0 * 1024.0) * 1.10;
    let free = disk_free_gb(&params.index_dir);
    let mut stage2_skipped = false;
    let mut stage2_skip_reason = None;
    let do_stage2 = if params.enable_stage2 {
        if stage2_ready {
            true
        } else if free < stage2_need_gb + pax_need_gb + 4.0 {
            stage2_skipped = true;
            stage2_skip_reason = Some(format!(
                "free {free:.1} GB < need ~{:.1} GB",
                stage2_need_gb + pax_need_gb + 4.0
            ));
            eprintln!("Stage-2 SKIPPED: {}", stage2_skip_reason.as_ref().unwrap());
            false
        } else {
            true
        }
    } else {
        stage2_skipped = true;
        stage2_skip_reason = Some("disabled".into());
        false
    };

    let need_assign = !(assign_ready && (stage2_skipped || !do_stage2 || stage2_ready));
    if need_assign {
        eprintln!("Pass2 o-means assign: {n_vectors} vectors → {nlist} lists …");
        let t2 = Instant::now();
        let mut corpus_f = File::open(&corpus_path).map_err(|e| e.to_string())?;
        let mut out = BufWriter::new(File::create(&assign_path).map_err(|e| e.to_string())?);
        let mut stage2_file = if do_stage2 && !stage2_ready {
            let bits = Stage2Bits::Bit4;
            let meta = Stage2Meta::for_bits(n_vectors as usize, NOMIC_DIMS, bits);
            let mut file = File::create(&stage2_path).map_err(|e| e.to_string())?;
            let mut header = [0u8; STAGE2_HEADER_BYTES];
            header[0..4].copy_from_slice(&mrl_index::stage2::STAGE2_MAGIC.to_le_bytes());
            header[4..8].copy_from_slice(&mrl_index::stage2::STAGE2_VERSION.to_le_bytes());
            header[8..16].copy_from_slice(&n_vectors.to_le_bytes());
            header[16..20].copy_from_slice(&(NOMIC_DIMS as u32).to_le_bytes());
            header[20..24].copy_from_slice(&(bits.as_u8() as u32).to_le_bytes());
            header[24..28].copy_from_slice(&(meta.bytes_per_vec as u32).to_le_bytes());
            file.write_all(&header).map_err(|e| e.to_string())?;
            Some((BufWriter::new(file), bits))
        } else {
            None
        };

        let batch = params.batch;
        let mut f16buf = vec![0u8; batch * VEC_BYTES];
        let mut f32buf = vec![0.0f32; batch * NOMIC_DIMS];
        let mut code = vec![0u8; Stage2Bits::Bit4.bytes_per_vec(NOMIC_DIMS)];
        let mut left = n_vectors as usize;
        let mut row_done = 0usize;
        while left > 0 {
            let take = left.min(batch);
            corpus_f
                .read_exact(&mut f16buf[..take * VEC_BYTES])
                .map_err(|e| e.to_string())?;
            let f16_slice = &f16buf[..take * VEC_BYTES];
            f32buf[..take * NOMIC_DIMS]
                .par_chunks_mut(NOMIC_DIMS * 16)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let base = ci * NOMIC_DIMS * 16;
                    for (j, out_v) in dst.iter_mut().enumerate() {
                        let idx = base + j;
                        let bits = u16::from_le_bytes([f16_slice[idx * 2], f16_slice[idx * 2 + 1]]);
                        *out_v = f16::from_bits(bits).to_f32();
                    }
                });
            for chunk_start in (0..take).step_by(ASSIGN_BATCH) {
                let sub = (take - chunk_start).min(ASSIGN_BATCH);
                let off = chunk_start * NOMIC_DIMS;
                let assigns = assign_centroids_auto_batch(
                    &f32buf[off..off + sub * NOMIC_DIMS],
                    sub,
                    NOMIC_DIMS,
                    &centroids,
                    &centroids_mrl,
                    nlist,
                    omeans.as_ref(),
                    OMEANS_PROBE_CELLS,
                );
                for (r, &a) in assigns.iter().enumerate() {
                    out.write_all(&a.to_le_bytes()).map_err(|e| e.to_string())?;
                    if let Some((sf, bits)) = stage2_file.as_mut() {
                        let voff = (chunk_start + r) * NOMIC_DIMS;
                        encode_row(
                            &f32buf[voff..voff + NOMIC_DIMS],
                            Stage2QuantMode::Full4Bit,
                            *bits,
                            NOMIC_DIMS,
                            &mut code,
                        );
                        sf.write_all(&code).map_err(|e| e.to_string())?;
                    }
                }
            }
            row_done += take;
            left -= take;
            peak_rss = peak_rss.max(rss_gb());
            if row_done.is_multiple_of((batch * 200).max(batch)) || left == 0 {
                let elapsed = t2.elapsed().as_secs_f64().max(1e-9);
                eprintln!(
                    "  assign {row_done}/{n_vectors}  {:.0} vecs/s",
                    row_done as f64 / elapsed
                );
            }
        }
        out.flush().map_err(|e| e.to_string())?;
        if let Some((sf, _)) = stage2_file.as_mut() {
            sf.flush().map_err(|e| e.to_string())?;
        }
        pass2_wall_s = t2.elapsed().as_secs_f64();
        eprintln!(
            "Pass2 done in {:.1} min ({:.0} vecs/s)",
            pass2_wall_s / 60.0,
            n_vectors as f64 / pass2_wall_s.max(1e-9)
        );
    }
    peak_rss = peak_rss.max(rss_gb());

    if !params.index_dir.join("blocks.bin").is_file() {
        eprintln!("Pack: sequential corpus scan → PaxBlock64 …");
        let t_pack = Instant::now();
        let encoder = EdenPrefixEncoder::new(EMBED_DIMS_768, eden);
        let (blocks, mut ivf) = pack_ivf_sequential_from_corpus(
            &corpus_path,
            &assign_path,
            &centroids,
            &centroids_mrl,
            omeans.clone(),
            nlist,
            n_vectors as usize,
            &encoder,
            params.batch,
            pass1_wall_s,
        )?;
        pack_wall_s = t_pack.elapsed().as_secs_f64();
        save_ivf_index(&params.index_dir, &blocks, &ivf).map_err(|e| e.to_string())?;
        let n_blocks = blocks.len();
        let active = ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count();
        ivf.active_per_block = active as f64 / n_blocks.max(1) as f64;
        let _ = ivf;
        eprintln!("Pack done in {:.1} s", pack_wall_s);
        if std::env::var("MRL_DELETE_CORPUS_AFTER_PACK").is_ok() {
            try_remove(&corpus_path);
        }
    } else {
        eprintln!("resume: reusing blocks.bin (skip pack)");
    }

    let (blocks, ivf) = load_ivf_index(&params.index_dir).map_err(|e| e.to_string())?;
    let n_blocks = blocks.len();
    let active = ivf.row_perm.iter().filter(|&&r| r != u32::MAX).count();
    let avg_active = active as f64 / n_blocks.max(1) as f64;

    let report = OmeansE2eBuildReport {
        n_vectors,
        ivf_nlist: nlist,
        cluster_dims: NOMIC_DIMS,
        sample_n: sample_rows,
        pass1_wall_s,
        pass2_wall_s,
        pack_wall_s,
        build_wall_s: t_total.elapsed().as_secs_f64(),
        peak_rss_gb: peak_rss,
        pax_gb: file_gb(&params.index_dir.join("blocks.bin")),
        ivf_centroids_mb: file_mb(&params.index_dir.join("ivf.json")),
        stage2_gb: if stage2_skipped {
            None
        } else {
            Some(file_gb(&stage2_path))
        },
        stage2_skipped,
        stage2_skip_reason,
        avg_active_per_block: avg_active,
        n_blocks,
        n_queries_saved: query_ids.len(),
        index_dir: params.index_dir.display().to_string(),
        uses_omeans: ivf.uses_omeans(),
    };
    fs::write(
        &meta_path,
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    eprintln!(
        "build done: N={n_vectors} pass1={pass1_wall_s:.1}s pass2={pass2_wall_s:.1}s pack={pack_wall_s:.1}s peak_rss={:.2} GiB",
        peak_rss
    );
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn pack_ivf_sequential_from_corpus(
    corpus_path: &Path,
    assign_path: &Path,
    centroids: &[f32],
    centroids_mrl: &[f32],
    omeans: Option<mrl_index::ivf::OMeansCoarse>,
    nlist: usize,
    n_rows: usize,
    encoder: &dyn Encoder,
    batch: usize,
    pass1_secs: f64,
) -> Result<(Vec<PaxBlock64>, IvfIndex), String> {
    let d = NOMIC_DIMS;
    let assign_bytes = fs::read(assign_path).map_err(|e| e.to_string())?;
    if assign_bytes.len() != n_rows * 2 {
        return Err(format!(
            "assign size {} != {}",
            assign_bytes.len(),
            n_rows * 2
        ));
    }
    let assign: Vec<u16> = assign_bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();

    struct Pending {
        ids: Vec<u32>,
        f32s: Vec<f32>,
        max_r2: f32,
    }
    let mut pending: Vec<Option<Pending>> = (0..nlist).map(|_| None).collect();
    let mut cluster_blocks: Vec<Vec<PaxBlock64>> = vec![Vec::new(); nlist];
    let mut cluster_perms: Vec<Vec<[u32; VECTORS_PER_BLOCK]>> = vec![Vec::new(); nlist];
    let mut cluster_radius = vec![0.0f32; nlist];

    let flush_block = |c: usize,
                       p: &mut Pending,
                       enc: &dyn Encoder,
                       cluster_blocks: &mut [Vec<PaxBlock64>],
                       cluster_perms: &mut [Vec<[u32; VECTORS_PER_BLOCK]>],
                       cluster_radius: &mut [f32]| {
        let n = p.ids.len();
        if n == 0 {
            return;
        }
        static ZERO_SRC: [u32; VECTORS_PER_BLOCK] = [0u32; VECTORS_PER_BLOCK];
        let mut owned: Vec<&[f32]> = Vec::with_capacity(n);
        for i in 0..n {
            owned.push(&p.f32s[i * d..(i + 1) * d]);
        }
        let mut slot_rows = [u32::MAX; VECTORS_PER_BLOCK];
        slot_rows[..n].copy_from_slice(&p.ids);
        let mut block = enc.encode_block(&owned, &p.ids, &ZERO_SRC[..n]);
        block.header.coarse_cluster_id = c as u16;
        let radius = p.max_r2.sqrt();
        block.header.reserved_a[0..4].copy_from_slice(&radius.to_le_bytes());
        block.recompute_crc();
        cluster_blocks[c].push(block);
        cluster_perms[c].push(slot_rows);
        cluster_radius[c] = cluster_radius[c].max(radius);
        p.ids.clear();
        p.f32s.clear();
        p.max_r2 = 0.0;
    };

    let mut corpus = File::open(corpus_path).map_err(|e| e.to_string())?;
    let mut f16buf = vec![0u8; batch * VEC_BYTES];
    let mut f32row = vec![0.0f32; d];
    let mut done = 0usize;
    while done < n_rows {
        let take = (n_rows - done).min(batch);
        corpus
            .read_exact(&mut f16buf[..take * VEC_BYTES])
            .map_err(|e| e.to_string())?;
        for r in 0..take {
            let ri = (done + r) as u32;
            let c = assign[done + r] as usize;
            if c >= nlist {
                return Err(format!("assign[{}] = {c} >= nlist {nlist}", done + r));
            }
            let f16row = &f16buf[r * VEC_BYTES..(r + 1) * VEC_BYTES];
            for i in 0..d {
                let bits = u16::from_le_bytes([f16row[i * 2], f16row[i * 2 + 1]]);
                f32row[i] = f16::from_bits(bits).to_f32();
            }
            let cbase = c * d;
            let mut r2 = 0.0f32;
            for i in 0..d {
                let diff = f32row[i] - centroids[cbase + i];
                r2 += diff * diff;
            }
            if pending[c].is_none() {
                pending[c] = Some(Pending {
                    ids: Vec::with_capacity(VECTORS_PER_BLOCK),
                    f32s: Vec::with_capacity(VECTORS_PER_BLOCK * d),
                    max_r2: 0.0,
                });
            }
            let p = pending[c].as_mut().unwrap();
            p.ids.push(ri);
            p.f32s.extend_from_slice(&f32row);
            p.max_r2 = p.max_r2.max(r2);
            if p.ids.len() == VECTORS_PER_BLOCK {
                flush_block(
                    c,
                    p,
                    encoder,
                    &mut cluster_blocks,
                    &mut cluster_perms,
                    &mut cluster_radius,
                );
            }
        }
        done += take;
    }

    for c in 0..nlist {
        if let Some(p) = pending[c].as_mut() {
            if !p.ids.is_empty() {
                flush_block(
                    c,
                    p,
                    encoder,
                    &mut cluster_blocks,
                    &mut cluster_perms,
                    &mut cluster_radius,
                );
            }
        }
    }

    let mut blocks = Vec::new();
    let mut row_perm: Vec<u32> = Vec::new();
    let mut cluster_ranges = vec![(0u32, 0u32); nlist];
    for c in 0..nlist {
        let start = blocks.len() as u32;
        for (b, perm) in cluster_blocks[c].drain(..).zip(cluster_perms[c].drain(..)) {
            blocks.push(b);
            row_perm.extend_from_slice(&perm);
        }
        cluster_ranges[c] = (start, blocks.len() as u32);
    }

    let next_id = row_perm
        .iter()
        .copied()
        .filter(|&r| r != u32::MAX)
        .map(|r| r as u64 + 1)
        .max()
        .unwrap_or(0);
    Ok((
        blocks,
        IvfIndex {
            nlist,
            cluster_dims: d,
            centroids: centroids.to_vec(),
            centroids_mrl: centroids_mrl.to_vec(),
            cluster_ranges,
            row_perm,
            cluster_radius,
            pass1_secs,
            active_per_block: 0.0,
            omeans,
            next_id,
        },
    ))
}

/// Fraction of canonical top-`k` ground-truth neighbors present anywhere in `shortlist`
/// (before Stage-2 reranking).
fn shortlist_coverage_at_k(shortlist: &[usize], truth: &[i32], self_id: i32, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    let mut truths: Vec<i32> = Vec::with_capacity(k);
    for &id in truth {
        if id != self_id && id >= 0 && !truths.contains(&id) {
            truths.push(id);
            if truths.len() == k {
                break;
            }
        }
    }
    if truths.is_empty() {
        return 0.0;
    }
    let hits = truths
        .iter()
        .filter(|&&t| shortlist.iter().any(|&p| p as i32 == t))
        .count();
    hits as f64 / k.min(truths.len()) as f64
}

/// Exact f16 inner-product rerank of `shortlist` against `corpus.f16` (diagnostic only;
/// runs outside the timed query section).
fn exact_f16_rerank(corpus_f: &File, q: &[f32], shortlist: &[usize]) -> Vec<usize> {
    use rayon::prelude::*;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    let mut scored: Vec<(usize, f32)> = shortlist
        .par_iter()
        .map(|&id| {
            let mut rowbuf = [0u8; VEC_BYTES];
            #[cfg(unix)]
            let ok = corpus_f
                .read_exact_at(&mut rowbuf, id as u64 * VEC_BYTES as u64)
                .is_ok();
            #[cfg(not(unix))]
            let ok = false;
            if !ok {
                return (id, f32::NEG_INFINITY);
            }
            let mut dot = 0.0f32;
            for d in 0..NOMIC_DIMS {
                let bits = u16::from_le_bytes([rowbuf[d * 2], rowbuf[d * 2 + 1]]);
                dot += q[d] * f16::from_bits(bits).to_f32();
            }
            (id, dot)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().map(|(id, _)| id).collect()
}

/// Canonical `k-recall@k`: deduplicates and removes `self_id` (and negative sentinels)
/// from both `truth` and `pred` before slicing `[:k]`.
fn recall_at_k(pred: &[usize], truth: &[i32], self_id: i32, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    let mut truths: Vec<i32> = Vec::with_capacity(k);
    for &id in truth {
        if id != self_id && id >= 0 && !truths.contains(&id) {
            truths.push(id);
            if truths.len() == k {
                break;
            }
        }
    }
    if truths.is_empty() {
        return 0.0;
    }
    let mut preds: Vec<i32> = Vec::with_capacity(k);
    for &p in pred {
        let pid = p as i32;
        if pid != self_id && !preds.contains(&pid) {
            preds.push(pid);
            if preds.len() == k {
                break;
            }
        }
    }
    let hits = preds.iter().filter(|p| truths.contains(p)).count();
    hits as f64 / k.min(truths.len()) as f64
}

#[derive(Debug, Clone, Copy)]
pub struct BenchCellSpec {
    pub label: &'static str,
    pub nprobe: usize,
    pub shortlist: usize,
    pub funnel: usize,
    pub stage2_io: Option<Stage2IoMode>,
    pub cold: bool,
}

pub fn default_bench_cells() -> Vec<BenchCellSpec> {
    bench_cells_for_mode(Stage2BenchMode::Full4Bit)
}

/// Canonical `(nprobe, shortlist, IO mode)` cell grid for a given Stage-2 precision mode.
pub fn bench_cells_for_mode(mode: Stage2BenchMode) -> Vec<BenchCellSpec> {
    match mode {
        Stage2BenchMode::Full4Bit => vec![
            BenchCellSpec {
                label: "warm_np64_sl1024",
                nprobe: 64,
                shortlist: 1024,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::MmapPrefault),
                cold: false,
            },
            BenchCellSpec {
                label: "warm_np64_sl2048",
                nprobe: 64,
                shortlist: 2048,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::MmapPrefault),
                cold: false,
            },
            BenchCellSpec {
                label: "warm_np128_sl1024",
                nprobe: 128,
                shortlist: 1024,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::MmapPrefault),
                cold: false,
            },
            BenchCellSpec {
                label: "cold_pread_np64_sl1024",
                nprobe: 64,
                shortlist: 1024,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::ParallelPread),
                cold: true,
            },
            BenchCellSpec {
                label: "cold_pread_np64_sl2048",
                nprobe: 64,
                shortlist: 2048,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::ParallelPread),
                cold: true,
            },
            BenchCellSpec {
                label: "cold_pread_np128_sl1024",
                nprobe: 128,
                shortlist: 1024,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::ParallelPread),
                cold: true,
            },
        ],
        Stage2BenchMode::Int8 => {
            // Avoid prefaulting a 44.3 GiB mmap on hosts with < 56 GiB RAM (use OS-paged Mmap).
            let warm_io = if detect_ram_gib() >= 56.0 {
                Stage2IoMode::MmapPrefault
            } else {
                Stage2IoMode::Mmap
            };
            vec![
                BenchCellSpec {
                    label: "warm_np64_sl1024",
                    nprobe: 64,
                    shortlist: 1024,
                    funnel: 256,
                    stage2_io: Some(warm_io),
                    cold: false,
                },
                BenchCellSpec {
                    label: "warm_np64_sl2048",
                    nprobe: 64,
                    shortlist: 2048,
                    funnel: 256,
                    stage2_io: Some(warm_io),
                    cold: false,
                },
                BenchCellSpec {
                    label: "warm_np128_sl1024",
                    nprobe: 128,
                    shortlist: 1024,
                    funnel: 256,
                    stage2_io: Some(warm_io),
                    cold: false,
                },
                BenchCellSpec {
                    label: "cold_pread_np64_sl1024",
                    nprobe: 64,
                    shortlist: 1024,
                    funnel: 256,
                    stage2_io: Some(Stage2IoMode::ParallelPread),
                    cold: true,
                },
                BenchCellSpec {
                    label: "cold_pread_np64_sl2048",
                    nprobe: 64,
                    shortlist: 2048,
                    funnel: 256,
                    stage2_io: Some(Stage2IoMode::ParallelPread),
                    cold: true,
                },
                BenchCellSpec {
                    label: "cold_pread_np128_sl1024",
                    nprobe: 128,
                    shortlist: 1024,
                    funnel: 256,
                    stage2_io: Some(Stage2IoMode::ParallelPread),
                    cold: true,
                },
            ]
        }
        Stage2BenchMode::Fp16 => vec![
            BenchCellSpec {
                label: "cold_pread_np64_sl1024",
                nprobe: 64,
                shortlist: 1024,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::ParallelPread),
                cold: true,
            },
            BenchCellSpec {
                label: "cold_pread_np64_sl2048",
                nprobe: 64,
                shortlist: 2048,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::ParallelPread),
                cold: true,
            },
            BenchCellSpec {
                label: "cold_pread_np128_sl1024",
                nprobe: 128,
                shortlist: 1024,
                funnel: 256,
                stage2_io: Some(Stage2IoMode::ParallelPread),
                cold: true,
            },
        ],
    }
}

enum Stage2Backend {
    Quantized(Stage2Store),
    RawFp16(Stage2Fp16Store),
}

impl Stage2Backend {
    fn open(
        mode: Stage2BenchMode,
        path: &Path,
        io_mode: Stage2IoMode,
        auto_mmap_bytes: u64,
    ) -> Result<Self, String> {
        match mode {
            Stage2BenchMode::Full4Bit | Stage2BenchMode::Int8 => {
                let s = Stage2Store::open_with_mode(path, io_mode, auto_mmap_bytes)
                    .map_err(|e| e.to_string())?;
                Ok(Self::Quantized(s))
            }
            Stage2BenchMode::Fp16 => {
                let s = Stage2Fp16Store::open(path, NOMIC_DIMS).map_err(|e| e.to_string())?;
                Ok(Self::RawFp16(s))
            }
        }
    }

    fn drop_page_cache(&self) -> Result<(), String> {
        match self {
            Self::Quantized(s) => s.drop_page_cache().map_err(|e| e.to_string()),
            Self::RawFp16(s) => s.drop_page_cache().map_err(|e| e.to_string()),
        }
    }

    fn rerank_top_k(&self, q: &[f32], ids: &[usize], k: usize) -> Vec<(usize, f32)> {
        match self {
            Self::Quantized(s) => s.rerank_top_k(q, ids, k).expect("stage2 rerank"),
            Self::RawFp16(s) => s.rerank_top_k(q, ids, k).expect("stage2 fp16 rerank"),
        }
    }

    fn bytes_per_vec(&self) -> usize {
        match self {
            Self::Quantized(s) => s.bytes_per_vec(),
            Self::RawFp16(s) => s.bytes_per_vec(),
        }
    }

    fn is_parallel_pread(&self) -> bool {
        match self {
            Self::Quantized(s) => s.io_mode() == Stage2IoMode::ParallelPread,
            Self::RawFp16(_) => true,
        }
    }

    fn resolved_io_name(&self) -> String {
        match self {
            Self::Quantized(s) => format!("{:?}", s.io_mode()),
            Self::RawFp16(_) => "ParallelPread".to_string(),
        }
    }
}

/// Query bench on a built index (`queries.f32` + `queries_gt.i32`) using default `Full4Bit` Stage-2.
pub fn run_omeans_e2e_bench(
    index_dir: &Path,
    cells: &[BenchCellSpec],
) -> Result<OmeansE2eBenchReport, String> {
    run_omeans_e2e_bench_with_mode(index_dir, cells, Stage2BenchMode::Full4Bit)
}

/// Query bench on a built index with an explicit [`Stage2BenchMode`] (`Full4Bit`, `Int8`, or `Fp16`).
pub fn run_omeans_e2e_bench_with_mode(
    index_dir: &Path,
    cells: &[BenchCellSpec],
    mode: Stage2BenchMode,
) -> Result<OmeansE2eBenchReport, String> {
    let rss_before_load_mib = rss_gb() * 1024.0;
    let t_base_load = Instant::now();
    let (blocks, mut ivf) = load_ivf_index(index_dir).map_err(|e| e.to_string())?;
    ivf.ensure_mrl_prefix();
    let eden = EdenFit::load_json(index_dir.join("eden_prefix.json")).map_err(|e| e.to_string())?;
    let base_load_ms = t_base_load.elapsed().as_secs_f64() * 1000.0;

    let build = fs::read_to_string(index_dir.join("build_meta.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<OmeansE2eBuildReport>(&s).ok());
    let stage2_encode = fs::read_to_string(index_dir.join("stage2_int8_encode_meta.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Stage2EncodeReport>(&s).ok());
    let ttfq = fs::read_to_string(index_dir.join("ttfq_report.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<OmeansTtfqReport>(&s).ok());
    let n_vectors = build
        .as_ref()
        .map(|b| b.n_vectors)
        .unwrap_or((blocks.len() * VECTORS_PER_BLOCK) as u64);

    let qbytes = fs::read(index_dir.join("queries.f32")).map_err(|e| e.to_string())?;
    let gbytes = fs::read(index_dir.join("queries_gt.i32")).map_err(|e| e.to_string())?;
    let idbytes = fs::read(index_dir.join("query_ids.u64")).map_err(|e| e.to_string())?;
    let queries: &[f32] = bytemuck::cast_slice(&qbytes);
    let gts: &[i32] = bytemuck::cast_slice(&gbytes);
    let qids: &[u64] = bytemuck::cast_slice(&idbytes);
    let nq = qids.len();
    assert_eq!(queries.len(), nq * NOMIC_DIMS);
    assert_eq!(gts.len(), nq * 100);

    let stage2_path = index_dir.join(mode.stage2_filename());
    if !stage2_path.is_file() {
        return Err(format!("bench requires {}", stage2_path.display()));
    }
    let corpus_f16_file = if mode == Stage2BenchMode::Fp16 {
        None
    } else {
        File::open(index_dir.join("corpus.f16")).ok()
    };

    // Exact binary MiB disk accounting: blocks.bin + ivf.json + centroids.f32 + stage2_file
    let base_disk_bytes: u64 = ["blocks.bin", "ivf.json", "centroids.f32"]
        .iter()
        .map(|f| {
            fs::metadata(index_dir.join(f))
                .map(|m| m.len())
                .unwrap_or(0)
        })
        .sum();
    let stage2_disk_bytes = fs::metadata(&stage2_path).map(|m| m.len()).unwrap_or(0);
    let total_disk_bytes = base_disk_bytes + stage2_disk_bytes;
    let disk_mib = total_disk_bytes as f64 / (1024.0 * 1024.0);
    let disk_b_vec = total_disk_bytes as f64 / n_vectors.max(1) as f64;
    let stage2_disk_mib = stage2_disk_bytes as f64 / (1024.0 * 1024.0);
    let stage2_b_vec = stage2_disk_bytes as f64 / n_vectors.max(1) as f64;

    let stage2_bits_cfg = match mode {
        Stage2BenchMode::Full4Bit => 4,
        Stage2BenchMode::Int8 => 8,
        Stage2BenchMode::Fp16 => 4,
    };

    let mut out_cells = Vec::new();
    for spec in cells {
        let cfg = EngineConfig {
            embed_dims: NOMIC_DIMS,
            shortlist_cand: spec.shortlist,
            strata_depth: StrataDepth::Full64b,
            temporal_filter_enable: false,
            stage2_rerank: true,
            stage2_top_k: spec.funnel,
            stage2_bits: stage2_bits_cfg,
            ivf_nlist: Some(ivf.nlist),
            ivf_nprobe: Some(spec.nprobe),
            stage2_io_mode: spec.stage2_io.unwrap_or(Stage2IoMode::Auto),
            ..EngineConfig::default()
        };
        cfg.validate().map_err(|e| e.to_string())?;

        if spec.cold {
            Stage2Store::drop_page_cache_path(&stage2_path).map_err(|e| e.to_string())?;
        }
        let t_s2_load = Instant::now();
        let stage2 = Stage2Backend::open(
            mode,
            &stage2_path,
            spec.stage2_io.unwrap_or(Stage2IoMode::Auto),
            cfg.stage2_auto_mmap_bytes,
        )?;
        let load_ms = base_load_ms + t_s2_load.elapsed().as_secs_f64() * 1000.0;
        if spec.cold {
            stage2.drop_page_cache()?;
        } else {
            // SKILL.md §2.2: run at least 50 unmeasured warmup queries before timers.
            for i in 0..nq.min(50) {
                let q = &queries[i * NOMIC_DIMS..(i + 1) * NOMIC_DIMS];
                let plan = QueryPlan::from_query_eden(q, NOMIC_DIMS, &eden);
                let clusters = ivf.select_clusters(q, spec.nprobe);
                let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
                let ids = ivf.remap_hits(&hits);
                let _ = stage2.rerank_top_k(q, &ids, spec.funnel);
            }
        }
        let query_ram_mib = (rss_gb() * 1024.0 - rss_before_load_mib).max(0.0);
        let ram_b_vec = (query_ram_mib * 1024.0 * 1024.0) / n_vectors.max(1) as f64;

        let mut plan_ms = 0.0;
        let mut cent_ms = 0.0;
        let mut scan_ms = 0.0;
        let mut s2_ms = 0.0;
        let mut totals: Vec<f64> = Vec::with_capacity(nq);
        let mut r10 = 0.0;
        let mut r100 = 0.0;
        let mut sl_cov10 = 0.0;
        let mut sl_cov100 = 0.0;
        let mut exact_f16_r10 = 0.0;
        let mut total_s2_reads = 0usize;
        let is_pread = stage2.is_parallel_pread();
        let bpv = stage2.bytes_per_vec();

        for i in 0..nq {
            let q = &queries[i * NOMIC_DIMS..(i + 1) * NOMIC_DIMS];
            let self_id = qids[i] as i32;
            let truth = &gts[i * 100..(i + 1) * 100];
            let t_total = Instant::now();
            let (clusters, c_ms) = ivf.select_clusters_timed(q, spec.nprobe);
            cent_ms += c_ms;
            let t_plan = Instant::now();
            let plan = QueryPlan::from_query_eden(q, NOMIC_DIMS, &eden);
            plan_ms += t_plan.elapsed().as_secs_f64() * 1000.0;
            let t_scan = Instant::now();
            let hits = scan_ivf_blocks_with_clusters(&blocks, &plan, &cfg, &ivf, &clusters);
            scan_ms += t_scan.elapsed().as_secs_f64() * 1000.0;
            let mut ids = ivf.remap_hits(&hits);
            ids.truncate(spec.shortlist);
            let t2 = Instant::now();
            let reranked = stage2.rerank_top_k(q, &ids, spec.funnel);
            s2_ms += t2.elapsed().as_secs_f64() * 1000.0;
            let final_ids: Vec<usize> = reranked.into_iter().map(|(id, _)| id).collect();
            totals.push(t_total.elapsed().as_secs_f64() * 1000.0);

            if is_pread {
                total_s2_reads += ids.len();
            }
            let q_r10 = recall_at_k(&final_ids, truth, self_id, 10);
            r10 += q_r10;
            r100 += recall_at_k(&final_ids, truth, self_id, 100);
            sl_cov10 += shortlist_coverage_at_k(&ids, truth, self_id, 10);
            sl_cov100 += shortlist_coverage_at_k(&ids, truth, self_id, 100);
            if mode == Stage2BenchMode::Fp16 {
                exact_f16_r10 += q_r10;
            } else if let Some(ref cf) = corpus_f16_file {
                let exact_ids = exact_f16_rerank(cf, q, &ids);
                exact_f16_r10 += recall_at_k(&exact_ids, truth, self_id, 10);
            }
        }
        let nqf = nq as f64;
        let mean_total_ms = totals.iter().sum::<f64>() / nqf;
        totals.sort_by(|a, b| a.total_cmp(b));
        let p50_total_ms = totals[nq / 2];
        let p95_idx = ((nq as f64) * 0.95).floor() as usize;
        let p95_total_ms = totals[p95_idx.min(nq.saturating_sub(1))];
        let p99_idx = ((nq as f64) * 0.99).floor() as usize;
        let p99_total_ms = totals[p99_idx.min(nq.saturating_sub(1))];
        let qps = if mean_total_ms > 0.0 {
            1000.0 / mean_total_ms
        } else {
            0.0
        };
        let shortlist_cov_at_10 = sl_cov10 / nqf;
        let shortlist_cov_at_100 = sl_cov100 / nqf;
        let exact_f16_rerank_r_at_10 = if mode == Stage2BenchMode::Fp16 || corpus_f16_file.is_some()
        {
            Some(exact_f16_r10 / nqf)
        } else {
            None
        };
        let (reads_per_query, kb_read_per_query) = if is_pread {
            let rpq = total_s2_reads as f64 / nqf;
            (Some(rpq), Some(rpq * bpv as f64 / 1024.0))
        } else {
            (None, None)
        };
        out_cells.push(OmeansE2eBenchCell {
            label: spec.label.to_string(),
            stage2_mode: mode.as_str().to_string(),
            nprobe: spec.nprobe,
            shortlist: spec.shortlist,
            funnel: spec.funnel,
            stage2_io: Some(stage2.resolved_io_name()),
            cold: spec.cold,
            load_ms,
            disk_mib,
            disk_b_vec,
            stage2_disk_mib,
            stage2_b_vec,
            query_ram_mib,
            ram_b_vec,
            r_at_10: r10 / nqf,
            r_at_100: r100 / nqf,
            shortlist_cov_at_10,
            shortlist_cov_at_100,
            exact_f16_rerank_r_at_10,
            mean_plan_ms: plan_ms / nqf,
            mean_centroid_ms: cent_ms / nqf,
            mean_scan_ms: scan_ms / nqf,
            mean_stage2_ms: Some(s2_ms / nqf),
            mean_total_ms,
            p50_total_ms,
            p95_total_ms,
            p99_total_ms,
            qps,
            reads_per_query,
            kb_read_per_query,
        });
        eprintln!(
            "[{}] {}  R@10={:.4} R@100={:.4} sl_cov@10={:.4} sl_cov@100={:.4} f16_R@10={}  total={:.2}ms (p50={:.2} p95={:.2} p99={:.2} qps={:.1})  ram={:.0}MiB load={:.0}ms",
            mode.as_str(),
            spec.label,
            r10 / nqf,
            r100 / nqf,
            shortlist_cov_at_10,
            shortlist_cov_at_100,
            exact_f16_rerank_r_at_10
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into()),
            mean_total_ms,
            p50_total_ms,
            p95_total_ms,
            p99_total_ms,
            qps,
            query_ram_mib,
            load_ms,
        );
        drop(stage2);
    }

    let meta = build_repro_meta(n_vectors, nq, mode);
    Ok(OmeansE2eBenchReport {
        meta,
        n_vectors,
        n_queries: nq,
        ivf_nlist: ivf.nlist,
        cells: out_cells,
        build,
        stage2_encode,
        ttfq,
    })
}

/// Single-record TTFQ via [`LiveIvfIndex`] (insert + query, excludes embed time).
pub fn run_omeans_e2e_ttfq(
    index_dir: &Path,
    trials: usize,
    nprobe: usize,
    shortlist: usize,
) -> Result<OmeansTtfqReport, String> {
    let eden = EdenFit::load_json(index_dir.join("eden_prefix.json")).map_err(|e| e.to_string())?;
    let qbytes = fs::read(index_dir.join("queries.f32")).map_err(|e| e.to_string())?;
    let queries: &[f32] = bytemuck::cast_slice(&qbytes);
    let n_q_file = qbytes.len() / (NOMIC_DIMS * 4);
    if n_q_file == 0 {
        return Err("no queries in index".into());
    }

    let (_blocks, ivf_probe) = load_ivf_index(index_dir).map_err(|e| e.to_string())?;
    // Ensure mandatory rotation.f32 exists (legacy USearchWiki indexes may not have written one).
    if !index_dir.join("rotation.f32").is_file() {
        let rot = mrl_index::rotation::OrthogonalRotation::fit_svd_from_sample(
            queries, n_q_file, NOMIC_DIMS,
        )
        .map_err(|e| format!("fit fallback rotation.f32 for TTFQ: {e}"))?;
        rot.save_dir(index_dir).map_err(|e| e.to_string())?;
    }
    let stage2_path = index_dir.join("stage2.bin");
    let (has_s2, s2_bits, s2_dims) = if stage2_path.is_file() {
        let s2 = Stage2Store::open_with_mode(&stage2_path, Stage2IoMode::ParallelPread, 0)
            .map_err(|e| e.to_string())?;
        (true, s2.meta().bits.as_u8(), Some(s2.stage2_dims()))
    } else {
        (false, 8, None)
    };
    let cfg = EngineConfig {
        embed_dims: NOMIC_DIMS,
        shortlist_cand: shortlist.max(256),
        stage2_rerank: has_s2,
        stage2_bits: s2_bits,
        stage2_dims: s2_dims,
        stage2_top_k: 256,
        ivf_nlist: Some(ivf_probe.nlist),
        ivf_nprobe: Some(nprobe),
        temporal_filter_enable: false,
        ..EngineConfig::default()
    };
    cfg.validate().map_err(|e| e.to_string())?;

    let mut live = LiveIvfIndex::open(index_dir, cfg.clone(), eden).map_err(|e| e.to_string())?;
    let mut times = Vec::with_capacity(trials);
    for t in 0..trials {
        let qi = t % n_q_file;
        let emb = &queries[qi * NOMIC_DIMS..(qi + 1) * NOMIC_DIMS];
        let t0 = Instant::now();
        let id = live.insert_vector(emb, 0, 0).map_err(|e| e.to_string())?;
        let _res = live
            .query_vector(emb, nprobe, shortlist)
            .map_err(|e| e.to_string())?;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        let _ = live.tombstone(id).map_err(|e| e.to_string())?;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = times[trials / 2];
    let p99_idx = ((trials as f64) * 0.99).floor() as usize;
    let p99 = times[p99_idx.min(trials - 1)];
    eprintln!("TTFQ p50={p50:.3} ms p99={p99:.3} ms ({trials} trials)");
    Ok(OmeansTtfqReport {
        trials,
        p50_ms: p50,
        p99_ms: p99,
    })
}

pub fn write_json_report(path: &Path, report: impl Serialize) -> Result<(), String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    fs::write(
        path,
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_at_k_uses_truth_top_k_and_filters_self_id_symmetrically() {
        // Self-hit id=42 appears at rank 0 of both truth and pred, followed by 10 true neighbors
        // (1..=10) and 10 lower-ranked neighbors (11..=20).
        let mut truth: Vec<i32> = vec![42];
        truth.extend(1..=20);

        // Perfect prediction including self_id at rank 0 must score 1.0 (not 0.9).
        let mut pred_perfect: Vec<usize> = vec![42];
        pred_perfect.extend(1..=10);
        assert!((recall_at_k(&pred_perfect, &truth, 42, 10) - 1.0).abs() < 1e-12);

        // Predictions from truth[10..20] must NOT count toward R@10.
        let pred_outside_top10: Vec<usize> = (11..=20).collect();
        assert!((recall_at_k(&pred_outside_top10, &truth, 42, 10) - 0.0).abs() < 1e-12);

        // Duplicate predictions must not inflate recall.
        let pred_dups: Vec<usize> = vec![1, 1, 1, 2, 2, 99, 99, 99, 99, 99];
        assert!((recall_at_k(&pred_dups, &truth, 42, 10) - 0.2).abs() < 1e-12);
    }
}
