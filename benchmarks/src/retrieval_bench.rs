//! Clean MS MARCO / EmbeddingGemma-2 retrieval benchmark.
//!
//! Uses **separate query embeddings** + **precomputed exact neighbors** + **qrels**.
//! This is not corpus self-retrieval and does not recompute brute-force GT at runtime.
//!
//! Corpus embeddings are **mmapped** so full-scale suites (~27 GiB at 8.8M × 768)
//! fit on ~16 GiB hosts; only PaxBlocks (~4 KB / 64 vecs) stay resident in RAM.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use memmap2::{Advice, Mmap, MmapOptions};
use serde::{Deserialize, Serialize};

use mrl_index::block::{source, PaxBlock64};
use mrl_index::config::{EngineConfig, PrefixCodec, StrataDepth};
use crate::corpus::CorpusError;
use mrl_index::eden::EdenFit;
use mrl_index::encoder::{encode_f32_corpus_par, EdenPrefixEncoder, QuantizeEncoder};
use mrl_index::ivf::{
    encode_ivf_packed, load_ivf_index, save_ivf_index, scan_ivf_blocks_with_clusters, IvfIndex,
};
use mrl_index::pipeline::{scored_hits_to_row_ids, QueryPipeline};
use mrl_index::scan::ScoredHit;
use mrl_index::stage2::{Stage2Bits, Stage2Store};

#[derive(Debug, Clone, Deserialize)]
pub struct RetrievalManifest {
    pub dataset: String,
    pub model: String,
    pub dims: usize,
    pub n: usize,
    pub mrl: bool,
    pub embeddings_file: String,
    #[serde(default)]
    pub n_queries: Option<usize>,
    #[serde(default)]
    pub n_qrels: Option<usize>,
    #[serde(default)]
    pub k_max: Option<usize>,
    #[serde(default)]
    pub query_embeddings_file: Option<String>,
    #[serde(default)]
    pub queries_file: Option<String>,
    #[serde(default)]
    pub neighbors_file: Option<String>,
    #[serde(default)]
    pub qrels_file: Option<String>,
    #[serde(default)]
    pub scale: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct NeighborRow {
    query_index: usize,
    neighbor_row_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct QrelRow {
    query_index: usize,
    row_id: usize,
    score: i32,
}

/// Corpus float matrix backed by an immutable mmap (little-endian f32, row-major).
pub struct MmapF32Matrix {
    mmap: Mmap,
    rows: usize,
    dims: usize,
}

impl MmapF32Matrix {
    pub fn open(path: &Path, rows: usize, dims: usize) -> Result<Self, CorpusError> {
        let expected = rows
            .checked_mul(dims)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CorpusError::CorruptSize {
                expected: 0,
                got: 0,
            })?;
        let file = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() != expected {
            return Err(CorpusError::CorruptSize {
                expected,
                got: mmap.len(),
            });
        }
        // bytemuck cast needs align(4); mmap offset is page-aligned so OK.
        if !(mmap.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            return Err(CorpusError::CorruptSize {
                expected,
                got: mmap.len(),
            });
        }
        Ok(Self { mmap, rows, dims })
    }

    pub fn advise_sequential(&self) {
        let _ = self.mmap.advise(Advice::Sequential);
    }

    pub fn advise_random(&self) {
        let _ = self.mmap.advise(Advice::Random);
    }

    pub fn as_slice(&self) -> &[f32] {
        bytemuck::cast_slice(&self.mmap)
    }

    pub fn row(&self, i: usize) -> &[f32] {
        debug_assert!(i < self.rows);
        let d = self.dims;
        &self.as_slice()[i * d..(i + 1) * d]
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn dims(&self) -> usize {
        self.dims
    }
}

pub struct RetrievalBenchData {
    pub dir: PathBuf,
    pub manifest: RetrievalManifest,
    pub corpus_embeddings: MmapF32Matrix,
    pub query_embeddings: Vec<f32>,
    pub neighbors: Vec<Vec<usize>>,
    pub qrels: HashMap<usize, HashSet<usize>>,
}

impl RetrievalBenchData {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, CorpusError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest_path = dir.join("manifest.json");
        if !manifest_path.exists() {
            return Err(CorpusError::MissingManifest(manifest_path));
        }
        let manifest: RetrievalManifest =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
        if !manifest.mrl {
            return Err(CorpusError::NotMrl);
        }
        let n_queries = match manifest.n_queries {
            Some(n) if n > 0 => n,
            _ => {
                return Err(CorpusError::MissingManifest(
                    dir.join("manifest.json (n_queries)"),
                ))
            }
        };

        let q_emb_name = manifest
            .query_embeddings_file
            .as_deref()
            .ok_or_else(|| CorpusError::MissingManifest(dir.join("query_embeddings.bin")))?;
        let neighbors_name = manifest
            .neighbors_file
            .as_deref()
            .ok_or_else(|| CorpusError::MissingManifest(dir.join("neighbors.jsonl")))?;
        let qrels_name = manifest.qrels_file.as_deref().unwrap_or("qrels.jsonl");

        eprintln!(
            "mmap corpus embeddings {} (n={} dims={}) …",
            manifest.embeddings_file, manifest.n, manifest.dims
        );
        let corpus_embeddings = MmapF32Matrix::open(
            &dir.join(&manifest.embeddings_file),
            manifest.n,
            manifest.dims,
        )?;
        let query_embeddings = read_f32_matrix(&dir.join(q_emb_name), n_queries, manifest.dims)?;

        let mut neighbors = vec![Vec::new(); n_queries];
        let nf = File::open(dir.join(neighbors_name))?;
        for line in BufReader::new(nf).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let row: NeighborRow = serde_json::from_str(&line)?;
            if row.query_index >= n_queries {
                continue;
            }
            neighbors[row.query_index] = row.neighbor_row_ids;
        }

        let mut qrels: HashMap<usize, HashSet<usize>> = HashMap::new();
        let qf = dir.join(qrels_name);
        if qf.exists() {
            let file = File::open(qf)?;
            for line in BufReader::new(file).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let row: QrelRow = serde_json::from_str(&line)?;
                if row.score > 0 {
                    qrels.entry(row.query_index).or_default().insert(row.row_id);
                }
            }
        }

        Ok(Self {
            dir,
            manifest,
            corpus_embeddings,
            query_embeddings,
            neighbors,
            qrels,
        })
    }

    pub fn dims(&self) -> usize {
        self.manifest.dims
    }

    pub fn n_corpus(&self) -> usize {
        self.manifest.n
    }

    pub fn n_queries(&self) -> usize {
        self.manifest.n_queries.unwrap_or(0)
    }

    pub fn corpus_vector(&self, i: usize) -> &[f32] {
        self.corpus_embeddings.row(i)
    }

    pub fn query_vector(&self, i: usize) -> &[f32] {
        let d = self.dims();
        &self.query_embeddings[i * d..(i + 1) * d]
    }
}

fn read_f32_matrix(path: &Path, rows: usize, dims: usize) -> Result<Vec<f32>, CorpusError> {
    let expected = rows * dims * 4;
    let actual_len = std::fs::metadata(path)?.len() as usize;
    if actual_len != expected {
        return Err(CorpusError::CorruptSize {
            expected,
            got: actual_len,
        });
    }
    let mut out = vec![0.0f32; rows * dims];
    #[cfg(target_endian = "little")]
    {
        File::open(path)?.read_exact(bytemuck::cast_slice_mut(&mut out))?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = vec![0u8; expected];
        File::open(path)?.read_exact(&mut buf)?;
        for (i, chunk) in buf.as_chunks::<4>().0.iter().enumerate() {
            out[i] = f32::from_le_bytes(*chunk);
        }
    }
    Ok(out)
}

fn encode_corpus_mmap(
    emb: &MmapF32Matrix,
    prefix_codec: PrefixCodec,
    eden_seed: u64,
) -> (Vec<PaxBlock64>, Option<EdenFit>) {
    let (blocks, fit, _) = encode_corpus_mmap_ivf(emb, prefix_codec, eden_seed, None, None);
    (blocks, fit)
}

fn encode_corpus_mmap_ivf(
    emb: &MmapF32Matrix,
    prefix_codec: PrefixCodec,
    eden_seed: u64,
    ivf_nlist: Option<usize>,
    ivf_cluster_dims: Option<usize>,
) -> (Vec<PaxBlock64>, Option<EdenFit>, Option<IvfIndex>) {
    let cluster_dims = ivf_cluster_dims.unwrap_or(emb.dims());
    match prefix_codec {
        PrefixCodec::EdenProd => {
            let fit = EdenFit::fit_prefix((0..emb.rows()).map(|i| emb.row(i)), 4, eden_seed);
            let enc = EdenPrefixEncoder::new(emb.dims(), fit.clone());
            if let Some(nlist) = ivf_nlist {
                let (blocks, ivf) = encode_ivf_packed(
                    &enc,
                    |i| emb.row(i),
                    emb.rows(),
                    nlist,
                    cluster_dims,
                    eden_seed,
                    source::DOC,
                );
                (blocks, Some(fit), Some(ivf))
            } else {
                let blocks = encode_f32_corpus_par(&enc, emb.as_slice(), emb.rows(), source::DOC);
                (blocks, Some(fit), None)
            }
        }
        PrefixCodec::MinMax4 => {
            let enc = QuantizeEncoder::new(emb.dims());
            if let Some(nlist) = ivf_nlist {
                let (blocks, ivf) = encode_ivf_packed(
                    &enc,
                    |i| emb.row(i),
                    emb.rows(),
                    nlist,
                    cluster_dims,
                    eden_seed,
                    source::DOC,
                );
                (blocks, None, Some(ivf))
            } else {
                (
                    encode_f32_corpus_par(&enc, emb.as_slice(), emb.rows(), source::DOC),
                    None,
                    None,
                )
            }
        }
    }
}

fn hit_ids(hits: &[ScoredHit]) -> Vec<usize> {
    scored_hits_to_row_ids(hits)
}

fn recall_at_k(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let got = pred.iter().take(k).filter(|id| truth.contains(id)).count();
    got as f64 / truth.len().min(k) as f64
}

fn ndcg_at_k(truth: &HashSet<usize>, pred: &[usize], k: usize) -> f64 {
    if truth.is_empty() {
        return 1.0;
    }
    let mut dcg = 0.0;
    for (i, id) in pred.iter().take(k).enumerate() {
        if truth.contains(id) {
            dcg += 1.0 / ((i as f64) + 2.0).log2();
        }
    }
    let ideal_n = truth.len().min(k);
    let mut idcg = 0.0;
    for i in 0..ideal_n {
        idcg += 1.0 / ((i as f64) + 2.0).log2();
    }
    if idcg == 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrievalBenchReport {
    pub label: String,
    pub corpus: String,
    pub model: String,
    pub scale: Option<String>,
    pub mrl: bool,
    pub n_vectors: usize,
    pub n_queries: usize,
    pub dims: usize,
    pub shortlist: usize,
    pub strata: String,
    pub corpus_mmap: bool,
    #[serde(default)]
    pub stratum4_weight: f32,
    #[serde(default)]
    pub cs_tolerance: f32,
    pub shortlist_coverage_at_10: f64,
    pub reranked_recall_at_10: f64,
    pub reranked_recall_at_100: f64,
    pub qrels_recall_at_10: f64,
    pub qrels_ndcg_at_10: f64,
    pub mean_scan_ms: f64,
    pub mvecs_per_sec: f64,
    pub encode_ms: f64,
    /// Stage timer: QueryPlan build (ms/q mean). Maps to `query_embed_ms` when
    /// the bench feeds precomputed embeddings (plan-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plan_ms: Option<f64>,
    /// Stage timer: exact-IP shortlist rerank (ms/q mean).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_exact_rerank_ms: Option<f64>,
    /// CS prune keep-rates (fraction of active vectors surviving each stage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_prefix: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_s1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_s4bud: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pushed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reranked_recall_at_256: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivf_nlist: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivf_nprobe: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks_probed_frac: Option<f64>,
    /// Mean IVF centroid-scoring time (ms/q); separate from bitplane `mean_scan_ms`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_centroid_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ivf_cluster_dims: Option<usize>,
    /// Mean Stage-2 quantized refine time (ms/q).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_stage2_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage2_top_k: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage2_bits: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage2_bytes_per_vec: Option<usize>,
    /// Outer end-to-end wall-clock query latency (plan + centroid + scan + remap + stage2), ms/q.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_total_ms: Option<f64>,
    /// Mean vectors in probed IVF clusters per query (cluster-balance proxy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_vecs_scanned: Option<f64>,
    /// Mean active vectors per packed PaxBlock64 after IVF encode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_per_block: Option<f64>,
    /// Pass-1 e-means wall time (seconds); 0 when loading a cached index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass1_secs: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct RetrievalBenchParams {
    pub shortlist: usize,
    pub strata: StrataDepth,
    pub stratum4_weight: f32,
    pub cs_tolerance: f32,
    /// When true, accumulate CS prune counters (forces serial scan).
    pub collect_scan_stats: bool,
    pub ivf_nlist: Option<usize>,
    pub ivf_nprobe: Option<usize>,
    /// IVF k-means / scoring dimensionality (`None` → full embed dims when IVF on).
    pub ivf_cluster_dims: Option<usize>,
    /// Opt-in Stage-2 refine after shortlist.
    pub stage2_rerank: bool,
    pub stage2_top_k: usize,
    pub stage2_bits: u8,
    pub stage2_dims: Option<usize>,
    pub stage2_io_mode: mrl_index::config::Stage2IoMode,
    /// When `stage2_rerank` is true, whether to run an additional exact fp32 rerank after Stage-2
    /// (default `false` so Stage-2 recall is reported directly without overwriting it).
    pub exact_rerank_after_stage2: bool,
}

impl Default for RetrievalBenchParams {
    fn default() -> Self {
        Self {
            shortlist: 256,
            // Full64b = historical production path (S4 on); was mislabeled l1_rabitq.
            strata: StrataDepth::Full64b,
            stratum4_weight: mrl_index::rotate::DEFAULT_STRATUM4_WEIGHT,
            cs_tolerance: 1.0,
            collect_scan_stats: false,
            ivf_nlist: None,
            ivf_nprobe: None,
            ivf_cluster_dims: None,
            stage2_rerank: false,
            stage2_top_k: 128,
            stage2_bits: 8,
            stage2_dims: None,
            stage2_io_mode: mrl_index::config::Stage2IoMode::ParallelPread,
            exact_rerank_after_stage2: false,
        }
    }
}

fn strata_name(s: StrataDepth) -> String {
    match s {
        #[cfg(feature = "ablation")]
        StrataDepth::L0Only => "l0_only".into(),
        StrataDepth::L1Rabitq => "l1_rabitq".into(),
        StrataDepth::Full64b => "full_64b".into(),
    }
}

pub fn run_retrieval_bench(
    label: &str,
    data_dir: &Path,
    n_queries: Option<usize>,
    shortlist: usize,
    strata: StrataDepth,
) -> Result<RetrievalBenchReport, CorpusError> {
    run_retrieval_bench_params(
        label,
        data_dir,
        n_queries,
        RetrievalBenchParams {
            shortlist,
            strata,
            ..RetrievalBenchParams::default()
        },
    )
}

pub fn run_retrieval_bench_params(
    label: &str,
    data_dir: &Path,
    n_queries: Option<usize>,
    params: RetrievalBenchParams,
) -> Result<RetrievalBenchReport, CorpusError> {
    run_retrieval_bench_params_ex(label, data_dir, n_queries, params, None, None)
}

/// Like [`run_retrieval_bench_params`], with optional IVF / Stage-2 cache paths.
///
/// When `ivf_index_dir` is set and contains a valid `blocks.bin` + `ivf.json`
/// matching the requested `ivf_nlist` / `ivf_cluster_dims`, the index is loaded
/// instead of rebuilt. Otherwise the index is built and persisted there.
///
/// When `params.stage2_rerank` is set, `stage2_path` (or `ivf_index_dir/stage2.bin`)
/// is opened or built from the corpus embeddings.
pub fn run_retrieval_bench_params_ex(
    label: &str,
    data_dir: &Path,
    n_queries: Option<usize>,
    params: RetrievalBenchParams,
    ivf_index_dir: Option<&Path>,
    stage2_path: Option<&Path>,
) -> Result<RetrievalBenchReport, CorpusError> {
    let data = RetrievalBenchData::load(data_dir)?;
    let dims = data.dims();
    let n = data.n_corpus();
    let q_total = data.n_queries();
    let n_queries = n_queries.unwrap_or(q_total).min(q_total);

    let prefix_codec = EngineConfig::default().prefix_codec;
    let eden_seed = EngineConfig::default().eden_seed;
    let cluster_dims = params.ivf_cluster_dims.unwrap_or(dims);

    let rebuild_and_save = |dir: &Path, nlist: usize| {
        data.corpus_embeddings.advise_sequential();
        let t_enc = Instant::now();
        eprintln!(
            "encode PaxBlocks n={n} dims={dims} prefix={prefix_codec:?} ivf_nlist={nlist:?} cluster_dims={cluster_dims} → {} …",
            dir.display()
        );
        let (blocks, eden_fit, ivf) = encode_corpus_mmap_ivf(
            &data.corpus_embeddings,
            prefix_codec,
            eden_seed,
            Some(nlist),
            Some(cluster_dims),
        );
        let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref ivf_idx) = ivf {
            if let Err(e) = save_ivf_index(dir, &blocks, ivf_idx) {
                eprintln!("warn: failed to save IVF index to {}: {e}", dir.display());
            } else {
                eprintln!("saved IVF index to {}", dir.display());
            }
        }
        if let Some(ref fit) = eden_fit {
            if let Ok(s) = serde_json::to_string(fit) {
                let _ = std::fs::write(dir.join("eden_prefix.json"), s);
            }
        }
        data.corpus_embeddings.advise_random();
        (blocks, eden_fit, ivf, encode_ms)
    };

    let (blocks, eden_fit, ivf, encode_ms) = if let (Some(dir), Some(nlist)) =
        (ivf_index_dir, params.ivf_nlist)
    {
        match load_ivf_index(dir) {
            Ok((blocks, ivf)) if ivf.nlist == nlist && ivf.cluster_dims == cluster_dims => {
                eprintln!(
                    "loaded IVF index from {} ({} blocks, nlist={}, dims={})",
                    dir.display(),
                    blocks.len(),
                    ivf.nlist,
                    ivf.cluster_dims
                );
                let fit = match prefix_codec {
                    PrefixCodec::EdenProd => {
                        let eden_path = if dir.join("eden_prefix.json").exists() {
                            dir.join("eden_prefix.json")
                        } else {
                            dir.join("eden_fit.json")
                        };
                        match std::fs::read_to_string(&eden_path)
                            .ok()
                            .and_then(|s| serde_json::from_str::<EdenFit>(&s).ok())
                        {
                            Some(fit) => Some(fit),
                            None => {
                                eprintln!("re-fitting EdenProd (no eden_prefix.json cache) …");
                                Some(EdenFit::fit_prefix(
                                    (0..data.corpus_embeddings.rows())
                                        .map(|i| data.corpus_embeddings.row(i)),
                                    4,
                                    eden_seed,
                                ))
                            }
                        }
                    }
                    PrefixCodec::MinMax4 => None,
                };
                (blocks, fit, Some(ivf), 0.0)
            }
            Ok((_, ivf)) => {
                eprintln!(
                    "IVF cache mismatch at {} (have nlist={} dims={}, want nlist={nlist} dims={cluster_dims}); rebuilding …",
                    dir.display(),
                    ivf.nlist,
                    ivf.cluster_dims
                );
                rebuild_and_save(dir, nlist)
            }
            Err(e) => {
                eprintln!(
                    "IVF cache load failed ({}): {e}; rebuilding …",
                    dir.display()
                );
                rebuild_and_save(dir, nlist)
            }
        }
    } else {
        data.corpus_embeddings.advise_sequential();
        let t_enc = Instant::now();
        eprintln!(
            "encode PaxBlocks n={n} dims={dims} prefix={prefix_codec:?} ivf_nlist={:?} cluster_dims={cluster_dims} …",
            params.ivf_nlist
        );
        let (blocks, eden_fit, ivf) = encode_corpus_mmap_ivf(
            &data.corpus_embeddings,
            prefix_codec,
            eden_seed,
            params.ivf_nlist,
            Some(cluster_dims),
        );
        let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "encode done: {} blocks in {:.1} s",
            blocks.len(),
            encode_ms / 1000.0
        );
        data.corpus_embeddings.advise_random();
        (blocks, eden_fit, ivf, encode_ms)
    };

    let stage2 = if params.stage2_rerank {
        let bits = Stage2Bits::from_u8(params.stage2_bits).ok_or_else(|| {
            CorpusError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("stage2_bits must be 2, 4, or 8, got {}", params.stage2_bits),
            ))
        })?;
        let target_s2_dims = params.stage2_dims.unwrap_or(dims).clamp(64.min(dims), dims);
        let path_buf = stage2_path
            .map(Path::to_path_buf)
            .or_else(|| ivf_index_dir.map(|d| d.join("stage2.bin")))
            .ok_or_else(|| {
                CorpusError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "stage2_rerank requires --stage2-path or --ivf-index-dir",
                ))
            })?;
        let store = match Stage2Store::open_with_mode(
            &path_buf,
            params.stage2_io_mode,
            2 * 1024 * 1024 * 1024,
        ) {
            Ok(s)
                if s.meta().n == n
                    && s.meta().dims == target_s2_dims
                    && s.meta().bits == bits =>
            {
                eprintln!(
                    "loaded Stage-2 from {} (n={}, dims={}, bits={:?}, {} B/vec, io={:?})",
                    path_buf.display(),
                    s.meta().n,
                    s.meta().dims,
                    s.meta().bits,
                    s.bytes_per_vec(),
                    s.io_mode()
                );
                s
            }
            Ok(_) | Err(_) => {
                eprintln!(
                    "building Stage-2 ({bits:?}, {target_s2_dims}-d) → {} …",
                    path_buf.display()
                );
                data.corpus_embeddings.advise_sequential();
                let t0 = Instant::now();
                let s = Stage2Store::build_from_f32_with_dims(
                    &path_buf,
                    |i| data.corpus_embeddings.row(i),
                    n,
                    dims,
                    Some(target_s2_dims),
                    mrl_index::stage2::Stage2QuantMode::Full4Bit,
                    bits,
                )
                .map_err(CorpusError::Io)?;
                eprintln!(
                    "Stage-2 built in {:.1}s ({} B/vec)",
                    t0.elapsed().as_secs_f64(),
                    s.bytes_per_vec()
                );
                data.corpus_embeddings.advise_random();
                Stage2Store::open_with_mode(
                    &path_buf,
                    params.stage2_io_mode,
                    2 * 1024 * 1024 * 1024,
                )
                .map_err(CorpusError::Io)?
            }
        };
        Some(store)
    } else {
        None
    };

    Ok(eval_retrieval_on_blocks(EvalRetrievalArgs {
        label,
        data: &data,
        blocks: &blocks,
        n_queries,
        params,
        encode_ms,
        prefix_codec,
        eden_fit: eden_fit.as_ref(),
        ivf: ivf.as_ref(),
        stage2: stage2.as_ref(),
    }))
}

/// Inputs for [`run_retrieval_sweep`] / [`run_retrieval_sweep_ex`].
pub struct RetrievalSweepArgs<'a> {
    pub data_dir: &'a Path,
    pub n_queries: Option<usize>,
    pub strata: StrataDepth,
    pub shortlists: &'a [usize],
    pub w_s4_values: &'a [f32],
    pub cs_values: &'a [f32],
    pub label_prefix: &'a str,
    pub out_dir: Option<&'a Path>,
    pub collect_scan_stats: bool,
}

/// Encode PaxBlocks once, then evaluate many `(w_s4, cs_tolerance, shortlist)` cells.
/// Encoded bits are invariant to positive fold scaling, so this is a pure query-side sweep.
///
/// When `out_dir` is set, each cell JSON is written immediately (crash-safe).
/// When `collect_scan_stats` is true, prune keep-rates are recorded (parallel-safe).
pub fn run_retrieval_sweep(
    args: RetrievalSweepArgs<'_>,
) -> Result<Vec<RetrievalBenchReport>, CorpusError> {
    run_retrieval_sweep_ex(RetrievalSweepArgs {
        collect_scan_stats: true,
        ..args
    })
}

/// Extended sweep with explicit keep-rate collection control.
pub fn run_retrieval_sweep_ex(
    args: RetrievalSweepArgs<'_>,
) -> Result<Vec<RetrievalBenchReport>, CorpusError> {
    let RetrievalSweepArgs {
        data_dir,
        n_queries,
        strata,
        shortlists,
        w_s4_values,
        cs_values,
        label_prefix,
        out_dir,
        collect_scan_stats,
    } = args;
    let data = RetrievalBenchData::load(data_dir)?;
    let dims = data.dims();
    let n = data.n_corpus();
    let q_total = data.n_queries();
    let n_queries = n_queries.unwrap_or(q_total).min(q_total);

    data.corpus_embeddings.advise_sequential();
    let t_enc = Instant::now();
    let prefix_codec = EngineConfig::default().prefix_codec;
    let eden_seed = EngineConfig::default().eden_seed;
    eprintln!(
        "encode PaxBlocks once n={n} dims={dims} prefix={prefix_codec:?} (sweep reuses blocks) …"
    );
    let (blocks, eden_fit) = encode_corpus_mmap(&data.corpus_embeddings, prefix_codec, eden_seed);
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "encode done: {} blocks in {:.1} s — {} cells",
        blocks.len(),
        encode_ms / 1000.0,
        shortlists.len() * w_s4_values.len() * cs_values.len()
    );
    data.corpus_embeddings.advise_random();

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir)?;
    }

    let mut reports = Vec::new();
    let mut cell_i = 0usize;
    for &sl in shortlists {
        for &w in w_s4_values {
            for &cs in cs_values {
                let label = format!("{label_prefix}-sl{sl}-w{w:.4}-cs{cs:.2}");
                eprintln!("=== sweep cell {label} ===");
                let params = RetrievalBenchParams {
                    shortlist: sl,
                    strata,
                    stratum4_weight: w,
                    cs_tolerance: cs,
                    collect_scan_stats,
                    ivf_nlist: None,
                    ivf_nprobe: None,
                    ivf_cluster_dims: None,
                    stage2_rerank: false,
                    stage2_top_k: 128,
                    stage2_bits: 4,
                    stage2_io_mode: mrl_index::config::Stage2IoMode::Auto,
                    ..RetrievalBenchParams::default()
                };
                let report = eval_retrieval_on_blocks(EvalRetrievalArgs {
                    label: &label,
                    data: &data,
                    blocks: &blocks,
                    n_queries,
                    params,
                    encode_ms,
                    prefix_codec,
                    eden_fit: eden_fit.as_ref(),
                    ivf: None,
                    stage2: None,
                });
                report.print_summary();
                if let Some(dir) = out_dir {
                    let path = dir.join(format!("cell_{cell_i:03}_{label}.json"));
                    let _ = std::fs::write(&path, report.to_json_pretty());
                    eprintln!("wrote {}", path.display());
                }
                reports.push(report);
                cell_i += 1;
            }
        }
    }
    Ok(reports)
}

struct EvalRetrievalArgs<'a> {
    label: &'a str,
    data: &'a RetrievalBenchData,
    blocks: &'a [PaxBlock64],
    n_queries: usize,
    params: RetrievalBenchParams,
    encode_ms: f64,
    prefix_codec: PrefixCodec,
    eden_fit: Option<&'a EdenFit>,
    ivf: Option<&'a IvfIndex>,
    stage2: Option<&'a Stage2Store>,
}

fn eval_retrieval_on_blocks(args: EvalRetrievalArgs<'_>) -> RetrievalBenchReport {
    let EvalRetrievalArgs {
        label,
        data,
        blocks,
        n_queries,
        params,
        encode_ms,
        prefix_codec,
        eden_fit,
        ivf,
        stage2,
    } = args;
    let dims = data.dims();
    let n = data.n_corpus();

    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: params.shortlist,
        strata_depth: params.strata,
        allow_l0_ablation: {
            #[cfg(feature = "ablation")]
            {
                matches!(params.strata, StrataDepth::L0Only)
            }
            #[cfg(not(feature = "ablation"))]
            {
                false
            }
        },
        stratum4_weight: params.stratum4_weight,
        cs_tolerance: params.cs_tolerance,
        temporal_filter_enable: false,
        prefix_codec,
        ivf_nlist: params.ivf_nlist,
        ivf_nprobe: params.ivf_nprobe,
        stage2_rerank: params.stage2_rerank && stage2.is_some(),
        stage2_top_k: params.stage2_top_k,
        stage2_bits: params.stage2_bits,
        stage2_dims: params.stage2_dims,
        stage2_io_mode: params.stage2_io_mode,
        ..EngineConfig::default()
    };

    let mut coverage10 = 0.0;
    let mut rerank10 = 0.0;
    let mut rerank100 = 0.0;
    let mut rerank256 = 0.0;
    let mut qrels_r10 = 0.0;
    let mut qrels_ndcg = 0.0;
    let mut qrels_n = 0usize;
    let mut scan_ms_sum = 0.0;
    let mut plan_ms_sum = 0.0;
    let mut total_ms_sum = 0.0;
    let mut exact_rerank_ms_sum = 0.0;
    let mut centroid_ms_sum = 0.0;
    let mut stage2_ms_sum = 0.0;
    let mut blocks_probed_sum = 0.0;
    let mut vecs_scanned_sum = 0.0;
    let mut scan_stats = mrl_index::scan::ScanStats::default();
    let cluster_vec_counts = ivf.map(|i| i.cluster_vec_counts());
    let pipe = match eden_fit {
        Some(fit) if prefix_codec == PrefixCodec::EdenProd => QueryPipeline::with_eden(&cfg, fit),
        _ => QueryPipeline::new(&cfg),
    };

    let progress_every = (n_queries / 20).max(1);
    for qi in 0..n_queries {
        let q = data.query_vector(qi);
        let truth10: HashSet<usize> = data.neighbors[qi].iter().take(10).copied().collect();
        let truth100: HashSet<usize> = data.neighbors[qi].iter().take(100).copied().collect();
        let truth256: HashSet<usize> = data.neighbors[qi].iter().take(256).copied().collect();

        let t_total = Instant::now();
        let t_plan = Instant::now();
        let plan = pipe.build_plan(q);
        let plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;
        plan_ms_sum += plan_ms;

        let hits = if let (Some(ivf_idx), Some(nprobe)) = (ivf, params.ivf_nprobe) {
            let (clusters, centroid_ms) = ivf_idx.select_clusters_timed(q, nprobe);
            centroid_ms_sum += centroid_ms;
            let probed: usize = clusters
                .iter()
                .map(|&c| {
                    let (lo, hi) = ivf_idx.cluster_ranges[c];
                    hi.saturating_sub(lo) as usize
                })
                .sum();
            blocks_probed_sum += probed as f64;
            if let Some(ref counts) = cluster_vec_counts {
                let v: u64 = clusters.iter().map(|&c| counts[c] as u64).sum();
                vecs_scanned_sum += v as f64;
            }
            let t_scan = Instant::now();
            let h = scan_ivf_blocks_with_clusters(blocks, &plan, &cfg, ivf_idx, &clusters);
            scan_ms_sum += t_scan.elapsed().as_secs_f64() * 1000.0;
            h
        } else if params.collect_scan_stats {
            blocks_probed_sum += blocks.len() as f64;
            let t_scan = Instant::now();
            let h = mrl_index::scan::scan_blocks_stats(
                blocks,
                &plan,
                &cfg,
                None,
                None,
                Some(&mut scan_stats),
            );
            scan_ms_sum += t_scan.elapsed().as_secs_f64() * 1000.0;
            h
        } else {
            blocks_probed_sum += blocks.len() as f64;
            let t_scan = Instant::now();
            let h = mrl_index::scan::scan_blocks(blocks, &plan, &cfg, None, None);
            scan_ms_sum += t_scan.elapsed().as_secs_f64() * 1000.0;
            h
        };
        let mut ids = if let Some(ivf_idx) = ivf {
            ivf_idx.remap_hits(&hits)
        } else {
            hit_ids(&hits)
        };

        let covered = truth10.iter().filter(|i| ids.contains(i)).count() as f64 / 10.0;
        coverage10 += covered;

        if let Some(s2) = stage2 {
            let t_s2 = Instant::now();
            let top = s2
                .rerank_top_k(q, &ids, params.stage2_top_k)
                .expect("stage2 rerank");
            stage2_ms_sum += t_s2.elapsed().as_secs_f64() * 1000.0;
            ids = top.into_iter().map(|(i, _)| i).collect();
        }
        total_ms_sum += t_total.elapsed().as_secs_f64() * 1000.0;

        let rerank_ids: Vec<usize> = if stage2.is_none() || params.exact_rerank_after_stage2 {
            let t_rr = Instant::now();
            let reranked = QueryPipeline::rerank_exact_rows(q, &ids, |i| data.corpus_vector(i));
            exact_rerank_ms_sum += t_rr.elapsed().as_secs_f64() * 1000.0;
            reranked.into_iter().map(|(i, _)| i).collect()
        } else {
            ids
        };

        rerank10 += recall_at_k(&truth10, &rerank_ids, 10);
        rerank100 += recall_at_k(&truth100, &rerank_ids, 100);
        rerank256 += recall_at_k(&truth256, &rerank_ids, 256);

        if let Some(rels) = data.qrels.get(&qi) {
            qrels_r10 += recall_at_k(rels, &rerank_ids, 10);
            qrels_ndcg += ndcg_at_k(rels, &rerank_ids, 10);
            qrels_n += 1;
        }

        if (qi + 1) % progress_every == 0 || qi + 1 == n_queries {
            let done = qi + 1;
            let mean = scan_ms_sum / done as f64;
            eprintln!(
                "  queries {done}/{n_queries}  mean_scan={mean:.1} ms/q  eta≈{:.0}s",
                mean * (n_queries - done) as f64 / 1000.0
            );
        }
    }

    let mean_scan_ms = scan_ms_sum / n_queries as f64;
    let mvecs = (n as f64 / (mean_scan_ms / 1000.0)) / 1e6;
    let qrels_denom = qrels_n.max(1) as f64;

    let (keep_prefix, keep_s1, keep_s4bud, pushed) = if params.collect_scan_stats {
        scan_stats.print_summary();
        let a = scan_stats.active_vecs.max(1) as f64;
        (
            Some(scan_stats.after_prefix as f64 / a),
            Some(scan_stats.after_s1 as f64 / a),
            Some(scan_stats.after_s4_budget as f64 / a),
            Some(scan_stats.pushed as f64 / a),
        )
    } else {
        (None, None, None, None)
    };

    RetrievalBenchReport {
        label: label.into(),
        corpus: format!("{} / {}", data.manifest.dataset, data.dir.display()),
        model: data.manifest.model.clone(),
        scale: data.manifest.scale.clone(),
        mrl: true,
        n_vectors: n,
        n_queries,
        dims,
        shortlist: params.shortlist,
        strata: strata_name(params.strata),
        corpus_mmap: true,
        stratum4_weight: params.stratum4_weight,
        cs_tolerance: params.cs_tolerance,
        shortlist_coverage_at_10: coverage10 / n_queries as f64,
        reranked_recall_at_10: rerank10 / n_queries as f64,
        reranked_recall_at_100: rerank100 / n_queries as f64,
        qrels_recall_at_10: qrels_r10 / qrels_denom,
        qrels_ndcg_at_10: qrels_ndcg / qrels_denom,
        mean_scan_ms,
        mvecs_per_sec: mvecs,
        encode_ms,
        mean_plan_ms: Some(plan_ms_sum / n_queries as f64),
        mean_total_ms: Some(total_ms_sum / n_queries as f64),
        mean_exact_rerank_ms: Some(exact_rerank_ms_sum / n_queries as f64),
        keep_prefix,
        keep_s1,
        keep_s4bud,
        pushed,
        reranked_recall_at_256: Some(rerank256 / n_queries as f64),
        ivf_nlist: params.ivf_nlist,
        ivf_nprobe: params.ivf_nprobe,
        blocks_probed_frac: Some(
            (blocks_probed_sum / n_queries as f64) / blocks.len().max(1) as f64,
        ),
        mean_centroid_ms: if ivf.is_some() {
            Some(centroid_ms_sum / n_queries as f64)
        } else {
            None
        },
        ivf_cluster_dims: ivf.map(|i| i.cluster_dims).or(params.ivf_cluster_dims),
        mean_stage2_ms: if stage2.is_some() {
            Some(stage2_ms_sum / n_queries as f64)
        } else {
            None
        },
        stage2_top_k: if stage2.is_some() {
            Some(params.stage2_top_k)
        } else {
            None
        },
        stage2_bits: stage2.map(|s| s.meta().bits.as_u8()),
        stage2_bytes_per_vec: stage2.map(|s| s.bytes_per_vec()),
        mean_vecs_scanned: if ivf.is_some() {
            Some(vecs_scanned_sum / n_queries as f64)
        } else {
            None
        },
        active_per_block: ivf.map(|i| i.active_per_block).filter(|&x| x > 0.0),
        pass1_secs: ivf.map(|i| i.pass1_secs).filter(|&x| x > 0.0),
    }
}

impl RetrievalBenchReport {
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }

    pub fn print_summary(&self) {
        println!("=== mrl-index retrieval bench [{}] ===", self.label);
        println!(
            "corpus: {}  scale={}  model={}  mrl={}  mmap={}",
            self.corpus,
            self.scale.as_deref().unwrap_or("-"),
            self.model,
            self.mrl,
            self.corpus_mmap
        );
        println!(
            "scan: n={} q={} dims={} shortlist={} strata={}",
            self.n_vectors, self.n_queries, self.dims, self.shortlist, self.strata
        );
        println!(
            "ANN:  shortlist_cov@10={:.4}  reranked_R@10={:.4}  reranked_R@100={:.4}",
            self.shortlist_coverage_at_10, self.reranked_recall_at_10, self.reranked_recall_at_100
        );
        println!(
            "IR:   qrels_R@10={:.4}  qrels_nDCG@10={:.4}",
            self.qrels_recall_at_10, self.qrels_ndcg_at_10
        );
        println!(
            "perf: encode={:.1} ms  scan={:.3} ms/q  ({:.2} Mvecs/s)",
            self.encode_ms, self.mean_scan_ms, self.mvecs_per_sec
        );
        if let (Some(plan), Some(rr)) = (self.mean_plan_ms, self.mean_exact_rerank_ms) {
            println!(
                "stages: plan={:.3} ms/q  scan={:.3} ms/q  exact_rerank={:.3} ms/q",
                plan, self.mean_scan_ms, rr
            );
        }
        if let Some(c) = self.mean_centroid_ms {
            println!(
                "ivf:  nlist={:?} nprobe={:?} cluster_dims={:?} centroid={:.3} ms/q  blocks_probed_frac={:.4}",
                self.ivf_nlist,
                self.ivf_nprobe,
                self.ivf_cluster_dims,
                c,
                self.blocks_probed_frac.unwrap_or(0.0)
            );
        }
        if let Some(v) = self.mean_vecs_scanned {
            println!("ivf:  mean_vecs_scanned={v:.1}/q");
        }
        if let Some(a) = self.active_per_block {
            println!("ivf:  active_per_block={a:.2}/64");
        }
        if let Some(p) = self.pass1_secs {
            println!("ivf:  pass1_secs={p:.1}");
        }
        if let Some(s2) = self.mean_stage2_ms {
            println!(
                "stage2: bits={:?} top_k={:?} bpv={:?} stage2={:.3} ms/q  scan+s2={:.3} ms/q",
                self.stage2_bits,
                self.stage2_top_k,
                self.stage2_bytes_per_vec,
                s2,
                self.mean_scan_ms + s2
            );
        }
        if let (Some(kp), Some(ks1), Some(ks4), Some(pu)) =
            (self.keep_prefix, self.keep_s1, self.keep_s4bud, self.pushed)
        {
            println!(
                "keep: prefix={:.2}%  s1={:.2}%  s4bud={:.2}%  pushed={:.2}%",
                100.0 * kp,
                100.0 * ks1,
                100.0 * ks4,
                100.0 * pu
            );
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PrecisionRerankReport {
    pub label: String,
    pub corpus: String,
    pub n_vectors: usize,
    pub n_queries: usize,
    pub shortlist: usize,
    pub precision: String,
    pub bytes_per_vec: usize,
    pub reranked_recall_at_10: f64,
    pub qrels_recall_at_10: f64,
    pub qrels_ndcg_at_10: f64,
    /// Fraction of fp32 R@10 retained (1.0 = perfect parity).
    pub recall_parity_vs_fp32: f64,
    pub mean_rerank_us: f64,
    pub mean_scan_ms: f64,
    pub encode_ms: f64,
}

/// Scan once per query; rerank the same shortlist at fp32 / fp16 / int8 and compare.
pub fn run_precision_rerank_bench(
    label_prefix: &str,
    data_dir: &Path,
    n_queries: Option<usize>,
    shortlist: usize,
    strata: StrataDepth,
) -> Result<Vec<PrecisionRerankReport>, CorpusError> {
    use mrl_index::lowprec::{rerank_dot, RerankPrecision};

    let data = RetrievalBenchData::load(data_dir)?;
    let dims = data.dims();
    if dims != 768 {
        return Err(CorpusError::CorruptSize {
            expected: 768,
            got: dims,
        });
    }
    let n = data.n_corpus();
    let q_total = data.n_queries();
    let n_queries = n_queries.unwrap_or(q_total).min(q_total);

    data.corpus_embeddings.advise_sequential();
    let t_enc = Instant::now();
    let prefix_codec = EngineConfig::default().prefix_codec;
    let eden_seed = EngineConfig::default().eden_seed;
    eprintln!("encode PaxBlocks n={n} dims={dims} prefix={prefix_codec:?} …");
    let (blocks, eden_fit) = encode_corpus_mmap(&data.corpus_embeddings, prefix_codec, eden_seed);
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    data.corpus_embeddings.advise_random();

    let cfg = EngineConfig {
        embed_dims: dims,
        shortlist_cand: shortlist,
        strata_depth: strata,
        allow_l0_ablation: {
            #[cfg(feature = "ablation")]
            {
                matches!(strata, StrataDepth::L0Only)
            }
            #[cfg(not(feature = "ablation"))]
            {
                false
            }
        },
        temporal_filter_enable: false,
        prefix_codec,
        ..EngineConfig::default()
    };

    let precisions = [
        RerankPrecision::Fp32,
        RerankPrecision::Fp16,
        RerankPrecision::Int8,
    ];
    let mut r10 = [0.0f64; 3];
    let mut qrels_r10 = [0.0f64; 3];
    let mut ndcg = [0.0f64; 3];
    let mut qrels_n = 0usize;
    let mut rerank_us = [0.0f64; 3];
    let mut scan_ms_sum = 0.0;

    let pipe = match eden_fit.as_ref() {
        Some(fit) if prefix_codec == PrefixCodec::EdenProd => QueryPipeline::with_eden(&cfg, fit),
        _ => QueryPipeline::new(&cfg),
    };
    let progress_every = (n_queries / 20).max(1);
    for qi in 0..n_queries {
        let q = data.query_vector(qi);
        let truth10: HashSet<usize> = data.neighbors[qi].iter().take(10).copied().collect();

        let phase = pipe.scan_slab(q, &blocks, None, None, None);
        scan_ms_sum += phase.scan_ms;
        let ids = hit_ids(&phase.hits);

        for (pi, &prec) in precisions.iter().enumerate() {
            let t_r = Instant::now();
            let mut reranked: Vec<(usize, f32)> = ids
                .iter()
                .copied()
                .map(|i| (i, rerank_dot(prec, q, data.corpus_vector(i))))
                .collect();
            reranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            rerank_us[pi] += t_r.elapsed().as_secs_f64() * 1e6;
            let rerank_ids: Vec<usize> = reranked.into_iter().map(|(i, _)| i).collect();
            r10[pi] += recall_at_k(&truth10, &rerank_ids, 10);
            if let Some(rels) = data.qrels.get(&qi) {
                if pi == 0 {
                    qrels_n += 1;
                }
                qrels_r10[pi] += recall_at_k(rels, &rerank_ids, 10);
                ndcg[pi] += ndcg_at_k(rels, &rerank_ids, 10);
            }
        }

        if (qi + 1) % progress_every == 0 || qi + 1 == n_queries {
            eprintln!("  precision-bench queries {}/{}", qi + 1, n_queries);
        }
    }

    let qrels_denom = qrels_n.max(1) as f64;
    let fp32_r10 = r10[0] / n_queries as f64;
    let mean_scan_ms = scan_ms_sum / n_queries as f64;
    let mut out = Vec::new();
    for (pi, &prec) in precisions.iter().enumerate() {
        let rr = r10[pi] / n_queries as f64;
        out.push(PrecisionRerankReport {
            label: format!("{label_prefix}-{}", prec.as_str()),
            corpus: format!("{} / {}", data.manifest.dataset, data.dir.display()),
            n_vectors: n,
            n_queries,
            shortlist,
            precision: prec.as_str().into(),
            bytes_per_vec: prec.bytes_per_vec(),
            reranked_recall_at_10: rr,
            qrels_recall_at_10: qrels_r10[pi] / qrels_denom,
            qrels_ndcg_at_10: ndcg[pi] / qrels_denom,
            recall_parity_vs_fp32: if fp32_r10 > 0.0 { rr / fp32_r10 } else { 1.0 },
            mean_rerank_us: rerank_us[pi] / n_queries as f64,
            mean_scan_ms,
            encode_ms,
        });
    }
    Ok(out)
}

impl PrecisionRerankReport {
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }

    pub fn print_summary(&self) {
        println!(
            "=== precision rerank [{}] {}  B/vec={}  R@10={:.4}  parity={:.4}  rerank={:.1} µs ===",
            self.label,
            self.precision,
            self.bytes_per_vec,
            self.reranked_recall_at_10,
            self.recall_parity_vs_fp32,
            self.mean_rerank_us
        );
    }
}
