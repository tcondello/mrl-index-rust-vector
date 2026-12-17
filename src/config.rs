//! Production tuning parameters (spec §5).

use serde::{Deserialize, Serialize};

use crate::stage2::Stage2QuantMode;

use crate::geometry::SketchGeometry;

/// How the leading MRL prefix (64-d, 4 bitplanes) is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PrefixCodec {
    /// Per-vector affine min–max on raw prefix coords (legacy).
    MinMax4,
    /// EDEN-prod: center → normalize → structured Hadamard → Lloyd–Max (unbiased).
    /// Production default for newly created indexes and for serde field defaults.
    #[default]
    EdenProd,
}

/// How the 128-d mid-band (stratum 1) is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MidCodec {
    /// FWHT + 1-bit RaBitQ signs (production default).
    #[default]
    Rabitq,
    /// EDEN-prod b=1 on the mid-band (levels in stratum1; α packed in `meta.offset` when
    /// prefix is also EDEN). Ablation-only (`feature = "ablation"`).
    #[cfg(feature = "ablation")]
    EdenB1,
}

/// How many bitplane strata are evaluated during scan ranking.
///
/// Encode always packs the full `PaxBlock64`; this enum only gates which
/// score / prune stages run at query time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StrataDepth {
    /// Sign plane only (MSB of the 4-bit MRL prefix) + loose residual CS.
    /// Ablation-only (`feature = "ablation"`); also rejected by
    /// [`EngineConfig::validate`] unless [`EngineConfig::allow_l0_ablation`] is set.
    #[cfg(feature = "ablation")]
    L0Only,
    /// 4-bit MRL prefix + RaBitQ mid-band (+ post-S1 CS). Skips folded S4.
    L1Rabitq,
    /// Full production sketch: prefix + RaBitQ + folded S4 (+ S4 abs-budget prune).
    #[default]
    Full64b,
}

impl StrataDepth {
    /// Whether the 4-bit MRL prefix (strata 0/2/3/5) is scored.
    #[inline]
    pub fn includes_prefix_4bit(self) -> bool {
        #[cfg(feature = "ablation")]
        {
            !matches!(self, Self::L0Only)
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }

    /// Whether RaBitQ mid-band IP + post-S1 CS run.
    #[inline]
    pub fn includes_rabitq(self) -> bool {
        matches!(self, Self::L1Rabitq | Self::Full64b)
    }

    /// Whether folded-tail S4 abs-budget prune + S4 IP run.
    #[inline]
    pub fn includes_tail_fold(self) -> bool {
        matches!(self, Self::Full64b)
    }
}

/// Page-cache / DRAM residency strategy for segment slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SlabResidency {
    RamLocked,
    #[default]
    MmapWillneed,
    DirectNvme,
}

/// Compression for `passages.bin` text payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PassageCompression {
    /// Raw UTF-8 (explicit override).
    None,
    /// Shared Zstd dictionary (optionally 4 KiB chunked).
    ZstdDict,
    /// Per-passage FSST with a ~2 KiB static symbol table (production default).
    #[default]
    Fsst,
}

/// How Stage-2 quantized codes are resident / fetched at query time.
///
/// On-disk Stage-2 format is unchanged; modes only affect open / fetch policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Stage2IoMode {
    /// Existing mmap path (random advise, no pre-fault).
    Mmap,
    /// Mmap + `MADV_WILLNEED` (and page touch) at open for <RAM indexes.
    MmapPrefault,
    /// No full-file mmap; parallel `pread` of shortlist rows by file offset (production default).
    #[default]
    ParallelPread,
    /// Batched async `io_uring` reader on Linux (falls back to `ParallelPread` on non-Linux).
    ///
    /// Recommended for cold / NVMe-bound Stage-2 files that exceed available RAM (`3×–4×` lower
    /// cold latency than `ParallelPread`); when Stage-2 is warm in page cache, `ParallelPread` is
    /// typically faster because it parallelizes reads and scoring across Rayon threads.
    #[serde(rename = "io_uring")]
    IoUring,
    /// `MmapPrefault` when Stage-2 file ≤ [`EngineConfig::stage2_auto_mmap_bytes`],
    /// else `ParallelPread`.
    Auto,
}

/// Scan-time policy knobs (subset of [`EngineConfig`] consumed by the scan kernel).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScanConfig {
    pub shortlist_cand: usize,
    pub cs_tolerance: f32,
    pub stratum4_weight: f32,
    pub strata_depth: StrataDepth,
    pub temporal_filter_enable: bool,
    pub numa_sharding: bool,
}

impl ScanConfig {
    pub fn from_engine(cfg: &EngineConfig) -> Self {
        Self {
            shortlist_cand: cfg.shortlist_cand,
            cs_tolerance: cfg.cs_tolerance,
            stratum4_weight: cfg.stratum4_weight,
            strata_depth: cfg.strata_depth,
            temporal_filter_enable: cfg.temporal_filter_enable,
            numa_sharding: cfg.numa_sharding,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        #[cfg(feature = "ablation")]
        const MIN_SHORTLIST: usize = 16;
        #[cfg(not(feature = "ablation"))]
        const MIN_SHORTLIST: usize = 256;
        if !(MIN_SHORTLIST..=4096).contains(&self.shortlist_cand) {
            return Err(format!(
                "shortlist_cand ({}) must be in [{MIN_SHORTLIST}, 4096]",
                self.shortlist_cand
            ));
        }
        if !(0.80..=1.20).contains(&self.cs_tolerance) {
            return Err("cs_tolerance must be in [0.80, 1.20]".into());
        }
        if !(0.05..=1.50).contains(&self.stratum4_weight) {
            return Err("stratum4_weight must be in [0.05, 1.50]".into());
        }
        Ok(())
    }
}

impl From<&EngineConfig> for ScanConfig {
    fn from(cfg: &EngineConfig) -> Self {
        Self::from_engine(cfg)
    }
}

fn default_eden_seed() -> u64 {
    1
}

fn default_prefix_codec() -> PrefixCodec {
    PrefixCodec::EdenProd
}

/// Full engine configuration across the four tuning axes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    // Axis 1 — Memory & Storage
    pub strata_depth: StrataDepth,
    pub slab_residency: SlabResidency,
    pub numa_sharding: bool,

    // Axis 2 — Pruning & Recall
    pub shortlist_cand: usize,
    pub cs_tolerance: f32,
    /// Query-side Stratum-4 shrinkage weight (default `0.20` from Stage 2 sweep;
    /// pure MMSE `1/√B ≈ 0.333` is available via `mmse_stratum4_weight`).
    /// Encoded `PaxBlock64` bits are invariant to positive fold scaling, so this
    /// can be swept without re-encoding.
    pub stratum4_weight: f32,

    // Axis 3 — Latency & Batch
    pub jit_batch_size: usize,
    pub io_read_workers: usize,

    // Axis 4 — Ingestion & Lifecycle
    pub ring_buffer_size: usize,
    pub temporal_filter_enable: bool,

    // Embedding geometry (fixed for a given index)
    pub embed_dims: usize,
    pub mrl_prefix: usize,
    pub final_top_k: usize,
    /// Opt-in flag to use local `google/embeddinggemma-2` (768-d) instead of the default demo `HashingEmbedder`.
    #[serde(default)]
    pub use_gemma2: bool,
    /// Prefix codebook (min–max vs EDEN-prod). Matches [`EngineConfig::default`].
    #[serde(default = "default_prefix_codec")]
    pub prefix_codec: PrefixCodec,
    /// Structured-Hadamard seed when `prefix_codec == EdenProd`.
    #[serde(default = "default_eden_seed")]
    pub eden_seed: u64,
    /// Mid-band codebook. `EdenB1` is experimental and expects EDEN prefix packing.
    #[serde(default)]
    pub mid_codec: MidCodec,
    /// Allow `StrataDepth::L0Only` through validate (ablation benches only).
    #[serde(default)]
    pub allow_l0_ablation: bool,
    /// IVF coarse lists (`None` = flat scan). Typical 1024–4096 at 1M–8.8M.
    #[serde(default)]
    pub ivf_nlist: Option<usize>,
    /// IVF probes per query (`None` = flat scan). Typical 8–64.
    #[serde(default)]
    pub ivf_nprobe: Option<usize>,
    /// Opt-in Stage-2 NVMe quantized refine (default off — base 64 B/vec unchanged).
    #[serde(default)]
    pub stage2_rerank: bool,
    /// Keep top-`stage2_top_k` after Stage-2 (typical 128). Ignored when disabled.
    #[serde(default = "default_stage2_top_k")]
    pub stage2_top_k: usize,
    /// Stage-2 bits per dim (2, 4, or 8). Ignored when disabled.
    #[serde(default = "default_stage2_bits")]
    pub stage2_bits: u8,
    /// Optional leading rotated dims encoded/scored by Stage-2 (`None` → full `embed_dims`).
    /// Must satisfy `64 <= stage2_dims <= embed_dims` when `stage2_rerank` is enabled.
    #[serde(default)]
    pub stage2_dims: Option<usize>,
    /// Opt-in Zstd-dictionary compression for `passages.bin` (default off).
    /// Prefer [`Self::passage_compression`]; kept for serde backward compatibility.
    #[serde(default)]
    pub passages_zstd: bool,
    /// Zstd dictionary size in bytes when `passages_zstd` (64–112 KiB typical).
    #[serde(default = "default_passages_zstd_dict_bytes")]
    pub passages_zstd_dict_bytes: usize,
    /// Passage text compression mode (default [`PassageCompression::Fsst`]).
    /// When `passages_zstd` is true and this is `None`, behaves as `ZstdDict`.
    #[serde(default)]
    pub passage_compression: PassageCompression,
    /// Auto-compact WAL delta into IVF when live delta rows reach this size.
    #[serde(default = "default_delta_compact_threshold")]
    pub delta_compact_threshold: usize,
    /// Promote flat delta-only (0-centroid) indexes to IVF past this row count.
    #[serde(default = "default_ivf_auto_promote_threshold")]
    pub ivf_auto_promote_threshold: usize,
    /// Stage-2 I/O / residency policy (default [`Stage2IoMode::ParallelPread`]).
    #[serde(default)]
    pub stage2_io_mode: Stage2IoMode,
    /// Auto threshold: prefer `MmapPrefault` at or below this Stage-2 file size.
    #[serde(default = "default_stage2_auto_mmap_bytes")]
    pub stage2_auto_mmap_bytes: u64,
    /// Stage-2 layout: full `0..stage2_dims` ([`Stage2QuantMode::Full4Bit`], supports 2/4/8-bit
    /// via `stage2_bits`) vs residual `64..stage2_dims` (`Residual4Bit` / `Residual2Bit`).
    #[serde(default)]
    pub stage2_quant_mode: Stage2QuantMode,
    /// Opt-in `MADV_WILLNEED` on `.pax` slabs at open (default off).
    #[serde(default)]
    pub prefault_pax: bool,
    /// Enable o-means two-level assignment when `ivf_nlist` exceeds this (default 2048).
    #[serde(default = "default_omeans_nlist_threshold")]
    pub omeans_nlist_threshold: usize,
    /// Coarse cells probed in o-means Stage A (default 16 ≈ 2,048 fine centroids).
    #[serde(default = "default_omeans_probe_cells")]
    pub omeans_probe_cells: usize,
}

fn default_passages_zstd_dict_bytes() -> usize {
    64 * 1024
}

fn default_stage2_top_k() -> usize {
    128
}

fn default_stage2_bits() -> u8 {
    8
}

fn default_delta_compact_threshold() -> usize {
    16_384
}

fn default_ivf_auto_promote_threshold() -> usize {
    50_000
}

fn default_stage2_auto_mmap_bytes() -> u64 {
    2 * 1024 * 1024 * 1024
}

fn default_omeans_nlist_threshold() -> usize {
    2048
}

fn default_omeans_probe_cells() -> usize {
    16
}

impl Default for EngineConfig {
    /// Locked zero-config engine defaults (`embed_dims = 768`, `EdenProd`, `Full64b`,
    /// `shortlist_cand = 256`, `stage2_bits = 8`, `ParallelPread`, `Fsst`, auto-rank
    /// `stage2_dims = None`).
    ///
    /// Leaves `ivf_nlist = None` and `stage2_rerank = false` so flat-segment callers
    /// stay 64 B/vec by default; use [`Self::embedding_gemma2_profile`] (or set
    /// `ivf_nlist`/`stage2_rerank` explicitly) for the full IVF + Stage-2 stack.
    fn default() -> Self {
        Self {
            // Full64b matches the historical production path (S4 scored under the
            // old `l1_rabitq` label). L1Rabitq is now the true S1-without-S4 ablation.
            strata_depth: StrataDepth::Full64b,
            slab_residency: SlabResidency::MmapWillneed,
            numa_sharding: true,
            // Quality default for Gemma@768 (sl64 under-recalls ~13pp ANN R@10 on 1M).
            shortlist_cand: 256,
            cs_tolerance: 1.0,
            stratum4_weight: crate::rotate::DEFAULT_STRATUM4_WEIGHT,
            jit_batch_size: 64,
            io_read_workers: 4,
            ring_buffer_size: 1024,
            temporal_filter_enable: true,
            embed_dims: 768,
            mrl_prefix: 64,
            final_top_k: 10,
            use_gemma2: false,
            // EDEN-prod prefix b=4 won the 1M MS MARCO probe (+0.25pp R@10).
            // Mid-band stays RaBitQ (dual EDEN mid regressed on 1M).
            prefix_codec: PrefixCodec::EdenProd,
            eden_seed: 1,
            mid_codec: MidCodec::Rabitq,
            allow_l0_ablation: false,
            ivf_nlist: None,
            ivf_nprobe: None,
            stage2_rerank: false,
            stage2_top_k: default_stage2_top_k(),
            stage2_bits: default_stage2_bits(),
            stage2_dims: None,
            passages_zstd: false,
            passages_zstd_dict_bytes: default_passages_zstd_dict_bytes(),
            passage_compression: PassageCompression::Fsst,
            delta_compact_threshold: default_delta_compact_threshold(),
            ivf_auto_promote_threshold: default_ivf_auto_promote_threshold(),
            stage2_io_mode: Stage2IoMode::ParallelPread,
            stage2_auto_mmap_bytes: default_stage2_auto_mmap_bytes(),
            stage2_quant_mode: Stage2QuantMode::Full4Bit,
            prefault_pax: false,
            omeans_nlist_threshold: default_omeans_nlist_threshold(),
            omeans_probe_cells: default_omeans_probe_cells(),
        }
    }
}

impl EngineConfig {
    /// Production profile for `google/embeddinggemma-2` (`768-d`, effective rank `512`):
    /// locks `PaxBlock64` v2 (`Full64b`) + `Int8` Stage-2 (`stage2_dims = Some(512)`, `516 B/vec`,
    /// `-33%` disk) + `ParallelPread` (`0 GiB` extra Stage-2 RAM) + `FSST` passage compression.
    pub fn embedding_gemma2_profile() -> Self {
        Self {
            embed_dims: 768,
            use_gemma2: true,
            strata_depth: StrataDepth::Full64b,
            shortlist_cand: 1024,
            ivf_nlist: Some(1024),
            ivf_nprobe: Some(128),
            stage2_rerank: true,
            stage2_top_k: 256,
            stage2_bits: 8,
            stage2_dims: Some(512),
            stage2_io_mode: Stage2IoMode::ParallelPread,
            stage2_quant_mode: Stage2QuantMode::Full4Bit,
            passage_compression: PassageCompression::Fsst,
            ..Self::default()
        }
    }

    /// Explicit Linux cold / NVMe-bound profile: switches Stage-2 I/O to [`Stage2IoMode::IoUring`]
    /// for use with [`crate::live_ivf::LiveIvfIndex::query_vector_lookahead`].
    ///
    /// - **Cold NVMe / tiny-RAM regime:** `io_uring` + two-wave lookahead delivers `~2.8×` higher
    ///   cold throughput than `ParallelPread` (EnWiki 6.41M: `330` vs `118` QPS).
    /// - **Warm working-set regime (~13–15% Stage-2 residency):** keep the default
    ///   [`Stage2IoMode::ParallelPread`] for lower single-query latency (`0.46 ms` vs `1.15 ms`
    ///   Stage-2 p50) and full macOS/Linux portability.
    /// - On non-Linux targets, `Stage2IoMode::IoUring` falls back cleanly to `ParallelPread`.
    pub fn linux_cold_nvme_profile() -> Self {
        Self {
            stage2_io_mode: Stage2IoMode::IoUring,
            ..Self::embedding_gemma2_profile()
        }
    }

    /// Load and validate an [`EngineConfig`] from a JSON config file.
    ///
    /// Any omitted fields inherit the locked [`EngineConfig::default()`] values.
    pub fn from_json_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config '{}': {e}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse config '{}': {e}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Resolve `stage2_io_mode` for a detected [`crate::host::HostCapabilities`] and optional
    /// Stage-2 file size in bytes without weakening any locked defaults.
    pub fn resolve_for_host(
        mut self,
        caps: &crate::host::HostCapabilities,
        stage2_bytes: Option<u64>,
    ) -> Self {
        self.stage2_io_mode = caps.recommended_stage2_io_mode(stage2_bytes);
        self
    }

    /// Build the production [`Self::embedding_gemma2_profile`] auto-tuned to the current host
    /// (`ParallelPread` by default; `IoUring` on Linux when `io_uring` is available and
    /// `stage2_bytes > total_ram_bytes / 2`).
    pub fn for_host(stage2_bytes: Option<u64>) -> Self {
        let caps = crate::host::HostCapabilities::detect();
        Self::embedding_gemma2_profile().resolve_for_host(&caps, stage2_bytes)
    }

    /// Resolve an [`EngineConfig`] from optional environment overrides or host auto-detection:
    ///
    /// 1. If `MRL_INDEX_CONFIG` is set and non-empty, loads that JSON config file.
    ///    Otherwise starts from [`Self::for_host`]`(stage2_bytes)`.
    /// 2. If `MRL_INDEX_STAGE2_IO` is set and non-empty, overrides `stage2_io_mode`
    ///    (`parallel_pread`, `io_uring`, `mmap`, `mmap_prefault`, or `auto`).
    /// 3. Validates the final config before returning it.
    pub fn from_env_or_host(stage2_bytes: Option<u64>) -> Result<Self, String> {
        let mut cfg = match std::env::var("MRL_INDEX_CONFIG") {
            Ok(p) if !p.trim().is_empty() => Self::from_json_file(p.trim())?,
            _ => Self::for_host(stage2_bytes),
        };
        if let Ok(io) = std::env::var("MRL_INDEX_STAGE2_IO") {
            if !io.trim().is_empty() {
                cfg.stage2_io_mode = crate::host::parse_stage2_io_mode(&io)?;
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Resolve Stage-2 encoded/scored dimensions:
    /// uses the auto-rank recommendation from the SVD spectrum (`rotation.recommended_stage2_dims()`)
    /// unless an explicit `stage2_dims` override is set (for ablations/tests).
    #[inline]
    pub fn resolve_stage2_dims(&self, rotation: &crate::rotation::OrthogonalRotation) -> usize {
        let raw = self
            .stage2_dims
            .unwrap_or_else(|| rotation.recommended_stage2_dims());
        raw.clamp(64.min(self.embed_dims), self.embed_dims)
    }

    /// Resolve passage codec, honoring legacy `passages_zstd`.
    #[inline]
    pub fn effective_passage_compression(&self) -> PassageCompression {
        match self.passage_compression {
            PassageCompression::None if self.passages_zstd => PassageCompression::ZstdDict,
            other => other,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        ScanConfig::from_engine(self).validate()?;
        self.geometry().validate()?;
        if self.shortlist_cand < self.final_top_k.max(1) {
            return Err(format!(
                "shortlist_cand ({}) must be >= final_top_k ({})",
                self.shortlist_cand, self.final_top_k
            ));
        }
        #[cfg(feature = "ablation")]
        if self.mid_codec == MidCodec::EdenB1 && self.prefix_codec != PrefixCodec::EdenProd {
            return Err(
                "mid_codec=EdenB1 requires prefix_codec=EdenProd (meta.offset packs mid α)".into(),
            );
        }
        #[cfg(feature = "ablation")]
        if self.strata_depth == StrataDepth::L0Only && !self.allow_l0_ablation {
            return Err(
                "strata_depth=L0Only is ablation-only; set allow_l0_ablation=true or use Full64b/L1Rabitq"
                    .into(),
            );
        }
        match (self.ivf_nlist, self.ivf_nprobe) {
            (None, None) => {}
            (Some(0), Some(_)) => {
                // Zero-centroid bootstrap: all rows live in the flat delta buffer.
            }
            (Some(nlist), Some(nprobe)) => {
                if !(16..=16_384).contains(&nlist) {
                    return Err("ivf_nlist must be in [16, 16384] (or 0 for bootstrap)".into());
                }
                if nprobe == 0 || nprobe > nlist {
                    return Err("ivf_nprobe must be in [1, ivf_nlist]".into());
                }
            }
            _ => {
                return Err("ivf_nlist and ivf_nprobe must both be set or both omitted".into());
            }
        }
        if self.delta_compact_threshold < 64 {
            return Err("delta_compact_threshold must be >= 64".into());
        }
        if self.ivf_auto_promote_threshold < 1_000 {
            return Err("ivf_auto_promote_threshold must be >= 1000".into());
        }
        if self.stage2_rerank {
            if !(2..=self.shortlist_cand).contains(&self.stage2_top_k) {
                return Err(format!(
                    "stage2_top_k ({}) must be in [2, shortlist_cand ({})]",
                    self.stage2_top_k, self.shortlist_cand
                ));
            }
            if self.stage2_top_k < self.final_top_k {
                return Err(format!(
                    "stage2_top_k ({}) must be >= final_top_k ({})",
                    self.stage2_top_k, self.final_top_k
                ));
            }
            if self.stage2_bits != 2 && self.stage2_bits != 4 && self.stage2_bits != 8 {
                return Err("stage2_bits must be 2, 4, or 8".into());
            }
            match (self.stage2_quant_mode, self.stage2_bits) {
                (Stage2QuantMode::Full4Bit, 2 | 4 | 8) => {}
                (Stage2QuantMode::Residual4Bit, 4) => {}
                (Stage2QuantMode::Residual2Bit, 2) => {}
                (mode, bits) => {
                    return Err(format!(
                        "incompatible stage2_quant_mode ({mode:?}) and stage2_bits ({bits}): Residual4Bit requires 4-bit, Residual2Bit requires 2-bit"
                    ));
                }
            }
            if let Some(sd) = self.stage2_dims {
                if sd < 64 || sd > self.embed_dims {
                    return Err(format!(
                        "stage2_dims ({sd}) must be in [64, embed_dims ({})]",
                        self.embed_dims
                    ));
                }
            }
        }
        let passage_mode = self.effective_passage_compression();
        if matches!(passage_mode, PassageCompression::ZstdDict) || self.passages_zstd {
            let kib = self.passages_zstd_dict_bytes;
            if !(32 * 1024..=128 * 1024).contains(&kib) {
                return Err("passages_zstd_dict_bytes must be in [32 KiB, 128 KiB]".into());
            }
        }
        if matches!(
            (passage_mode, self.passages_zstd),
            (PassageCompression::Fsst, true)
        ) {
            return Err("passage_compression=fsst is incompatible with passages_zstd=true".into());
        }
        if self.use_gemma2 && self.embed_dims != 768 {
            return Err("use_gemma2 (--gemma2) requires embed_dims == 768".into());
        }
        if self.mrl_prefix != 64 {
            return Err("mrl_prefix must be 64 for PaxBlock64 layout".into());
        }
        if self.omeans_nlist_threshold < 256 {
            return Err("omeans_nlist_threshold must be >= 256".into());
        }
        if self.omeans_probe_cells == 0 || self.omeans_probe_cells > 256 {
            return Err("omeans_probe_cells must be in [1, 256]".into());
        }
        if self.ring_buffer_size < 64 {
            return Err("ring_buffer_size must be >= 64".into());
        }
        Ok(())
    }

    /// Sketch geometry implied by `embed_dims` / `mrl_prefix`.
    pub fn geometry(&self) -> SketchGeometry {
        let mut g = SketchGeometry::for_embed_dims(self.embed_dims);
        g.mrl_prefix = self.mrl_prefix;
        g
    }

    /// Scan-kernel view of this config.
    pub fn scan_config(&self) -> ScanConfig {
        ScanConfig::from_engine(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_production_stack_is_locked() {
        let cfg = EngineConfig::default();
        assert_eq!(cfg.embed_dims, 768);
        assert!(cfg.shortlist_cand >= 256);
        assert_eq!(cfg.stage2_bits, 8);
        assert_eq!(cfg.stage2_io_mode, Stage2IoMode::ParallelPread);
        assert_eq!(cfg.passage_compression, PassageCompression::Fsst);
        assert_eq!(cfg.prefix_codec, PrefixCodec::EdenProd);
        assert_eq!(cfg.stage2_dims, None);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn rejects_shortlist_below_final_top_k() {
        let cfg = EngineConfig {
            shortlist_cand: 8,
            final_top_k: 10,
            ..EngineConfig::default()
        };
        let err = cfg.validate().unwrap_err();
        assert!(err.contains("shortlist_cand"));
    }

    #[cfg(feature = "ablation")]
    #[test]
    fn rejects_eden_b1_without_eden_prefix() {
        let cfg = EngineConfig {
            prefix_codec: PrefixCodec::MinMax4,
            mid_codec: MidCodec::EdenB1,
            ..EngineConfig::default()
        };
        let err = cfg.validate().unwrap_err();
        assert!(err.contains("EdenB1"));
    }

    #[cfg(feature = "ablation")]
    #[test]
    fn rejects_l0_only_unless_ablation_flag() {
        let mut cfg = EngineConfig {
            strata_depth: StrataDepth::L0Only,
            ..EngineConfig::default()
        };
        assert!(cfg.validate().unwrap_err().contains("L0Only"));
        cfg.allow_l0_ablation = true;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn serde_missing_prefix_codec_is_eden_prod() {
        let j = r#"{"strata_depth":"full64b","slab_residency":"mmap_willneed","numa_sharding":true,"shortlist_cand":256,"cs_tolerance":1.0,"stratum4_weight":0.2,"jit_batch_size":64,"io_read_workers":4,"ring_buffer_size":1024,"temporal_filter_enable":true,"embed_dims":768,"mrl_prefix":64,"final_top_k":10}"#;
        let cfg: EngineConfig = serde_json::from_str(j).unwrap();
        assert_eq!(cfg.prefix_codec, PrefixCodec::EdenProd);
        assert_eq!(cfg.stage2_dims, None);
    }

    #[test]
    fn embedding_gemma2_profile_and_stage2_dims_validation() {
        let mut cfg = EngineConfig::embedding_gemma2_profile();
        assert_eq!(cfg.embed_dims, 768);
        assert_eq!(cfg.stage2_bits, 8);
        assert_eq!(cfg.stage2_dims, Some(512));
        assert_eq!(cfg.stage2_io_mode, Stage2IoMode::ParallelPread);
        assert_eq!(cfg.passage_compression, PassageCompression::Fsst);
        assert!(cfg.validate().is_ok());

        cfg.stage2_dims = Some(32);
        assert!(cfg.validate().unwrap_err().contains("stage2_dims"));
        cfg.stage2_dims = Some(1024);
        assert!(cfg.validate().unwrap_err().contains("stage2_dims"));
        cfg.stage2_dims = None;
        assert!(cfg.validate().is_ok());

        // Incompatible (stage2_quant_mode, stage2_bits) pairs are rejected.
        cfg.stage2_quant_mode = Stage2QuantMode::Residual4Bit;
        cfg.stage2_bits = 8;
        assert!(cfg.validate().unwrap_err().contains("incompatible"));
        cfg.stage2_bits = 4;
        assert!(cfg.validate().is_ok());

        cfg.stage2_quant_mode = Stage2QuantMode::Residual2Bit;
        cfg.stage2_bits = 4;
        assert!(cfg.validate().unwrap_err().contains("incompatible"));
        cfg.stage2_bits = 2;
        assert!(cfg.validate().is_ok());
    }

    #[cfg(not(feature = "ablation"))]
    #[test]
    fn enforces_shortlist_floor_256() {
        let cfg = EngineConfig {
            shortlist_cand: 64,
            ..EngineConfig::default()
        };
        assert!(cfg.validate().unwrap_err().contains("shortlist_cand"));
    }

    #[test]
    fn linux_cold_nvme_profile_uses_iouring_while_default_stays_parallel_pread() {
        let def = EngineConfig::default();
        assert_eq!(def.stage2_io_mode, Stage2IoMode::ParallelPread);

        let cold = EngineConfig::linux_cold_nvme_profile();
        assert_eq!(cold.stage2_io_mode, Stage2IoMode::IoUring);
        assert!(cold.stage2_rerank);
        assert_eq!(cold.stage2_bits, 8);
        assert!(cold.validate().is_ok());
    }

    #[test]
    fn from_json_file_loads_and_validates_config() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("engine.json");
        let cfg = EngineConfig::embedding_gemma2_profile();
        std::fs::write(&path, serde_json::to_string_pretty(&cfg).unwrap()).unwrap();

        let loaded = EngineConfig::from_json_file(&path).unwrap();
        assert_eq!(loaded.embed_dims, 768);
        assert_eq!(loaded.stage2_bits, 8);
        assert_eq!(loaded.stage2_io_mode, Stage2IoMode::ParallelPread);
        assert_eq!(loaded.passage_compression, PassageCompression::Fsst);
    }

    #[test]
    fn resolve_for_host_selects_iouring_only_on_linux_cold_nvme() {
        let linux_caps = crate::host::HostCapabilities {
            os: "linux".into(),
            arch: "x86_64".into(),
            simd: crate::host::SimdBackend::Avx2Fma,
            logical_cpus: 4,
            total_ram_bytes: Some(8 * 1024 * 1024 * 1024),
            io_uring_available: true,
        };
        let warm = EngineConfig::embedding_gemma2_profile()
            .resolve_for_host(&linux_caps, Some(2 * 1024 * 1024 * 1024));
        assert_eq!(warm.stage2_io_mode, Stage2IoMode::ParallelPread);
        assert!(warm.validate().is_ok());

        let cold = EngineConfig::embedding_gemma2_profile()
            .resolve_for_host(&linux_caps, Some(6 * 1024 * 1024 * 1024));
        assert_eq!(cold.stage2_io_mode, Stage2IoMode::IoUring);
        assert!(cold.validate().is_ok());

        // Current host helper always produces a valid config.
        assert!(EngineConfig::for_host(None).validate().is_ok());
    }
}
