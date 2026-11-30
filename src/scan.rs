//! Vertical bitplane scan with Cauchy–Schwarz early rejection (spec §2, §4).
//!
//! Scoring reconstructs an approximate inner product from the **full** 4-bit
//! MRL prefix (strata 0/2/3/5) plus a scaled RaBitQ mid-band (stratum 1).
//! Progressive strata are used for *pruning bounds*; ranking always uses the
//! best available reconstruction for the configured depth. Using MSB-only for
//! ranking collapses shortlist recall (≈7% coverage of exact@10 on nomic MRL).
//!
//! On x86_64 with AVX2, EDEN prefix scoring uses a quantized 1 KiB LUT +
//! `vpshufb` FastScan kernel (same on-disk `PaxBlock64` layout). Portable
//! scalar SWAR remains the fallback (non-AVX2 / MinMax4 / forced scalar).

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::block::{
    PaxBlock64, VectorId, BLOCK_BYTES, MRL_PREFIX_DIMS, RABITQ_DIMS, TAIL_FOLD_DIMS, TAIL_START,
    VECTORS_PER_BLOCK,
};
use crate::config::{EngineConfig, MidCodec, PrefixCodec, ScanConfig};
use crate::eden::{lloyd_max_normal, rotate_query, EdenFit};
use crate::rotate::{rabitq_bit_scale, rotate_mid_band, rotate_tail_fold, tail_fold_bit_scale};

/// When set, EDEN prefix scoring always uses the portable f32 SWAR path.
static FORCE_SCALAR_PREFIX: AtomicBool = AtomicBool::new(false);

/// Force portable scalar prefix scan (for same-process scalar vs AVX2 gates).
///
/// Also honors `MRL_FORCE_SCALAR_PREFIX=1` when first queried.
pub fn set_force_scalar_prefix_scan(force: bool) {
    FORCE_SCALAR_PREFIX.store(force, Ordering::Relaxed);
}

/// Whether this process will use the AVX2 FastScan EDEN prefix kernel by default.
pub fn avx2_prefix_fastscan_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // BMI2 `_pdep_u64` packs 4-bit codes; FMA dequantizes u16 sums.
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn force_scalar_prefix() -> bool {
    use std::sync::Once;
    static ENV_INIT: Once = Once::new();
    ENV_INIT.call_once(|| {
        if matches!(
            std::env::var("MRL_FORCE_SCALAR_PREFIX").ok().as_deref(),
            Some("1") | Some("true") | Some("TRUE")
        ) {
            FORCE_SCALAR_PREFIX.store(true, Ordering::Relaxed);
        }
    });
    FORCE_SCALAR_PREFIX.load(Ordering::Relaxed)
}

/// Software-prefetch the next `PaxBlock64` (monotonic IVF / flat scan).
#[inline]
pub fn prefetch_block(block: &PaxBlock64) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: pointer is derived from a live reference; prefetch is a hint.
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = (block as *const PaxBlock64) as *const i8;
            // Touch header + the four 4-bit strata (each Bitplane64 is 512 B).
            _mm_prefetch::<_MM_HINT_T0>(p);
            _mm_prefetch::<_MM_HINT_T0>(p.add(64));
            // stratum0_sign ≈ offset after header(32)+meta(64*12=768) ≈ 800
            _mm_prefetch::<_MM_HINT_T0>(p.add(768));
            _mm_prefetch::<_MM_HINT_T0>(p.add(1280));
            _mm_prefetch::<_MM_HINT_T0>(p.add(2304));
            _mm_prefetch::<_MM_HINT_T0>(p.add(2816));
            _mm_prefetch::<_MM_HINT_T0>(p.add(3328));
            _mm_prefetch::<_MM_HINT_T0>(p.add(BLOCK_BYTES.saturating_sub(64)));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = block;
    }
}

/// Precomputed query side for bitplane scoring.
#[derive(Debug, Clone)]
pub struct QueryPlan {
    pub dims: usize,
    pub prefix_codec: PrefixCodec,
    pub mid_codec: MidCodec,
    pub prefix: [f32; MRL_PREFIX_DIMS],
    /// Per-dim MSB weight for MinMax L0 ablation: `q_d * 8`.
    pub bit_weight_msb: [f32; MRL_PREFIX_DIMS],
    /// `2.0 * rabitq_q[d] * rabitq_scale` for single-pass bit=1 accumulation.
    pub rabitq_weights2: [f32; RABITQ_DIMS],
    /// `- Σ_d rabitq_q[d] * rabitq_scale` baseline when all bits are 0.
    pub rabitq_base: f32,
    pub tail_fold_weights2: [f32; TAIL_FOLD_DIMS],
    pub tail_fold_base: f32,
    pub has_tail_fold: bool,
    /// ‖q[192:]‖₂ — high-dim tail only (post-S1 residual).
    pub q_tail_norm: f32,
    /// ‖q[64..192]‖₂ — mid-band energy for split residual CS.
    pub q_mid_norm: f32,
    /// ‖q[64:]‖₂ — remainder after leading 64 dims (loose single-term CS).
    pub q_after_prefix: f32,
    /// Alias of `q_tail_norm` (post-S1 residual energy).
    pub q_after_s1: f32,
    /// Σ_d |tail_fold_q[d] · bit_scale| — max |s4_dot| over bit assignments.
    pub s4_abs_budget: f32,
    /// Σ q_d over prefix — for O(1) affine offset dot product.
    pub prefix_sum: f32,
    /// EDEN: R(q_prefix) in codebook domain.
    pub eden_q_rot: [f32; MRL_PREFIX_DIMS],
    /// EDEN: ⟨q_prefix, μ⟩.
    pub eden_mean_ip: f32,
    /// EDEN: 1/√d for Lloyd–Max codewords.
    pub eden_inv_sqrt_d: f32,
    /// EDEN: per-level centroid values (length 16 for b=4).
    pub eden_codebook: [f32; 16],
    /// EDEN mid: ⟨q_mid, μ_mid⟩.
    pub eden_mid_mean_ip: f32,
    /// Precomputed EDEN-mid all-zero baseline `Σ c0 · q_rot · inv_sqrt`.
    pub eden_mid_base: f32,
    /// Precomputed EDEN-mid bit=1 deltas `(c1−c0)·q_rot·inv_sqrt`.
    pub eden_mid_deltas: [f32; RABITQ_DIMS],
    /// EDEN L0 ablation: weight for sign-bit → ± extreme codebook levels.
    pub eden_l0_weights: [f32; MRL_PREFIX_DIMS],
    pub eden_l0_base: f32,
    /// Quantized 16-entry LUT per prefix dim (`codebook[level] * weight` → u8).
    /// 1 KiB total; L1-resident for AVX2 `vpshufb` FastScan.
    pub eden_lut_u8: [[u8; 16]; MRL_PREFIX_DIMS],
    /// Affine dequant: `code_dot ≈ lut_scale * Σ u8 + lut_bias * 64`.
    pub lut_scale: f32,
    pub lut_bias: f32,
    /// True when [`Self::eden_lut_u8`] is populated (EdenProd plans).
    pub has_quant_lut: bool,
    /// How many dims the AVX2 kernel may accumulate in u8 before widening
    /// (`1..=16`, from `255 / max_lut_entry`).
    pub lut_flush_every: u8,
}

impl QueryPlan {
    pub fn from_query(query: &[f32], dims: usize) -> Self {
        Self::from_query_codec(
            query,
            dims,
            PrefixCodec::MinMax4,
            MidCodec::Rabitq,
            None,
            None,
        )
    }

    pub fn from_query_eden(query: &[f32], dims: usize, fit: &EdenFit) -> Self {
        Self::from_query_codec(
            query,
            dims,
            PrefixCodec::EdenProd,
            MidCodec::Rabitq,
            Some(fit),
            None,
        )
    }

    #[cfg(feature = "ablation")]
    pub fn from_query_eden_dual(
        query: &[f32],
        dims: usize,
        prefix: &EdenFit,
        mid: &EdenFit,
    ) -> Self {
        Self::from_query_codec(
            query,
            dims,
            PrefixCodec::EdenProd,
            MidCodec::EdenB1,
            Some(prefix),
            Some(mid),
        )
    }

    pub fn from_query_codec(
        query: &[f32],
        dims: usize,
        prefix_codec: PrefixCodec,
        mid_codec: MidCodec,
        eden: Option<&EdenFit>,
        eden_mid: Option<&EdenFit>,
    ) -> Self {
        assert_eq!(query.len(), dims);
        assert!(dims >= MRL_PREFIX_DIMS + RABITQ_DIMS);
        if prefix_codec == PrefixCodec::EdenProd {
            let fit = eden.expect("EdenProd requires EdenFit");
            assert_eq!(fit.dim, MRL_PREFIX_DIMS);
            assert_eq!(fit.bits, 4);
        }
        #[cfg(feature = "ablation")]
        if mid_codec == MidCodec::EdenB1 {
            let mf = eden_mid.expect("EdenB1 mid requires EdenFit");
            assert_eq!(mf.dim, RABITQ_DIMS);
            assert_eq!(mf.bits, 1);
        }
        #[cfg(not(feature = "ablation"))]
        let _ = eden_mid;

        let mut prefix = [0.0f32; MRL_PREFIX_DIMS];
        prefix.copy_from_slice(&query[..MRL_PREFIX_DIMS]);

        let mut bit_weight_msb = [0.0f32; MRL_PREFIX_DIMS];
        let mut prefix_sum = 0.0f32;
        for d in 0..MRL_PREFIX_DIMS {
            let q = prefix[d];
            prefix_sum += q;
            bit_weight_msb[d] = q * 8.0;
        }

        let mut eden_q_rot = [0.0f32; MRL_PREFIX_DIMS];
        let mut eden_mean_ip = 0.0f32;
        let mut eden_inv_sqrt_d = 1.0 / (MRL_PREFIX_DIMS as f32).sqrt();
        let mut eden_codebook = [0.0f32; 16];
        let mut eden_l0_weights = [0.0f32; MRL_PREFIX_DIMS];
        let mut eden_l0_base = 0.0f32;
        let mut eden_lut_u8 = [[0u8; 16]; MRL_PREFIX_DIMS];
        let mut lut_scale = 0.0f32;
        let mut lut_bias = 0.0f32;
        let mut has_quant_lut = false;
        let mut lut_flush_every = 1u8;
        if let Some(fit) = eden {
            let rot = rotate_query(fit, query);
            eden_q_rot.copy_from_slice(&rot);
            for d in 0..MRL_PREFIX_DIMS {
                eden_mean_ip += query[d] * fit.mean[d];
            }
            eden_inv_sqrt_d = 1.0 / (fit.dim as f32).sqrt();
            let cb = lloyd_max_normal(fit.bits);
            for (i, &c) in cb.iter().enumerate() {
                eden_codebook[i] = c;
            }
            // L0 ablation: map sign bit → extreme Lloyd levels (0 vs 15).
            let c0 = eden_codebook[0];
            let c15 = eden_codebook[15];
            for d in 0..MRL_PREFIX_DIMS {
                let q = eden_q_rot[d] * eden_inv_sqrt_d;
                eden_l0_base += c0 * q;
                eden_l0_weights[d] = (c15 - c0) * q;
            }
            if prefix_codec == PrefixCodec::EdenProd {
                let (lut, scale, bias) =
                    build_eden_quant_lut(&eden_q_rot, eden_inv_sqrt_d, &eden_codebook);
                eden_lut_u8 = lut;
                lut_scale = scale;
                lut_bias = bias;
                has_quant_lut = true;
                let mut lut_max = 0u8;
                for row in &eden_lut_u8 {
                    for &e in row {
                        lut_max = lut_max.max(e);
                    }
                }
                lut_flush_every = match lut_max {
                    0 => 16,
                    m => (255u8 / m).clamp(1, 16),
                };
            }
        }

        let mut eden_mid_mean_ip = 0.0f32;
        let mut eden_mid_base = 0.0f32;
        let mut eden_mid_deltas = [0.0f32; RABITQ_DIMS];
        if let Some(mf) = eden_mid {
            let mid_raw = &query[MRL_PREFIX_DIMS..MRL_PREFIX_DIMS + RABITQ_DIMS];
            let rot = rotate_query(mf, mid_raw);
            for d in 0..RABITQ_DIMS {
                eden_mid_mean_ip += mid_raw[d] * mf.mean[d];
            }
            let eden_mid_inv_sqrt_d = 1.0 / (mf.dim as f32).sqrt();
            let cb = lloyd_max_normal(1);
            let c0 = cb[0];
            let c1 = cb[1];
            for d in 0..RABITQ_DIMS {
                let q = rot[d] * eden_mid_inv_sqrt_d;
                eden_mid_base += c0 * q;
                eden_mid_deltas[d] = (c1 - c0) * q;
            }
        }

        let mid = &query[MRL_PREFIX_DIMS..MRL_PREFIX_DIMS + RABITQ_DIMS];
        let rabitq_q = rotate_mid_band(mid);
        let rabitq_scale = rabitq_bit_scale();

        let mut rabitq_weights2 = [0.0f32; RABITQ_DIMS];
        let mut rabitq_base = 0.0f32;
        for d in 0..RABITQ_DIMS {
            let pos = rabitq_q[d] * rabitq_scale;
            rabitq_base -= pos;
            rabitq_weights2[d] = 2.0 * pos;
        }

        let mut q_tail_sq = 0.0f32;
        for &x in &query[TAIL_START..] {
            q_tail_sq += x * x;
        }
        let q_tail_norm = q_tail_sq.sqrt();

        let mut q_mid_sq = 0.0f32;
        for i in 0..RABITQ_DIMS {
            q_mid_sq += query[MRL_PREFIX_DIMS + i].powi(2);
        }
        let q_mid_norm = q_mid_sq.sqrt();
        let q_after_prefix = (q_mid_sq + q_tail_sq).sqrt();

        let has_tail_fold = dims > TAIL_START;
        let tail_fold_q = if has_tail_fold {
            rotate_tail_fold(query)
        } else {
            [0.0f32; TAIL_FOLD_DIMS]
        };
        let tail_fold_scale = tail_fold_bit_scale();
        let mut tail_fold_weights2 = [0.0f32; TAIL_FOLD_DIMS];
        let mut tail_fold_base = 0.0f32;
        let mut s4_abs_budget = 0.0f32;
        if has_tail_fold {
            for d in 0..TAIL_FOLD_DIMS {
                let pos = tail_fold_q[d] * tail_fold_scale;
                tail_fold_base -= pos;
                tail_fold_weights2[d] = 2.0 * pos;
                s4_abs_budget += pos.abs();
            }
        }

        Self {
            dims,
            prefix_codec,
            mid_codec,
            prefix,
            bit_weight_msb,
            rabitq_weights2,
            rabitq_base,
            tail_fold_weights2,
            tail_fold_base,
            has_tail_fold,
            q_tail_norm,
            q_mid_norm,
            q_after_prefix,
            q_after_s1: q_tail_norm,
            s4_abs_budget,
            prefix_sum,
            eden_q_rot,
            eden_mean_ip,
            eden_inv_sqrt_d,
            eden_codebook,
            eden_mid_mean_ip,
            eden_mid_base,
            eden_mid_deltas,
            eden_l0_weights,
            eden_l0_base,
            eden_lut_u8,
            lut_scale,
            lut_bias,
            has_quant_lut,
            lut_flush_every,
        }
    }
}

/// Build a 1 KiB quantized LUT: `round((codebook[level]*weight − bias) / scale)`.
///
/// Full `0..=255` range minimizes affine error. The AVX2 kernel widens u8→u16
/// every dimension (and also flushes a ≤16-dim u8 partial when entries are small
/// enough that `16 * max_entry ≤ 255`).
fn build_eden_quant_lut(
    eden_q_rot: &[f32; MRL_PREFIX_DIMS],
    inv_sqrt_d: f32,
    codebook: &[f32; 16],
) -> ([[u8; 16]; MRL_PREFIX_DIMS], f32, f32) {
    let mut vals = [[0.0f32; 16]; MRL_PREFIX_DIMS];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for d in 0..MRL_PREFIX_DIMS {
        let w = eden_q_rot[d] * inv_sqrt_d;
        for level in 0..16 {
            let v = codebook[level] * w;
            vals[d][level] = v;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let range = (max_v - min_v).max(1e-12);
    let scale = range / 255.0;
    let bias = min_v;
    let mut lut = [[0u8; 16]; MRL_PREFIX_DIMS];
    for d in 0..MRL_PREFIX_DIMS {
        for level in 0..16 {
            let q = ((vals[d][level] - bias) / scale).round().clamp(0.0, 255.0);
            lut[d][level] = q as u8;
        }
    }
    (lut, scale, bias)
}

/// Optional aggregate counters for diagnosing prune effectiveness.
#[derive(Debug, Clone, Default)]
pub struct ScanStats {
    pub blocks: u64,
    pub active_vecs: u64,
    pub after_prefix: u64,
    pub after_s1: u64,
    pub after_s4_budget: u64,
    pub pushed: u64,
}

impl ScanStats {
    pub fn merge(&mut self, other: &ScanStats) {
        self.blocks += other.blocks;
        self.active_vecs += other.active_vecs;
        self.after_prefix += other.after_prefix;
        self.after_s1 += other.after_s1;
        self.after_s4_budget += other.after_s4_budget;
        self.pushed += other.pushed;
    }

    pub fn print_summary(&self) {
        let a = self.active_vecs.max(1) as f64;
        println!(
            "scan-stats: blocks={} active={}  keep_prefix={:.2}%  keep_s1={:.2}%  keep_s4bud={:.2}%  pushed={:.2}%",
            self.blocks,
            self.active_vecs,
            100.0 * self.after_prefix as f64 / a,
            100.0 * self.after_s1 as f64 / a,
            100.0 * self.after_s4_budget as f64 / a,
            100.0 * self.pushed as f64 / a,
        );
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScoredHit {
    pub id: VectorId,
    /// Full sketch score (prefix + mid + optional S4) used for shortlist ranking.
    pub score: f32,
    /// Stage-1 MRL prefix IP only (dims `0..64`) for residual Stage-2 fusion.
    pub prefix_ip: f32,
}

/// Fixed-capacity top-K tracker as a binary min-heap (`heap[0]` = threshold).
///
/// Cherry-picked from archived `exp/02a` for Exp03b IVF shortlist audit
/// (no LUT / hoisted prefix / SoA — heap only).
#[derive(Debug, Clone)]
pub struct Shortlist {
    capacity: usize,
    heap: Vec<ScoredHit>,
    floor_tau: f32,
}

impl Shortlist {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            heap: Vec::with_capacity(capacity),
            floor_tau: f32::NEG_INFINITY,
        }
    }

    pub fn with_floor(capacity: usize, floor_tau: f32) -> Self {
        Self {
            capacity: capacity.max(1),
            heap: Vec::with_capacity(capacity),
            floor_tau,
        }
    }

    #[inline]
    pub fn threshold(&self) -> f32 {
        if self.heap.len() < self.capacity {
            self.floor_tau
        } else {
            self.heap[0].score.max(self.floor_tau)
        }
    }

    /// Raise the rejection floor (IVF multi-slice / shared-τ probing).
    #[inline]
    pub fn raise_floor(&mut self, floor: f32) {
        if floor > self.floor_tau {
            self.floor_tau = floor;
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn push(&mut self, hit: ScoredHit) {
        if hit.score < self.floor_tau {
            return;
        }
        if self.heap.len() < self.capacity {
            self.heap.push(hit);
            let mut i = self.heap.len() - 1;
            while i > 0 {
                let parent = (i - 1) / 2;
                if self.heap[i].score >= self.heap[parent].score {
                    break;
                }
                self.heap.swap(i, parent);
                i = parent;
            }
            return;
        }
        if hit.score > self.heap[0].score {
            self.heap[0] = hit;
            self.sift_down(0);
        }
    }

    #[inline]
    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        loop {
            let left = 2 * i + 1;
            let right = left + 1;
            let mut smallest = i;
            if left < n && self.heap[left].score < self.heap[smallest].score {
                smallest = left;
            }
            if right < n && self.heap[right].score < self.heap[smallest].score {
                smallest = right;
            }
            if smallest == i {
                break;
            }
            self.heap.swap(i, smallest);
            i = smallest;
        }
    }

    pub fn merge(&mut self, other: &Shortlist) {
        for &hit in &other.heap {
            self.push(hit);
        }
    }

    pub fn into_sorted(mut self) -> Vec<ScoredHit> {
        // `total_cmp` is NaN-safe (unlike `partial_cmp(...).unwrap()`).
        self.heap.sort_by(|a, b| b.score.total_cmp(&a.score));
        self.heap
    }

    pub fn len(&self) -> usize {
        self.heap.len()
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}

/// Accumulate one transposed bitplane into parallel scores for live slots.
#[inline]
fn accum_plane(plane: u64, live: u64, weight: f32, scores: &mut [f32; VECTORS_PER_BLOCK]) {
    if weight == 0.0 {
        return;
    }
    let mut bits = plane & live;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        scores[v] += weight;
        bits &= bits - 1;
    }
}

/// SWAR 4-bit nibble unpack mask (selects 1 bit per byte across 8 bytes).
const SWAR_M8: u64 = 0x0101_0101_0101_0101;

/// Per-block mutable state shared across composable scan stages.
#[derive(Clone, Debug)]
pub struct BlockScanState {
    pub scores: [f32; VECTORS_PER_BLOCK],
    /// Prefix-only IP captured after [`stage_prefix_ip_and_cs_split`].
    pub prefix_ips: [f32; VECTORS_PER_BLOCK],
    pub survivors: u64,
    pub mid_n: [f32; VECTORS_PER_BLOCK],
    pub high_n: [f32; VECTORS_PER_BLOCK],
    pub active: u64,
}

impl BlockScanState {
    pub fn new(active: u64) -> Self {
        Self {
            scores: [0.0; VECTORS_PER_BLOCK],
            prefix_ips: [0.0; VECTORS_PER_BLOCK],
            survivors: 0,
            mid_n: [0.0; VECTORS_PER_BLOCK],
            high_n: [0.0; VECTORS_PER_BLOCK],
            active,
        }
    }

    /// Snapshot current `scores` into `prefix_ips` (call right after prefix stage).
    #[inline]
    pub fn capture_prefix_ips(&mut self) {
        self.prefix_ips = self.scores;
    }
}

/// Immutable inputs for one block scan (stages borrow this).
#[derive(Clone, Copy, Debug)]
pub struct BlockScanCtx<'a> {
    pub block: &'a PaxBlock64,
    pub plan: &'a QueryPlan,
    pub scan: ScanConfig,
    pub tau: f32,
    pub alpha: f32,
}

/// Stage: SWAR / AVX2 FastScan 4-bit prefix IP + split residual CS prune.
///
/// `ub = prefix_ip + α (‖q_mid‖ ‖x_mid‖ + ‖q_tail‖ ‖x_tail‖)`.
pub fn stage_prefix_ip_and_cs_split(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let use_eden = ctx.plan.prefix_codec == PrefixCodec::EdenProd;
    if use_eden
        && ctx.plan.has_quant_lut
        && !force_scalar_prefix()
        && avx2_prefix_fastscan_available()
    {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: gated by `is_x86_feature_detected!("avx2")`.
            unsafe {
                stage_prefix_ip_fastscan_avx2(ctx, state);
            }
            return;
        }
    }
    stage_prefix_ip_and_cs_split_scalar(ctx, state);
}

/// Portable f32 SWAR Eden / MinMax4 prefix path (reference + non-AVX2 fallback).
pub fn stage_prefix_ip_and_cs_split_scalar(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let use_eden = ctx.plan.prefix_codec == PrefixCodec::EdenProd;
    let mut acc = [[0.0f32; 8]; 8];
    for d in 0..MRL_PREFIX_DIMS {
        let weight = if use_eden {
            ctx.plan.eden_q_rot[d] * ctx.plan.eden_inv_sqrt_d
        } else {
            ctx.plan.prefix[d]
        };
        if weight == 0.0 {
            continue;
        }
        let b0 = ctx.block.stratum5_lsb.dim_bits[d];
        let b1 = ctx.block.stratum3_msb2.dim_bits[d];
        let b2 = ctx.block.stratum2_msb1.dim_bits[d];
        let b3 = ctx.block.stratum0_sign.dim_bits[d];

        for s in 0..8 {
            let packed = ((b0 >> s) & SWAR_M8)
                | (((b1 >> s) & SWAR_M8) << 1)
                | (((b2 >> s) & SWAR_M8) << 2)
                | (((b3 >> s) & SWAR_M8) << 3);
            let bytes = packed.to_le_bytes();
            if use_eden {
                for k in 0..8 {
                    let level = bytes[k] as usize;
                    acc[s][k] += ctx.plan.eden_codebook[level] * weight;
                }
            } else {
                for k in 0..8 {
                    acc[s][k] += (bytes[k] as f32) * weight;
                }
            }
        }
    }

    finish_prefix_cs_from_code_dots(ctx, state, use_eden, |v| acc[v & 7][v >> 3]);
}

/// Quantized-LUT scalar reference (same affine math as AVX2 FastScan).
pub fn eden_prefix_code_dots_from_quant_lut(
    block: &PaxBlock64,
    plan: &QueryPlan,
) -> [f32; VECTORS_PER_BLOCK] {
    debug_assert!(plan.has_quant_lut);
    let mut sums = [0u16; VECTORS_PER_BLOCK];
    for d in 0..MRL_PREFIX_DIMS {
        let lut = &plan.eden_lut_u8[d];
        let b0 = block.stratum5_lsb.dim_bits[d];
        let b1 = block.stratum3_msb2.dim_bits[d];
        let b2 = block.stratum2_msb1.dim_bits[d];
        let b3 = block.stratum0_sign.dim_bits[d];
        for v in 0..VECTORS_PER_BLOCK {
            let level = (((b0 >> v) & 1)
                | (((b1 >> v) & 1) << 1)
                | (((b2 >> v) & 1) << 2)
                | (((b3 >> v) & 1) << 3)) as usize;
            sums[v] = sums[v].wrapping_add(u16::from(lut[level]));
        }
    }
    let bias_term = plan.lut_bias * (MRL_PREFIX_DIMS as f32);
    let mut out = [0.0f32; VECTORS_PER_BLOCK];
    for v in 0..VECTORS_PER_BLOCK {
        out[v] = plan.lut_scale * (sums[v] as f32) + bias_term;
    }
    out
}

#[inline]
fn finish_prefix_cs_from_code_dots(
    ctx: &BlockScanCtx<'_>,
    state: &mut BlockScanState,
    use_eden: bool,
    mut code_dot_at: impl FnMut(usize) -> f32,
) {
    let mut survivors = 0u64;
    for v in 0..VECTORS_PER_BLOCK {
        let bit = 1u64 << v;
        if state.active & bit == 0 {
            continue;
        }
        state.mid_n[v] = ctx.block.meta[v].mid_norm_f32().max(1e-6);
        state.high_n[v] = ctx.block.meta[v].high_tail_norm_f32().max(0.0);
        let scale = ctx.block.meta[v].scale_f32();
        let code_dot_v = code_dot_at(v);
        let prefix_ip = if use_eden {
            // meta.scale holds α = ‖x−μ‖·S; offset unused.
            ctx.plan.eden_mean_ip + scale * code_dot_v
        } else {
            let offset = ctx.block.meta[v].offset_f32();
            code_dot_v * scale + offset * ctx.plan.prefix_sum
        };
        state.scores[v] = prefix_ip;

        let ub = prefix_ip
            + ctx.alpha
                * (ctx.plan.q_mid_norm * state.mid_n[v] + ctx.plan.q_tail_norm * state.high_n[v]);
        if ub >= ctx.tau {
            survivors |= bit;
        }
    }
    state.survivors = survivors;
}

/// Pack 8 consecutive vectors' 4-bit codes into 8 bytes via BMI2 `pdep`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pack_codes8_pdep(b0: u64, b1: u64, b2: u64, b3: u64) -> u64 {
    use std::arch::x86_64::_pdep_u64;
    _pdep_u64(b0, 0x0101_0101_0101_0101)
        | _pdep_u64(b1, 0x0202_0202_0202_0202)
        | _pdep_u64(b2, 0x0404_0404_0404_0404)
        | _pdep_u64(b3, 0x0808_0808_0808_0808)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "bmi2", enable = "fma")]
unsafe fn stage_prefix_ip_fastscan_avx2(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    use std::arch::x86_64::*;

    let plan = ctx.plan;
    let block = ctx.block;
    // Four groups of 16 vectors → 16×u16 accumulators.
    let mut acc = [
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
    ];
    // u8 partials: flush to u16 every `lut_flush_every` dims (≤16).
    let flush_every = plan.lut_flush_every.max(1) as usize;
    let mut partial = [_mm256_setzero_si256(); 2];
    let mut dims_in_partial = 0usize;

    for d in 0..MRL_PREFIX_DIMS {
        let lut128 = _mm_loadu_si128(plan.eden_lut_u8[d].as_ptr() as *const __m128i);
        let lut256 = _mm256_broadcastsi128_si256(lut128);

        let b0 = block.stratum5_lsb.dim_bits[d];
        let b1 = block.stratum3_msb2.dim_bits[d];
        let b2 = block.stratum2_msb1.dim_bits[d];
        let b3 = block.stratum0_sign.dim_bits[d];

        // Pack 32+32 codes with BMI2 into registers (no stack bounce), then `vpshufb`.
        let pack32 = |base: u32| {
            let c0 = pack_codes8_pdep(
                (b0 >> base) & 0xff,
                (b1 >> base) & 0xff,
                (b2 >> base) & 0xff,
                (b3 >> base) & 0xff,
            );
            let c1 = pack_codes8_pdep(
                (b0 >> (base + 8)) & 0xff,
                (b1 >> (base + 8)) & 0xff,
                (b2 >> (base + 8)) & 0xff,
                (b3 >> (base + 8)) & 0xff,
            );
            let c2 = pack_codes8_pdep(
                (b0 >> (base + 16)) & 0xff,
                (b1 >> (base + 16)) & 0xff,
                (b2 >> (base + 16)) & 0xff,
                (b3 >> (base + 16)) & 0xff,
            );
            let c3 = pack_codes8_pdep(
                (b0 >> (base + 24)) & 0xff,
                (b1 >> (base + 24)) & 0xff,
                (b2 >> (base + 24)) & 0xff,
                (b3 >> (base + 24)) & 0xff,
            );
            _mm256_set_epi64x(c3 as i64, c2 as i64, c1 as i64, c0 as i64)
        };
        let looked0 = _mm256_shuffle_epi8(lut256, pack32(0));
        let looked1 = _mm256_shuffle_epi8(lut256, pack32(32));
        partial[0] = _mm256_add_epi8(partial[0], looked0);
        partial[1] = _mm256_add_epi8(partial[1], looked1);
        dims_in_partial += 1;
        if dims_in_partial >= flush_every {
            for half in 0..2 {
                let looked = partial[half];
                let lo128 = _mm256_castsi256_si128(looked);
                let hi128 = _mm256_extracti128_si256::<1>(looked);
                let g0 = half * 2;
                acc[g0] = _mm256_add_epi16(acc[g0], _mm256_cvtepu8_epi16(lo128));
                acc[g0 + 1] = _mm256_add_epi16(acc[g0 + 1], _mm256_cvtepu8_epi16(hi128));
                partial[half] = _mm256_setzero_si256();
            }
            dims_in_partial = 0;
        }
    }
    if dims_in_partial > 0 {
        for half in 0..2 {
            let looked = partial[half];
            let lo128 = _mm256_castsi256_si128(looked);
            let hi128 = _mm256_extracti128_si256::<1>(looked);
            let g0 = half * 2;
            acc[g0] = _mm256_add_epi16(acc[g0], _mm256_cvtepu8_epi16(lo128));
            acc[g0 + 1] = _mm256_add_epi16(acc[g0 + 1], _mm256_cvtepu8_epi16(hi128));
        }
    }

    let mut sums = [0u16; VECTORS_PER_BLOCK];
    for g in 0..4 {
        _mm256_storeu_si256(sums.as_mut_ptr().add(g * 16) as *mut __m256i, acc[g]);
    }

    // Dequantize 64 sums once per block, then CS prune.
    let bias_term = _mm256_set1_ps(plan.lut_bias * (MRL_PREFIX_DIMS as f32));
    let scale_ps = _mm256_set1_ps(plan.lut_scale);
    let mut code_dots = [0.0f32; VECTORS_PER_BLOCK];
    for g in 0..8 {
        let base = g * 8;
        let u16s = [
            i32::from(sums[base]),
            i32::from(sums[base + 1]),
            i32::from(sums[base + 2]),
            i32::from(sums[base + 3]),
            i32::from(sums[base + 4]),
            i32::from(sums[base + 5]),
            i32::from(sums[base + 6]),
            i32::from(sums[base + 7]),
        ];
        let vi = _mm256_loadu_si256(u16s.as_ptr() as *const __m256i);
        let vf = _mm256_cvtepi32_ps(vi);
        let deq = _mm256_fmadd_ps(scale_ps, vf, bias_term);
        _mm256_storeu_ps(code_dots.as_mut_ptr().add(base), deq);
    }
    finish_prefix_cs_from_code_dots(ctx, state, true, |v| code_dots[v]);
}

/// Stage: RaBitQ 1-bit mid-band IP (or EDEN b=1) for current survivors.
pub fn stage_rabitq_ip(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    #[cfg(feature = "ablation")]
    if ctx.plan.mid_codec == MidCodec::EdenB1 {
        let mut cw_dot = [ctx.plan.eden_mid_base; VECTORS_PER_BLOCK];
        for d in 0..RABITQ_DIMS {
            let mut bits = ctx.block.stratum1_rabitq.dim_bits[d] & state.survivors;
            let delta = ctx.plan.eden_mid_deltas[d];
            while bits != 0 {
                let v = bits.trailing_zeros() as usize;
                cw_dot[v] += delta;
                bits &= bits - 1;
            }
        }
        let mut s_bits = state.survivors;
        while s_bits != 0 {
            let v = s_bits.trailing_zeros() as usize;
            let mid_alpha = ctx.block.meta[v].offset_f32();
            state.scores[v] += ctx.plan.eden_mid_mean_ip + mid_alpha * cw_dot[v];
            s_bits &= s_bits - 1;
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if avx2_prefix_fastscan_available() && !force_scalar_prefix() {
        // SAFETY: gated by AVX2+FMA detection.
        unsafe {
            stage_rabitq_ip_avx2(ctx, state);
        }
        return;
    }

    stage_rabitq_ip_scalar(ctx, state);
}

fn stage_rabitq_ip_scalar(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let mut s1_dot = [ctx.plan.rabitq_base; VECTORS_PER_BLOCK];
    for d in 0..RABITQ_DIMS {
        let mut bits = ctx.block.stratum1_rabitq.dim_bits[d] & state.survivors;
        let w = ctx.plan.rabitq_weights2[d];
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            s1_dot[v] += w;
            bits &= bits - 1;
        }
    }
    let mut s_bits = state.survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s1_dot[v] * state.mid_n[v];
        s_bits &= s_bits - 1;
    }
}

/// Precomputed 8-bit → 8×i32 masks (0 / -1) for dense 1-bit plane scoring.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::large_stack_arrays)]
fn bit8_mask_table() -> &'static [[i32; 8]; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[[i32; 8]; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0i32; 8]; 256];
        for (b, row) in t.iter_mut().enumerate() {
            for bit in 0..8 {
                row[bit] = -(((b >> bit) & 1) as i32);
            }
        }
        t
    })
}

/// Dense AVX2 RaBitQ: for each dim, broadcast weight and mask-add into 8×8-lane accs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn stage_rabitq_ip_avx2(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    use std::arch::x86_64::*;

    let survivors = state.survivors;
    // Sparse survivor sets: scalar bit-scan is cheaper than dense 64-wide adds.
    if survivors.count_ones() < 16 {
        stage_rabitq_ip_scalar(ctx, state);
        return;
    }

    let masks_tbl = bit8_mask_table();
    let mut acc = [_mm256_set1_ps(ctx.plan.rabitq_base); 8];

    for d in 0..RABITQ_DIMS {
        let bits = ctx.block.stratum1_rabitq.dim_bits[d] & survivors;
        if bits == 0 {
            continue;
        }
        let w = _mm256_set1_ps(ctx.plan.rabitq_weights2[d]);
        let bit_bytes = bits.to_le_bytes();
        for g in 0..8 {
            let byte = bit_bytes[g];
            if byte == 0 {
                continue;
            }
            let masks = _mm256_loadu_si256(masks_tbl[byte as usize].as_ptr() as *const __m256i);
            let add = _mm256_and_ps(w, _mm256_castsi256_ps(masks));
            acc[g] = _mm256_add_ps(acc[g], add);
        }
    }

    let mut s1_dot = [0.0f32; VECTORS_PER_BLOCK];
    for g in 0..8 {
        _mm256_storeu_ps(s1_dot.as_mut_ptr().add(g * 8), acc[g]);
    }
    let mut s_bits = survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s1_dot[v] * state.mid_n[v];
        s_bits &= s_bits - 1;
    }
}

/// Stage: post-S1 true-residual CS prune (`dims ≥ 192`).
pub fn stage_cs_tail(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let mut survivors2 = 0u64;
    let mut check_bits = state.survivors;
    while check_bits != 0 {
        let v = check_bits.trailing_zeros() as usize;
        let ub = state.scores[v] + ctx.alpha * ctx.plan.q_after_s1 * state.high_n[v];
        if ub >= ctx.tau {
            survivors2 |= 1u64 << v;
        }
        check_bits &= check_bits - 1;
    }
    state.survivors = survivors2;
}

/// Stage: pre-S4 ranking budget prune (skip S4 bitplanes that cannot beat τ).
pub fn stage_s4_abs_budget(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    if !ctx.scan.strata_depth.includes_tail_fold() {
        return;
    }
    if !(ctx.plan.has_tail_fold && ctx.plan.s4_abs_budget > 0.0) {
        return;
    }
    let w_s4 = ctx.scan.stratum4_weight;
    let mut survivors3 = 0u64;
    let mut bits = state.survivors;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        let ub =
            state.scores[v] + ctx.alpha * state.high_n[v].max(1e-6) * w_s4 * ctx.plan.s4_abs_budget;
        if ub >= ctx.tau {
            survivors3 |= 1u64 << v;
        }
        bits &= bits - 1;
    }
    state.survivors = survivors3;
}

/// Stage: folded-tail 1-bit IP into scores for survivors.
pub fn stage_tail_fold_ip(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    if !ctx.scan.strata_depth.includes_tail_fold() {
        return;
    }
    if !ctx.plan.has_tail_fold {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if avx2_prefix_fastscan_available() && !force_scalar_prefix() {
        // SAFETY: gated by AVX2+FMA detection.
        unsafe {
            stage_tail_fold_ip_avx2(ctx, state);
        }
        return;
    }

    stage_tail_fold_ip_scalar(ctx, state);
}

fn stage_tail_fold_ip_scalar(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    let w_s4 = ctx.scan.stratum4_weight;
    let mut s4_dot = [ctx.plan.tail_fold_base; VECTORS_PER_BLOCK];
    for d in 0..TAIL_FOLD_DIMS {
        let mut bits = ctx.block.stratum4_mid.dim_bits[d] & state.survivors;
        let w = ctx.plan.tail_fold_weights2[d];
        while bits != 0 {
            let v = bits.trailing_zeros() as usize;
            s4_dot[v] += w;
            bits &= bits - 1;
        }
    }
    let mut s_bits = state.survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s4_dot[v] * state.high_n[v].max(1e-6) * w_s4;
        s_bits &= s_bits - 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn stage_tail_fold_ip_avx2(ctx: &BlockScanCtx<'_>, state: &mut BlockScanState) {
    use std::arch::x86_64::*;

    let survivors = state.survivors;
    if survivors.count_ones() < 16 {
        stage_tail_fold_ip_scalar(ctx, state);
        return;
    }

    let masks_tbl = bit8_mask_table();
    let w_s4 = ctx.scan.stratum4_weight;
    let mut acc = [_mm256_set1_ps(ctx.plan.tail_fold_base); 8];
    for d in 0..TAIL_FOLD_DIMS {
        let bits = ctx.block.stratum4_mid.dim_bits[d] & survivors;
        if bits == 0 {
            continue;
        }
        let w = _mm256_set1_ps(ctx.plan.tail_fold_weights2[d]);
        let bit_bytes = bits.to_le_bytes();
        for g in 0..8 {
            let byte = bit_bytes[g];
            if byte == 0 {
                continue;
            }
            let masks = _mm256_loadu_si256(masks_tbl[byte as usize].as_ptr() as *const __m256i);
            let add = _mm256_and_ps(w, _mm256_castsi256_ps(masks));
            acc[g] = _mm256_add_ps(acc[g], add);
        }
    }

    let mut s4_dot = [0.0f32; VECTORS_PER_BLOCK];
    for g in 0..8 {
        _mm256_storeu_ps(s4_dot.as_mut_ptr().add(g * 8), acc[g]);
    }
    let mut s_bits = survivors;
    while s_bits != 0 {
        let v = s_bits.trailing_zeros() as usize;
        state.scores[v] += s4_dot[v] * state.high_n[v].max(1e-6) * w_s4;
        s_bits &= s_bits - 1;
    }
}

fn finish_push(
    block_idx: u32,
    survivors: u64,
    scores: &[f32; VECTORS_PER_BLOCK],
    prefix_ips: &[f32; VECTORS_PER_BLOCK],
    shortlist: &mut Shortlist,
) {
    let mut bits = survivors;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        shortlist.push(ScoredHit {
            id: VectorId::new(block_idx, v as u16),
            score: scores[v],
            prefix_ip: prefix_ips[v],
        });
        bits &= bits - 1;
    }
}

/// Default Gemma@768 scan kernel: compose score + prune stages gated by [`StrataDepth`].
fn run_default_scan_kernel(
    ctx: &BlockScanCtx<'_>,
    state: &mut BlockScanState,
    stats: &mut Option<&mut ScanStats>,
) {
    stage_prefix_ip_and_cs_split(ctx, state);
    state.capture_prefix_ips();
    if let Some(s) = stats.as_deref_mut() {
        s.after_prefix += state.survivors.count_ones() as u64;
    }
    if state.survivors == 0 {
        return;
    }

    if ctx.scan.strata_depth.includes_rabitq() {
        stage_rabitq_ip(ctx, state);
        stage_cs_tail(ctx, state);
    }
    if let Some(s) = stats.as_deref_mut() {
        s.after_s1 += state.survivors.count_ones() as u64;
    }
    if state.survivors == 0 {
        return;
    }

    if ctx.scan.strata_depth.includes_tail_fold() {
        stage_s4_abs_budget(ctx, state);
        if let Some(s) = stats.as_deref_mut() {
            s.after_s4_budget += state.survivors.count_ones() as u64;
        }
        if state.survivors == 0 {
            return;
        }
        stage_tail_fold_ip(ctx, state);
    } else if let Some(s) = stats.as_deref_mut() {
        // No S4 stage: budget keep-rate == post-S1 keep-rate.
        s.after_s4_budget += state.survivors.count_ones() as u64;
    }
}

/// Scan one PaxBlock64; push survivors into `shortlist`.
pub fn scan_block(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_range: (Option<u32>, Option<u32>),
) {
    scan_block_stats(block, block_idx, plan, cfg, shortlist, time_range, None);
}

/// Like [`scan_block`], optionally accumulating prune counters into `stats`.
pub fn scan_block_stats(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_range: (Option<u32>, Option<u32>),
    mut stats: Option<&mut ScanStats>,
) {
    let (time_lo, time_hi) = time_range;
    if cfg.temporal_filter_enable {
        if let Some(lo) = time_lo {
            if block.header.max_timestamp < lo {
                return;
            }
        }
        if let Some(hi) = time_hi {
            if block.header.min_timestamp > hi {
                return;
            }
        }
    }

    let scan = cfg.scan_config();
    let tau = shortlist.threshold();
    let alpha = scan.cs_tolerance;
    let active = !block.header.tombstone_mask;
    if active == 0 {
        return;
    }
    if let Some(s) = stats.as_deref_mut() {
        s.blocks += 1;
        s.active_vecs += active.count_ones() as u64;
    }

    let mut state = BlockScanState::new(active);
    let ctx = BlockScanCtx {
        block,
        plan,
        scan,
        tau,
        alpha,
    };

    if !scan.strata_depth.includes_prefix_4bit() {
        // L0 ablation: MSB/sign plane only. EdenProd must not use MinMax affine.
        let use_eden = plan.prefix_codec == PrefixCodec::EdenProd;
        let mut code_dot = if use_eden {
            [plan.eden_l0_base; VECTORS_PER_BLOCK]
        } else {
            [0.0f32; VECTORS_PER_BLOCK]
        };
        for d in 0..MRL_PREFIX_DIMS {
            let w = if use_eden {
                plan.eden_l0_weights[d]
            } else {
                plan.bit_weight_msb[d]
            };
            accum_plane(block.stratum0_sign.dim_bits[d], active, w, &mut code_dot);
        }
        let mut survivors = 0u64;
        for v in 0..VECTORS_PER_BLOCK {
            let bit = 1u64 << v;
            if active & bit == 0 {
                continue;
            }
            let scale = block.meta[v].scale_f32();
            let prefix_ip = if use_eden {
                plan.eden_mean_ip + scale * code_dot[v]
            } else {
                let offset = block.meta[v].offset_f32();
                code_dot[v] * scale + offset * plan.prefix_sum
            };
            state.scores[v] = prefix_ip;
            state.prefix_ips[v] = prefix_ip;
            let x_rest = block.meta[v].tail_norm_f32().max(0.0);
            let ub = prefix_ip + alpha * plan.q_after_prefix * x_rest;
            if ub >= tau {
                survivors |= bit;
            }
        }
        if survivors != 0 {
            if let Some(s) = stats.as_deref_mut() {
                let n = survivors.count_ones() as u64;
                s.after_prefix += n;
                s.after_s1 += n;
                s.after_s4_budget += n;
                s.pushed += n;
            }
            finish_push(
                block_idx,
                survivors,
                &state.scores,
                &state.prefix_ips,
                shortlist,
            );
        }
        return;
    }

    run_default_scan_kernel(&ctx, &mut state, &mut stats);
    if state.survivors != 0 {
        if let Some(s) = stats {
            s.pushed += state.survivors.count_ones() as u64;
        }
        finish_push(
            block_idx,
            state.survivors,
            &state.scores,
            &state.prefix_ips,
            shortlist,
        );
    }
}

/// Scan a contiguous slice of blocks (parallelized across Rayon shards when `numa_sharding` is enabled).
pub fn scan_blocks(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
) -> Vec<ScoredHit> {
    scan_blocks_stats(blocks, plan, cfg, time_lo, time_hi, None)
}

/// Fill an existing [`Shortlist`] from a contiguous block slab (no intermediate `Vec`).
///
/// Prefer this over [`scan_blocks`] when the caller already owns a shortlist
/// (e.g. [`crate::pipeline::QueryPipeline::scan_segments_into`]).
pub fn scan_blocks_into(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
) {
    scan_blocks_into_stats(blocks, plan, cfg, shortlist, time_lo, time_hi, None);
}

/// Like [`scan_blocks`], optionally accumulating prune counters (parallel-safe).
pub fn scan_blocks_stats(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
    stats: Option<&mut ScanStats>,
) -> Vec<ScoredHit> {
    let mut shortlist = Shortlist::new(cfg.shortlist_cand);
    scan_blocks_into_stats(blocks, plan, cfg, &mut shortlist, time_lo, time_hi, stats);
    shortlist.into_sorted()
}

fn scan_blocks_into_stats(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_lo: Option<u32>,
    time_hi: Option<u32>,
    mut stats: Option<&mut ScanStats>,
) {
    if blocks.is_empty() {
        return;
    }

    const PAR_THRESHOLD: usize = 64;
    if cfg.numa_sharding && blocks.len() >= PAR_THRESHOLD {
        let want_stats = stats.is_some();
        let warmup = (cfg.shortlist_cand / VECTORS_PER_BLOCK + 1)
            .min(32)
            .min(blocks.len());
        for i in 0..warmup {
            scan_block_stats(
                &blocks[i],
                i as u32,
                plan,
                cfg,
                shortlist,
                (time_lo, time_hi),
                stats.as_deref_mut(),
            );
        }
        let rest = &blocks[warmup..];
        let shards = (rayon::current_num_threads() * 2).max(8);
        let chunk_size = rest.len().div_ceil(shards).max(16);
        let floor_tau = shortlist.threshold();
        let partials: Vec<(Shortlist, ScanStats)> = rest
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(ci, chunk)| {
                let mut local = Shortlist::with_floor(cfg.shortlist_cand, floor_tau);
                let mut local_stats = ScanStats::default();
                let base_idx = (warmup + ci * chunk_size) as u32;
                for (j, block) in chunk.iter().enumerate() {
                    if let Some(next) = chunk.get(j + 1) {
                        prefetch_block(next);
                    }
                    let st = if want_stats {
                        Some(&mut local_stats)
                    } else {
                        None
                    };
                    scan_block_stats(
                        block,
                        base_idx + j as u32,
                        plan,
                        cfg,
                        &mut local,
                        (time_lo, time_hi),
                        st,
                    );
                }
                (local, local_stats)
            })
            .collect();

        for (p, st) in &partials {
            shortlist.merge(p);
            if let Some(s) = stats.as_deref_mut() {
                s.merge(st);
            }
        }
        return;
    }

    for (i, block) in blocks.iter().enumerate() {
        if let Some(next) = blocks.get(i + 1) {
            prefetch_block(next);
        }
        scan_block_stats(
            block,
            i as u32,
            plan,
            cfg,
            shortlist,
            (time_lo, time_hi),
            stats.as_deref_mut(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::{encode_block, encode_block_with_fit};
    use crate::StrataDepth;
    use std::collections::HashSet;

    fn l2_normalize(v: &mut [f32]) {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in v.iter_mut() {
            *x /= n;
        }
    }

    fn synth_rows(seed: u32, n: usize, dims: usize) -> Vec<Vec<f32>> {
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut v = vec![0.0f32; dims];
            for d in 0..dims {
                let x = ((seed
                    .wrapping_mul(1103515245)
                    .wrapping_add(12345)
                    .wrapping_add((i as u32).wrapping_mul(9973))
                    .wrapping_add((d as u32).wrapping_mul(7919)))
                    % 10_007) as f32
                    / 5003.5
                    - 1.0;
                v[d] = x;
            }
            l2_normalize(&mut v);
            rows.push(v);
        }
        rows
    }

    fn synth_block(seed: u32, n: usize, dims: usize) -> (PaxBlock64, Vec<Vec<f32>>) {
        let rows = synth_rows(seed, n, dims);
        let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
        let ts: Vec<u32> = (0..n as u32).collect();
        let src: Vec<u32> = vec![1; n];
        let block = encode_block(&refs, &ts, &src, dims);
        (block, rows)
    }

    #[test]
    fn default_kernel_stages_narrow_monotonically() {
        let dims = 768;
        let (block, rows) = synth_block(42, 64, dims);
        let plan = QueryPlan::from_query(&rows[0], dims);
        let cfg = EngineConfig::default();
        let tau = -1.0f32; // keep almost everything so stages still run
        let mut state = BlockScanState::new(!block.header.tombstone_mask);
        let ctx = BlockScanCtx {
            block: &block,
            plan: &plan,
            scan: cfg.scan_config(),
            tau,
            alpha: cfg.cs_tolerance,
        };

        stage_prefix_ip_and_cs_split(&ctx, &mut state);
        let after_prefix = state.survivors.count_ones();
        assert!(after_prefix > 0);

        stage_rabitq_ip(&ctx, &mut state);
        stage_cs_tail(&ctx, &mut state);
        let after_s1 = state.survivors.count_ones();
        assert!(after_s1 <= after_prefix);

        let before_s4 = state.survivors;
        stage_s4_abs_budget(&ctx, &mut state);
        assert_eq!(state.survivors & !before_s4, 0); // only narrows
        let after_budget = state.survivors.count_ones();
        assert!(after_budget <= after_s1);

        stage_tail_fold_ip(&ctx, &mut state);
        assert!(state.survivors.count_ones() > 0);
    }

    #[test]
    fn scan_blocks_deterministic_and_stats_consistent() {
        let dims = 768;
        let (block, rows) = synth_block(7, 32, dims);
        let plan = QueryPlan::from_query(&rows[3], dims);
        let cfg = EngineConfig {
            embed_dims: dims,
            shortlist_cand: 16,
            numa_sharding: false,
            ..EngineConfig::default()
        };

        let a = scan_blocks(&[block], &plan, &cfg, None, None);
        let b = scan_blocks(&[block], &plan, &cfg, None, None);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.score.to_bits(), y.score.to_bits());
        }

        let mut stats = ScanStats::default();
        let c = scan_blocks_stats(&[block], &plan, &cfg, None, None, Some(&mut stats));
        assert_eq!(a.len(), c.len());
        for (x, y) in a.iter().zip(c.iter()) {
            assert_eq!(x.id, y.id);
            assert_eq!(x.score.to_bits(), y.score.to_bits());
        }
        assert_eq!(stats.blocks, 1);
        assert!(stats.active_vecs >= 32);
        assert!(stats.after_prefix <= stats.active_vecs);
        assert!(stats.after_s1 <= stats.after_prefix);
        assert!(stats.after_s4_budget <= stats.after_s1);
        assert!(stats.pushed <= stats.after_s4_budget);
        // `pushed` counts survivors offered to the shortlist; capacity may truncate.
        assert!(c.len() <= cfg.shortlist_cand);
        assert!(c.len() as u64 <= stats.pushed);
    }

    #[test]
    fn s4_abs_budget_is_positive_for_768d_query() {
        let mut q = vec![0.0f32; 768];
        for (i, x) in q.iter_mut().enumerate() {
            *x = ((i * 17) % 101) as f32 * 0.01 - 0.5;
        }
        l2_normalize(&mut q);
        let plan = QueryPlan::from_query(&q, 768);
        assert!(plan.has_tail_fold);
        assert!(plan.s4_abs_budget > 0.0);
        assert!(plan.q_mid_norm > 0.0);
        assert!(plan.q_tail_norm > 0.0);
        assert_eq!(plan.q_after_s1, plan.q_tail_norm);
    }

    #[test]
    fn scan_blocks_into_matches_scan_blocks() {
        let dims = 768;
        let (block, rows) = synth_block(11, 64, dims);
        let plan = QueryPlan::from_query(&rows[1], dims);
        let cfg = EngineConfig {
            embed_dims: dims,
            shortlist_cand: 16,
            numa_sharding: false,
            ..EngineConfig::default()
        };

        let direct = scan_blocks(&[block], &plan, &cfg, None, None);
        let mut shortlist = Shortlist::new(cfg.shortlist_cand);
        scan_blocks_into(&[block], &plan, &cfg, &mut shortlist, None, None);
        let via_into = shortlist.into_sorted();
        assert_eq!(direct.len(), via_into.len());
        for (a, b) in direct.iter().zip(via_into.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
        assert!(!via_into.is_empty() || cfg.shortlist_cand == 0);
    }

    #[test]
    fn strata_depth_gates_s4_scores() {
        let dims = 768;
        let (block, rows) = synth_block(99, 64, dims);
        let plan = QueryPlan::from_query(&rows[0], dims);

        let cfg_full = EngineConfig {
            embed_dims: dims,
            strata_depth: StrataDepth::Full64b,
            shortlist_cand: 64,
            numa_sharding: false,
            ..EngineConfig::default()
        };

        let mut cfg_l1 = cfg_full.clone();
        cfg_l1.strata_depth = StrataDepth::L1Rabitq;

        let full = scan_blocks(&[block], &plan, &cfg_full, None, None);
        let l1 = scan_blocks(&[block], &plan, &cfg_l1, None, None);
        assert!(!full.is_empty());
        assert_eq!(full.len(), l1.len());
        // Same survivor set order may differ if scores change; at least one
        // top hit score must differ when S4 contributes.
        let full_scores: Vec<u32> = full.iter().map(|h| h.score.to_bits()).collect();
        let l1_scores: Vec<u32> = l1.iter().map(|h| h.score.to_bits()).collect();
        assert_ne!(
            full_scores, l1_scores,
            "Full64b must apply S4; L1Rabitq must skip it"
        );
    }

    #[test]
    fn avx2_fastscan_matches_scalar_within_lut_tol() {
        let dims = 768;
        let mut all_rows = Vec::new();
        let mut blocks = Vec::new();
        for seed in [1u32, 42, 99, 1234, 7777] {
            let rows = synth_rows(seed, 64, dims);
            all_rows.extend(rows.iter().cloned());
            let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
            let ts: Vec<u32> = (0..64u32).collect();
            let src = vec![1u32; 64];
            // Fit on this block alone so encode/query share the mean.
            let fit = EdenFit::fit_prefix(rows.iter().map(|r| r.as_slice()), 4, seed as u64);
            let block = encode_block_with_fit(&refs, &ts, &src, dims, Some(&fit));
            blocks.push((block, fit, rows));
        }
        let _ = all_rows;

        let mut max_err = 0.0f32;
        let mut max_lut_scale = 0.0f32;
        for (block, fit, rows) in &blocks {
            let plan = QueryPlan::from_query_eden(&rows[0], dims, fit);
            assert!(plan.has_quant_lut);
            max_lut_scale = max_lut_scale.max(plan.lut_scale);

            let lut_ref = eden_prefix_code_dots_from_quant_lut(block, &plan);

            set_force_scalar_prefix_scan(true);
            let mut state_s = BlockScanState::new(!block.header.tombstone_mask);
            let ctx = BlockScanCtx {
                block,
                plan: &plan,
                scan: EngineConfig::default().scan_config(),
                tau: f32::NEG_INFINITY,
                alpha: 1.0,
            };
            stage_prefix_ip_and_cs_split_scalar(&ctx, &mut state_s);
            set_force_scalar_prefix_scan(false);

            let mut state_a = BlockScanState::new(!block.header.tombstone_mask);
            stage_prefix_ip_and_cs_split(&ctx, &mut state_a);

            for v in 0..VECTORS_PER_BLOCK {
                if block.is_tombstoned(v) {
                    continue;
                }
                let scale = block.meta[v].scale_f32();
                let code_s = (state_s.scores[v] - plan.eden_mean_ip) / scale.max(1e-12);
                let err_lut = (lut_ref[v] - code_s).abs();
                max_err = max_err.max(err_lut);

                if avx2_prefix_fastscan_available() {
                    // AVX2 must match the integer LUT reference bit-exactly on u16 sums
                    // (dequant may differ by 1 ULP in f32).
                    assert!(
                        (state_a.scores[v] - (plan.eden_mean_ip + scale * lut_ref[v])).abs()
                            < 1e-5 * (1.0 + state_a.scores[v].abs()),
                        "v={v} avx={} lut_ref_ip={}",
                        state_a.scores[v],
                        plan.eden_mean_ip + scale * lut_ref[v]
                    );
                }
            }

            // Top-K ranking by prefix score: AVX2/LUT vs scalar f32.
            let mut order_s: Vec<usize> = (0..VECTORS_PER_BLOCK)
                .filter(|&v| !block.is_tombstoned(v))
                .collect();
            let mut order_a = order_s.clone();
            order_s.sort_by(|&a, &b| state_s.scores[b].total_cmp(&state_s.scores[a]));
            order_a.sort_by(|&a, &b| state_a.scores[b].total_cmp(&state_a.scores[a]));
            let k = 16;
            let set_s: HashSet<usize> = order_s.iter().take(k).copied().collect();
            let set_a: HashSet<usize> = order_a.iter().take(k).copied().collect();
            let inter = set_s.intersection(&set_a).count();
            assert!(
                inter >= k - 1,
                "top-{k} ranking drift too high: overlap={inter} (scalar vs fastscan/lut)"
            );
        }

        // Worst-case per-dim quant error ≤ 0.5·scale → 64 dims ≤ 32·scale
        // (LUT quantized to 0..=15 so u8 can hold 16-dim partials).
        let tol = max_lut_scale * 32.0 + 1e-4;
        assert!(
            max_err <= tol,
            "max |lut−f32| code_dot err {max_err} exceeds tol {tol} (scale={max_lut_scale})"
        );
    }
}
