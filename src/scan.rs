//! Vertical bitplane scan (v1) and branchless full-block SIMD FastScan (v2).
//!
//! Scoring reconstructs an approximate inner product from the **full** 4-bit
//! MRL prefix (strata 0/2/3/5) plus a scaled RaBitQ mid-band (stratum 1) and
//! folded tail (stratum 4).
//!
//! - **v2 `PaxBlock64` (`BLOCK_FLAG_V2_FASTSCAN`, production default):** branchless
//!   full-block SIMD FastScan via 1 KiB nibble LUTs (`vpshufb` on x86_64 AVX2,
//!   `vqtbl1q_u8` on aarch64 NEON, portable scalar fallback). Evaluates all active
//!   vectors without per-stage CS/S4 pruning (`cs_tolerance` applies only to v1).
//! - **v1 `PaxBlock64` (legacy):** progressive bitplane strata with Cauchy–Schwarz
//!   and S4 abs-budget pruning.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::block::BLOCK_BYTES;
use crate::block::{
    PaxBlock64, VectorId, MRL_PREFIX_DIMS, RABITQ_DIMS, TAIL_FOLD_DIMS, TAIL_START,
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
///
/// Resolved once per process via [`std::sync::OnceLock`] to avoid repeated CPUID
/// / feature-bit checks inside per-block scan loops.
#[inline]
pub fn avx2_prefix_fastscan_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            // BMI2 `_pdep_u64` packs 4-bit codes; FMA dequantizes u16 sums.
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi2")
                && is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether this process can run the AVX2+F16C+FMA full-block `v2` FastScan kernel.
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_v2_fastscan_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| avx2_prefix_fastscan_available() && is_x86_feature_detected!("f16c"))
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
            // Touch header (0), meta (64), stratum0_sign (512 = header(64) + meta(448)),
            // stratum1_rabitq (1024), stratum2 (2048), stratum3 (2560), stratum4 (3072), stratum5 (3584).
            _mm_prefetch::<_MM_HINT_T0>(p);
            _mm_prefetch::<_MM_HINT_T0>(p.add(64));
            _mm_prefetch::<_MM_HINT_T0>(p.add(512));
            _mm_prefetch::<_MM_HINT_T0>(p.add(1024));
            _mm_prefetch::<_MM_HINT_T0>(p.add(2048));
            _mm_prefetch::<_MM_HINT_T0>(p.add(2560));
            _mm_prefetch::<_MM_HINT_T0>(p.add(3072));
            _mm_prefetch::<_MM_HINT_T0>(p.add(3584));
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
    /// `‖q[192:]‖₂` — high-dim tail only (post-S1 residual).
    pub q_tail_norm: f32,
    /// `‖q[64..192]‖₂` — mid-band energy for split residual CS.
    pub q_mid_norm: f32,
    /// `‖q[64:]‖₂` — remainder after leading 64 dims (loose single-term CS).
    pub q_after_prefix: f32,
    /// Alias of `q_tail_norm` (post-S1 residual energy).
    pub q_after_s1: f32,
    /// `Σ_d |tail_fold_q[d] · bit_scale|` — max `|s4_dot|` over bit assignments.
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
    /// Quantized 16-entry LUT per 4-dim RaBitQ group (`32 × 16 = 512 B`, L1-resident).
    pub rabitq_lut_u8: [[u8; 16]; RABITQ_DIMS / 4],
    pub rabitq_lut_scale: f32,
    pub rabitq_lut_bias: f32,
    pub rabitq_lut_flush_every: u8,
    /// Quantized 16-entry LUT per 4-dim folded-tail group (`16 × 16 = 256 B`, L1-resident).
    pub tail_lut_u8: [[u8; 16]; TAIL_FOLD_DIMS / 4],
    pub tail_lut_scale: f32,
    pub tail_lut_bias: f32,
    pub tail_lut_flush_every: u8,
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

        let (rabitq_lut_u8, rabitq_lut_scale, rabitq_lut_bias, rabitq_lut_flush_every) =
            build_4dim_quant_lut::<{ RABITQ_DIMS / 4 }>(&rabitq_weights2, 63);
        let (tail_lut_u8, tail_lut_scale, tail_lut_bias, tail_lut_flush_every) =
            build_4dim_quant_lut::<{ TAIL_FOLD_DIMS / 4 }>(&tail_fold_weights2, 63);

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
            rabitq_lut_u8,
            rabitq_lut_scale,
            rabitq_lut_bias,
            rabitq_lut_flush_every,
            tail_lut_u8,
            tail_lut_scale,
            tail_lut_bias,
            tail_lut_flush_every,
        }
    }
}

/// Build a 1 KiB quantized LUT: `round((codebook[level]*weight − bias) / scale)`.
///
/// Quantized to `0..=63` so 4 consecutive dims accumulate in `u8` (`4 * 63 = 252 ≤ 255`)
/// before a single `u8 → u16` widen (4× fewer widenings, <0.1% dot-product RMSE over 64 dims).
fn build_eden_quant_lut(
    eden_q_rot: &[f32; MRL_PREFIX_DIMS],
    inv_sqrt_d: f32,
    codebook: &[f32; 16],
) -> ([[u8; 16]; MRL_PREFIX_DIMS], f32, f32) {
    const MAX_Q: f32 = 63.0;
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
    let scale = range / MAX_Q;
    let bias = min_v;
    let mut lut = [[0u8; 16]; MRL_PREFIX_DIMS];
    for d in 0..MRL_PREFIX_DIMS {
        for level in 0..16 {
            let q = ((vals[d][level] - bias) / scale).round().clamp(0.0, MAX_Q);
            lut[d][level] = q as u8;
        }
    }
    (lut, scale, bias)
}

/// Build `G` quantized 16-entry LUTs for `4 * G` 1-bit weights grouped 4 dims at a time.
///
/// Entry `p ∈ 0..16` encodes `Σ_{b=0..4} ((p >> b) & 1) * weights[4*g + b]`.
fn build_4dim_quant_lut<const G: usize>(
    weights: &[f32],
    max_q: u8,
) -> ([[u8; 16]; G], f32, f32, u8) {
    debug_assert_eq!(weights.len(), G * 4);
    let mut vals = [[0.0f32; 16]; G];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for g in 0..G {
        let w0 = weights[g * 4];
        let w1 = weights[g * 4 + 1];
        let w2 = weights[g * 4 + 2];
        let w3 = weights[g * 4 + 3];
        for p in 0..16usize {
            let mut s = 0.0f32;
            if p & 1 != 0 {
                s += w0;
            }
            if p & 2 != 0 {
                s += w1;
            }
            if p & 4 != 0 {
                s += w2;
            }
            if p & 8 != 0 {
                s += w3;
            }
            vals[g][p] = s;
            min_v = min_v.min(s);
            max_v = max_v.max(s);
        }
    }
    let range = (max_v - min_v).max(1e-12);
    let scale = range / (max_q as f32);
    let bias = min_v;
    let mut lut = [[0u8; 16]; G];
    let mut actual_max = 0u8;
    for g in 0..G {
        for p in 0..16 {
            let q = ((vals[g][p] - bias) / scale)
                .round()
                .clamp(0.0, max_q as f32) as u8;
            lut[g][p] = q;
            actual_max = actual_max.max(q);
        }
    }
    let flush_every = match actual_max {
        0 => 16,
        m => (255u8 / m).clamp(1, 16),
    };
    (lut, scale, bias, flush_every)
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
    flush_at: usize,
    buf: Vec<ScoredHit>,
    min_top: f32,
    floor_tau: f32,
}

impl Shortlist {
    pub fn new(capacity: usize) -> Self {
        Self::with_floor(capacity, f32::NEG_INFINITY)
    }

    pub fn with_floor(capacity: usize, floor_tau: f32) -> Self {
        let cap = capacity.max(1);
        let flush_at = cap.saturating_add(cap.clamp(64, 2048));
        Self {
            capacity: cap,
            flush_at,
            buf: Vec::with_capacity(flush_at),
            min_top: f32::NEG_INFINITY,
            floor_tau,
        }
    }

    #[inline]
    pub fn threshold(&self) -> f32 {
        self.min_top.max(self.floor_tau)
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
        if self.min_top > f32::NEG_INFINITY && hit.score <= self.min_top {
            return;
        }
        self.buf.push(hit);
        if self.buf.len() >= self.flush_at {
            self.compact();
        }
    }

    #[cold]
    #[inline(never)]
    fn compact(&mut self) {
        if self.buf.len() <= self.capacity {
            return;
        }
        let k = self.capacity - 1;
        self.buf
            .select_nth_unstable_by(k, |a, b| b.score.total_cmp(&a.score));
        self.buf.truncate(self.capacity);
        self.min_top = self.buf[k].score;
    }

    pub fn merge(&mut self, other: &Shortlist) {
        for &hit in &other.buf {
            self.push(hit);
        }
    }

    pub fn into_sorted(mut self) -> Vec<ScoredHit> {
        if self.buf.len() > self.capacity {
            self.compact();
        }
        // `total_cmp` is NaN-safe (unlike `partial_cmp(...).unwrap()`).
        self.buf.sort_by(|a, b| b.score.total_cmp(&a.score));
        self.buf
    }

    pub fn len(&self) -> usize {
        self.buf.len().min(self.capacity)
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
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
    if ctx.block.is_v2_fastscan() {
        let mut acc = [0.0f32; VECTORS_PER_BLOCK];
        for bank in 0..4 {
            let bytes = ctx.block.v2_prefix_bank(bank);
            for local_d in 0..16 {
                let d = bank * 16 + local_d;
                let weight = if use_eden {
                    ctx.plan.eden_q_rot[d] * ctx.plan.eden_inv_sqrt_d
                } else {
                    ctx.plan.prefix[d]
                };
                if weight == 0.0 {
                    continue;
                }
                let row: &[u8; 32] = bytes[local_d * 32..(local_d + 1) * 32].try_into().unwrap();
                for j in 0..32 {
                    let b = row[j];
                    let lo = (b & 0x0f) as usize;
                    let hi = (b >> 4) as usize;
                    if use_eden {
                        acc[j] += ctx.plan.eden_codebook[lo] * weight;
                        acc[j + 32] += ctx.plan.eden_codebook[hi] * weight;
                    } else {
                        acc[j] += (lo as f32) * weight;
                        acc[j + 32] += (hi as f32) * weight;
                    }
                }
            }
        }
        finish_prefix_cs_from_code_dots(ctx, state, use_eden, |v| acc[v]);
        return;
    }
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
    if block.is_v2_fastscan() {
        for bank in 0..4 {
            let bytes = block.v2_prefix_bank(bank);
            for local_d in 0..16 {
                let d = bank * 16 + local_d;
                let lut = &plan.eden_lut_u8[d];
                let row: &[u8; 32] = bytes[local_d * 32..(local_d + 1) * 32].try_into().unwrap();
                for j in 0..32 {
                    let b = row[j];
                    sums[j] = sums[j].wrapping_add(u16::from(lut[(b & 0x0f) as usize]));
                    sums[j + 32] = sums[j + 32].wrapping_add(u16::from(lut[(b >> 4) as usize]));
                }
            }
        }
    } else {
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
    if block.is_v2_fastscan() {
        for bank in 0..4 {
            let bank_bytes = block.v2_prefix_bank(bank);
            let luts = &plan.eden_lut_u8[bank * 16..(bank + 1) * 16];
            fastscan_nibble_rows_avx2(bank_bytes.as_ptr(), luts, flush_every, &mut acc);
        }
    } else {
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

/// Precomputed `sqrt(1 - (flags / 255)^2)` table so `mid_norm` avoids 64 scalar `sqrt()` per block.
#[cfg(target_arch = "x86_64")]
fn rho_cos_table() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let r = (i as f32) / 255.0;
            *slot = (1.0 - r * r).max(0.0).sqrt();
        }
        t
    })
}

/// Score `luts.len()` contiguous 32-byte nibble rows (lo nibble = vecs `0..31`, hi = vecs `32..63`)
/// via branchless unrolled-by-4 AVX2 `vpshufb` + `vpaddb`, widening to `u16` in-lane via
/// `vpand`/`vpsrlw` (avoiding Port-5 `vextracti128`/`vpmovzxbw` contention with `vpshufb`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fastscan_nibble_rows_avx2(
    rows: *const u8,
    luts: &[[u8; 16]],
    _flush_every: usize,
    acc: &mut [std::arch::x86_64::__m256i; 4],
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(luts.len() % 4, 0);
    let mask_0f = _mm256_set1_epi8(0x0f);
    let mask_00ff = _mm256_set1_epi16(0x00ff);
    let n_chunks = luts.len() / 4;

    let mut e0 = _mm256_setzero_si256();
    let mut o0 = _mm256_setzero_si256();
    let mut e1 = _mm256_setzero_si256();
    let mut o1 = _mm256_setzero_si256();

    for c in 0..n_chunks {
        let g0 = c * 4;
        let packed0 = _mm256_loadu_si256(rows.add(g0 * 32) as *const __m256i);
        let lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            luts.get_unchecked(g0).as_ptr() as *const __m128i
        ));
        let mut p0 = _mm256_shuffle_epi8(lut0, _mm256_and_si256(packed0, mask_0f));
        let mut p1 = _mm256_shuffle_epi8(
            lut0,
            _mm256_and_si256(_mm256_srli_epi16::<4>(packed0), mask_0f),
        );

        for off in 1..4 {
            let g = g0 + off;
            let packed = _mm256_loadu_si256(rows.add(g * 32) as *const __m256i);
            let lo = _mm256_and_si256(packed, mask_0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask_0f);
            let lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                luts.get_unchecked(g).as_ptr() as *const __m128i,
            ));
            p0 = _mm256_add_epi8(p0, _mm256_shuffle_epi8(lut256, lo));
            p1 = _mm256_add_epi8(p1, _mm256_shuffle_epi8(lut256, hi));
        }

        e0 = _mm256_add_epi16(e0, _mm256_and_si256(p0, mask_00ff));
        o0 = _mm256_add_epi16(o0, _mm256_srli_epi16::<8>(p0));
        e1 = _mm256_add_epi16(e1, _mm256_and_si256(p1, mask_00ff));
        o1 = _mm256_add_epi16(o1, _mm256_srli_epi16::<8>(p1));
    }

    let u0_lo = _mm256_unpacklo_epi16(e0, o0);
    let u0_hi = _mm256_unpackhi_epi16(e0, o0);
    acc[0] = _mm256_add_epi16(acc[0], _mm256_permute2x128_si256::<0x20>(u0_lo, u0_hi));
    acc[1] = _mm256_add_epi16(acc[1], _mm256_permute2x128_si256::<0x31>(u0_lo, u0_hi));

    let u1_lo = _mm256_unpacklo_epi16(e1, o1);
    let u1_hi = _mm256_unpackhi_epi16(e1, o1);
    acc[2] = _mm256_add_epi16(acc[2], _mm256_permute2x128_si256::<0x20>(u1_lo, u1_hi));
    acc[3] = _mm256_add_epi16(acc[3], _mm256_permute2x128_si256::<0x31>(u1_lo, u1_hi));
}

/// Fused v2 Full-Block AVX2 FastScan: Prefix (64 dims) + RaBitQ (32×4 dims) + Tail-fold (16×4 dims),
/// followed by 8-wide AVX2 FMA + hardware F16C score combination and `movemask` threshold filtering.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn scan_block_v2_avx2(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    active: u64,
    shortlist: &mut Shortlist,
    stats: Option<&mut ScanStats>,
) {
    use std::arch::x86_64::*;

    // 1) Prefix: 4 banks × 16 dims = 64 dims
    let mut pref_acc = [_mm256_setzero_si256(); 4];
    for bank in 0..4 {
        let bank_bytes = block.v2_prefix_bank(bank);
        let luts = &plan.eden_lut_u8[bank * 16..(bank + 1) * 16];
        fastscan_nibble_rows_avx2(bank_bytes.as_ptr(), luts, 4, &mut pref_acc);
    }

    // 2) RaBitQ: 32 groups × 4 dims = 128 dims
    let include_rabitq = scan.strata_depth.includes_rabitq();
    let mut rab_acc = [_mm256_setzero_si256(); 4];
    if include_rabitq {
        fastscan_nibble_rows_avx2(
            block.v2_rabitq_bytes().as_ptr(),
            &plan.rabitq_lut_u8,
            4,
            &mut rab_acc,
        );
    }

    // 3) Tail-fold: 16 groups × 4 dims = 64 dims
    let include_tail = scan.strata_depth.includes_tail_fold() && plan.has_tail_fold;
    let mut tail_acc = [_mm256_setzero_si256(); 4];
    if include_tail {
        fastscan_nibble_rows_avx2(
            block.v2_tail_bytes().as_ptr(),
            &plan.tail_lut_u8,
            4,
            &mut tail_acc,
        );
    }

    // 4) 8-wide AVX2 FMA + hardware F16C score combination + movemask threshold filter.
    let v_eden_mean = _mm256_set1_ps(plan.eden_mean_ip);
    let v_pref_scale = _mm256_set1_ps(plan.lut_scale);
    let v_pref_bias = _mm256_set1_ps(plan.lut_bias * (MRL_PREFIX_DIMS as f32));
    let v_rab_scale = _mm256_set1_ps(plan.rabitq_lut_scale);
    let v_rab_bias =
        _mm256_set1_ps(plan.rabitq_base + plan.rabitq_lut_bias * ((RABITQ_DIMS / 4) as f32));
    let v_tail_scale = _mm256_set1_ps(plan.tail_lut_scale);
    let v_tail_bias =
        _mm256_set1_ps(plan.tail_fold_base + plan.tail_lut_bias * ((TAIL_FOLD_DIMS / 4) as f32));
    let v_w_s4 = _mm256_set1_ps(scan.stratum4_weight);
    let v_zero = _mm256_setzero_ps();
    let v_eps = _mm256_set1_ps(1e-6);
    let v_inv255 = _mm256_set1_ps(1.0 / 255.0);
    let cos_tbl = rho_cos_table();

    let mut tau = shortlist.threshold();
    let mut v_tau = _mm256_set1_ps(tau);
    let mut pushed = 0u64;

    for g in 0..8usize {
        let active_byte = ((active >> (g * 8)) & 0xff) as u32;
        if active_byte == 0 {
            continue;
        }
        let base = g * 8;
        let acc_idx = g >> 1;
        let hi_half = (g & 1) != 0;

        let pref_128 = if hi_half {
            _mm256_extracti128_si256::<1>(pref_acc[acc_idx])
        } else {
            _mm256_castsi256_si128(pref_acc[acc_idx])
        };
        let v_pref_sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(pref_128));

        let mut sc_f16 = [0u16; 8];
        let mut tn_f16 = [0u16; 8];
        let mut rho_f = [0.0f32; 8];
        let mut cos_f = [0.0f32; 8];
        for lane in 0..8 {
            let m = block.meta[base + lane];
            sc_f16[lane] = m.scale;
            tn_f16[lane] = m.tail_norm;
            let f = m.flags;
            rho_f[lane] = f as f32;
            cos_f[lane] = *cos_tbl.get_unchecked(f as usize);
        }

        let v_scale = _mm256_cvtph_ps(_mm_loadu_si128(sc_f16.as_ptr() as *const __m128i));
        let v_code_dot = _mm256_fmadd_ps(v_pref_scale, v_pref_sum, v_pref_bias);
        let v_prefix_ip = _mm256_fmadd_ps(v_scale, v_code_dot, v_eden_mean);
        let mut v_score = v_prefix_ip;

        if include_rabitq || include_tail {
            let v_tn = _mm256_max_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(tn_f16.as_ptr() as *const __m128i)),
                v_zero,
            );
            if include_rabitq {
                let rab_128 = if hi_half {
                    _mm256_extracti128_si256::<1>(rab_acc[acc_idx])
                } else {
                    _mm256_castsi256_si128(rab_acc[acc_idx])
                };
                let v_rab_sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(rab_128));
                let v_s1_dot = _mm256_fmadd_ps(v_rab_scale, v_rab_sum, v_rab_bias);
                let v_mid_n =
                    _mm256_max_ps(_mm256_mul_ps(v_tn, _mm256_loadu_ps(cos_f.as_ptr())), v_eps);
                v_score = _mm256_fmadd_ps(v_s1_dot, v_mid_n, v_score);
            }
            if include_tail {
                let tail_128 = if hi_half {
                    _mm256_extracti128_si256::<1>(tail_acc[acc_idx])
                } else {
                    _mm256_castsi256_si128(tail_acc[acc_idx])
                };
                let v_tail_sum = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(tail_128));
                let v_s4_dot = _mm256_fmadd_ps(v_tail_scale, v_tail_sum, v_tail_bias);
                let v_rho = _mm256_mul_ps(_mm256_loadu_ps(rho_f.as_ptr()), v_inv255);
                let v_high_n = _mm256_max_ps(_mm256_mul_ps(v_tn, v_rho), v_eps);
                let v_tail_w = _mm256_mul_ps(v_high_n, v_w_s4);
                v_score = _mm256_fmadd_ps(v_s4_dot, v_tail_w, v_score);
            }
        }

        let cmp = _mm256_cmp_ps::<_CMP_GT_OQ>(v_score, v_tau);
        let mut mask = (_mm256_movemask_ps(cmp) as u32) & active_byte;
        if mask != 0 {
            let mut scores_arr = [0.0f32; 8];
            let mut pref_arr = [0.0f32; 8];
            _mm256_storeu_ps(scores_arr.as_mut_ptr(), v_score);
            _mm256_storeu_ps(pref_arr.as_mut_ptr(), v_prefix_ip);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let sc = scores_arr[lane];
                if sc > tau {
                    shortlist.push(ScoredHit {
                        id: VectorId::new(block_idx, (base + lane) as u16),
                        score: sc,
                        prefix_ip: pref_arr[lane],
                    });
                    tau = shortlist.threshold();
                    v_tau = _mm256_set1_ps(tau);
                    pushed += 1;
                }
            }
        }
    }

    if let Some(s) = stats {
        let n_active = active.count_ones() as u64;
        s.after_prefix += n_active;
        s.after_s1 += n_active;
        s.after_s4_budget += n_active;
        s.pushed += pushed;
    }
}

/// aarch64 NEON v2 Full-Block FastScan (`vqtbl1q_u8` nibble LUTs + 4-row u8 groups).
///
/// Preserves exact `<= 4`-row `u8` sum groups (`4 * 63 = 252 <= 255`) before widening
/// into `u16` via `vaddw_u8` / `vaddw_high_u8`, then dequantizes with `vfmaq_f32`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scan_block_v2_neon(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    active: u64,
    shortlist: &mut Shortlist,
    stats: Option<&mut ScanStats>,
) {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn accum_4rows_neon(
        rows_ptr: *const u8,
        luts: &[[u8; 16]],
        u16_acc: &mut [uint16x8_t; 8],
        mask0f: uint8x16_t,
    ) {
        let mut s0 = vdupq_n_u8(0); // vecs 0..16
        let mut s1 = vdupq_n_u8(0); // vecs 16..32
        let mut s2 = vdupq_n_u8(0); // vecs 32..48
        let mut s3 = vdupq_n_u8(0); // vecs 48..64
        for r in 0..4 {
            let lut = vld1q_u8(luts.get_unchecked(r).as_ptr());
            let row = rows_ptr.add(r * 32);
            let b_a = vld1q_u8(row);
            let b_b = vld1q_u8(row.add(16));
            let lo_a = vandq_u8(b_a, mask0f);
            let hi_a = vshrq_n_u8::<4>(b_a);
            let lo_b = vandq_u8(b_b, mask0f);
            let hi_b = vshrq_n_u8::<4>(b_b);
            s0 = vaddq_u8(s0, vqtbl1q_u8(lut, lo_a));
            s1 = vaddq_u8(s1, vqtbl1q_u8(lut, lo_b));
            s2 = vaddq_u8(s2, vqtbl1q_u8(lut, hi_a));
            s3 = vaddq_u8(s3, vqtbl1q_u8(lut, hi_b));
        }
        u16_acc[0] = vaddw_u8(u16_acc[0], vget_low_u8(s0));
        u16_acc[1] = vaddw_high_u8(u16_acc[1], s0);
        u16_acc[2] = vaddw_u8(u16_acc[2], vget_low_u8(s1));
        u16_acc[3] = vaddw_high_u8(u16_acc[3], s1);
        u16_acc[4] = vaddw_u8(u16_acc[4], vget_low_u8(s2));
        u16_acc[5] = vaddw_high_u8(u16_acc[5], s2);
        u16_acc[6] = vaddw_u8(u16_acc[6], vget_low_u8(s3));
        u16_acc[7] = vaddw_high_u8(u16_acc[7], s3);
    }

    #[inline(always)]
    unsafe fn dequant_u16x64(
        u16_acc: &[uint16x8_t; 8],
        scale: f32,
        bias: f32,
        out: &mut [f32; VECTORS_PER_BLOCK],
    ) {
        let vscale = vdupq_n_f32(scale);
        let vbias = vdupq_n_f32(bias);
        let dst = out.as_mut_ptr();
        for i in 0..8 {
            let v = u16_acc[i];
            let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
            let hi = vcvtq_f32_u32(vmovl_high_u16(v));
            vst1q_f32(dst.add(i * 8), vfmaq_f32(vbias, lo, vscale));
            vst1q_f32(dst.add(i * 8 + 4), vfmaq_f32(vbias, hi, vscale));
        }
    }

    let mask0f = vdupq_n_u8(0x0f);
    let zero16 = vdupq_n_u16(0);

    // 1. Prefix: 4 banks × 16 dims (4 groups of 4 rows per bank)
    let mut pref_u16 = [zero16; 8];
    for bank in 0..4 {
        let bytes = block.v2_prefix_bank(bank);
        let base_d = bank * 16;
        for grp in 0..4 {
            let row_off = grp * 4;
            accum_4rows_neon(
                bytes.as_ptr().add(row_off * 32),
                &plan.eden_lut_u8[base_d + row_off..base_d + row_off + 4],
                &mut pref_u16,
                mask0f,
            );
        }
    }
    let mut pref_code_dots = [0.0f32; VECTORS_PER_BLOCK];
    dequant_u16x64(
        &pref_u16,
        plan.lut_scale,
        plan.lut_bias * (MRL_PREFIX_DIMS as f32),
        &mut pref_code_dots,
    );

    // 2. RaBitQ: 32 groups (8 groups of 4 rows)
    let include_rabitq = scan.strata_depth.includes_rabitq();
    let mut rab_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_rabitq {
        let rbytes = block.v2_rabitq_bytes();
        let mut rab_u16 = [zero16; 8];
        for grp in 0..8 {
            let row_off = grp * 4;
            accum_4rows_neon(
                rbytes.as_ptr().add(row_off * 32),
                &plan.rabitq_lut_u8[row_off..row_off + 4],
                &mut rab_u16,
                mask0f,
            );
        }
        dequant_u16x64(
            &rab_u16,
            plan.rabitq_lut_scale,
            plan.rabitq_base + plan.rabitq_lut_bias * ((RABITQ_DIMS / 4) as f32),
            &mut rab_dots,
        );
    }

    // 3. Tail-fold: 16 groups (4 groups of 4 rows)
    let include_tail = scan.strata_depth.includes_tail_fold() && plan.has_tail_fold;
    let mut tail_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_tail {
        let tbytes = block.v2_tail_bytes();
        let mut tail_u16 = [zero16; 8];
        for grp in 0..4 {
            let row_off = grp * 4;
            accum_4rows_neon(
                tbytes.as_ptr().add(row_off * 32),
                &plan.tail_lut_u8[row_off..row_off + 4],
                &mut tail_u16,
                mask0f,
            );
        }
        dequant_u16x64(
            &tail_u16,
            plan.tail_lut_scale,
            plan.tail_fold_base + plan.tail_lut_bias * ((TAIL_FOLD_DIMS / 4) as f32),
            &mut tail_dots,
        );
    }

    let w_s4 = scan.stratum4_weight;
    let mut tau = shortlist.threshold();
    let mut pushed = 0u64;
    let mut bits = active;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        bits &= bits - 1;

        let meta = block.meta[v];
        let prefix_ip = plan.eden_mean_ip + meta.scale_f32() * pref_code_dots[v];
        let mut score = prefix_ip;
        if include_rabitq {
            score += rab_dots[v] * meta.mid_norm_f32().max(1e-6);
        }
        if include_tail {
            score += tail_dots[v] * meta.high_tail_norm_f32().max(1e-6) * w_s4;
        }
        if score > tau {
            shortlist.push(ScoredHit {
                id: VectorId::new(block_idx, v as u16),
                score,
                prefix_ip,
            });
            tau = shortlist.threshold();
            pushed += 1;
        }
    }

    if let Some(s) = stats {
        let n_active = active.count_ones() as u64;
        s.after_prefix += n_active;
        s.after_s1 += n_active;
        s.after_s4_budget += n_active;
        s.pushed += pushed;
    }
}

/// Portable scalar v2 Full-Block FastScan (used on non-AVX2/NEON targets, MinMax4, and ablation modes).
fn scan_block_v2_scalar(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    active: u64,
    shortlist: &mut Shortlist,
    stats: Option<&mut ScanStats>,
) {
    let use_eden = plan.prefix_codec == PrefixCodec::EdenProd;
    let mut pref_code_dots = [0.0f32; VECTORS_PER_BLOCK];
    if use_eden && plan.has_quant_lut {
        pref_code_dots = eden_prefix_code_dots_from_quant_lut(block, plan);
    } else {
        for bank in 0..4 {
            let bytes = block.v2_prefix_bank(bank);
            for local_d in 0..16 {
                let d = bank * 16 + local_d;
                let w = if use_eden {
                    plan.eden_q_rot[d] * plan.eden_inv_sqrt_d
                } else {
                    plan.prefix[d]
                };
                if w == 0.0 {
                    continue;
                }
                let row: &[u8; 32] = bytes[local_d * 32..(local_d + 1) * 32].try_into().unwrap();
                for j in 0..32 {
                    let b = row[j];
                    let lo = (b & 0x0f) as usize;
                    let hi = (b >> 4) as usize;
                    if use_eden {
                        pref_code_dots[j] += plan.eden_codebook[lo] * w;
                        pref_code_dots[j + 32] += plan.eden_codebook[hi] * w;
                    } else {
                        pref_code_dots[j] += (lo as f32) * w;
                        pref_code_dots[j + 32] += (hi as f32) * w;
                    }
                }
            }
        }
    }

    let include_rabitq = scan.strata_depth.includes_rabitq();
    let mut rab_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_rabitq {
        #[cfg(feature = "ablation")]
        let use_eden_mid = plan.mid_codec == MidCodec::EdenB1;
        #[cfg(not(feature = "ablation"))]
        let use_eden_mid = false;

        let rbytes = block.v2_rabitq_bytes();
        if use_eden_mid {
            rab_dots.fill(plan.eden_mid_base);
            for g in 0..(RABITQ_DIMS / 4) {
                let row = &rbytes[g * 32..(g + 1) * 32];
                let d0 = g * 4;
                for j in 0..32 {
                    let b = row[j];
                    let lo = b & 0x0f;
                    let hi = b >> 4;
                    for bit in 0..4 {
                        let w = plan.eden_mid_deltas[d0 + bit];
                        if lo & (1 << bit) != 0 {
                            rab_dots[j] += w;
                        }
                        if hi & (1 << bit) != 0 {
                            rab_dots[j + 32] += w;
                        }
                    }
                }
            }
        } else {
            let mut sums = [0u16; VECTORS_PER_BLOCK];
            for g in 0..(RABITQ_DIMS / 4) {
                let lut = &plan.rabitq_lut_u8[g];
                let row = &rbytes[g * 32..(g + 1) * 32];
                for j in 0..32 {
                    let b = row[j];
                    sums[j] = sums[j].wrapping_add(u16::from(lut[(b & 0x0f) as usize]));
                    sums[j + 32] = sums[j + 32].wrapping_add(u16::from(lut[(b >> 4) as usize]));
                }
            }
            let bias = plan.rabitq_base + plan.rabitq_lut_bias * ((RABITQ_DIMS / 4) as f32);
            for v in 0..VECTORS_PER_BLOCK {
                rab_dots[v] = plan.rabitq_lut_scale * (sums[v] as f32) + bias;
            }
        }
    }

    let include_tail = scan.strata_depth.includes_tail_fold() && plan.has_tail_fold;
    let mut tail_dots = [0.0f32; VECTORS_PER_BLOCK];
    if include_tail {
        let tbytes = block.v2_tail_bytes();
        let mut sums = [0u16; VECTORS_PER_BLOCK];
        for g in 0..(TAIL_FOLD_DIMS / 4) {
            let lut = &plan.tail_lut_u8[g];
            let row = &tbytes[g * 32..(g + 1) * 32];
            for j in 0..32 {
                let b = row[j];
                sums[j] = sums[j].wrapping_add(u16::from(lut[(b & 0x0f) as usize]));
                sums[j + 32] = sums[j + 32].wrapping_add(u16::from(lut[(b >> 4) as usize]));
            }
        }
        let bias = plan.tail_fold_base + plan.tail_lut_bias * ((TAIL_FOLD_DIMS / 4) as f32);
        for v in 0..VECTORS_PER_BLOCK {
            tail_dots[v] = plan.tail_lut_scale * (sums[v] as f32) + bias;
        }
    }

    #[cfg(feature = "ablation")]
    let use_eden_mid = plan.mid_codec == MidCodec::EdenB1;
    #[cfg(not(feature = "ablation"))]
    let use_eden_mid = false;

    let w_s4 = scan.stratum4_weight;
    let mut tau = shortlist.threshold();
    let mut pushed = 0u64;
    let mut bits = active;
    while bits != 0 {
        let v = bits.trailing_zeros() as usize;
        bits &= bits - 1;

        let meta = block.meta[v];
        let prefix_ip = if use_eden {
            plan.eden_mean_ip + meta.scale_f32() * pref_code_dots[v]
        } else {
            pref_code_dots[v] * meta.scale_f32() + meta.offset_f32() * plan.prefix_sum
        };
        let mut score = prefix_ip;

        if include_rabitq {
            if use_eden_mid {
                score += plan.eden_mid_mean_ip + meta.offset_f32() * rab_dots[v];
            } else {
                score += rab_dots[v] * meta.mid_norm_f32().max(1e-6);
            }
        }
        if include_tail {
            score += tail_dots[v] * meta.high_tail_norm_f32().max(1e-6) * w_s4;
        }

        if score > tau {
            shortlist.push(ScoredHit {
                id: VectorId::new(block_idx, v as u16),
                score,
                prefix_ip,
            });
            tau = shortlist.threshold();
            pushed += 1;
        }
    }

    if let Some(s) = stats {
        let n_active = active.count_ones() as u64;
        s.after_prefix += n_active;
        s.after_s1 += n_active;
        s.after_s4_budget += n_active;
        s.pushed += pushed;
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

/// Optional block-level temporal and modality/source channel filter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockFilter {
    /// Inclusive lower bound on `timestamp` (`None` = unbounded).
    pub time_lo: Option<u32>,
    /// Inclusive upper bound on `timestamp` (`None` = unbounded).
    pub time_hi: Option<u32>,
    /// Optional required channel bitmask (`None` or `Some(0)` = match all sources).
    /// A block passes if `(block.header.source_mask & mask) != 0`.
    pub source_mask: Option<u32>,
}

impl BlockFilter {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.time_lo.is_none()
            && self.time_hi.is_none()
            && self.source_mask.map(|m| m == 0).unwrap_or(true)
    }

    /// Check whether a single row's `(timestamp, source)` passes this filter.
    #[inline]
    pub fn matches_row(&self, timestamp: u32, source: u32) -> bool {
        if let Some(lo) = self.time_lo {
            if timestamp < lo {
                return false;
            }
        }
        if let Some(hi) = self.time_hi {
            if timestamp > hi {
                return false;
            }
        }
        if let Some(mask) = self.source_mask {
            if mask != 0 && (source & mask) == 0 {
                return false;
            }
        }
        true
    }
}

/// Like [`scan_block`], optionally accumulating prune counters into `stats`.
pub fn scan_block_stats(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    time_range: (Option<u32>, Option<u32>),
    stats: Option<&mut ScanStats>,
) {
    scan_block_filtered(
        block,
        block_idx,
        plan,
        cfg,
        shortlist,
        BlockFilter {
            time_lo: time_range.0,
            time_hi: time_range.1,
            source_mask: None,
        },
        stats,
    );
}

/// Scan a single [`PaxBlock64`] with optional temporal and `source_mask` pruning.
pub fn scan_block_filtered(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    stats: Option<&mut ScanStats>,
) {
    scan_block_masked(
        block,
        block_idx,
        plan,
        cfg,
        shortlist,
        filter,
        u64::MAX,
        stats,
    );
}

/// Scan a single [`PaxBlock64`] using a lightweight `Copy` [`ScanConfig`] (avoids cloning `EngineConfig`).
pub(crate) fn scan_block_filtered_with_scan_cfg(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    stats: Option<&mut ScanStats>,
) {
    scan_block_masked_with_scan_cfg(
        block,
        block_idx,
        plan,
        scan,
        shortlist,
        filter,
        u64::MAX,
        stats,
    );
}

/// Scan a single [`PaxBlock64`] with an explicit 64-bit metadata active mask
/// intersected directly with `!block.header.tombstone_mask` (zero overhead when `block_mask == u64::MAX`).
#[allow(clippy::too_many_arguments)]
pub fn scan_block_masked(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    block_mask: u64,
    stats: Option<&mut ScanStats>,
) {
    scan_block_masked_with_scan_cfg(
        block,
        block_idx,
        plan,
        cfg.scan_config(),
        shortlist,
        filter,
        block_mask,
        stats,
    );
}

#[allow(clippy::too_many_arguments)]
fn scan_block_masked_with_scan_cfg(
    block: &PaxBlock64,
    block_idx: u32,
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    block_mask: u64,
    mut stats: Option<&mut ScanStats>,
) {
    let active = block_mask & !block.header.tombstone_mask;
    if active == 0 {
        return;
    }
    if scan.temporal_filter_enable {
        if let Some(lo) = filter.time_lo {
            if block.header.max_timestamp < lo {
                return;
            }
        }
        if let Some(hi) = filter.time_hi {
            if block.header.min_timestamp > hi {
                return;
            }
        }
    }
    if let Some(mask) = filter.source_mask {
        if mask != 0 && (block.header.source_mask & mask) == 0 {
            return;
        }
    }

    let tau = shortlist.threshold();
    let alpha = scan.cs_tolerance;
    if let Some(s) = stats.as_deref_mut() {
        s.blocks += 1;
        s.active_vecs += active.count_ones() as u64;
    }

    if !scan.strata_depth.includes_prefix_4bit() {
        // L0 ablation: MSB/sign plane only. EdenProd must not use MinMax affine.
        let use_eden = plan.prefix_codec == PrefixCodec::EdenProd;
        let mut code_dot = if use_eden {
            [plan.eden_l0_base; VECTORS_PER_BLOCK]
        } else {
            [0.0f32; VECTORS_PER_BLOCK]
        };
        if block.is_v2_fastscan() {
            for bank in 0..4 {
                let bytes = block.v2_prefix_bank(bank);
                for local_d in 0..16 {
                    let d = bank * 16 + local_d;
                    let w = if use_eden {
                        plan.eden_l0_weights[d]
                    } else {
                        plan.bit_weight_msb[d]
                    };
                    let row = &bytes[local_d * 32..(local_d + 1) * 32];
                    for j in 0..32 {
                        let b = row[j];
                        if (active & (1u64 << j)) != 0 && (b & 0x08) != 0 {
                            code_dot[j] += w;
                        }
                        if (active & (1u64 << (j + 32))) != 0 && (b & 0x80) != 0 {
                            code_dot[j + 32] += w;
                        }
                    }
                }
            }
        } else {
            for d in 0..MRL_PREFIX_DIMS {
                let w = if use_eden {
                    plan.eden_l0_weights[d]
                } else {
                    plan.bit_weight_msb[d]
                };
                accum_plane(block.stratum0_sign.dim_bits[d], active, w, &mut code_dot);
            }
        }
        let mut state = BlockScanState::new(active);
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

    if block.is_v2_fastscan() {
        #[cfg(target_arch = "x86_64")]
        if plan.prefix_codec == PrefixCodec::EdenProd
            && plan.has_quant_lut
            && plan.mid_codec == MidCodec::Rabitq
            && !force_scalar_prefix()
            && avx2_v2_fastscan_available()
        {
            // SAFETY: gated by `OnceLock`-cached `avx2` + `bmi2` + `fma` + `f16c`.
            unsafe {
                scan_block_v2_avx2(block, block_idx, plan, scan, active, shortlist, stats);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if plan.prefix_codec == PrefixCodec::EdenProd
            && plan.has_quant_lut
            && plan.mid_codec == MidCodec::Rabitq
            && !force_scalar_prefix()
        {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe {
                scan_block_v2_neon(block, block_idx, plan, scan, active, shortlist, stats);
            }
            return;
        }
        scan_block_v2_scalar(block, block_idx, plan, scan, active, shortlist, stats);
        return;
    }

    let mut state = BlockScanState::new(active);
    let ctx = BlockScanCtx {
        block,
        plan,
        scan,
        tau,
        alpha,
    };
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
    scan_blocks_into_stats_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        shortlist,
        BlockFilter {
            time_lo,
            time_hi,
            source_mask: None,
        },
        None,
    );
}

/// Fill an existing [`Shortlist`] from a contiguous block slab with temporal & `source_mask` filter.
pub fn scan_blocks_into_filtered(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    cfg: &EngineConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
) {
    scan_blocks_into_stats_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        shortlist,
        filter,
        None,
    );
}

/// Fill an existing [`Shortlist`] using a `Copy` [`ScanConfig`] (avoids cloning `EngineConfig`).
pub(crate) fn scan_blocks_into_filtered_with_scan_cfg(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
) {
    scan_blocks_into_stats_filtered_with_scan_cfg(blocks, plan, scan, shortlist, filter, None);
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
    scan_blocks_into_stats_filtered_with_scan_cfg(
        blocks,
        plan,
        cfg.scan_config(),
        &mut shortlist,
        BlockFilter {
            time_lo,
            time_hi,
            source_mask: None,
        },
        stats,
    );
    shortlist.into_sorted()
}

fn scan_blocks_into_stats_filtered_with_scan_cfg(
    blocks: &[PaxBlock64],
    plan: &QueryPlan,
    scan: ScanConfig,
    shortlist: &mut Shortlist,
    filter: BlockFilter,
    mut stats: Option<&mut ScanStats>,
) {
    if blocks.is_empty() {
        return;
    }

    const PAR_THRESHOLD: usize = 64;
    if scan.numa_sharding && blocks.len() >= PAR_THRESHOLD {
        let want_stats = stats.is_some();
        let warmup = (scan.shortlist_cand / VECTORS_PER_BLOCK + 1)
            .clamp(4, 16)
            .min(blocks.len());
        for i in 0..warmup {
            scan_block_filtered_with_scan_cfg(
                &blocks[i],
                i as u32,
                plan,
                scan,
                shortlist,
                filter,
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
                let mut local = Shortlist::with_floor(scan.shortlist_cand, floor_tau);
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
                    scan_block_filtered_with_scan_cfg(
                        block,
                        base_idx + j as u32,
                        plan,
                        scan,
                        &mut local,
                        filter,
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
        scan_block_filtered_with_scan_cfg(
            block,
            i as u32,
            plan,
            scan,
            shortlist,
            filter,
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

    #[test]
    fn v2_full_fastscan_avx2_matches_scalar() {
        use crate::block::source;
        use crate::eden::EdenFit;
        use crate::quantize::encode_block_with_fit;
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let dims = 768usize;
        let mut rng = ChaCha8Rng::seed_from_u64(0x5632_FA57);
        let mut corpus = Vec::new();
        for _ in 0..128 {
            let mut v: Vec<f32> = (0..dims)
                .map(|d| rng.gen_range(-1.0f32..1.0) / (1.0 + 0.01 * d as f32).sqrt())
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for x in &mut v {
                *x /= norm;
            }
            corpus.push(v);
        }
        let fit = EdenFit::fit_prefix(corpus.iter(), 4, 1);
        let refs0: Vec<&[f32]> = corpus[..64].iter().map(Vec::as_slice).collect();
        let refs1: Vec<&[f32]> = corpus[64..128].iter().map(Vec::as_slice).collect();
        let ts = [1u32; 64];
        let src = [source::DOC; 64];
        let blocks = [
            encode_block_with_fit(&refs0, &ts, &src, dims, Some(&fit)),
            encode_block_with_fit(&refs1, &ts, &src, dims, Some(&fit)),
        ];
        assert!(blocks[0].is_v2_fastscan());

        let cfg = EngineConfig {
            embed_dims: dims,
            shortlist_cand: 128,
            strata_depth: StrataDepth::Full64b,
            prefix_codec: PrefixCodec::EdenProd,
            temporal_filter_enable: false,
            ..EngineConfig::default()
        };

        for qi in 0..4 {
            let plan = QueryPlan::from_query_eden(&corpus[qi], dims, &fit);

            set_force_scalar_prefix_scan(true);
            let mut sl_scalar = Shortlist::new(128);
            for (bi, b) in blocks.iter().enumerate() {
                scan_block(b, bi as u32, &plan, &cfg, &mut sl_scalar, (None, None));
            }
            set_force_scalar_prefix_scan(false);

            let mut sl_avx = Shortlist::new(128);
            for (bi, b) in blocks.iter().enumerate() {
                scan_block(b, bi as u32, &plan, &cfg, &mut sl_avx, (None, None));
            }

            let hs = sl_scalar.into_sorted();
            let ha = sl_avx.into_sorted();
            assert_eq!(hs.len(), ha.len());
            for (a, b) in ha.iter().zip(hs.iter()) {
                assert_eq!(a.id, b.id, "qi={qi} id mismatch");
                assert!(
                    (a.score - b.score).abs() < 1e-5 * (1.0 + b.score.abs()),
                    "qi={qi} score mismatch: avx={} scalar={}",
                    a.score,
                    b.score
                );
                assert!(
                    (a.prefix_ip - b.prefix_ip).abs() < 1e-5 * (1.0 + b.prefix_ip.abs()),
                    "qi={qi} prefix_ip mismatch: avx={} scalar={}",
                    a.prefix_ip,
                    b.prefix_ip
                );
            }
        }
    }
}
