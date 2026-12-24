//! Mandatory orthogonal SVD rotation matrix (`Q ∈ O(d)` or rectangular `r × d`) for
//! aligning embedding energy with `PaxBlock64` byte boundaries (`{64, 192, 768}`).
//!
//! When `Q ∈ O(d)` is exact orthogonal (`Q^T Q = I`), `(Q q) · (Q d) == q · d`
//! identically on every domain (in-domain and unseen zero-shot), while concentrating
//! variance energy into the leading `0..64` prefix and exposing effective-rank
//! truncation (e.g., auto-selecting `stage2_dims = 512` on `google/embeddinggemma-2`
//! while retaining `768` on full-rank `768-d` models such as `nomic-embed-text-v1.5`).
//!
//! Unrotated / identity bypasses are gated strictly behind `#[cfg(feature = "ablation")]`.

#[cfg(feature = "ablation")]
use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const ROTATION_MAGIC: [u8; 4] = *b"OROT";
pub const ROTATION_VERSION: u32 = 1;
/// Version 2 appends the rotated corpus mean `μ_rot = Q μ` (`rows × 4 B` little-endian `f32`)
/// immediately after the `rows × cols` matrix so Stage-2 / document quantization can subtract
/// the shared anisotropic cone offset (`y_x = Q x - μ_rot`) while preserving exact ranking
/// (`<Q q, Q x> = <Q q, Q x - μ_rot> + <Q q, μ_rot>`).
pub const ROTATION_VERSION_V2: u32 = 2;
pub const ROTATION_HEADER_BYTES: usize = 16;
/// Maximum supported rotation dimension (guards against crafted `u32` OOM allocations).
pub const MAX_ROTATION_DIMS: usize = 16_384;
pub const ROTATION_BIN_FILE: &str = "rotation.f32";
pub const ROTATION_META_FILE: &str = "rotation.json";
/// Cumulative variance threshold (`99.9%`) used for auto-rank `stage2_dims` selection.
pub const AUTO_RANK_VARIANCE_THRESHOLD: f64 = 0.999;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotationMeta {
    pub rows: usize,
    pub cols: usize,
    pub file: String,
    pub version: u32,
    /// Auto-selected `stage2_dims` derived from the SVD singular-value spectrum
    /// (`>= 99.9%` cumulative variance, rounded up to a multiple of `64`).
    #[serde(default)]
    pub recommended_stage2_dims: Option<usize>,
}

/// Derive `stage2_dims` automatically from descending covariance eigenvalues (variances)
/// `λ_i = σ_i^2 / N`: smallest rank achieving `>= 99.9%` cumulative variance, rounded up
/// to a multiple of `64` and clamped to `[64, embed_dims]`.
pub fn auto_stage2_dims_from_variances(variances: &[f64], embed_dims: usize) -> usize {
    if embed_dims == 0 {
        return 0;
    }
    let min_dims = 64.min(embed_dims);
    let total: f64 = variances
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if total <= 0.0 {
        return embed_dims;
    }
    let target = total * AUTO_RANK_VARIANCE_THRESHOLD;
    let mut cum = 0.0f64;
    let mut rank = variances.len().min(embed_dims);
    for (i, &v) in variances.iter().take(embed_dims).enumerate() {
        if v.is_finite() && v > 0.0 {
            cum += v;
        }
        if cum >= target {
            rank = i + 1;
            break;
        }
    }
    let rounded = rank.div_ceil(64) * 64;
    rounded.clamp(min_dims, embed_dims)
}

/// Derive `stage2_dims` automatically from descending singular values `σ_i`
/// (variance contribution `σ_i^2`, `>= 99.9%` cumulative variance, multiple of `64`).
pub fn auto_stage2_dims_from_singular_values(singular_values: &[f64], embed_dims: usize) -> usize {
    let variances: Vec<f64> = singular_values
        .iter()
        .map(|&s| if s.is_finite() { s * s } else { 0.0 })
        .collect();
    auto_stage2_dims_from_variances(&variances, embed_dims)
}

/// Row-major `rows × cols` `f32` orthogonal projection matrix `Q`.
///
/// - Query transform: `y = Q x` (4-row × 8-lane blocked GEMV, `< 0.08 ms` at `768 × 768`).
/// - Batched ingest transform: `Y = X Q^T` (`matrixmultiply::sgemm`, Rayon outer).
#[derive(Debug, Clone)]
pub struct OrthogonalRotation {
    rows: usize,
    cols: usize,
    /// Row-major `rows × cols` matrix `Q`.
    data: Vec<f32>,
    /// Auto-selected `stage2_dims` from the SVD variance spectrum (defaults to `rows`).
    recommended_stage2_dims: usize,
    /// Optional rotated corpus mean `μ_rot = Q μ` (`len == rows`) fitted alongside covariance SVD.
    /// Subtracting `μ_rot` from rotated documents (`Q x - μ_rot`) removes anisotropic cone offsets
    /// parked in low-variance retained axes without changing inner-product ranking.
    mean_rot: Option<Vec<f32>>,
}

impl OrthogonalRotation {
    /// Construct from a row-major `rows × cols` buffer.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        Self::from_row_major_with_rank(rows, cols, data, rows)
    }

    /// Construct from a row-major `rows × cols` buffer with an explicit auto-rank recommendation.
    pub fn from_row_major_with_rank(
        rows: usize,
        cols: usize,
        data: Vec<f32>,
        recommended_stage2_dims: usize,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err(format!("rotation dims must be > 0, got {rows}x{cols}"));
        }
        if data.len() != rows * cols {
            return Err(format!(
                "rotation buffer len {} != rows*cols ({rows}*{cols}={})",
                data.len(),
                rows * cols
            ));
        }
        let rec = recommended_stage2_dims.clamp(64.min(rows), rows);
        Ok(Self {
            rows,
            cols,
            data,
            recommended_stage2_dims: rec,
            mean_rot: None,
        })
    }

    /// Construct an exact `dims × dims` identity bypass (ablation-only: `feature = "ablation"`).
    #[cfg(feature = "ablation")]
    pub fn identity(dims: usize) -> Self {
        let mut data = vec![0.0f32; dims * dims];
        for i in 0..dims {
            data[i * dims + i] = 1.0;
        }
        Self {
            rows: dims,
            cols: dims,
            data,
            recommended_stage2_dims: dims,
            mean_rot: None,
        }
    }

    /// Fit an exact orthogonal matrix `Q ∈ O(dims)` via zero-mean covariance SVD
    /// (`C = (1/N) (X - μ)^T (X - μ) = V Λ V^T`, `Q = V^T`) from a Pass-1 reservoir sample,
    /// and auto-compute `recommended_stage2_dims` (`>= 99.9%` cumulative variance, multiple of `64`).
    pub fn fit_svd_from_sample(sample: &[f32], n_rows: usize, dims: usize) -> Result<Self, String> {
        if dims == 0 {
            return Err("fit_svd_from_sample: dims must be > 0".into());
        }
        if n_rows == 0 {
            return Err("fit_svd_from_sample: n_rows must be > 0".into());
        }
        if sample.len() != n_rows * dims {
            return Err(format!(
                "fit_svd_from_sample: sample len {} != n_rows*dims ({n_rows}*{dims}={})",
                sample.len(),
                n_rows * dims
            ));
        }

        // 1. Compute zero-mean vector μ in f64.
        let mut mean = vec![0.0f64; dims];
        for row in sample.chunks_exact(dims) {
            for (m, &x) in mean.iter_mut().zip(row.iter()) {
                *m += x as f64;
            }
        }
        let inv_n = 1.0 / (n_rows as f64);
        for m in &mut mean {
            *m *= inv_n;
        }
        let mean_f32: Vec<f32> = mean.iter().map(|&v| v as f32).collect();

        // 2. Accumulate centered covariance C = (1/N) X_c^T X_c via chunked sgemm + Rayon fold
        //    (reuses per-worker scratch & f64 accumulator instead of allocating 4.7 MiB per chunk).
        const CHUNK_ROWS: usize = 2048;
        let cov_f64: Vec<f64> = sample
            .par_chunks(CHUNK_ROWS * dims)
            .fold(
                || {
                    (
                        Vec::<f32>::new(),
                        vec![0.0f32; dims * dims],
                        vec![0.0f64; dims * dims],
                    )
                },
                |(mut centered, mut local_cov, mut acc), chunk| {
                    let m = chunk.len() / dims;
                    centered.resize(m * dims, 0.0);
                    for r in 0..m {
                        let src = &chunk[r * dims..(r + 1) * dims];
                        let dst = &mut centered[r * dims..(r + 1) * dims];
                        for d in 0..dims {
                            dst[d] = src[d] - mean_f32[d];
                        }
                    }
                    // local_cov[dims × dims] = centered^T[dims × m] · centered[m × dims]
                    unsafe {
                        matrixmultiply::sgemm(
                            dims,
                            m,
                            dims,
                            1.0,
                            centered.as_ptr(),
                            1,
                            dims as isize,
                            centered.as_ptr(),
                            dims as isize,
                            1,
                            0.0,
                            local_cov.as_mut_ptr(),
                            dims as isize,
                            1,
                        );
                    }
                    for (a, &v) in acc.iter_mut().zip(local_cov.iter()) {
                        *a += v as f64;
                    }
                    (centered, local_cov, acc)
                },
            )
            .map(|(_, _, acc)| acc)
            .reduce(
                || vec![0.0f64; dims * dims],
                |mut acc, part| {
                    for (a, p) in acc.iter_mut().zip(part.iter()) {
                        *a += *p;
                    }
                    acc
                },
            );

        // Symmetrize & normalize by N.
        let mut a = vec![0.0f64; dims * dims];
        for r in 0..dims {
            for c in r..dims {
                let v = 0.5 * (cov_f64[r * dims + c] + cov_f64[c * dims + r]) * inv_n;
                a[r * dims + c] = v;
                a[c * dims + r] = v;
            }
        }

        // 3. Exact symmetric eigendecomposition via Householder tridiagonalization + implicit QL.
        let mut evals = vec![0.0f64; dims];
        let mut offdiag = vec![0.0f64; dims];
        tred2(&mut a, dims, &mut evals, &mut offdiag);

        // Transpose `a` into row-major eigenvectors `zt` so tql2 operates on contiguous rows.
        let mut zt = vec![0.0f64; dims * dims];
        for r in 0..dims {
            for c in 0..dims {
                zt[c * dims + r] = a[r * dims + c];
            }
        }
        tql2_row_major(&mut evals, &mut offdiag, &mut zt, dims)?;

        // 4. Sort eigenvalues descending and assemble row-major Q = V^T with deterministic signs.
        let mut order: Vec<usize> = (0..dims).collect();
        order.sort_by(|&i, &j| {
            evals[j]
                .partial_cmp(&evals[i])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let sorted_variances: Vec<f64> = order.iter().map(|&i| evals[i].max(0.0)).collect();
        let recommended_stage2_dims = auto_stage2_dims_from_variances(&sorted_variances, dims);

        let mut data = vec![0.0f32; dims * dims];
        for (out_r, &src_r) in order.iter().enumerate() {
            let src = &zt[src_r * dims..(src_r + 1) * dims];
            // Deterministic sign convention: largest-magnitude entry is positive.
            let mut max_abs = -1.0f64;
            let mut sign = 1.0f64;
            for &v in src {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                    sign = if v < 0.0 { -1.0 } else { 1.0 };
                }
            }
            let dst = &mut data[out_r * dims..(out_r + 1) * dims];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v * sign) as f32;
            }
        }

        let mut rot = Self {
            rows: dims,
            cols: dims,
            data,
            recommended_stage2_dims,
            mean_rot: None,
        };
        let mean_rot = rot.rotate_query(&mean_f32);
        rot.mean_rot = Some(mean_rot);
        Ok(rot)
    }

    /// Load `rotation.f32` from `dir` if present, otherwise fit zero-mean covariance SVD
    /// from `sample` and persist `rotation.f32` + `rotation.json` into `dir`.
    pub fn load_or_fit_from_sample(
        dir: impl AsRef<Path>,
        sample: &[f32],
        n_rows: usize,
        dims: usize,
    ) -> io::Result<Self> {
        let dir = dir.as_ref();
        if let Some(rot) = Self::load_dir(dir)? {
            return Ok(rot);
        }
        let rot = Self::fit_svd_from_sample(sample, n_rows, dims)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        rot.save_dir(dir)?;
        Ok(rot)
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Auto-selected `stage2_dims` derived from the SVD singular-value spectrum
    /// (`>= 99.9%` cumulative variance, multiple of `64`, clamped to `[64, rows]`).
    #[inline]
    pub fn recommended_stage2_dims(&self) -> usize {
        self.recommended_stage2_dims
    }

    /// Optional rotated corpus mean `μ_rot = Q μ` (`len == rows`), present when fitted via
    /// [`Self::fit_svd_from_sample`] or loaded from a v2 `rotation.f32`.
    #[inline]
    pub fn mean_rot(&self) -> Option<&[f32]> {
        self.mean_rot.as_deref()
    }

    /// Attach an explicit rotated corpus mean `μ_rot` (`len == self.rows`).
    pub fn with_mean_rot(mut self, mean_rot: Vec<f32>) -> Result<Self, String> {
        if mean_rot.len() != self.rows {
            return Err(format!(
                "mean_rot len {} != rotation rows {}",
                mean_rot.len(),
                self.rows
            ));
        }
        self.mean_rot = Some(mean_rot);
        Ok(self)
    }

    /// Per-query constant bias `⟨Q q, μ_rot⟩` (computed over `rotated_query.len()` dims).
    ///
    /// Adding this scalar once per query to centered document scores `⟨Q q, Q x - μ_rot⟩`
    /// recovers exact uncentered inner products `⟨q, x⟩`. Returns `0.0` when `mean_rot` is absent.
    #[inline]
    pub fn query_score_bias(&self, rotated_query: &[f32]) -> f32 {
        self.query_score_bias_prefix(rotated_query, rotated_query.len())
    }

    /// Per-query constant bias `⟨(Q q)[..prefix_dims], μ_rot[..prefix_dims]⟩` for truncated
    /// Stage-2 tiers (`stage2_dims < embed_dims`). Returns `0.0` when `mean_rot` is absent.
    #[inline]
    pub fn query_score_bias_prefix(&self, rotated_query: &[f32], prefix_dims: usize) -> f32 {
        match self.mean_rot.as_deref() {
            Some(mu) => {
                let d = prefix_dims.min(rotated_query.len()).min(mu.len());
                rotated_query[..d]
                    .iter()
                    .zip(mu[..d].iter())
                    .map(|(&a, &b)| a * b)
                    .sum()
            }
            None => 0.0,
        }
    }

    /// Deterministic orthogonal block-Hadamard rotation (`Q^T Q = I`) with
    /// `recommended_stage2_dims == dims` for cold-start / interactive empty collections.
    pub fn cold_start_orthogonal(dims: usize) -> Self {
        assert!(dims > 0, "cold_start_orthogonal requires dims > 0");
        let mut mat = vec![0.0_f32; dims * dims];
        let mut col = vec![0.0_f32; dims];
        for j in 0..dims {
            col.fill(0.0);
            col[j] = 1.0;
            apply_cold_start_orthogonal_mix(&mut col, 0x9E37_79B9_7F4A_7C15);
            for i in 0..dims {
                mat[i * dims + j] = col[i];
            }
        }
        Self::from_row_major_with_rank(dims, dims, mat, dims)
            .expect("deterministic orthogonal matrix matches dims x dims")
    }

    /// Fit zero-mean covariance SVD when `n_rows >= 64`, or construct a deterministic
    /// orthogonal block-Hadamard rotation (`recommended_stage2_dims == dims`) when `n_rows < 64`.
    pub fn fit_or_cold_start(
        sample: &[f32],
        n_rows: usize,
        dims: usize,
        centered: bool,
    ) -> Result<Self, String> {
        if dims == 0 {
            return Err("fit_or_cold_start: dims must be > 0".into());
        }
        if n_rows > 0 && sample.len() != n_rows * dims {
            return Err(format!(
                "fit_or_cold_start: sample len {} != n_rows ({n_rows}) * dims ({dims})",
                sample.len()
            ));
        }
        if n_rows < 64 {
            let mut rot = Self::cold_start_orthogonal(dims);
            if centered && n_rows > 0 {
                let mut mean = vec![0.0_f64; dims];
                for row in sample.chunks_exact(dims) {
                    for (m, &x) in mean.iter_mut().zip(row.iter()) {
                        *m += x as f64;
                    }
                }
                let inv = 1.0 / (n_rows as f64);
                let mean_f32: Vec<f32> = mean.into_iter().map(|v| (v * inv) as f32).collect();
                let mu_rot = rot.rotate_query(&mean_f32);
                rot = rot.with_mean_rot(mu_rot)?;
            }
            return Ok(rot);
        }
        let fitted = Self::fit_svd_from_sample(sample, n_rows, dims)?;
        if centered {
            Ok(fitted)
        } else {
            Self::from_row_major_with_rank(
                fitted.rows(),
                fitted.cols(),
                fitted.as_slice().to_vec(),
                fitted.recommended_stage2_dims(),
            )
        }
    }

    /// Save binary `rotation.f32` (`16 B` header + `rows × cols × 4 B` little-endian `f32`,
    /// plus `rows × 4 B` `μ_rot` under version 2 when [`Self::mean_rot`] is present).
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let version = if self.mean_rot.is_some() {
            ROTATION_VERSION_V2
        } else {
            ROTATION_VERSION
        };
        let mut f = File::create(path)?;
        let mut hdr = [0u8; ROTATION_HEADER_BYTES];
        hdr[0..4].copy_from_slice(&ROTATION_MAGIC);
        hdr[4..8].copy_from_slice(&version.to_le_bytes());
        hdr[8..12].copy_from_slice(&(self.rows as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(self.cols as u32).to_le_bytes());
        f.write_all(&hdr)?;
        f.write_all(bytemuck::cast_slice(&self.data))?;
        if let Some(ref mu) = self.mean_rot {
            f.write_all(bytemuck::cast_slice(mu))?;
        }
        f.sync_all()?;
        Ok(())
    }

    /// Load binary `rotation.f32` (`OROT` v1 matrix-only, or v2 matrix + `μ_rot`).
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut f = File::open(path.as_ref())?;
        let mut hdr = [0u8; ROTATION_HEADER_BYTES];
        f.read_exact(&mut hdr)?;
        if hdr[0..4] != ROTATION_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad rotation.f32 magic (expected OROT)",
            ));
        }
        let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        if version != ROTATION_VERSION && version != ROTATION_VERSION_V2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported rotation.f32 version {version}"),
            ));
        }
        let rows = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let cols = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        if rows == 0 || cols == 0 || rows > MAX_ROTATION_DIMS || cols > MAX_ROTATION_DIMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "rotation dims {rows}x{cols} out of allowed bounds [1, {MAX_ROTATION_DIMS}]"
                ),
            ));
        }
        let n_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "rotation dims overflow"))?;
        let mat_bytes = n_elems.checked_mul(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "rotation byte size overflow")
        })?;
        let mu_bytes_len = if version == ROTATION_VERSION_V2 {
            rows.checked_mul(4).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "rotation mean size overflow")
            })?
        } else {
            0
        };
        let expected_bytes = (ROTATION_HEADER_BYTES as u64)
            .checked_add(mat_bytes as u64)
            .and_then(|v| v.checked_add(mu_bytes_len as u64))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "rotation file size overflow")
            })?;
        let actual_bytes = f.metadata()?.len();
        if actual_bytes < expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "truncated rotation.f32: file size {actual_bytes} < expected {expected_bytes} ({rows}x{cols} v{version})"
                ),
            ));
        }
        let mut bytes = vec![0u8; mat_bytes];
        f.read_exact(&mut bytes)?;
        let data: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let mut rot = Self::from_row_major(rows, cols, data)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if version == ROTATION_VERSION_V2 {
            let mut mu_bytes = vec![0u8; mu_bytes_len];
            f.read_exact(&mut mu_bytes)?;
            let mu: Vec<f32> = mu_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            rot.mean_rot = Some(mu);
        }
        Ok(rot)
    }

    /// Save `rotation.f32` and `rotation.json` into an index directory alongside `eden_prefix.json`.
    pub fn save_dir(&self, dir: impl AsRef<Path>) -> io::Result<()> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        self.save(dir.join(ROTATION_BIN_FILE))?;
        let version = if self.mean_rot.is_some() {
            ROTATION_VERSION_V2
        } else {
            ROTATION_VERSION
        };
        let meta = RotationMeta {
            rows: self.rows,
            cols: self.cols,
            file: ROTATION_BIN_FILE.into(),
            version,
            recommended_stage2_dims: Some(self.recommended_stage2_dims),
        };
        let json = serde_json::to_string_pretty(&meta)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        fs::write(dir.join(ROTATION_META_FILE), json)?;
        Ok(())
    }

    /// Load `rotation.f32` (and optional `rotation.json` metadata) from an index directory.
    /// Returns `Ok(None)` when absent.
    pub fn load_dir(dir: impl AsRef<Path>) -> io::Result<Option<Self>> {
        let dir = dir.as_ref();
        let p = dir.join(ROTATION_BIN_FILE);
        if !p.is_file() {
            return Ok(None);
        }
        let mut rot = Self::load(p)?;
        let meta_path = dir.join(ROTATION_META_FILE);
        if meta_path.is_file() {
            if let Ok(text) = fs::read_to_string(meta_path) {
                if let Ok(meta) = serde_json::from_str::<RotationMeta>(&text) {
                    if let Some(rec) = meta.recommended_stage2_dims {
                        rot.recommended_stage2_dims = rec.clamp(64.min(rot.rows), rot.rows);
                    }
                }
            }
        }
        Ok(Some(rot))
    }

    /// Single-query GEMV: `out = Q * q` (`< 0.08 ms` for `768 × 768` on CPU).
    #[inline]
    pub fn rotate_query(&self, q: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        self.rotate_query_into(q, &mut out);
        out
    }

    /// Single-query GEMV into a caller-provided slice (`out.len() == self.rows`).
    ///
    /// Uses a 4-row × 8-lane SIMD-blocked inner loop (explicit NEON FMAs on `aarch64`,
    /// portable auto-vectorized fallback elsewhere) so `768 × 768` runs in `< 0.06 ms` on CPU.
    #[inline]
    pub fn rotate_query_into(&self, q: &[f32], out: &mut [f32]) {
        assert_eq!(q.len(), self.cols, "rotate_query: q.len() != cols");
        assert_eq!(out.len(), self.rows, "rotate_query_into: out.len() != rows");
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is architecturally guaranteed on all aarch64 targets,
            // and slice bounds are checked above.
            unsafe {
                self.rotate_query_into_neon(q, out);
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: runtime-detected AVX2 + FMA; slice bounds checked above.
                unsafe {
                    self.rotate_query_into_avx2(q, out);
                }
                return;
            }
            self.rotate_query_into_scalar(q, out);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        self.rotate_query_into_scalar(q, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rotate_query_into_avx2(&self, q: &[f32], out: &mut [f32]) {
        use std::arch::x86_64::*;

        #[inline(always)]
        unsafe fn hsum256_ps(v: __m256) -> f32 {
            let hi = _mm256_extractf128_ps::<1>(v);
            let lo = _mm256_castps256_ps128(v);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)))
        }

        let cols = self.cols;
        let q_ptr = q.as_ptr();
        let data_ptr = self.data.as_ptr();
        let r_blocks = self.rows / 4;
        let c8 = cols / 8;
        for rb in 0..r_blocks {
            let r0 = rb * 4;
            let p0 = data_ptr.add(r0 * cols);
            let p1 = data_ptr.add((r0 + 1) * cols);
            let p2 = data_ptr.add((r0 + 2) * cols);
            let p3 = data_ptr.add((r0 + 3) * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            for c in 0..c8 {
                let j = c * 8;
                let qv = _mm256_loadu_ps(q_ptr.add(j));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(j)), qv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(j)), qv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(j)), qv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(j)), qv, a3);
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            let mut s2 = hsum256_ps(a2);
            let mut s3 = hsum256_ps(a3);
            for j in (c8 * 8)..cols {
                let qv = *q_ptr.add(j);
                s0 += *p0.add(j) * qv;
                s1 += *p1.add(j) * qv;
                s2 += *p2.add(j) * qv;
                s3 += *p3.add(j) * qv;
            }
            out[r0] = s0;
            out[r0 + 1] = s1;
            out[r0 + 2] = s2;
            out[r0 + 3] = s3;
        }
        for (r, dst) in out.iter_mut().enumerate().skip(r_blocks * 4) {
            let row = &self.data[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for j in 0..cols {
                sum += row[j] * q[j];
            }
            *dst = sum;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn rotate_query_into_neon(&self, q: &[f32], out: &mut [f32]) {
        use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
        let cols = self.cols;
        let q_ptr = q.as_ptr();
        let data_ptr = self.data.as_ptr();
        let r_blocks = self.rows / 4;
        let c8 = cols / 8;
        for rb in 0..r_blocks {
            let r0 = rb * 4;
            let p0 = data_ptr.add(r0 * cols);
            let p1 = data_ptr.add((r0 + 1) * cols);
            let p2 = data_ptr.add((r0 + 2) * cols);
            let p3 = data_ptr.add((r0 + 3) * cols);
            let mut a0_lo = vdupq_n_f32(0.0);
            let mut a0_hi = vdupq_n_f32(0.0);
            let mut a1_lo = vdupq_n_f32(0.0);
            let mut a1_hi = vdupq_n_f32(0.0);
            let mut a2_lo = vdupq_n_f32(0.0);
            let mut a2_hi = vdupq_n_f32(0.0);
            let mut a3_lo = vdupq_n_f32(0.0);
            let mut a3_hi = vdupq_n_f32(0.0);
            for c in 0..c8 {
                let j = c * 8;
                let q_lo = vld1q_f32(q_ptr.add(j));
                let q_hi = vld1q_f32(q_ptr.add(j + 4));
                a0_lo = vfmaq_f32(a0_lo, vld1q_f32(p0.add(j)), q_lo);
                a0_hi = vfmaq_f32(a0_hi, vld1q_f32(p0.add(j + 4)), q_hi);
                a1_lo = vfmaq_f32(a1_lo, vld1q_f32(p1.add(j)), q_lo);
                a1_hi = vfmaq_f32(a1_hi, vld1q_f32(p1.add(j + 4)), q_hi);
                a2_lo = vfmaq_f32(a2_lo, vld1q_f32(p2.add(j)), q_lo);
                a2_hi = vfmaq_f32(a2_hi, vld1q_f32(p2.add(j + 4)), q_hi);
                a3_lo = vfmaq_f32(a3_lo, vld1q_f32(p3.add(j)), q_lo);
                a3_hi = vfmaq_f32(a3_hi, vld1q_f32(p3.add(j + 4)), q_hi);
            }
            let mut s0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi));
            let mut s1 = vaddvq_f32(vaddq_f32(a1_lo, a1_hi));
            let mut s2 = vaddvq_f32(vaddq_f32(a2_lo, a2_hi));
            let mut s3 = vaddvq_f32(vaddq_f32(a3_lo, a3_hi));
            for j in (c8 * 8)..cols {
                let qv = *q_ptr.add(j);
                s0 += *p0.add(j) * qv;
                s1 += *p1.add(j) * qv;
                s2 += *p2.add(j) * qv;
                s3 += *p3.add(j) * qv;
            }
            out[r0] = s0;
            out[r0 + 1] = s1;
            out[r0 + 2] = s2;
            out[r0 + 3] = s3;
        }
        for (r, dst) in out.iter_mut().enumerate().skip(r_blocks * 4) {
            let row = &self.data[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for j in 0..cols {
                sum += row[j] * q[j];
            }
            *dst = sum;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn rotate_query_into_scalar(&self, q: &[f32], out: &mut [f32]) {
        let cols = self.cols;
        let r_blocks = self.rows / 4;
        for rb in 0..r_blocks {
            let r0 = rb * 4;
            let row0 = &self.data[r0 * cols..(r0 + 1) * cols];
            let row1 = &self.data[(r0 + 1) * cols..(r0 + 2) * cols];
            let row2 = &self.data[(r0 + 2) * cols..(r0 + 3) * cols];
            let row3 = &self.data[(r0 + 3) * cols..(r0 + 4) * cols];
            let mut s0 = [0.0f32; 8];
            let mut s1 = [0.0f32; 8];
            let mut s2 = [0.0f32; 8];
            let mut s3 = [0.0f32; 8];
            let c8 = cols / 8;
            for c in 0..c8 {
                let j = c * 8;
                for lane in 0..8 {
                    let qv = q[j + lane];
                    s0[lane] += row0[j + lane] * qv;
                    s1[lane] += row1[j + lane] * qv;
                    s2[lane] += row2[j + lane] * qv;
                    s3[lane] += row3[j + lane] * qv;
                }
            }
            let mut a0: f32 = s0.iter().sum();
            let mut a1: f32 = s1.iter().sum();
            let mut a2: f32 = s2.iter().sum();
            let mut a3: f32 = s3.iter().sum();
            for j in (c8 * 8)..cols {
                let qv = q[j];
                a0 += row0[j] * qv;
                a1 += row1[j] * qv;
                a2 += row2[j] * qv;
                a3 += row3[j] * qv;
            }
            out[r0] = a0;
            out[r0 + 1] = a1;
            out[r0 + 2] = a2;
            out[r0 + 3] = a3;
        }
        for (r, dst) in out.iter_mut().enumerate().skip(r_blocks * 4) {
            let row = &self.data[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for j in 0..cols {
                sum += row[j] * q[j];
            }
            *dst = sum;
        }
    }

    /// Optional unrotated pass-through (ablation-only: `feature = "ablation"`).
    #[cfg(feature = "ablation")]
    #[inline]
    pub fn rotate_if_some<'a>(rot: Option<&Self>, q: &'a [f32]) -> Cow<'a, [f32]> {
        match rot {
            Some(r) => Cow::Owned(r.rotate_query(q)),
            None => Cow::Borrowed(q),
        }
    }

    /// Batched ingest projection: `Y = X * Q^T` using `matrixmultiply::sgemm` with
    /// Rayon outer parallelism across row blocks (zero intermediate corpus copy on disk).
    pub fn rotate_batch(&self, x: &[f32], n_rows: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_rows * self.rows];
        self.rotate_batch_into(x, n_rows, &mut out);
        out
    }

    /// Batched ingest projection into a caller-provided buffer (`out.len() == n_rows * self.rows`).
    pub fn rotate_batch_into(&self, x: &[f32], n_rows: usize, out: &mut [f32]) {
        assert_eq!(
            x.len(),
            n_rows * self.cols,
            "rotate_batch: x.len() != n_rows * cols"
        );
        assert_eq!(
            out.len(),
            n_rows * self.rows,
            "rotate_batch_into: out.len() != n_rows * rows"
        );
        if n_rows == 0 {
            return;
        }
        let rows = self.rows;
        let cols = self.cols;
        let q_ptr = self.data.as_ptr() as usize;
        const BLOCK_ROWS: usize = 256;

        out.par_chunks_mut(BLOCK_ROWS * rows)
            .enumerate()
            .for_each(|(bi, out_chunk)| {
                let start_row = bi * BLOCK_ROWS;
                let m = out_chunk.len() / rows;
                let x_chunk = &x[start_row * cols..(start_row + m) * cols];
                // Y[m × rows] = X[m × cols] · Q^T[cols × rows]
                // Q is stored row-major [rows × cols], so Q^T has row stride = 1, col stride = cols.
                unsafe {
                    matrixmultiply::sgemm(
                        m,
                        cols,
                        rows,
                        1.0,
                        x_chunk.as_ptr(),
                        cols as isize,
                        1,
                        q_ptr as *const f32,
                        1,
                        cols as isize,
                        0.0,
                        out_chunk.as_mut_ptr(),
                        rows as isize,
                        1,
                    );
                }
            });
    }

    /// Rotate a single document and subtract `μ_rot` (`y_x = Q x - μ_rot`) when [`Self::mean_rot`]
    /// is present (falls back to `Q x` on legacy v1 rotations without `mean_rot`).
    ///
    /// Removes shared anisotropic cone offsets parked in low-variance retained PCA axes while
    /// preserving exact inner-product ranking against uncentered rotated queries `Q q`:
    /// `⟨Q q, Q x - μ_rot⟩ + query_score_bias(Q q) == ⟨q, x⟩`.
    #[inline]
    pub fn rotate_doc_centered(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        self.rotate_doc_centered_into(x, &mut out);
        out
    }

    /// In-place single-document centered rotation (`out = Q x - μ_rot`).
    #[inline]
    pub fn rotate_doc_centered_into(&self, x: &[f32], out: &mut [f32]) {
        self.rotate_query_into(x, out);
        if let Some(mu) = self.mean_rot.as_deref() {
            for (dst, &m) in out.iter_mut().zip(mu.iter()) {
                *dst -= m;
            }
        }
    }

    /// Batched centered document projection: `Y = X Q^T - 1 μ_rot^T` when [`Self::mean_rot`]
    /// is present (falls back to [`Self::rotate_batch`] on legacy v1 rotations).
    pub fn rotate_batch_centered(&self, x: &[f32], n_rows: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_rows * self.rows];
        self.rotate_batch_centered_into(x, n_rows, &mut out);
        out
    }

    /// Batched centered document projection into a caller-provided buffer.
    pub fn rotate_batch_centered_into(&self, x: &[f32], n_rows: usize, out: &mut [f32]) {
        self.rotate_batch_into(x, n_rows, out);
        if let Some(mu) = self.mean_rot.as_deref() {
            let rows = self.rows;
            out.par_chunks_exact_mut(rows).for_each(|row| {
                for (dst, &m) in row.iter_mut().zip(mu.iter()) {
                    *dst -= m;
                }
            });
        }
    }
}

/// Householder tridiagonalization of a symmetric `n × n` matrix `z` (EISPACK `tred2`).
///
/// On return, `d` holds the diagonal, `e` holds the off-diagonal (`e[0] = 0`), and `z` holds
/// the orthogonal similarity transform whose columns map tridiagonal eigenvectors back to `z`.
fn tred2(z: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64]) {
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let mut scale = 0.0f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    let v = z[i * n + k] / scale;
                    z[i * n + k] = v;
                    h += v * v;
                }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0f64;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0f64;
                    let row_j = j * n;
                    let row_i = i * n;
                    for k in 0..=j {
                        g_acc += z[row_j + k] * z[row_i + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[row_i + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[row_i + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let fj = z[i * n + j];
                    let gj = e[j] - hh * fj;
                    e[j] = gj;
                    let row_j = j * n;
                    let row_i = i * n;
                    for k in 0..=j {
                        z[row_j + k] -= fj * e[k] + gj * z[row_i + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }

    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }
}

/// Implicit QL eigensolver with Wilkinson shift (EISPACK `tql2`), operating on row-major
/// eigenvectors `zt` (`zt[i*n .. (i+1)*n]` is eigenvector `i`) for contiguous SIMD updates.
fn tql2_row_major(d: &mut [f64], e: &mut [f64], zt: &mut [f64], n: usize) -> Result<(), String> {
    if n <= 1 {
        return Ok(());
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(format!("tql2 failed to converge at eigenvalue {l}"));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut broke_early = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke_early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                // Contiguous row-major Givens rotation on eigenvectors `i` and `i + 1`.
                let (head, tail) = zt.split_at_mut((i + 1) * n);
                let row_i = &mut head[i * n..(i + 1) * n];
                let row_ip1 = &mut tail[0..n];
                for k in 0..n {
                    let f_k = row_ip1[k];
                    let v_k = row_i[k];
                    row_ip1[k] = s * v_k + c * f_k;
                    row_i[k] = c * v_k - s * f_k;
                }
            }
            if broke_early {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok(())
}

fn apply_cold_start_orthogonal_mix(v: &mut [f32], seed: u64) {
    let d = v.len();
    if d <= 1 {
        return;
    }
    for (i, x) in v.iter_mut().enumerate() {
        *x *= cold_start_rademacher(seed, i);
    }
    cold_start_block_fwht(v);
    if !d.is_power_of_two() {
        let shift = (d / 3).max(1);
        v.rotate_left(shift);
        for (i, x) in v.iter_mut().enumerate() {
            *x *= cold_start_rademacher(seed ^ 0xA5A5_5A5A_1234_5678, i);
        }
        cold_start_block_fwht(v);
    }
}

fn cold_start_block_fwht(v: &mut [f32]) {
    let mut offset = 0usize;
    let mut rem = v.len();
    while rem > 0 {
        let blk = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        crate::rotate::fwht_inplace(&mut v[offset..offset + blk]);
        offset += blk;
        rem -= blk;
    }
}

#[inline]
fn cold_start_rademacher(seed: u64, idx: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(idx as u64)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 27;
    if x & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    /// Build a genuine random orthogonal matrix via Householder reflections
    /// (deterministic, fast, exact Q^T Q = I to < 1e-6).
    fn random_orthogonal(dims: usize, seed: u64) -> OrthogonalRotation {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut q = vec![0.0f32; dims * dims];
        for i in 0..dims {
            q[i * dims + i] = 1.0;
        }
        for _ in 0..24 {
            let mut u = vec![0.0f32; dims];
            let mut norm2 = 0.0f64;
            for x in &mut u {
                let v: f32 = rng.gen_range(-1.0..1.0);
                *x = v;
                norm2 += (v as f64) * (v as f64);
            }
            let inv = (1.0 / norm2.sqrt()) as f32;
            for x in &mut u {
                *x *= inv;
            }
            let mut uq = vec![0.0f32; dims];
            for r in 0..dims {
                let ur = u[r];
                let row = &q[r * dims..(r + 1) * dims];
                for c in 0..dims {
                    uq[c] += ur * row[c];
                }
            }
            for r in 0..dims {
                let s = 2.0 * u[r];
                let row = &mut q[r * dims..(r + 1) * dims];
                for c in 0..dims {
                    row[c] -= s * uq[c];
                }
            }
        }
        OrthogonalRotation::from_row_major(dims, dims, q).unwrap()
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn orthogonal_768_preserves_inner_product_to_1e5() {
        let dims = 768;
        let rot = random_orthogonal(dims, 42);
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let mut make_unit = || {
            let mut v: Vec<f32> = (0..dims).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let n = dot(&v, &v).sqrt();
            for x in &mut v {
                *x /= n;
            }
            v
        };
        for _ in 0..16 {
            let q = make_unit();
            let d = make_unit();
            let raw_ip = dot(&q, &d);
            let rq = rot.rotate_query(&q);
            let rd = rot.rotate_query(&d);
            let rot_ip = dot(&rq, &rd);
            assert!(
                (raw_ip - rot_ip).abs() < 1e-5,
                "IP invariance violated: raw={raw_ip} rot={rot_ip} diff={}",
                (raw_ip - rot_ip).abs()
            );
        }
    }

    #[test]
    fn rotate_batch_matches_rotate_query() {
        let dims = 768;
        let n = 300;
        let rot = random_orthogonal(dims, 7);
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let x: Vec<f32> = (0..n * dims).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let y_batch = rot.rotate_batch(&x, n);
        for i in [0, 1, 127, 255, 256, 299] {
            let y_single = rot.rotate_query(&x[i * dims..(i + 1) * dims]);
            let y_b = &y_batch[i * dims..(i + 1) * dims];
            for d in 0..dims {
                assert!(
                    (y_single[d] - y_b[d]).abs() < 1e-4,
                    "batch vs query mismatch at row {i} dim {d}: {} vs {}",
                    y_single[d],
                    y_b[d]
                );
            }
        }
    }

    #[test]
    fn save_load_roundtrip_and_recommended_stage2_dims() {
        let dir = tempfile::tempdir().unwrap();
        assert!(OrthogonalRotation::load_dir(dir.path()).unwrap().is_none());

        let rot = OrthogonalRotation::from_row_major_with_rank(
            768,
            768,
            random_orthogonal(768, 5).as_slice().to_vec(),
            512,
        )
        .unwrap();
        rot.save_dir(dir.path()).unwrap();
        let loaded = OrthogonalRotation::load_dir(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.rows(), 768);
        assert_eq!(loaded.cols(), 768);
        assert_eq!(loaded.recommended_stage2_dims(), 512);
        assert_eq!(loaded.as_slice(), rot.as_slice());

        #[cfg(feature = "ablation")]
        {
            let v = vec![1.0f32; 64];
            let borrowed = OrthogonalRotation::rotate_if_some(None, &v);
            assert!(matches!(borrowed, Cow::Borrowed(_)));
            assert_eq!(&*borrowed, v.as_slice());
        }
    }

    #[test]
    fn auto_rank_selects_512_on_rank512_and_768_on_full_rank() {
        // 1. Direct spectrum test: synthetic rank-512 vs full-rank 768-d covariance spectra.
        let mut rank512_vars = vec![0.0f64; 768];
        for (i, v) in rank512_vars.iter_mut().take(512).enumerate() {
            // Smoothly decaying variance across the active 512 subspace, 0 beyond 512.
            *v = 1.0 / (1.0 + (i as f64) * 0.01);
        }
        assert_eq!(auto_stage2_dims_from_variances(&rank512_vars, 768), 512);

        let full_rank_vars: Vec<f64> = (0..768).map(|i| 1.0 / (1.0 + (i as f64) * 0.005)).collect();
        assert_eq!(auto_stage2_dims_from_variances(&full_rank_vars, 768), 768);

        // 2. End-to-end fit_svd_from_sample on a genuine rank-512 768-d sample
        //    (projected through a random orthogonal basis so axes are fully mixed).
        let dims = 768;
        let n = 1024;
        let basis = random_orthogonal(dims, 123);
        let mut rng = ChaCha8Rng::seed_from_u64(456);
        let mut latent = vec![0.0f32; n * dims];
        for r in 0..n {
            for c in 0..512 {
                latent[r * dims + c] = rng.gen_range(-1.0..1.0);
            }
            // Dims 512..768 are strictly zero (structural rank-512 invariant).
        }
        let sample_rank512 = basis.rotate_batch(&latent, n);
        let fit512 = OrthogonalRotation::fit_svd_from_sample(&sample_rank512, n, dims).unwrap();
        assert_eq!(
            fit512.recommended_stage2_dims(),
            512,
            "expected auto-rank=512 on rank-512 768-d sample"
        );
        // Verify fitted Q preserves inner products to < 1e-4.
        let q0 = &sample_rank512[0..dims];
        let q1 = &sample_rank512[dims..2 * dims];
        let raw_ip = dot(q0, q1);
        let rot_ip = dot(&fit512.rotate_query(q0), &fit512.rotate_query(q1));
        assert!((raw_ip - rot_ip).abs() < 1e-4, "raw={raw_ip} rot={rot_ip}");

        // 3. End-to-end fit_svd_from_sample on a full-rank 768-d sample.
        let full_sample: Vec<f32> = (0..n * dims).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let fit768 = OrthogonalRotation::fit_svd_from_sample(&full_sample, n, dims).unwrap();
        assert_eq!(
            fit768.recommended_stage2_dims(),
            768,
            "expected auto-rank=768 on full-rank 768-d sample"
        );
    }

    #[test]
    fn centered_rotation_preserves_ranking_and_removes_cone_offset() {
        let dims = 256;
        let active = 192;
        let n = 512;
        let basis = random_orthogonal(dims, 77);
        let mut rng = ChaCha8Rng::seed_from_u64(88);

        // Build an anisotropic cone (||mu|| ~= 0.75) inside the active subspace,
        // mirroring Gemma-2's narrow-cone geometry.
        let mut mean_latent = vec![0.0f32; dims];
        mean_latent[active - 1] = 0.75;
        let mut latent = vec![0.0f32; n * dims];
        for r in 0..n {
            for c in 0..active {
                let scale = 0.06 / (1.0 + (c as f32) * 0.02);
                latent[r * dims + c] = mean_latent[c] + rng.gen_range(-scale..scale);
            }
        }
        let sample = basis.rotate_batch(&latent, n);
        let rot = OrthogonalRotation::fit_svd_from_sample(&sample, n, dims).unwrap();
        assert!(rot.mean_rot().is_some());

        // 1. Exact inner-product identity: <Q q, Q x - mu_rot> + bias == <q, x>.
        let q = &sample[0..dims];
        let q_rot = rot.rotate_query(q);
        let bias = rot.query_score_bias(&q_rot);
        let centered_batch = rot.rotate_batch_centered(&sample, n);
        for r in 1..16 {
            let x = &sample[r * dims..(r + 1) * dims];
            let exact_ip = dot(q, x);
            let single_c = rot.rotate_doc_centered(x);
            let batch_c = &centered_batch[r * dims..(r + 1) * dims];
            for (d, (&a, &b)) in single_c.iter().zip(batch_c.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "row {r} dim {d}: single={a} batch={b}"
                );
            }
            let recon_ip = dot(&q_rot, &single_c) + bias;
            assert!(
                (exact_ip - recon_ip).abs() < 1e-4,
                "row {r}: exact={exact_ip} recon={recon_ip}"
            );
        }

        // 2. Centered tail [128..192] energy is dramatically lower than uncentered tail.
        let uncentered_batch = rot.rotate_batch(&sample, n);
        let tail_energy = |buf: &[f32]| -> f64 {
            buf.chunks_exact(dims)
                .map(|row| {
                    row[128..192]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                })
                .sum::<f64>()
                / (n as f64)
        };
        let e_uncentered = tail_energy(&uncentered_batch);
        let e_centered = tail_energy(&centered_batch);
        assert!(
            e_centered < e_uncentered * 0.1,
            "expected centered tail energy << uncentered: centered={e_centered:.6} uncentered={e_uncentered:.6}"
        );

        // 3. v2 save/load roundtrip preserves mean_rot; v1 (no mean) still loads with None.
        let dir = tempfile::tempdir().unwrap();
        rot.save_dir(dir.path()).unwrap();
        let loaded = OrthogonalRotation::load_dir(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.mean_rot(), rot.mean_rot());
        assert_eq!(loaded.as_slice(), rot.as_slice());

        let v1_dir = tempfile::tempdir().unwrap();
        let v1 = OrthogonalRotation::from_row_major(dims, dims, rot.as_slice().to_vec()).unwrap();
        assert!(v1.mean_rot().is_none());
        v1.save_dir(v1_dir.path()).unwrap();
        let loaded_v1 = OrthogonalRotation::load_dir(v1_dir.path())
            .unwrap()
            .unwrap();
        assert!(loaded_v1.mean_rot().is_none());
        assert_eq!(loaded_v1.query_score_bias(&q_rot), 0.0);
    }

    fn assert_qtq_identity(rot: &OrthogonalRotation, tol: f64) {
        let d = rot.rows();
        assert_eq!(rot.cols(), d);
        let q = rot.as_slice();
        let mut qtq = vec![0.0_f64; d * d];
        for r in 0..d {
            let row = &q[r * d..(r + 1) * d];
            for i in 0..d {
                let ri = row[i] as f64;
                let dst = &mut qtq[i * d..(i + 1) * d];
                for j in 0..d {
                    dst[j] += ri * (row[j] as f64);
                }
            }
        }
        for i in 0..d {
            for j in 0..d {
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (qtq[i * d + j] - expected).abs();
                assert!(
                    err < tol,
                    "Q^T Q[{i}, {j}] = {} != {expected} (err={err}, dims={d})",
                    qtq[i * d + j]
                );
            }
        }
    }

    #[test]
    fn cold_start_orthogonal_is_exact_at_64_and_768() {
        for dims in [64usize, 768] {
            let rot = OrthogonalRotation::cold_start_orthogonal(dims);
            assert_eq!(rot.rows(), dims);
            assert_eq!(rot.cols(), dims);
            assert_eq!(rot.recommended_stage2_dims(), dims);
            assert!(rot.mean_rot().is_none());
            assert_qtq_identity(&rot, 1e-5);

            // Verify non-trivial cross-block mixing and inner-product preservation.
            let mut rng = ChaCha8Rng::seed_from_u64(2026 + dims as u64);
            let a: Vec<f32> = (0..dims).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let b: Vec<f32> = (0..dims).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let ip_raw = dot(&a, &b);
            let ip_rot = dot(&rot.rotate_query(&a), &rot.rotate_query(&b));
            assert!(
                (ip_raw - ip_rot).abs() < 1e-3,
                "dims={dims}: raw={ip_raw} rot={ip_rot}"
            );
        }
    }

    #[test]
    fn fit_or_cold_start_handles_below_and_above_64_rows() {
        let dims = 128;
        let mut rng = ChaCha8Rng::seed_from_u64(909);

        // 0 rows: cold-start orthogonal, mean_rot is None even if centered=true.
        let r0 = OrthogonalRotation::fit_or_cold_start(&[], 0, dims, true).unwrap();
        assert_eq!(r0.recommended_stage2_dims(), dims);
        assert!(r0.mean_rot().is_none());
        assert_qtq_identity(&r0, 1e-5);

        // < 64 rows (16 rows): cold-start orthogonal; centered=true attaches sample mean_rot,
        // centered=false leaves mean_rot=None.
        let small_n = 16;
        let small_sample: Vec<f32> = (0..small_n * dims)
            .map(|_| rng.gen_range(-0.5..1.5))
            .collect();
        let r_small_c =
            OrthogonalRotation::fit_or_cold_start(&small_sample, small_n, dims, true).unwrap();
        assert_eq!(r_small_c.recommended_stage2_dims(), dims);
        assert!(r_small_c.mean_rot().is_some());
        assert_qtq_identity(&r_small_c, 1e-5);

        let r_small_u =
            OrthogonalRotation::fit_or_cold_start(&small_sample, small_n, dims, false).unwrap();
        assert!(r_small_u.mean_rot().is_none());
        assert_eq!(r_small_u.as_slice(), r_small_c.as_slice());

        // >= 64 rows (128 rows, rank-64 subspace): fits covariance SVD and auto-ranks to 64.
        let large_n = 128;
        let basis = random_orthogonal(dims, 55);
        let mut latent = vec![0.0f32; large_n * dims];
        for r in 0..large_n {
            for c in 0..64 {
                latent[r * dims + c] = 0.5 + rng.gen_range(-0.25..0.25);
            }
        }
        let large_sample = basis.rotate_batch(&latent, large_n);
        let r_large_c =
            OrthogonalRotation::fit_or_cold_start(&large_sample, large_n, dims, true).unwrap();
        assert_eq!(r_large_c.recommended_stage2_dims(), 64);
        assert!(r_large_c.mean_rot().is_some());
        assert_qtq_identity(&r_large_c, 1e-4);

        let r_large_u =
            OrthogonalRotation::fit_or_cold_start(&large_sample, large_n, dims, false).unwrap();
        assert_eq!(r_large_u.recommended_stage2_dims(), 64);
        assert!(r_large_u.mean_rot().is_none());
        assert_eq!(r_large_u.as_slice(), r_large_c.as_slice());

        // Validation errors.
        assert!(OrthogonalRotation::fit_or_cold_start(&[], 0, 0, false).is_err());
        assert!(OrthogonalRotation::fit_or_cold_start(&[1.0; 10], 2, dims, false).is_err());
    }
}
