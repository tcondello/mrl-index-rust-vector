//! Dense GEMM and activation kernels for `Gemma2Embedder`.

use rayon::prelude::*;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn vvtanhf(y: *mut f32, x: *const f32, n: *const i32);
    fn BLASSetThreading(threading: i32) -> i32;
}

#[cfg(target_os = "macos")]
#[inline]
fn ensure_blas_single_threaded() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| unsafe {
        // BLAS_THREADING_SINGLE_THREADED = 1: prevents Accelerate's internal GCD pool
        // from contending with Rayon's worker threads while keeping hardware AMX active.
        BLASSetThreading(1);
    });
}

/// Compute `C = A · B^T` where `A` is `[m, k]` row-major and `B` is `[n, k]` row-major,
/// writing `[m, n]` row-major into `C`.
///
/// On macOS, dispatches to Apple Silicon's AMX hardware coprocessor via `Accelerate`'s
/// `cblas_sgemm`, parallelized across `rayon` row chunks when `m >= 128`.
#[inline]
pub fn gemm_nt_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        ensure_blas_single_threaded();
        if m >= 128 && m * n * k >= 4_000_000 {
            let num_threads = rayon::current_num_threads().max(1);
            let chunk_m = ((m + num_threads - 1) / num_threads).max(32);
            a.par_chunks(chunk_m * k)
                .zip(c.par_chunks_mut(chunk_m * n))
                .for_each(|(a_sub, c_sub)| {
                    let sub_m = a_sub.len() / k;
                    unsafe {
                        cblas_sgemm(
                            101,
                            111,
                            112,
                            sub_m as i32,
                            n as i32,
                            k as i32,
                            1.0,
                            a_sub.as_ptr(),
                            k as i32,
                            b.as_ptr(),
                            k as i32,
                            0.0,
                            c_sub.as_mut_ptr(),
                            n as i32,
                        );
                    }
                });
        } else {
            unsafe {
                // CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112
                cblas_sgemm(
                    101,
                    111,
                    112,
                    m as i32,
                    n as i32,
                    k as i32,
                    1.0,
                    a.as_ptr(),
                    k as i32,
                    b.as_ptr(),
                    k as i32,
                    0.0,
                    c.as_mut_ptr(),
                    n as i32,
                );
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                let b_row = &b[j * k..(j + 1) * k];
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a_row[p] * b_row[p];
                }
                c_row[j] = sum;
            }
        }
    }
}

/// Strided GEMM: `C = alpha * A · op(B) + beta * C` with custom row strides `lda`, `ldb`, `ldc`.
/// Used for zero-copy per-head attention `Q_h · K_h^T` and `scores · V_h` on AMX.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided_f32(
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    unsafe {
        ensure_blas_single_threaded();
        let tb = if trans_b { 112 } else { 111 };
        cblas_sgemm(
            101,
            111,
            tb,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
        );
    }

    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..m {
            let a_row = &a[i * lda..i * lda + k];
            let c_row = &mut c[i * ldc..i * ldc + n];
            if beta == 0.0 {
                c_row.fill(0.0);
            } else if beta != 1.0 {
                for v in c_row.iter_mut() {
                    *v *= beta;
                }
            }
            if trans_b {
                for j in 0..n {
                    let b_row = &b[j * ldb..j * ldb + k];
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        sum += a_row[p] * b_row[p];
                    }
                    c_row[j] += alpha * sum;
                }
            } else {
                for p in 0..k {
                    let a_val = alpha * a_row[p];
                    let b_row = &b[p * ldb..p * ldb + n];
                    for j in 0..n {
                        c_row[j] += a_val * b_row[j];
                    }
                }
            }
        }
    }
}

/// Vectorized `vForce` `gelu_tanh(gate[i]) * up[i]` in-place across L1-sized chunks.
#[inline]
pub(super) fn gelu_tanh_chunk(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_os = "macos")]
    {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        const CHUNK: usize = 2048;
        let mut arg = [0.0f32; CHUNK];
        let mut th = [0.0f32; CHUNK];
        let mut offset = 0usize;
        while offset < gate.len() {
            let len = (gate.len() - offset).min(CHUNK);
            let g_sub = &mut gate[offset..offset + len];
            let u_sub = &up[offset..offset + len];
            for i in 0..len {
                let x = g_sub[i];
                arg[i] = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
            }
            let n_i32 = len as i32;
            unsafe {
                vvtanhf(th.as_mut_ptr(), arg.as_ptr(), &n_i32);
            }
            for i in 0..len {
                g_sub[i] = 0.5 * g_sub[i] * (1.0 + th[i]) * u_sub[i];
            }
            offset += len;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..gate.len() {
            gate[i] = gelu_tanh(gate[i]) * up[i];
        }
    }
}

#[inline]
pub(super) fn gelu_tanh_mul_in_place(gate: &mut [f32], up: &[f32]) {
    const PAR_THRESHOLD: usize = 16_384;
    if gate.len() >= PAR_THRESHOLD {
        gate.par_chunks_mut(8192)
            .zip(up.par_chunks(8192))
            .for_each(|(g, u)| gelu_tanh_chunk(g, u));
    } else {
        gelu_tanh_chunk(gate, up);
    }
}

/// Configuration for the local `EmbeddingGemma-2` model.
#[inline]
pub(super) fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub(super) fn l2_normalize_slice(v: &mut [f32]) -> f32 {
    let mut n2 = 0.0f32;
    for &x in v.iter() {
        n2 += x * x;
    }
    let norm = n2.sqrt().max(1e-12);
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    norm
}
