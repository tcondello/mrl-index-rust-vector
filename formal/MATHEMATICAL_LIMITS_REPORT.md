# Machine-Checked Mathematical Limits of `mrl-index` (Lean 4 + Mathlib)

> **Toolchain:** Lean `4.36.0` + Mathlib `v4.36.0` · **Verification Status:** `29 / 29` theorems machine-checked (`lake build` exits `0`), **0 `sorry`**, **0 custom `axiom`s** (audited via `#print axioms`: strictly `[propext, Classical.choice, Quot.sound]` / `[propext]`).

## 1. Executive Summary

`mrl-index` locks a single, opinionated vertical stack for local-first billion-scale vector + text retrieval:
1. Mandatory zero-mean covariance SVD rotation `Q ∈ O(D)` (`src/rotation.rs`, `AUTO_RANK_VARIANCE_THRESHOLD = 0.999`).
2. `PaxBlock64` v2 Stage-1 compact bitplanes (`64 B/vec` = 4-bit `EdenProd` prefix `0..64`, 1-bit `RaBitQ` mid-band `64..192`, folded 1-bit tail `192..768` with `B = 9` blocks and `DEFAULT_STRATUM4_WEIGHT = 0.20`).
3. Cauchy–Schwarz multi-stratum pruning (`cs_tolerance = 1.0`, `src/scan.rs`).
4. Auto-rank `Stage2Bits::Bit8` (`Int8`, `4 + d₂` B/vec) NVMe refinement (`ParallelPread`, `0 GiB` extra RAM, `src/stage2.rs`).

This formalization maps all six mathematical pillars of `mrl-index` into parametric Lean 4 theorems (over general dimension $D$, rank $d_2$, fold factor $B$, bit-width $b$, spectrum $\lambda$, and score margin $\Delta$) and instantiates every proven bound against the real `google/embeddinggemma-2` rotated spectrum from `astr010/enwiki-embeddinggemma2-mrl-index` (`N = 6,407,418`).

---

## 2. Machine-Checked Theorem Inventory

| Module | Lean 4 Theorem | Rust Ground Truth | Key Proven Guarantee |
| :--- | :--- | :--- | :--- |
| **1. `IsometryAndTruncation`** | `ortho_inner_preserve`, `ortho_norm_preserve` | `src/rotation.rs` (`OrthogonalRotation`) | $\langle Qx, Qq \rangle = \langle x, q \rangle$ and $\|Qx\|_2 = \|x\|_2$ for $Q^\top Q = I$ |
| **1. `IsometryAndTruncation`** | `truncation_ip_error_bound` | `src/rotation.rs` (`stage2_dims`) | $|\langle x, q \rangle - \langle x_{:d_2}, q_{:d_2} \rangle| \le \|x_{>d_2}\|_2 \|q_{>d_2}\|_2$ |
| **1. `IsometryAndTruncation`** | `expected_truncation_mse_bound`, `exact_zero_error_rank_r` | `AUTO_RANK_VARIANCE_THRESHOLD = 0.999` | Tail MSE $\le \varepsilon \|q_{>d_2}\|_2^2$; **exact $0$ error** when $r \le d_2$ |
| **2. `TailFoldShrinkage`** | `folded_tail_mse_decomp`, `unattenuated_fold_variance_growth` | `src/rotate.rs` (`fold_tail`, `B = 9`) | $\text{MSE}(w) = (1-w)^2 S^2 + w^2 (B-1) V_{\text{cross}}$; $w=1$ grows linearly in $B$ |
| **2. `TailFoldShrinkage`** | `optimal_tail_weight`, `optimal_tail_weight_unique`, `optimal_tail_weight_antitone` | `DEFAULT_STRATUM4_WEIGHT = 0.20` | Unique minimizer $w^* = S^2 / (S^2 + (B-1) V_{\text{cross}})$, decreasing in $B$ |
| **2. `TailFoldShrinkage`** | `optimal_tail_weight_le_inv_sqrt_B`, `optimal_tail_weight_with_1bit_noise` | `src/rotate.rs` | $w^* \le 1/\sqrt{B} = 1/3$ at unit SNR; 1-bit noise $V_q > 0$ strictly lowers $w^*$ |
| **3. `Stage2RankPreservation`** | `affine_quant_ip_error_bound`, `affine_quant_ip_l2_bound` | `src/stage2.rs` (`Stage2Bits::Bit8`) | $|\langle \hat{x}_b, q \rangle - \langle x, q \rangle| \le \frac{R}{2(2^b-1)}\|q\|_1$ and $\le \frac{R}{2(2^b-1)}\sqrt{d_2}\|q\|_2$ |
| **3. `Stage2RankPreservation`** | `rank_preservation_from_margin` | `src/stage2.rs` (`rerank_top_k`) | Error $< \Delta / 2 \implies \hat{s}(x^+, q) > \hat{s}(x^-, q)$ (zero rank inversions) |
| **3. `Stage2RankPreservation`** | `int8_vs_int4_error_ratio`, `int8_vs_int4_variance_ratio` | `Bit8` vs `Bit4` | Exact **$17\times$** error tightening and **$289\times$** variance reduction |
| **4. `PruningSoundness`** | `cs_pruning_sound`, `cs_pruning_preserves_top` | `src/scan.rs` (`stage_cs_tail`) | Sound 3-band pruning never drops any true vector with $s \ge \tau$ |
| **4. `PruningSoundness`** | `cs_tolerance_monotone_survivors`, `cs_tolerance_one_tightest_sound` | `cs_tolerance = 1.0` | $c > 1$ only enlarges false-positive survivors; $c = 1.0$ is tightest sound bound |
| **5. `BitAllocation`** | `mrl_vs_isotropic_distortion` | `src/block.rs` (`PaxBlock64` strata) | AM-GM lower bound $c K (\prod \sigma_j^2)^{1/K} 2^{-2 B_{\text{bits}} / K}$ |
| **5. `BitAllocation`** | `skewed_spectrum_strictly_beats_isotropic` | MRL front-loaded allocation | Strict AM-GM: $(\prod \sigma_j^2)^{1/K} < 1/K$ for any non-uniform spectrum |
| **6. `ShortlistAndFootprint`** | `shortlist_intruder_band`, `shortlist_coverage_bound` | `shortlist_cand = 1024` | Bounded Stage-1 error $\varepsilon_1$ restricts intruders to $2\varepsilon_1$ band; $|B| < L \implies$ 100% inclusion |
| **6. `ShortlistAndFootprint`** | `paxblock64_bytes_per_vec`, `ram_compression_vs_f32_768`, `stage2_int8_auto_rank_512_savings`, `footprint_scaling_exact` | `src/block.rs`, `src/stage2.rs` | Exact `64 B/vec` (**`48×`** RAM compression vs `f32`) and **`> 33.15%`** NVMe savings (`516` vs `772 B/vec`) |

---

## 3. Numerical Instantiations on Real `google/embeddinggemma-2` Spectra

Generated reproducibly by `formal/scripts/instantiate_bounds.py` against `bench_indexes/enwiki_gemma2_mrl/` (`6.41M` articles, `rotation.f32`, `eval/query_embeddings.bin`, and `10,000` sampled `stage2.bin` rows; saved in `formal/scripts/instantiated_bounds.json`):

### 3.1 Orthogonal Isometry & Rank-512 Exactness (Module 1)
- Loaded `rotation.f32` (`768 × 768`): $\max |Q^\top Q - I| = 1.13 \times 10^{-8}$; max pairwise query inner-product drift $\max |\langle Q q_i, Q q_j \rangle - \langle q_i, q_j \rangle| = 8.18 \times 10^{-9}$.
- Energy fraction in the truncated tail `512..768`: **$2.93 \times 10^{-14}$** (deterministic Cauchy–Schwarz truncation bound $\le 1.71 \times 10^{-7}$), confirming `exact_zero_error_rank_r` for `google/embeddinggemma-2`'s structural rank-512 hidden width.

### 3.2 Folded-Tail Wiener Shrinkage at `B = 9` (Module 2)
- Unattenuated folding ($w = 1$) incurs **$3.0\times$–$9.0\times$ higher MSE** than $w^*$ across SNR $\in [1, 4]$, explaining the empirical recall collapse (`0.952 → 0.805`) without shrinkage.
- Adding 1-bit sign-quantization noise ($\approx (\pi/2 - 1)$ relative variance) shifts the optimal weight strictly downward (`optimal_tail_weight_with_1bit_noise`): at $\text{SNR} = 4$, $w^*$ drops from $1/\sqrt{9} = 0.3333$ to **`0.2122`**, matching the empirically locked `DEFAULT_STRATUM4_WEIGHT = 0.20`.

### 3.3 Stage-2 `Int8` vs. `Int4` Rank Preservation (Module 3)
On `10,000` real `stage2.bin` rows (`d₂ = 512`, `516 B/vec`), mean vector range $R = 0.4458$ (`p95 = 0.4740`), mean query norms $\|q\|_1 = 16.51$, $\|q\|_2 = 1.0000$:

| Metric | `Int4` (`b = 4`, 15 levels) | `Int8` (`b = 8`, 255 levels) | Proven Ratio |
| :--- | :---: | :---: | :---: |
| Worst-case $\ell_1$ IP error bound | `0.2453` | **`0.0144`** | **`17.0×`** (`int8_vs_int4_error_ratio`) |
| Worst-case $\ell_2$ IP error bound | `0.3363` | **`0.0198`** | **`17.0×`** |
| RMS IP error ($\delta_b / \sqrt{12} \cdot \|q\|_2$) | `0.00858` | **`0.000505`** | **`17.0×`** (**`289.0×`** variance) |

At typical top-10 score margins $\Delta \approx 0.002\text{–}0.01$, `Int8` RMS error (`0.000505`) comfortably satisfies $|e| < \Delta / 2$ (`rank_preservation_from_margin`), whereas `Int4` (`0.00858`) induces frequent rank inversions.

### 3.4 Exact RAM & NVMe Footprint Scaling (Module 6)

| Corpus Scale | `PaxBlock64` RAM (`64 B/vec`) | `f32` Flat RAM (`3,072 B/vec`) | RAM Compression | Stage-2 `Int8` `512-d` Disk (`516 B/vec`) | Stage-2 `Int8` `768-d` Disk (`772 B/vec`) | NVMe Savings |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **1M MS MARCO** | `0.060 GiB` | `2.86 GiB` | **`48×`** | `0.48 GiB` | `0.72 GiB` | **`33.16%`** |
| **6.41M EnWiki** | `0.382 GiB` | `18.33 GiB` | **`48×`** | `3.08 GiB` | `4.61 GiB` | **`33.16%`** |
| **37M FineWeb-Edu** | `2.205 GiB` | `105.86 GiB` | **`48×`** | `17.78 GiB` | `26.60 GiB` | **`33.16%`** |
| **61.55M USearchWiki** | `3.669 GiB` | `176.10 GiB` | **`48×`** | `29.58 GiB` | `44.25 GiB` | **`33.16%`** |

---

## 4. Reproducibility

```bash
# 1. Verify all 6 Lean 4 modules (0 sorry, 0 custom axioms)
cd formal && lake exe cache get && lake build

# 2. Re-run numerical instantiations against local index spectra
python3 formal/scripts/instantiate_bounds.py
```
