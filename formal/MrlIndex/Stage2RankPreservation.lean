import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.MeanInequalities
import Mathlib.Tactic

/-!
# Module 3: Stage-2 Quantization Error & Top-k Rank Preservation

Formalizes `src/stage2.rs` (`Stage2Bits::Bit8` vs `Stage2Bits::Bit4`):
1. `affine_quant_ip_error_bound`: worst-case `ℓ₁` inner-product error bound
   `≤ R / (2 (2^b - 1)) · ‖q‖₁` for `b`-bit affine uniform quantization.
2. `affine_quant_ip_l2_bound`: tighter Cauchy–Schwarz `ℓ₂` bound
   `≤ R / (2 (2^b - 1)) · √d₂ · ‖q‖₂`.
3. `rank_preservation_from_margin`: exact zero-inversion guarantee when error `< Δ / 2`.
4. `int8_vs_int4_error_ratio` & `int8_vs_int4_variance_ratio`: exact `17×` error tightening
   and `289×` variance reduction upgrading Stage-2 from `Int4` (`15` levels) to `Int8` (`255` levels).
-/

namespace MrlIndex.Stage2RankPreservation

open scoped BigOperators

/-- Affine uniform quantization step size `δ_b = R / (2^b - 1)` for `b`-bit codes. -/
noncomputable def stepSize (R : ℝ) (b : ℕ) : ℝ :=
  R / ((2 : ℝ) ^ b - 1)

lemma two_pow_sub_one_pos {b : ℕ} (hb : 1 ≤ b) : (0 : ℝ) < (2 : ℝ) ^ b - 1 := by
  have h : (2 : ℝ) ^ 1 ≤ (2 : ℝ) ^ b := by
    exact_mod_cast Nat.pow_le_pow_right (by norm_num : 0 < 2) hb
  norm_num at h
  linarith

/-- **Theorem 3.1 (Affine `b`-Bit Quantization `ℓ₁` Inner-Product Error Bound):**
If every coordinate residual satisfies `|x_hat i - x i| ≤ δ_b / 2` where `δ_b = R / (2^b - 1)`,
then `|⟨x_hat, q⟩ - ⟨x, q⟩| ≤ (R / (2 (2^b - 1))) · ‖q‖₁`. -/
theorem affine_quant_ip_error_bound {d2 : ℕ} (x x_hat q : Fin d2 → ℝ)
    (R : ℝ) (b : ℕ) (hR : 0 ≤ R) (hb : 1 ≤ b)
    (herr : ∀ i : Fin d2, |x_hat i - x i| ≤ stepSize R b / 2) :
    |∑ i : Fin d2, x_hat i * q i - ∑ i : Fin d2, x i * q i| ≤
      (R / (2 * ((2 : ℝ) ^ b - 1))) * ∑ i : Fin d2, |q i| := by
  have hsub :
      ∑ i : Fin d2, x_hat i * q i - ∑ i : Fin d2, x i * q i =
        ∑ i : Fin d2, (x_hat i - x i) * q i := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsub]
  have htri : |∑ i : Fin d2, (x_hat i - x i) * q i| ≤
      ∑ i : Fin d2, |(x_hat i - x i) * q i| := Finset.abs_sum_le_sum_abs _ _
  have hstep_eq : stepSize R b / 2 = R / (2 * ((2 : ℝ) ^ b - 1)) := by
    unfold stepSize
    rw [div_div, mul_comm]
  have hbound : ∑ i : Fin d2, |(x_hat i - x i) * q i| ≤
      ∑ i : Fin d2, (R / (2 * ((2 : ℝ) ^ b - 1))) * |q i| := by
    apply Finset.sum_le_sum
    intro i _
    rw [abs_mul, ← hstep_eq]
    exact mul_le_mul_of_nonneg_right (herr i) (abs_nonneg _)
  rw [← Finset.mul_sum] at hbound
  have _ := hR
  have _ := hb
  exact le_trans htri hbound

/-- **Theorem 3.1b (Affine `b`-Bit Quantization `ℓ₂` / RMS Inner-Product Error Bound):**
Under bounded per-coordinate residuals `|x_hat i - x i| ≤ δ_b / 2`, Cauchy–Schwarz yields
`|⟨x_hat, q⟩ - ⟨x, q⟩| ≤ (R / (2 (2^b - 1))) · √d₂ · ‖q‖₂`. -/
theorem affine_quant_ip_l2_bound {d2 : ℕ} (x x_hat q : Fin d2 → ℝ)
    (R : ℝ) (b : ℕ) (hR : 0 ≤ R) (hb : 1 ≤ b)
    (herr : ∀ i : Fin d2, |x_hat i - x i| ≤ stepSize R b / 2) :
    |∑ i : Fin d2, x_hat i * q i - ∑ i : Fin d2, x i * q i| ≤
      (R / (2 * ((2 : ℝ) ^ b - 1))) * Real.sqrt (d2 : ℝ) * Real.sqrt (∑ i : Fin d2, (q i) ^ 2) := by
  have hden : 0 < (2 : ℝ) ^ b - 1 := two_pow_sub_one_pos hb
  have hc_nn : 0 ≤ R / (2 * ((2 : ℝ) ^ b - 1)) := by positivity
  have hsub :
      ∑ i : Fin d2, x_hat i * q i - ∑ i : Fin d2, x i * q i =
        ∑ i : Fin d2, (x_hat i - x i) * q i := by
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hsub]
  have hcs :
      (∑ i : Fin d2, (x_hat i - x i) * q i) ^ 2 ≤
        (∑ i : Fin d2, (x_hat i - x i) ^ 2) * (∑ i : Fin d2, (q i) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i ↦ x_hat i - x i) q
  have hstep_eq : stepSize R b / 2 = R / (2 * ((2 : ℝ) ^ b - 1)) := by
    unfold stepSize
    rw [div_div, mul_comm]
  have herr_sq :
      ∑ i : Fin d2, (x_hat i - x i) ^ 2 ≤ (d2 : ℝ) * (R / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 := by
    have h1 : ∑ i : Fin d2, (x_hat i - x i) ^ 2 ≤
        ∑ _i : Fin d2, (R / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 := by
      apply Finset.sum_le_sum
      intro i _
      have hi := herr i
      rw [hstep_eq] at hi
      have hsq : |x_hat i - x i| ^ 2 ≤ (R / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 :=
        sq_le_sq' (by linarith [abs_nonneg (x_hat i - x i)]) hi
      simpa [sq_abs] using hsq
    simpa [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] using h1
  have hq_nn : 0 ≤ ∑ i : Fin d2, (q i) ^ 2 := Finset.sum_nonneg (fun _ _ ↦ sq_nonneg _)
  have hprod :
      (∑ i : Fin d2, (x_hat i - x i) * q i) ^ 2 ≤
        ((R / (2 * ((2 : ℝ) ^ b - 1))) * Real.sqrt (d2 : ℝ) *
          Real.sqrt (∑ i : Fin d2, (q i) ^ 2)) ^ 2 := by
    have hcomb :
        (∑ i : Fin d2, (x_hat i - x i) ^ 2) * (∑ i : Fin d2, (q i) ^ 2) ≤
          (d2 : ℝ) * (R / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 * (∑ i : Fin d2, (q i) ^ 2) :=
      mul_le_mul_of_nonneg_right herr_sq hq_nn
    have hrhs_eq :
        ((R / (2 * ((2 : ℝ) ^ b - 1))) * Real.sqrt (d2 : ℝ) *
          Real.sqrt (∑ i : Fin d2, (q i) ^ 2)) ^ 2 =
        (d2 : ℝ) * (R / (2 * ((2 : ℝ) ^ b - 1))) ^ 2 * (∑ i : Fin d2, (q i) ^ 2) := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d2), Real.sq_sqrt hq_nn]
      ring
    linarith
  have hrhs_nn :
      0 ≤ (R / (2 * ((2 : ℝ) ^ b - 1))) * Real.sqrt (d2 : ℝ) *
        Real.sqrt (∑ i : Fin d2, (q i) ^ 2) := by positivity
  rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_sq hrhs_nn]
  exact Real.sqrt_le_sqrt hprod

/-- **Theorem 3.2 (Top-`k` Rank-Preservation from Score Margin):**
For any true top-`k` candidate with exact score `s_pos` and non-top-`k` candidate with exact
score `s_neg` separated by margin `Δ = s_pos - s_neg > 0`, if both approximate scores have
error strictly less than `Δ / 2`, then `s_hat_pos > s_hat_neg` (zero rank inversions). -/
theorem rank_preservation_from_margin
    (s_pos s_neg s_hat_pos s_hat_neg Δ : ℝ)
    (hΔ : s_pos - s_neg = Δ)
    (hpos : |s_hat_pos - s_pos| < Δ / 2)
    (hneg : |s_hat_neg - s_neg| < Δ / 2) :
    s_hat_neg < s_hat_pos := by
  have h1 := (abs_lt.mp hpos).1
  have h2 := (abs_lt.mp hneg).2
  linarith

/-- **Theorem 3.3 (Exact `Int8` vs `Int4` Error Tightening Ratio = `17×`):**
Upgrading Stage-2 from `b = 4` (`2^4 - 1 = 15`) to `b = 8` (`2^8 - 1 = 255`) reduces the
worst-case quantization step size (and IP error bound) by an exact factor of `255 / 15 = 17`. -/
theorem int8_vs_int4_error_ratio (R : ℝ) (hR : 0 < R) :
    stepSize R 4 / stepSize R 8 = 17 := by
  unfold stepSize
  have hRne : R ≠ 0 := ne_of_gt hR
  norm_num
  field_simp [hRne]
  norm_num

/-- **Corollary 3.3b (Exact `Int8` vs `Int4` Variance Reduction = `289×`):** -/
theorem int8_vs_int4_variance_ratio (R : ℝ) (hR : 0 < R) :
    (stepSize R 4) ^ 2 / (stepSize R 8) ^ 2 = 289 := by
  rw [← div_pow, int8_vs_int4_error_ratio R hR]
  norm_num

end MrlIndex.Stage2RankPreservation
