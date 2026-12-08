import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Module 2: Folded-Tail Interference & Optimal Wiener Shrinkage

Formalizes `src/rotate.rs` (`fold_tail`, `TAIL_FOLD_BLOCKS = 9`, `DEFAULT_STRATUM4_WEIGHT = 0.20`):
1. `folded_tail_mse`: exact bias–variance MSE decomposition `(1 - w)^2 S^2 + w^2 (B - 1) V_cross`
   for folding `B` blocks of dimension `m` via sign-randomized superposition.
2. `unattenuated_fold_variance_growth`: at `w = 1`, error grows linearly as `(B - 1) V_cross`.
3. `optimal_tail_weight`: unique MSE-minimizing Wiener shrinkage
   `w*(B, S, V_cross) = S^2 / (S^2 + (B - 1) V_cross)`, monotonicity in `B`, upper bound
   `≤ 1 / √B`, and strict downward shift under 1-bit quantization noise `V_q > 0`.
-/

namespace MrlIndex.TailFoldShrinkage

/-- Expected squared error of the attenuated folded-tail estimator `w · ⟨z_x, z_q⟩`
against true tail inner product `S`, with cross-block interference variance `(B - 1) V_cross`. -/
def foldedTailMse (w S V_cross : ℝ) (B : ℕ) : ℝ :=
  (1 - w) ^ 2 * S ^ 2 + w ^ 2 * ((B : ℝ) - 1) * V_cross

/-- Closed-form optimal Wiener shrinkage weight for `B` folded blocks. -/
noncomputable def optimalWeight (S V_cross : ℝ) (B : ℕ) : ℝ :=
  S ^ 2 / (S ^ 2 + ((B : ℝ) - 1) * V_cross)

/-- **Theorem 2.1 (Bias–Variance Decomposition of Folded-Tail Estimator):**
For any real signal `S`, shrinkage `w`, and cross-block noise variance `V_noise = (B - 1) V_cross`
(from `B (B - 1)` uncorrelated cross-block terms with zero mean), the MSE equals
`(1 - w)^2 S^2 + w^2 (B - 1) V_cross`. -/
theorem folded_tail_mse_decomp (w S V_cross : ℝ) (B : ℕ) :
    foldedTailMse w S V_cross B =
      (w * S - S) ^ 2 + w ^ 2 * (((B : ℝ) - 1) * V_cross) := by
  unfold foldedTailMse
  ring

/-- **Theorem 2.2 (Unattenuated Blow-Up at `w = 1`):**
Setting `w = 1` eliminates bias but incurs full cross-block interference `(B - 1) V_cross`,
which grows strictly with the fold factor `B` whenever `V_cross > 0`. -/
theorem unattenuated_fold_variance_growth (S V_cross : ℝ) (B : ℕ) :
    foldedTailMse 1 S V_cross B = ((B : ℝ) - 1) * V_cross := by
  unfold foldedTailMse
  ring

theorem unattenuated_fold_strict_mono (S V_cross : ℝ) {B₁ B₂ : ℕ}
    (hV : 0 < V_cross) (hB : B₁ < B₂) :
    foldedTailMse 1 S V_cross B₁ < foldedTailMse 1 S V_cross B₂ := by
  rw [unattenuated_fold_variance_growth, unattenuated_fold_variance_growth]
  have hB' : (B₁ : ℝ) < (B₂ : ℝ) := Nat.cast_lt.mpr hB
  nlinarith

/-- **Theorem 2.3 (Closed-Form Optimal Wiener Shrinkage):**
For `S > 0`, `V_cross ≥ 0`, `B ≥ 1`, `w* = S^2 / (S^2 + (B - 1) V_cross)` is the unique
global minimizer of `foldedTailMse w S V_cross B`. -/
theorem optimal_tail_weight (w S V_cross : ℝ) (B : ℕ)
    (hS : 0 < S) (hV : 0 ≤ V_cross) (hB : 1 ≤ B) :
    foldedTailMse (optimalWeight S V_cross B) S V_cross B ≤ foldedTailMse w S V_cross B := by
  have hB1 : (0 : ℝ) ≤ (B : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
    linarith
  have hden : 0 < S ^ 2 + ((B : ℝ) - 1) * V_cross := by positivity
  have hkey :
      foldedTailMse w S V_cross B - foldedTailMse (optimalWeight S V_cross B) S V_cross B =
        (S ^ 2 + ((B : ℝ) - 1) * V_cross) * (w - optimalWeight S V_cross B) ^ 2 := by
    unfold foldedTailMse optimalWeight
    field_simp [ne_of_gt hden]
    ring
  have hnn : 0 ≤ (S ^ 2 + ((B : ℝ) - 1) * V_cross) * (w - optimalWeight S V_cross B) ^ 2 :=
    mul_nonneg (le_of_lt hden) (sq_nonneg _)
  linarith

/-- Uniqueness of the optimal Wiener shrinkage weight. -/
theorem optimal_tail_weight_unique (w S V_cross : ℝ) (B : ℕ)
    (hS : 0 < S) (hV : 0 ≤ V_cross) (hB : 1 ≤ B)
    (heq : foldedTailMse w S V_cross B = foldedTailMse (optimalWeight S V_cross B) S V_cross B) :
    w = optimalWeight S V_cross B := by
  have hB1 : (0 : ℝ) ≤ (B : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
    linarith
  have hden : 0 < S ^ 2 + ((B : ℝ) - 1) * V_cross := by positivity
  have hkey :
      foldedTailMse w S V_cross B - foldedTailMse (optimalWeight S V_cross B) S V_cross B =
        (S ^ 2 + ((B : ℝ) - 1) * V_cross) * (w - optimalWeight S V_cross B) ^ 2 := by
    unfold foldedTailMse optimalWeight
    field_simp [ne_of_gt hden]
    ring
  rw [heq, sub_self] at hkey
  have hsq : (w - optimalWeight S V_cross B) ^ 2 = 0 := by
    nlinarith
  have hsub : w - optimalWeight S V_cross B = 0 := sq_eq_zero_iff.mp hsq
  linarith

/-- Monotonicity: increasing the fold factor `B` decreases the optimal weight `w*`. -/
theorem optimal_tail_weight_antitone (S V_cross : ℝ) {B₁ B₂ : ℕ}
    (hS : 0 < S) (hV : 0 ≤ V_cross) (hB₁ : 1 ≤ B₁) (hB : B₁ ≤ B₂) :
    optimalWeight S V_cross B₂ ≤ optimalWeight S V_cross B₁ := by
  unfold optimalWeight
  have hB1 : (0 : ℝ) ≤ (B₁ : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (B₁ : ℝ) := Nat.one_le_cast.mpr hB₁
    linarith
  have hB12 : (B₁ : ℝ) ≤ (B₂ : ℝ) := Nat.cast_le.mpr hB
  have hd1 : 0 < S ^ 2 + ((B₁ : ℝ) - 1) * V_cross := by positivity
  have hd_le : S ^ 2 + ((B₁ : ℝ) - 1) * V_cross ≤ S ^ 2 + ((B₂ : ℝ) - 1) * V_cross := by
    nlinarith
  exact div_le_div_of_nonneg_left (sq_nonneg S) hd1 hd_le

/-- **Corollary 2.4 (`1/B` and `1/√B` Upper Bound):**
Under unit-SNR per block (`V_cross ≥ S^2`, e.g., isotropic tail blocks), `w* ≤ 1/B ≤ 1/√B`
(so for `B = 9`, `w* ≤ 1/9 < 1/3`). -/
theorem optimal_tail_weight_le_inv_sqrt_B (S V_cross : ℝ) (B : ℕ)
    (hS : 0 < S) (hB : 1 ≤ B) (hsnr : S ^ 2 ≤ V_cross) :
    optimalWeight S V_cross B ≤ 1 / Real.sqrt (B : ℝ) := by
  unfold optimalWeight
  have hB_pos : (0 : ℝ) < (B : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (by omega))
  have hB1 : (0 : ℝ) ≤ (B : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
    linarith
  have hden_ge : (B : ℝ) * S ^ 2 ≤ S ^ 2 + ((B : ℝ) - 1) * V_cross := by nlinarith
  have hden_pos : 0 < S ^ 2 + ((B : ℝ) - 1) * V_cross := by nlinarith [sq_pos_of_pos hS]
  have h1 : S ^ 2 / (S ^ 2 + ((B : ℝ) - 1) * V_cross) ≤ 1 / (B : ℝ) := by
    rw [div_le_div_iff₀ hden_pos hB_pos]
    nlinarith
  have hsqrt_le : Real.sqrt (B : ℝ) ≤ (B : ℝ) := by
    have h1B : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
    have hsq : Real.sqrt (B : ℝ) ^ 2 ≤ (B : ℝ) ^ 2 := by
      rw [Real.sq_sqrt (le_of_lt hB_pos)]
      nlinarith
    nlinarith [Real.sqrt_nonneg (B : ℝ)]
  have h2 : 1 / (B : ℝ) ≤ 1 / Real.sqrt (B : ℝ) :=
    one_div_le_one_div_of_le (Real.sqrt_pos.mpr hB_pos) hsqrt_le
  exact le_trans h1 h2

/-- **Corollary 2.5 (1-Bit Quantization Noise Shifts `w*` Strictly Downward):**
Adding 1-bit sign-quantization variance `V_q > 0` strictly lowers the optimal shrinkage weight
below the noiseless Wiener weight (explaining why `DEFAULT_STRATUM4_WEIGHT = 0.20 < 1/√9`). -/
theorem optimal_tail_weight_with_1bit_noise (S V_cross V_q : ℝ) (B : ℕ)
    (hS : 0 < S) (hV : 0 ≤ V_cross) (hVq : 0 < V_q) (hB : 1 ≤ B) :
    S ^ 2 / (S ^ 2 + ((B : ℝ) - 1) * V_cross + V_q) < optimalWeight S V_cross B := by
  unfold optimalWeight
  have hB1 : (0 : ℝ) ≤ (B : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (B : ℝ) := Nat.one_le_cast.mpr hB
    linarith
  have hd1 : 0 < S ^ 2 + ((B : ℝ) - 1) * V_cross := by positivity
  have hd2 : S ^ 2 + ((B : ℝ) - 1) * V_cross < S ^ 2 + ((B : ℝ) - 1) * V_cross + V_q := by linarith
  exact div_lt_div_of_pos_left (sq_pos_of_pos hS) hd1 hd2

end MrlIndex.TailFoldShrinkage
