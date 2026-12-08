import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Module 4: Cauchy–Schwarz Pruning Soundness & `cs_tolerance = 1.0`

Formalizes `src/scan.rs` (`stage_prefix_ip_and_cs_split`, `stage_cs_tail`, `cs_tolerance = 1.0`):
1. `cs_pruning_sound`: Multi-stratum decomposition `s = s_prefix + s_mid + s_tail`.
   If `s_tail ≤ U_tail` (via Cauchy–Schwarz `|s_tail| ≤ ‖x_tail‖₂ ‖q_tail‖₂`) and
   prefix/mid approximation errors are bounded by `δ_quant`, then pruning whenever
   `s_hat_prefix + s_hat_mid + U_tail + δ_quant < τ` never drops any vector with `s ≥ τ`.
2. `cs_tolerance_monotone_survivors` & `cs_tolerance_one_is_sound`:
   Any tolerance `c > 1` strictly increases the conservative bound (enlarging false-positive
   survivors) without improving recall once `c = 1.0` already encloses the true tail score.
-/

namespace MrlIndex.PruningSoundness

/-- **Theorem 4.1 (Cauchy–Schwarz Multi-Stratum Pruning Soundness):**
Given the exact 3-band inner-product decomposition `s_true = s_prefix + s_mid + s_tail`,
a conservative tail upper bound `s_tail ≤ U_tail`, and quantization error budget
`|s_hat_prefix - s_prefix| + |s_hat_mid - s_mid| ≤ δ_quant`:
if the pruned upper bound satisfies `s_hat_prefix + s_hat_mid + U_tail + δ_quant < τ`,
then `s_true < τ`. Contrapositively, no vector with `s_true ≥ τ` is ever dropped. -/
theorem cs_pruning_sound
    (s_prefix s_mid s_tail s_hat_prefix s_hat_mid U_tail δ_quant τ : ℝ)
    (h_tail : s_tail ≤ U_tail)
    (h_err : |s_hat_prefix - s_prefix| + |s_hat_mid - s_mid| ≤ δ_quant)
    (h_prune : s_hat_prefix + s_hat_mid + U_tail + δ_quant < τ) :
    s_prefix + s_mid + s_tail < τ := by
  have hp : s_prefix - s_hat_prefix ≤ |s_hat_prefix - s_prefix| := by
    have := neg_le_abs (s_hat_prefix - s_prefix)
    linarith
  have hm : s_mid - s_hat_mid ≤ |s_hat_mid - s_mid| := by
    have := neg_le_abs (s_hat_mid - s_mid)
    linarith
  linarith

/-- Contrapositive form: any true candidate with `s_true ≥ τ` survives pruning. -/
theorem cs_pruning_preserves_top
    (s_prefix s_mid s_tail s_hat_prefix s_hat_mid U_tail δ_quant τ : ℝ)
    (h_tail : s_tail ≤ U_tail)
    (h_err : |s_hat_prefix - s_prefix| + |s_hat_mid - s_mid| ≤ δ_quant)
    (h_top : τ ≤ s_prefix + s_mid + s_tail) :
    τ ≤ s_hat_prefix + s_hat_mid + U_tail + δ_quant := by
  by_contra hlt
  push Not at hlt
  have := cs_pruning_sound s_prefix s_mid s_tail s_hat_prefix s_hat_mid U_tail δ_quant τ
    h_tail h_err hlt
  linarith

/-- **Theorem 4.2 (Monotonicity of Survivor Set in `cs_tolerance`):**
For any non-negative Cauchy–Schwarz tail envelope `U_tail ≥ 0` and tolerances `c₁ ≤ c₂`,
every survivor at `c₁` also survives at `c₂`. Thus setting `cs_tolerance > 1.0` can only
admit additional false-positive survivors when `c = 1.0` is already sound. -/
theorem cs_tolerance_monotone_survivors
    (s_hat U_tail δ_quant τ c₁ c₂ : ℝ)
    (hU : 0 ≤ U_tail) (hc : c₁ ≤ c₂)
    (h_surv : τ ≤ s_hat + c₁ * U_tail + δ_quant) :
    τ ≤ s_hat + c₂ * U_tail + δ_quant := by
  have hmul : c₁ * U_tail ≤ c₂ * U_tail := mul_le_mul_of_nonneg_right hc hU
  linarith

/-- **Corollary 4.2b (Exact Optimality of `cs_tolerance = 1.0`):**
When `U_tail ≥ 0` is already a valid Cauchy–Schwarz upper bound (`s_tail ≤ U_tail`),
`c = 1.0` guarantees zero false negatives (`cs_pruning_preserves_top`) while achieving
the tightest possible survivor envelope among all `c ≥ 1.0`. -/
theorem cs_tolerance_one_tightest_sound
    (s_hat U_tail δ_quant c : ℝ) (hU : 0 ≤ U_tail) (hc : 1 ≤ c) :
    s_hat + 1 * U_tail + δ_quant ≤ s_hat + c * U_tail + δ_quant := by
  nlinarith

end MrlIndex.PruningSoundness
