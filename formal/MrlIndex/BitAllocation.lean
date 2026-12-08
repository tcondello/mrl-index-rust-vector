import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Module 5: Reverse Water-Filling & MRL Bit-Allocation Optimality

Formalizes why `PaxBlock64`'s front-loaded bit allocation (`4-bit` on `0..64`, `1-bit` on
`64..192`, folded `1-bit` on `192..768`) strictly outperforms uniform isotropic quantization:
1. `mrl_vs_isotropic_distortion`: Exact AM-GM lower bound on total distortion across `K`
   orthogonal bands with variances `σsq j > 0` under a fixed bit budget `∑ b_j = B_bits`.
2. `skewed_spectrum_strictly_beats_isotropic`: Strict AM-GM proving that for fixed total
   energy `∑ σsq j = 1`, any non-uniform (front-loaded MRL) spectrum has strictly smaller
   geometric mean `(∏ σsq j)^(1/K) < 1/K`, and therefore strictly lower minimum distortion
   than an isotropic spectrum at the same bit budget (e.g., `64 B/vec`).
-/

namespace MrlIndex.BitAllocation

open scoped BigOperators

/-- Band quantization distortion `D_j(b_j) = c · σ_j² · 2^(-2 b_j)`. -/
noncomputable def bandDistortion (c σsq_j b_j : ℝ) : ℝ :=
  c * σsq_j * (2 : ℝ) ^ (-2 * b_j)

lemma prod_rpow_eq {ι : Type*} [DecidableEq ι] (s : Finset ι) (f : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) (p : ℝ) :
    (∏ i ∈ s, f i) ^ p = ∏ i ∈ s, (f i) ^ p := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
      rw [Finset.prod_insert ha, Finset.prod_insert ha]
      have ha_nn : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
      have hs_nn : ∀ i ∈ s, 0 ≤ f i := fun i hi ↦ hf i (Finset.mem_insert_of_mem hi)
      rw [Real.mul_rpow ha_nn (Finset.prod_nonneg hs_nn), ih hs_nn]

/-- **Theorem 5.1 (Reverse Water-Filling / Band Bit-Allocation Lower Bound):**
For `K ≥ 1` orthogonal bands with positive variances `σsq j > 0`, distortion constant `c > 0`,
and any bit allocation `b : Fin K → ℝ` satisfying `∑ j, b j = B_bits`:
`∑ j, c · σsq j · 2^(-2 b j) ≥ c · K · (∏ j, σsq j)^(1/K) · 2^(-2 B_bits / K)`. -/
theorem mrl_vs_isotropic_distortion {K : ℕ} (hK : 0 < K)
    (c B_bits : ℝ) (hc : 0 < c)
    (σsq b : Fin K → ℝ)
    (hσ : ∀ j, 0 < σsq j)
    (hB : ∑ j : Fin K, b j = B_bits) :
    c * (K : ℝ) * (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) * (2 : ℝ) ^ (-2 * B_bits / (K : ℝ)) ≤
      ∑ j : Fin K, bandDistortion c (σsq j) (b j) := by
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt hK_pos
  -- Apply weighted AM-GM with uniform weights w j = 1 / K on z j = σsq j * 2^(-2 b j).
  let w : Fin K → ℝ := fun _ ↦ 1 / (K : ℝ)
  let z : Fin K → ℝ := fun j ↦ σsq j * (2 : ℝ) ^ (-2 * b j)
  have hw_nn : ∀ j ∈ (Finset.univ : Finset (Fin K)), 0 ≤ w j := fun _ _ ↦ by
    dsimp [w]; positivity
  have hw_sum : ∑ j ∈ (Finset.univ : Finset (Fin K)), w j = 1 := by
    simp [w, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hK_ne]
  have hz_nn : ∀ j ∈ (Finset.univ : Finset (Fin K)), 0 ≤ z j := fun j _ ↦ by
    dsimp [z]
    exact mul_nonneg (le_of_lt (hσ j)) (Real.rpow_nonneg (by norm_num) _)
  have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ w z hw_nn hw_sum hz_nn
  -- Simplify LHS of AM-GM: ∏ (σsq j * 2^(-2 b j))^(1/K) = (∏ σsq j)^(1/K) * 2^(-2 B_bits / K).
  have hprod_pos : ∀ j : Fin K, 0 ≤ σsq j := fun j ↦ le_of_lt (hσ j)
  have hpow_pos : ∀ j : Fin K, 0 ≤ (2 : ℝ) ^ (-2 * b j) :=
    fun j ↦ Real.rpow_nonneg (by norm_num) _
  have hlhs :
      ∏ j : Fin K, (z j) ^ (w j) =
        (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) * (2 : ℝ) ^ (-2 * B_bits / (K : ℝ)) := by
    dsimp [w, z]
    calc
      ∏ j : Fin K, (σsq j * (2 : ℝ) ^ (-2 * b j)) ^ (1 / (K : ℝ))
          = ∏ j : Fin K, ((σsq j) ^ (1 / (K : ℝ)) * ((2 : ℝ) ^ (-2 * b j)) ^ (1 / (K : ℝ))) := by
              apply Finset.prod_congr rfl
              intro j _
              exact Real.mul_rpow (hprod_pos j) (hpow_pos j)
      _ = (∏ j : Fin K, (σsq j) ^ (1 / (K : ℝ))) *
            (∏ j : Fin K, ((2 : ℝ) ^ (-2 * b j)) ^ (1 / (K : ℝ))) :=
            Finset.prod_mul_distrib
      _ = (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) *
            (∏ j : Fin K, (2 : ℝ) ^ ((-2 * b j) * (1 / (K : ℝ)))) := by
            congr 1
            · exact (prod_rpow_eq Finset.univ σsq (fun j _ ↦ hprod_pos j) _).symm
            · apply Finset.prod_congr rfl
              intro j _
              rw [← Real.rpow_mul (by norm_num : (0 : ℝ) ≤ 2)]
      _ = (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) *
            (2 : ℝ) ^ (∑ j : Fin K, (-2 * b j) * (1 / (K : ℝ))) := by
            congr 1
            rw [← Real.rpow_sum_of_pos (by norm_num : (0 : ℝ) < 2)]
      _ = (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) * (2 : ℝ) ^ (-2 * B_bits / (K : ℝ)) := by
            congr 2
            have hsum_eq :
                ∑ j : Fin K, (-2 * b j) * (1 / (K : ℝ)) = (-2 / (K : ℝ)) * ∑ j : Fin K, b j := by
              rw [Finset.mul_sum]
              apply Finset.sum_congr rfl
              intro j _
              ring
            rw [hsum_eq, hB]
            ring
  -- Simplify RHS of AM-GM: ∑ (1/K) * z j = (1/K) * ∑ z j.
  have hrhs : ∑ j : Fin K, w j * z j = (1 / (K : ℝ)) * ∑ j : Fin K, z j := by
    dsimp [w]
    rw [Finset.mul_sum]
  rw [hlhs, hrhs] at hamgm
  -- Multiply both sides by c * K > 0.
  have hmul := mul_le_mul_of_nonneg_left hamgm (by positivity : 0 ≤ c * (K : ℝ))
  have hleft_eq :
      c * (K : ℝ) * ((∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) * (2 : ℝ) ^ (-2 * B_bits / (K : ℝ))) =
        c * (K : ℝ) * (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) * (2 : ℝ) ^ (-2 * B_bits / (K : ℝ)) := by
    ring
  have hright_eq :
      c * (K : ℝ) * ((1 / (K : ℝ)) * ∑ j : Fin K, z j) =
        ∑ j : Fin K, bandDistortion c (σsq j) (b j) := by
    have hcancel : c * (K : ℝ) * (1 / (K : ℝ)) = c := by
      field_simp [hK_ne]
    calc
      c * (K : ℝ) * ((1 / (K : ℝ)) * ∑ j : Fin K, z j)
          = (c * (K : ℝ) * (1 / (K : ℝ))) * ∑ j : Fin K, z j := by ring
      _ = c * ∑ j : Fin K, z j := by rw [hcancel]
      _ = ∑ j : Fin K, c * z j := Finset.mul_sum _ _ _
      _ = ∑ j : Fin K, bandDistortion c (σsq j) (b j) := by
            apply Finset.sum_congr rfl
            intro j _
            unfold bandDistortion
            dsimp [z]
            ring
  linarith

/-- **Theorem 5.2 (MRL Advantage — Skewed Spectrum Strictly Beats Isotropic):**
For `K ≥ 1` orthogonal bands with positive variances `σsq j > 0` summing to `1`
(`∑ j, σsq j = 1`), if the spectrum is non-uniform (`∃ j₁ j₂, σsq j₁ ≠ σsq j₂`, as in
front-loaded Matryoshka / SVD-rotated embeddings), then its geometric mean is strictly less
than the isotropic `1 / K`:
`(∏ j, σsq j)^(1/K) < 1 / K`.
Consequently, the optimal reverse-water-filling distortion floor on an MRL spectrum is
strictly lower than on an isotropic spectrum at the same total bit budget. -/
theorem skewed_spectrum_strictly_beats_isotropic {K : ℕ} (hK : 0 < K)
    (σsq : Fin K → ℝ)
    (hσ : ∀ j, 0 < σsq j)
    (hsum : ∑ j : Fin K, σsq j = 1)
    (hskew : ∃ j₁ j₂ : Fin K, σsq j₁ ≠ σsq j₂) :
    (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) < 1 / (K : ℝ) := by
  have hK_pos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt hK_pos
  let w : Fin K → ℝ := fun _ ↦ 1 / (K : ℝ)
  have hw_nn : ∀ j ∈ (Finset.univ : Finset (Fin K)), 0 ≤ w j := fun _ _ ↦ by
    dsimp [w]; positivity
  have hw_sum : ∑ j ∈ (Finset.univ : Finset (Fin K)), w j = 1 := by
    simp [w, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hK_ne]
  have hσ_nn : ∀ j ∈ (Finset.univ : Finset (Fin K)), 0 ≤ σsq j := fun j _ ↦ le_of_lt (hσ j)
  have hle := Real.geom_mean_le_arith_mean_weighted Finset.univ w σsq hw_nn hw_sum hσ_nn
  have hlhs_eq : ∏ j : Fin K, (σsq j) ^ (w j) = (∏ j : Fin K, σsq j) ^ (1 / (K : ℝ)) := by
    dsimp [w]
    exact (prod_rpow_eq Finset.univ σsq (fun j _ ↦ le_of_lt (hσ j)) _).symm
  have hrhs_eq : ∑ j : Fin K, w j * σsq j = 1 / (K : ℝ) := by
    dsimp [w]
    rw [← Finset.mul_sum, hsum, mul_one]
  rw [hlhs_eq, hrhs_eq] at hle
  -- Rule out equality via the equality case of weighted AM-GM.
  refine lt_of_le_of_ne hle ?_
  intro heq
  rw [← hlhs_eq, ← hrhs_eq] at heq
  have heq_iff := Real.geom_mean_eq_arith_mean_weighted_iff_of_nonneg'
    Finset.univ w σsq hw_nn hw_sum hσ_nn
  have hall := heq_iff.mp heq
  rcases hskew with ⟨j₁, j₂, hne⟩
  have h1 := hall j₁ (Finset.mem_univ j₁) (by dsimp [w]; positivity)
  have h2 := hall j₂ (Finset.mem_univ j₂) (by dsimp [w]; positivity)
  exact hne (h1.trans h2.symm)

end MrlIndex.BitAllocation
