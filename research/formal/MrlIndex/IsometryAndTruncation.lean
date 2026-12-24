import Mathlib.Data.Matrix.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.MeanInequalities

/-!
# Module 1: Orthogonal Isometry & Spectral Truncation Bounds

Formalizes `src/rotation.rs` (`OrthogonalRotation`, `AUTO_RANK_VARIANCE_THRESHOLD = 0.999`):
1. `ortho_inner_preserve` & `ortho_norm_preserve`: exact inner-product and L2-norm invariance
   under any orthogonal rotation `Q ∈ O(D)` (`Qᵀ * Q = 1`).
2. `truncation_ip_error_bound`: deterministic Cauchy–Schwarz bound on truncating a `D`-dim
   inner product to leading `d2` dimensions.
3. `expected_truncation_mse_bound`: spectral tail-energy bound matching `sum_{i >= d2} λ_i ≤ ε`.
4. `exact_zero_error_rank_r`: exact zero truncation error for rank-`r` embeddings when `d2 ≥ r`
   (e.g., `google/embeddinggemma-2` with `r = 512` embedded in `D = 768`).
-/

namespace MrlIndex.IsometryAndTruncation

open scoped BigOperators Matrix

/-- Standard Euclidean inner product on `ℝ^D`. -/
def innerProd {D : ℕ} (x q : Fin D → ℝ) : ℝ :=
  ∑ i : Fin D, x i * q i

/-- Squared Euclidean norm on `ℝ^D`. -/
def normSq {D : ℕ} (x : Fin D → ℝ) : ℝ :=
  ∑ i : Fin D, (x i) ^ 2

/-- Euclidean L2 norm on `ℝ^D`. -/
noncomputable def l2Norm {D : ℕ} (x : Fin D → ℝ) : ℝ :=
  Real.sqrt (normSq x)

/-- Leading `d2`-coordinate inner product. -/
def prefixInner {D : ℕ} (d2 : ℕ) (x q : Fin D → ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin D ↦ i.val < d2), x i * q i

/-- Tail (`i ≥ d2`) inner product. -/
def tailInner {D : ℕ} (d2 : ℕ) (x q : Fin D → ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val), x i * q i

/-- Tail (`i ≥ d2`) squared L2 norm. -/
def tailNormSq {D : ℕ} (d2 : ℕ) (x : Fin D → ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val), (x i) ^ 2

/-- Tail (`i ≥ d2`) L2 norm. -/
noncomputable def tailNorm {D : ℕ} (d2 : ℕ) (x : Fin D → ℝ) : ℝ :=
  Real.sqrt (tailNormSq d2 x)

lemma innerProd_eq_dotProduct {D : ℕ} (x q : Fin D → ℝ) :
    innerProd x q = dotProduct x q := rfl

lemma normSq_eq_innerProd {D : ℕ} (x : Fin D → ℝ) :
    normSq x = innerProd x x := by
  simp [normSq, innerProd, sq]

/-- **Theorem 1.1 (Orthogonal Isometry — Inner Product):**
For any orthogonal matrix `Q ∈ O(D)` (`Qᵀ * Q = 1`), `⟨Q x, Q q⟩ = ⟨x, q⟩`. -/
theorem ortho_inner_preserve {D : ℕ} (Q : Matrix (Fin D) (Fin D) ℝ)
    (hQ : Qᵀ * Q = 1) (x q : Fin D → ℝ) :
    innerProd (Q.mulVec x) (Q.mulVec q) = innerProd x q := by
  rw [innerProd_eq_dotProduct, innerProd_eq_dotProduct]
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]

/-- **Theorem 1.1b (Orthogonal Isometry — L2 Norm):**
For any orthogonal matrix `Q ∈ O(D)`, `‖Q x‖₂ = ‖x‖₂`. -/
theorem ortho_norm_preserve {D : ℕ} (Q : Matrix (Fin D) (Fin D) ℝ)
    (hQ : Qᵀ * Q = 1) (x : Fin D → ℝ) :
    l2Norm (Q.mulVec x) = l2Norm x := by
  unfold l2Norm
  rw [normSq_eq_innerProd, normSq_eq_innerProd, ortho_inner_preserve Q hQ x x]

lemma innerProd_split {D : ℕ} (d2 : ℕ) (x q : Fin D → ℝ) :
    innerProd x q = prefixInner d2 x q + tailInner d2 x q := by
  unfold innerProd prefixInner tailInner
  have hfilt : Finset.univ.filter (fun i : Fin D ↦ ¬ i.val < d2) =
      Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val) := by
    ext i
    simp [not_lt]
  rw [← hfilt]
  exact (Finset.sum_filter_add_sum_filter_not (s := Finset.univ)
    (p := fun i : Fin D ↦ i.val < d2) (f := fun i ↦ x i * q i)).symm

/-- **Theorem 1.2 (Deterministic Spectral Truncation Error Bound):**
`|⟨x, q⟩ - ⟨x_{:d2}, q_{:d2}⟩| ≤ ‖x_{>d2}‖₂ · ‖q_{>d2}‖₂`. -/
theorem truncation_ip_error_bound {D : ℕ} (d2 : ℕ) (x q : Fin D → ℝ) :
    |innerProd x q - prefixInner d2 x q| ≤ tailNorm d2 x * tailNorm d2 q := by
  have hdiff : innerProd x q - prefixInner d2 x q = tailInner d2 x q := by
    linarith [innerProd_split d2 x q]
  rw [hdiff]
  unfold tailInner tailNorm tailNormSq
  set s := Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val)
  have hcs : (∑ i ∈ s, x i * q i) ^ 2 ≤ (∑ i ∈ s, (x i) ^ 2) * (∑ i ∈ s, (q i) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq s x q
  have hx_nn : 0 ≤ ∑ i ∈ s, (x i) ^ 2 := Finset.sum_nonneg (fun _ _ ↦ sq_nonneg _)
  have hq_nn : 0 ≤ ∑ i ∈ s, (q i) ^ 2 := Finset.sum_nonneg (fun _ _ ↦ sq_nonneg _)
  rw [← Real.sqrt_mul hx_nn]
  have hsq : |∑ i ∈ s, x i * q i| = Real.sqrt ((∑ i ∈ s, x i * q i) ^ 2) :=
    (Real.sqrt_sq_eq_abs _).symm
  rw [hsq]
  exact Real.sqrt_le_sqrt hcs

/-- **Theorem 1.3 (Spectral Energy Tail MSE Bound):**
If the corpus covariance eigenvalues `lam i ≥ 0` in the rotated eigenbasis satisfy
`∑_{i ≥ d2} lam i ≤ ε` (e.g., `ε = 0.001 · total_var` under `AUTO_RANK_VARIANCE_THRESHOLD = 0.999`),
then the expected squared truncation error `∑_{i ≥ d2} lam i * (q i)^2` is bounded by
`ε * ‖q_{>d2}‖₂²`. -/
theorem expected_truncation_mse_bound {D : ℕ} (d2 : ℕ)
    (lam q : Fin D → ℝ) (ε : ℝ)
    (hlam : ∀ i, 0 ≤ lam i)
    (hε : ∑ i ∈ Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val), lam i ≤ ε) :
    ∑ i ∈ Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val), lam i * (q i) ^ 2 ≤
      ε * tailNormSq d2 q := by
  set s := Finset.univ.filter (fun i : Fin D ↦ d2 ≤ i.val)
  unfold tailNormSq
  have hq_nn : 0 ≤ ∑ j ∈ s, (q j) ^ 2 := Finset.sum_nonneg (fun _ _ ↦ sq_nonneg _)
  have h1 : ∑ i ∈ s, lam i * (q i) ^ 2 ≤ ∑ i ∈ s, lam i * (∑ j ∈ s, (q j) ^ 2) := by
    apply Finset.sum_le_sum
    intro i hi
    apply mul_le_mul_of_nonneg_left _ (hlam i)
    exact Finset.single_le_sum (f := fun j ↦ (q j) ^ 2) (fun _ _ ↦ sq_nonneg _) hi
  rw [← Finset.sum_mul] at h1
  exact le_trans h1 (mul_le_mul_of_nonneg_right hε hq_nn)

/-- **Corollary 1.4 (Exact Zero-Error Truncation for Rank-`r` Embeddings):**
If `x` lies in the leading `r`-dimensional subspace (`x i = 0` for `i ≥ r`) and `d2 ≥ r`
(matching `google/embeddinggemma-2` with structural rank `r = 512` in `D = 768`),
then truncating Stage-2 to `d2` incurs identically zero inner-product error. -/
theorem exact_zero_error_rank_r {D : ℕ} (r d2 : ℕ) (x q : Fin D → ℝ)
    (hr : r ≤ d2) (hx : ∀ i : Fin D, r ≤ i.val → x i = 0) :
    innerProd x q = prefixInner d2 x q := by
  rw [innerProd_split d2 x q]
  have htail : tailInner d2 x q = 0 := by
    unfold tailInner
    apply Finset.sum_eq_zero
    intro i hi
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi
    rw [hx i (le_trans hr hi), zero_mul]
  linarith

end MrlIndex.IsometryAndTruncation
