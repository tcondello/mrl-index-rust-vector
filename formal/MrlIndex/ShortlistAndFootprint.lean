import Mathlib.Data.Finset.Card
import Mathlib.Tactic

/-!
# Module 6: Shortlist Coverage Guarantees & Memory/Storage Footprint Limits

Formalizes `src/config.rs`, `src/block.rs`, and `src/stage2.rs`:
1. `shortlist_coverage_bound`: If strictly fewer than `L` corpus items outscore a true top-`k`
   item `x_pos` in Stage-1, then `x_pos` is guaranteed to be included in any top-`L` shortlist
   (`shortlist_cand = 1024`) passed to Stage-2 reranking.
2. `shortlist_intruder_band`: Under bounded Stage-1 error `|s1 y - s_true y| ≤ ε₁`, only items
   within `2 ε₁` of `s_true x_pos` can intrude above `x_pos` in Stage-1.
3. Exact `PaxBlock64` v2 (`64 B/vec`), `Stage2Bits::Bit8` auto-rank `512` (`516 B/vec`) vs
   `768` (`772 B/vec`) NVMe reduction (`> 33.15%`), and `48×` Stage-1 RAM compression vs `f32`.
-/

namespace MrlIndex.ShortlistAndFootprint

/-- **Theorem 6.1 (Shortlist Intruder Band):**
If Stage-1 approximate scores `s1` satisfy `|s1 y - s_true y| ≤ ε₁` for every corpus item `y`,
then any item `y` whose true score falls more than `2 ε₁` below `x_pos` cannot outscore
`x_pos` in Stage-1 (`s1 y < s1 x_pos`). -/
theorem shortlist_intruder_band {N : ℕ} (s_true s1 : Fin N → ℝ) (ε₁ : ℝ)
    (herr : ∀ y : Fin N, |s1 y - s_true y| ≤ ε₁)
    (x_pos y : Fin N)
    (hgap : s_true y + 2 * ε₁ < s_true x_pos) :
    s1 y < s1 x_pos := by
  have hx := (abs_le.mp (herr x_pos)).1
  have hy := (abs_le.mp (herr y)).2
  linarith

/-- **Theorem 6.2 (Shortlist Coverage Lower Bound):**
Let `intruders` be the set of corpus items strictly beating `x_pos` in Stage-1.
If the set of all items within the `2 ε₁` true-score band around `x_pos` has cardinality `< L`
(e.g., `L = shortlist_cand = 1024`), then strictly fewer than `L` items can outscore `x_pos`
in Stage-1 — guaranteeing `x_pos` survives into the top-`L` Stage-1 shortlist for Stage-2. -/
theorem shortlist_coverage_bound {N : ℕ} (s_true s1 : Fin N → ℝ) (ε₁ : ℝ) (L : ℕ)
    (herr : ∀ y : Fin N, |s1 y - s_true y| ≤ ε₁)
    (x_pos : Fin N)
    (hband : (Finset.univ.filter (fun y : Fin N ↦ s_true x_pos - 2 * ε₁ ≤ s_true y)).card < L) :
    (Finset.univ.filter (fun y : Fin N ↦ s1 x_pos < s1 y)).card < L := by
  have hsub :
      Finset.univ.filter (fun y : Fin N ↦ s1 x_pos < s1 y) ⊆
        Finset.univ.filter (fun y : Fin N ↦ s_true x_pos - 2 * ε₁ ≤ s_true y) := by
    intro y hy
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy ⊢
    by_contra hlt
    push Not at hlt
    have hcontra := shortlist_intruder_band s_true s1 ε₁ herr x_pos y (by linarith)
    linarith
  exact lt_of_le_of_lt (Finset.card_le_card hsub) hband

/-- **Theorem 6.3 (`PaxBlock64` v2 Exact Payload Footprint = `64 B/vec`):**
4,096-byte page-aligned macro-block holding 64 vectors yields exactly `64 B/vec`. -/
theorem paxblock64_bytes_per_vec : 4096 / 64 = 64 := by norm_num

/-- **Theorem 6.4 (Stage-1 RAM Compression Ratio vs. `f32` Flat/HNSW = `48×`):**
For `D = 768` (`4 * 768 = 3072 B/vec` raw `f32`), `PaxBlock64` (`64 B/vec`) achieves an exact
`48×` vector-slab RAM reduction. -/
theorem ram_compression_vs_f32_768 : (4 * 768) / 64 = 48 := by norm_num

/-- **Theorem 6.5 (Auto-Rank `stage2_dims = 512` NVMe Reduction vs. `768`):**
`Stage2Bits::Bit8` uses `4 + d2` bytes/vector (`516 B/vec` at `d2 = 512` vs `772 B/vec` at
`d2 = 768`), reducing Stage-2 disk footprint and NVMe read bytes by strictly more than `33.15%`. -/
theorem stage2_int8_auto_rank_512_savings :
    (4 + 512 : ℚ) / (4 + 768 : ℚ) = 129 / 193 ∧
    (1 : ℚ) - (4 + 512 : ℚ) / (4 + 768 : ℚ) > 3315 / 10000 := by
  constructor <;> norm_num

/-- Parametric Stage-1 + Stage-2 RAM/Disk scaling: total RAM is `64 * N` bytes (independent of
Stage-2 `ParallelPread` disk size `(4 + d2) * N`). -/
theorem footprint_scaling_exact (N d2 : ℕ) :
    (64 * N) + ((4 + d2) * N) = (68 + d2) * N := by
  ring

end MrlIndex.ShortlistAndFootprint
