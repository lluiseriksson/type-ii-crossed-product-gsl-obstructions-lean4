/-!
# F3B.PhiInequality — Pure-Init Lean 4.36.0 Algebraic Cores for Theorem 3
Axioms strictly within `{propext, Quot.sound}` (zero `Classical.choice`, complete kernel proofs).
-/

namespace F3B.PhiInequality

/-- Every Taylor coefficient factor `9^k - 8k - 1` is nonnegative for all `k : Nat`. -/
theorem pow9_ge_8k_plus_1 : ∀ k : Nat, 8 * k + 1 ≤ 9 ^ k
  | 0 => by decide
  | k + 1 => by
    have ih := pow9_ge_8k_plus_1 k
    have hmul : 9 * (8 * k + 1) ≤ 9 * 9 ^ k := Nat.mul_le_mul_left 9 ih
    have hpow : 9 ^ (k + 1) = 9 ^ k * 9 := Nat.pow_succ 9 k
    omega

/-- Strict positivity `8k + 1 < 9^k` for all `k >= 2`. -/
theorem pow9_gt_8k_plus_1 (k : Nat) (hk : 2 ≤ k) : 8 * k + 1 < 9 ^ k := by
  match k with
  | 0 => omega
  | 1 => omega
  | 2 => decide
  | m + 3 =>
    have ih := pow9_gt_8k_plus_1 (m + 2) (by omega)
    have hmul : 9 * (8 * (m + 2) + 1) < 9 * 9 ^ (m + 2) :=
      Nat.mul_lt_mul_of_pos_left ih (by decide)
    have hpow : 9 ^ (m + 3) = 9 ^ (m + 2) * 9 := Nat.pow_succ 9 (m + 2)
    omega

/-- Cleared-denominator identity for the 2x2 Hadamard pinching metric difference. -/
theorem hadamard_pinching_metric_identity (r1 r2 fn fd : Int) :
    2 * ((r1 + r2) * fd) - 4 * (r2 * fn) = 2 * ((r1 + r2) * fd - 2 * (r2 * fn)) := by
  omega

/-- Exact sign equivalence: `g_sigma(sigma_x, sigma_x) < 4` iff `2 * f_g(r1/r2) > r1/r2 + 1`. -/
theorem hadamard_metric_violation_iff (r1 r2 fn fd : Int) :
    2 * ((r1 + r2) * fd) < 4 * (r2 * fn) ↔ (r1 + r2) * fd < 2 * (r2 * fn) :=
  ⟨fun h => by omega, fun h => by omega⟩

/-- For every non-degenerate ratio `r1 != r2` (`r1 > 0, r2 > 0`), the empty de Sitter
    Petz kernel `max(r1, r2)` strictly exceeds the Petz arithmetic-mean ceiling `(r1 + r2)/2`,
    and stays strictly below twice the arithmetic mean (`2 * max < 2 * (r1 + r2)`). -/
theorem desitter_max_exceeds_arithmetic (r1 r2 : Int) (h1 : 0 < r1) (h2 : 0 < r2) (hne : r1 ≠ r2) :
    r1 + r2 < 2 * max r1 r2 ∧ 2 * max r1 r2 < 2 * (r1 + r2) := by
  have hdef : max r1 r2 = if r1 ≤ r2 then r2 else r1 := rfl
  rw [hdef]
  cases h : decide (r1 ≤ r2) with
  | true =>
      have hle : r1 ≤ r2 := of_decide_eq_true h
      simp [hle]
      exact ⟨by omega, by omega⟩
  | false =>
      have hnot : ¬ (r1 ≤ r2) := of_decide_eq_false h
      simp [hnot]
      exact ⟨by omega, by omega⟩

/-- Exact cleared-denominator sign equivalence for the smooth-clock Petz curvature
    `f_g''(1) = -1/6 + I_F / (3 beta^2)`: `f_g''(1) > 0 <-> 2 * I_F > beta^2`. -/
theorem fisher_curvature_positive_iff (iN iD b2N b2D : Int) :
    0 < 2 * (iN * b2D) - (iD * b2N) ↔ (iD * b2N) < 2 * (iN * b2D) :=
  ⟨fun h => by omega, fun h => by omega⟩

/-- For `Gamma(alpha, beta)` (`alpha = aN / aD > 2`), `2 * I_F > beta^2 <-> alpha < 4`. -/
theorem gamma_critical_alpha_eq_4 (aN aD : Int) :
    (aN - 2 * aD) < 2 * aD ↔ aN < 4 * aD :=
  ⟨fun h => by omega, fun h => by omega⟩

end F3B.PhiInequality
