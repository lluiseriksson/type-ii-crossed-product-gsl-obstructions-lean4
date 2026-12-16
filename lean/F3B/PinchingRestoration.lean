/-!
# F3B.PinchingRestoration — Pure-Init Lean 4.36.0 Combinatorial Cores for Theorem 4
-/

namespace F3B.PinchingRestoration

/-- Pure-Init binomial coefficient `C(n, k)`. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

theorem binom_zero_right (n : Nat) : binom n 0 = 1 := by
  cases n <;> rfl

theorem binom_gt_eq_zero : ∀ n k : Nat, n < k → binom n k = 0
  | 0, 0, h => by omega
  | 0, _ + 1, _ => rfl
  | n + 1, 0, h => by omega
  | n + 1, k + 1, h => by
      simp only [binom]
      rw [binom_gt_eq_zero n k (by omega), binom_gt_eq_zero n (k + 1) (by omega)]

theorem binom_self : ∀ n : Nat, binom n n = 1
  | 0 => rfl
  | n + 1 => by
      simp only [binom]
      rw [binom_self n, binom_gt_eq_zero n (n + 1) (by omega)]

/-- Exact multiset-count upper bound `C(n + m, m) <= (n + 1)^m` for ALL `n, m : Nat`. -/
theorem binom_add_le_pow : ∀ m n : Nat, binom (n + m) m ≤ (n + 1) ^ m
  | 0, n => by simp [binom_zero_right]
  | m + 1, 0 => by
      simp only [Nat.zero_add, Nat.one_pow]
      rw [binom_self (m + 1)]
      exact Nat.le_refl 1
  | m + 1, n + 1 => by
      have hpas : binom ((n + 1) + (m + 1)) (m + 1) =
          binom (n + (m + 1)) m + binom (n + (m + 1)) (m + 1) := by
        have hidx : (n + 1) + (m + 1) = (n + (m + 1)) + 1 := by omega
        rw [hidx, binom]
      rw [hpas]
      have h1 : binom (n + (m + 1)) m ≤ (n + 2) ^ m := by
        have hidx : n + (m + 1) = (n + 1) + m := by omega
        rw [hidx]
        exact binom_add_le_pow m (n + 1)
      have h2 : binom (n + (m + 1)) (m + 1) ≤ (n + 1) ^ (m + 1) :=
        binom_add_le_pow (m + 1) n
      have h3 : (n + 1) ^ (m + 1) ≤ (n + 1) * (n + 2) ^ m := by
        have hmono : (n + 1) ^ m ≤ (n + 2) ^ m := Nat.pow_le_pow_left (by omega) m
        have hpow : (n + 1) ^ (m + 1) = (n + 1) ^ m * (n + 1) := Nat.pow_succ (n + 1) m
        rw [hpow, Nat.mul_comm]
        exact Nat.mul_le_mul_left (n + 1) hmono
      have hsum : binom (n + (m + 1)) m + binom (n + (m + 1)) (m + 1) ≤
          (n + 2) ^ m + (n + 1) * (n + 2) ^ m := by omega
      have hpow2 : (n + 2) ^ m + (n + 1) * (n + 2) ^ m = ((n + 1) + 1) ^ (m + 1) := by
        have hbase : (n + 1) + 1 = n + 2 := by omega
        rw [hbase, Nat.pow_succ]
        have hcomm : (n + 2) ^ m * (n + 2) = (n + 2) * (n + 2) ^ m := Nat.mul_comm _ _
        rw [hcomm]
        have h12 : n + 2 = 1 + (n + 1) := by omega
        calc (n + 2) ^ m + (n + 1) * (n + 2) ^ m
            = 1 * (n + 2) ^ m + (n + 1) * (n + 2) ^ m := by rw [Nat.one_mul]
          _ = (1 + (n + 1)) * (n + 2) ^ m := (Nat.add_mul 1 (n + 1) ((n + 2) ^ m)).symm
          _ = (n + 2) * (n + 2) ^ m := by rw [← h12]
      exact Nat.le_trans hsum (Nat.le_of_eq hpow2)

/-- Equivalent dimension-indexed form: for every `d, n : Nat`,
    `C(n + d - 1, d - 1) <= (n + 1)^(d - 1)`. -/
theorem binom_le_pow (d n : Nat) :
    binom (n + (d - 1)) (d - 1) ≤ (n + 1) ^ (d - 1) :=
  binom_add_le_pow (d - 1) n

/-- Sum of row `n` of Pascal's triangle up to column `k`: `sum_{j=0}^k C(n, j)`. -/
def sumBinom (n : Nat) : Nat → Nat
  | 0 => binom n 0
  | k + 1 => sumBinom n k + binom n (k + 1)

theorem sumBinom_step (n : Nat) : ∀ k : Nat,
    sumBinom (n + 1) (k + 1) = sumBinom n k + sumBinom n (k + 1)
  | 0 => by simp [sumBinom, binom, binom_zero_right]
  | k + 1 => by
      have ih := sumBinom_step n k
      change sumBinom (n + 1) (k + 1) + binom (n + 1) (k + 2) =
        (sumBinom n k + binom n (k + 1)) + (sumBinom n (k + 1) + binom n (k + 2))
      rw [ih]
      have hp : binom (n + 1) (k + 2) = binom n (k + 1) + binom n (k + 2) := rfl
      rw [hp]
      omega

/-- Complete row sum `sum_{j=0}^n C(n, j) = 2^n` for all `n : Nat`. -/
theorem sum_binom_eq_pow2 : ∀ n : Nat, sumBinom n n = 2 ^ n
  | 0 => rfl
  | n + 1 => by
      rw [sumBinom_step n n]
      have ih := sum_binom_eq_pow2 n
      have hnext : sumBinom n (n + 1) = sumBinom n n := by
        simp only [sumBinom]
        rw [binom_gt_eq_zero n (n + 1) (by omega)]
        omega
      rw [hnext, ih, Nat.pow_succ]
      omega

end F3B.PinchingRestoration
