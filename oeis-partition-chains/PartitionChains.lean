/-!
# Two OEIS conjectures about chains in the partition lattice

* **Mohapatra's conjecture** (OEIS A005121, Oct 30 2026).
  Let `R(1,1) = 1`, `R(n,k) = k * Σ_{j=k}^{n-1} R(n-1,j)` for `1 ≤ k < n`,
  and `R(n,n) = Σ_{j=1}^{n-1} R(n,j)`. Then `A005121(n) = R(n,n)`.

* **Kurkov's conjecture** (OEIS A331957, Jun 25 2025).
  Let `R(0,0) = 1`, `R(n,k) = (k+1) * Σ_{j=k}^{n-1} R(n-1,j)` for `0 ≤ k < n`,
  and `R(n,n) = Σ_{j=0}^{n-1} R(n,j)`. Then `A331957(n) = R(n,0)`.

A005121 is characterised by Lengyel's recurrence `a(1) = 1`,
`a(n) = Σ_{k=1}^{n-1} S(n,k) a(k)` (`S` = Stirling numbers of the second kind), and
A331957 by `c(0) = 1`, `c(n) = 1 + Σ_{k=1}^{n-1} S(n,k) c(k)`.
We prove that the triangles produce exactly these sequences.

Key identity: for `1 ≤ k ≤ n`,
  `R(n+1,k) = k * Σ_{t=k}^{n} h_{n-t}(k, k+1, …, t) * R(t,t)`,
where `h_m` is the complete homogeneous symmetric polynomial, together with
`h_m(1, …, t) = S(m+t, t)`.

This file uses only the Lean 4 core library (no Mathlib).
-/

namespace PartitionChains

/-! ## Finite sums over integer intervals -/

/-- `sumFrom f a len = f a + f (a+1) + ⋯ + f (a+len-1)`. -/
def sumFrom (f : Nat → Nat) : Nat → Nat → Nat
  | _, 0 => 0
  | a, len + 1 => f a + sumFrom f (a + 1) len

/-- `sumIcc f a b = Σ_{j=a}^{b} f j` (equal to `0` when `b < a`). -/
def sumIcc (f : Nat → Nat) (a b : Nat) : Nat := sumFrom f a (b + 1 - a)

theorem sumFrom_succ_right (f : Nat → Nat) (a len : Nat) :
    sumFrom f a (len + 1) = sumFrom f a len + f (a + len) := by
  induction len generalizing a with
  | zero => simp [sumFrom]
  | succ len ih =>
    rw [sumFrom, ih (a + 1), sumFrom, show a + 1 + len = a + (len + 1) by omega, Nat.add_assoc]

theorem sumFrom_congr {f g : Nat → Nat} (a len : Nat)
    (h : ∀ i, i < len → f (a + i) = g (a + i)) : sumFrom f a len = sumFrom g a len := by
  induction len generalizing a with
  | zero => rfl
  | succ len ih =>
    have h0 : f a = g a := by simpa using h 0 (by omega)
    have h1 : sumFrom f (a + 1) len = sumFrom g (a + 1) len := by
      apply ih
      intro i hi
      have := h (i + 1) (by omega)
      rwa [show a + (i + 1) = a + 1 + i by omega] at this
    simp only [sumFrom, h0, h1]

theorem sumFrom_add (f g : Nat → Nat) (a len : Nat) :
    sumFrom (fun j => f j + g j) a len = sumFrom f a len + sumFrom g a len := by
  induction len generalizing a with
  | zero => rfl
  | succ len ih => simp only [sumFrom, ih]; omega

theorem sumFrom_mul (c : Nat) (f : Nat → Nat) (a len : Nat) :
    sumFrom (fun j => c * f j) a len = c * sumFrom f a len := by
  induction len generalizing a with
  | zero => simp [sumFrom]
  | succ len ih => simp only [sumFrom, ih, Nat.mul_add]

theorem sumFrom_shift (f : Nat → Nat) (a len : Nat) :
    sumFrom f (a + 1) len = sumFrom (fun j => f (j + 1)) a len := by
  induction len generalizing a with
  | zero => rfl
  | succ len ih => simp only [sumFrom, ih]

theorem sumIcc_empty (f : Nat → Nat) {a b : Nat} (h : b < a) : sumIcc f a b = 0 := by
  unfold sumIcc
  rw [show b + 1 - a = 0 by omega]
  rfl

theorem sumIcc_low (f : Nat → Nat) {a b : Nat} (h : a ≤ b) :
    sumIcc f a b = f a + sumIcc f (a + 1) b := by
  unfold sumIcc
  rw [show b + 1 - a = (b + 1 - (a + 1)) + 1 by omega]
  rfl

theorem sumIcc_high (f : Nat → Nat) {a b : Nat} (h : a ≤ b + 1) :
    sumIcc f a (b + 1) = sumIcc f a b + f (b + 1) := by
  unfold sumIcc
  rw [show b + 1 + 1 - a = (b + 1 - a) + 1 by omega, sumFrom_succ_right,
    show a + (b + 1 - a) = b + 1 by omega]

theorem sumIcc_congr {f g : Nat → Nat} {a b : Nat}
    (h : ∀ j, a ≤ j → j ≤ b → f j = g j) : sumIcc f a b = sumIcc g a b := by
  unfold sumIcc
  apply sumFrom_congr
  intro i hi
  exact h (a + i) (by omega) (by omega)

theorem sumIcc_add (f g : Nat → Nat) (a b : Nat) :
    sumIcc (fun j => f j + g j) a b = sumIcc f a b + sumIcc g a b :=
  sumFrom_add f g a _

theorem sumIcc_mul (c : Nat) (f : Nat → Nat) (a b : Nat) :
    sumIcc (fun j => c * f j) a b = c * sumIcc f a b :=
  sumFrom_mul c f a _

theorem sumIcc_shift (f : Nat → Nat) (a b : Nat) :
    sumIcc f (a + 1) (b + 1) = sumIcc (fun j => f (j + 1)) a b := by
  unfold sumIcc
  rw [show b + 1 + 1 - (a + 1) = b + 1 - a by omega]
  exact sumFrom_shift f a _

/-! ## Stirling numbers of the second kind -/

/-- Stirling numbers of the second kind, `S2 n k = S(n,k)`. -/
def S2 : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | _ + 1, 0 => 0
  | n + 1, k + 1 => (k + 1) * S2 n (k + 1) + S2 n k

theorem S2_succ_succ (n k : Nat) : S2 (n + 1) (k + 1) = (k + 1) * S2 n (k + 1) + S2 n k := rfl

theorem S2_lt : ∀ n k, n < k → S2 n k = 0
  | 0, 0, h => absurd h (by omega)
  | 0, _ + 1, _ => rfl
  | _ + 1, 0, h => absurd h (by omega)
  | n + 1, k + 1, h => by
    rw [S2_succ_succ, S2_lt n (k + 1) (by omega), S2_lt n k (by omega), Nat.mul_zero]

theorem S2_self : ∀ n, S2 n n = 1
  | 0 => rfl
  | n + 1 => by rw [S2_succ_succ, S2_lt n (n + 1) (by omega), S2_self n, Nat.mul_zero]

theorem S2_one : ∀ n, S2 (n + 1) 1 = 1
  | 0 => rfl
  | n + 1 => by
    rw [show S2 (n + 1 + 1) 1 = (0 + 1) * S2 (n + 1) (0 + 1) + S2 (n + 1) 0 from rfl,
      S2_one n]
    rfl

/-! ## Complete homogeneous symmetric polynomials in `k, k+1, …, t` -/

/-- `hr m k t = h_m(k, k+1, …, t)`, defined by splitting off the smallest part:
`h_{m+1}(k..t) = Σ_{j=k}^{t} j * h_m(j..t)`. -/
def hr : Nat → Nat → Nat → Nat
  | 0, _, _ => 1
  | m + 1, k, t => sumIcc (fun j => j * hr m j t) k t

theorem hr_zero (k t : Nat) : hr 0 k t = 1 := rfl

theorem hr_succ (m k t : Nat) : hr (m + 1) k t = sumIcc (fun j => j * hr m j t) k t := rfl

theorem hr_empty (m k t : Nat) (h : t < k) : hr (m + 1) k t = 0 := by
  rw [hr_succ]
  exact sumIcc_empty _ h

theorem hr_peel (m k t : Nat) (h : k ≤ t) :
    hr (m + 1) k t = k * hr m k t + hr (m + 1) (k + 1) t := by
  rw [hr_succ, hr_succ, sumIcc_low _ h]

/-- Splitting off the largest variable: `h_{m+1}(k..t+1) = (t+1) h_m(k..t+1) + h_{m+1}(k..t)`. -/
theorem hr_top (m : Nat) :
    ∀ k t, k ≤ t + 1 → hr (m + 1) k (t + 1) = (t + 1) * hr m k (t + 1) + hr (m + 1) k t := by
  induction m with
  | zero =>
    intro k t hk
    rw [hr_succ, hr_succ, sumIcc_high _ hk]
    simp only [hr_zero, Nat.mul_one]
    omega
  | succ m ih =>
    intro k t hk
    have e1 : hr (m + 1 + 1) k (t + 1) =
        sumIcc (fun j => (t + 1) * (j * hr m j (t + 1)) + j * hr (m + 1) j t) k (t + 1) := by
      rw [hr_succ]
      apply sumIcc_congr
      intro j _ hj2
      rw [ih j t hj2, Nat.mul_add, Nat.mul_left_comm j (t + 1)]
    have e2 : sumIcc (fun j => j * hr (m + 1) j t) k (t + 1) = hr (m + 1 + 1) k t := by
      rw [sumIcc_high _ hk, hr_empty m (t + 1) t (by omega), Nat.mul_zero, Nat.add_zero,
        ← hr_succ]
    rw [e1, sumIcc_add, sumIcc_mul, ← hr_succ, e2]

/-- `h_m(1, 2, …, t) = S(m+t, t)`. -/
theorem hr_one : ∀ m t, hr m 1 t = S2 (m + t) t := by
  intro m
  induction m with
  | zero => intro t; rw [hr_zero, Nat.zero_add, S2_self]
  | succ m ih =>
    intro t
    induction t with
    | zero => rw [hr_empty m 1 0 (by omega)]; rfl
    | succ t iht =>
      rw [hr_top m 1 t (by omega), ih (t + 1), iht,
        show m + 1 + (t + 1) = (m + 1 + t) + 1 by omega,
        show m + (t + 1) = m + 1 + t by omega, S2_succ_succ]

/-! ## The core identity -/

/-- Pure summation identity (an interchange of a triangular double sum). -/
theorem swap_identity (D : Nat → Nat) (n : Nat) :
    ∀ k, sumIcc (fun j => j * sumIcc (fun t => hr (n - t) j t * D t) j n) k n =
      sumIcc (fun t => hr (n + 1 - t) k t * D t) k n := by
  suffices H : ∀ d k, n + 1 - k = d →
      sumIcc (fun j => j * sumIcc (fun t => hr (n - t) j t * D t) j n) k n =
        sumIcc (fun t => hr (n + 1 - t) k t * D t) k n by
    intro k; exact H _ k rfl
  intro d
  induction d with
  | zero =>
    intro k hk
    rw [sumIcc_empty _ (by omega), sumIcc_empty _ (by omega)]
  | succ d ih =>
    intro k hk
    have hkn : k ≤ n := by omega
    rw [sumIcc_low _ hkn, ih (k + 1) (by omega)]
    have e1 : sumIcc (fun t => hr (n + 1 - t) k t * D t) k n =
        sumIcc (fun t => k * (hr (n - t) k t * D t) + hr (n + 1 - t) (k + 1) t * D t) k n := by
      apply sumIcc_congr
      intro t hkt htn
      rw [show n + 1 - t = (n - t) + 1 by omega, hr_peel (n - t) k t hkt, Nat.add_mul,
        Nat.mul_assoc]
    have e2 : sumIcc (fun t => hr (n + 1 - t) (k + 1) t * D t) k n =
        sumIcc (fun t => hr (n + 1 - t) (k + 1) t * D t) (k + 1) n := by
      rw [sumIcc_low _ hkn, show n + 1 - k = (n - k) + 1 by omega,
        hr_empty (n - k) (k + 1) k (by omega), Nat.zero_mul, Nat.zero_add]
    rw [e1, sumIcc_add, sumIcc_mul, e2]

section Mohapatra

variable (R : Nat → Nat → Nat)
  (hR1 : R 1 1 = 1)
  (hoff : ∀ n k, 2 ≤ n → 1 ≤ k → k < n → R n k = k * sumIcc (R (n - 1)) k (n - 1))
  (hdiag : ∀ n, 2 ≤ n → R n n = sumIcc (R n) 1 (n - 1))

include hoff in
/-- Closed form of the triangle:
`R(n+1,k) = k * Σ_{t=k}^{n} h_{n-t}(k..t) * R(t,t)` for `1 ≤ k ≤ n`. -/
theorem closed_form :
    ∀ n k, 1 ≤ k → k ≤ n →
      R (n + 1) k = k * sumIcc (fun t => hr (n - t) k t * R t t) k n := by
  intro n
  induction n with
  | zero => intro k h1 h2; omega
  | succ n ih =>
    intro k h1 h2
    rw [hoff (n + 1 + 1) k (by omega) h1 (by omega), show n + 1 + 1 - 1 = n + 1 by omega,
      sumIcc_high _ h2, sumIcc_high _ h2]
    have e : sumIcc (R (n + 1)) k n =
        sumIcc (fun j => j * sumIcc (fun t => hr (n - t) j t * R t t) j n) k n := by
      apply sumIcc_congr
      intro j hj1 hj2
      exact ih j (by omega) hj2
    rw [e, swap_identity (fun t => R t t) n k, Nat.sub_self, hr_zero, Nat.one_mul]

include hoff hdiag in
/-- The diagonal of the triangle satisfies Lengyel's recurrence:
`R(n+1,n+1) = Σ_{t=1}^{n} S(n+1,t) R(t,t)` for `n ≥ 1`. -/
theorem diag_recurrence :
    ∀ n, 1 ≤ n → R (n + 1) (n + 1) = sumIcc (fun t => S2 (n + 1) t * R t t) 1 n := by
  intro n hn
  rw [hdiag (n + 1) (by omega), show n + 1 - 1 = n by omega]
  have e1 : sumIcc (R (n + 1)) 1 n =
      sumIcc (fun j => j * sumIcc (fun t => hr (n - t) j t * R t t) j n) 1 n := by
    apply sumIcc_congr
    intro j hj1 hj2
    exact closed_form R hoff n j hj1 hj2
  rw [e1, swap_identity (fun t => R t t) n 1]
  apply sumIcc_congr
  intro t _ ht2
  rw [hr_one, show n + 1 - t + t = n + 1 by omega]

include hR1 hoff hdiag in
/-- **Mohapatra's conjecture (A005121).** The diagonal `R(n,n)` of the triangle equals
any sequence `a` with `a(1) = 1` and `a(n) = Σ_{k=1}^{n-1} S(n,k) a(k)` (Lengyel's
recurrence, which defines A005121). -/
theorem mohapatra_conjecture (a : Nat → Nat) (ha1 : a 1 = 1)
    (harec : ∀ n, 2 ≤ n → a n = sumIcc (fun k => S2 n k * a k) 1 (n - 1)) :
    ∀ n, 1 ≤ n → R n n = a n := by
  have key : ∀ N n, 1 ≤ n → n ≤ N → R n n = a n := by
    intro N
    induction N with
    | zero => intro n h1 h2; omega
    | succ N ih =>
      intro n h1 h2
      by_cases hn : n ≤ N
      · exact ih n h1 hn
      · have hnN : n = N + 1 := by omega
        subst hnN
        by_cases hN : N = 0
        · subst hN; rw [hR1, ha1]
        · rw [diag_recurrence R hoff hdiag N (by omega), harec (N + 1) (by omega),
            show N + 1 - 1 = N by omega]
          apply sumIcc_congr
          intro t ht1 ht2
          rw [ih t ht1 ht2]
  intro n hn
  exact key n n hn (Nat.le_refl n)

end Mohapatra

/-! ## Kurkov's conjecture -/

/-- Kurkov's triangle with both indices shifted up by one. -/
def shiftK (K : Nat → Nat → Nat) (n k : Nat) : Nat := K (n - 1) (k - 1)

/-- **Kurkov's conjecture (A331957).** Column `0` of Kurkov's triangle equals any sequence
`c` with `c(0) = 1` and `c(n) = 1 + Σ_{k=1}^{n-1} S(n,k) c(k)` (which defines A331957). -/
theorem kurkov_conjecture (K : Nat → Nat → Nat)
    (hK0 : K 0 0 = 1)
    (hKoff : ∀ n k, 1 ≤ n → k < n → K n k = (k + 1) * sumIcc (K (n - 1)) k (n - 1))
    (hKdiag : ∀ n, 1 ≤ n → K n n = sumIcc (K n) 0 (n - 1))
    (c : Nat → Nat) (hc0 : c 0 = 1)
    (hcrec : ∀ n, 1 ≤ n → c n = 1 + sumIcc (fun k => S2 n k * c k) 1 (n - 1)) :
    ∀ n, K n 0 = c n := by
  -- The shifted triangle is exactly Mohapatra's triangle.
  let R := shiftK K
  have hRval : ∀ n k, R (n + 1) (k + 1) = K n k := by
    intro n k; simp only [R, shiftK, Nat.add_sub_cancel]
  have hR1 : R 1 1 = 1 := by rw [hRval 0 0, hK0]
  have hoff : ∀ n k, 2 ≤ n → 1 ≤ k → k < n → R n k = k * sumIcc (R (n - 1)) k (n - 1) := by
    intro n k hn hk hkn
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
    obtain ⟨i, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
    rw [show m + 2 - 1 = m + 1 by omega, hRval (m + 1) i,
      hKoff (m + 1) i (by omega) (by omega), show m + 1 - 1 = m by omega, sumIcc_shift]
    have e : sumIcc (K m) i m = sumIcc (fun j => R (m + 1) (j + 1)) i m := by
      apply sumIcc_congr
      intro j _ _
      rw [hRval m j]
    rw [e]
  have hdiag : ∀ n, 2 ≤ n → R n n = sumIcc (R n) 1 (n - 1) := by
    intro n hn
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rw [hRval m m, hKdiag m (by omega), show m + 1 - 1 = m by omega,
      show m = (m - 1) + 1 by omega, sumIcc_shift]
    apply sumIcc_congr
    intro j _ _
    rw [hRval (m - 1 + 1) j]
  -- Let `D t = R(t,t)`; it satisfies Lengyel's recurrence.
  have hdrec := diag_recurrence R hoff hdiag
  -- `K(n,0) = 2 R(n,n)` for `n ≥ 2`.
  have hK : ∀ n, 2 ≤ n → K n 0 = 2 * R n n := by
    intro n hn
    have hd := hdiag n hn
    rw [← hRval n 0, hoff (n + 1) 1 (by omega) (by omega) (by omega),
      show n + 1 - 1 = n by omega, Nat.one_mul]
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rw [show m + 1 - 1 = m by omega] at hd
    rw [sumIcc_high _ (by omega), ← hd]
    omega
  have hc1 : c 1 = 1 := by rw [hcrec 1 (by omega), sumIcc_empty _ (by omega)]
  -- `c(n) = 2 R(n,n)` for `n ≥ 2`, by strong induction.
  have hc : ∀ N n, 2 ≤ n → n ≤ N → c n = 2 * R n n := by
    intro N
    induction N with
    | zero => intro n h1 h2; omega
    | succ N ih =>
      intro n h1 h2
      by_cases hn : n ≤ N
      · exact ih n h1 hn
      · obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
        rw [hcrec (m + 1) (by omega), hdrec m (by omega), show m + 1 - 1 = m by omega,
          sumIcc_low _ (by omega : 1 ≤ m), sumIcc_low _ (by omega : 1 ≤ m),
          S2_one m, hc1, hR1]
        have e : sumIcc (fun k => S2 (m + 1) k * c k) (1 + 1) m =
            2 * sumIcc (fun t => S2 (m + 1) t * R t t) (1 + 1) m := by
          rw [← sumIcc_mul]
          apply sumIcc_congr
          intro k hk1 hk2
          rw [ih k (by omega) (by omega), Nat.mul_left_comm]
        rw [e]
        omega
  intro n
  match n with
  | 0 => rw [hK0, hc0]
  | 1 =>
    rw [hKoff 1 0 (by omega) (by omega), hc1]
    simp only [Nat.sub_self]
    rw [sumIcc_low _ (Nat.le_refl 0), sumIcc_empty _ (by omega), hK0]
  | n + 2 => rw [hK (n + 2) (by omega), hc (n + 2) (n + 2) (by omega) (Nat.le_refl _)]

/-! ## Concrete triangles: the hypotheses are satisfiable (nothing is vacuous) -/

/-- Mohapatra's triangle, computed row by row. -/
def mohapatraTri : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, k =>
    if k = 0 then 0
    else if n = 0 then (if k = 1 then 1 else 0)
    else if k ≤ n then k * sumIcc (mohapatraTri n) k n
    else if k = n + 1 then sumIcc (fun i => i * sumIcc (mohapatraTri n) i n) 1 n
    else 0

theorem mohapatraTri_one : mohapatraTri 1 1 = 1 := rfl

theorem mohapatraTri_off (n k : Nat) (hn : 2 ≤ n) (hk : 1 ≤ k) (hkn : k < n) :
    mohapatraTri n k = k * sumIcc (mohapatraTri (n - 1)) k (n - 1) := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [show m + 1 - 1 = m by omega, mohapatraTri, ite_eq_right (by omega), ite_eq_right (by omega),
    ite_eq_left (by omega)]

theorem mohapatraTri_diag (n : Nat) (hn : 2 ≤ n) :
    mohapatraTri n n = sumIcc (mohapatraTri n) 1 (n - 1) := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [show m + 1 - 1 = m by omega]
  conv => lhs; rw [mohapatraTri, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    ite_eq_left rfl]
  apply sumIcc_congr
  intro i hi1 hi2
  exact (mohapatraTri_off (m + 1) i (by omega) hi1 (by omega)).symm ▸
    (by rw [show m + 1 - 1 = m by omega])

/-- The diagonal of Mohapatra's triangle satisfies Lengyel's recurrence for A005121. -/
theorem mohapatraTri_diag_lengyel (n : Nat) (hn : 1 ≤ n) :
    mohapatraTri (n + 1) (n + 1) =
      sumIcc (fun t => S2 (n + 1) t * mohapatraTri t t) 1 n :=
  diag_recurrence mohapatraTri mohapatraTri_off mohapatraTri_diag n hn

end PartitionChains

open PartitionChains in
#eval (List.range 8).map (fun n => mohapatraTri n n)

#print axioms PartitionChains.mohapatra_conjecture
#print axioms PartitionChains.kurkov_conjecture
#print axioms PartitionChains.mohapatraTri_diag_lengyel

/-! ## Sanity checks on the definitions -/

-- Stirling numbers of the second kind: row 5 is 0, 1, 15, 25, 10, 1.
example : (List.range 6).map (PartitionChains.S2 5) = [0, 1, 15, 25, 10, 1] := by decide
-- h_2(1,2,3) = 1+4+9+2+3+6 = 25 = S(5,3).
example : PartitionChains.hr 2 1 3 = 25 := by decide
-- Σ_{j=2}^{4} j = 9, and an empty interval sums to 0.
example : PartitionChains.sumIcc id 2 4 = 9 := by decide
example : PartitionChains.sumIcc id 5 4 = 0 := by decide
-- Row 5 of Mohapatra's triangle: 64, 112, 132, 128, 436.
example : (List.range' 1 5).map (PartitionChains.mohapatraTri 5) = [64, 112, 132, 128, 436] := by decide
