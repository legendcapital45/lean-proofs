# The refined BMV lower bound near the Trotter limit, in every dimension (rigorous)

**Notation.**
- A_{n,m}(P,Q) is the average of Tr W(P,Q) over all words W with n letters P and m letters Q.
- The conjectured lower bound (Open Quantum Problem #40) is L_{n,m}: A_{n,m}(e^α, e^β) ≥ Tr e^{nα+mβ}, for
  Hermitian α, β.
- AM(u,v) = (u+v)/2 is the arithmetic mean and LM(u,v) = (u−v)/(log u − log v) the logarithmic mean, with
  LM(u,u) = u. Recall that AM ≥ LM, with equality iff u = v.

---

## Theorem 1 (first-order Trotter expansion)

Let a, b be Hermitian d×d matrices, let n, m ≥ 1 be integers, and set X = na + mb. Write x₁, …, x_d for the
eigenvalues of X, and let Y = a − b, with entries Y_ij in an orthonormal eigenbasis of X. Then, as k → ∞,

  A_{kn,km}(e^{a/k}, e^{b/k}) = Tr e^{X} + c₁/k + O(1/k²),

  c₁ = (nm / (2(n+m))) · Σ_{i,j} |Y_ij|² · ( AM(e^{x_i}, e^{x_j}) − LM(e^{x_i}, e^{x_j}) ).

The implied constant depends only on a, b, n and m.

**Corollary.** c₁ ≥ 0, and c₁ > 0 iff [a,b] ≠ 0. Hence, if a and b do not commute, there is a k₀ such that
the refined lower bound holds **strictly** for (α, β) = (a/k, b/k) and exponents (kn, km), for every
k ≥ k₀, in every dimension d. If they commute, equality holds for all k.

*Proof of the corollary.* Each summand is ≥ 0, and it is > 0 iff Y_ij ≠ 0 and x_i ≠ x_j. So c₁ = 0 iff Y
commutes with X. Since [a − b, na + mb] = (n+m)[a,b], that happens iff [a,b] = 0. ∎

### Proof of Theorem 1

Put u = 1/k, N = k(n+m), j = kn, p = n/(n+m), q = 1 − p, r = n/m (so r = p/q), and P = e^{ua}, Q = e^{ub}.
C denotes constants that depend only on a, b, n, m and may change from line to line.

**Step 1 (exact Cauchy formula).** For any square matrices, the sum of all words with j letters P and N−j
letters Q is the coefficient of s^j in (sP + Q)^N. So

  C(N,j)·A_{j,N−j}(P,Q) = (1/2π) ∫_{−π}^{π} Tr( re^{iθ}P + Q )^N (re^{iθ})^{−j} dθ.

**Step 2 (the tail is negligible).** Fix θ₀ ∈ (0,1).
- For θ₀ ≤ |θ| ≤ π, using 1 − cos θ ≥ 2θ²/π²:
  |1 + re^{iθ}|² = (1+r)² − 2r(1 − cos θ) ≤ (1+r)²(1 − κθ₀²), with κ = 4r/(π²(1+r)²).
- Since ‖P − I‖, ‖Q − I‖ ≤ Cu, we have ‖re^{iθ}P + Q‖ ≤ |1 + re^{iθ}| + Cu.
- With Nu = n+m, the tail integrand is at most d·(1+r)^N r^{−j} · exp(−κθ₀²N/2 + C).
- The Binomial(N, p) probability at its mode j = pN is at least 1/(N+1). That gives
  C(N,j) ≥ (1+r)^N r^{−j}/(N+1).

So the tail contributes O(N·e^{−cN}) = O(k^{−∞}) to A_{j,N−j}.

**Step 3 (local expansion for |θ| ≤ θ₀).**
- Let s = re^{iθ} and w = s/(1+s). Then w is analytic, w(0) = p, and |w − p| ≤ C|θ|.
- Factor re^{iθ}P + Q = (1+s)·M, with M = wP + (1−w)Q.
- Expanding the exponentials gives M = I + uZ₁ + u²Z₂ + u³Z₃, where Z₁ = wa + (1−w)b,
  Z₂ = (wa² + (1−w)b²)/2, and ‖Z₃‖ ≤ C uniformly.
- For small u, the principal logarithm satisfies log M = uZ₁ + u²(Z₂ − Z₁²/2) + O(u³).
- Using Z₂ − Z₁²/2 = w(1−w)Y²/2 and Nu = n+m:

  N·log M = Φ(w) + u·Ψ(w) + O(u²),  with Φ(w) = (n+m)(wa + (1−w)b) and Ψ(w) = (n+m)w(1−w)Y²/2.

- Duhamel's formula, with all matrices bounded on the region, then gives

  Tr M^N = g(w) + u·h(w) + O(u²),  where g(w) = Tr e^{Φ(w)} and h(w) = Tr(e^{Φ(w)}Ψ(w)).

  Both g and h are entire functions of w.

**Step 4 (moments of the binomial kernel).**
- Let ω(θ) = (1+s)^N s^{−j} / (2π·C(N,j)).
- Coefficient extraction gives, exactly, ∫_{−π}^{π} ω·w^l dθ = C(N−l, j−l)/C(N,j) = (j)_l/(N)_l, using falling
  factorials. This holds because w^l(1+s)^N = s^l(1+s)^{N−l}.
- So, with δ = w − p:
  - ∫ω dθ = 1
  - ∫ω·δ dθ = 0
  - ∫ω·δ² dθ = −pq/(N−1)
  - ∫ω·δ³ dθ = 2pq(q−p)/((N−1)(N−2))

  Restricting these integrals to |θ| ≤ θ₀ changes them only by O(k^{−∞}), as in Step 2.
- By Stirling, C(N,j) ≥ c(1+r)^N r^{−j}/√N, and |1 + re^{iθ}| ≤ (1+r)e^{−κ′θ²}. So
  |ω| ≤ C√N·e^{−κ′Nθ²}, which gives ∫|ω| dθ = O(1) and ∫|ω|·|θ|⁴ dθ = O(N^{−2}).

**Step 5 (assembly).**
- Taylor-expand F ∈ {g, h} to third order at p, with a remainder O(|δ|⁴). Step 4 then gives
  ∫_{|θ|≤θ₀} ω·F(w) dθ = F(p) − pq·F″(p)/(2(N−1)) + O(N^{−2}).
- Combining Steps 1–4:

  A_{kn,km} = g(p) + u·[ h(p) − pq·g″(p)/(2(n+m)) ] + O(u²).

- Evaluate each piece at w = p:
  - g(p) = Tr e^X.
  - h(p) = ((n+m)pq/2)·Tr(e^X Y²) = ((n+m)pq/2)·Σ_{ij} |Y_ij|²·AM(e^{x_i}, e^{x_j}).
  - g″(p) = (n+m)²·(d²/dt²) Tr e^{X+tY}|₀ = (n+m)²·Σ_{ij} |Y_ij|²·LM(e^{x_i}, e^{x_j}). This is the
    Daleckii–Krein formula: (d²/dt²) Tr e^{X+tY} = Σ|Y_ij|²·(e^{x_i} − e^{x_j})/(x_i − x_j).
- Since (n+m)pq = nm/(n+m), this gives the stated c₁. ∎

**Numerical confirmation** (`numerics/trotter_c1_amlm.py`, `numerics/remainder_check.py`):
- Exact word averages for k up to 256 match c₁ to a relative error of about 10⁻⁵, across 64 cases with
  d = 2 to 5.
- The scaled remainder k²·(A − Tr e^X − c₁/k) converges to a finite constant in every case. For example:
  −2.881, −2.867, −2.859, −2.855, −2.853 for k = 16 to 256.

---

## Theorem 2 (the conjecture at the generating-function / exponential scale, every dimension)

For positive definite d×d matrices A, B, integers 0 ≤ n ≤ N, m = N − n, and every s > 0,

  Tr(sA + B)^N ≥ λ_max(sA+B)^N ≥ C(N,n) · s^n · exp( λ_max(n log A + m log B) ).

*Proof.*
- Let p = n/N, q = m/N, H = n log A + m log B, and let v be a unit top eigenvector of H.
- By Jensen's inequality for the spectral measure, ⟨v, e^{K} v⟩ ≥ e^{⟨v, K v⟩}. So
  λ_max(sA+B) ≥ s⟨v,Av⟩ + ⟨v,Bv⟩ ≥ s·e^{x} + e^{y}, with x = ⟨v, log A·v⟩ and y = ⟨v, log B·v⟩.
- Weighted AM–GM gives s·e^x + e^y ≥ (s·e^x/p)^p (e^y/q)^q.
- Raising to the N-th power and using nx + my = λ_max(H): λ_max^N ≥ s^n e^{λ_max(H)}/(p^n q^m).
- Finally, C(N,n)p^n q^m ≤ 1. ∎

The conjecture (together with Stahl's theorem) implies Theorem 2. So Theorem 2 is a necessary condition, and
it now holds unconditionally in every dimension. Equivalently, the exponential growth rate of the word
average is never below that of Tr e^{nα+mβ}. That is the conjecture "at exponential scale", up to the
standard regularity needed to pass from the generating function to a single coefficient.

---

## The general lower bound: what is and is not settled

**Not solved.** I did not prove L_{n,m} for all d, n, m. Any proof must contain Stahl's 2013 BMV theorem,
since L gives A_{n,m} ≥ Tr e^{…} > 0. That is why every elementary method so far stops at special cases.

**A reduction (proved).** Define refinement monotonicity M_{n,m}:
A_{n,m}(A,B) ≥ A_{2n,2m}(A^{1/2}, B^{1/2}) for all PSD A, B. If M holds for all exponents, then L holds for
all exponents. Iterating gives A_{n,m}(A,B) ≥ A_{2^t n, 2^t m}(A^{2^{−t}}, B^{2^{−t}}), and the zeroth-order part
of Theorem 1 sends the right side to Tr e^{n log A + m log B}.
- M holds when min(n,m) = 1. For example, for m = 1, r ↦ Tr(βα^rβα^{2n−r}) is a positive combination of
  exponentials in r, and it is symmetric about r = n, so it is largest at the endpoints.
- M survived adversarial optimization for d ≤ 4 and (n,m) up to (4,4), with no margin below −10⁻¹⁴.
- M is still open. It is at least as deep as BMV.

**A route ruled out.** The plausible Gibbs-basis pinching inequality is **false**, with large violations
already for 2×2 matrices (`numerics/routes.py`). It says A_{n,m}(A,B) ≥ Σᵢ⟨vᵢ,Avᵢ⟩ⁿ⟨vᵢ,Bvᵢ⟩ᵐ, where vᵢ is the
eigenbasis of n·log A + m·log B. Through Jensen's inequality it would have implied L.

**Proven cases to date.** L is known in these cases:
- min(n,m) ≤ 2, any d (Hägele 2026);
- d ≤ 2 (Hägele 2026);
- d = 3 with n+m ≤ 7 (Hägele 2026);
- d = 3 with (n,3) or (3,n) for n ≤ 21 (RESULTS.md here);
- every d, asymptotically near the Trotter limit, strictly when the matrices do not commute (Theorem 1).

Theorem 2 adds the generating-function scale in every d.
