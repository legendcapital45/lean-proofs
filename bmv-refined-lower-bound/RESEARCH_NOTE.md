# The refined BMV lower bound: new theorems, reductions, and status (Nov 26, 2026)

**Problem (Open Quantum Problem #40, lower half).** For Hermitian d×d matrices α, β and integers n, m ≥ 0,

  L_{n,m}:  A_{n,m}(e^α, e^β) ≥ Tr e^{nα+mβ},

where A_{n,m}(P,Q) is the average of Tr W over all words W with n letters P and m letters Q.

**Bottom line.** The general statement is **still open**. Any proof must contain Stahl's BMV theorem. This note
records what is now proved, a reduction to a single monotonicity statement, the routes that are ruled out, and
the numerical evidence. No counterexample was found anywhere.

---

## A. Rigorous results

### A1. Exact certificates: 3×3 matrices, cases (n,3) and (3,n) for all n ≤ 21, and (4,4)
See RESULTS.md. The (n,3) family uses Hägele's reduction plus exact Bernstein certificates. Two independent
implementations check it: Python for every n, and Lean 4 for n ≤ 15.

**(4,4) — new.** The proof is in `certificates/c44/README.md`:
- Hägele's 4-walk expansion.
- An allocation of AM–GM circuits (two kinds of pairings) covering the three triangle terms.
- Four polynomial "resource" inequalities in two variables. They are tight on the edges where two
  eigenvalues coincide, and are certified via Bernstein coefficients after exact division by the edge
  factors.

It is checked twice: Python/FLINT, and core Lean 4 (`lean/BMVCert44.lean`). With it, every case named open
by Hägele for 3×3 is settled.

**(n,4), n = 5..8 — new.** The same circuits, with D replaced by Δ_n and fractional powers removed by
x = X^k, give exact certificates for E_{5,4}, E_{6,4}, E_{7,4} and E_{8,4}
(`certificates/c4n/`, Python and Lean). Hence L_{n,m} holds for 3×3 for **every n + m ≤ 10 except (5,5)**.

Two findings (numerical, not proofs) explain where the method stops:
- **(n,4), n ≥ 9.** The certificate is tangent at the rank-one corner. A heuristic exponent count suggests
  these circuits cannot close the corner for n ≥ 9, and the fits for n = 10 and 12 are indeed infeasible.
- **m = 5 walks.** For (5,5) and (4,5) the numerically optimal circuit certificate reaches only λ* ≈ 0.90
  (it needs ≥ 1), even with the 3×3 determinant constraint. Yet E_{5,5} appears true: minimizing pos/neg
  over PSD B gives ≥ 1.00001. So m = 5 needs a stronger certificate class.

**(5,5) by sums of squares: a positive numerical sign (in progress, `research55/`).**
- *Test.* Write a real PSD B as B = LLᵀ with L lower triangular. Then E_{5,5}(A, LLᵀ) is a degree-10 form in
  the six entries of L. It is invariant under flipping the sign of any column of L, so its Gram matrix
  splits into blocks of size 48, 78, 88 and 38.
- *Result.* At all six eigenvalue points tested, including the near-corner and near-edge points where the
  circuit method fails, the SDP is feasible. The margin is 0 to within 10⁻¹⁰, which is forced because
  E = 0 whenever B is diagonal.
- *Control.* Subtracting δ·(l₁₁¹⁰ + l₂₂¹⁰ + l₃₃¹⁰), which makes the form negative, gives margin exactly −δ
  (`research55/control.log`).
- *Exact pointwise certificates (2026-11-29).* With facial reduction (the zero set of E plus the Newton
  polytope), the SDP becomes strictly feasible, and rounding gives exact rational SOS certificates.
  - Complex B is reduced to 7 real variables by diagonal unitary gauge.
  - **At 7 eigenvalue points, E_{5,5}(A,B) ≥ 0 is certified exactly for every complex 3×3 PSD B.**
  - Near the rank-one corner the margin is invisible in double precision.
- *Still needed for a proof:* certificates covering **all** eigenvalues. This needs a blow-up at the tight
  edges y = z and y = x, a scaling at the corner, and box-wise matrix-Bernstein PSD checks. See
  `research55/README.md`.

### A2. Theorem (Trotter limit, every d)
A_{kn,km}(e^{a/k}, e^{b/k}) = Tr e^{X} + c₁/k + O(k⁻²), where X = na+mb and

  c₁ = (nm/(2(n+m)))·Σ_{i,j} |(a−b)_{ij}|²·(AM − LM)(e^{x_i}, e^{x_j}) ≥ 0.

c₁ > 0 iff [a,b] ≠ 0. The full proof is in ASYMPTOTICS.md: an exact Cauchy formula plus saddle-point analysis.

### A3. Theorem (exponential scale, every d)
Tr(sA+B)^N ≥ C(N,n)·sⁿ·exp(λ_max(n log A + m log B)) for all s > 0. Proof in ASYMPTOTICS.md.

### A4. Theorem (small norm, every d) — new
For Hermitian α, β and n, m ≥ 1, as t → 0:

  A_{n,m}(e^{tα}, e^{tβ}) − Tr e^{t(nα+mβ)} = t⁴ · (nm(n+m−1)/24) · ‖[α,β]‖_F² + O(t⁵).

So L_{n,m} holds strictly for (tα, tβ) whenever [α,β] ≠ 0 and t is small enough, in every dimension.

*Proof.* Expand both sides as power series in t.
- **Matching weights.** For scalar letters both sides equal e^{t(nx+my)}. So in each bidegree (p,q), the total
  coefficient weight is the same on both sides.
- **Only bidegree (2,2) matters through order 4.** Up to total degree 4, every bidegree except (2,2) has a
  single cyclic trace class: Tr αᵖβ^q with p ≤ 1 or q ≤ 1, or Tr α^pβ^q with p+q ≤ 3. Those terms cancel.
- **The two classes in bidegree (2,2).** They are Tr α²β² and Tr αβαβ. In Tr H⁴/24 with H = nα+mβ, their
  coefficients are n²m²/6 and n²m²/12.
- **Counting on the word side.** Choose two distinct A-letters and two distinct B-letters. In a uniformly random
  word they appear in each of the 6 relative orders with probability 1/6, and exactly 2 of those orders are
  alternating. Any choice that uses a repeated letter (a squared factor) lands in the class Tr α²β². So the
  coefficient of Tr αβαβ on the word side is C(n,2)C(m,2)/3.
- **The difference.** Hence the difference in bidegree (2,2) is (nm(n+m−1)/12)(Tr α²β² − Tr αβαβ). And
  ‖[α,β]‖_F² = 2(Tr α²β² − Tr αβαβ). ∎

*Check.* At 50-digit precision, D(t)/t⁴ converges to the predicted constant with error O(t). For example,
d = 4 and (n,m) = (3,3) give 150.88, 150.05, 149.74 against a predicted 149.48.

### A5. Theorem (second order around any commuting pair, every d) — new
Let α₀, β₀ commute and let α₁, β₁ be Hermitian. Then

  D(ε) = A_{n,m}(e^{α₀+εα₁}, e^{β₀+εβ₁}) − Tr e^{n(α₀+εα₁)+m(β₀+εβ₁)}

satisfies D(0) = D′(0) = 0 and D″(0) ≥ 0.

*Proof.*
1. Work in a joint eigenbasis.
2. Second-order terms are closed index walks with two perturbation insertions. Terms with only diagonal entries
   cancel, because purely diagonal perturbations keep the pair commuting. A walk cannot use exactly one
   off-diagonal entry. So D″(0) = Σ_{i<j} Q_ij, where Q_ij depends only on the (i,j) entries and on the
   eigenvalues at i and j.
3. Q_ij is exactly D″(0) of the 2×2 problem on {i,j}. L holds for all 2×2 pairs (Hägele 2026), and there
   D(0) = D′(0) = 0, so Q_ij ≥ 0. ∎

### A6. Theorem (sign-problem-free pairs, every d) — a corollary of Hägele's path-weight proposition
Suppose that, in some eigenbasis of α, β = U M U* with U diagonal unitary and M having real nonnegative
off-diagonal entries ("−β is stoquastic up to phases"). Then E_{n,m} and L_{n,m} hold for all n, m.

*Proof.*
1. M + cI ≥ 0 entrywise for large c, so e^M = e^{−c}·e^{M+cI} is entrywise nonnegative.
2. In the eigenbasis of α, every closed-walk weight of e^β = U e^M U* equals the corresponding product of
   entries of e^M, because the phases cancel around a closed walk. So every weight is ≥ 0.
3. By Hägele's Proposition (nonnegative path weights imply E_{n,m}) and the Araki–Lieb–Thirring step (E implies
   L), the bound follows. The roles of α and β can be swapped. ∎

The theorem includes:
- β tridiagonal in an eigenbasis of α, or more generally any β whose off-diagonal support is a forest (phases
  can then be gauged away);
- diagonal α with stoquastic −β, for example transverse-field Ising and other sign-problem-free Hamiltonians;
- d ≤ 2.

Checked numerically for d ≤ 9 and n, m ≤ 10 (1500 trials).

---

## B. Reductions of the general problem (rigorous implications)

**B1. Refinement monotonicity M implies L.** M_{n,m} states A_{n,m}(A,B) ≥ A_{2n,2m}(A^{1/2}, B^{1/2}) for all PSD
A, B. If it holds for all exponents, iterate it and apply A2 (zeroth order) to get L. M holds when
min(n,m) = 1. Adversarial optimization found no violation (d ≤ 4, n, m ≤ 4).

**B2. Radial monotonicity RM implies L.** RM: for commuting X₀, Y₀ and any Hermitian Z,

  g(s) = A_{n,m}(e^{X₀+msZ}, e^{Y₀−nsZ}) is nondecreasing on s ≥ 0.

*Why RM implies L.*
- Let H = nα+mβ, X₀ = E_H(α) and Y₀ = E_H(β), where E_H pinches onto H's eigenspaces.
- On each eigenspace of H, E_H(β) is an affine function of E_H(α), because nE_H(α) + mE_H(β) = H. So X₀ and Y₀
  commute.
- Then α = X₀ + mZ and β = Y₀ − nZ with Z = (α − X₀)/m. RM gives g(1) ≥ g(0) = Tr e^{nX₀+mY₀} = Tr e^H. ∎

*Evidence.* No violation of RM on 900 random lines (d up to 8, n and m up to 8, s ∈ [−2.5, 2.5]). It also
survived a targeted adversarial search that minimized s·g′(s)/g(s) for d ≤ 4 and (n,m) up to (3,3). The minima
were ≥ −10⁻⁹, which is finite-difference noise from runs that drift toward commuting directions, where g′ ≡ 0.
RM is strictly weaker than convexity, and convexity is false (see C). The slice
reformulation also shows that every commuting pair is a critical point of the word average on the affine
slice {nα+mβ = H}. L is equivalent to these critical points being global minima on the slice.

Both M and RM imply BMV, so proving either one is at least as hard as Stahl's theorem.

**B3. The n = m = 1 case reduces to an elementary norm statement.** For n = m = 1, RM is a monotone
Golden–Thompson inequality. Each statement below implies the next:

  (N) s ↦ ‖e^{(X₀+sZ)/2} e^{(Y₀−sZ)/2}‖_op is nondecreasing on s ≥ 0 (X₀, Y₀ commuting, any dimension)
   ⟹ (S) the spectrum of R(s) = e^{(X₀+sZ)/2} e^{Y₀−sZ} e^{(X₀+sZ)/2} increases in log-majorization
   ⟹ RM(1,1): s ↦ Tr(e^{X₀+sZ} e^{Y₀−sZ}) is nondecreasing
   ⟹ Golden–Thompson.

(N) ⟹ (S) holds by applying (N) to antisymmetric tensor powers: dΛᵏ(X₀) and dΛᵏ(Y₀) still commute, and
Λᵏ(e^A) = e^{dΛᵏ(A)}. Note that det R(s) is constant in s. (S) held on 3000/3000 random lines, d ≤ 6, checked via
singular values with no degenerate cases skipped. (N) is open. Log-convexity of the norm, which together with
norm Golden–Thompson would imply (N), fails under adversarial search at d ≥ 3. Every convexity-type
strengthening fails, at the trace, norm and joint levels. Only monotonicity survives, so a proof must use
something other than convexity.

---

## C. Routes ruled out (each is false or insufficient)

- **Gibbs-basis pinching** A_{n,m}(A,B) ≥ Σᵢ⟨vᵢ,Avᵢ⟩ⁿ⟨vᵢ,Bvᵢ⟩ᵐ, with vᵢ the eigenbasis of n log A + m log B. False:
  large violations already for 2×2.
- **Convexity of the word average on the slice.** False, including convexity along whole lines through
  commuting pairs (2/600 lines fail, one of them 2×2). It is false even at the Golden–Thompson level
  n = m = 1. P ↦ Tr(e^P e^{H₀−P}) has an adversarial normalized second derivative of −0.30 at d = 3 and −0.34
  at d = 4; for d = 2 it appears to be convex. Joint convexity of (P,Q) ↦ Tr(e^P e^Q) is false (−3.76 at d = 2).
  Only monotonicity (RM) survives. So for n = m = 1, RM is a "monotone Golden–Thompson" statement that cannot
  be obtained from convexity.
- **The new pinching theorem** of Dinh–Le–Vuong (arXiv:2610.31851) is too weak. Example: A = diag(1, 1.1),
  B = |v⟩⟨v| + 0.01·I with v = (1,1)/√2, and (n,m) = (1,2). The pinched bound is 0.546, while Tr e^{…} = 1.070.
- **The Stieltjes-moment structure** of the word averages is true, but it is already a consequence of
  Păunescu–Rădulescu–Thom (arXiv:2611.23122, Theorem B). It does not by itself give L.

---

## D. Counterexample searches (none found)

| Regime | Scope | Worst relative margin |
|---|---|---|
| Random and adversarial | d ≤ 5, n, m ≤ 12 | ≈ 0 (rounding) |
| Normalized by ‖[α,β]‖², adversarial | d ≤ 5, (n,m) up to (5,5) | ≥ −2×10⁻¹³ (rounding) |
| Maximally frustrated (simplex Gram B, all triangles negative) | d ≤ 8, n, m ≤ 10 | +1.6×10⁻³ |
| Near-singular, random eigenvectors | d ≤ 7, n, m ≤ 12, 4000 trials | +1.3×10⁻³ |
| Trotter regime | d ≤ 5, k ≤ 256 | positive, ~c₁/k |
| Large-deviation rates | d ≤ 6, 12000 trials | rate gap ≥ 0 (proved, A3) |

---

## E. What would finish the problem

Prove RM (or M) in general, perhaps using the positive measures of Păunescu–Rădulescu–Thom or Dinh–Le–Vuong.
Alternatively, show directly that the commuting critical points are global minima on each slice
{nα + mβ = H}. Every rigorous result above (A2, A4, A5, A6) is a special or limiting case of that statement.

*Provenance.* AI-assisted (Claude, Anthropic). Not peer reviewed. All numerics are reproducible from
`numerics/`.
