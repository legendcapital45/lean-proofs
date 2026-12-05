# New cases of the refined BMV lower bound (Open Quantum Problem #40)

**Summary.** For 3×3 matrices, I prove the lower bound of the refined Bessis–Moussa–Villani (BMV)
conjecture in new families of cases:
- every case with three letters of one kind and up to 36 of the other, i.e. the pairs (n,3) and (3,n)
  for all n ≤ 36;
- **every case with four letters of one kind and up to 8 of the other**, i.e. (n,4) and (4,n) for
  n ≤ 8 (section 2b, [certificates/c44/](certificates/c44/README.md) and
  [certificates/c4n/](certificates/c4n/README.md)).

The problem's proposer named (4,4), (5,3) and (3,5) as the first open cases on Oct 29 2026. All three are
now settled. For 3×3 matrices the bound therefore holds **for every n + m ≤ 10 except (5,5)**. The Python certificates cover all cases listed here. An independent Lean 4 implementation checks the (n,3) family for n ≤ 15 and every listed (n,4) case.

This is real but **partial** progress. The full conjecture, all matrix sizes and all exponent pairs, remains
open. See "What is still open" below.

---

## 1. The problem

Take positive semidefinite d×d matrices A, B and integers n, m ≥ 0. Let A_{n,m}(A,B) be the average of
Tr W(A,B) over all C(n+m, m) words W that contain n letters A and m letters B. Daniel Hägele's refinement of
the BMV conjecture, listed as Open Quantum Problem #40 at IQOQI Vienna, is the chain

  Tr e^{nα+mβ}  ≤  A_{n,m}(e^α, e^β)  ≤  Tr(e^{nα} e^{mβ})      (α, β Hermitian).

For n = m = 1 this is the Golden–Thompson inequality. A_{n,m} ≥ 0 is the Lieb–Seiringer form of the BMV
conjecture, which H. Stahl proved in 2011–2013.

- **Upper half: false.** Cha and Lee (arXiv:2603.19927) found 3×3 counterexamples with n = m = 5. Dinh
  (arXiv:2605.17782) reproduces them.
- **Lower half (L_{n,m}): open.** Hägele (arXiv:2611.00129, Oct 29 2026) proves it when
  - min(n,m) ≤ 2, for any size d;
  - d ≤ 2, for all n, m;
  - d = 3 and n+m ≤ 7.

  He names the first open cases for d = 3 as **(4,4), (5,3), (3,5)**, and states that his reduction holds
  for every n but that cases with n ≥ 5 were "not treated".

All of Hägele's proofs go through a stronger inequality (E_{n,m}):

  A_{n,m}(A,B) ≥ Tr (A^{n/m} B)^m.

By the Araki–Lieb–Thirring inequality, E_{n,m} implies L_{n,m}.

## 2. New result

**Theorem.** Let A, B be positive semidefinite 3×3 complex matrices and let 1 ≤ n ≤ 36. Then

  (1 / C(n+3, 3)) · Σ_{W has n A's, 3 B's} Tr W(A,B)  ≥  Tr (A^{n/3} B)^3.        (E_{n,3})

Consequently, for all Hermitian 3×3 α, β and 1 ≤ n ≤ 36, both L_{n,3} and L_{3,n} hold:

  A_{n,3}(e^α, e^β) ≥ Tr e^{nα+3β}   and   A_{3,n}(e^α, e^β) ≥ Tr e^{3α+nβ}.

Here is the smallest previously open case, written out. For all PSD 3×3 matrices A and B,

  (1/56) · Σ over the 56 words with five A's and three B's of Tr W(A,B)  ≥  Tr (A^{5/3} B)^3,

and so Tr e^{5α+3β} ≤ A_{5,3}(e^α, e^β). By the symmetry A_{n,m}(A,B) = A_{m,n}(B,A), this also gives
the (3,5) case.

**What is new.** E_{n,3} for d = 3 was proven only for n ∈ {3, 4}. This work covers 1 ≤ n ≤ 36. As a
result, L_{n,m} for 3×3 matrices now holds whenever min(n,m) ≤ 2, or min(n,m) = 3 and max(n,m) ≤ 36.

## 2b. New result: the (4,4) case

**Theorem.** For all positive semidefinite 3×3 complex matrices A, B,

  (1/70) · Σ over the 70 words with four A's and four B's of Tr W(A,B)  ≥  Tr (AB)⁴.      (E_{4,4})

Hence Tr e^{4α+4β} ≤ A_{4,4}(e^α, e^β) for all Hermitian 3×3 α, β. Together with Hägele's results and
section 2, L_{n,m} holds for 3×3 matrices for **every n + m ≤ 8**.

**Theorem (the (n,4) family).** The same holds with four B's and n = 5, 6, 7, 8 A's:
A_{n,4}(A,B) ≥ Tr(A^{n/4}B)⁴ for all PSD 3×3 A, B. Hence L_{n,4} and L_{4,n} hold for n ≤ 8, and L_{n,m}
holds for 3×3 matrices for every n + m ≤ 10 except (5,5). See
[certificates/c4n/README.md](certificates/c4n/README.md).
- The walks and circuits are the same as for (4,4).
- Fractional powers are removed by substituting x = X^k.
- The allocation carries powers of the middle eigenvalue coordinate. They match a high-order tangency of
  the certificate at A → rank one.
- With these circuits the method stops at n = 8; an exponent-counting argument explains why.

**Proof outline.** The full proof and data are in [certificates/c44/README.md](certificates/c44/README.md).
1. Hägele's path expansion for m = 4 writes E_{4,4} as a sum over closed 4-walks, with coefficients
   D = h₄/35 − abcd ≥ 0. Only the three "triangle-plus-loop" terms 8β_i Re(B₁₂B₂₃B₃₁)·D(a_i,a_i,a_j,a_k) can
   be negative.
2. Each negative term is covered by AM–GM pairings of positive terms, of two kinds: (a loop-edge term,
   a share of another vertex's two-edge term) and (two edge terms). The shares are given by an explicit
   polynomial allocation in two coordinates (S,V) ∈ [0,1]² of the eigenvalue ratios. Five quadratic
   polynomials, with denominators ≤ 4, define it.
3. What remains is four polynomial inequalities on [0,1]². They are tight on the edges where two
   eigenvalues coincide; there, every AM–GM pairing used is an equality case. After exact division by
   those edge factors, every Bernstein coefficient is ≥ 0.

This is a different method from step 3 of the (n,3) proof: an allocation of AM–GM "circuits"
(SAGE-type certificate) instead of a single pairing.

## 3. Proof

Steps 1–4 are Hägele's reduction from arXiv:2611.00129. I re-derived each step independently. The identity in
step 2 is also confirmed numerically (`numerics/`). Step 5 is the new part.

1. **Average over compositions.** A_{n,3}(A,B) is the average of Tr(B A^{c₁} B A^{c₂} B A^{c₃}) over the
   compositions c₁+c₂+c₃ = n.
2. **Path expansion.** In an eigenbasis A = diag(a₁,a₂,a₃),

   A_{n,3} − Tr(A^{n/3}B)³ = 3·Σ_{p≠q} B_pp |B_pq|² Δ(a_p,a_p,a_q) + 6·Re(B₁₂B₂₃B₃₁) Δ(a₁,a₂,a₃),

   where Δ(x,y,z) = h_n(x,y,z)/C(n+2,2) − (xyz)^{n/3} ≥ 0. This is AM–GM over the monomials, and h_n is the
   complete homogeneous symmetric polynomial. Only the triangle term can be negative.
3. **Pairing.** AM–GM on pairs of edge terms, together with |B_pq|² ≤ B_pp B_qq, reduces the claim to the
   scalar inequality

   G_n(x) = Σ_k √(Δ(x_i,x_i,x_k) Δ(x_j,x_j,x_k)) − Δ(x₁,x₂,x₃) ≥ 0   on [0,∞)³.

4. **Removing the square roots.** By symmetry and homogeneity, take x ≤ y ≤ 1 = z. Then G_n ≥ 0 follows
   from the polynomial inequality

   P_n(x,y) = Q·T′² − D²(δ_x+δ_y)² ≥ 0   on 0 ≤ x ≤ y ≤ 1,

   with δ_x = Δ(x,x,1), δ_y = Δ(y,y,1), Δ₀ = Δ(x,y,1), D = Δ₀² − δ_xδ_y, T′ = Δ₀(δ_x+δ_y) + 2δ_xδ_y and
   Q = Δ(y,y,x)Δ(1,1,x) + Δ(x,x,y)Δ(1,1,y).
5. **Exact certificate, new for n ∉ {3,4}.**
   - Substitute x = X^k, y = Y^k, with k = 1 if 3 | n and k = 3 otherwise. Every Δ becomes an integer
     polynomial once scaled by C(n+2,2).
   - Factor exactly: P_n = (Y−X)²(1−Y)²·R_n.
   - Show R_n > 0 on the triangle {0 ≤ X ≤ Y ≤ 1}, away from its corners, using Hägele's three charts.
     Chart II covers Y ≤ ½ with X = rY, after dividing out the zero of order ω₀ at (0,0). Chart III covers
     X ≤ ½ ≤ Y directly. Chart I covers X ≥ ½ in polar-type coordinates, after dividing out the zero of
     order ω₁ = 8 at (1,1).
   - On each chart, every Bernstein coefficient is a strictly positive exact rational. No subdivision was
     needed for any n ≤ 36.

### Integer certificates for 22 through 36

Codex extended the team's three-chart computation using the same polynomial and Hägele reduction as above. The new verifier expands the corner substitution by collecting powers of the radial variable. On each chart it then checks the signs of all Bernstein coefficients using only integer polynomials.

For an interval $[a/d,b/d]$ and a degree bound $D$, form $q(t)=d^D p((a+(b-a)t)/d)$. The coefficient of $z^i$ in $(1+z)^D q(z/(1+z))$ is $d^D {D \choose i}$ times the Bernstein coefficient of $p$ on that interval. The multiplier is positive, including at either endpoint. Applying the transform to both variables produces an integer grid with the same signs. Every entry in all 45 grids for the 15 added exponents is strictly positive. The argument in section 3 therefore gives the claimed finite extension.

Run `python certificates/cert_integer.py 22 23 24` with python-flint and gmpy2 installed, or pass the full range of exponents. With `--cross-check`, the verifier also compares the three chart polynomials and every scaled coefficient to the original rational implementation. These Python checks extend the dimension-three result. The separate every-dimension certificate and Lean results retain their stated ranges.

## 4. Verification

| Check | Result |
|---|---|
| Python certifier `certificates/cert.py` | Independent implementation: FLINT integer polynomials, exact rational Bernstein coefficients via gmpy2. Reproduces Hägele's published certificate data for n = 3, 4 exactly: deg R = 14 / 68, number of terms = 116 / 2283, ω₀ = 1 / 10, ω₁ = 8 / 8. The chart-II minima 3645/16 and 480 equal his 729/3200000 and 32/759375 after the N⁶ scaling. |
| Python, new cases | **CERTIFIED for every n = 1, …, 21** (logs in `certificates/`). The original run for n = 22 completed chart I. |
| Integer coefficient check | All three charts passed for every n = 22, …, 36. The complete grids for n = 3, 4 and 24 also matched the original rational verifier coefficient by coefficient. [Output](certificates/cert_22_36_integer.log). |
| Lean 4 checker `lean/BMVCert.lean` | A second, independent implementation in integer arithmetic only. It rebuilds R_n from the definition of Δ, checks the identity fac·R = P exactly, applies the chart substitutions, and tests the sign of d!/k!·b_k (the Bernstein coefficients) in integers. `certify n = true` is proved for **n = 3, …, 15**: n = 3–8 in `lean/BMVCert.lean` (about 30 s) and
n = 9–15 in `lean/BMVCert9to15.lean` (about 5 min). Both files compile with no errors. A false
`native_decide` claim would be a hard error. Its structural output matches Hägele's (14, 116, 1, 8) and (68, 2283, 10, 8). |
| Lean axioms | The theorems use `native_decide`, so `#print axioms` lists `propext`, `Classical.choice`, `Quot.sound` plus the native-evaluation axiom. That axiom trusts Lean's compiler, not only its kernel. A kernel-only check (`decide +kernel`) was attempted for n = 3 and stopped unfinished after more than 30 minutes. The kernel's reduction of array-based code is too slow for this size. |
| Numerical stress tests (`numerics/`) | Adversarial optimization over 2×2 to 4×4 matrices and n, m ≤ 12 found no violation of L_{n,m}, E_{n,m}, or Dinh's pinching conjecture. |
| (4,4): Python `certificates/c44/cert44b.py` | FLINT and gmpy2, exact. All four resource inequalities have nonnegative Bernstein coefficients after exact division by the edge factors: C1, C2, C3 on one box each, E13 on two. Log: `certificates/c44/cert44.log`. |
| (4,4): Lean 4 `lean/BMVCert44.lean` | Independent, integers only. Rebuilds every D from h₄/35 − abcd and checks 22 exact divisions, 9 closed-form denominators, 3 vertex-sum identities and every scaled Bernstein coefficient. `certificate_ok` is proved by `native_decide` in about 4 s, and a perturbed polynomial is rejected. Log: `lean/BMVCert44.log`. |
| (n,4), n = 5..8: Python `certificates/c4n/cert4n.py` | Exact. All four resource inequalities are certified for each n, with the quotient polynomials up to degree (120, 114). Logs: `certificates/c4n/cert_n{n}.log`. |
| (n,4), n = 5..8: Lean 4 `lean/BMVCert4n_{n}.lean` | Generated by `lean/gen4n.py` from the saved allocations. Integers only, with the same checks as the (4,4) file. Logs: `lean/BMVCert4n_{n}.log`. |
| (n,4): exact spot checks `certificates/c4n/spotcheck4n.py` | 1500 random rational points per n: all budgets ≥ 0. Walk identity vs word average: ≤ 5e-13. |
| (4,4): exact spot checks `certificates/c44/spotcheck44.py` | Plain `Fraction` arithmetic from the definitions. All four budgets hold at 3000 random rational points, including points near every tight edge and corner. The walk formula matches the word average to 1.6e-12. |

What the Lean file proves, word for word: the computational certificate in step 5 passes. Steps 1–4 are
pen-and-paper lemmas about complex matrices, square roots and fractional powers. They are not formalized,
because that needs Mathlib, and installing it would have filled this machine's disk.

### Certificate data

The table gives the minimum Bernstein coefficient per chart. These are positive exact rationals, shown
rounded, for the polynomial scaled by C(n+2,2)⁶.

| n | k | deg R | terms of R | ω₀ | chart I min | chart II min | chart III min |
|---|---|---|---|---|---|---|---|
| 1 | 3 | 14 | 114 | 1 | 6.97e2 | 15 | 2.72 |
| 2 | 3 | 32 | 534 | 4 | 3.92e4 | 192 | 35.3 |
| 3 | 1 | 14 | 116 | 1 | 1.39e4 | 227.8 | 54.5 |
| 4 | 3 | 68 | 2283 | 10 | 3.75e4 | 480 | 2.69 |
| 5 | 3 | 86 | 3616 | 13 | 1.39e4 | 672 | 0.516 |
| 6 | 1 | 32 | 534 | 4 | 8.54e6 | 896 | 940 |
| 7 | 3 | 122 | 7195 | 19 | 990 | 1152 | 1.48e-2 |
| 8 | 3 | 140 | 9443 | 22 | 223 | 1440 | 2.35e-3 |
| 9–21 | 1 or 3 | 50–356 | 1261–60201 | | all > 0 | all > 0 | smallest ≈ 1.8e-13 (n = 20) |

The full per-n output is in `certificates/cert_1_2.log`, `certificates/cert_3_8.log` and
`certificates/cert_9_21_and_partial_22.log`.

## 5. What is still open

- **(5,5) for 3×3 matrices** is the smallest open case. It is the pair where the *upper* bound fails
  (Cha–Lee).
  - Numerically E_{5,5} holds: minimizing the exact walk polynomial over genuine PSD B gives
    pos/neg ≥ 1.00001.
  - The AM–GM circuit (SAGE-type) certificate fails here (λ* ≈ 0.90), even with the full 3×3 determinant
    constraint. The same happens for E_{4,5}.
  - So m = 5 walks need a stronger certificate class, e.g. sums of squares with positivity multipliers.
  - Partial results with exact SOS certificates ([research55/](research55/)):
    - all real B whenever y ≥ 0.0025x (A = diag(x,y,z));
    - all complex B whenever y ≥ 0.01x (the complex edge strip y = x and the complex corner bands
      y ∈ [0.01, 0.16] were certified on 2026-12-01; see research55/README.md);
    - the edges y = z and y = x, exactly, for all complex B.
    - Open: the rank-one corner y < 0.0025x (real) and y < 0.01x (complex); the margins decay like y.
- **(n,4) for n ≥ 9.** Fits fail at the rank-one corner. Extra circuits are needed there.
- **(n,3) for n ≥ 37 in dimension three.** The present checks stop at 36; an asymptotic argument would settle the rest of the family.
- **All n for m = 3.** The margin of P_n, relative to its scale, grows with n numerically (0.003 at n = 3,
  0.12 at n = 20). That suggests an asymptotic proof plus finitely many certificates would settle the whole
  family.
- **d ≥ 4.** The pairing step uses the fact that each edge lies in exactly one triangle, which fails for
  d ≥ 4.
  - A different, dimension-free certificate (§2d, §2e) proves E_{n,3} in every dimension for 3 ≤ n ≤ 15.
  - n = 10 was finished on 2026-12-03. Its Part B needed two rank-one terms in the comparison operator,
    P = D(k∗)D + v₁⊗v₁ + v₂⊗v₂, which lower the float Schur bound from 0.88 to 0.67. The rigorous bound on grid fine5
    is 0.9416.
  - n = 11 was finished on 2026-12-03 (Part C: M₁₁ = 834 298 725; Part A: XI = 66.5, margin 1.31·10⁻²).
    - Part B uses three rank-one terms; the float design gives 0.36. The rigorous bound is **0.8507**.
    - A first-order run on grid fine7 (10 h) certified all but 70 of its 11 825 s-boxes. Those 70 boxes lie at
      s ∈ [−6.55, −6.0], where the grid's s-boxes become four times wider, and reached 1.42. The second-order
      enclosures below recompute them at 0.15–0.27, just above the actual row values (0.13–0.25).
  - With K = 2 terms the float bounds are 0.40 (n = 10), 0.47 (n = 11) and 0.57 (n = 12). The per-n method now looks
    limited by rigorous arithmetic, not by the design.
  - **n = 12 is proved (2026-12-04): Part B gives 0.50816 < 1, so E_{12,3} holds in every dimension.** The run
    uses second-order enclosures on all 4961 × 7424 boxes, U = SMAX = 60, and took 2.5 h on seven cores.
  - **n = 13 is proved (2026-12-04): Part B gives 0.65603 < 1, so E_{13,3} holds in every dimension.** Same
    settings as n = 12; 1.3 h on seven cores.
  - **n = 14 is proved (2026-12-04): Part B gives 0.81707 < 1, so E_{14,3} holds in every dimension.** Same
    settings; 1.6 h on seven cores.
  - **n = 15 is proved (2026-12-05): Part B gives 0.95752 < 1, so E_{15,3} holds in every dimension.** It uses an
    overflow-free form of the scale factor (w′^{n−3} overflows double precision at w′ = e^60) and |u|, log w′ ≤ 70.
  - n = 12, 13, 14 and 15 (2026-12-03/04). Parts C and A are proved for all four (M₁₂ = 4 689 130 967, Fourier
    margin 1.68·10⁻²; M₁₅ = 692 811 325 190). Part B is proved for n = 12, 13, 14 and 15 (for n = 15
    with an overflow-free form of the scale factor, since w′^{n−3} overflows double precision at w′ = e^60).
    - First-order Part B fails for n = 12 even on the finest grid (rows up to 1.21, against a float value of 0.44).
      The cause is the band 7/20 < β ≲ 1/2, where the closed form cancels by a factor of about 10⁵.
    - Two new tools fix this (research_n3/README.md):
      - second-order Taylor enclosures (value, gradient and Hessian intervals) with adaptive refinement;
      - a third cancellation-free boundary series of radius 3/4. That radius is certified by isolating all
        complex roots of the polynomial under the square root in Arb; the smallest |root| is 0.80 for n = 12.
    - Checks: sampled rigorous rows ≤ 0.50 (n = 12) and ≤ 0.64 (n = 13), and actual row values below the
      bounds.
    - n = 14: Part C is proved (M₁₄ = 134 377 701 779); sampled rigorous rows ≤ 0.79.
    - Part A is now proved for n = 13 and n = 14 too (2026-12-03), in about ten minutes each. The tail step had
      used a bound for ∫|κ‴| that was 34 times too big on [0, 3.25] (cells of width 1/256 there). Cells of width
      1/4096 and one more integration by parts (a bound through ∫|κ⁗|) bring the grid's end point XI from 193.5
      and 342 down to 9.5 and 10.
    - The first n = 12 Part B run (21:07–22:26 UTC) stopped without a result. With |u| ≤ 60 the one box for the
      rows w′ < e^−60 is too wide, and a square root saw a negative enclosure. The fix starts the regular rows at
      e^−80 and splits the u-boxes of that box 16-fold (research_n3/README.md). Part B for n = 12, 13, 14 is
      running again since 22:38 UTC.
  - All n need an argument uniform in n.
- **The general lower bound** implies Stahl's BMV theorem (A_{n,m} ≥ 0), so a general proof must be at
  least that deep. Proven for every d: the bound holds asymptotically near the Trotter limit (strictly
  for non-commuting pairs), and at the exponential/generating-function scale ([ASYMPTOTICS.md](ASYMPTOTICS.md)).

## 2e. New result: (n,3) in EVERY dimension for n = 4, …, 15 (2026-11-30 to 12-05)

**Theorem.** Let 4 ≤ n ≤ 15. For PSD matrices A, B of any size, A_{n,3}(A,B) ≥ Tr(A^{n/3}B)³. Hence L_{n,3}
and L_{3,n} hold in every dimension.
- Together with §2d, the family (n,3), (3,n) now holds in every dimension for 3 ≤ n ≤ 15.
- In dimension d ≥ 4 none of these cases was known before this work.

The proof is computer-assisted. Details are in [research_n3/README.md](research_n3/README.md). It extends the method
of §2d:
1. **Cube-root variables.** Δ_n(C³,X³,X³) = (C−X)²Q₁(C,X), and Q₁(1,T) has positive coefficients. The two-level
   decomposition holds for every n:
   - P(a;a,c) = 0 and F₁(a;a,c) = 0 follow from the symmetry of Δ_n;
   - ρ₀ = σ_b(a)·(2/(3B²))√Q₁(B,B) ≥ 0.
2. **Exact boundary series.** The power series of P(A,B,1) has no monomial of degree < 2n, because
   (1+x+…+xⁿ)² ≡ Σ_{k≤n}(k+1)x^k mod x^{n+1}. This gives two things:
   - |F̂₂(α,β)| ≤ M_n β^{2n−6}, by Cauchy estimates;
   - a cancellation-free evaluation for β ≤ 7/20 (Cauchy radii 1/2 and 3/5). It is needed because a factor
     e^{(n−4)|u|/2} amplifies float rounding. Where the second-order enclosures are used (70 s-boxes for n = 11), a
     third series of radius 3/4 extends this to β ≤ 1/2. Its radius is certified by isolating, in Arb, every
     complex root of the polynomial under the square root.
3. **Fourier positivity** of κ_n + ½e^{−30|u|} (`partA_n.py`): Arb integrals on an adaptive grid, plus three
   integrations by parts. Since 2026-12-02, ∫|κ‴| is bounded with a second-order Taylor form on each cell. That
   cuts the grid range XI from 84 to 17.5 at n = 9, and from 311 to 39.5 at n = 10.
4. **Weighted Schur bound** for the residual after the PSD comparison operator D(k∗)D + v⊗v (`partB_n.py`). The
   rank-one term absorbs one dominant positive eigenvalue, from the near-separable behaviour as b → a. The bound
   uses first-order interval automatic differentiation on 4641 × 6144 boxes, analytic tails, and an analytic far
   field. For n = 10 a second rank-one term absorbs the next positive eigenvalue (about 0.58), and the grid has
   11 825 × 29 056 boxes. For n = 11 there are three rank-one terms and 11 825 × 56 192 boxes; on 70 of the s-boxes
   the bound uses second-order Taylor enclosures (value, gradient and Hessian intervals) instead.

| n | M_n | κ_n′(0) | Fourier margin | weighted Schur bound (must be < 1) |
|---|---|---|---|---|
| 4 | 830 | −0.04287 | 1.24·10⁻² | 0.5172 |
| 5 | 6 156 | −0.27929 | 6.3·10⁻³ | 0.4604 |
| 6 | 56 419 | −0.94296 | 1.15·10⁻² | 0.6331 |
| 7 | 468 038 | −2.35569 | 3.04·10⁻² | 0.8843 |
| 8 | 3 436 612 | −4.92714 | 5.30·10⁻² | 0.6184 (optimized multiplier d = d₀·m, refined grid) |
| 9 | 22 918 824 | −9.15480 | 7.09·10⁻² | 0.7280 (multiplier, refined grid, \|u\| ≤ 50) |
| 10 | 142 158 305 | −15.62390 | 1.86·10⁻² | 0.9416 (two rank-one terms, multiplier, refined grid, \|u\| ≤ 50) |
| 11 | 834 298 725 | −25.00736 | 1.31·10⁻² | 0.8507 (three rank-one terms, multiplier, grid fine7, second-order patch) |

Every floating-point step is rigorous:
- outward-rounded intervals;
- cube roots validated by cubing;
- every exponential computed in Arb;
- Arb integrals with branch-cut checks;
- dyadic grids.

Not formalized in Lean.

## 2d. New result: (3,3) in EVERY dimension (2026-11-30)

**Theorem.** For PSD matrices A, B of any size, A_{3,3}(A,B) ≥ Tr(AB)³. Hence L_{3,3} holds in every
dimension: Tr e^{3α+3β} ≤ A_{3,3}(e^α, e^β).

The proof is computer-assisted; details are in [research33all/README.md](research33all/README.md) and Theorem 15
of the paper.
1. The explicit Schur-product kernel P_a of §2c is positive semidefinite on **all** point sets.
2. Two integrations (a two-level Brownian decomposition) reduce this to the operator inequality ρ₁ + F₂ ⪰ 0 on
   L²(0,∞). Here ρ₁ and F₂ are explicit, and homogeneity leaves two cases, w = 0 and w = 1.
3. w = 0 is a Fourier-positivity statement, verified in Arb ball arithmetic (`partA.py`).
4. w = 1 is a Schur bound sup ∫|R| ≤ 0.5407 < 1 for the residual after an explicit positive-definite part
   (`partB.py`: 15 725 ball-arithmetic boxes, about nine minutes on seven cores).
5. Every symbolic identity is checked exactly (`partC.py`).

The four-eigenvalue theorem of §2c remains as an elementary second proof for d ≤ 4, with its Bernstein step
checked in Lean.

## 2c. New result: dimension four (2026-11-29)

**Theorem.** Let A, B be PSD matrices of any size d, and suppose A or B has at most four distinct eigenvalues.
Then

  A_{3,3}(A,B) ≥ Tr(AB)³.

In particular E_{3,3}, and therefore L_{3,3}, holds for every pair of 4×4 matrices. As far as we know, this is
the first case of the refined lower bound in dimension 4 with min(n,m) ≥ 3.

Proof outline. Details are in [research33d4/README.md](research33d4/README.md) and in Section 7 of the paper.
1. **Schur-product certificate.** For m = 3 the walk sum splits by centre vertex:
   E = 3·Σ_i b_i*(Θ^{(i)} ∘ B) b_i. So E ≥ 0 whenever every Θ^{(i)} is PSD, in any dimension.
2. **Explicit choice.** Charge each triangle of eigenvalue values a < b < c to its largest vertex through the
   rank-one kernel σ_c(a)σ_c(b), with σ_c(a)² = Δ(c,a,a), and to its smallest vertex through
   P_a(b,c) = Δ(a,b,c) − σ_c(a)σ_c(b).
3. **Kernel inequalities.** With ≤ 4 eigenvalue values only 2- and 3-point matrices [P_a(b_j,b_k)] occur. Their
   positive semidefiniteness is certified exactly: closed form, exact elimination of the square roots, and five
   polynomials with nonnegative Bernstein coefficients. The 3-point case goes through spherical triangle
   inequalities for the correlation angles. The Bernstein step is re-checked in Lean (`lean/BMVCert33d4.lean`).

Also new:
- **Reformulation.** E_{3,3} ⟺ Tr A³B³ − Tr(AB)³ ≥ ½·Tr([A,B]*A[A,B]B).
- **A false strengthening.** The word-wise inequality Re Tr A²B²AB ≥ Tr(AB)³ fails, with an explicit 3×3 family.
- **Conjecture.** The kernel P_a is PSD on all point sets. That would give E_{n,3}, and hence L_{n,3} and L_{3,n},
  in every dimension. It is strongly supported numerically for n = 1…9.

## 5b. Literature update (late November 2026)

- **Dinh's pinching conjecture is claimed proven.** Dinh, Le and Vuong
  ([arXiv:2610.31851](https://arxiv.org/abs/2610.31851), Oct 22 2026) prove
  A_{n,m}(A,B) ≥ Tr(Aⁿ E_A(B)ᵐ) using a positive planar measure.
- **This does not imply the lower bound L.** The inequality Tr(Aⁿ E_A(B)ᵐ) ≥ Tr e^{n log A + m log B} would be
  needed, and it fails. Take A = diag(1, 1.1), B = |v⟩⟨v| + 0.01·I with v = (1,1)/√2, and (n,m) = (1,2):
  the pinched value is 0.546, while Tr e^{…} = 1.070. L itself still holds there (1.0712 ≥ 1.0703).
- **A moment representation of BMV is now proved.** Păunescu, Rădulescu and Thom
  ([arXiv:2611.23122](https://arxiv.org/abs/2611.23122), Nov 17 2026) prove BMV in finite von Neumann algebras.
  Their Theorem B gives a positive measure μ with A_{n,m}(A,B) = (n+m)(n+m+1)·∫ aⁿbᵐ dμ. It implies that, for
  fixed N, the word averages A_{n,N−n} form a Stieltjes moment sequence. I had observed this numerically
  (1500 trials), but it is not new.
- None of these papers proves the general lower bound L, which remains open.

## 6. Provenance and status

This work was done with an AI assistant (Claude, Anthropic). It builds directly on Hägele's 2026 reduction,
whose arXiv comments say it was itself found with Claude's help and checked by another AI system. Neither
result has been peer reviewed. The logical chain is short and is spelled out above, and every computational
step is exact and checked twice. Even so, the right next step is independent human review before anyone
cites this.

References: Hägele, arXiv:2611.00129 (2026); Dinh, arXiv:2605.17782 (2026); Cha–Lee, arXiv:2603.19927
(2026); Stahl, Acta Math. 211 (2013); Lieb–Seiringer, J. Stat. Phys. 115 (2004); Open Quantum Problems,
Problem 40 (IQOQI Vienna).
