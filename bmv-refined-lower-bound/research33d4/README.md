# Research log: E_{3,3} in dimension d ≥ 4 (started 2026-11-29)

Hägele proved E_{n,m} for min(n,m) ≤ 2 in every dimension, for d ≤ 2, and for d = 3 with n+m ≤ 7.
For d ≥ 4 the smallest case not covered is **(n,m) = (3,3)**. This folder collects work on it.

## 1. E_{3,3} is a single trace inequality (exact)

Grouping the 20 words with three A's and three B's into rotation classes gives

  A_{3,3}(A,B) − Tr(AB)³ = (3/10)·F(A,B),   F = Tr A³B³ + 2·Re Tr A²B²AB − 3·Tr (AB)³.

So E_{3,3} in dimension d is the statement F ≥ 0 for all d×d PSD A, B. Two equivalent forms:

- **Commutator form.** With H = [A,B] = AB − BA one has, exactly,

    Tr(H* A H B) = Tr A³B³ + Tr (AB)³ − 2·Re Tr A²B²AB  (≥ 0, since it equals ‖A^{1/2}HB^{1/2}‖²).

  Hence **E_{3,3} ⟺ Tr A³B³ − Tr (AB)³ ≥ ½·Tr([A,B]* A [A,B] B)**. This is a strengthened third-order
  Araki–Lieb–Thirring inequality. At second order the analogue Tr A²B² − Tr (AB)² = ½‖[A,B]‖² is an
  identity.
- **Walk form.** For A = diag(a), F = Σ_{ijk} (10/3)·Δ(a_i,a_j,a_k)·B_ij B_jk B_ki, where
  10Δ(x,y,z) = Σx³ + Σ_sym x²y − 9xyz and Δ(x,y,y) = (x−y)²(x+4y)/10.

`probe33.py` checks the identity numerically. Adversarial search over complex PSD A, B with d = 2…6
finds no violation of F ≥ 0 (minimum of F/(‖A‖³‖B‖³) ≈ +10⁻⁹…10⁻⁷, attained near commuting pairs).

## 2. The word-wise inequality is FALSE (exact counterexample family)

A natural stronger statement would be Re Tr A²B²AB ≥ Tr (AB)³, i.e. each word dominating the alternating
word. It would give F ≥ 0 at once, because Tr A³B³ ≥ Tr (AB)³ by Lieb–Thirring. Random search does not
find a violation (`probe33.py`), but it is false.

- Write C = A^{1/2}BA^{1/2} and A = G = e^{tX} with X = diag(x) in a basis of our choice. Then exactly

    Re Tr A²B²AB − Tr (AB)³ = Σ_{k≠l} (cosh(t(x_k − x_l)) − 1)·Re(C_kl (C²)_lk).

- The coefficients Re(C_kl (C²)_lk) can be negative for d ≥ 3; for d = 2 they are not.
- Example: C = [[1,1,−0.1],[1,10,1],[−0.1,1,1]] and x = (−1,0,1). The gap is +23.2 at t = 1, −4269 at t = 6
  and −3.8·10⁷ at t = 10, in 60-digit arithmetic (`wordwise_cex.py`).
- F stays strongly positive along the whole family (2.4·10¹⁵ at t = 10).

So E_{3,3} genuinely needs the average over words. The same mechanism is why random search misses the
violation: it needs cond(A) ≳ e^{12}.

## 3. A Schur-product certificate that works in every dimension (numerical evidence)

**Construction.** Split the walk kernel by centre vertex, Δ(x,y,z) = Θ_x(y,z) + Θ_y(z,x) + Θ_z(x,y). If each
matrix Θ^{(i)} = [Θ_{a_i}(a_j,a_k)]_{j,k} is PSD, then

  E = 3·Σ_i b_i*(Θ^{(i)} ∘ B) b_i ≥ 0     (b_i = B e_i; Schur product theorem),

for every PSD B, whatever the dimension. The diagonal is forced, Θ_x(y,y) = Δ(y,y,x), and so is
Θ_x(x,·) = 0. For d = 3 the condition reduces exactly to Hägele's G_n ≥ 0. The construction works for any
n with Δ = Δ_{n,3}.

**Findings so far** (`rho_kernel.py`, `side_split.py`, `side_kernels.py`, `schur_sdp.py`, `schur_grid.py`):

- The obvious choice Θ_x(y,z) = √(Δ(y,y,x)Δ(z,z,x))·Δ/S, with S Hägele's sum, is **not** PSD: eigenvalue
  −0.6 for points on both sides of x.
- Hägele's inequality survives without the middle-centre term: for a < b < c,
  √(Δ(b,b,a)Δ(c,c,a)) + √(Δ(a,a,c)Δ(b,b,c)) ≥ Δ(a,b,c) numerically for n = 3, 4, 5, 6, 9, 12. But the
  corresponding one-sided ratio kernels are again not PSD.
- **The general finite SDP** (unknown Θ^{(i)}, PSD, fixed diagonals, one linear equation per triangle) **is
  strictly feasible**:
  - at every tested random eigenvalue configuration for d = 3, 4, 5, 6 and n = 3, 4;
  - on whole grids of eigenvalues, which is the kernel problem restricted to the grid, so it covers any
    multiplicities. The worst margin t, with Θ^{(i)} − t·diag(Θ^{(i)}) ⪰ 0, is:

    | grid | N | worst margin t |
    |---|---|---|
    | [10⁻², 1] | 6 / 10 / 14 / 20 | 1.6·10⁻² / 6.4·10⁻³ / 5.5·10⁻³ / 4.9·10⁻³ |
    | [10⁻³, 1] | 14 / 24 | 2.5·10⁻³ / 3.1·10⁻³ |

    The margin does not collapse under refinement.

**Status.** This is strong numerical evidence that E_{3,3}, and probably E_{n,3}, holds in every
dimension through a single dimension-free kernel certificate. It is **not a proof**. What is missing is
an explicit kernel Θ, or a compactness argument, with an exact verification. Natural next steps:

- extract the structure of the optimal grid kernels (rank, sign pattern, dependence on log-ratios);
- for d = 4 alone, a computer-assisted certificate over the 3-dimensional eigenvalue simplex in the style
  of the (4,4) proof. Only four 3×3 PSD conditions are involved.

### Update: the one-sided ("side-split") certificate is also feasible

Charge each triangle a < b < c only to its smallest vertex (neighbours above it) and its largest vertex
(neighbours below it). Then every Θ^{(i)} is block-diagonal, split into neighbours above a_i and below
a_i. The all-dimension problem becomes: find PSD kernels P_a on (a, ∞) and N_c on (0, c) with
P_a(b,b) = Δ(b,b,a), N_c(a,a) = Δ(a,a,c) and

  P_a(b,c) + N_c(a,b) = Δ(a,b,c)    for all a < b < c.

`side_grid.py` finds this SDP strictly feasible on log-spaced grids. Worst margins (side-split / general):

| | [10⁻², 1], N = 10 | [10⁻², 1], N = 16 | [10⁻³, 1], N = 16 |
|---|---|---|---|
| n = 3 | 3.4·10⁻³ / 6.4·10⁻³ | 2.8·10⁻³ / 5.1·10⁻³ | 1.6·10⁻³ / 1.9·10⁻³ |
| n = 4 | 4.3·10⁻³ / 6.1·10⁻³ | 2.3·10⁻³ / 3.6·10⁻³ | 1.1·10⁻³ / 1.9·10⁻³ |

Two natural PSD choices bracket the identity for n = 3. Write P_a(b,c) = (b−a)(c−a)K₊ and
N_c(a,b) = (c−a)(c−b)K₋. At (0,1,2), where Δ = 1.5:
- the "Brownian" kernels K₊ = (a + 4 min(b,c))/10 and K₋ = (c + 4 min(a,b))/10 give 1.2, too small;
- the rank-one kernels K₊ = (a + 4√(bc))/10 and K₋ = (c + 4√(ab))/10 give 1.53, too large.

The exact kernel has to sit in between, with the mixing adapted to each triple.

## 4. An explicit certificate (2026-11-29). E_{3,3} in every dimension now rests on ONE kernel inequality

For n = 3, put σ_c(a) = (c − a)·√((c + 4a)/10), so that σ_c(a)² = Δ(c,a,a). Charge each triangle a < b < c
(eigenvalue values) as follows:
- to its largest vertex: the **rank-one** kernel N_c(a,b) = σ_c(a)σ_c(b), which is PSD automatically;
- to its smallest vertex: the forced kernel **P_a(b,c) = Δ(a,b,c) − σ_c(a)σ_c(b)** (b ≤ c);
- to its middle vertex: nothing.

Then Θ^{(i)} is block-diagonal, with σσᵀ on the neighbours below a_i and [P_{a_i}(a_j,a_k)] on the neighbours
above. All ties and multiplicities are handled automatically, because P_a(a,·) = 0 and σ_c(c) = 0.

**Reduction (exact).** If P_a is a PSD kernel on (a, ∞) for every a ≥ 0, then for every d and all PSD A, B:

  A_{3,3}(A,B) − Tr(AB)³ = 3 Σ_i b_i*(Θ^{(i)} ∘ B) b_i ≥ 0.

So **L_{3,3} would hold in every dimension**. In dimension d only point sets of size ≤ d−1 matter. In
particular **d = 4 needs only the 3-point condition**, which is a finite inequality in 3 variables after
homogeneity. By homogeneity P_a(b,c) = a³P_1(b/a, c/a), and P_0 is a limit of rescaled P_1, so it suffices
to treat a = 1.

**Evidence** (`verify_certificate.py`, `explicit_kernel.py`, `kernel_variants.py`):
- The identity holds to 4·10⁻¹⁴ relative error for 300 random complex pairs with d = 4…8.
- Every Θ^{(i)} is PSD up to round-off.
- The forced kernel on 300-point grids, normalised minimum eigenvalue:
  - 1.5·10⁻² for P_1 on [1, 1001];
  - 1.7·10⁻² for P_0 on [10⁻⁴, 10⁴];
  - 1.4·10⁻³ for P_1 on [1.001, 3].
- Random point sets of size ≤ 8 give minimum eigenvalue +3·10⁻⁵, with near-duplicate points.
- The reverse choice (rank-one at the smallest vertex, forced at the largest) is also PSD numerically,
  but only barely (≈ 10⁻¹¹).
- With Brownian (min) or harmonic-mean kernels in place of the rank-one one, the forced kernel is NOT PSD.

**Structure** (`markov_probe.py`):
- Near the centre (b, c → a), P_a ≈ (a/2)·min(b−a, c−a)², a Schur square of the Brownian kernel, with
  correlation (b−a)/(c−a).
- For a = 0 the kernel is homogeneous. Positivity is then Bochner's condition for the even function
  κ(s) = e^{3|s|/2}·P_0(e^{−|s|}, 1).
- The correlation is "super-Markov", ρ(s,u) > ρ(s,t)ρ(t,u), as for mixtures of Markov (OU-type) kernels.

**Next:**
- (i) a computer-assisted proof of the 3-point condition, which proves **E_{3,3} for d = 4**;
- (ii) a structural proof that P_1 is PSD: a mixture-of-Markov representation, or a Volterra/Cholesky
  factorisation;
- (iii) the same for n ≥ 4, with σ_c(a) = √Δ_n(c,a,a).

## 5. THEOREM (proved): E_{3,3} in every dimension when A or B has at most three distinct eigenvalues

`theorem_three_values.py` (exact sympy arithmetic; prints ALL CHECKS PASS) verifies the ingredients:
- **Closed form.** With β = b−a, γ = c−a, w = 5a and β ≤ γ,
  10·P_a(b,c) = β²·Q, where Q = w + β + 3γ + 4γ(γ−β)/(w+γ+2β+R) > 0 and R = √((w+γ)(w+γ+4β)).
- **Two-point condition** 0 ≤ P_a(b,c) ≤ √(P_a(b,b)P_a(c,c)). Use R ≥ w+γ. The resulting polynomial is
  F = g²(1−u)·G, with w = 1−g and β = gu, and all 30 Bernstein coefficients of G on [0,1]² are ≥ 0.

With three eigenvalue values only the two-point condition is needed. Every other block is rank one or
constant (`check_multiplicities.py` tests the certificate with repeated eigenvalues). Hence
A_{3,3}(A,B) ≥ Tr(AB)³ in every dimension, and so L_{3,3}(α,β) whenever α or β has ≤ 3 distinct eigenvalues.
This is Theorem 12 in the paper.

**Toward four values** (all 4×4 matrices). The three-point condition follows from the two-point condition
together with:
- (ii) γ ↦ Q/(γ√(w+4γ)) nonincreasing;
- (iii) β ↦ βQ/√(w+4β) nondecreasing;
- (v) concavity of θ = arccos ρ in each argument, in log coordinates.

These give the spherical triangle inequalities. All hold numerically: margins ±0.41 for (ii) and (iii);
(v) ≤ −4·10⁻⁶ on the grid; the triangle inequality holds on 20000 random triples
(`three_point_conditions.py`, `angle_concavity.py`). The "super-Markov" condition Q13·Q22 ≥ Q12·Q23 FAILS by
up to 20%, so the weaker angle form is needed. Certification is in progress.

## 6. THEOREM (proved): E_{3,3} for all 4×4 matrices, and in every dimension when A or B has ≤ 4 distinct eigenvalues

`theorem_four_values.py` (exact; prints ALL CHECKS PASS; polynomials in `cert_four_values.json`) certifies the
three-point lemma. The three-point inequality follows from the two-point inequality together with four
conditions:
- (ii) ∂_γ log ρ ≤ 0, i.e. ρ13 ≤ ρ12;
- (iii) ∂_β log ρ ≥ 0, i.e. ρ13 ≤ ρ23;
- (v) concavity of arccos ρ in log γ and in log β (H = ρ_tt(1−ρ²) + ρρ_t² ≥ 0).

These give the spherical triangle inequalities θ13 ≥ max(θ12, θ23) and θ13 ≤ θ12 + θ23. Then
det = 4 sin s·∏ sin(s − θ) ≥ 0.

How each condition is certified:
- R and S are eliminated exactly.
- The rational parametrisation is w+γ = 1, R = q, β = (q²−1)/4, γ = β + (1−β)Y, q = 1 + 1.237X.
- One Bernstein box suffices for each polynomial; the degrees are (10,4), (9,3), (34,11) and (33,10).
- `crosscheck_ratio.py` confirms that the certified expressions equal the intended quantities to 10⁻³⁰.

With ≤ 4 eigenvalue values only kernel matrices on ≤ 3 points occur. Hence A_{3,3}(A,B) ≥ Tr(AB)³ and
L_{3,3} hold:
- for all d ≤ 4;
- in every dimension when A or B has ≤ 4 distinct eigenvalues.

This is Theorem 14 in the paper (Lemmas 12 and 13). d = 5 would need the four-point case of the kernel
conjecture (Conjecture 15).
