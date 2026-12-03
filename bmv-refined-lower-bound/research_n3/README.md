# (n,3) in every dimension: extending the (3,3) proof (started 2026-11-30)

Goal: prove that the kernel P_a(b,c) = Δ_n(a,b,c) − σ_c(a)σ_c(b), with σ_c(x) = √Δ_n(c,x,x), is PSD on all point
sets for n ≠ 3. By Proposition 11 of the paper this gives E_{n,3}, and hence L_{n,3} and L_{3,n}, in every
dimension. The method is that of Theorem 15 (`../research33all/`).

## Exact construction (`kernel_n.py`)

- **Cube-root variables.** a = A³, b = B³, c = C³. Then Δ_n is a polynomial in (A,B,C).
- **Square-root factor.** Δ_n(C³,X³,X³) = (C−X)²·Q₁(C,X) by exact polynomial division, so
  σ_c(x) = (C−X)√Q₁(C,X). This is analytic and cancellation-free across the diagonal.
- **Kernel.** P = Δ_n(A³,B³,C³) − (C−A)(C−B)√(Q₁(C,A)Q₁(C,B)).
- **Derivatives.** d/db = (3B²)^{-1} d/dB and d/dc = (3C²)^{-1} d/dC.
- **Quantities.** ρ₀ = (∂_b − ∂_c)P at c = b, F₁ = ∂_b∂_c P, ρ₁ = (∂_b − ∂_c)F₁ at c = b, F₂ = ∂_b∂_c F₁.
- **Validation.** For n = 3 this reproduces the exact closed forms: ρ₀(1) = 1.54919 and ρ₁(1) = 0.465619 at a = 1.
- **Implementation note.** Use `lambdify(..., cse=True)`. Without it the derivative trees are too large.
- **Pitfall.** Numerical differentiation of this kernel, as in the first attempt in `probe_general_n.py`, gives
  wrong mixed derivatives near the diagonal. Only the exact symbolic route is reliable.

## Numerical findings (`kernel_n.py`, `spectrum_n.py`)

- **Two-level structure.** It holds for n = 4, 5, 6:
  - ρ₀ > 0 and ρ₁ > 0 at all tested points;
  - F₁(b → a, c) → 0 linearly, so F₁ vanishes on the boundary.
- **Small-r decay.** f_n(r) = F₂(a=0; b=r, c=1) ~ r^{k_n}, with k_3 = 2 and k_n = 2(n−3)/3 for n ≥ 4. Hence the
  a = 0 convolution kernel κ_n(u) = e^{(n−4)|u|/2} f_n(e^{−|u|}) decays like e^{−n|u|/6} for n ≥ 4.
- **Spectrum.** λ_min of T = ρ₁^{-1/2}F₂ρ₁^{-1/2}; the requirement is λ_min > −1:

  | n | a = 0 (Fourier, exact 1-D) | a = 1 (Nyström, s ∈ [−12,12]) |
  |---|---|---|
  | 3 | −0.0247 | −0.0207 |
  | 4 | −0.0307 | −0.0259 |
  | 5 | −0.0223 | −0.0176 |
  | 6 | (precision loss: needs more than 40 digits for u ≳ 30) | −0.0057 |

  So the operator inequality ρ₁ + F₂ ⪰ 0 holds numerically with a large margin for n = 3, 4, 5, 6.

- **Update** (`spectrum_hp.py`, 120-digit a = 0 transform; a = 1 in float, with n = 9 re-done in 60-digit
  mpmath):

  | n | κ_n′(0) | λ_min(T₀), a = 0 | λ_min(T₁), a = 1 |
  |---|---|---|---|
  | 4 | −0.043 | −0.0307 | −0.0239 |
  | 6 | −0.943 | −0.0099 | −0.0038 |
  | 7 | −2.36 | +0.0027 | ≈ 0 |
  | 8 | −4.93 | +0.0143 | −0.0080 |
  | 9 | −9.15 | +0.0248 | +5·10⁻⁹ (mpmath; the float value −1.23 was a cancellation artefact) |

  **Conclusion (numerical): for n = 3,…,9 the operator inequality holds with λ_min ≥ −0.031 ≫ −1.**

  For n ≥ 4, κ_n′(0) < 0, so κ̂_n(ξ) ~ −2κ_n′(0)/ξ² > 0 at large ξ. The Fourier tail is positive, which is
  easier than n = 3, where κ′(0) = 0 and the tail is negative of order ξ⁻⁴.

## Status of rigour for n ≥ 4

Not yet rigorous. Arb ball evaluation of the exact F₂ (about 940 operations after CSE for n = 4) is fast
(0.1 ms) and accurate at points. Box enclosures, however, suffer severe dependency: a 1% box encloses 0.64
as [−2.18, 3.48]. Plain box enclosures as used for n = 3 are hopeless here. The plan is a vectorised interval
Taylor-model pipeline:
- point values plus first-order terms, with second-derivative enclosures on small cells;
- a Lipschitz control in w′.
The required margin (≫ 0.5) leaves room for crude remainders.

## Plan for rigorous proofs, one n at a time

The steps are the same as for n = 3, using the symbolic expressions evaluated in Arb with high precision:
- **(A_n)** Fourier positivity of κ_n + ε at a = 0. Tails use Taylor bounds in B = r^{1/3}. Large ξ uses
  integration by parts; note that g′(0) need not vanish for n ≠ 3.
- **(B_n)** Schur bound at a = 1 over w′ = a/x ∈ [0, W₀] and u ∈ [−U, U]. Extreme regimes need explicit
  asymptotic bounds.
- **(C_n)** Exact identities: the cube-root factorisation, the boundary values and positivity of the jumps.

## The separable form: how to make n ≥ 4 rigorous (2026-11-30)

`separable.py` (exact; agreement with F₂ to 10⁻³⁹ for n = 3, 4) uses the Leibniz rule. Since ∂_b only touches
s(c,b),

  F₂(a,b,c) = ∂_b²∂_c²Δ_n(a,b,c) − Σ_{k=0}^{2} C(2,k)·[∂_c^k s(c,a)]·[∂_c^{2−k}∂_b² s(c,b)],
  with s(c,x) = √Δ_n(c,x,x).

By homogeneity set c = 1, with α = (a/c)^{1/3} and β = (b/c)^{1/3} ∈ [0,1], α ≤ β. Then

  F̂₂(α,β) = Pol(α,β) − Σ_k C(2,k)·U_k(α)·V_k(β).

Everything in the Schur bound reduces to F̂₂ and the 1-D function ρ̂₁(τ), times explicit powers:
- **Kernel.** Φ(w′,u) = F₂(w′, w′+1, w′+e^u)·e^{u/2}/√(ρ₁(w′;w′+1)·ρ₁(w′;w′+e^u)), with
  F₂(a,b,c) = c^{n−4}F̂₂(α,β) and ρ₁(a;x) = x^{n−3}ρ̂₁((a/x)^{1/3}).
- **Weight.** d(v)² = Φ(v,0)·c_n/κ_n(0), with Φ(v,0) = F̂₂(α_v,1)/((v+1)·ρ̂₁(α_v)) and α_v = (v/(v+1))^{1/3}.
- **Convolution kernel.** κ_n(u) = e^{(n−4)|u|/2}·F̂₂(0, e^{−|u|/3}) and c_n = ρ̂₁(0).

The one-variable functions U_k, V_k and ρ̂₁ can be tabulated rigorously in Arb on fine cells, using a
mean-value form: the value at the midpoint plus a derivative enclosure on the cell times h/2. Products of
independent one-variable enclosures barely overestimate. This avoids the dependency blow-up of evaluating
the full 2-D expression on boxes.

Behaviour as β → 0 for n = 4 (`separable.py` probe):
- Pol(α,β) → 4/15 and U₂V₂ → 4/15; they cancel, leaving F̂₂ ≈ 0.99·β².
- U₀V₀ and U₁V₁ are O(β²).
- No piece blows up.
- For n > 4 the prefactor e^{(n−4)u/2} = β^{−3(n−4)/2} amplifies absolute errors near β = 0. There one needs
  an analytic bound |F̂₂| ≤ Mβ^{3k_n}, obtainable by the maximum modulus principle on a complex circle in β.

Rigorous plan for n = 4:
- `tables_n.py`: rigorous cell enclosures of U_k, V_k, ρ̂₁ and of the derivatives needed for the mean-value
  form.
- `partA_n.py`: Fourier positivity of κ_n + ε, by Riemann sums from the tables. For large ξ, two
  integrations by parts with ε chosen so that ηλ > ∫|κ″|.
- `partB_n.py`: the Schur bound sup_{w′} ∫|R| < 1, using the tables, as in `../research33all/partB.py`.

## Theorem: E_{4,3} in every dimension (computer-assisted, 2026-11-30)

**Claim.** For PSD matrices A, B of any size, A_{4,3}(A,B) ≥ Tr(A^{4/3}B)³. Hence L_{4,3} and L_{3,4} hold in every
dimension.

**Structure.** The structure is that of the n = 3 proof (`../research33all/`), extended to general n.

1. **Reduction to the kernel.** By Proposition 11 of the paper, it is enough that P_a(b,c) = Δ_n(a,b,c) − σ_c(a)σ_c(b)
   is PSD on (a, ∞) for every a ≥ 0.
2. **Two-level decomposition, for all n.** In offset variables x = b − a, with K(x,y) = P(min, max):
   - P(a; a, c) = 0, because Δ_n(a,a,c) = Δ_n(c,a,a) = σ_c(a)².
   - ∂ₓ∂ᵧK = ρ₀δ + F₁. The jump is ρ₀ = σ_b(a)·(2/(3B²))·√Q₁(B,B) ≥ 0, since σ_c(b) = (C−B)√Q₁(C,B) has
     (∂_c − ∂_b)σ = (2/(3B²))√Q₁ at c = b.
   - F₁(a; a, c) = 0. Indeed, at b = a we have σ_c(a)∂_bσ_c(b) = ∂₂Δ_n(c,a,a) and ∂_b∂_cΔ_n(a,b,c) = ∂₁∂₂Δ_n(c,a,a),
     using the symmetry of Δ_n.
   - ∂ₓ∂ᵧF₁ = ρ₁δ + F₂.

   Hence, for f = Σv_j 1_{(0,x_j)} and G = ∫_·^∞ f,

     Σ v_j v_k K(x_j,x_k) = ∫ρ₀f² + ∫ρ₁G² + ⟨G,F₂G⟩.

   Steps 3–6 show ρ₁ + F₂ ⪰ 0.
3. **Homogeneity.** F₂ has degree n−4 and ρ₁ has degree n−3, so T = ρ₁^{−1/2}F₂ρ₁^{−1/2} has degree −1.
   - Every a > 0 is unitarily equivalent to a = 1.
   - The case a = 0 is the convolution T₀ = κ∗/c_n, with κ(u) = e^{(n−4)|u|/2}F̂₂(0, e^{−|u|/3}) and c_n = ρ̂₁(0).
4. **(A) Fourier positivity** (`partA_n.py`). κ̂ + ε̂ ≥ 0, with ε = ½e^{−30|u|}. Hence:
   - T₀ ⪰ −2η/(λc_n) = −0.0547;
   - k = (κ+ε)/c_n is positive definite.

   For ξ ≥ XI the proof integrates by parts three times, using κ′(0) < 0 and ∫|κ‴|. A grid with a second-order
   bound handles [0, XI].
   - Since 2026-12-02, ∫|κ‴| (and ∫u^k|κ| for M₂) is bounded cell by cell with a **second-order Taylor form**
     around each cell midpoint: |c_k(u)| ≤ |c_k(m)| + (k+1)|c_{k+1}(m)|h + C(k+2,2)·max_cell|c_{k+2}|·h², with
     c_k = κ^{(k)}/k!, h = 1/512 and thin enclosures at m. The crude cell enclosure now only enters with h².
   - The first-order (mean-value) form used before overestimated ∫|κ‴| about 9×: 1881 → 221 for n = 9 and
     9471 → 980 for n = 10. So XI fell from 84 to 17.5 (n = 9) and from 311 to 39.5 (n = 10).
   - Pointwise, |κ‴| is at most about 100 for n = 9 (`partA_ibp5_probe.py`). Five integrations by parts do not
     help, because ∫|κ⁽⁵⁾| ≈ 1.4·10⁷ (n = 9) gives XI = 85.
5. **(B) Weighted Schur bound** (`partB_n.py`). Write T₁ = D(k∗)D + R. With the piecewise-linear weight h of
   `weight_n4.json` (nodes approximate the Perron vector of |R|; floor 0.2), we prove
   sup_s (1/h(s))∫|R(s,u)|h(s−u)du < 1 by three pieces:
   - interval mean-value enclosures (first-order automatic differentiation over rigorous intervals, `dualiv.py`)
     on 4641 s-boxes × 6144 u-boxes;
   - analytic tails for |u| > 40;
   - an analytic far field for w′ > e^40.

   Hence T₁ ⪰ −‖R‖ ≻ −I.
6. **(C) Constants** (`partC_n.py`).
   - Q₁(1,T) has positive coefficients.
   - c_min ≤ ρ̂₁ on [0,1].
   - |F̂₂(α,β)| ≤ M β^{2(n−3)} on 0 ≤ α ≤ β ≤ 1. For β ≤ ¼ this comes from Cauchy estimates on the polydisc of
     radius ½, after the exact cancellation of every monomial of degree < 2n in P(A,B,1). The proof of that
     cancellation: ((1+x+⋯+xⁿ)² agrees with Σ_{k≤n}(k+1)x^k up to xⁿ, and X^{2n} is the first correction). For
     β ∈ [¼,1] the bound comes from interval boxes.

**Results** (n = 4; logs `partA_n4.log`, `partB_n4.log`, `partC_n4.log`; the first run is in `earlier_runs/`):

| part | statement | certified value |
|---|---|---|
| C | c_min ≤ ρ̂₁ | 0.60992 |
| C | M | 830 (M_small 829.1, M_box 1.475) |
| A | κ′(0) | −0.042869 |
| A | ∫\|κ‴\| | ≤ 2.3102 |
| A | XI | 5.5 |
| A | min over the ξ-steps of f − \|f′\|h − M₂h²/2 | 1.24·10⁻² > 0 |
| A | T₀ ⪰ | −0.0547 |
| B | max over 4641 s-boxes | 0.51713 |
| B | tails | ≤ 4.9·10⁻⁵ |
| B | far field | ≤ 3.8·10⁻⁵ |
| B | **sup B_h** | **≤ 0.51718 < 1** |

**Trust model.**
- **Numerical primitives.**
  - Interval arithmetic in float64 rounds every operation to nearest, then widens by one ulp (`ivec.py`).
  - Cube roots are self-validated.
  - Every exponential is computed in Arb (python-flint), never in libm.
  - The Fourier values are Arb integrals (`acb.integral`) of the analytic continuation, with `sqrt(analytic=True)`
    guarding the branch cut.
  - Every grid point and cell endpoint is a dyadic rational, hence exact in binary.
- **What is pen-and-paper.** The identities in step 2, the homogeneity reductions, the integrations by parts, and the
  Cauchy-estimate tail bounds.
- **Lean.** Not formalized.
- **Run times.** Part B runs 12 min on 4 cores; Parts A and C take under a minute each.

**Design tools (non-rigorous).** `schur_clean.py` gives the float Schur estimate (unweighted 0.79 for n = 4).
`weight_design.py` computes the Perron vector of |R| (eigenvalue 0.496) and writes the weight.

## Extension to n = 5, 6, 7, 8 (2026-11-30)

The same three parts, with three additions that the larger n require:

1. **Exact power series for small β** (`series_n.py`). The factor e^{(n−4)|u|/2} in Φ and κ amplifies float64
   cancellation in F̂₂(α,β) at small β, which breaks the interval enclosures for n ≥ 5 (a first n = 5 run of
   Part B gave a meaningless bound of 3938). From step C3,

     F̂₂(α,β) = Σ_{N≥2n} β^{N−6} P_N(α/β),   P_N(r) = Σ_{i+j=N} p_ij c(i,j) r^i.

   - The p_ij are exact rationals: p_ij = h_ij − [i=j=n] − σ_iσ_j/C, with σ_k the Taylor coefficients of
     √(Σ_{k≤n}(k+1)X^{3k} − C X^{2n}).
   - The sum is truncated at N₁ = 2n+26. The remainder and its α-, β- (and u-) derivatives are bounded through the
     Cauchy estimate |p_ij| ≤ M_r 2^{i+j}.
   - It is used wherever β ≤ 1/8. It is cancellation-free (relative error ~10⁻¹⁶ against 60-digit evaluation).
2. **Rank-one comparison term** (`weight_design.py --rank1`). For n ≥ 6 the residual R = T₁ − D(k∗)D has one
   dominant positive eigenvalue (1.07 at n = 6, 1.41 at n = 7). It comes from the near-separable structure of the
   kernel when b → a (w′ → ∞). Since v⊗v is PSD for every v, we use
   - P = D(k∗)D + v⊗v, with v a piecewise-linear interpolation (dyadic nodes on [−20,20], zero at both ends) of
     √μ·(top eigenfunction);
   - only part (B1) changes, because v vanishes wherever the tail and far-field bounds are used.

   Perron eigenvalue of |R′|, float design:

   | n | Perron of \|R′\| |
   |---|---|
   | 5 | 0.40 |
   | 6 | 0.55 |
   | 7 | 0.70 |
   | 8 | 0.87 |
3. **Well-conditioned variables** (`partB_n.py`, `Rfun2`). Work with P = e^{−s} and T = e^{u−s}:
   - α³ = 1/(1+T) or 1/(1+P);
   - ρ₁-arguments 1/(1+P), 1/(1+T);
   - d(we^{−u}) through α_v³ = 1/(1+T), v+1 = 1+1/T.

   Each quantity then has a single occurrence of the box variables, which removes the interval dependency that
   produced spurious negative enclosures. β³ is computed from P for s ≥ 0 and from w = e^s for s ≤ 0, so that no
   derivative is a difference of huge terms.

4. **Optimized multiplier for d** (`weight_design.py --optd`, n ≥ 8). Any real multiplier d keeps D(k∗)D PSD,
   so d need not match the diagonal.
   - We take d = d₀·m, with m = 1 + PLin on dyadic nodes of [−15, 15]; m = 1 outside, so the tail and far-field
     bounds are unchanged.
   - In the float design, m is a Gaussian-bump profile (centres −4, −2.5, …, 8), optimized by Nelder–Mead to
     minimize the Perron eigenvalue of |R′|. It mostly lowers d by 15–30% around w′ ≈ 1.
   - Float Perron of |R′|:

     | n | without m | with m |
     |---|---|---|
     | 8 | 0.871 | 0.523 |
     | 9 | 1.045 | 0.676 |
     | 10 | 1.235 | 0.880 |

     This makes n = 9, 10 plausible.
   - Restricting the bumps to s ≥ −4 matters. Bumps further left perturb the convolution-like region w′ → 0, where
     d₀ is already right, and create residual rows that the Perron weight barely sees.
   - The rigorous runs then need finer boxes wherever the weight ratio h(s−u)/h(s) is large:
     `BMV_GRID=fine2` uses u-boxes of 1/1024 for |u| ≤ 4 and 1/256 on [4, 20], and s-boxes of 1/512 on
     [−6, 10]. Otherwise first-order box terms, multiplied by weight ratios up to about 10, dominate.

**Status** (2026-12-03; Part A rerun for every n with the second-order Taylor form, old logs in
`earlier_runs/partA_n*_firstorderI3.log`).

| n | Part C (M) | Part A (min margin) | Part B: sup B_h | verdict |
|---|---|---|---|---|
| 4 | ✓ (830) | ✓ (1.24·10⁻², XI = 4) | ✓ **0.5172** | **E_{4,3} proved in every dimension** |
| 5 | ✓ (6156) | ✓ (6.29·10⁻³, XI = 5.5) | ✓ **0.4604** (with v⊗v) | **E_{5,3} proved in every dimension** |
| 6 | ✓ (56419) | ✓ (1.15·10⁻², XI = 7) | ✓ **0.6331** (with v⊗v) | **E_{6,3} proved in every dimension** |
| 7 | ✓ (468038) | ✓ (3.04·10⁻², XI = 10.5) | ✓ **0.8843** (with v⊗v) | **E_{7,3} proved in every dimension** |
| 8 | ✓ (3436612) | ✓ (5.30·10⁻², XI = 16) | ✓ **0.6184** (v⊗v, multiplier m, grid fine2) | **E_{8,3} proved in every dimension** |
| 9 | ✓ (22918824) | ✓ (7.09·10⁻², XI = 17.5, UA = 36) | ✓ **0.7280** (v⊗v, m, grid fine2, U = 50, SMAX = 50) | **E_{9,3} proved in every dimension** |
| 10 | ✓ (142158305) | ✓ (1.86·10⁻², XI = 39.5, UA = 30) | ✓ **0.9416** (two rank-one terms, m, grid fine5, U = 50, SMAX = 50) | **E_{10,3} proved in every dimension** |
| 11 | ✓ (834298725) | ✓ (1.31·10⁻², XI = 66.5, UA = 36) | three rank-one terms, grid fine7: running since 2026-12-03 11:00 UTC (sampled rows ≤ 0.69) | Parts A and C done; B running |

Provenance of the logs:
- Every log in this folder (`partA_n*.log`, `partB_n*.log`, `partC_n*.log`) comes from the final scripts here.
- The Part B certificates for n = 5 and n = 6 were first produced by the previous version of
  `rig.F2hat_auto`, which used the short series only (`earlier_runs/`; bounds 0.4627 and 0.6411). The final
  version reproduces them with slightly better bounds.
- The first n = 7 run of Part B failed with bound 1.94 (`earlier_runs/partB_n7_failed_shortseries.log`). In the
  band 1/8 < β ≤ 0.35 the clean forms lose too much to cancellation, amplified by e^{3u/2}/w′². The long series
  (radius 3/5, 2n+64 degrees) fixes this.
- n = 8 uses `BMV_GRID=fine`: u-boxes of width 1/1024 for |u| ≤ 4, and s-boxes of width 1/512 for |s| ≤ 6. At
  n = 7 the first-order box terms added 0.115 to the float value; the fine grid cuts this by about 4×.
- Part A uses adaptive ξ-steps (|f′|h + M₂h²/2 ≤ f/2). Its cells use both series.
- **n = 10 (done 2026-12-03; the final design is in "Several rank-one terms" below).**
  - The first Part B run on `fine2` failed (`earlier_runs/partB_n10_fine2_overflow.log`), for two reasons:
    - three boxes at s ≥ 49.6 overflowed float64 in ρ₁ρ₁. For n ≥ 10 the code now uses √ρ₁·√ρ₂; n ≤ 9 keeps
      the original form, so its logs reproduce exactly;
    - the row at s ≈ 16 reached 1.84 on 1/8-wide s-boxes. On 1/128-wide boxes the same row is 0.011.
  - Grid `fine3` adds fine s-boxes on [10, 24]. With it the core rows reach 0.93–0.97, against a float design of
    0.878, which is too tight.
  - A one-term run on `fine4` (s-boxes of 1/1024 on [−6, 10], u-boxes of 1/2048 on [0, 4], 20017 × 26496 boxes)
    was stopped on 2026-12-01 (disk and memory pressure) and restarted on 2026-12-02. It was stopped for good on
    2026-12-03, when single-row checks showed that the one-term design fails (see below).
  - **Part A for n = 10 is VERIFIED (2026-12-02, `partA_n10.log`).**
    - With the second-order Taylor form, ∫|κ‴| ≤ 980.4 and XI = 39.5, against 311 with the first-order form.
    - The grid has 2528 adaptive points on [0, 39.5], minimum margin 1.86·10⁻² at ξ ≈ 39.5. The run took 592 s.
    - The first-order run had reached only ξ = 271 after 27 h
      (`earlier_runs/partA_n10_stopped_xi271.log`).
- **Precision bug found and fixed (2026-12-01).** `rig.exp_iv` set Arb's global precision to 96 bits and did not
  restore it, so Part A's Fourier integrals ran at 96 bits instead of the intended 90 + 0.72(n−4)·UA bits.
  - The n ≤ 8 results were still valid, since Arb's error bounds are rigorous at any precision
    (`earlier_runs/partA_n*_prec96.log`).
  - `exp_iv` and `cleaneval._arb_iv` now restore the caller's precision, and Part A pins its precision before the
    grid. Part A was rerun for every n at the intended precision; n = 4..8 reproduce the same margins.
  - Part B was unaffected: it uses Arb only inside `exp_iv` and sets its own precision for the constants.
- **The n = 9 Part A failure at ξ ≈ 40.2 was not a precision problem.** The run stopped with f ∈ [±0.0464], an
  inconclusive ball rather than a counterexample. The cause is the tail term: Part A integrates κ on [0, UA] and
  bounds the rest by M e^{−n·UA/6}.
  - With the default UA = 14 (n = 9) and M ≈ 2.3·10⁷, the tail terms are 0.0232 for f and 0.340 for f′, larger
    than f ≈ 0.012 there (`earlier_runs/partA_n9_UA14_tailtoolarge.log`).
  - With `--ua=36` (precision 219 bits) they are about 10⁻¹⁶.

The negative part of R′ grows with n (λ_min(R′) = −0.43, −0.54, −0.66 for n = 6, 7, 8). So for n ≥ 9 the
D(k∗)D + v⊗v comparison has to be improved, for instance by optimizing d and v jointly.

## Several rank-one terms (2026-12-03)

The comparison operator stays positive semidefinite with any number of rank-one terms:
P = D(k∗)D + Σᵢ vᵢ⊗vᵢ. Before this, only the top positive eigenfunction of R was removed.

- For n = 10 with the stored multiplier, R has a second positive eigenvalue of 0.577. Removing it lowers the
  float Perron value of |R′| from 0.856 to 0.639 (`multi_rank1.py`, grid h = 0.04).
- Re-optimising the multiplier m for two terms is much better still (`weight_design.py --rank=2 --optd`).
  For n = 10 the float Perron value is **0.398**, against 0.856–0.878 with one term, and λ_min(R′) = −0.256,
  against −0.479.
- n = 11 and n = 12 without a multiplier have λ_min(R) = −1.02 and −1.14. That is below −1, so no Schur weight
  can work there until the multiplier is optimised.
- Code:
  - `weight_design.py --rank=K` writes the K terms as `"vs"`; a single term keeps the old `"v"` key;
  - `partB_n.py` subtracts every term in the box enclosures. All vᵢ vanish for |s| ≥ 20, so the tail (B2) and
    far-field (B3) bounds are unchanged.
- **n = 10 switched to two rank-one terms (2026-12-03).**
  - `weight_n10.json` now holds the stored multiplier plus 2 terms (float weighted Schur bound 0.670). The old
    one-term design is in `earlier_runs/weight_n10_oneterm.json`.
  - Rigorous single-row checks showed the one-term design fails at s ≈ 1–5: rows 1.04–1.08 even on fine4. The
    error comes from the 1/256 u-boxes on [4, 6]. So the fine4 run was stopped
    (`earlier_runs/partB_n10_fine4_oneterm_stopped2.log`).
  - New grid **`fine5`**: as fine3, but with u-boxes of 1/2048 on [4, 7] (11 825 × 29 056 boxes). With the two-term
    design, sampled rows over s ∈ [−40, 45] are all ≤ 0.89, worst near s = −4.5.
  - **The full fine5 run passed (2026-12-03, `partB_n10.log`):** sup_s B_h(s) ≤ **0.94164** < 1, in 16 444 s on 6
    processes (`BMV_GRID=fine5 BMV_U=50 BMV_SMAX=50`).
    - The box part (B1) is 0.93069, worst on the s-box [−4.75, −4.748]. The tails |u| > 50 (B2) add 0.0109, and
      the far field w′ ≥ e^50 (B3) gives 0.0062.
    - With Parts A and C this proves **E_{10,3} in every dimension**.
    - The gap to the float value 0.670 is the first-order box error.
- **n = 11 (2026-12-03).**
  - Part C is VERIFIED (`partC_n11.log`): M₁₁ = 834 298 725, c_min = 5.742, in 70 s.
  - Part A is **VERIFIED** (`partA_n11.log`): ∫|κ‴| ≤ 2473, XI = 66.5, 5403 adaptive points, margin 1.31·10⁻².
  - Float design with three rank-one terms (`weight_n11.json`, multiplier optimised for two): weighted Schur
    bound 0.361. With the multiplier optimised for three terms (`weight_n11_k3opt3.json`) it is 0.256.
  - Part B is **blocked**: the rigorous first-order float64 enclosures are too loose. Sample rows on fine5 give
    1.07 at s = −5.25 and 1.02 at s = 6; on fine3 they give up to 2.4 near s = 2.
  - The errors peak at |u| ≈ 3.15. That is where the clean forms take over from the long boundary series, whose
    radius covers only β ≤ 0.35, i.e. u ≥ 3.15. They also peak in the steep region s − u ∈ [−4, −2]; the
    one-term n = 10 design shows the same effect, more weakly.
  - Next step: higher-precision clean forms near u ≈ 3, a boundary series with a larger radius, or second-order
    (Hessian) enclosures, which make the box error O(h²).
  - Meanwhile targeted grids work. **`fine6`** has u-boxes of 1/4096 on [2.5, 4] (the series/clean-form
    switch), 1/2048 on [4, 12] and 1/1024 on [0, 2.5], with s-boxes of 1/1024 on [−6, 10]. It brings the failing
    rows (s = −6, −5.25, 0.5, 4.5, 5.5) down to 0.31–0.54.
  - **`fine7`** uses the same u-boxes with 1/512 s-boxes: sampled rows ≤ 0.69. The full fine7 run (11 825 × 56 192
    boxes, about 7 h on 6 processes) started on 2026-12-03 at 11:00 UTC, right after n = 10 finished.
