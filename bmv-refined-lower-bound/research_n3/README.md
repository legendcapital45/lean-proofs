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
| 11 | ✓ (834298725) | ✓ (1.31·10⁻², XI = 66.5, UA = 36) | ✓ **0.8507** (three rank-one terms, m, grid fine7 plus a second-order patch of 70 s-boxes, U = 50, SMAX = 50) | **E_{11,3} proved in every dimension** |
| 12 | ✓ (4689130967) | ✓ (1.68·10⁻², XI = 68, UA = 36) | ✓ **0.5082** (three rank-one terms, m, second-order bounds on every box, third series, U = SMAX = 60, SMIN = −80, far box 16-fold) | **E_{12,3} proved in every dimension** |
| 13 | ✓ (25459080677) | ✓ (4.67·10⁻¹, XI = 9.5, UA = 36; `--cellref=16 --tail4`, 593 s) | ✓ **0.6560** (same settings as n = 12) | **E_{13,3} proved in every dimension** |
| 14 | ✓ (134377701779) | ✓ (5.95·10⁻¹, XI = 10, UA = 36; `--cellref=16 --tail4`, 690 s) | ✓ **0.8171** (same settings as n = 12) | **E_{14,3} proved in every dimension** |
| 15 | ✓ (692811325190) | ✓ (7.38·10⁻¹, XI = 10.5, UA = 36; `--cellref=16 --tail4`) | ✓ **0.9575** (as n = 12, with `BMV_RESCALE=1` (overflow-free scale factor), U = SMAX = 70; the earlier samples `rows_n15.log` were all inf from the overflow) | **E_{15,3} proved in every dimension** |
| 16 | ✓ (14814879687492) | ✓ (8.98·10⁻¹, XI = 12, UA = 36; `--cellref=16 --tail4`) | ✓ **0.9490** (two passes: the standard grid (`partB_n16_pass1.log`), then `patch_n.py` with REFTOL = 1e-4, REFRATIO = 0.1, REFDEPTH = 2 on the 1266 s-boxes ≥ 0.95 (`partB_n16_patch.log`); U = SMAX = 76, SMIN = −90, `BMV_RESCALE=1`) | **E_{16,3} proved in every dimension** |

Provenance of the logs:
- Every log in this folder (`partA_n*.log`, `partB_n*.log`, `partC_n*.log`) comes from the final scripts here.
- Exception: `partB_n11_fine7.log` stops with a traceback after (B1), because that 10-hour process mixed two code
  versions (see n = 11 below). Its (B1) results are used through `partB_n11_B1.json`, and `partB_n11.log` redoes
  the final step.
- Exception: `partB_n12_smin60.log` is the first n = 12 Part B run. It stopped with a traceback during (B1) and
  certifies nothing (see "First n = 12 Part B run" below).
- `partA_n13_cr1_partial.log` and `partA_n14_cr1_partial.log` are the first Part A runs for n = 13 and 14. They
  were stopped at ξ = 133 and 124 and are superseded by `partA_n13.log` and `partA_n14.log`.
- In the copies on GitHub, local directory prefixes in tracebacks are shortened to `bmv-refined-lower-bound/...`.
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
  - **Part B is VERIFIED (2026-12-03, `partB_n11.log`): sup_s B_h(s) ≤ 0.85068 < 1.** With Parts A and C this
    proves **E_{11,3} in every dimension**.
    - The fine7 run (`partB_n11_fine7.log`, per-box results in `partB_n11_B1_fine7.json`; 36 320 s on 6 processes,
      `BMV_GRID=fine7 BMV_U=50 BMV_SMAX=50`) certified 11 755 of the 11 825 s-boxes, with bounds ≤ 0.79931.
    - The other 70 boxes, s ∈ [−6.547, −6.0], had first-order bounds 0.806–1.423. Below s = −6, fine7 switches from
      s-boxes of width 1/512 to 1/128, so the s-derivative term of the first-order enclosure grows four-fold. (The
      sampled fine7 rows were at s = −6 itself, inside the fine band, which is why they missed this.)
    - Those 70 boxes were recomputed with the second-order enclosures, their refinement and the third series, on the
      standard u-grid with |u| ≤ 50 (`patch_n11.py`; `partB_n11_patch.log`, `partB_n11_patch.json`; 351 s on 3
      processes). Their bounds are now 0.150–0.266.
    - Each s-box bound is an independent upper bound for the weighted rows of that box over |u| ≤ 50. So the merged
      list (`partB_n11_B1.json`: per box the smaller bound, and the larger d(w) enclosure) certifies (B1). Its max is
      0.79931, on the first-order box [−6.555, −6.547] just below the patch.
    - `BMV_GRID=fine7 BMV_U=50 BMV_SMAX=50 python partB_n.py 11 7 final` loads the merged list, checks that its
      boxes are exactly the fine7 s-boxes, and adds the tails |u| > 50 (B2): 0.05137. The far field w′ ≥ e^50 (B3)
      is 0.02827.
    - Why a separate final step: the fine7 process stopped with a traceback after printing (B1), before (B2). It had
      run for 10 h while the second-order code was being added, so its main process still held the old `rig.py`
      and imported the new `series_n.py` lazily at the end (`module 'rig' has no attribute 'HDual'`). The (B1)
      numbers were already in the json; the final step redoes (B2) and (B3) with one code version.
    - Soundness check (`order2_checks/float_row.py`): the actual row values at the midpoints of three patched boxes
      are 0.2473, 0.1690 and 0.1340, below their bounds 0.2660, 0.1876 and 0.1498. Evaluated with the third series
      instead of the closed forms, the actual values agree to four digits (0.2473, 0.1690). At s = −5 the actual
      value is 0.3571, against the first-order fine7 bound 0.5784.
    - Cross-check queued: all of Part B for n = 11 again, with the second-order method and the n = 12 settings
      (`BMV_TAG=_o2`, log `partB_n11_o2.log`), after n = 14.
- **n = 12 (2026-12-03).**
  - Part C is VERIFIED (`partC_n12.log`): M₁₂ = 4 689 130 967, c_min = 6.9008, in 69 s.
  - Part A is VERIFIED (`partA_n12.log`, `--ua=36`, 297 bits): κ₁₂(0) = 97.6534, κ₁₂′(0) = −38.06581,
    ∫|κ‴| ≤ 3441, XI = 68, 5231 adaptive points, margin 1.68·10⁻² at ξ ≈ 54.25, in 4598 s.
  - Float design with three rank-one terms, multiplier optimised for two (`weight_n12.json`,
    `weight_n12_design.log`): Perron value 0.421, weighted Schur bound 0.439, λ_min(R′) = −0.306. The multiplier
    takes values in [0.62, 2.01].

## Second-order Part B enclosures (2026-12-03, `BMV_ORDER=2`)

Why: for n = 12 the first-order rows fail even on fine7 (rows up to 1.21 at s ≈ 1; float design 0.439). The
cause is the band β ∈ (0.35, ≈0.45) just above the long boundary series. There the closed form
F̂₂ = Pol − Σ C(2,k) U_k(α)V_k(β) cancels by a factor of about 10⁵. Point values are still precise (relative
error about 10⁻⁹), but interval enclosures over boxes are not: the Hessian enclosures there are about 10⁶ times
the true second derivatives. Box gradients suffer the same way, so first-order bounds need extreme grids.

Method (`partB_n.py` with `BMV_ORDER=2`; the default `BMV_ORDER=1` is unchanged and reproduces the published
rows bit for bit):
- `hdualiv.py`: an `HDual` carries enclosures of the value, the gradient and the Hessian over a box. The rules
  are the exact Leibniz and chain rules evaluated in interval arithmetic. The series remainder gets second-derivative
  bounds from `series_n.Series.rem2`, by termwise differentiation; beyond N = 400 an explicit majorant is used.
- Per u-box, with the value and gradient at the box midpoint m (thin) and the Hessian enclosure H over the box,
  for every s in the s-box:

      ∫_{u-box} |R(s,u)| du ≤ L(C, g) + du |H_ss| ds²/8 + |H_su| (ds/2) du²/4 + |H_uu| du³/24,

  with C = |R(m)| + |R_s(m)| ds/2 and g = |R_u(m)|. Here L(C, g) = du·C if C ≥ g du/2, and (C² + g² du²/4)/g
  otherwise; it is the exact maximum of ∫|c + g′t| dt over |c| ≤ C, |g′| ≤ g, |t| ≤ du/2. So the u-linear term
  drops out of the integral when R keeps its sign on the box. This is Taylor's theorem with the Lagrange
  remainder on the segment from m, which stays in the convex box.
- It needs R to be C² on the box. Each side u ≥ 0, u ≤ 0 uses one analytic formula. The piecewise-linear
  multiplier and rank-one terms must have no node inside the t-range [s0 − u1, s1 − u0]. Boxes where a node lies
  inside use the first-order bound. Every box contributes min(first-order, second-order).
- Adaptive refinement. A u-box whose bound exceeds its main part du·C by more than `REF_RATIO`·(main part) and
  `REF_TOL` (both weighted by h) is split into `REF_U` u-parts and its s-box into `REF_S` s-parts (dyadic).
  Its contribution becomes the maximum over the s-parts of the sum over the u-parts, recursively to depth
  `REF_DEPTH`. This is valid because sup_s Σ_boxes ≤ Σ_boxes sup_s, and a sup over a union of s-parts is the
  maximum of the sups.
- Checks (`scratchpad` test scripts, summarised here):
  - HDual gradients agree with Dual gradients to 10⁻¹¹, and Hessians with finite differences to 4–5 digits;
  - 4 416 random points in 69 boxes (n = 10, s = −4.75) all satisfy the second-order containment;
  - with `BMV_ORDER=1` the n = 10 row at s = −4.75 is recomputed as 0.9306916291358419, identical to
    `partB_n10_B1.json`.
- Effect:
  - n = 10, s = −4.75, standard grid (u-boxes 1/256): first order 3.63, second order 0.730, against 0.931 on
    fine5;
  - n = 12, s = 0.5: unrefined second order 1.76 (standard grid), refined 0.437, against a main part of 0.427.

### A third boundary series with a certified larger radius (`BMV_SERIES3=1`)

The closed form is used for β > 7/20 only because the long series stops there. Its Cauchy radius 3/5 came
from the sufficient condition 1 − Σ_{k≥1}(k+1)r₀^{3k} − C r₀^{2n} > 0, which certifies only r₀ ≤ 0.66.
- What the Cauchy bound actually needs is that s(X) = √(g(X)/C), with g(X) = Σ_{k≤n}(k+1)X^{3k} − C X^{2n}, is
  analytic on |X| ≤ r₀, i.e. that g has no zero there. `series_n.admissible` now also accepts r₀ when FLINT/Arb
  isolates every complex root of the integer polynomial g (`fmpz_poly.complex_roots`) with |root| > r₀
  certified. The bound M_r = 2S/C + 2r₀^{2n} uses only |s|² = |g|/C and stays valid.
- Smallest |root| of g: 0.7803 (n = 10), 0.7908 (11), 0.8007 (12), 0.8091 (13). So r₀ = 3/4 is admissible for
  these n; the check accepts 4/5 for n = 12 and rejects 0.8007.
- `BMV_SERIES3=1` adds the series with r₀ = 3/4 and N1 = 2n + `BMV_SERIES3_K` (default 100), and uses it for
  7/20 < β ≤ 1/2. The closed forms then serve only β > 1/2, where their cancellation is about 100 times milder
  (F̂₂ ≈ 1.2·10⁻³ at β = 1/2 for n = 12, against 2.2·10⁻⁵ at β = 0.4).
- n = 12, K = 80 (5265 coefficients): remainder at β = 1/2 is 1.1·10⁻¹⁰ (value), 1.7·10⁻⁸ and 5.7·10⁻⁹ (first
  derivatives), 2.6·10⁻⁶ (∂²_β). The series agrees with the closed form at (α, β) = (0.2, 0.45) to 10 digits.
- The switch is off by default, so every earlier computation is unchanged.

### Soundness checks and speed (n = 12, 2026-12-03)

- Actual row values (`float_row.py`: the trapezoid rule on a u-grid of step 1/4096, R from the same formulas at
  points) against the rigorous second-order bounds of the s-boxes starting at the same s:

  | s | actual row value | rigorous bound (standard grid, third series) |
  |---|---|---|
  | 0.5 | 0.4228 | 0.4995 (with safety-net refinement) / 0.5378 (none) |
  | 8 | 0.0821 | 0.1290 / 0.5409 |
  | 20 | 0.0012 | 0.0335 / 0.4366 |
  | −5.25 | 0.4388 | 0.5047 (none) |
  | −20 | 0.0048 | 0.1414 (none) |

  Every bound lies above the actual value, as it must.
- Speed. A profile of one row showed 15 of 24.6 s in the series polynomials and 8 s in the closed forms, all
  spent in HDual products inside Horner loops. With `BMV_ORDER=2`, a polynomial p of an HDual argument x is now
  evaluated as p, p′, p″ by the simultaneous Horner recurrences in interval arithmetic, followed by the chain rule
  (value p(x), gradient p′(x)x_i, Hessian p″(x)x_i x_j + p′(x)x_ij). That is about 6 interval operations per
  coefficient instead of about 28. Dual arguments take the same route only in this mode (`rig.FASTPOLY`).
  Intervals, Duals in the first-order mode, and the Taylor jets of Part A keep the original loop, so earlier
  results reproduce bit for bit; the published n = 10 row was rechecked after this change.

### Plan for n = 12 and n = 13 Part B (2026-12-03)

- Settings: `BMV_ORDER=2 BMV_SERIES3=1 BMV_SERIES3_K=80 BMV_GRID=standard BMV_U=60 BMV_SMAX=60`, with safety-net
  refinement `BMV_REFTOL=1e-3 BMV_REFRATIO=1.0 BMV_REFDEPTH=1 BMV_REFU=2 BMV_REFS=4`. That is 4802 s-boxes ×
  7424 u-boxes, about 7 s per row.
- |u| ≤ 60 and w′ ≤ e^60 (not 50), because M₁₂ ≈ 4.7·10⁹ and M₁₃ ≈ 2.5·10¹⁰. With U = SMAX = 50 the tail term
  (B2) would be about 0.24 for n = 12. With 60 the float previews are 1.6·10⁻³ and 7.2·10⁻³ for (B2), and
  8.5·10⁻⁴ and 3.7·10⁻³ for (B3), for n = 12 and n = 13.
- Sampled rows (rigorous):
  - n = 12: 0.4995 (s = 0.5), 0.342 (5.5), 0.468 (−5.25), 0.493 (1.5), 0.129 (8), 0.034 (20), 0.111 (−20),
    0.457 (−4.75).
  - n = 13: 0.639, 0.378, 0.598, 0.631, 0.208, 0.039, 0.179, 0.571, 0.631 (3), 0.280 (−6).
- n = 13 design (`weight_n13.json`, three rank-one terms, multiplier for two): Perron 0.496, weighted Schur bound
  0.521. Part C: M₁₃ = 25 459 080 677, c_min = 8.166, in 92 s.
- n = 14 (2026-12-03): Part C is VERIFIED (`partC_n14.log`): M₁₄ = 134 377 701 779, c_min = 9.538, in 105 s.
  Design (`weight_n14.json`, `weight_n14_design.log`; three rank-one terms, multiplier for two): Perron 0.583,
  weighted Schur bound 0.620. The third series is admissible (r₀ = 3/4).
  - Sampled rigorous rows (same settings as n = 12, 13): 0.742 (s = 0.5), 0.785 (−5.25), 0.743 (1.5), 0.750 (3),
    0.349 (−6), 0.434 (5.5), 0.378 (8), 0.062 (20), 0.304 (−20).
  - Part A is VERIFIED (`partA_n14.log`, see below); Part B is queued after n = 13 (`partB_n14.log`).
- Order of the runs (each starts when the previous Part B log shows its result): n = 12, n = 13, n = 14, then the
  n = 11 cross-check.
- **First n = 12 Part B run (21:07–22:26 UTC, `partB_n12_smin60.log`): stopped, and the fix.**
  - The run stopped before printing any bound. On the one first-order box w′ < e^SMIN (SMIN = −60), the enclosure
    of d(w′e^{−u})² contained negative numbers, so its square root raised `ValueError`, and `Pool.map` discarded all
    4801 rows.
  - The cause is the new range U = 60. That box covers v = w′e^{−u} up to e^{SMIN+U} = 1, so α_v ranges over
    [0, 0.79]. With U = 50 (n ≤ 11) it covered only v ≤ e^{−10}. No bound was wrong; the run just stopped.
  - Fix 1 (`partB_n.py`, `BMV_SMIN`): the regular s-boxes start at SMIN, and the program requires SMIN ≤ −U − 10.
    The default stays −60, so all earlier runs reproduce exactly. The n = 12–14 runs use SMIN = −80 (4961 s-boxes).
  - Fix 2 (`BMV_FARF`). Testing that box for n = 12–14 (`farbox_check.py`, `farbox_check.log`) found a second
    problem: with the standard u-boxes its row bound is 0.603, 1.750 and 3.920, although R is tiny there
    (R → −ETA e^{−LAM|u|}/c_n as w′ → 0). The first-order u-derivative enclosure of the clean forms just below
    u = 3 ln 2 (β just above 1/2) is loose, and du/2·sup|R_u| sums to O(1). Splitting that box's u-boxes F-fold
    brings it down roughly like 1/F²: 0.0140, 0.0307, 0.0629 at F = 8 and 0.0071, 0.0107, 0.0183 at F = 16. The
    runs use `BMV_FARF=16`, which costs about a minute on one core.
  - That box leaves out the rank-one terms and the multiplier factors. The program now checks that this is exact
    (v_i(s) = 0 and m(s) = 0 for s ≤ SMIN, m(s−u) = 0 for s−u ≤ SMIN + U). For n = 8–14 the multiplier vanishes
    below −9.25, so the earlier certificates (SMIN + U = −10) satisfy this too.
  - **Result (2026-12-04 01:08 UTC, `partB_n12.log`): n = 12 Part B is VERIFIED, sup_s B_h(s) ≤ 0.50816 < 1.**
    (B1) 0.50657 on the s-box [0.359375, 0.3671875], (B2) 0.0015896, (B3) 0.00084803; 9046 s on seven cores, no
    s-box marked uncertified. With Parts A and C, **E_{12,3} holds in every dimension.** The bound sits just above
    the float row values (0.42–0.44 at s = 0.5 and −5.25).
  - **Result (2026-12-04 02:27 UTC, `partB_n13.log`): n = 13 Part B is VERIFIED, sup_s B_h(s) ≤ 0.65603 < 1.**
    (B1) 0.64886 on the s-box [0.3828125, 0.390625], (B2) 0.0071669, (B3) 0.0037131; 4738 s on seven cores, no
    s-box marked uncertified. With Parts A and C, **E_{13,3} holds in every dimension.** The sampled rigorous
    rows (≤ 0.64) had predicted this. n = 14 started at 02:27 UTC with the same settings.
  - **Result (2026-12-04 04:06 UTC, `partB_n14.log`): n = 14 Part B is VERIFIED, sup_s B_h(s) ≤ 0.81707 < 1.**
    (B1) 0.78515 on the s-box [−5.25, −5.2421875], (B2) 0.031923, (B3) 0.016088; 5938 s on seven cores (with
    some test jobs on the eighth), no s-box marked uncertified. With Parts A and C, **E_{14,3} holds in every
    dimension.** The tails are now visible (0.048 together, against 0.011 for n = 13): M₁₄ is 5.3 times M₁₃.
  - **Result (2026-12-05 03:44 UTC, `partB_n15.log`): n = 15 Part B is VERIFIED, sup_s B_h(s) ≤ 0.95752 < 1.**
    `BMV_RESCALE=1`, U = SMAX = 70, SMIN = −80, 5041 s-boxes × 8064 u-boxes. (B1) 0.95657 on the s-box
    [−4.75, −4.7421875], (B2) 0.00095080, (B3) 0.00046677; no s-box marked uncertified. With Parts A and C,
    **E_{15,3} holds in every dimension.** About 2.5 h of computation on seven cores; the logged 85 068 s include a
    system sleep from 05:41 UTC on 12-04 to 02:49 UTC on 12-05 (`pmset -g log`). The largest row sits at
    s ≈ −4.75, where the float design also peaks (w′ = 0.00874); the sampled rows had missed it (≤ 0.897).
  - **Result (2026-12-06 00:38 UTC, `partB_n16.log`): n = 16 Part B is VERIFIED, sup_s B_h(s) ≤ 0.94904 < 1.**
    Pass 1 (`partB_n16_pass1.log`, standard settings, 5169 s-boxes × 8448 u-boxes, U = SMAX = 76, SMIN = −90):
    max 2.38624 (s-box [−16.125, −16.0]), so it fails on its own. Pass 2 (`patch_n.py`, `partB_n16_patch.log`,
    `partB_n16_patch.json`): the 1266 s-boxes with bound ≥ 0.95 recomputed with REFTOL = 1e-4, REFRATIO = 0.1,
    REFDEPTH = 2 (largest 1.31116 → 0.92937 at s = −4.75); none stays ≥ 0.95, so round 2 (≥ 0.985) had nothing to
    do. Final step on the merged list: (B1) 0.94816 on the s-box [7.5703125, 7.578125] (a first-pass box),
    (B2) 0.00087578, (B3) 0.00041936. With Parts A and C, **E_{16,3} holds in every dimension.** Computation about
    1.7 h (pass 1) + 2.4 h (pass 2) on seven cores; the wall time of pass 1 (66 465 s) includes system sleeps.
  - **n = 11 cross-check (`partB_n11_o2.log`, 2026-12-06): VERIFIED, 0.45796 < 1** with the second-order method on
    the standard grid (U = SMAX = 50): (B1) 0.40659, (B2) 0.051365, (B3) 0.028272; 4344 s. An independent second
    certificate for n = 11, much stronger than the first-order one (0.8507).
- **Overflow-free scale factor for n ≥ 15 (`BMV_RESCALE=1`, 2026-12-04).**
  - R contains c^{n−4} / (x₁x₂)^{(n−3)/2} with x₁ = w′+1, x₂ = w′+e^u. At n = 15 the powers x^{n−3} overflow double
    precision at w′ or e^u ≈ e^60, and U = 60 is too small for the tails (B2 ≈ 0.19). Since c = x₂ for sign > 0
    and c = x₁ for sign < 0, the factor equals x_c^{(n−5)/2} / x_o^{(n−3)/2} (even n: x_c^{(n−6)/2} / x_o^{(n−4)/2}
    · √(x_c/x_o)). `scale_factor` in `partB_n.py` evaluates this form; it stays below e^420 for n = 15 at e^70.
  - Off by default, so all earlier runs reproduce exactly (checked: the n = 13 box [0.3828125, 0.390625] gives
    0.64886 again without the flag). With it each of x₁, x₂ occurs once, and the bounds are tighter: 0.614
    instead of 0.649 there, and 0.720 instead of 0.759 for n = 14 (`rescale_check.log`, `rescale_check3.log`).
  - n = 15 previews at U = SMAX = 70: tails (B2) 0.00095 and (B3) 0.00047 (placeholder rows); 32 sampled rows
    over −20 ≤ s ≤ 20, the s-box width changes at ±16 and the far box: all ≤ 0.897.
- **n = 16 preparation (2026-12-04).** Part C VERIFIED (`partC_n16.log`, M₁₆ = 14 814 879 687 492, 111 s); Part A
  VERIFIED (`partA_n16.log`, margin 0.898, XI = 12, κ′(0) = −145.33017). Float design 0.847 with three rank-one
  terms (`weight_n16_design.log`); a fourth term (eigenvalue 0.068) and weight nodes of step 1/8 give no gain
  (0.8469, 0.8476). Tails at U = SMAX = 76: (B2) 0.00088, (B3) 0.00042. On the standard grid the sampled rows
  reach 1.03–1.31 (s = 1, 0, −4, 0.38, −4.75; `rows_n16.log`); with REFTOL = 1e-4, REFRATIO = 0.1, REFDEPTH = 2
  they drop to 0.929, 0.872, 0.875 (s = −4.75, 0.38, −4), at about 50 s per s-box. Hence the plan: a standard
  pass, then `patch_n.py` (the n = 11 patch, generalised) on the boxes ≥ 0.95, and the final step on the merged list.
  - Robustness: an s-box whose enclosure cannot be evaluated now gets the bound ∞ and a line in the log
    (`sbox_safe`). Such a box can only make the run fail, and the other rows are kept.
  - The chain n = 12 → 13 → 14 → n = 11 cross-check restarted at 22:38 UTC (`BMV_SMIN=-80 BMV_FARF=16`, otherwise
    the settings above).
- **Part A speed-up for n = 13, 14 (`partA_n.py --cellref=16 --tail4`).**
  - The tail step (A3) needs XI with φ(XI) > 2∫|κ‴|. With cells of width 1/256, the bound for ∫|κ‴| was far too
    big on [0, 3.25), where κ comes from the clean forms: 31 974 against a midpoint sum of 952 for n = 14. The h² term
    of the Taylor form uses a cell enclosure of the fifth Taylor coefficient, which is very loose there.
  - So XI was 193.5 (n = 13) and 342 (n = 14). The grid (A2) gets slower as ξ grows (smaller steps, more
    oscillation). The first runs had reached ξ = 133 and 124 after 9.3 h and 8.7 h, and would have needed about 18 h
    and more than 40 h in all. They were stopped; every grid step up to those points had passed
    (`partA_n13_cr1_partial.log`, `partA_n14_cr1_partial.log`).
  - `--cellref=16` uses cells of width 1/4096 on [0, 3.25). Then ∫|κ‴| ≤ 645.67 (n = 13) and 959.33 (n = 14), the
    old bounds being 13 594.65 and 31 973.71, which gives XI = 11.5 and 12.
  - `--tail4` (A3′) integrates by parts once more: ξ⁴f(ξ) ≥ ψ(ξ) + 2κ‴(0) − 2∫|κ⁗|, with
    ψ(ξ) = −2κ′(0)ξ² + 2·ETA·LAM·ξ⁴/(LAM² + ξ²) increasing. This gives ∫|κ⁗| ≤ 3505.8 and 5781.6, and XI₄ = 9.5
    and 10.
  - Without the new options the program prints exactly the same lines as before (checked on n = 12).
  - Results: **Part A is VERIFIED for n = 13 and n = 14** (`partA_n13.log`, `partA_n14.log`). The grid (A2) runs to
    9.5 and 10, with 608 and 640 adaptive points; the smallest margin f − |f′|h − M₂h²/2 is 0.467 (ξ ≈ 7.38) and
    0.595 (ξ ≈ 7.83). The runs took 593 s and 690 s.

## Toward all n: the kernel inequality itself (float experiments, 2026-12-05)

The certificate needs I + T ⪰ 0 for T = ρ₁^{−1/2} F₂ ρ₁^{−1/2} (a = 0 and a = 1). These experiments measure how much
of that inequality is actually used. They are double-precision Nyström discretisations, **not proofs**.

- `lam_min_T1.py` / `lam_min_T1b.py` (`lam_min_T1.log`, `lam_min_T1b.log`): smallest eigenvalues of T (a = 1) on
  s = log w′ ∈ [−45, 25] (and [−45, 35]), steps 0.04 and 0.02.

  | n | λ_min(T) | where |
  |---|---|---|
  | 3 | −0.02436 (paper: −0.0245) | s ≈ −23, the convolution end |
  | 4 | −0.03037 | s ≈ −24 |
  | 5 | −0.02194 | s ≈ −24 |
  | 6 | −0.00964 | s ≈ −24 |
  | 7, 8 | −3·10⁻¹⁶, −5·10⁻¹⁶ (machine zero) | the decay end s ≈ 22 |
  | 10–24 (even) | 0 to five decimals | the decay end |

  The values do not change with the step or the range. For n ≤ 6 the negative part comes from κ̂ₙ < 0 somewhere
  (the convolution end); for n ≥ 7 the kernel F₂ itself appears **positive semidefinite**, so I + T ⪰ 0 has a
  margin close to 1. The per-n certificates (weighted Schur bounds 0.52–0.96 for n = 12–15) use only part of it.
- `lam_min_large.py` (`lam_min_large.log`): the same with the scale factor evaluated in logarithms (no overflow).
  It agrees for n = 8, 16, 24 (|λ_min| < 2·10⁻¹⁴). For n ≥ 28 the results change completely with the grid (−1.3·10⁻⁴
  and −1.4·10⁻² at n = 28, about −15 at n = 32, ±10⁶ at n = 40): the double-precision values of F̂₂ lose all accuracy
  there. Larger n need high-precision arithmetic.
- `polya_kappa.py` (`polya_kappa.log`): Pólya's criterion (even, convex on (0, ∞), → 0 ⇒ positive definite) does
  **not** apply to κₙ: κₙ″ < 0 near 0 (u ≲ 0.9) for every n = 3–24. For n ≥ 16 the probe also shows float noise at
  u ≈ 3.149, where β = e^{−u/3} = 0.35 switches from the boundary series to the clean form; for n = 20, 24 it is
  large (κ′ > 0 there), so the float evidence is firm for n ≤ 16 and only consistent for n = 20, 24.
- Consequence: Conjecture 16 for n ≥ 7 would follow from **F₂ ⪰ 0**, a cleaner statement with a large margin in
  the inequality actually needed. No proof for all n is known; a uniform argument needs a new idea (the obvious
  one-variable criterion fails already for the convolution part).
