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
