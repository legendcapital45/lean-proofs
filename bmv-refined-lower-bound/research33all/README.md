# E_{3,3}, and hence L_{3,3}, in every dimension: proof by kernel certificate (2026-11-29/30)

**Claim.** For PSD matrices A, B of any size d,

  A_{3,3}(A,B) ≥ Tr(AB)³.

Consequently Tr e^{3α+3β} ≤ A_{3,3}(e^α, e^β) for all Hermitian α, β of every size.

## Structure of the proof

1. **Schur-product certificate** (paper, Lemma 10 and Proposition 11). Write P_a(b,c) = Δ(a,b,c) − σ_c(a)σ_c(b)
   for a < b ≤ c, with σ_c(a) = (c−a)√((c+4a)/10). If every kernel P_a is positive semidefinite (PSD) on (a,∞),
   then the inequality holds in every dimension.
2. **Closed form** (`partC.py`, exact). Put x = b−a, y = c−a, w = 5a. Then P_a(a+x, a+y) = K̃(min(x,y), max(x,y)),
   where

     10 K̃(m,M) = m²(w+m+3M) + ½·M(M−m)·(√(w+M+4m) − √(w+M))².

3. **Two-level Brownian decomposition** (`partC.py`, exact).
   - K̃(0,M) = 0, and in the sense of distributions ∂ₓ∂ᵧK = ρ₀(x)δ(x−y) + F₁(min,max), with
     ρ₀ = m√((m+w)(5m+w))/5 ≥ 0.
   - F₁(0,M) = 0, and ∂ₓ∂ᵧF₁ = ρ₁(x)δ(x−y) + F₂(min,max), with
     - ρ₁ = (17m³+33m²w+21mw²+3w³)/(5(m+w)^{3/2}(5m+w)^{3/2}) > 0;
     - F₂ = 4N(m,M,w)/(5(M+w)^{3/2}(M+4m+w)^{7/2}).

   Hence, for f = Σ v_j 1_{(0,x_j)} and G(u) = ∫_u^∞ f,

     Σ_{jk} v_j v_k K(x_j,x_k) = ∫ρ₀f² + ∫ρ₁G² + ⟨G, F₂ G⟩.

   So K is PSD on all finite point sets as soon as the operator ρ₁ + F₂ ⪰ 0 on L²(0,∞).
4. **Reduction to two operators.**
   - F₂ is homogeneous of degree −1 and ρ₁ of degree 0, so every w > 0 is unitarily equivalent to w = 1.
     It is therefore enough to treat w = 0 and w = 1.
   - In log coordinates the w = 0 operator is a convolution, T₀ = κ∗·/c₀, with κ(u) = e^{−|u|/2}f(e^{−|u|}),
     f(r) = (24/5)r²(7+3r)(1+4r)^{−7/2} and c₀ = 17√5/125.
5. **(A) Fourier positivity** (`partA.py`, rigorous Arb ball arithmetic).
   - Statement: κ̂(ξ) + ε̂(ξ) ≥ 0 for all ξ, where ε(u) = ¼e^{−30|u|}.
   - Proof: a grid on [0,10] with a Lipschitz bound, plus four integrations by parts for ξ ≥ 10
     (g′(0) = 0 exactly).
   - Consequences:
     - k = (κ+ε)/c₀ is a positive-definite function, so P = D·(k∗)·D is a PSD operator for every real weight d;
     - T₀ = (k∗) − (ε∗)/c₀ ⪰ −∫ε/c₀ = −0.055 ≻ −I.
6. **(B) Schur bound for w = 1** (`partB.py`, rigorous Arb).
   - Statement: R = T₁ − D(k∗)D, with d(s)² = T₁(s,s)·c₀/κ(0), satisfies sup_s ∫|R(s,t)|dt < 1.
   - By homogeneity, the sup over s is a sup over w′ = e^{−s} ∈ [0,∞) of an integral in u = t−s.
   - Proof: box enclosures for w′ ∈ [0, 10⁸] (15 725 boxes, u-boxes of width 1/50 on [−40,40]); explicit tail
     bounds for |u| > 40; an explicit bound for w′ ≥ 10⁸.
   - Consequence: T₁ ⪰ P − ‖R‖ ⪰ −‖R‖ ≻ −I.
7. **Conclusion.** ρ₁ + F₂ ⪰ 0 for every w ≥ 0. Hence every P_a is PSD, and the certificate of step 1 applies
   in every dimension.

## Files

- `partA.py`: rigorous Fourier positivity (A). It prints `PART (A) VERIFIED`.
- `partB.py`, `partB.log`: rigorous Schur bound (B), including the lemma ρ₁ ≥ c₀ (a polynomial with positive
  coefficients). It prints `RESULT: sup_w' B(w') <= ... < 1 => PART (B) VERIFIED`.
- `partC.py`: exact SymPy identities for steps 2–4. It prints `PART (C) ALL IDENTITIES VERIFIED`.
- Numerical exploration that led here (in `../research33d4/`):
  - `iterate_mixed.py`, `f2_test.py` (F₂ alone is NOT PSD; the δ-term is essential);
  - `operator_T.py`, `verify_decomposition.py` (λ_min(T) ≈ −0.0245 for w = 0 and w = 1);
  - `residual_test.py`, `design_AB.py`.

## Trust model

- Steps 1–4 and 7 are pen-and-paper arguments plus exact symbolic identities.
- Steps 5–6 are computer-assisted, in ball arithmetic (FLINT/Arb via python-flint): every floating-point
  quantity carries a rigorous error radius.
- The Arb integrals in (A) use `acb.integral`. The integrand is analytic in a strip around [0, 60]; the branch
  cut of (1+4e^{−z})^{−7/2} is excluded by returning NaN whenever Re(1+4e^{−z}) ≤ 0.
- Not formalized in Lean.
