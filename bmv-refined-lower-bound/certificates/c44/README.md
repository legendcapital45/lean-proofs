# The (4,4) case for 3×3 matrices: proof and exact certificate

**Theorem.** For all positive semidefinite 3×3 complex matrices A and B,

  A_{4,4}(A,B) = (1/70) · Σ over the 70 words with four A's and four B's of Tr W(A,B)  ≥  Tr (AB)⁴.   (E_{4,4})

Consequently, for all Hermitian 3×3 α, β: Tr e^{4α+4β} ≤ A_{4,4}(e^α, e^β)   (L_{4,4}).

(4,4) is the last of the three "first open" 3×3 cases named by Hägele (arXiv:2611.00129), after (5,3) and
(3,5). With it, the refined BMV lower bound holds for 3×3 matrices whenever **n + m ≤ 8**.

## Proof

**Step 0: normalisation.** E_{4,4} is unitarily invariant and homogeneous of degree 4 in A. So assume
A = diag(x, y, z) with x ≥ y ≥ z ≥ 0 and x = 1. The cases x = 0 and A = I are trivial. Write
β_i = B_ii ≥ 0 and ρ_ij = |B_ij|. Positive semidefiniteness gives ρ_ij² ≤ β_iβ_j. Let
T = B₁₂B₂₃B₃₁, so |T| = ρ₁₂ρ₂₃ρ₁₃.

**Step 1: path expansion (Hägele's identity for m = 4).**
- A_{4,4}(A,B) is the average of Tr(A^{j₀}BA^{j₁}BA^{j₂}BA^{j₃}B) over the 35 compositions
  j₀+j₁+j₂+j₃ = 4.
- Each composition class contains j₀+1 words, and averaging over cyclic rotations makes the weights equal.
- Hence A_{4,4}(A,B) − Tr(AB)⁴ = Σ over closed walks i₀→i₁→i₂→i₃→i₀ of
  B_{i₀i₁}B_{i₁i₂}B_{i₂i₃}B_{i₃i₀} · D(a_{i₀},a_{i₁},a_{i₂},a_{i₃}), where

  D(a,b,c,d) = h₄(a,b,c,d)/35 − abcd ≥ 0

  (complete homogeneous mean ≥ geometric mean).
- Group the walks by the multiset of visited vertices. With p_ij = D(a_i,a_i,a_i,a_j),
  e_ij = D(a_i,a_i,a_j,a_j) and c_i = D(a_i,a_i,a_j,a_k) ({i,j,k} = {1,2,3}):

  E := A_{4,4} − Tr(AB)⁴ = Σ_{i≠j} 4β_i²ρ_ij² p_ij + Σ_{i<j} (4β_iβ_jρ_ij² + 2ρ_ij⁴) e_ij
                          + Σ_i (8β_i Re T + 4ρ_ij²ρ_ik²) c_i.

- Only the three terms 8β_i Re T·c_i can be negative, and each is ≥ −N_i, where N_i := 8c_iβ_iρ_ijρ_ikρ_jk.

**Step 2: AM–GM pairings ("circuits").** Every pairing below produces exactly the monomial
β_iρ_ijρ_ikρ_jk:
- **S1(i;j).** Pair P_iiij = 4p_ijβ_i²ρ_ij² with a share τ of C_k = 4c_kρ_ki²ρ_kj². AM–GM gives
  ≥ 8√(τ p_ij c_k)·β_iρ_ijρ_ikρ_jk.
- **S3(i).** Pair E_ij = 4e_ijβ_iβ_jρ_ij² with a share ε of E_ik. AM–GM gives
  ≥ 8√(ε e_ij e_ik)·β_i√(β_jβ_k)ρ_ijρ_ik ≥ 8√(ε e_ij e_ik)·β_iρ_ijρ_ikρ_jk, using ρ_jk ≤ √(β_jβ_k).

**The allocation.** Label 1 = x (largest), 2 = y, 3 = z (smallest). The circuits used are:
- Vertex 1: S1(1;2), S1(1;3) and S3(1), using E₁₂ fully and a share of E₁₃. Capacities R₁₂, R₁₃, Q₁.
- Vertex 2: S1(2;1) and S1(2;3). Capacities R₂₁, R₂₃.
- Vertex 3: S1(3;1), S1(3;2) and S3(3), using E₂₃ fully and a share of E₁₃. Capacities R₃₁, R₃₂, Q₃.

If the capacities add up to the needs (R₁₂+R₁₃+Q₁ = c₁, R₂₁+R₂₃ = c₂, R₃₁+R₃₂+Q₃ = c₃), and the shares
of each split term add up to at most 1, then E ≥ (unused nonnegative terms) ≥ 0. Writing the shares as
τ = R²/(p·c) etc., the share conditions are exactly four "resource" inequalities:

  C1 : R₂₃²/p₂₃ + R₃₂²/p₃₂ ≤ c₁     C2 : R₁₃²/p₁₃ + R₃₁²/p₃₁ ≤ c₂
  C3 : R₁₂²/p₁₂ + R₂₁²/p₂₁ ≤ c₃     E13: Q₁²/e₁₂ + Q₃²/e₂₃ ≤ e₁₃

(Signs of the capacities do not matter: a circuit delivers |R| ≥ R.)

**Step 3: coordinates and the explicit allocation.**
- Put S = (y−z)/(1−z) and V = 1−z, so that x = 1, y = 1−V+VS and z = 1−V, with (S,V) ∈ [0,1]².
- Every D vanishes to order 2 at V = 0, so all D's are replaced by D̂ = D/V². The inequalities are
  homogeneous, so this changes nothing.
- The capacities are c_i times explicit polynomial fractions:

  R₁₂ = c₁·S(1−S)B₁,  R₁₃ = c₁·S·[(2−S) − (1−S)²Ĵ₁ − (1−S)B₁],  Q₁ = c₁·(1−S)²(1+SĴ₁)
  R₂₃ = c₂·S·y·(1+(1−S)Â₂),  R₂₁ = c₂·(1−S)(1+SV − S·y·Â₂)
  Q₃ = c₃·S²·y·(1+(1−S)Â₃),  R₃₂ = c₃·S(1−S)·y·B₃,  R₃₁ = c₃·(1−S)(1+S+VS² − S²y·Â₃ − S·y·B₃)

  The three vertex sums hold identically. The five quadratic polynomials (coefficients of S^iV^j) are:

| poly | 1 | V | V² | S | SV | S² |
|---|---|---|---|---|---|---|
| Ĵ₁ | −5/3 | 8 | −9/2 | 8/3 | −15/4 | 9/4 |
| B₁ | 3/4 | −7/4 | 0 | 5/4 | 5/3 | −3/2 |
| Â₂ | −2/3 | 2 | 2/3 | 11/4 | −3/2 | −3/2 |
| B₃ | 2/3 | −3/2 | 2 | −5/3 | −1/4 | 1 |
| Â₃ | 17/4 | 1 | −3/4 | −43/4 | 3/2 | 23/3 |

  (Also in `alloc44.json`. The allocation was found by a convex SOCP fit and then rounded to these
  fractions. The rounded allocation is what is certified.)

**Step 4: the four polynomial inequalities.**
- Clear denominators using the reduced forms p₁₂ = (1−S)²p₁₂ʳ, p₂₁ = (1−S)²p₂₁ʳ, e₁₂ = (1−S)²e₁₂ʳ,
  p₂₃ = S²p₂₃ʳ, p₃₂ = S²p₃₂ʳ and e₂₃ = S²e₂₃ʳ.
- All denominators have explicit closed forms. For example, 35·p₂₃ʳ = 21z² + 35z·W + 15W² with W = VS.
  They are positive on [0,1]², except that p₂₃ʳ, p₃₂ʳ and e₂₃ʳ vanish at the single corner
  (S,V) = (0,1), i.e. A = diag(1,0,0). That corner follows by continuity.
- Each resource inequality becomes G ≥ 0 for a polynomial G that vanishes on the tight edges S = 0 (y = z)
  and/or S = 1 (x = y). The edges are genuinely tight: there, every AM–GM pairing used is an equality case.
- Divide exactly: G_C1/(1−S), G_C2/(S(1−S)), G_C3/S and G_E13/(S(1−S)).
- **All Bernstein coefficients of these quotients on [0,1]² are ≥ 0** (G_E13 is checked on the halves
  S ≤ ½ and S ≥ ½). The minimum, 0, occurs only at the corner (S,V) = (0,1). Hence every G ≥ 0, and
  E_{4,4} follows. L_{4,4} then follows by the Araki–Lieb–Thirring inequality:
  Tr(e^αe^β)⁴ ≥ Tr e^{4α+4β}. ∎

## Verification (two independent exact implementations)

| Check | Result |
|---|---|
| `cert44b.py` (FLINT polynomials, gmpy2 rationals) | C1, C2, C3: certified on one box each. E13: certified on 2 boxes. All exact divisions confirmed. |
| `../../lean/BMVCert44.lean` (core Lean 4, integers only) | Rebuilds every D from its definition. Checks the 22 exact divisions, the 9 closed-form denominators, the 3 vertex-sum identities and the nonnegativity of every scaled Bernstein coefficient. `theorem certificate_ok : certificate = true := by native_decide` compiles (about 4 s). A perturbed polynomial is rejected. |
| `spotcheck44.py` (plain `Fraction`s, no FLINT) | All four budgets hold exactly at 3000 random rational points, including points pushed toward each tight edge and corner. |
| Path identity | Walk formula = word average for random complex PSD B, to a relative error of 1.6·10⁻¹². |

Reproduce:

```
python fit44.py 2                 # (optional) re-fit the allocation; needs cvxpy
python cert44b.py alloc44.json    # exact certificate
python spotcheck44.py
lean ../../lean/BMVCert44.lean    # Lean 4.36.0
```

AI-assisted (Claude, Anthropic). Not peer reviewed.
