# Research log: the case (5,5) for 3×3 matrices

**Goal.** Prove E_{5,5}: A_{5,5}(A,B) ≥ Tr (AB)⁵ for all 3×3 positive semidefinite A, B. This implies the
refined BMV lower bound L_{5,5}. It is the smallest 3×3 case with n + m ≤ 10 that is still open, and the
pair where the *upper* bound is known to fail (Cha–Lee). This log is updated as the work goes. Results
are labelled **[exact]** (checked in exact rational arithmetic) or **[numerical]**.

## Set-up

- Take A = diag(1, y, z) with 1 ≥ y ≥ z ≥ 0. Hägele's path expansion with closed 5-walks gives
  E = P₀ + 2|T|·P₁·cos φ (`walks.py`):
  - T = B₁₂B₂₃B₃₁ and φ = arg T;
  - P₀ collects the walks that do not wind around the triangle, P₁ ≥ 0 those that wind once;
  - all coefficients are Δ = h₅/126 − (product).
- `wordavg_check.py` confirms that this formula equals the word average to about 10⁻¹³.

**Parametrizing B.** Every PSD B factors as B = LL*, with L lower triangular and real diagonal. Conjugating
by a diagonal unitary, B ↦ DBD*, leaves E unchanged and can make l₂₁ and l₃₂ real. So all complex PSD B are
covered by 7 real variables (l₁₁, l₂₁, l₂₂, Re l₃₁, Im l₃₁, l₃₂, l₃₃). Real B is the slice Im l₃₁ = 0
(6 variables).

## Findings

| # | Question | Answer | Files |
|---|---|---|---|
| 1 | Does the AM–GM circuit (SAGE) certificate that proved (4,4) and (n,4) work? | **No** [numerical]: λ* ≈ 0.90 < 1, even with the full 3×3 determinant constraint. | `../RESEARCH_NOTE.md` |
| 2 | Does a Schur-product excursion certificate work? | **No** [numerical]: the required Δ-matrices are not PSD at any tested point. | `../RESEARCH_NOTE.md` |
| 3 | Is E_{5,5}(A, LLᵀ) a sum of squares in L? | **Yes** [numerical] at 6 points. Margin 0 is forced by zeros (see 5). The control test gives −δ. | `sos55.py`, `sos55_control.py`, logs |
| 4 | Can complex B be worse than real B? | **No** at 6 points [numerical]: the worst complex B is real (cos φ = −1). | `complex_vs_real.py`, `.log` |
| 5 | Which squares can appear (facial reduction)? | Each square must vanish where E = 0, i.e. where B is diagonal; the zero set's three pieces are described in the next section. Zero set alone gives margin 0. **Adding the Newton polytope** (monomials m with 2m ∈ Newt(E)) makes the SDP **strictly feasible** [numerical]: margin 1.4·10⁻³ at A = diag(1,½,¼). | `exact_point.py`, `newton_point.py` |
| 6 | **Exact pointwise certificates.** | **[exact] At 7 eigenvalue points, E_{5,5}(A,B) ≥ 0 for every complex 3×3 PSD B.** Rational Gram matrices (8 blocks, sizes 10–59) satisfy the polynomial identity exactly, and are PSD by exact LDLᵀ. | `sos_cert.py`, `sos_cert.log` |

**Finding 6 in detail** (`python sos_cert.py complex y z`; about 10 s each):

| (y, z) | SDP margin | exact certificate |
|---|---|---|
| (1/2, 1/4) | 4.6·10⁻⁴ | **certified** (real B also certified separately, margin 1.4·10⁻³) |
| (9/10, 1/5) | 2.5·10⁻³ | **certified** |
| (1/2, 1/100) | 1.3·10⁻⁴ | **certified** |
| (3/10, 1/10) | 3.7·10⁻⁵ | **certified** |
| (99/100, 1/2), near the edge y = x | 4.3·10⁻⁵ | **certified** |
| (1/2, 99/200), near the edge y = z | 1.1·10⁻⁶ | **certified** |
| (1/10, 0), on the edge z = 0 | 5.5·10⁻⁸ | **certified** |
| (453/5000, 181/2000), near the corner y = z = 0 | ≈ 0 | not certified: coefficients span ~10¹³, beyond double precision (scaling needed) |
| (27/10000, 1/2000), near the corner | ≈ 0 | not certified, same reason |

The zero set Z of E (for distinct eigenvalues, Z = {B diagonal}) has three pieces in L-coordinates:
- L diagonal;
- the second row of L is zero;
- the first row of L is zero and rows 2 and 3 are orthogonal.

## What a full proof still needs

Pointwise certificates do not give a proof for **all** (y, z). The plan mirrors the (4,4)/(n,4) proofs.

1. **Tight edges.** As y → z or y → x, E acquires extra zeros: B commuting with A is then block-diagonal.
   The admissible squares shrink, and the margin tends to 0, as in the table. Near each edge, rescale the
   squares that disappear by the distance to the edge (a "blow-up" of the Gram matrix). The goal is a
   Gram matrix G̃(S,V) that stays strictly positive definite up to the edge.
2. **The rank-one corner** y, z → 0. A weighted rescaling of the L-variables is needed, analogous to the
   powers of Y used for (n,4).
3. **Certification on boxes.** On each box in the eigenvalue square, take
   G̃(S,V) = (exact particular solution, linear in the Δ's) + (constant kernel correction).
   Check positive semidefiniteness on the whole box through the Bernstein coefficient matrices: if they
   are all PSD, so is every convex combination. This is exact and finite once the margin is bounded below.
4. A Lean re-check of the final certificate, as for the other cases.

Pickled numerical/rational Gram data (`*.pkl`) are not committed; every script regenerates its data in
seconds.
