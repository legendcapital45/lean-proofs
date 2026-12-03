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

## Why the edges are tight (analysis, 2026-11-28)

**The edge y = z.** Here A = diag(1, y, y) is scalar on the {2,3} block, so rotating that block (which
leaves E unchanged) can make B tridiagonal, and then no walk winds around the triangle. Writing
v = (B₂₁, B₃₁) and C = B restricted to {2,3}, every walk decomposes into loops at vertex 1 and
"excursions" into {2,3}. An excursion of inner length ℓ contributes v*·Cˡ·v, which is
- ‖C^{ℓ/2} v‖² for even ℓ;
- a square through C = MM* for odd ℓ.

So **at the edge, E is a positive combination of products of explicit squares**: manifestly SOS, but of
low rank. The triangle terms, which defeat AM–GM circuits, are exactly the cross terms 2 Re(v̄₂ C₂₃ v₃) in
v*Cv. `split_test.py` and `edge_kernel.py` confirm numerically that E sits on the boundary of the SOS cone
at the edge, with forced Gram kernel even after the edge's own facial reduction.

**Why it stays tight nearby.** Off the edge (y ≠ z) the excursion sums become Δ-weighted path sums
v*(C ⊛ ⋯ ⊛ K)v, where K is a matrix of Δ-values. Making them squares would need K to be PSD (a TP2
property), and that fails (finding 2). The failure is O((y−z)²) and must be paid for by the two-vertex
part E₂₃, which is also O((y−z)²) and manifestly SOS. So the near-edge strip needs an order-by-order
analysis, like the exact edge factoring in the (4,4) proof.

**Edge-side Bernstein vectors are free.** On a box touching S = 0, the Bernstein vectors with S-index 0
have the edge structure: Δ is constant within count classes and the {2,3}-only classes are 0. So they are
manifestly SOS by the excursion decomposition, with no SDP needed. The difficulty is concentrated in the
vectors with S-index ≥ 1.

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

## Progress 2026-11-28: boxes

- **[exact] Interior region, real B.** On the box S, V ∈ [0.1, 0.9], all 24 Bernstein vectors of the Δ-map
  receive exact SOS certificates (`boxcert.py real 1/10 9/10 1/10 9/10`, 48 s). E is linear in Δ and the
  Bernstein basis is nonnegative, so **E_{5,5}(A,B) ≥ 0 for every real PSD B whenever (S,V) ∈ [0.1,0.9]²**.
  That is 64% of eigenvalue space.
- **[exact] Box runs finished (`boxcert_runs.log`):**
  - **complex B on S, V ∈ [0.1, 0.9]: certified** (207 s). So E_{5,5}(A,B) ≥ 0 for **every** 3×3 PSD B on
    64% of eigenvalue space.
  - Real B is also certified on:
    - S ∈ [0.1, 0.9] with V ∈ [0, 0.1] and with V ∈ [0.9, 1] (that is, all of V ∈ [0, 1] for
      S ∈ [0.1, 0.9]);
    - S ∈ [0.9, 31/32] with V ∈ [0, 1];
    - most of S ∈ [1/32, 0.1], in 9 boxes, except 15 tiny boxes at the rank-one corner (S → 0, V → 1).
  - Still open for real B: the edge strips S < 1/32 and S > 31/32 (the edges themselves are proved
    exactly), and the corner. For complex B, everything outside [0.1, 0.9]² remains.
- **[exact] The edges y = z and y = x.** At y = z, the edge formula
  E = 5Δ₄β₁³|v|² + 5Δ₃(β₁²v*Cv + β₁|v|⁴) + 5Δ₂(β₁v*C²v + (v*Cv)|v|²) + 5Δ₁v*C³v
  holds identically: v = (B₂₁, B₃₁), C is the {2,3} block, Δ_k = Δ(1ᵏ, y⁵⁻ᵏ). So E is manifestly SOS
  there; this is the sign-problem-free mechanism. By symmetry the same holds at y = x.
- **Near the edges** the margin scales like S² (`edge_scaling.py`). At S = 0, E is **strictly** SOS
  (margin 0.063) over just the 18 explicit edge squares l₁₁·{l₁₁³wᵢ, l₁₁²(Mᵀw)ᵢ, l₁₁²wᵢw_j, l₁₁(Cw)ᵢ,
  l₁₁(Mᵀw)ᵢw_j, (MᵀCw)ᵢ}. This supports the blow-up plan: Gram basis {edge squares} ∪ {S × the rest},
  which should give a uniform margin across the edge strip.
  - `blowup_test.py`'s combined-basis SDP currently fails to solve. That is a formulation bug still to
    fix: the edge-only SDP itself is feasible.
- **Remaining for a full (5,5) proof:**
  1. fix and run the blow-up certificate on the strips near S = 0 and S = 1;
  2. the strips near V = 0 and V = 1, and the rank-one corner;
  3. complex B on all boxes;
  4. a Lean re-check.

## Progress 2026-11-28: the edge strip is solved

- **Blow-up confirmed** (`blowup_point.py`). Take the Gram basis {18 exact edge squares} ∪ {S × the rest of
  the face}. At V = ¼ the rescaled Gram keeps margin ≈ 0.072–0.083 for S = 1/8, 1/32, 1/128, 1/512 and
  S = 0. The margin no longer collapses at the edge.
- **[exact] Edge strip certified** (`strip2.py` + `strip_exact.py`):
  - Write S = h·s and use a polynomial Gram matrix G̃(s,V) of degree (5,3).
  - SCS solves it (CLARABEL cannot); the minimum eigenvalue over all Bernstein Gram matrices is 0.0137.
  - Rational rounding, then an exact projection split into 32 independent S^P·V^Q groups.
  - Then 96 exact LDLᵀ checks.
  - Result: **E_{5,5}(A,B) ≥ 0 for every real PSD B on S ∈ [0, 1/32], V ∈ [0, ¼]**, including the edge
    y = z and the all-equal limit.
  - The boxes V ∈ [¼,½], [½,¾] and [¾,⅞] are running (`strip_exact_more.log`).
- **The rank-one corner (S → 0, V → 1) needs a second blow-up.** At S = 1/32 the blown-up margin falls from
  0.0084 (V = ¾) to 0.0015 (⅞), 0.0002 (15/16) and ≈ 0 beyond; at S = 0 it stays ≈ 0.012
  (`blowup_corner.log`). The decay (~(1−V)³) suggests some squares must scale like S·y^{3/2}. The planned
  fix is the substitution y = Y², z = Z² (as with the corner powers Yᵉ in the (n,4) proof), which turns
  y^{3/2} into Y³.

### Update (later on 2026-11-28)

- **[exact] Both edge strips certified, away from the corners** (`strip_edge.py`, `strip_exact.py`; real B):
  - y = z side: S ∈ [0, 1/32] for V ∈ [0, ¼] and [¼, ½];
  - y = x side: S ∈ [31/32, 1] for V ∈ [0, ¼];
  - further V-boxes are running.
  - The y = x edge has its own exact edge formula (centre vertex 3) and its own explicit squares. The
    blown-up margin is uniform as S → 1 (0.036 / 0.021 / 0.0095 at V = ¼ / ½ / ¾).
- **[exact] Complex B** is now also certified on S ∈ [0.1, 0.9] × V ∈ [0, 0.1].
- **The remaining obstacle is the corner region: small y with z → 0 (V → 1)** (`corner_z0.log`). On z = 0
  the plain SOS margin decays like y⁵, and even the edge-blown-up margin decays like y³. That is the
  scale of the {2,3}-only walk classes (Δ ~ y³(y−z)²). Some squares are fed only by those classes: the
  l₁₁-free squares, which must be multiples of B₂₃. They need an extra factor y^{3/2}.
  - Plan: a corner chart with y = Y², z = Z², S̃ = Y² − Z², and a three-tier basis
    (edge squares, S̃ × the rest, S̃·Y³ × l₁₁-free squares). This is the analogue of the Yᵉ factors in the
    (n,4) corner.

## Coverage map (exact certificates), updated 2026-12-02

Coordinates: x = 1, z = 1 − V, y = 1 − V + V·S. "Certified" means an exact rational SOS certificate
(identity exact, Gram matrices PSD by exact LDLᵀ) valid for every point of the region.

| Region (S, V) | real B | complex B | method / files |
|---|---|---|---|
| edges S = 0 and S = 1, all V | **proved** | **proved** | exact edge formulas (`blowup_test.py`, `edge1.py`) |
| S ∈ [0.1, 0.9], V ∈ [0, 1] | **certified** | **certified** (the last piece S ∈ [0.1, 0.15] × V ∈ [0.95, 1] in `boxcert_complex_ext3.log`) | Bernstein-vector boxes (`boxcert.py`, `boxcert_*.jsonl`) |
| S ∈ [0.9, 31/32], V ∈ [0, 1] | **certified** | **certified** (`boxcert_complex_ext2.log`) | boxes |
| S ∈ [1/32, 0.1], V ∈ [0, 1] | **certified** except 15 tiny boxes at V ≥ 15/16 near S ≈ 0.03–0.08 (all inside the corner bands below) | **certified** except small boxes at V ≥ 31/32 (all with 0.03 ≤ y ≤ 0.115, inside the complex corner bands below; `boxcert_complex_ext2/ext4.log`) | boxes |
| S ∈ [0, 1/32], V ∈ [0, 7/8] | **certified** | **certified** (`strip_edge_c0.log`) | edge blow-up strip (`strip_exact.py`, `strip_edge_c.py 0`) |
| S ∈ [31/32, 1], V ∈ [0, 1] | **certified** | **certified** (six V-boxes, `strip_edge_c1.log`) | edge blow-up strip (`strip_edge.py`, `strip_edge_c.py 1`) |
| corner 0.01 ≤ y ≤ 0.16, all 0 ≤ z ≤ y | **certified** (`corner_box_A.log`, `corner_box_C.log`) | **certified** (`corner_c_box_A.log`, `corner_c_box_C.log`) | three-tier corner chart (`corner.py`, `corner_c.py`) |
| corner 0.0025 ≤ y ≤ 0.01 | **certified** (`corner_box_D.log`) | not run yet | corner chart |
| corner y < 0.0025 | open | open | margins decay like y |

So **E_{5,5}(A,B) ≥ 0 for every real PSD B when y ≥ 0.0025x, and for every complex PSD B when y ≥ 0.01x**
(A = diag(x,y,z), x ≥ y ≥ z ≥ 0). Every point with y > 0.16 lies in one of the (S,V) rows: the only (S,V)
gaps have y ≤ 0.157, and the corner chart covers all z ∈ [0, y] for its y-range.

### Complex B near the edges (2026-11-29)

- `complex_edges.py`: both edge formulas hold **exactly** in the 7-variable complex model. Each complex
  square root f gives the real square roots Re f and Im f.
- `complex_blowup_point.py`: the blown-up margins are uniform near both edges for complex B too:
  - y = z: 0.020 / 0.020 / 0.045 at V = ¼ for S = 1/32, 1/256, 0;
  - y = x: 0.035–0.042 at V = ¼.

  So the complex strips can be certified by the same method. The Gram size per point is 236 squares
  instead of 96.
- Running: the real corner chart (`corner.py`, y ≤ 0.16) and complex boxes on S ∈ [0.9, 31/32] and on
  S ∈ [1/32, 0.1] with V ≤ ⅞ (`boxcert_complex_ext2.log`).

### Complex B, 2026-11-29

- **[exact] Two more complex regions certified** (`boxcert_complex_ext2.log`), 24 Bernstein vectors each:
  - S ∈ [0.9, 31/32] × V ∈ [0, 1] (269 s);
  - S ∈ [1/32, 0.1] × V ∈ [0, 7/8] (266 s).
- **Why S ∈ [0.1, 0.15] × V ∈ [0.95, 1] failed for complex B** (`probe_point_c.py`). The failures were
  never an accident at one point: the plain complex SOS margin on z = 0 simply decays toward the
  rank-one corner. It is 5.5·10⁻⁸ at y = 1/10, 8.8·10⁻⁸ at 0.11, 1.7·10⁻⁷ at 1/8 and 4.0·10⁻⁷ at 0.15.
  `boxcert.py` refused boxes below a margin of 10⁻⁷, although the single point (1/10, 0) does certify
  exactly. The threshold is now a command-line option. The runs near the corner use 10⁻⁸
  (`boxcert_complex_ext3.log`, `boxcert_complex_ext4.log`).
- **The complex corner has the same three-tier structure** (`corner_point_c.py`). The basis is
  (W0c, St·W1', St·y^{3/2}·W1b), with W1b the l₁₁-free part of the complex face. Its margin at
  (y, z) = (1/8, 0) is 7.8·10⁻³, the same as for real B (8.0·10⁻³).
  - Block sizes (W0, W1', W1b): (4,9,10), (4,19,18), (6,18,20), (0,4,6), (12,28,21), (0,5,6), (3,7,9) and
    (4,10,16), about 3× the real problem.
- **Complex edge strips** (`strip_edge_c.py`) are the real strip construction run with the complex edge
  roots W0c / W0pc. They are running for edge 0 (S ∈ [0, 1/32], `strip_edge_c0.log`).

### Status at the end of 2026-11-29

- **Complex B, boxes.** Certified on all of S ∈ [1/32, 31/32] except small boxes inside the corner y ≤ 0.115.
  There, the plain SOS margins fall to about 5·10⁻⁹. Certified pieces:
  - S ∈ [1/32, 0.1] × V ∈ [7/8, 31/32];
  - S ∈ [53/640, 0.1] × V ∈ [31/32, 1];
  - S ∈ [31/640, 53/640] × V ∈ [31/32, 63/64];
  - S ∈ [0.1, 0.15] × V ∈ [0.95, 1].
- **Real corner.** The single-chart certificate on Y ∈ [0, 2/5] × t ∈ [0, 1] (`corner_full_chart.log`) gave SCS
  margin 3.7·10⁻⁹ ("inaccurate"), which is not usable. One polynomial Gram matrix over the whole chart is too
  rigid, although pointwise margins are about 0.01. `corner.py` now takes sub-boxes; diagnostics on
  Y ∈ [1/5, 2/5] and Y ∈ [0, 1/10] are running (`corner_box_A.log`, `corner_box_B.log`).
- **Complex strips** (`strip_edge_c.py`) were paused: the machine swapped heavily (Chrome uses about 5 GB).
  They are to be rerun sequentially.

### Corner bands and complex strips (2026-11-30)

- **[exact] Real corner chart, sub-boxes** (`corner.py Ya Yb ta tb`, polynomial Gram of degree (10,5)):
  - Y ∈ [1/5, 2/5], i.e. y ∈ [0.04, 0.16]: **CERTIFIED** for all real B (SCS margin 1.1·10⁻⁴; `corner_box_A.log`);
  - Y ∈ [1/10, 1/5], i.e. y ∈ [0.01, 0.04]: **CERTIFIED** for all real B (margin 2.9·10⁻⁵; `corner_box_C.log`);
  - Y ∈ [0, 1/10]: margin 2·10⁻⁷, not certified (`corner_box_B.log`);
  - Y ∈ [1/20, 1/10], i.e. y ∈ [0.0025, 0.01]: **CERTIFIED** for all real B (margin 4.8·10⁻⁶; `corner_box_D.log`);
  - Y ∈ [0, 1/40]: margin 8.4·10⁻⁸, below the 10⁻⁶ threshold, so no exact certificate was attempted
    (`corner_box_E.log`);
  - Y ∈ [1/40, 1/20], i.e. y ∈ [0.000625, 0.0025]: SCS margin 2.7·10⁻⁶ and the exact identity holds, but after
    rounding to denominator 10⁶ the Bernstein Gram matrices are **not** PSD (`corner_box_F.log`). A retry with
    SCS tolerance 10⁻⁹ and rounding denominator 10⁸ (`corner_box_F2.log`) gives margin 1.8·10⁻⁶ and the exact
    identity holds, but the Gram matrices are again not PSD.
    - So the obstacle is not the rounding. The exact projection onto the identity moves the Gram matrices by more
      than the margin, because the first-order SCS solution is only accurate to about the margin itself.
    - A high-accuracy interior-point solve might certify this band.
    - The limit y → 0 needs a different argument anyway, since the margins decay roughly like y.

  ⇒ **Real E_{5,5} ≥ 0 now holds for every A = diag(x,y,z) with y ≥ 0.0025·x.**
- **Margin trend.** Margins on these bands fall by about 4× per halving of Y (about Y²). In this chart the
  limit y → 0 needs a new idea; more shells alone will not reach it.
- **Weighted blow-up chart tried and rejected** (`corner_weighted.py`). Substituting l₂₁ = s m₂₁, l₃₁ = s m₃₁
  with s = Y⁵t makes the zero set of E depend on s, through B₂₃ = s²m₂₁m₃₁ + l₂₂l₃₂. No single facial
  reduction then fits a box, and the margins are about 0 everywhere, even at y = 0.04.
- **[exact] Complex edge strip y = z** (`strip_edge_c.py 0`): S ∈ [0, 1/32] with V in [0,¼], [¼,½], [½,¾],
  [¾,⅞] is **CERTIFIED for all complex B** (margins 6.3·10⁻³, 1.9·10⁻³, 2.4·10⁻⁴, 3.0·10⁻⁵). The y = x strip
  (`strip_edge_c.py 1`) is running. Its first box, S ∈ [31/32, 1] with V ∈ [0, ¼], is **CERTIFIED for all complex
  B** (margin 1.2·10⁻², 19 h; `strip_edge_c1.log`). The second box, V ∈ [¼, ½], is also **CERTIFIED** (margin
  4.6·10⁻³). The remaining V-boxes are running. The complex corner chart (`corner_c.py`) is queued after it.

### Complex strips and corner finished (2026-12-01, documented 2026-12-02)

- **[exact] Complex edge strip y = x complete** (`strip_edge_c.py 1`, `strip_edge_c1.log`): S ∈ [31/32, 1] is
  **CERTIFIED for all complex B** on all six V-boxes: [0,¼], [¼,½], [½,¾], [¾,⅞], [⅞,15/16], [15/16,1]
  (SCS margins 1.2·10⁻², 4.6·10⁻³, 1.3·10⁻³, 5.9·10⁻⁴, 3.9·10⁻⁴, 2.6·10⁻⁴; 1.5–2.6 h per box after the
  first).
- **[exact] Complex corner chart** (`corner_c.py Ya Yb 0 1`: the three-tier basis built from the complex edge roots
  W0c in the 7-variable model):
  - Y ∈ [1/5, 2/5], i.e. y ∈ [0.04, 0.16]: **CERTIFIED for all complex B** (SCS margin 6.2·10⁻⁵, 4.3 h;
    `corner_c_box_A.log`);
  - Y ∈ [1/10, 1/5], i.e. y ∈ [0.01, 0.04]: **CERTIFIED for all complex B** (margin 1.4·10⁻⁵, 2.9 h;
    `corner_c_box_C.log`).
  The complex margins are about half the real ones on the same bands (1.1·10⁻⁴ and 2.9·10⁻⁵).
- ⇒ **Complex E_{5,5} ≥ 0 now holds for every A = diag(x,y,z) with y ≥ 0.01·x**, for every complex 3×3 PSD B.
  Every complex gap of the (S,V) map has y ≤ 0.157 (the small boxes at S ∈ [1/32, 0.1], V ≥ 31/32, and the
  corner of the y = z strip, S ≤ 1/32 with V ≥ 7/8), so the two complex corner bands cover all of it with y ≥ 0.01.
- Not run: the complex band y ∈ [0.0025, 0.01] (`corner_c.py 1/20 1/10 0 1`). By the factor ½ its expected SCS
  margin is about 2.4·10⁻⁶, which is below the level where the real band F already failed exact rounding
  (first-order SCS accuracy). It would need a high-accuracy interior-point solve (Clarabel is installed, untried),
  or a split into thinner bands.
