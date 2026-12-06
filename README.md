# Lean proofs: the refined BMV lower bound for 3×3 matrices, and two OEIS conjectures

This repository contains machine-checked Lean 4 proofs for two pieces of work.

1. **New cases of the refined Bessis–Moussa–Villani (BMV) lower bound** (Open Quantum Problem #40) for 3×3
   matrices: every pair (n,m) with n + m ≤ 10 except (5,5). This includes the three cases (4,4), (5,3) and
   (3,5) that D. Hägele named as the first open ones (arXiv:2611.00129, Oct 2026).
   → [`bmv-refined-lower-bound/`](bmv-refined-lower-bound/)
2. **Two OEIS conjectures on chains in the partition lattice**: Mohapatra's conjecture on
   [A005121](https://oeis.org/A005121) and Kurkov's conjecture on [A331957](https://oeis.org/A331957).
   → [`oeis-partition-chains/`](oeis-partition-chains/)

All Lean files use core Lean 4.36.0 only (no Mathlib). Run `./verify_all.sh` to re-check everything.

## 1. The refined BMV lower bound

For positive semidefinite d×d matrices A, B, let A_{n,m}(A,B) be the average of Tr W over all words W with
n letters A and m letters B. The conjectured lower bound is

  L_{n,m}:  A_{n,m}(e^α, e^β) ≥ Tr e^{nα+mβ}   for all Hermitian α, β.

It contains Stahl's BMV theorem, and its general form is open. Hägele proved it for min(n,m) ≤ 2, for d ≤ 2,
and for d = 3 with n + m ≤ 7. Each case here goes through his stronger inequality

  E_{n,m}:  A_{n,m}(A,B) ≥ Tr (A^{n/m} B)^m,

which implies L_{n,m} by the Araki–Lieb–Thirring inequality.

**Proved here for 3×3 matrices:**

| Cases | Method | Lean file(s) |
|---|---|---|
| (n,3) and (3,n), n ≤ 21 | Hägele's reduction plus exact Bernstein certificates | `lean/BMVCert.lean` (n = 3..8), `lean/BMVCert9to15.lean` (n = 9..15); Python only for n = 16..21 |
| (4,4) | AM–GM "circuit" allocation plus Bernstein certificates | `lean/BMVCert44.lean` |
| (n,4) and (4,n), n = 5..8 | Same circuits, with corner-aware allocation | `lean/BMVCert4n_5.lean` … `BMVCert4n_8.lean` |

Together with Hägele's results, L_{n,m} holds for 3×3 matrices for every n + m ≤ 10 except (5,5).
- **Statements, proofs and status:** [`RESULTS.md`](bmv-refined-lower-bound/RESULTS.md).
- **The (4,4) and (n,4) arguments:** [`certificates/c44/README.md`](bmv-refined-lower-bound/certificates/c44/README.md)
  and [`certificates/c4n/README.md`](bmv-refined-lower-bound/certificates/c4n/README.md).
- **Results for every matrix size** (Trotter limit, small norm, exponential scale, sign-problem-free pairs)
  and the open problems: [`ASYMPTOTICS.md`](bmv-refined-lower-bound/ASYMPTOTICS.md) and
  [`RESEARCH_NOTE.md`](bmv-refined-lower-bound/RESEARCH_NOTE.md).

**What Lean checks, exactly.**
- Each BMV Lean file rebuilds the certificate polynomials from the definition of Hägele's coefficient
  function, in exact integer arithmetic, and checks:
  - every exact division;
  - the identities that make the AM–GM allocation add up;
  - that every Bernstein coefficient has the required sign.
- These checks use `native_decide`, which trusts Lean's compiler as well as its kernel.
- The reduction from matrices to these polynomial inequalities (path expansion, AM–GM pairing, ALT) is a
  short pen-and-paper argument written out in the READMEs. It is not formalized, because that would need
  Mathlib.
- Every certificate is also checked by an independent Python implementation (FLINT/gmpy2), and by exact
  rational spot checks.

### Paper

[`paper/refined_bmv_3x3.pdf`](paper/refined_bmv_3x3.pdf) is a write-up of all results. The LaTeX source is
[`paper/refined_bmv_3x3.tex`](paper/refined_bmv_3x3.tex); build it with `tectonic`. It covers:
- the theorems above;
- partial results for (5,5) (sum-of-squares certificates);
- the results for every matrix size;
- a new section on dimension d ≥ 4.

It has not been peer reviewed.

### Work in progress (not yet theorems)

- **(5,5), 3×3** ([`research55/`](bmv-refined-lower-bound/research55/)). Exact SOS certificates cover:
  - real B: every eigenvalue configuration with y ≥ 0.0025x (A = diag(x,y,z), x ≥ y ≥ z);
  - complex B: every eigenvalue configuration with y ≥ 0.01x (complex edge strips and corner bands finished
    2026-12-01);
  - the edges y = z and y = x, exactly, for all complex B.

  Open: the rank-one corner, y < 0.0025x for real B and y < 0.01x for complex B.
- **NEW THEOREM: L_{n,3} and L_{3,n} in EVERY dimension for 4 ≤ n ≤ 16** (Theorem 17 in the paper)
  ([`research_n3/`](bmv-refined-lower-bound/research_n3/), computer-assisted; RESULTS.md §2e).
  - The kernel of Conjecture 16 is positive semidefinite for 4 ≤ n ≤ 16.
  - The proof uses an exact boundary power series, a rank-one PSD term in the comparison operator (two for
    n = 10, three for n ≥ 11; and, for n ≥ 8, an optimized multiplier), and a weighted Schur test with bounds
    0.517, 0.460, 0.633, 0.884, 0.618, 0.728, 0.942, 0.851, 0.508, 0.656, 0.817, 0.958, 0.949 < 1.
  - n = 11 (2026-12-03) also uses second-order Taylor enclosures and a third boundary series, with a certified
    radius 3/4, on 70 s-boxes near s = −6, where first-order enclosures reached 1.42.
  - n = 12 (2026-12-04) uses the second-order enclosures on every box (Part B 0.5082, 2.5 h on seven cores).
  - n = 13 and 14 (2026-12-04) use the same method (Part B 0.6560 and 0.8171, 1.3 h and 1.6 h on seven cores).
  - n = 15 (2026-12-05) uses an overflow-free form of the scale factor and |u|, log w′ ≤ 70 (Part B 0.9575).
  - n = 16 (2026-12-06) needs two passes: the standard grid, then stronger refinement on the 1266 boxes with
    bound ≥ 0.95 (Part B 0.9490). A second-order cross-check re-proves n = 11 with 0.458.
- **NEW THEOREM: L_{3,3} in EVERY dimension** (Theorem 15 in the paper; an independent proof: Ma and Zhang posted
  the same case two days earlier by a different method, doi:10.5281/zenodo.24578015;
  [`research33all/`](bmv-refined-lower-bound/research33all/), computer-assisted in Arb ball arithmetic).
  - For PSD matrices of any size, A_{3,3}(A,B) ≥ Tr(AB)³, hence Tr e^{3α+3β} ≤ A_{3,3}(e^α,e^β).
  - The proof shows that an explicit Schur-product kernel is positive semidefinite on all point sets. Two
    integrations reduce this to the operator inequality ρ₁ + F₂ ⪰ 0 on L²(0,∞).
  - That inequality is checked rigorously: Fourier positivity (`partA.py`) and a Schur bound ≤ 0.5407 < 1
    (`partB.py`).
  - Elementary second proof for d ≤ 4 (Theorem 14): exact Bernstein certificates, re-checked in Lean
    (`lean/BMVCert33d4.lean`).
- **Dimension d ≥ 4** ([`research33d4/`](bmv-refined-lower-bound/research33d4/)).
  - E_{3,3} is equivalent to Tr A³B³ − Tr(AB)³ ≥ ½·Tr([A,B]*A[A,B]B), in every dimension.
  - The word-by-word strengthening Re Tr A²B²AB ≥ Tr(AB)³ is **false**; an explicit 3×3 family is given.
  - An explicit Schur-product certificate would prove **E_{n,3} for all n in every dimension**. It needs
    one explicit kernel, P_a(b,c) = Δ(a,b,c) − σ_c(a)σ_c(b), to be positive semidefinite. This is verified
    numerically in many ways but **not yet proved** (Conjecture 16 in the paper; proved for n = 3).

## 2. Two OEIS conjectures

`oeis-partition-chains/PartitionChains.lean` proves that the diagonal (respectively first column) of a
simple triangle recurrence equals the number of chains in the partition lattice. These are
`mohapatra_conjecture` (A005121) and `kurkov_conjecture` (A331957). The proof is fully kernel-checked:
`#print axioms` lists only `propext` and `Quot.sound`. There is no `sorry` and no `native_decide`.
The human-readable proof is in [`PROOF.md`](oeis-partition-chains/PROOF.md).

## Checking

Install Lean 4.36.0 (for example with [elan](https://github.com/leanprover/elan):
`elan toolchain install leanprover/lean4:v4.36.0`). Then run:

```
./verify_all.sh                      # all files; about 9 minutes in total, most of it for n = 9..15
lean oeis-partition-chains/PartitionChains.lean
cd bmv-refined-lower-bound/lean && lean BMVCert44.lean
```

| File | What `certificate_ok` / the theorems state | Time |
|---|---|---|
| `oeis-partition-chains/PartitionChains.lean` | `mohapatra_conjecture`, `kurkov_conjecture` (kernel-checked) | 3 s |
| `bmv-refined-lower-bound/lean/BMVCert.lean` | `certify n = true`, n = 3..8 (E_{n,3}) | 27 s |
| `bmv-refined-lower-bound/lean/BMVCert9to15.lean` | `certify n = true`, n = 9..15 | 221 s |
| `bmv-refined-lower-bound/lean/BMVCert44.lean` | `certificate_ok` (E_{4,4}) | 2 s |
| `bmv-refined-lower-bound/lean/BMVCert4n_5.lean` … `_8.lean` | `certificate_ok` (E_{5,4} … E_{8,4}) | 54 s, 32 s, 172 s, 4 s |

The Python certifiers and numerical checks are under `bmv-refined-lower-bound/certificates/` and
`bmv-refined-lower-bound/numerics/`. They need `python-flint`, `gmpy2`, `numpy`, `mpmath`, and `cvxpy`
for re-fitting allocations.

## Status and provenance

This work was done with an AI assistant (Claude, Anthropic). It has **not been peer reviewed**. It builds
on Hägele's 2026 reduction, which its arXiv comments describe as found with AI assistance. The certificates
are exact and each is checked twice, but the pen-and-paper reductions deserve independent human review
before anyone cites them. The general refined BMV lower bound remains open, and so does the case (5,5) for
3×3 matrices: there the numerically optimal circuit certificate reaches only about 0.90 (it needs ≥ 1),
while direct minimization indicates that the inequality itself is true. A sum-of-squares test looks more
promising (real matrices, six eigenvalue points; see
[`bmv-refined-lower-bound/research55/`](bmv-refined-lower-bound/research55/) and `RESEARCH_NOTE.md`).

## License

MIT; see [LICENSE](LICENSE).
