# Refined BMV lower bound: new 3×3 cases (Open Quantum Problem #40)

This repository proves the lower bound of the refined Bessis–Moussa–Villani conjecture for 3×3 matrices in
these cases:
- (n,3) and (3,n) for every **1 ≤ n ≤ 36**;
- (n,4) and (4,n) for every **n ≤ 8**.

D. Hägele named (4,4), (5,3) and (3,5) as the first open cases on Oct 29 2026 (arXiv:2611.00129); all three
are now settled. For 3×3 matrices the bound holds **for every n + m ≤ 10 except (5,5)**. Before this work,
the only 3×3 cases with min(n,m) ≥ 3 that were known had n + m ≤ 7.

- **[RESULTS.md](RESULTS.md):** the statement, the proof chain, the verification table, and what remains open.
- **[ASYMPTOTICS.md](ASYMPTOTICS.md):** rigorous results in every dimension.
  - Theorem 1: near the Trotter limit the bound holds, with an exact AM–LM first-order correction that is
    nonnegative, and strictly positive for non-commuting pairs.
  - Theorem 2: the bound holds at the generating-function (exponential) scale.
  - A reduction of the full conjecture to a refinement-monotonicity inequality, and one candidate route
    ruled out.
- **[certificates/](certificates/):** the exact Python certifier and its full logs.
- **[certificates/c44/](certificates/c44/README.md):** the (4,4) case: proof, allocation data, exact certifier.
- **[certificates/c4n/](certificates/c4n/README.md):** the (n,4) family for n = 5..8.
- **[lean/](lean/):** independent Lean 4 re-implementations of the certificates. They prove
  `certify n = true` for n = 3..15 and `certificate_ok` for (4,4), with `native_decide`.
- **[numerics/](numerics/):** numerical evidence and sanity checks. These are not part of the proof.

Reproduce:

```
pip install python-flint gmpy2
python certificates/cert_integer.py 22 36  # exact integer certificates for the two endpoints
python certificates/cert.py 5      # prints CERTIFIED for (n,m) = (5,3)
lean lean/BMVCert.lean             # Lean 4.36.0; checks n = 3..8
cd certificates/c44 && python cert44b.py alloc44.json   # the (4,4) case
lean lean/BMVCert44.lean           # the (4,4) case in Lean
```

This is partial progress, not a full solution of Open Quantum Problem #40. It is AI-assisted work (Claude and Codex) and has not been peer reviewed. See RESULTS.md §5–6.
