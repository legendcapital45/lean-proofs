# Numerical evidence (not part of the proof)

| Script | What it does |
|---|---|
| `scan.py` | Random 2×2 to 4×4 matrices: compares Tr(AⁿBᵐ), the word average p_nm, and Tr exp(n log A + m log B). |
| `opt.py` | Adversarial optimization against both halves of the refined chain. Run it from the scratch layout: it reads `bmv/scan.py`. |
| `probe.py` | Adversarial optimization against the stronger bound E_{n,m} and against Dinh's pinching conjecture, d = 3, 4. |
| `gn_scan.py` | Checks Hägele's sufficient conditions G_n ≥ 0 and P_n ≥ 0 on a grid for n up to 20, at 60-digit precision. |
| `check_identity_m3.py` | Brute-force check of the m = 3 path identity against the literal average over all words. |
| `m4.py` | The m = 4 path identity for the (4,4) case, plus its relaxation. This case is still open. |

These scripts give evidence and sanity checks. The proof is the exact certificate in `../certificates/` together
with the lemmas in `../RESULTS.md`.
