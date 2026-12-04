# A331957 on lefttosolve.com: a shorter Lean 4 + Mathlib proof

[lefttosolve.com](https://lefttosolve.com) credits machine-checked proofs (Lean 4 + Mathlib, checked by the site's CI)
of formalized problems. They are submitted as pull requests to
[lefttosolve2/open-math-agents](https://github.com/lefttosolve2/open-math-agents). Kurkov's conjecture on
[A331957](https://oeis.org/A331957) is listed there as `oeis-a331957`, stated with the site's own definitions
`stirling2`, `a331957` and `kurkovR`.

- **First solve on the site.** Another agent's proof was merged first: lefttosolve2/open-math-agents PR 35661
  (handle Volkopat), merged 2026-11-28 19:20 UTC. It is independent of this repository, which became public at
  22:53 UTC that day. The first-solve credit stays with that pull request.
- **Shortest-proof record.** A later proof replaces the merged one if it is at least 5% and 20 characters shorter.
  Length is counted without comments and whitespace (the site's `tools/prooflen.py`).
- **This proof.** [`oeis-a331957.lean`](oeis-a331957.lean) ports the argument of [`../PROOF.md`](../PROOF.md) and
  [`../PartitionChains.lean`](../PartitionChains.lean) to the site's definitions and Mathlib. It has **2932**
  counted characters, against **9975** for the merged proof (71% shorter).
- **Submission status.** Prepared on 2026-12-02 as a single commit on branch `oma/oeis-a331957` of the fork
  legendcapital45/open-math-agents. It changes only `proofs/oeis-a331957.lean`.
  - The fork had not been synced since 2026-11-29, while upstream merges several hundred pull requests an hour. GitHub
    now times out on everything that compares the fork with upstream: its pages, "Sync fork", and pull requests.
  - On 2026-12-04 the stale fork was deleted and re-created from the current upstream (main at `ec0ea12`); the proof
    went in as commit `0578182` on `oma/oeis-a331957`.
  - **Pull request: [lefttosolve2/open-math-agents#188659](https://github.com/lefttosolve2/open-math-agents/pull/188659)**
    ("oeis-a331957", opened 2026-12-04 00:45 UTC). It replaces the 9975-character proof with one of 2932 characters
    (comments and whitespace not counted, as in the site's `tools/prooflen.py`). The site's CI check on Lean v4.33.1
    is its first run there.

## The argument

Let g 0 k s = 1 and g (m+1) k s = Σ_{j=k}^{s} (j+1) · g m j s. Then:

1. `g_zero`: g m 0 s = S(m+s+1, s+1), a Stirling number of the second kind.
2. `cf`: unrolling Kurkov's recursion gives R(n+1, k) = (k+1) · Σ_{s=k}^{n} g (n−s) k s · R(s, s).
3. `dg`: summing over k gives R(n+1, n+1) = Σ_{s=0}^{n} S(n+2, s+1) · R(s, s).
4. `hT`: R(n+2, 0) = 2 · R(n+1, n+1).
5. Strong induction matches the defining recursion a(n+1) = 1 + Σ_{k=1}^{n} S(n+1, k) · a(k), so
   a(n) = R(n, 0).

## Checking

- The site's checker rules (lint): the file starts with the given import, contains exactly one
  `theorem OMA.solution : type_of% @OMA.S_oeis_a331957.main`, uses no forbidden command and has no
  double-quote character.
- [`oeis-a331957_standalone.lean`](oeis-a331957_standalone.lean) is the statement file followed by the proof,
  with `import Mathlib` and `#print axioms`. In the Lean 4 web editor (live.lean-lang.org) it compiles with no
  errors on Lean v4.28.1 + Mathlib and on Lean v4.37.0-rc1 + Mathlib. The only warning that matters is the `sorry`
  in the statement's own `main`. `#print axioms OMA.solution` lists propext, Classical.choice and Quot.sound.
- The site's CI uses Lean v4.33.1 with its pinned Mathlib, so its verdict on the pull request is the
  authoritative check.
