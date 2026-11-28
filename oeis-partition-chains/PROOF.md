# Proof of two open OEIS conjectures on chains in the partition lattice

**Status before this proof:** both statements were recorded on OEIS as *conjectures* with no proof:

| Sequence | Conjecture | Author, date |
|---|---|---|
| [A005121](https://oeis.org/A005121) (chains from bottom to top in the partition lattice Πₙ; ultradissimilarity relations) | a(n) = R(n,n) for the triangle below | Rajesh Kumar Mohapatra, Oct 30 2026 |
| [A331957](https://oeis.org/A331957) (rooted chains in Πₙ) | a(n) = K(n,0) for the triangle below | Mikhail Kurkov, Jun 25 2025 |

Both are proved below. The proof is also **machine-checked in Lean 4**
([PartitionChains.lean](PartitionChains.lean); core Lean only, no Mathlib). `#print axioms` reports
only `propext` and `Quot.sound`: there is no `sorry`, no custom axiom and no `native_decide`.

---

## Statements

**Theorem 1 (Mohapatra's conjecture).** Let R(1,1) = 1 and, for n ≥ 2,

- R(n,k) = k · Σ_{j=k}^{n−1} R(n−1, j) for 1 ≤ k < n,
- R(n,n) = Σ_{j=1}^{n−1} R(n, j).

Then R(n,n) = A005121(n) for every n ≥ 1.

**Theorem 2 (Kurkov's conjecture).** Let K(0,0) = 1 and, for n ≥ 1,

- K(n,k) = (k+1) · Σ_{j=k}^{n−1} K(n−1, j) for 0 ≤ k < n,
- K(n,n) = Σ_{j=0}^{n−1} K(n, j).

Then K(n,0) = A331957(n) for every n ≥ 0.

## Known facts used

S(n,k) denotes the Stirling numbers of the second kind.

**(F1)** a(n) = A005121(n) is the number of chains 0̂ = π₀ < π₁ < ⋯ < π_r = 1̂ in the partition lattice Πₙ.
It satisfies a(1) = 1 and a(n) = Σ_{k=1}^{n−1} S(n,k) a(k) for n ≥ 2 (Lengyel 1984). *Proof:* sort the
chains by π₁. There are S(n,k) choices of π₁ with k < n blocks, and the interval [π₁, 1̂] is isomorphic to Π_k.

**(F2)** c(n) = A331957(n) is the number of chains in Πₙ that contain 0̂. It satisfies c(0) = 1 and
c(n) = 1 + Σ_{k=1}^{n−1} S(n,k) c(k). *Proof:* such a chain is either {0̂} alone, or it has a second element
with k blocks; the interval above that element is isomorphic to Π_k. For n ≥ 2 we also have c(n) = 2a(n),
because adjoining or removing 1̂ is a bijection between the chains that contain 1̂ and those that do not.

A brute-force enumeration of Πₙ for n ≤ 6 ([verify/brute_chains.py](verify/brute_chains.py)) confirms both
interpretations, and the recurrences reproduce the full OEIS b-files (n ≤ 100 for A005121 and n ≤ 261 for A331957).

**(F3)** Let h_m(k..t) = Σ_{k ≤ j₁ ≤ ⋯ ≤ j_m ≤ t} j₁ j₂ ⋯ j_m be the complete homogeneous symmetric polynomial
evaluated at k, k+1, …, t. Then:
- smallest part: h_{m+1}(k..t) = Σ_{j=k}^{t} j · h_m(j..t);
- consequently, for k ≤ t: h_{m+1}(k..t) = k·h_m(k..t) + h_{m+1}(k+1..t);
- for k > t: h_{m+1}(k..t) = 0.

Also h_m(1..t) = S(m+t, t), since both sides satisfy G(m,t) = t·G(m−1,t) + G(m,t−1) with the same boundary values.

## Proof of Theorem 1

**Lemma A (closed form).** For 1 ≤ k ≤ n,

  R(n+1, k) = k · Σ_{t=k}^{n} h_{n−t}(k..t) · R(t,t).

*Proof.* Induct on n. For n = 1, R(2,1) = R(1,1) = h₀(1..1)·R(1,1). For the step, split off the diagonal
term j = n+1 and apply the induction hypothesis to j ≤ n:

  R(n+2,k) = k·[ Σ_{j=k}^{n} j Σ_{t=j}^{n} h_{n−t}(j..t) R(t,t) + R(n+1,n+1) ].

Exchange the two sums of the double sum over k ≤ j ≤ t ≤ n and use the smallest-part rule (F3):

  Σ_{t=k}^{n} R(t,t) Σ_{j=k}^{t} j·h_{n−t}(j..t) = Σ_{t=k}^{n} h_{n+1−t}(k..t) R(t,t).

Finally R(n+1,n+1) = h₀(k..n+1)·R(n+1,n+1), which supplies the t = n+1 term. ∎

**Lemma B (Lengyel recurrence on the diagonal).** For n ≥ 1, R(n+1,n+1) = Σ_{t=1}^{n} S(n+1,t) R(t,t).

*Proof.* By definition and Lemma A,
R(n+1,n+1) = Σ_{k=1}^{n} R(n+1,k) = Σ_{k=1}^{n} k Σ_{t=k}^{n} h_{n−t}(k..t) R(t,t).
Exchanging the sums turns this into Σ_{t=1}^{n} h_{n+1−t}(1..t) R(t,t), and h_{n+1−t}(1..t) = S(n+1,t) by (F3). ∎

*Proof of Theorem 1.* R(1,1) = 1 = a(1). By Lemma B, the sequence R(n,n) satisfies the same recurrence (F1)
that determines a(n), so R(n,n) = a(n) by strong induction. ∎

## Proof of Theorem 2

Shifting both indices gives K(n,k) = R(n+1,k+1): the defining relations become identical after
k ↦ k+1, n ↦ n+1. So K(0,0) = 1 = c(0), and K(1,0) = K(0,0) = 1 = c(1). For n ≥ 2,

  K(n,0) = R(n+1,1) = Σ_{j=1}^{n} R(n,j) = Σ_{j=1}^{n−1} R(n,j) + R(n,n) = 2R(n,n) = 2a(n) = c(n),

using the diagonal rule, Theorem 1 and (F2). ∎

## Bonus: an explicit formula for the whole triangle

Lemma A says that h_{n−t}(k..t) equals the r-Stirling number of the second kind {n brace t}_k (Broder 1984). So

  R(n+1,k) = k · Σ_{t=k}^{n} {n brace t}_k · A005121(t)   for 1 ≤ k ≤ n,

and therefore K(n,k) = (k+1) · Σ_{t=k+1}^{n} {n brace t}_{k+1} · A005121(t) for 0 ≤ k < n. This formula was checked
numerically for all n < 40 ([verify/rstirling_check.py](verify/rstirling_check.py)).

## How to re-check

```
lean PartitionChains.lean        # Lean 4.36.0 (see lean-toolchain); compiles in about 4 s
cd verify && python3 verify_a005121.py && python3 verify_a331957.py && python3 brute_chains.py
```

What the Lean file proves, word for word:
- `mohapatra_conjecture`: every R satisfying Mohapatra's three defining equations has R n n = a n for every a
  satisfying Lengyel's recurrence.
- `kurkov_conjecture`: every K satisfying Kurkov's three defining equations has K n 0 = c n for every c satisfying
  c(0) = 1 and c(n) = 1 + Σ S(n,k)c(k).
- `mohapatraTri_*`: a concrete computable version of the triangle satisfies the hypotheses, so the theorem is not vacuous.

The link between those recurrences and the combinatorial definitions, (F1) and (F2), is the classical
two-line argument above. It is checked by brute force but not formalized in Lean.

## Provenance

This proof and the Lean formalization were found with the help of an AI assistant (Claude, Anthropic) in
November 2026. Their correctness does not depend on trusting that assistant: the Lean 4 kernel checks every step.
The only exception is the classical link (F1)/(F2) between the recurrences and the chain-counting definitions,
which is stated above with its proof and confirmed by brute force for n ≤ 6.
