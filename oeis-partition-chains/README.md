# Proofs of two OEIS conjectures on chains in the partition lattice

This repository settles two conjectures recorded on the OEIS:

- **Mohapatra's conjecture** on [A005121](https://oeis.org/A005121), posted Oct 30 2026.
- **Kurkov's conjecture** on [A331957](https://oeis.org/A331957), posted Jun 25 2025.

In both, the diagonal or first column of a simple triangle recurrence reproduces the number of chains in
the lattice of set partitions.

| File | Contents |
|---|---|
| [PROOF.md](PROOF.md) | Human-readable proof, plus an explicit formula for the whole triangle in terms of r-Stirling numbers. |
| [PartitionChains.lean](PartitionChains.lean) | Machine-checked proof in Lean 4 (core library only, no Mathlib). |
| [lean-toolchain](lean-toolchain) | Pins Lean 4.36.0. |
| [verify/](verify/) | Independent numerical checks against the OEIS b-files, plus a brute-force enumeration of the partition lattice. |
| [OEIS_SUBMISSION_GUIDE.md](OEIS_SUBMISSION_GUIDE.md) | Notes on submitting the result to OEIS under its AI policy. |
| [lefttosolve/](lefttosolve/) | Lean 4 + Mathlib port of the A331957 proof to the definitions used by lefttosolve.com, submitted there as a shorter proof (2932 counted characters against 9975). |

## Check it yourself

```
lean PartitionChains.lean      # needs Lean 4.36.0; finishes in about 4 seconds
cd verify && python3 verify_a005121.py && python3 verify_a331957.py && python3 brute_chains.py
```

`#print axioms` for `mohapatra_conjecture` and `kurkov_conjecture` lists only `propext` and `Quot.sound`.
There is no `sorry`, no custom axiom and no `native_decide`.

## Provenance

The proof and its formalization were found with the help of an AI assistant (Claude, Anthropic).
Correctness does not depend on trusting that assistant: the Lean kernel checks every step. The one
exception is the classical link between the recurrences and the chain-counting definitions. That link is
proved in PROOF.md and confirmed by brute force.
