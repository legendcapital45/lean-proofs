# Routes to the full lower bound L_{n,m} (all n, m, every dimension)

The paper's Proposition "Reductions" lists two statements that would each imply the full conjecture:

- (i) refinement monotonicity: A_{n,m}(A,B) ≥ A_{2n,2m}(A^{1/2},B^{1/2});
- (ii) radial monotonicity: for commuting X₀, Y₀ and Hermitian Z, s ↦ A_{n,m}(e^{X₀+msZ}, e^{Y₀−nsZ}) is nondecreasing.

Both had survived random adversarial searches. **Both are false** (2026-12-06):

- `refinement_check.py` (exact rational arithmetic, `refinement_check.log`). The family of Cha and Lee (arXiv:2603.19927):
  A = P + εU, B = εV + Q with rank-one projections P = e₁, U = (0,−1,1)/√2, V = (1,−1,0)/√2, Q = e₃ (overlaps form
  the path p–v–u–q). Then A^{1/2} = P + √ε U and B^{1/2} = √ε V + Q exactly. Every word trace is a sum of positive terms
  whose order in ε is a bridge cost (the total length of the runs through U or V); half letters halve the cost of each
  run, so for (5,5) the leading orders are ε⁴ for A_{5,5}(A,B) and ε² for A_{10,10}(A^{1/2},B^{1/2}).
  At ε = 10⁻⁴: A_{3,3}(A,B) = 6.250206·10⁻¹³ < 8.955214·10⁻¹² = A_{6,6}(A^{1/2},B^{1/2}). It also fails for (4,3),
  (4,4) and (5,5); it holds in these tests for (1,1), (2,2), (3,2). The matrices are singular, but the gap is strict,
  so adding δI with small δ keeps the violation.
- `radial_check.py`, `radial_verify.py` (60- and 120-digit arithmetic, `radial_check.log`, `radial_verify.log`).
  α = log(A + δI), β = log(B + δI) on the same family; X₀, Y₀ = pinchings of α, β in the eigenbasis of H = nα + mβ;
  Z = (α − X₀)/m, so the map runs from Tr e^H (s = 0) to A_{n,m}(e^α, e^β) (s = 1). For (2,2), x = 0.01 (ε = 0.02),
  δ = 10⁻⁸ the map equals 7.3166·10⁻⁴ at s = 0.9 and 3.3470·10⁻⁴ at s = 1 (checks: [X₀,Y₀] = 6·10⁻¹²⁰, f(0) = Tr e^H,
  f(1) = A_{2,2}(e^α, e^β) to 15 digits). Not monotone for (3,2), (3,3), (4,4), (5,5) either, although L_{n,m} and
  E_{n,m} hold at s = 1 in every case tested.

So neither reduction can prove the conjecture: on these near-singular families the word average has much more room
than the bound needs (bridges make it large), and the intermediate points of both families have even more.
