# Submitting the A005121 / A331957 proofs to OEIS

## Read this first: OEIS rules on AI (approved Aug 29 2026)

Source: [Use of AI for OEIS Submissions](https://oeis.org/wiki/Use_of_AI_for_OEIS_Submissions)

- Every contribution needs a **human author**, and that author is **responsible for the correctness** of any
  content an LLM produced.
- **Forbidden:**
  - using AI to generate the full text of comments;
  - listing an AI as author or co-author;
  - pasting AI-written replies into the editors' "pink boxes";
  - submitting AI-written programs you don't understand.
- The standard is that you can **explain the result at expert level**. Non-compliant submissions can be
  rejected, and repeat violations can get an account blocked.

So this guide gives you the **structure and the facts**. It deliberately does **not** give you paste-ready
sentences: the wording in the entries and in any replies to editors has to be yours.

## Step 0: make sure you can defend it

Editors may ask any of these. Answers are in [PROOF.md](PROOF.md).

1. Why does A005121 satisfy a(n) = Sum_{k=1..n-1} Stirling2(n,k)*a(k)? (fact F1: classify chains by their
   second element)
2. What is h_m(k..t), and why is h_m(1..t) = Stirling2(m+t, t)? (F3)
3. In Lemma A, which double sum gets exchanged, and why is the index range k <= j <= t <= n?
4. Why does Kurkov's triangle satisfy K(n,k) = R(n+1, k+1)?
5. Why is A331957(n) = 2*A005121(n) for n >= 2?
6. What does the Lean file prove, and what does it leave out? It doesn't formalize the link from the
   recurrences to the chain-counting definitions (F1/F2); that link is the classical argument plus brute force.

## Step 1: put the proof somewhere linkable

Pick one or more:

- **Upload it as an OEIS a-file** while you edit. A005121 already has `a005121.pdf` and `a005121_1.pdf`, so the
  next free name is `a005121_2.pdf`. A331957 has no a-files yet. You can link the same file from both entries.
- **Public GitHub repository** containing `PROOF.md`, `PartitionChains.lean`, `lean-toolchain` and `verify/`.
  This is the natural home for the Lean file.
- **A short arXiv note**, the most citable option. arXiv requires an endorsement.

The proof document should say how the proof was obtained. The OEIS doesn't credit tools inside entries, so the
linked document is the honest place for that. A provenance note is already at the bottom of `PROOF.md`.

## Step 2: the A005121 edit

| Field | What to do |
|---|---|
| FORMULA | Leave Mohapatra's "Conjecture: ..." line unchanged. Directly under it, add **one line in your own words** saying the conjecture is true and where the proof is, ending with your signature. |
| LINKS | Add an entry for the proof document, in alphabetical order by author surname: `Your Name, <a href="...">your title</a>, 2026.` |
| FORMULA (optional) | The explicit formula for the whole triangle (the "Bonus" section of PROOF.md). Include it only if you have checked it yourself. |
| Reason for edit | The edit form asks why; answer briefly in your own words. |

## Step 3: the A331957 edit

| Field | What to do |
|---|---|
| FORMULA | Leave Kurkov's "(Start) ... (End)" block unchanged. After "(End)", add one line of your own stating it's proved, ideally saying it follows from the A005121 result by the index shift K(n,k) = R(n+1,k+1), and pointing to the proof. Sign it. |
| LINKS | The same proof link as in A005121. |

## Formatting rules that commonly get edits bounced

- **Signature:** ` - _First Last_, Nov 26 2026`. Use the date you actually submit: underscores around the name,
  a three-letter month, and no comma between day and year.
- **Plain-ASCII math in OEIS style:** `Sum_{j=k..n-1}`, `Stirling2(n,k)`, `a(n)`, `<=`. Don't use Unicode symbols
  like Σ or ≤.
- **Leave other people's lines alone:** don't reword or delete them. Editors decide whether to change the
  "Conjecture:" label.
- **One edit per sequence.** Both go through editor review, and any follow-up answers must be your own words.

## Key facts, for your reference (not for pasting)

- Mohapatra's conjecture is in A005121's FORMULA section, dated Oct 30 2026. Kurkov's is in A331957's FORMULA
  section, dated Jun 25 2025.
- Both conjectures are proved in `PartitionChains.lean` (theorems `mohapatra_conjecture` and
  `kurkov_conjecture`) with Lean 4.36.0, core library only. `#print axioms` lists only `propext` and `Quot.sound`.
- The recurrences match the OEIS b-files: A005121 for n = 1..100, A331957 for n = 0..261.
- Brute-force enumeration of the partition lattice agrees for n <= 6.
