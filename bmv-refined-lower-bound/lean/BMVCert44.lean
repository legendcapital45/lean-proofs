/-!
# Exact certificate for the refined BMV lower bound `E_{4,4}` (hence `L_{4,4}`), 3×3 matrices

An independent re-implementation, in core Lean 4 with integer arithmetic only, of the polynomial
certificate in `certificates/c44/`. The mathematical reduction is in `certificates/c44/README.md`:

* Take `A = diag(x,y,z)` with `x ≥ y ≥ z ≥ 0`. Hägele's path expansion turns
  `A_{4,4}(A,B) - Tr(AB)^4` into a sum over closed 4-walks with coefficients
  `D(a,b,c,d) = h₄(a,b,c,d)/35 - abcd`.
* AM–GM, applied to each negative triangle term, leaves four "resource" inequalities
  `C1, C2, C3, E13`. They involve the two coordinates `S, V ∈ [0,1]`, where
  `x = 1`, `z = 1 - V` and `y = 1 - V + V·S`.

This file
1. builds every `D` from its definition (scaled by 35, then divided exactly by `V²`);
2. checks the closed forms of the nine denominators, which shows they are positive on the square;
3. builds the explicit allocation (integer polynomials, scaled by 12);
4. checks the three identities saying each vertex's capacities add up to its need;
5. forms the four resource polynomials and divides them exactly by `S`, `1-S` or `S(1-S)`;
6. checks that every Bernstein coefficient of the quotients is `≥ 0`
   (`E13` is checked on the two halves `S ≤ 1/2` and `S ≥ 1/2`).

The checks run through `native_decide`, which trusts the Lean compiler (axiom `Lean.ofReduceBool`).
-/
namespace BMVCert44

/-- Dense bivariate integer polynomial: `p[i][j]` is the coefficient of `S^i V^j`. -/
abbrev Poly := Array (Array Int)

def zeros (a b : Nat) : Poly := Array.replicate a (Array.replicate b 0)
def get (p : Poly) (i j : Nat) : Int := (p.getD i #[]).getD j 0
def dims (p : Poly) : Nat × Nat := (p.size, p.foldl (fun m r => max m r.size) 0)

def trim (p : Poly) : Poly := Id.run do
  let (a, b) := dims p
  let mut ma := 0
  let mut mb := 0
  for i in [0:a] do
    for j in [0:b] do
      if get p i j != 0 then
        ma := max ma (i+1)
        mb := max mb (j+1)
  let mut q := zeros ma mb
  for i in [0:ma] do
    for j in [0:mb] do
      q := q.modify i (fun r => r.set! j (get p i j))
  return q

def add (p q : Poly) : Poly := Id.run do
  let (a1, b1) := dims p
  let (a2, b2) := dims q
  let a := max a1 a2
  let b := max b1 b2
  let mut r := zeros a b
  for i in [0:a] do
    for j in [0:b] do
      r := r.modify i (fun row => row.set! j (get p i j + get q i j))
  return trim r

def scale (c : Int) (p : Poly) : Poly := trim (p.map (fun r => r.map (c * ·)))
def sub (p q : Poly) : Poly := add p (scale (-1) q)

def mul (p q : Poly) : Poly := Id.run do
  let (a1, b1) := dims p
  let (a2, b2) := dims q
  if a1 == 0 || a2 == 0 then return #[]
  let mut r := zeros (a1 + a2 - 1) (b1 + b2 - 1)
  for i in [0:a1] do
    for j in [0:b1] do
      let c := get p i j
      if c != 0 then
        for k in [0:a2] do
          for l in [0:b2] do
            let d := get q k l
            if d != 0 then
              r := r.modify (i+k) (fun row => row.modify (j+l) (· + c*d))
  return trim r

def monomial (c : Int) (i j : Nat) : Poly := trim ((zeros (i+1) (j+1)).modify i (fun row => row.set! j c))
def sumP (l : List Poly) : Poly := l.foldl add #[]
def sq (p : Poly) : Poly := mul p p

/-- coordinates -/
def one : Poly := monomial 1 0 0
def Sv : Poly := monomial 1 1 0
def Vv : Poly := monomial 1 0 1
def T : Poly := sub one Sv                     -- 1 - S
def X : Poly := one                            -- x = 1
def Z : Poly := sub one Vv                     -- z = 1 - V
def Y : Poly := add (sub one Vv) (mul Vv Sv)   -- y = 1 - V + V S
def U : Poly := mul Vv T                       -- x - y = V (1 - S)
def W : Poly := mul Vv Sv                      -- y - z = V S

/-- complete homogeneous `h₄` of four polynomials -/
def h4 (a b c d : Poly) : Poly := Id.run do
  let mut co : Array Poly := #[one, #[], #[], #[], #[]]
  for x in [a, b, c, d] do
    for k in [1:5] do
      co := co.set! k (add co[k]! (mul x co[k-1]!))
  return co[4]!

/-- `35·D(a,b,c,d) = h₄ - 35·abcd` -/
def D35 (a b c d : Poly) : Poly := sub (h4 a b c d) (scale 35 (mul (mul a b) (mul c d)))

/-- exact division by `V`: drop the constant-in-`V` column, which must vanish -/
def divV (p : Poly) : Poly × Bool :=
  let ok := (List.range p.size).all (fun i => get p i 0 == 0)
  (trim (p.map (fun r => r.extract 1 r.size)), ok)
/-- exact division by `S` -/
def divS (p : Poly) : Poly × Bool :=
  let ok := (List.range (dims p).2).all (fun j => get p 0 j == 0)
  (trim (p.extract 1 p.size), ok)
/-- exact division by `1 - S` (synthetic division; remainder `p(1,V)` must vanish) -/
def divT (p : Poly) : Poly × Bool := Id.run do
  let (a, b) := dims p
  if a == 0 then return (#[], true)
  let mut q := zeros (a - 1) b
  let mut acc : Array Int := Array.replicate b 0
  for i in [0:a-1] do
    for j in [0:b] do
      acc := acc.set! j (acc[j]! + get p i j)
    q := q.set! i acc
  let ok := (List.range b).all (fun j => acc[j]! + get p (a-1) j == 0)
  return (trim q, ok)

def hat (p : Poly) : Poly × Bool :=
  let (q1, o1) := divV p
  let (q2, o2) := divV q1
  (q2, o1 && o2)
def twice (f : Poly → Poly × Bool) (p : Poly) : Poly × Bool :=
  let (q1, o1) := f p
  let (q2, o2) := f q1
  (q2, o1 && o2)

-- the twelve D's (scaled by 35, divided by V²)
def c1 := hat (D35 X X Y Z)
def c2 := hat (D35 Y Y X Z)
def c3 := hat (D35 Z Z X Y)
def p12 := hat (D35 X X X Y)
def p13 := hat (D35 X X X Z)
def p21 := hat (D35 Y Y Y X)
def p23 := hat (D35 Y Y Y Z)
def p31 := hat (D35 Z Z Z X)
def p32 := hat (D35 Z Z Z Y)
def e12 := hat (D35 X X Y Y)
def e13 := hat (D35 X X Z Z)
def e23 := hat (D35 Y Y Z Z)
-- reduced forms (explicit vanishing on the tight edges)
def p12r := twice divT p12.1
def p21r := twice divT p21.1
def e12r := twice divT e12.1
def p23r := twice divS p23.1
def p32r := twice divS p32.1
def e23r := twice divS e23.1

/-- closed forms of the nine denominators (each a positive combination of `Z,W,V` or `Y,U`) -/
def closedForms : Bool :=
  p13.1 == sumP [scale 21 (sq Z), scale 35 (mul Z Vv), scale 15 (sq Vv)] &&
  p31.1 == sumP [scale 21 (sq Z), scale 7 (mul Z Vv), sq Vv] &&
  e13.1 == sumP [scale 28 (sq Z), scale 28 (mul Z Vv), scale 5 (sq Vv)] &&
  p23r.1 == sumP [scale 21 (sq Z), scale 35 (mul Z W), scale 15 (sq W)] &&
  p32r.1 == sumP [scale 21 (sq Z), scale 7 (mul Z W), sq W] &&
  e23r.1 == sumP [scale 28 (sq Z), scale 28 (mul Z W), scale 5 (sq W)] &&
  p12r.1 == sumP [scale 21 (sq Y), scale 35 (mul Y U), scale 15 (sq U)] &&
  p21r.1 == sumP [scale 21 (sq Y), scale 7 (mul Y U), sq U] &&
  e12r.1 == sumP [scale 28 (sq Y), scale 28 (mul Y U), scale 5 (sq U)]

/-- 12·Jh1 -/
def aJh1 : Poly := sumP [monomial (-20) 0 0, monomial (96) 0 1, monomial (-54) 0 2, monomial (32) 1 0, monomial (-45) 1 1, monomial (27) 2 0]
/-- 12·B1 -/
def aB1 : Poly := sumP [monomial (9) 0 0, monomial (-21) 0 1, monomial (15) 1 0, monomial (20) 1 1, monomial (-18) 2 0]
/-- 12·Ah2 -/
def aAh2 : Poly := sumP [monomial (-8) 0 0, monomial (24) 0 1, monomial (8) 0 2, monomial (33) 1 0, monomial (-18) 1 1, monomial (-18) 2 0]
/-- 12·B3 -/
def aB3 : Poly := sumP [monomial (8) 0 0, monomial (-18) 0 1, monomial (24) 0 2, monomial (-20) 1 0, monomial (-3) 1 1, monomial (12) 2 0]
/-- 12·Ah3 -/
def aAh3 : Poly := sumP [monomial (51) 0 0, monomial (12) 0 1, monomial (-9) 0 2, monomial (-129) 1 0, monomial (18) 1 1, monomial (92) 2 0]

-- inner polynomials (scaled by 12)
def iA2 : Poly := add (scale 12 one) (mul T aAh2)
def iI13 : Poly := sumP [scale 12 (sub (scale 2 one) Sv), scale (-1) (mul (sq T) aJh1), scale (-1) (mul T aB1)]
def iI31 : Poly := sumP [scale 12 (sumP [one, Sv, mul Vv (sq Sv)]), scale (-1) (mul (mul (sq Sv) Y) aAh3),
                         scale (-1) (mul (mul Sv Y) aB3)]
def iI21 : Poly := sub (scale 12 (add one (mul Sv Vv))) (mul (mul Sv Y) aAh2)
def iJ1 : Poly := add (scale 12 one) (mul Sv aJh1)
def iQ3 : Poly := add (scale 12 one) (mul T aAh3)

/-- each vertex's capacities add up to its need (all scaled by 12) -/
def vertexSums : Bool :=
  sumP [mul (mul Sv T) aB1, mul Sv iI13, mul (sq T) iJ1] == scale 12 one &&
  sumP [mul (mul Sv Y) iA2, mul T iI21] == scale 12 one &&
  sumP [mul (mul (sq Sv) Y) iQ3, mul (mul (mul Sv T) Y) aB3, mul T iI31] == scale 12 one

-- the four resource polynomials (common positive factor 35³·144 suppressed)
def gC1 : Poly := sumP [scale 144 (mul c1.1 (mul p23r.1 p32r.1)),
  scale (-1) (mul (sq c2.1) (mul (sq Y) (mul (sq iA2) p32r.1))),
  scale (-1) (mul (sq c3.1) (mul (sq T) (mul (sq Y) (mul (sq aB3) p23r.1))))]
def gC2 : Poly := sumP [scale 144 (mul c2.1 (mul p13.1 p31.1)),
  scale (-1) (mul (sq c1.1) (mul (sq Sv) (mul (sq iI13) p31.1))),
  scale (-1) (mul (sq c3.1) (mul (sq T) (mul (sq iI31) p13.1)))]
def gC3 : Poly := sumP [scale 144 (mul c3.1 (mul p12r.1 p21r.1)),
  scale (-1) (mul (sq c1.1) (mul (sq Sv) (mul (sq aB1) p21r.1))),
  scale (-1) (mul (sq c2.1) (mul (sq iI21) p12r.1))]
def gE13 : Poly := sumP [scale 144 (mul e13.1 (mul e12r.1 e23r.1)),
  scale (-1) (mul (sq c1.1) (mul (sq T) (mul (sq iJ1) e23r.1))),
  scale (-1) (mul (sq c3.1) (mul (sq Sv) (mul (sq Y) (mul (sq iQ3) e12r.1))))]

def hC1 := divT gC1
def hC2 := let (q, o) := divS gC2; let (r, o2) := divT q; (r, o && o2)
def hC3 := divS gC3
def hE13 := let (q, o) := divS gE13; let (r, o2) := divT q; (r, o && o2)

/-- `n!/k!` for `k ≤ n` -/
def ffr (n k : Nat) : Int := ((List.range (n - k)).map (fun t => ((k + 1 + t : Nat) : Int))).foldl (· * ·) 1

/-- 1-D scaled Bernstein transform: `(n!/k!)·b_k = Σ_{i≤k} (n-i)!/(k-i)!·a_i` -/
def bern1 (a : Array Int) : Array Int := Id.run do
  let n := a.size - 1
  let mut out : Array Int := #[]
  for k in [0:n+1] do
    let mut s : Int := 0
    for i in [0:k+1] do
      s := s + ffr (n - i) (k - i) * a[i]!
    out := out.push s
  return out

/-- all scaled tensor Bernstein coefficients on `[0,1]²` are `≥ 0` -/
def bernNonneg (p : Poly) : Bool := Id.run do
  let (a, b) := dims p
  if a == 0 then return true
  -- transform along V (rows), then along S (columns)
  let rows : Array (Array Int) := (List.range a).toArray.map (fun i => bern1 ((List.range b).toArray.map (fun j => get p i j)))
  let mut ok := true
  for j in [0:b] do
    let col := bern1 ((List.range a).toArray.map (fun i => rows[i]![j]!))
    for c in col do
      if c < 0 then ok := false
  return ok

/-- `2^n·p(S/2, V)` and `2^n·p((1+S)/2, V)` (`n` = degree in `S`): the two halves `S ≤ 1/2`, `S ≥ 1/2` -/
def leftHalf (p : Poly) : Poly := Id.run do
  let (a, b) := dims p
  let n := a - 1
  let mut q := zeros a b
  for i in [0:a] do
    for j in [0:b] do
      q := q.modify i (fun r => r.set! j (get p i j * (2 : Int) ^ (n - i)))
  return trim q
def binom (n k : Nat) : Int := ((List.range k).foldl (fun acc t => acc * (n - t) / (t + 1)) 1 : Nat)
def rightHalf (p : Poly) : Poly := Id.run do
  let (a, b) := dims p
  let n := a - 1
  let mut q := zeros a b
  for i in [0:a] do
    for m in [0:i+1] do
      for j in [0:b] do
        q := q.modify m (fun r => r.modify j (· + get p i j * (2 : Int) ^ (n - i) * binom i m))
  return trim q

def exactDivisions : Bool :=
  c1.2 && c2.2 && c3.2 && p12.2 && p13.2 && p21.2 && p23.2 && p31.2 && p32.2 && e12.2 && e13.2 && e23.2 &&
  p12r.2 && p21r.2 && e12r.2 && p23r.2 && p32r.2 && e23r.2 && hC1.2 && hC2.2 && hC3.2 && hE13.2

def certificate : Bool :=
  exactDivisions && closedForms && vertexSums &&
  bernNonneg hC1.1 && bernNonneg hC2.1 && bernNonneg hC3.1 &&
  bernNonneg (leftHalf hE13.1) && bernNonneg (rightHalf hE13.1)

#eval (exactDivisions, closedForms, vertexSums)
#eval (dims hC1.1, dims hC2.1, dims hC3.1, dims hE13.1)
#eval (bernNonneg hC1.1, bernNonneg hC2.1, bernNonneg hC3.1, bernNonneg (leftHalf hE13.1), bernNonneg (rightHalf hE13.1))
-- sanity: the checker must reject a perturbed (wrong) polynomial
#eval bernNonneg (sub hC2.1 (monomial 1 0 0))

theorem certificate_ok : certificate = true := by native_decide

end BMVCert44

#print axioms BMVCert44.certificate_ok
