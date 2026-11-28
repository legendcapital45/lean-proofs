/-!
# Exact certificates for the refined BMV lower bound, 3×3 matrices, m = 3

An independent Lean re-implementation of the polynomial certificate behind
`E_{n,3}` for 3×3 positive semidefinite matrices. That is the refined Bessis–Moussa–Villani
lower bound, Open Quantum Problem #40, via D. Hägele's reduction (arXiv:2611.00129):

  `E_{n,3}` ⇐ `G_n ≥ 0` ⇐ `P_n(x,y) ≥ 0` on `0 ≤ x ≤ y ≤ 1`.

Everything is integer arithmetic, starting from the definition
  `Δ̃(x,y,z) = h_n(x,y,z) - N·(xyz)^{n/3}`, `N = C(n+2,2)`, with `x = X^k`, `y = Y^k`, `z = 1`,
where `k = 1` if `3 ∣ n` and `k = 3` otherwise.
From these values the file builds
  `P = Q·T² - D²·(δx+δy)²`
and computes `R = P / ((Y-X)²(1-Y)²)` by exact division. It checks the identity `fac·R = P`,
transforms `R` to the three charts of Hägele's Lemma 6, and checks that every Bernstein
coefficient is strictly positive. Positivity uses an integer-scaled form of the Bernstein
transform, `d!/k!·b_k = Σ_{i≤k} (d-i)!/(k-i)!·a_i`.

Core Lean only. The checks run through `native_decide`, which trusts the Lean compiler
(axiom `Lean.ofReduceBool`); see `#print axioms` at the end.
-/

namespace BMVCert

/-- Dense bivariate integer polynomial: `p[i][j]` is the coefficient of `X^i Y^j`. -/
abbrev Poly := Array (Array Int)

def Poly.degX (p : Poly) : Nat := p.size - 1
def Poly.degY (p : Poly) : Nat := (p.foldl (fun m r => max m r.size) 0) - 1

def zeros (a b : Nat) : Poly := Array.replicate a (Array.replicate b 0)

def get (p : Poly) (i j : Nat) : Int := (p.getD i #[]).getD j 0

def dims (p : Poly) : Nat × Nat := (p.size, p.foldl (fun m r => max m r.size) 0)

/-- Remove trailing zero rows/columns (normal form, so `==` is mathematical equality). -/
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

def monomial (c : Int) (i j : Nat) : Poly :=
  (zeros (i+1) (j+1)).modify i (fun row => row.set! j c)

/-- `Δ̃(P,Q,R)` for monomials `P,Q,R ∈ {X^k, Y^k, 1}` given by exponent pairs `e1,e2,e3`. -/
def deltaT (n k : Nat) (e1 e2 e3 : Nat × Nat) : Poly := Id.run do
  let N : Int := ((n+2)*(n+1)/2 : Nat)
  let mut p : Poly := #[]
  for c1 in [0:n+1] do
    for c2 in [0:n+1-c1] do
      let c3 := n - c1 - c2
      let ex := k*(c1*e1.1 + c2*e2.1 + c3*e3.1)
      let ey := k*(c1*e1.2 + c2*e2.2 + c3*e3.2)
      p := add p (monomial 1 ex ey)
  let g := k*n/3
  p := sub p (monomial N (g*(e1.1+e2.1+e3.1)) (g*(e1.2+e2.2+e3.2)))
  return p

def kOf (n : Nat) : Nat := if n % 3 == 0 then 1 else 3

/-- `P = N^6 · P_n` in the variables `X, Y` (`x = X^k`, `y = Y^k`). -/
def bigP (n : Nat) : Poly :=
  let k := kOf n
  let xX : Nat × Nat := (1,0)
  let yY : Nat × Nat := (0,1)
  let one : Nat × Nat := (0,0)
  let dx := deltaT n k xX xX one
  let dy := deltaT n k yY yY one
  let d0 := deltaT n k xX yY one
  let q := add (mul (deltaT n k yY yY xX) (deltaT n k one one xX))
               (mul (deltaT n k xX xX yY) (deltaT n k one one yY))
  let D := sub (mul d0 d0) (mul dx dy)
  let s := add dx dy
  let T := add (mul d0 s) (scale 2 (mul dx dy))
  sub (mul q (mul T T)) (mul (mul D D) (mul s s))

/-- Exact division by `(Y - X)` (in `Y` over `ℤ[X]`), returning quotient and a remainder flag. -/
def divYminusX (p : Poly) : Poly × Bool := Id.run do
  -- p = Σ_j C_j(X) Y^j ; divide by (Y - X): Q_{j-1} = C_j + X·Q_j (top-down), remainder C_0 + X·Q_0
  let (a, b) := dims p
  if b == 0 then return (#[], true)
  let W := a + b + 1
  let colOf (j : Nat) : Array Int := (Array.range W).map (fun i => get p i j)
  let timesX (v : Array Int) : Array Int := (Array.range W).map (fun i => if i == 0 then 0 else v.getD (i-1) 0)
  let addV (u v : Array Int) : Array Int := (Array.range W).map (fun i => u.getD i 0 + v.getD i 0)
  let mut qs : Array (Array Int) := Array.replicate b (Array.replicate W 0)
  let mut carry : Array Int := Array.replicate W 0
  for jj in [0:b-1] do
    let j := b - 1 - jj
    carry := addV (colOf j) (timesX carry)
    qs := qs.set! (j-1) carry
  let rem := addV (colOf 0) (timesX carry)
  let ok := rem.all (· == 0)
  let mut q : Poly := zeros W b
  for j in [0:b] do
    for i in [0:W] do
      q := q.modify i (fun row => row.set! j ((qs.getD j #[]).getD i 0))
  return (trim q, ok)

/-- Exact division by `(1 - Y)`. -/
def divOneMinusY (p : Poly) : Poly × Bool := Id.run do
  let (a, b) := dims p
  if b == 0 then return (#[], true)
  -- p = (Y - 1) * q'  =>  p / (1 - Y) = -q'
  let mut q : Poly := zeros a (b)
  let mut ok := true
  for i in [0:a] do
    let mut carry : Int := 0
    for jj in [0:b-1] do
      let j := b - 1 - jj
      carry := get p i j + carry
      q := q.modify i (fun row => row.set! (j-1) (-carry))
    if get p i 0 + carry != 0 then ok := false
  return (trim q, ok)

/-- `R = P / ((Y-X)^2 (1-Y)^2)` together with a check that the division is exact. -/
def bigR (n : Nat) : Poly × Bool := Id.run do
  let P := bigP n
  let (r1, ok1) := divYminusX P
  let (r2, ok2) := divOneMinusY r1
  let (r3, ok3) := divYminusX r2
  let (r4, ok4) := divOneMinusY r3
  let fac := mul (mul (sub (monomial 1 0 1) (monomial 1 1 0)) (sub (monomial 1 0 1) (monomial 1 1 0)))
                 (mul (sub (monomial 1 0 0) (monomial 1 0 1)) (sub (monomial 1 0 0) (monomial 1 0 1)))
  return (r4, ok1 && ok2 && ok3 && ok4 && (mul fac r4 == trim P))

def lowestTotalDegree (p : Poly) : Nat := Id.run do
  let (a, b) := dims p
  let mut m := a + b
  for i in [0:a] do
    for j in [0:b] do
      if get p i j != 0 && i + j < m then m := i + j
  return m

/-! ### Univariate helpers (integer Taylor shift with dyadic steps, Bernstein sign test) -/

def binom (n k : Nat) : Nat := Id.run do
  if k > n then return 0
  let mut r := 1
  for i in [0:k] do
    r := r * (n - i) / (i + 1)
  return r


/-- Pascal triangle rows `0..m`: `(pascal m)[i][l] = C(i,l)`. -/
def pascal (m : Nat) : Array (Array Int) := Id.run do
  let mut t : Array (Array Int) := #[#[1]]
  for i in [1:m+1] do
    let prev := t.getD (i-1) #[]
    let mut row : Array Int := Array.replicate (i+1) 0
    for l in [0:i+1] do
      let v := (if l == 0 then 0 else prev.getD (l-1) 0) + (if l < i then prev.getD l 0 else 0)
      row := row.set! l v
    t := t.push row
  return t

/-- `(facTable d)[k][i] = (d-i)!/(k-i)!` for `i ≤ k ≤ d`. -/
def facTable (d : Nat) : Array (Array Int) := Id.run do
  let mut t : Array (Array Int) := Array.replicate (d+1) #[]
  -- row k = d : all ones;  row k = row (k+1) * (k-i+1)
  t := t.set! d (Array.replicate (d+1) 1)
  for kk in [0:d] do
    let k := d - 1 - kk
    let nxt := t.getD (k+1) #[]
    let mut row : Array Int := Array.replicate (k+1) 0
    for i in [0:k+1] do
      row := row.set! i (nxt.getD i 0 * ((k - i + 1 : Nat) : Int))
    t := t.set! k row
  return t

/-- Coefficients (low→high, length `d+1`) of `2^d · p(t0 + s/2)` for `t0 ∈ {0, 1/2}`
(`half = false`: `t0 = 0`; `half = true`: `t0 = 1/2`), and `2^0·p(s)` for the unit box. -/
def shiftHalf (pas : Array (Array Int)) (a : Array Int) (d : Nat) (half : Bool) : Array Int := Id.run do
  -- 2^d · p(u/2 + s/2) = Σ_i a_i 2^{d-i} (u + s)^i,  u ∈ {0,1}
  let mut out : Array Int := Array.replicate (d+1) 0
  for i in [0:d+1] do
    let ai := a.getD i 0
    if ai != 0 then
      let w : Int := ai * ((2 ^ (d - i) : Nat) : Int)
      if half then
        let row := pas.getD i #[]
        for l in [0:i+1] do
          out := out.modify l (· + w * row.getD l 0)
      else
        out := out.modify i (· + w)
  return out

/-- Integer-scaled Bernstein coefficients: entry `k` is `d!/k! · b_k`. Positive iff `b_k > 0`. -/
def bernsteinScaled (ft : Array (Array Int)) (a : Array Int) (d : Nat) : Array Int := Id.run do
  let mut out : Array Int := Array.replicate (d+1) 0
  for k in [0:d+1] do
    let row := ft.getD k #[]
    let mut s : Int := 0
    for i in [0:k+1] do
      s := s + row.getD i 0 * a.getD i 0
    out := out.set! k s
  return out

/-- Box kinds along one axis: `[0,1]` (`full`), `[0,1/2]` (`lo`), `[1/2,1]` (`hi`). -/
inductive Seg | full | lo | hi

def axisTransform (pas : Array (Array Int)) (a : Array Int) (d : Nat) : Seg → Array Int
  | .full => a ++ Array.replicate (d + 1 - a.size) 0
  | .lo => shiftHalf pas a d false
  | .hi => shiftHalf pas a d true

/-- All Bernstein coefficients of `p` on the box `segX × segY` are strictly positive. -/
def bernsteinPositive (p : Poly) (sx sy : Seg) : Bool := Id.run do
  let (a, b) := dims p
  let dx := a - 1
  let dy := b - 1
  let pas := pascal (max dx dy)
  let ftx := facTable dx
  let fty := facTable dy
  -- transform along X for each Y-column
  let mut cols : Array (Array Int) := #[]
  for j in [0:b] do
    let col : Array Int := (Array.range a).map (fun i => get p i j)
    cols := cols.push (bernsteinScaled ftx (axisTransform pas col dx sx) dx)
  -- transform along Y for each X-row
  for i in [0:dx+1] do
    let row : Array Int := (Array.range b).map (fun j => (cols.getD j #[]).getD i 0)
    let bs := bernsteinScaled fty (axisTransform pas row dy sy) dy
    for v in bs do
      if v ≤ 0 then return false
  return true

/-! ### The three charts -/

/-- Chart II: `R(rY, Y) / Y^{ω0}` as a polynomial in `(r, Y)`. -/
def chart2 (R : Poly) : Poly := Id.run do
  let (a, b) := dims R
  let w0 := lowestTotalDegree R
  let mut q : Poly := zeros a (a + b)
  for i in [0:a] do
    for j in [0:b] do
      let c := get R i j
      if c != 0 then
        q := q.modify i (fun row => row.modify (i + j - w0) (· + c))
  return trim q

/-- Substitute `X ↦ 1 - a - b`, `Y ↦ 1 - b` (result in variables `(a, b)`). -/
def toAB (R : Poly) : Poly := Id.run do
  let (A, B) := dims R
  let pas := pascal (A + B)
  -- step 1: Y ↦ 1 - b   (per row i):  Σ_j c_ij (1-b)^j = Σ_l b^l (-1)^l Σ_{j≥l} C(j,l) c_ij
  let mut r1 : Poly := zeros A B
  for i in [0:A] do
    for l in [0:B] do
      let mut s : Int := 0
      for j in [l:B] do
        s := s + (pas.getD j #[]).getD l 0 * get R i j
      r1 := r1.modify i (fun row => row.set! l (if l % 2 == 0 then s else -s))
  -- step 2: X ↦ 1 - w   (per column l):  Σ_i r_il (1-w)^i = Σ_q w^q (-1)^q Σ_{i≥q} C(i,q) r_il
  let mut r2 : Poly := zeros A B
  for l in [0:B] do
    for q in [0:A] do
      let mut s : Int := 0
      for i in [q:A] do
        s := s + (pas.getD i #[]).getD q 0 * get r1 i l
      r2 := r2.modify q (fun row => row.set! l (if q % 2 == 0 then s else -s))
  -- step 3: w = a + b :  w^q b^l = Σ_p C(q,p) a^p b^{q-p+l}
  let mut out : Poly := zeros (A + B) (A + B)
  for q in [0:A] do
    for l in [0:B] do
      let c := get r2 q l
      if c != 0 then
        for p in [0:q+1] do
          out := out.modify p (fun row => row.modify (q - p + l) (· + c * (pas.getD q #[]).getD p 0))
  return trim out

/-- Chart I: with `a = s·t`, `b = s·(1-t)`, return `R / s^{ω1}` as a polynomial in `(s, t)`. -/
def chart1 (R : Poly) : Poly := Id.run do
  let ab := toAB R
  let w1 := lowestTotalDegree ab
  let (A, B) := dims ab
  let pas := pascal (A + B)
  let mut out : Poly := zeros (A + B) (A + B)
  for p in [0:A] do
    for q in [0:B] do
      let c := get ab p q
      if c != 0 then
        -- a^p b^q = s^{p+q} t^p (1-t)^q = s^{p+q} Σ_l C(q,l) (-1)^l t^{p+l}
        for l in [0:q+1] do
          let sgn : Int := if l % 2 == 0 then 1 else -1
          out := out.modify (p + q - w1) (fun row => row.modify (p + l) (· + c * (pas.getD q #[]).getD l 0 * sgn))
  return trim out

/-- The full certificate for `n`: exact division plus positivity on the three charts. -/
def certify (n : Nat) : Bool :=
  let (R, exact) := bigR n
  exact &&
  bernsteinPositive (chart1 R) .lo .full &&   -- I  : (s,t) ∈ [0,1/2] × [0,1]
  bernsteinPositive (chart2 R) .full .lo &&   -- II : (r,Y) ∈ [0,1] × [0,1/2]
  bernsteinPositive R .lo .hi                 -- III: (X,Y) ∈ [0,1/2] × [1/2,1]

/-- Sanity check of the data: degree and number of nonzero terms of `R_n`. -/
def stats (n : Nat) : Nat × Nat × Nat × Nat := Id.run do
  let (R, _) := bigR n
  let (a, b) := dims R
  let mut terms := 0
  let mut deg := 0
  for i in [0:a] do
    for j in [0:b] do
      if get R i j != 0 then
        terms := terms + 1
        deg := max deg (i + j)
  return (deg, terms, lowestTotalDegree R, lowestTotalDegree (toAB R))

end BMVCert

open BMVCert

-- Regression against Hägele's published data (deg R, #terms, ω0, ω1):
-- n = 3: (14, 116, 1, 8);  n = 4: (68, 2283, 10, 8).











theorem cert_n9 : certify 9 = true := by native_decide
theorem cert_n10 : certify 10 = true := by native_decide
theorem cert_n11 : certify 11 = true := by native_decide
theorem cert_n12 : certify 12 = true := by native_decide
theorem cert_n13 : certify 13 = true := by native_decide
theorem cert_n14 : certify 14 = true := by native_decide
theorem cert_n15 : certify 15 = true := by native_decide
#print axioms cert_n12
