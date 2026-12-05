"""Exact Bernstein sign check for the three boxes in cert.py, using integer polynomials.

For a degree-D polynomial on an interval with denominator d, coefficient i
of the transformed polynomial is d**D * binom(D,i) times Bernstein coefficient i. Preserve the
full declared degree, including zero leading terms, in both reversals.
"""
import argparse
from math import comb

from flint import fmpz_poly
from gmpy2 import mpq

from cert import bernstein_grid, build_R, charts, to_grid

SHIFT = fmpz_poly([1, 1])
UNIT = (0, 1, 1)
LOWER = (0, 1, 2)
UPPER = (1, 2, 2)


def transform(coeff, box):
    """Return coefficients after clearing denominators on [a/d,b/d]."""
    a, b, d = box
    degree = len(coeff) - 1
    # First form d^degree p((a+(b-a)t)/d).
    poly = fmpz_poly([c * d**(degree-i) for i, c in enumerate(coeff)])
    poly = poly(fmpz_poly([a, b-a]))
    # Reversal, translation by 1 and reversal replace t by z/(1+z)
    # and multiply by (1+z)^degree.
    rev = fmpz_poly([poly[degree-i] for i in range(degree+1)])
    shifted = rev(SHIFT)
    return [shifted[degree-i] for i in range(degree+1)]


def check_chart(poly, ubox, vbox, cross_check=False):
    du = int(max(i for i, j in poly))
    dv = int(max(j for i, j in poly))
    columns = [transform([poly.get((i, j), 0) for i in range(du+1)], ubox)
               for j in range(dv+1)]
    reference = None
    if cross_check:
        ends = [mpq(x, box[2]) for box in (ubox, vbox) for x in box[:2]]
        reference = bernstein_grid(to_grid(poly), *ends)
    for i in range(du+1):
        row = transform([col[i] for col in columns], vbox)
        if reference is not None:
            for j, c in enumerate(row):
                scale = ubox[2]**du * vbox[2]**dv * comb(du, i) * comb(dv, j)
                if int(c) != reference[i][j] * scale:
                    raise ValueError(f'coefficient mismatch at {(i,j)}')
        if min(row) <= 0:
            raise ValueError(f'one-box positivity test inconclusive at row {i}')
    return (du+1)*(dv+1)


def integer_charts(R):
    """Construct Chart I by translating each variable before substituting s and t."""
    poly = {(int(i), int(j)): int(v) for (i, j), v in R.to_dict().items()}
    du = max(i for i, j in poly)
    dv = max(j for i, j in poly)
    reflect = fmpz_poly([1, -1])
    # Expand R(1-x,1-y). In Chart I, x=s and y=s*(1-t).
    columns = [fmpz_poly([poly.get((i,j), 0) for i in range(du+1)])(reflect)
               for j in range(dv+1)]
    diagonals = {}
    for i in range(du+1):
        row = fmpz_poly([col[i] for col in columns])(reflect)
        for j, c in enumerate(row):
            if c:
                diagonals.setdefault(i+j, {})[j] = c
    w1 = min(diagonals)
    chart1 = {}
    for degree, coeffs in diagonals.items():
        row = fmpz_poly([coeffs.get(j, 0) for j in range(max(coeffs)+1)])(reflect)
        chart1.update({(degree-w1, j): int(c) for j, c in enumerate(row) if c})
    w0 = min(i+j for i, j in poly)
    chart2 = {(i, i+j-w0): c for (i,j), c in poly.items()}
    return chart1, chart2, poly, w0, w1


def certify(n, cross_check):
    R, P, ctx, k, _ = build_R(n)
    result = integer_charts(R)
    if cross_check and result != charts(R, ctx):
        raise ValueError("chart polynomials differ from cert.py")
    chart1, chart2, chart3, w0, w1 = result
    counts = [check_chart(poly, ubox, vbox, cross_check)
              for poly, ubox, vbox in ((chart1, LOWER, UNIT), (chart2, UNIT, LOWER),
                                       (chart3, LOWER, UPPER))]
    print(f'n={n} k={k} deg(P)={P.total_degree()} orders={w0},{w1} '
          f'positive coefficients I,II,III={counts} CERTIFIED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', type=int, nargs='+')
    parser.add_argument('--cross-check', action='store_true',
                        help='compare every coefficient to cert.py (use for small n)')
    args = parser.parse_args()
    for n in args.n:
        if n < 3:
            parser.error('this verifier is for n >= 3')
        certify(n, args.cross_check)
