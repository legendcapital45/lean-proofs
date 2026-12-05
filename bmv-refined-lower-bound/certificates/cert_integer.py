"""Exact Bernstein sign check for the three boxes in cert.py, using integer polynomials.

The scaled power transform has coefficient i equal to the Bernstein coefficient
times binom(d,i) and the positive grid denominator to the power d. Preserve the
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


def certify(n, cross_check):
    R, P, ctx, k, _ = build_R(n)
    chart1, chart2, chart3, w0, w1 = charts(R, ctx)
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
