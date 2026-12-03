# Checks of the second-order Part B method (`BMV_ORDER=2`)

Run from `research_n3/` with the environment of the run being checked (for example `BMV_SERIES3=1
BMV_SERIES3_K=80 BMV_GRID=standard BMV_U=60 BMV_SMAX=60`).

- `test_order2.py n s0 [ds]`:
  - HDual gradients against Dual gradients, and HDual Hessians against finite differences, at thin points;
  - first- and second-order bounds for the s-box [s0, s0 + ds];
  - containment: the kernel at random points of every smooth box must lie in the second-order Taylor
    enclosure.
- `float_row.py n s1,s2,...`: the actual row value h(s)⁻¹ ∫ |R(s,u)| h(s−u) du by the trapezoid rule (step 1/4096),
  to compare with the rigorous row bounds.
- `rows_o2.py n s0:ds,...`: rigorous row bounds of single s-boxes (the run's method).
- `diag_order2.py n s0 ds`: per u-range, the main part, the unrefined bound and the final contribution.
- `probe_boxes.py n s0 ds u1,u2,...`: point and Hessian enclosures of single boxes.
