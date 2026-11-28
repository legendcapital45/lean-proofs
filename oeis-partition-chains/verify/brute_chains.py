# Independent check: count chains in the partition lattice Pi_n directly from the definition.
from functools import lru_cache
def set_partitions(s):
    if not s: yield []; return
    first, rest = s[0], s[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i+1:]
        yield [[first]] + p
def canon(p): return tuple(sorted(tuple(sorted(b)) for b in p))
def refines(p, q):  # p finer than or equal to q
    return all(any(set(b) <= set(c) for c in q) for b in p)
for n in range(1, 7):
    P = [canon(p) for p in set_partitions(list(range(n)))]
    bot = canon([[i] for i in range(n)]); top = canon([list(range(n))])
    up = {p: [q for q in P if q != p and refines(p, q)] for p in P}
    @lru_cache(None)
    def to_top(p):      # chains starting at p and ending at top
        return 1 if p == top else sum(to_top(q) for q in up[p])
    @lru_cache(None)
    def from_p(p):      # chains starting at p (any top element)
        return 1 + sum(from_p(q) for q in up[p])
    print(f"n={n}: |Pi_n|={len(P)}  chains 0->1 = {to_top(bot)}  rooted chains (containing 0) = {from_p(bot)}")
