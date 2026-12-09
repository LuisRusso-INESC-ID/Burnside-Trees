"""Cost of the bounded-degree recurrence along the chain: for each
step, the product of (c_d + 1) over the cycle type of sigma, the
number of memoised states of H, the number of terms evaluated, and
the time of the step.

  python3 deg_cost.py [delta] [steps]
"""

import random, sys, time
from collections import Counter
import numpy as np
import bp_degree
from bp_degree import FixedTreeCounter, uniform_fixed_tree_deg
from bp_free import adj_from_edges, cycles_of, uniform_automorphism

TERMS = [0]
_terms = FixedTreeCounter.terms


def counted_terms(self, m, c, s):
    for t in _terms(self, m, c, s):
        TERMS[0] += 1
        yield t


FixedTreeCounter.terms = counted_terms
STATES = [0]
_init = FixedTreeCounter.__init__


def counted_init(self, lengths, delta):
    _init(self, lengths, delta)
    STATES.append(self)


FixedTreeCounter.__init__ = counted_init


def run(n, delta, steps, rng):
    adj = adj_from_edges(n, [(i, i + 1) for i in range(n - 1)])
    rows = []
    for _ in range(steps):
        t = time.time()
        pi = uniform_automorphism(adj, rng)
        TERMS[0], STATES[:] = 0, [0]
        edges = uniform_fixed_tree_deg(pi, delta, rng)
        dt = time.time() - t
        ct = Counter(len(c) for c in cycles_of(pi))
        prod = int(np.prod([c + 1 for c in ct.values()]))
        states = sum(F.H.cache_info().currsize for F in STATES[1:])
        rows.append((prod, states, TERMS[0], dt, len(ct)))
        adj = adj_from_edges(n, edges)
    return np.array(rows, float)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


if __name__ == "__main__":
    delta = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    sizes = (20, 30, 40, 50, 60, 70, 80)
    rng = random.Random(1)
    med = []
    print("n  prod(c+1)  states  terms  ms/step  lengths (medians)")
    for n in sizes:
        r = run(n, delta, steps, rng)[steps // 4 :]
        m = np.median(r, axis=0)
        med.append(m)
        print(
            "%3d %9.0f %7.0f %8.0f %8.1f %4.0f"
            % (n, m[0], m[1], m[2], 1000 * m[3], m[4])
        )
    med = np.array(med)
    ns = np.array(sizes, float)
    print(
        "log-log slopes in n: prod %.2f states %.2f terms %.2f "
        "time %.2f" % tuple(slope(ns, med[:, j]) for j in range(4))
    )
    print(
        "slope of terms in prod: %.2f" % slope(med[:, 0], med[:, 2])
    )
    _ = bp_degree
