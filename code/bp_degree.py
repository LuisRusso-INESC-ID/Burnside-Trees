"""Counting and uniform sampling of sigma-invariant labelled trees
with max degree <= Delta, and the resulting Burnside process for
unlabelled trees of bounded degree.

Quotient view: cycles of sigma are nodes; every non-root cycle C
(length k) has a parent cycle P (length m, m | k), chosen with
weight m (where the representative of C attaches), and every vertex
of P receives k/m children from C ("load").  Degree of a vertex of
P = (sum of loads of child cycles) + 1 (edge to parent, or to the
partner in a flipped central edge; 0 for the fixed root).

H(m, c, s) = number of ways to hang the multiset of (labelled)
cycles with count-vector c below a cycle of length m, with total
load <= s.  Recurrence on the distinguished cycle z = first cycle
of the smallest length d* present; its subtree has a root of length
exactly d*.
"""

import random, sys
from math import comb
from functools import lru_cache
from collections import defaultdict, Counter
from bp_free import cycles_of, uniform_automorphism, adj_from_edges

sys.setrecursionlimit(1000000)
INF = 10**9


class FixedTreeCounter:
    def __init__(self, lengths, delta):
        self.L = sorted(lengths)  # distinct cycle lengths present
        self.idx = {m: i for i, m in enumerate(self.L)}
        self.delta = INF if delta is None else delta
        self.H = lru_cache(maxsize=None)(self._H)

    def subvectors(self, c, dstar):
        """all a <= c with a[d*] >= 1 and a[d] = 0 unless d* | d"""
        ranges = []
        for i, m in enumerate(self.L):
            if m == dstar:
                ranges.append(range(1, c[i] + 1))
            elif m % dstar == 0:
                ranges.append(range(0, c[i] + 1))
            else:
                ranges.append(range(0, 1))

        def rec(i):
            if i == len(ranges):
                yield ()
                return
            for x in ranges[i]:
                for rest in rec(i + 1):
                    yield (x,) + rest

        return rec(0)

    def terms(self, m, c, s):
        """yield (weight, a) for the recurrence of H(m,c,s); c != 0"""
        i0 = next(i for i, x in enumerate(c) if x)
        dstar = self.L[i0]
        if dstar % m or dstar // m > s:
            return
        load = dstar // m
        for a in self.subvectors(c, dstar):
            w = a[i0] * m
            for i, (ci, ai) in enumerate(zip(c, a)):
                w *= comb(ci - 1, ai - 1) if i == i0 else comb(ci, ai)
            if w == 0:
                continue
            below = tuple(
                x - (1 if i == i0 else 0) for i, x in enumerate(a)
            )
            w *= self.H(dstar, below, self.delta - 1)
            if w == 0:
                continue
            w *= self.H(
                m, tuple(x - y for x, y in zip(c, a)), s - load
            )
            if w:
                yield w, a

    def _H(self, m, c, s):
        if not any(c):
            return 1
        return sum(w for w, _ in self.terms(m, c, s))


def count_fixed(ct, delta):
    """number of labelled trees with max degree <= delta admitting
    a permutation of cycle type ct"""
    ct = {m: c for m, c in ct.items() if c}
    F = FixedTreeCounter(ct.keys(), delta)
    c = [ct[m] for m in F.L]
    if 1 in ct:
        c[F.idx[1]] -= 1
        return F.H(1, tuple(c), F.delta)
    if any(m % 2 for m in ct) or 2 not in ct:
        return 0
    c[F.idx[2]] -= 1
    return ct[2] * F.H(2, tuple(c), F.delta - 1)


# ------------------------------------------------------------ sampler
def uniform_fixed_tree_deg(pi, delta, rng=random):
    n = len(pi)
    cyc = cycles_of(pi)
    bylen = defaultdict(list)
    for cy in cyc:
        bylen[len(cy)].append(cy)
    F = FixedTreeCounter(bylen.keys(), delta)
    edges = []

    def hang(m, parent, pools, s):
        """pools: dict length -> list of cycles still to hang below
        `parent` (a cycle of length m)."""
        c = tuple(len(pools.get(d, ())) for d in F.L)
        if not any(c):
            return
        total = F.H(m, c, s)
        r = rng.randrange(total)
        for w, a in F.terms(m, c, s):
            if r < w:
                break
            r -= w
        i0 = next(i for i, x in enumerate(c) if x)
        dstar = F.L[i0]
        sub, rest = {}, {}
        for i, d in enumerate(F.L):
            lst = pools.get(d, [])
            if i == i0:
                z, others = lst[0], lst[1:]
                chosen = rng.sample(others, a[i] - 1)
                ch = set(map(id, chosen))
                sub[d] = [z] + chosen
                rest[d] = [x for x in others if id(x) not in ch]
            else:
                chosen = rng.sample(lst, a[i])
                ch = set(map(id, chosen))
                sub[d] = chosen
                rest[d] = [x for x in lst if id(x) not in ch]
        root = rng.choice(sub[dstar])
        sub[dstar] = [x for x in sub[dstar] if x is not root]
        # attach root cycle to parent:
        # representative root[0] -> uniform vertex of parent
        x, y = root[0], rng.choice(parent)
        for _ in range(dstar):
            edges.append((x, y))
            x, y = pi[x], pi[y]
        hang(dstar, root, sub, F.delta - 1)
        hang(m, parent, rest, s - dstar // m)

    pools = {d: list(v) for d, v in bylen.items()}
    if 1 in bylen:
        r = pools[1].pop(0)
        hang(1, r, pools, F.delta)
    else:
        if any(m % 2 for m in bylen) or 2 not in bylen:
            return None
        cstar = rng.choice(pools[2])
        pools[2] = [x for x in pools[2] if x is not cstar]
        edges.append((cstar[0], cstar[1]))
        hang(2, cstar, pools, F.delta - 1)
    assert len(edges) == n - 1
    return edges


def burnside_chain_deg(n, delta, steps, rng=random):
    edges = [
        (i, i + 1) for i in range(n - 1)
    ]  # a path has max degree 2
    adj = adj_from_edges(n, edges)
    for _ in range(steps):
        pi = uniform_automorphism(adj, rng)
        edges = uniform_fixed_tree_deg(pi, delta, rng)
        adj = adj_from_edges(n, edges)
        yield adj
