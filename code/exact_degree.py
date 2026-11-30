"""Exact uniform sampler for unlabelled free trees with max degree
<= Delta: the recursive method of Polya and Otter.

Branches are rooted trees whose vertices have at most Delta-1
children.  A multiset of m branches is counted by the cycle index of
S_m, and sampled uniformly by drawing a uniform pair (sigma, sequence
fixed by sigma).  A free tree is rooted at its centroid, or at its
bicentroid edge, which makes the decomposition unique.
"""

import random, sys
from math import factorial

sys.setrecursionlimit(1000000)


def partitions(m, top=None):
    top = m if top is None else top
    if m == 0:
        yield ()
        return
    for k in range(min(m, top), 0, -1):
        for rest in partitions(m - k, k):
            yield (k,) + rest


def z(lam):
    out = 1
    for k in set(lam):
        c = lam.count(k)
        out *= k**c * factorial(c)
    return out


def coef(t, keys, P, key, s):
    if not key:
        return 1 if s == 0 else 0
    l, rest = key[0], key[1:]
    return sum(
        t[a] * P[rest][s - l * a]
        for a in range(1, s // l + 1)
        if t[a]
    )


class Counter:
    def __init__(self, n, delta):
        self.n, self.delta = n, delta
        self.lams = [
            lam for m in range(delta + 1) for lam in partitions(m)
        ]
        self.keys = sorted(
            {
                lam[i:]
                for lam in self.lams
                for i in range(len(lam) + 1)
            },
            key=len,
        )
        self.t = [0] * (n + 1)
        self.P = {k: [0] * (n + 1) for k in self.keys}
        self.P[()][0] = 1
        for j in range(1, n + 1):
            self.t[j] = self.branches(j)
            for k in self.keys[1:]:
                self.P[k][j] = coef(self.t, self.keys, self.P, k, j)
        self.root = {}

    def weights(self, P, s, mmax):
        f = factorial(self.delta)
        return [
            (lam, f // z(lam) * P[lam][s])
            for lam in self.lams
            if sum(lam) <= mmax
        ]

    def branches(self, j):
        w = self.weights(self.P, j - 1, self.delta - 1)
        return sum(x for _, x in w) // factorial(self.delta)

    def root_series(self, n):
        if n in self.root:
            return self.root[n]
        h = (n - 1) // 2
        t = [x if a <= h else 0 for a, x in enumerate(self.t)]
        P = {k: [0] * n for k in self.keys}
        P[()][0] = 1
        for s in range(1, n):
            for k in self.keys[1:]:
                P[k][s] = coef(t, self.keys, P, k, s)
        self.root[n] = (t, P)
        return t, P

    def free(self, n):
        _, P = self.root_series(n)
        w = self.weights(P, n - 1, self.delta)
        uni = sum(x for _, x in w) // factorial(self.delta)
        bi = 0
        if n % 2 == 0:
            b = self.t[n // 2]
            bi = b * (b + 1) // 2
        return uni, bi


def pick(weights, rng):
    r = rng.randrange(sum(x for _, x in weights))
    for item, x in weights:
        if r < x:
            return item
        r -= x
    raise AssertionError


class Sampler:
    def __init__(self, n, delta, rng=random):
        self.C = Counter(n, delta)
        self.rng = rng

    def branch(self, j):
        C = self.C
        return self.multiset(C.t, C.P, j - 1, C.delta - 1)

    def multiset(self, t, P, s, mmax):
        lam = pick(self.C.weights(P, s, mmax), self.rng)
        kids = []
        for i, l in enumerate(lam):
            rest = lam[i + 1 :]
            w = [
                (a, t[a] * P[rest][s - l * a])
                for a in range(1, s // l + 1)
            ]
            a = pick([(a, x) for a, x in w if x], self.rng)
            shape = self.branch(a)
            kids += [shape] * l
            s -= l * a
        return tuple(kids)

    def shape(self, n):
        C = self.C
        uni, bi = C.free(n)
        if self.rng.randrange(uni + bi) < bi:
            b = C.t[n // 2]
            x = self.branch(n // 2)
            y = x if self.rng.randrange(b * b + b) < b else None
            y = y if y is not None else self.branch(n // 2)
            return ("edge", x, y)
        t, P = C.root_series(n)
        return ("vertex", self.multiset(t, P, n - 1, C.delta))

    def tree(self, n):
        adj = [[] for _ in range(n)]
        nxt = [0]

        def place(kids, parent):
            v = nxt[0]
            nxt[0] += 1
            if parent is not None:
                adj[v].append(parent)
                adj[parent].append(v)
            for k in kids:
                place(k, v)
            return v

        s = self.shape(n)
        if s[0] == "vertex":
            place(s[1], None)
        else:
            u, v = place(s[1], None), place(s[2], None)
            adj[u].append(v)
            adj[v].append(u)
        return adj
