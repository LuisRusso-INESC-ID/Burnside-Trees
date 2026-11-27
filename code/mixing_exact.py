"""Exact transition matrix of the lumped Burnside process on
unlabelled free trees (small n).

P(X -> Y) = sum_lambda q_X(lambda) * N_Y(lambda) / F(lambda)
  q_X(lambda) = fraction of Aut(X) with cycle type lambda
                (from the cycle index of Aut(X))
  N_Y(lambda) = # labellings of Y fixed by a given g of type lambda
              = |Aut(Y) cap lambda| z_lambda / |Aut(Y)|
  F(lambda)   = # labelled trees fixed by g
                (closed formula, or DP for bounded degree)
Cycle indices are computed recursively (plethysm with Z(S_k)).
"""

import sys
from fractions import Fraction
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import networkx as nx
from fixcount import fixcount, partitions, z
from bp_degree import count_fixed


# cycle index polynomials:
# dict {partition(tuple, sorted desc): Fraction}
def mul(A, B):
    C = defaultdict(Fraction)
    for a, x in A.items():
        for b, y in B.items():
            C[tuple(sorted(a + b, reverse=True))] += x * y
    return dict(C)


def scale_lengths(A, j):  # p_j[A]: x_i -> x_{ij}
    return {tuple(i * j for i in a): x for a, x in A.items()}


@lru_cache(maxsize=None)
def ZS(k):  # cycle index of S_k
    return {
        tuple(p): Fraction(1, z(Counter(p))) for p in partitions(k)
    }


def plethysm_S(k, A):
    res = defaultdict(Fraction)
    for lam, coef in ZS(k).items():
        term = {(): Fraction(1)}
        for j in lam:
            term = mul(term, scale_lengths(A, j))
        for a, x in term.items():
            res[a] += coef * x
    return dict(res)


def rooted_ci(T, r, p, memo):
    kids = [w for w in T[r] if w != p]
    sub = [(canon(T, w, r), w) for w in kids]
    groups = defaultdict(list)
    for c, w in sub:
        groups[c].append(w)
    Z = {(1,): Fraction(1)}
    for c, ws in groups.items():
        if c not in memo:
            memo[c] = rooted_ci(T, ws[0], r, memo)
        Z = mul(Z, plethysm_S(len(ws), memo[c]))
    return Z


def canon(T, r, p):
    return (
        "("
        + "".join(sorted(canon(T, w, r) for w in T[r] if w != p))
        + ")"
    )


def free_ci(T):
    c = nx.center(T)
    memo = {}
    if len(c) == 1:
        return rooted_ci(T, c[0], None, memo)
    u, v = c
    A, B = rooted_ci(T, u, v, memo), rooted_ci(T, v, u, memo)
    if canon(T, u, v) == canon(T, v, u):
        return plethysm_S(2, A)
    return mul(A, B)


def lumped_matrix(n, delta=None):
    trees = [
        T
        for T in nx.nonisomorphic_trees(n)
        if delta is None or max(d for _, d in T.degree()) <= delta
    ]
    lams = [tuple(p) for p in partitions(n)]
    li = {l: i for i, l in enumerate(lams)}
    Fl = np.array(
        [
            float(
                fixcount(Counter(l))
                if delta is None
                else count_fixed(Counter(l), delta)
            )
            for l in lams
        ]
    )
    zl = np.array([float(z(Counter(l))) for l in lams])
    Q = np.zeros((len(trees), len(lams)))
    for i, T in enumerate(trees):
        for a, x in free_ci(T).items():
            Q[i, li[a]] = float(x)
    # Q[i,l] = |Aut cap l| / |Aut| ;  N_Y(l) = Q[Y,l] * z_l
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(Fl[:, None] > 0, (Q * zl).T / Fl[:, None], 0.0)
    P = Q @ R
    return trees, P


def analyse(n, delta=None, tmax=30):
    trees, P = lumped_matrix(n, delta)
    N = len(trees)
    assert np.allclose(P.sum(1), 1), P.sum(1)
    assert np.allclose(
        P, P.T, atol=1e-12
    )  # reversible w.r.t. uniform => symmetric
    ev = np.sort(np.abs(np.linalg.eigvalsh(P)))[::-1]
    # worst-case TV distance to uniform
    D = np.eye(N)
    tv_worst, tmix = [], None
    for t in range(1, tmax + 1):
        D = D @ P
        tv = 0.5 * np.abs(D - 1.0 / N).sum(1)
        tv_worst.append(tv.max())
        if tmix is None and tv.max() <= 0.25:
            tmix = t
    star = max(
        range(N), key=lambda i: max(d for _, d in trees[i].degree())
    )
    path = min(
        range(N), key=lambda i: max(d for _, d in trees[i].degree())
    )
    return N, ev[1], tmix, tv_worst


if __name__ == "__main__":
    delta = None if len(sys.argv) < 3 else int(sys.argv[2])
    for n in range(4, int(sys.argv[1]) + 1):
        N, l2, tmix, tv = analyse(n, delta)
        print(
            "n=%2d trees=%5d  |lambda_2|=%.4f  t_mix(1/4)=%s  "
            "worst TV t=1..5: %s"
            % (n, N, l2, tmix, " ".join("%.3f" % x for x in tv[:5])),
            flush=True,
        )
