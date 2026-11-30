"""Checks of the C implementation (../c/burnside), as in
test_free.py: uniform automorphisms, uniform invariant trees, a
uniform chain, and agreement with Wilf's exact sampler."""

import itertools, os, subprocess
from collections import Counter
import networkx as nx
import numpy as np
from scipy.stats import chisquare, ks_2samp
from bp_free import adj_from_edges, canonical
from fixcount import fixcount, burnside_free_trees, partitions
from brute import perm_of_type
from vs_wilf import stats_adj

HERE = os.path.dirname(os.path.abspath(__file__))
CDIR = os.path.join(HERE, "..", "c")
BIN = os.path.join(CDIR, "burnside")
subprocess.run(["make", "-C", CDIR], check=True, capture_output=True)


def run(args, inp=""):
    out = subprocess.run(
        [BIN] + list(map(str, args)),
        input=inp,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split("\n")[:-1]


def edges_of(line):
    a = list(map(int, line.split()))
    return list(zip(a[::2], a[1::2]))


def autgroup(n, edges):
    E = {frozenset(e) for e in edges}
    return [
        p
        for p in itertools.permutations(range(n))
        if all(frozenset((p[u], p[v])) in E for u, v in edges)
    ]


# 1. uniform automorphism
for edges in [
    [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (3, 6)],
    [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)],
    [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
]:
    G = set(autgroup(7, edges))
    inp = "7\n" + "\n".join("%d %d" % e for e in edges) + "\n"
    cnt = Counter(
        tuple(map(int, ln.split()))
        for ln in run(["aut", 20000 * len(G), 1], inp)
    )
    assert set(cnt) == G
    print(
        "aut |G|=%d  chi2 p=%.3f"
        % (len(G), chisquare(list(cnt.values())).pvalue)
    )

# 2. uniform invariant tree, every cycle type for n=7
n = 7
for p in partitions(n):
    pi = perm_of_type(p)
    f = fixcount(Counter(p))
    inp = "%d\n%s\n" % (n, " ".join(map(str, pi)))
    if f == 0:
        assert run(["fix", 1, 2], inp) == ["none"]
        continue
    if f >= 2000:
        continue
    cnt = Counter()
    for ln in run(["fix", max(2000, 300 * f), 2], inp):
        T = frozenset(frozenset(e) for e in edges_of(ln))
        assert frozenset(frozenset(pi[x] for x in e) for e in T) == T
        cnt[T] += 1
    assert len(cnt) == f, (p, len(cnt), f)
    pv = chisquare(list(cnt.values())).pvalue if f > 1 else 1.0
    print("type %-16s F=%5d  chi2 p=%.3f" % (p, f, pv))

# 3. chain uniform over unlabelled trees (keep every 10th state)
for n, steps in [(8, 230000), (10, 530000)]:
    lines = run(["chain", n, steps, 3, "star", "edges"])
    cnt = Counter(
        canonical(adj_from_edges(n, edges_of(ln)))
        for i, ln in enumerate(lines)
        if i % 10 == 9
    )
    assert len(cnt) == burnside_free_trees(n)
    print(
        "chain n=%d: %d trees, chi2 p=%.3f"
        % (n, len(cnt), chisquare(list(cnt.values())).pvalue)
    )

# 4. agreement with Wilf's exact sampler, n=300
n, N = 300, 2000
W = nx.random_unlabeled_tree(n, number_of_trees=N, seed=1)
ws = np.array(
    [stats_adj([list(T.neighbors(v)) for v in range(n)]) for T in W]
)
st = run(["chain", n, 100 + 2 * N, 4, "path", "stats"])
bs = np.array(
    [
        list(map(int, ln.split()))
        for i, ln in enumerate(st)
        if i >= 100 and i % 2 == 0
    ]
)
for j, name in enumerate(["leaves", "maxdeg", "diameter"]):
    print(
        "%-9s Wilf %.2f | C chain %.2f | KS p=%.3f"
        % (
            name,
            ws[:, j].mean(),
            bs[:, j].mean(),
            ks_2samp(ws[:, j], bs[:, j]).pvalue,
        )
    )
