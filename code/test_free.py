import random, itertools
from collections import Counter
from bp_free import (
    adj_from_edges,
    uniform_automorphism,
    uniform_fixed_tree,
    canonical,
    burnside_chain,
)
from fixcount import fixcount, burnside_free_trees, partitions
from brute import perm_of_type
from scipy.stats import chisquare

rng = random.Random(1)


# 1. uniform automorphism: compare with brute-force automorphism group
def autgroup(adj):
    n = len(adj)
    E = {frozenset((u, v)) for u in range(n) for v in adj[u]}
    return [
        p
        for p in itertools.permutations(range(n))
        if all(frozenset((p[u], p[v])) in E for u, v in map(tuple, E))
    ]


for edges in [
    [
        (0, 1),
        (0, 2),
        (0, 3),
        (3, 4),
        (3, 5),
        (3, 6),
    ],  # bicentral, swappable halves
    [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)],  # spider
    [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
]:
    adj = adj_from_edges(7, edges)
    G = autgroup(adj)
    N = 20000 * len(G)
    cnt = Counter(
        tuple(uniform_automorphism(adj, rng)) for _ in range(N)
    )
    assert set(cnt) <= set(G) and len(cnt) == len(G)
    print(
        "aut |G|=%d  chi2 p=%.3f"
        % (len(G), chisquare(list(cnt.values())).pvalue)
    )

# 2. uniform sigma-invariant tree, every cycle type for n=7
n = 7

for p in partitions(n):
    pi = perm_of_type(p)
    f = fixcount(Counter(p))
    if f == 0:
        assert uniform_fixed_tree(pi, rng) is None
        continue
    N = max(2000, 300 * f) if f < 2000 else 0
    if N == 0:
        continue
    cnt = Counter()
    for _ in range(N):
        e = uniform_fixed_tree(pi, rng)
        T = frozenset(frozenset(x) for x in e)
        assert (
            frozenset(frozenset(pi[x] for x in ed) for ed in T) == T
        )
        assert len(canonical(adj_from_edges(n, e))) > 0
        cnt[T] += 1
    assert len(cnt) == f, (p, len(cnt), f)
    pv = chisquare(list(cnt.values())).pvalue if f > 1 else 1.0
    print("type %-16s F=%5d  chi2 p=%.3f" % (p, f, pv))

# 3. chain: stationary distribution uniform over unlabelled trees
#    (thinned: keep every 10th state)
for n, steps in [(8, 230000), (10, 530000)]:
    cnt = Counter(
        canonical(a)
        for i, a in enumerate(burnside_chain(n, steps, rng))
        if i % 10 == 9
    )
    assert len(cnt) == burnside_free_trees(n)
    print(
        "chain n=%d: %d trees seen, chi2 p=%.3f"
        % (n, len(cnt), chisquare(list(cnt.values())).pvalue)
    )
