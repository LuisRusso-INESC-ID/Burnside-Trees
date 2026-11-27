"""Brute-force check of fixcount: enumerate all labelled trees via
Prufer codes."""

import itertools, sys
from collections import Counter
from fixcount import fixcount, partitions


def prufer_decode(seq, n):
    deg = [1] * n
    for x in seq:
        deg[x] += 1
    edges = []
    import heapq

    leaves = [i for i in range(n) if deg[i] == 1]
    heapq.heapify(leaves)
    for x in seq:
        leaf = heapq.heappop(leaves)
        edges.append((leaf, x))
        deg[x] -= 1
        if deg[x] == 1:
            heapq.heappush(leaves, x)
    u, v = heapq.heappop(leaves), heapq.heappop(leaves)
    edges.append((u, v))
    return frozenset(frozenset(e) for e in edges)


def perm_of_type(p):
    sigma, i = [], 0
    for k in p:
        cyc = list(range(i, i + k))
        sigma += [None] * k
        for j in range(k):
            sigma[cyc[j]] = cyc[(j + 1) % k]
        i += k
    return sigma


def check(n):
    trees = (
        [
            prufer_decode(s, n)
            for s in itertools.product(range(n), repeat=n - 2)
        ]
        if n >= 2
        else []
    )
    for p in partitions(n):
        s = perm_of_type(p)
        cnt = sum(
            1
            for T in trees
            if frozenset(frozenset(s[x] for x in e) for e in T) == T
        )
        f = fixcount(Counter(p))
        assert cnt == f, (n, p, cnt, f)
    print(
        "n=%d ok (%d cycle types, %d trees)"
        % (n, len(list(partitions(n))), len(trees))
    )


if __name__ == "__main__":
    for n in range(2, int(sys.argv[1]) + 1):
        check(n)
