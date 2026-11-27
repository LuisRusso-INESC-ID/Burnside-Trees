"""Burnside process for uniform unlabelled free trees.

State: a labelled tree on {0..n-1} given as adjacency lists.
Step:  sigma <- uniform automorphism of T;
       T <- uniform labelled tree fixed by sigma.
"""

import random, heapq
from collections import defaultdict


# ----------------------------------------------------- tree utilities
def adj_from_edges(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def center(adj):
    n = len(adj)
    if n <= 2:
        return list(range(n))
    deg = [len(a) for a in adj]
    layer = [v for v in range(n) if deg[v] == 1]
    left = n
    while left > 2:
        left -= len(layer)
        nxt = []
        for v in layer:
            for w in adj[v]:
                deg[w] -= 1
                if deg[w] == 1:
                    nxt.append(w)
        layer = nxt
    return layer


def ahu_labels(adj, roots):
    """Canonical labels of rooted subtrees.
    roots: list of (root, parent_to_exclude).
    Returns label[v], parent[v]."""
    n = len(adj)
    parent = [-1] * n
    order = []
    for r, p in roots:
        parent[r] = p
        stack = [r]
        while stack:
            v = stack.pop()
            order.append(v)
            for w in adj[v]:
                if w != parent[v]:
                    parent[w] = v
                    stack.append(w)
    label = [0] * n
    table = {}
    for v in reversed(order):
        key = tuple(
            sorted(label[w] for w in adj[v] if w != parent[v])
        )
        label[v] = table.setdefault(key, len(table))
    return label, parent


# --------------------------------------- step 1: uniform automorphism
def uniform_automorphism(adj, rng=random):
    n = len(adj)
    if n == 1:
        return [0]
    c = center(adj)
    if len(c) == 1:
        r = c[0]
        label, parent = ahu_labels(adj, [(r, -1)])
        pairs = [(r, r)]
    else:
        u, v = c
        label, parent = ahu_labels(adj, [(u, v), (v, u)])
        if label[u] == label[v] and rng.random() < 0.5:
            pairs = [(u, v), (v, u)]
        else:
            pairs = [(u, u), (v, v)]
    pi = [-1] * n
    stack = pairs
    while stack:
        a, b = stack.pop()
        pi[a] = b
        ca, cb = defaultdict(list), defaultdict(list)
        for w in adj[a]:
            if w != parent[a]:
                ca[label[w]].append(w)
        for w in adj[b]:
            if w != parent[b]:
                cb[label[w]].append(w)
        for L, lst in ca.items():
            tgt = cb[L]
            rng.shuffle(tgt)
            stack.extend(zip(lst, tgt))
    return pi


# ------------------------------- step 2: uniform sigma-invariant tree
def cycles_of(pi):
    n = len(pi)
    seen = [False] * n
    cyc = []
    for i in range(n):
        if not seen[i]:
            c = []
            j = i
            while not seen[j]:
                seen[j] = True
                c.append(j)
                j = pi[j]
            cyc.append(c)
    return cyc


def weighted_forest(k, x, y, rng):
    """Uniform weighted rooted forest on nodes 1..k: root edges
    weight x, other edges weight y.  Returns parent[1..k] with 0
    meaning 'root'.  Via weighted Prufer codes on {0..k}.
    """
    if k == 0:
        return [None]
    if k == 1:
        return [None, 0]
    p0 = x / (x + k * y)
    seq = [
        0 if rng.random() < p0 else rng.randint(1, k)
        for _ in range(k - 1)
    ]
    m = k + 1
    deg = [1] * m
    for s in seq:
        deg[s] += 1
    leaves = [i for i in range(m) if deg[i] == 1]
    heapq.heapify(leaves)
    nb = [[] for _ in range(m)]
    for s in seq:
        leaf = heapq.heappop(leaves)
        nb[leaf].append(s)
        nb[s].append(leaf)
        deg[s] -= 1
        if deg[s] == 1:
            heapq.heappush(leaves, s)
    a, b = heapq.heappop(leaves), heapq.heappop(leaves)
    nb[a].append(b)
    nb[b].append(a)
    par = [None] * m
    par[0] = -1
    stack = [0]
    while stack:
        v = stack.pop()
        for w in nb[v]:
            if par[w] is None:
                par[w] = v
                stack.append(w)
    return par


def uniform_fixed_tree(pi, rng=random):
    """Uniform labelled free tree having pi as an automorphism
    (None if none exists)."""
    n = len(pi)
    cyc = cycles_of(pi)
    bylen = defaultdict(list)
    for c in cyc:
        bylen[len(c)].append(c)
    edges = []
    placed = defaultdict(
        list
    )  # length -> list of vertices already placed
    if bylen.get(1):
        root = bylen[1][0]
        placed[1].extend(root)
        rest1 = bylen[1][1:]
        levels = [(1, rest1)] + [
            (m, bylen[m]) for m in sorted(bylen) if m > 1
        ]
    else:
        if any(m % 2 for m in bylen) or not bylen.get(2):
            return None
        cstar = rng.choice(bylen[2])
        edges.append((cstar[0], cstar[1]))
        placed[2].extend(cstar)
        rest2 = [c for c in bylen[2] if c is not cstar]
        levels = [(2, rest2)] + [
            (m, bylen[m]) for m in sorted(bylen) if m > 2
        ]
    for m, nodes in levels:
        k = len(nodes)
        if k == 0:
            continue
        pool = [
            v for d, vs in placed.items() if m % d == 0 for v in vs
        ]  # lower levels only so far
        par = weighted_forest(k, len(pool), m, rng)
        for i, c in enumerate(nodes, start=1):
            if par[i] == 0:
                y = rng.choice(pool)
            else:
                y = rng.choice(nodes[par[i] - 1])
            x = c[0]
            for _ in range(m):
                edges.append((x, y))
                x, y = pi[x], pi[y]
        for c in nodes:
            placed[m].extend(c)
    assert len(edges) == n - 1
    return edges


# --------------------------------------------- canonical form & chain
def canonical(adj):
    c = center(adj)
    if len(c) == 1:
        label, _ = ahu_labels(adj, [(c[0], -1)])
        return enc(adj, c[0], -1)
    u, v = c
    a, b = enc(adj, u, v), enc(adj, v, u)
    return "E" + min(a, b) + max(a, b)


def enc(adj, r, p):
    # iterative-safe for moderate n: recursion
    import sys

    sys.setrecursionlimit(100000)

    def go(v, par):
        return (
            "("
            + "".join(sorted(go(w, v) for w in adj[v] if w != par))
            + ")"
        )

    return go(r, p)


def burnside_chain(n, steps, rng=random, start="star"):
    if start == "star":
        edges = [(0, i) for i in range(1, n)]
    else:
        edges = [(i, i + 1) for i in range(n - 1)]
    adj = adj_from_edges(n, edges)
    for _ in range(steps):
        pi = uniform_automorphism(adj, rng)
        edges = uniform_fixed_tree(pi, rng)
        adj = adj_from_edges(n, edges)
        yield adj
