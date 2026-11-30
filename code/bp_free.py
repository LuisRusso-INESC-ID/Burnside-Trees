"""Burnside process for uniform unlabelled free trees.

State: a labelled tree on {0..n-1} given as adjacency lists.
Step:  sigma <- uniform automorphism of T;
       T <- uniform labelled tree fixed by sigma.
"""

import random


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


def bfs_levels(adj, roots):
    parent = [-1] * len(adj)
    level = []
    for r, p in roots:
        parent[r] = p
        level.append(r)
    levels = []
    while level:
        levels.append(level)
        nxt = []
        for v in level:
            for w in adj[v]:
                if w != parent[v]:
                    parent[w] = v
                    nxt.append(w)
        level = nxt
    return levels, parent


def refine(level, kids, label, bucket):
    """Give equal labels exactly to vertices of `level` whose
    children have equal label sequences: split classes by the j-th
    child label, for j = 0, 1, ...  Linear in the level size plus
    the number of children."""
    classes, count, j = [level], 0, 0
    while classes:
        nxt = []
        for cl in classes:
            touched, done = [], False
            for v in cl:
                if len(kids[v]) == j:
                    label[v], done = count, True
                    continue
                s = label[kids[v][j]]
                if bucket[s] is None:
                    bucket[s] = []
                    touched.append(s)
                bucket[s].append(v)
            if done:
                count += 1
            for s in touched:
                nxt.append(bucket[s])
                bucket[s] = None
        classes, j = nxt, j + 1
    return count


def ahu_labels(adj, roots):
    """Labels of rooted subtrees, equal exactly for isomorphic
    subtrees at the same depth, in linear time (Aho, Hopcroft and
    Ullman).  roots: list of (root, parent_to_exclude).  Returns
    label[v], parent[v] and the children of v sorted by label."""
    n = len(adj)
    levels, parent = bfs_levels(adj, roots)
    label, kids = [0] * n, [[] for _ in range(n)]
    bucket, count = [None] * n, 0
    for i in range(len(levels) - 1, -1, -1):
        if i + 1 < len(levels):
            byl = [[] for _ in range(count)]
            for w in levels[i + 1]:
                byl[label[w]].append(w)
            for b in byl:
                for w in b:
                    kids[parent[w]].append(w)
        count = refine(levels[i], kids, label, bucket)
    return label, parent, kids


# --------------------------------------- step 1: uniform automorphism
def uniform_automorphism(adj, rng=random):
    n = len(adj)
    if n == 1:
        return [0]
    c = center(adj)
    if len(c) == 1:
        r = c[0]
        label, _, kids = ahu_labels(adj, [(r, -1)])
        pairs = [(r, r)]
    else:
        u, v = c
        label, _, kids = ahu_labels(adj, [(u, v), (v, u)])
        if label[u] == label[v] and rng.random() < 0.5:
            pairs = [(u, v), (v, u)]
        else:
            pairs = [(u, u), (v, v)]
    pi = [-1] * n
    stack = pairs
    while stack:
        a, b = stack.pop()
        pi[a] = b
        ka, kb = kids[a], kids[b]
        i = 0
        while i < len(ka):
            j = i + 1
            while j < len(ka) and label[ka[j]] == label[ka[i]]:
                j += 1
            tgt = kb[i:j]
            rng.shuffle(tgt)
            stack.extend(zip(ka[i:j], tgt))
            i = j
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


def prufer_decode(seq, m):
    """Tree on {0..m-1} with Prufer code seq, in linear time: the
    pointer to the smallest leaf only moves forward, and a vertex
    that becomes a leaf below the pointer is used at once."""
    deg = [1] * m
    for s in seq:
        deg[s] += 1
    nb = [[] for _ in range(m)]
    ptr = deg.index(1)
    leaf = ptr
    for s in seq:
        nb[leaf].append(s)
        nb[s].append(leaf)
        deg[s] -= 1
        if deg[s] == 1 and s < ptr:
            leaf = s
            continue
        ptr += 1
        while deg[ptr] != 1:
            ptr += 1
        leaf = ptr
    nb[leaf].append(m - 1)
    nb[m - 1].append(leaf)
    return nb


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
    nb = prufer_decode(seq, m)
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
    bylen = [[] for _ in range(n + 1)]
    for c in cycles_of(pi):
        bylen[len(c)].append(c)
    lengths = [m for m in range(1, n + 1) if bylen[m]]
    edges = []
    if bylen[1]:
        first, seed = 1, bylen[1][0]
        nodes = bylen[1][1:]
    else:
        if any(m % 2 for m in lengths) or not bylen[2]:
            return None
        first = 2
        i = rng.randrange(len(bylen[2]))
        seed = bylen[2][i]
        edges.append((seed[0], seed[1]))
        nodes = bylen[2][:i] + bylen[2][i + 1 :]
    hang(
        nodes,
        first,
        len(seed),
        lambda: rng.choice(seed),
        pi,
        edges,
        rng,
    )
    flat = {first: [v for c in bylen[first] for v in c]}
    for m in lengths:
        if m <= first:
            continue
        divs = [d for d in flat if m % d == 0]
        t = sum(len(flat[d]) for d in divs)
        hang(
            bylen[m],
            m,
            t,
            pool_draw(divs, flat, t, rng),
            pi,
            edges,
            rng,
        )
        flat[m] = [v for c in bylen[m] for v in c]
    assert len(edges) == n - 1
    return edges


def pool_draw(divs, flat, t, rng):
    """Uniform vertex among the t vertices of cycles whose length is
    in divs; a draw scans at most tau(m) <= m lengths."""

    def draw():
        r = rng.randrange(t)
        for d in divs:
            if r < len(flat[d]):
                return flat[d][r]
            r -= len(flat[d])

    return draw


def hang(nodes, m, t, draw, pi, edges, rng):
    """Hang the m-cycles in nodes as a weighted forest below a pool
    of t vertices (draw() picks one), and copy edges along pi."""
    k = len(nodes)
    if k == 0:
        return
    par = weighted_forest(k, t, m, rng)
    for i, c in enumerate(nodes, start=1):
        y = draw() if par[i] == 0 else rng.choice(nodes[par[i] - 1])
        x = c[0]
        for _ in range(m):
            edges.append((x, y))
            x, y = pi[x], pi[y]


# --------------------------------------------- canonical form & chain
def canonical(adj):
    c = center(adj)
    if len(c) == 1:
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
