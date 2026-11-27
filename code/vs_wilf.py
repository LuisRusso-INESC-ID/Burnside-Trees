import random, time
import networkx as nx, numpy as np
from scipy.stats import ks_2samp
from bp_free import burnside_chain


def stats_adj(adj):
    n = len(adj)
    leaves = sum(1 for a in adj if len(a) == 1)
    maxdeg = max(len(a) for a in adj)

    # diameter by double BFS
    def bfs(s):
        d = [-1] * n
        d[s] = 0
        q = [s]
        for v in q:
            for w in adj[v]:
                if d[w] < 0:
                    d[w] = d[v] + 1
                    q.append(w)
        far = max(range(n), key=lambda i: d[i])
        return far, d[far]

    a, _ = bfs(0)
    _, diam = bfs(a)
    return leaves, maxdeg, diam


if __name__ == "__main__":
    n, N = 300, 2000
    t = time.time()
    W = nx.random_unlabeled_tree(n, number_of_trees=N, seed=1)
    tw = time.time() - t
    ws = np.array(
        [
            stats_adj([list(T.neighbors(v)) for v in range(n)])
            for T in W
        ]
    )
    rng = random.Random(2)
    t = time.time()
    bs = []
    for i, adj in enumerate(
        burnside_chain(n, 100 + 2 * N, rng, start="path")
    ):
        if i >= 100 and i % 2 == 0:
            bs.append(stats_adj(adj))
    tb = time.time() - t
    bs = np.array(bs)
    print(
        "n=%d  Wilf %d trees %.1fs   Burnside %d steps %.1fs"
        % (n, N, tw, 100 + 2 * N, tb)
    )
    for j, name in enumerate(["leaves", "maxdeg", "diameter"]):
        print(
            "%-9s Wilf mean %.2f sd %.2f | "
            "Burnside mean %.2f sd %.2f | KS p=%.3f"
            % (
                name,
                ws[:, j].mean(),
                ws[:, j].std(),
                bs[:, j].mean(),
                bs[:, j].std(),
                ks_2samp(ws[:, j], bs[:, j]).pvalue,
            )
        )
    # lag-1 autocorrelation of the statistics along the chain
    # (every step)
    seq = np.array(
        [
            stats_adj(a)
            for a in burnside_chain(n, 3000, random.Random(3))
        ][100:]
    )
    for j, name in enumerate(["leaves", "maxdeg", "diameter"]):
        x = seq[:, j] - seq[:, j].mean()
        print(
            "autocorr %-9s lag1 %.3f lag2 %.3f lag5 %.3f"
            % (
                name,
                *(
                    np.dot(x[:-k], x[k:]) / np.dot(x, x)
                    for k in (1, 2, 5)
                ),
            )
        )
