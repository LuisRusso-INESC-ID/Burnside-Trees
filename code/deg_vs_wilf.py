import random, time, numpy as np, networkx as nx
from scipy.stats import ks_2samp
from bp_degree import burnside_chain_deg
from vs_wilf import stats_adj

n, delta, N = 40, 4, 1500
t = time.time()
acc = []
tried = 0
while len(acc) < N:
    for T in nx.random_unlabeled_tree(
        n, number_of_trees=2000, seed=len(acc) + tried
    ):
        tried += 1
        if max(d for _, d in T.degree()) <= delta:
            acc.append(
                stats_adj([list(T.neighbors(v)) for v in range(n)])
            )
            if len(acc) == N:
                break
tw = time.time() - t
ws = np.array(acc)
t = time.time()
bs = np.array(
    [
        stats_adj(a)
        for i, a in enumerate(
            burnside_chain_deg(n, delta, 50 + 2 * N, random.Random(9))
        )
        if i >= 50 and i % 2 == 0
    ]
)
tb = time.time() - t
print(
    "n=%d Delta=%d  rejection acceptance %.3f (%.1fs)   "
    "Burnside %d steps (%.1fs)"
    % (n, delta, N / tried, tw, 50 + 2 * N, tb)
)
for j, name in enumerate(["leaves", "maxdeg", "diameter"]):
    print(
        "%-9s exact mean %.3f | Burnside mean %.3f | KS p=%.3f"
        % (
            name,
            ws[:, j].mean(),
            bs[:, j].mean(),
            ks_2samp(ws[:, j], bs[:, j]).pvalue,
        )
    )
