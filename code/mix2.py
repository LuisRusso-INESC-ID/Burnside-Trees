import sys, numpy as np, networkx as nx
from mixing_exact import lumped_matrix

delta = None if len(sys.argv) < 3 else int(sys.argv[2])
for n in range(
    int(sys.argv[1].split("-")[0]), int(sys.argv[1].split("-")[1]) + 1
):
    trees, P = lumped_matrix(n, delta)
    N = len(trees)
    ev = np.sort(np.linalg.eigvalsh(P))[::-1]
    D = np.eye(N)
    tmix = None
    t = 0
    while tmix is None:
        D = D @ P
        t += 1
        tv = 0.5 * np.abs(D - 1.0 / N).sum(1)
        if tv.max() <= 0.25:
            tmix = t
        if t == 1:
            tv1 = tv
    worst = int(np.argmax(tv1))
    T = trees[worst]
    desc = (
        "star"
        if max(d for _, d in T.degree()) == n - 1
        else (
            "path"
            if max(d for _, d in T.degree()) == 2
            else "maxdeg %d" % max(d for _, d in T.degree())
        )
    )
    print(
        "n=%2d trees=%5d lambda2=%.4f lambda_min=%.4f t_mix=%d "
        "worst start(t=1): %s TV1=%.3f"
        % (n, N, ev[1], ev[-1], tmix, desc, tv1.max()),
        flush=True,
    )
