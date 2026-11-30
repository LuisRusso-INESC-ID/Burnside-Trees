"""Running times of the Burnside chains and of exact samplers.

  python3 timing.py            run every comparison
  python3 timing.py one M n    one measurement, printed as JSON

Methods M: wilf (NetworkX, free trees), bp (Burnside, free trees),
bpc (Burnside in C, free trees), exact4 (recursive method,
Delta=4), reject4 (Wilf + rejection, Delta=4), bp4 (Burnside,
Delta=4).  Each measurement runs in its own process under a time
cap.
"""

import json, random, subprocess, sys, time
import numpy as np

CAP = 900
RNG = random.Random(1)


def stats(adj):
    from vs_wilf import stats_adj

    return stats_adj(adj)


def tau(x):
    x = np.asarray(x, float) - np.mean(x)
    if not x.any():
        return 1.0
    f = np.fft.rfft(x, 2 * len(x))
    acf = np.fft.irfft(f * np.conj(f))[: len(x)]
    acf /= acf[0]
    t = 1.0
    for k in range(1, len(x)):
        t += 2 * acf[k]
        if k >= 5 * t:
            break
    return t


def wilf(n):
    import networkx as nx

    t = time.time()
    nx.random_unlabeled_tree(n, seed=1)
    first = time.time() - t
    t = time.time()
    nx.random_unlabeled_tree(n, number_of_trees=11, seed=2)
    each = (time.time() - t - first) / 10
    return {"first": first, "each": max(each, 0.0)}


def chain_cost(gen, steps):
    t, xs = time.time(), []
    for a in gen:
        xs.append(stats(a))
    step = (time.time() - t) / steps
    xs = np.array(xs[steps // 10 :])
    taus = [tau(xs[:, j]) for j in range(xs.shape[1])]
    return {"step": step, "tau": max(taus), "taus": taus}


def bp(n):
    from bp_free import burnside_chain

    steps = 2000 if n <= 3000 else 300
    return chain_cost(
        burnside_chain(n, steps, RNG, start="path"), steps
    )


def bpc(n):
    import os

    cdir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "c"
    )
    subprocess.run(
        ["make", "-C", cdir], check=True, capture_output=True
    )
    exe = os.path.join(cdir, "burnside")
    steps = 2000 if n <= 100000 else 300
    err = subprocess.run(
        [exe, "chain", str(n), str(steps), "1", "path", "none"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    step = float(err.split("per_step")[1])
    out = subprocess.run(
        [exe, "chain", str(n), str(steps), "2", "path", "stats"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    xs = np.array(
        [list(map(int, ln.split())) for ln in out.split("\n")[:-1]]
    )[steps // 10 :]
    taus = [tau(xs[:, j]) for j in range(xs.shape[1])]
    return {"step": step, "tau": max(taus), "taus": taus}


def bp4(n):
    from bp_degree import burnside_chain_deg

    steps = 1000 if n <= 40 else 200
    return chain_cost(burnside_chain_deg(n, 4, steps, RNG), steps)


def exact4(n):
    from exact_degree import Sampler

    t = time.time()
    smp = Sampler(n, 4, RNG)
    smp.C.root_series(n)
    pre = time.time() - t
    t = time.time()
    for _ in range(20):
        smp.tree(n)
    return {"first": pre, "each": (time.time() - t) / 20}


def reject4(n):
    import networkx as nx

    t, tried, got = time.time(), 0, 0
    while got < 20 and time.time() - t < CAP / 2:
        for T in nx.random_unlabeled_tree(
            n, number_of_trees=200, seed=tried
        ):
            tried += 1
            if max(d for _, d in T.degree()) <= 4:
                got += 1
    each = (time.time() - t) / got if got else None
    return {"acc": got / tried, "each": each}


METHODS = {
    "wilf": wilf,
    "bp": bp,
    "bpc": bpc,
    "bp4": bp4,
    "exact4": exact4,
    "reject4": reject4,
}


def one(method, n):
    try:
        out = subprocess.run(
            [sys.executable, __file__, "one", method, str(n)],
            capture_output=True,
            text=True,
            timeout=CAP,
        )
        return json.loads(out.stdout)
    except subprocess.TimeoutExpired:
        return None


def sweep(method, sizes):
    for n in sizes:
        r = one(method, n)
        print(method, n, json.dumps(r), flush=True)
        if r is None:
            return


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        print(json.dumps(METHODS[sys.argv[2]](int(sys.argv[3]))))
        sys.exit()
    free = (100, 300, 1000, 3000, 10000, 30000, 100000)
    sweep("bpc", free + (300000, 1000000))
    sweep("bp", free)
    sweep("wilf", free)
    deg = (20, 40, 60, 80, 100, 200, 500, 1000, 2000)
    sweep("exact4", deg)
    sweep("bp4", deg)
    sweep("reject4", deg[:5])
