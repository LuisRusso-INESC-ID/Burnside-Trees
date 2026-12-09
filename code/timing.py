"""Running times of the Burnside chains and of exact samplers.

  python3 timing.py [r]        run every comparison, seed r
  python3 timing.py one M n r  one measurement, printed as JSON
  python3 timing.py summary F...  mean +- sd over log files F

Runs with r > 0 skip the sizes that exceeded the cap for r = 0.

Methods M: wilf (NetworkX, free trees), bp (Burnside, free trees),
bpc (Burnside in C, free trees), exact4 (recursive method,
Delta=4), reject4 (Wilf + rejection, Delta=4), bp4 (Burnside,
Delta=4).  Each measurement runs in its own process under a time
cap.
"""

import json, random, subprocess, sys, time
import numpy as np

CAP = 900
SEED = 0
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
    nx.random_unlabeled_tree(n, seed=1 + 10 * SEED)
    first = time.time() - t
    k = 1000 if n <= 1000 else 200
    t = time.time()
    nx.random_unlabeled_tree(
        n, number_of_trees=k + 1, seed=2 + 10 * SEED
    )
    each = (time.time() - t - first) / k
    return {"first": first, "each": each}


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
        [exe, "chain", str(n), str(steps), str(1 + 2 * SEED)]
        + ["path", "none"],
        capture_output=True,
        text=True,
        check=True,
    ).stderr
    step = float(err.split("per_step")[1])
    out = subprocess.run(
        [exe, "chain", str(n), str(steps), str(2 + 2 * SEED)]
        + ["path", "stats"],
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
            n, number_of_trees=200, seed=tried + 10**7 * SEED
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
            [sys.executable, __file__, "one", method, str(n)]
            + [str(SEED)],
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


def summary(files):
    runs = {}
    for f in files:
        for ln in open(f):
            m, n, r = ln.split(" ", 2)
            if m in METHODS and r.strip() != "null":
                runs.setdefault((m, int(n)), []).append(json.loads(r))
    for (m, n), rs in runs.items():
        keys = [
            k for k, v in rs[0].items() if not isinstance(v, list)
        ]
        cols = []
        for k in keys:
            v = np.array([r[k] for r in rs], float)
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            cols.append("%s %.4g +- %.2g" % (k, v.mean(), sd))
        print(m, n, "runs=%d" % len(rs), " | ".join(cols))


def main(seed):
    global SEED, RNG
    SEED, RNG = seed, random.Random(1 + seed)
    first = seed == 0
    free = (100, 300, 1000, 3000, 10000, 30000, 100000)
    deg = (20, 40, 60, 80, 100, 200, 500, 1000, 2000)
    sweep("bpc", free + (300000, 1000000))
    sweep("bp", free)
    sweep("wilf", free if first else free[:4])
    sweep("exact4", deg)
    sweep("bp4", deg if first else deg[:5])
    sweep("reject4", deg[:5])


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        SEED = int(sys.argv[4])
        RNG = random.Random(1 + SEED)
        print(json.dumps(METHODS[sys.argv[2]](int(sys.argv[3]))))
        sys.exit()
    if sys.argv[1:2] == ["summary"]:
        summary(sys.argv[2:])
        sys.exit()
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
