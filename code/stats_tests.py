"""Statistical checks with independent samples (round 1 revision).

  python3 stats_tests.py uniform   chi-square uniformity
  python3 stats_tests.py exact     comparison with Wilf, n=300
  python3 stats_tests.py exact4    comparison with rejection, Delta=4
  python3 stats_tests.py tau       autocorrelation times, C chain
  python3 stats_tests.py tau4      autocorrelation times, Delta=4

Every Burnside sample is the final state of its own chain, with its
own seed, so the samples are independent; their distribution is
that of the chain after a fixed number of steps.
"""

import os, random, subprocess, sys
import numpy as np
import networkx as nx
from collections import Counter
from scipy.stats import chisquare, chi2_contingency
from bp_free import burnside_chain, canonical
from bp_degree import burnside_chain_deg
from vs_wilf import stats_adj
from timing import tau

NAMES = ["leaves", "maxdeg", "diameter"]


def last(gen):
    a = None
    for a in gen:
        pass
    return a


def chain_sample(n, delta, steps, seed):
    rng = random.Random(seed)
    if delta is None:
        return last(burnside_chain(n, steps, rng, start="star"))
    return last(burnside_chain_deg(n, delta, steps, rng))


def exact_distance(n, delta, steps):
    """Total variation distance to uniform after `steps` steps from
    the start used by chain_sample, from the exact lumped matrix."""
    from mixing_exact import lumped_matrix

    trees, P = lumped_matrix(n, delta)
    top = n - 1 if delta is None else 2
    i = next(
        k
        for k, T in enumerate(trees)
        if max(d for _, d in T.degree()) == top
    )
    v = np.zeros(len(trees))
    v[i] = 1.0
    for _ in range(steps):
        v = v @ P
    return 0.5 * np.abs(v - 1.0 / len(trees)).sum()


def uniform():
    steps, per = 30, 200
    for n, delta, K in [
        (8, None, 23),
        (10, None, 106),
        (10, 4, 75),
        (11, 3, 66),
    ]:
        cnt = Counter(
            canonical(chain_sample(n, delta, steps, s))
            for s in range(per * K)
        )
        assert len(cnt) == K
        print(
            "uniform n=%d Delta=%s: %d trees, %d chains of %d "
            "steps, chi2 p=%.3f, exact TV after %d steps %.1e"
            % (
                n,
                delta,
                K,
                per * K,
                steps,
                chisquare(list(cnt.values())).pvalue,
                steps,
                exact_distance(n, delta, steps),
            ),
            flush=True,
        )


def ks_perm(x, y, reps=10000, seed=0):
    """Two-sample KS statistic with a permutation p-value, which is
    exact for discrete data with ties."""
    vals = np.unique(np.concatenate([x, y]))
    pooled = np.searchsorted(vals, np.concatenate([x, y]))
    nx_, U = len(x), len(vals)

    def stat(lab):
        a = np.bincount(lab[:nx_], minlength=U).cumsum() / nx_
        b = np.bincount(lab[nx_:], minlength=U).cumsum() / (
            len(lab) - nx_
        )
        return np.abs(a - b).max()

    d0 = stat(pooled)
    rng = np.random.default_rng(seed)
    hits = sum(
        stat(rng.permutation(pooled)) >= d0 - 1e-12
        for _ in range(reps)
    )
    return d0, (hits + 1) / (reps + 1)


def chi2_homog(x, y):
    """Chi-square homogeneity test on the values, merging adjacent
    values until every expected count is at least 5."""
    vals = np.unique(np.concatenate([x, y]))
    cx = np.array([np.sum(x == v) for v in vals], float)
    cy = np.array([np.sum(y == v) for v in vals], float)
    bins, cur = [], [0.0, 0.0]
    for a, b in zip(cx, cy):
        cur = [cur[0] + a, cur[1] + b]
        tot = cur[0] + cur[1]
        if min(tot * len(x), tot * len(y)) / (len(x) + len(y)) >= 5:
            bins.append(cur)
            cur = [0.0, 0.0]
    if cur[0] + cur[1] > 0:
        if bins:
            bins[-1] = [bins[-1][0] + cur[0], bins[-1][1] + cur[1]]
        else:
            bins.append(cur)
    if len(bins) < 2:
        return 1.0
    return chi2_contingency(np.array(bins).T)[1]


def compare(label, ref, bur):
    for j, name in enumerate(NAMES):
        x, y = ref[:, j], bur[:, j]
        d, p = ks_perm(x, y)
        print(
            "%s %-9s exact %.2f +- %.2f | Burnside %.2f +- %.2f | "
            "KS D=%.3f perm p=%.3f | chi2 homog p=%.3f"
            % (
                label,
                name,
                x.mean(),
                x.std(ddof=1) / len(x) ** 0.5,
                y.mean(),
                y.std(ddof=1) / len(y) ** 0.5,
                d,
                p,
                chi2_homog(x, y),
            ),
            flush=True,
        )


def exact():
    n, N = 300, 2000
    W = nx.random_unlabeled_tree(n, number_of_trees=N, seed=1)
    ref = np.array(
        [
            stats_adj([list(T.neighbors(v)) for v in range(n)])
            for T in W
        ]
    )
    bur = np.array(
        [
            stats_adj(
                last(
                    burnside_chain(
                        n, 50, random.Random(10**6 + s), start="path"
                    )
                )
            )
            for s in range(N)
        ]
    )
    compare("free n=300", ref, bur)


def exact4():
    n, N, delta = 40, 1000, 4
    acc, seed = [], 0
    while len(acc) < N:
        for T in nx.random_unlabeled_tree(
            n, number_of_trees=500, seed=seed
        ):
            if (
                max(d for _, d in T.degree()) <= delta
                and len(acc) < N
            ):
                acc.append(
                    stats_adj(
                        [list(T.neighbors(v)) for v in range(n)]
                    )
                )
        seed += 1
    bur = np.array(
        [
            stats_adj(chain_sample(n, delta, 30, 2 * 10**6 + s))
            for s in range(N)
        ]
    )
    compare("Delta=4 n=40", np.array(acc), bur)


def c_taus(n, steps, seed):
    cdir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "c"
    )
    subprocess.run(
        ["make", "-C", cdir], check=True, capture_output=True
    )
    out = subprocess.run(
        [
            os.path.join(cdir, "burnside"),
            "chain",
            str(n),
            str(steps),
            str(seed),
            "path",
            "stats",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    xs = np.array(
        [list(map(int, ln.split())) for ln in out.split("\n")[:-1]]
    )[steps // 10 :]
    return [tau(xs[:, j]) for j in range(3)]


def summary(label, n, steps, rows):
    rows = np.array(rows)
    m, s = rows.mean(0), rows.std(0, ddof=1)
    mx = rows.max(1)
    print(
        "%s n=%d steps=%d burn-in=%d seeds=%d  tau max %.2f +- %.2f"
        "  (leaves %.2f +- %.2f, maxdeg %.2f +- %.2f, diameter "
        "%.2f +- %.2f)"
        % (
            label,
            n,
            steps,
            steps // 10,
            len(rows),
            mx.mean(),
            mx.std(ddof=1),
            m[0],
            s[0],
            m[1],
            s[1],
            m[2],
            s[2],
        ),
        flush=True,
    )


def taus():
    for n in (
        100,
        300,
        1000,
        3000,
        10000,
        30000,
        100000,
        300000,
        1000000,
    ):
        steps = 2000 if n <= 100000 else 1000
        summary(
            "C",
            n,
            steps,
            [c_taus(n, steps, seed) for seed in range(1, 6)],
        )


def taus4():
    for n, steps, seeds in [
        (20, 1000, 5),
        (40, 1000, 5),
        (60, 300, 5),
        (80, 200, 3),
        (100, 200, 3),
    ]:
        rows = []
        for seed in range(seeds):
            gen = burnside_chain_deg(n, 4, steps, random.Random(seed))
            xs = np.array([stats_adj(a) for a in gen])[steps // 10 :]
            rows.append([tau(xs[:, j]) for j in range(3)])
        summary("Delta=4", n, steps, rows)


if __name__ == "__main__":
    {
        "uniform": uniform,
        "exact": exact,
        "exact4": exact4,
        "tau": taus,
        "tau4": taus4,
    }[sys.argv[1]]()
