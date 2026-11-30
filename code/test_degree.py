import random, itertools
from collections import Counter
from fractions import Fraction
import networkx as nx
from scipy.stats import chisquare
from fixcount import fixcount, partitions, z
from bp_degree import count_fixed, burnside_chain_deg
from bp_free import canonical
from brute import perm_of_type, prufer_decode
from exact_degree import Counter as ExactCounter, Sampler

# (a) unbounded degree reproduces the closed formula
for n in range(1, 15):
    for p in partitions(n):
        assert count_fixed(Counter(p), None) == fixcount(
            Counter(p)
        ), p
print("(a) DP with Delta=inf == closed formula, n<=14")

# (c) brute force per cycle type with degree bound, n<=7
for n in range(2, 8):
    trees = [
        prufer_decode(s, n)
        for s in itertools.product(range(n), repeat=n - 2)
    ]
    for delta in (2, 3, 4):
        for p in partitions(n):
            s = perm_of_type(p)
            cnt = 0
            for T in trees:
                deg = Counter(v for e in T for v in e)
                if (
                    max(deg.values()) <= delta
                    and frozenset(
                        frozenset(s[x] for x in e) for e in T
                    )
                    == T
                ):
                    cnt += 1
            assert cnt == count_fixed(Counter(p), delta), (
                n,
                delta,
                p,
            )
print("(c) brute force per cycle type ok, n<=7, Delta=2,3,4")


# (b) Burnside sums vs direct enumeration of unlabelled trees
def burnside(n, delta):
    t = sum(
        Fraction(count_fixed(Counter(p), delta), z(Counter(p)))
        for p in partitions(n)
    )
    assert t.denominator == 1
    return int(t)


for delta in (3, 4):
    bs = [burnside(n, delta) for n in range(1, 21)]
    direct = [
        (
            sum(
                1
                for T in nx.nonisomorphic_trees(n)
                if max(d for _, d in T.degree()) <= delta
            )
            if n > 1
            else 1
        )
        for n in range(1, 17)
    ]
    assert bs[:16] == direct, (bs, direct)
    print("(b) Delta=%d Burnside sums n=1..20:" % delta, bs)

# (d) chain uniformity for alkane skeletons (Delta=4) n=10
#     and Delta=3 n=11
rng = random.Random(5)
for n, delta in [(10, 4), (11, 3)]:
    target = burnside(n, delta)
    cnt = Counter(
        canonical(a)
        for i, a in enumerate(
            burnside_chain_deg(n, delta, 10 * 2000 * target, rng)
        )
        if i % 10 == 9
    )
    assert len(cnt) == target
    v = list(cnt.values())
    print(
        "(d) chain n=%d Delta=%d: %d trees, min %d max %d, "
        "chi2 p=%.3f"
        % (n, delta, len(cnt), min(v), max(v), chisquare(v).pvalue)
    )

# (e) exact recursive sampler: counts agree with the Burnside sums,
#     and samples are uniform
for delta in (3, 4):
    K = ExactCounter(16, delta)
    for n in range(1, 17):
        assert sum(K.free(n)) == burnside(n, delta), (n, delta)
print("(e) exact counts == Burnside sums, n<=16, Delta=3,4")
for n, delta in [(10, 4), (11, 3)]:
    smp = Sampler(n, delta, random.Random(7))
    target = burnside(n, delta)
    cnt = Counter(canonical(smp.tree(n)) for _ in range(300 * target))
    assert len(cnt) == target
    print(
        "(e) exact n=%d Delta=%d: %d trees, chi2 p=%.3f"
        % (n, delta, len(cnt), chisquare(list(cnt.values())).pvalue)
    )
