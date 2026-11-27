"""Number of labelled free trees on [n] that admit a given
permutation as an automorphism.

The count depends only on the cycle type c = {m: c_m} of sigma.
  s_m = sum_{d | m} d c_d,   t_m = s_m - m c_m
  (t_m: weight of parents strictly below level m)
  c_1 >= 1 : F = c_1^(c_1-2) * prod_{m>=2, c_m>0} t_m s_m^(c_m-1)
  c_1 == 0 : F = 0 unless every cycle is even and c_2 >= 1, then
             F = (2 c_2)^(c_2-1) * prod_{m>=4, c_m>0} t_m s_m^(c_m-1)
"""

from fractions import Fraction
from math import factorial, prod
from collections import Counter


def fixcount(ct):
    ct = {m: c for m, c in ct.items() if c > 0}
    c1 = ct.get(1, 0)
    if c1 == 0:
        if not ct or any(m % 2 for m in ct) or ct.get(2, 0) == 0:
            return 0
        c2 = ct[2]
        res = (2 * c2) ** (c2 - 1)
        start = 4
    else:
        res = Fraction(c1) ** (c1 - 2)
        start = 2
    for m in sorted(ct):
        if m < start:
            continue
        s = sum(
            d * ct.get(d, 0) for d in range(1, m + 1) if m % d == 0
        )
        t = s - m * ct[m]
        res *= t * s ** (ct[m] - 1)
    assert Fraction(res).denominator == 1
    return int(res)


def partitions(n, maxpart=None):
    if maxpart is None:
        maxpart = n
    if n == 0:
        yield []
        return
    for k in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - k, k):
            yield [k] + rest


def z(ct):
    """centraliser size z_lambda = prod m^{c_m} c_m!"""
    return prod(m**c * factorial(c) for m, c in ct.items())


def burnside_free_trees(n, fc=fixcount):
    tot = Fraction(0)
    for p in partitions(n):
        ct = Counter(p)
        tot += Fraction(fc(ct), z(ct))
    assert tot.denominator == 1
    return int(tot)


if __name__ == "__main__":
    print([burnside_free_trees(n) for n in range(1, 21)])
