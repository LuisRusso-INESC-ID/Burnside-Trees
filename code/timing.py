import random, time
from bp_degree import burnside_chain_deg
from bp_free import burnside_chain

for n in (20, 40, 60, 80):
    t = time.time()
    k = 0
    for a in burnside_chain_deg(n, 4, 40, random.Random(1)):
        k += 1
        if time.time() - t > 60:
            break
    print(
        "Delta=4 n=%d: %.3f s/step" % (n, (time.time() - t) / k),
        flush=True,
    )
for n in (1000, 10000, 100000):
    t = time.time()
    k = 0
    for a in burnside_chain(n, 10, random.Random(1), start="path"):
        k += 1
    print(
        "free n=%d: %.3f s/step" % (n, (time.time() - t) / k),
        flush=True,
    )
