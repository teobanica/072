# Test of the free product identity: for every partition s of 2m points, crossing or not,
# the inverse B_s of the Gram matrix restricted to the noncrossing pairings below s equals
# the sum of the cumulant matrices C_r over the noncrossing partitions r below s.
# Consequence tested as well: C_m is the Moebius sum of the B_s over ALL partitions.
import numpy as np, itertools, sys
from math import factorial
from gram import nc_pairings, loops
from chains import nc_partitions, numeric_C

def set_partitions(pts):
    if not pts:
        yield []
        return
    a, rest = pts[0], pts[1:]
    for sp in set_partitions(rest):
        for k in range(len(sp)):
            yield sp[:k] + [[a] + sp[k]] + sp[k + 1:]
        yield [[a]] + sp

def key(p): return frozenset(frozenset(c) for c in p)

def run(m, z):
    n = 2 * m
    P = nc_pairings(tuple(range(n))); idx = {key(p): k for k, p in enumerate(P)}
    E = np.array([[m - loops(p, q, n) for q in P] for p in P], dtype=float)
    Csmall = {k: numeric_C(k, z)[2].real for k in range(2, m + 1)}; Csmall[1] = np.ones((1, 1))
    # the matrices C_r, r noncrossing with even blocks
    Cr = []
    for r in nc_partitions(tuple(range(n))):
        if any(len(V) % 2 for V in r): continue
        lists = [nc_pairings(V) for V in r]
        combos = list(itertools.product(*[range(len(L)) for L in lists]))
        ids = [idx[key([c for t, L in zip(combo, lists) for c in L[t]])] for combo in combos]
        M = np.ones((len(combos), len(combos)))
        for b, V in enumerate(r):
            Cb = Csmall[len(V) // 2]
            M *= np.array([[Cb[x[b], y[b]] for y in combos] for x in combos])
        block_of = {}
        for b, V in enumerate(r):
            for v in V: block_of[v] = b
        Cr.append((r, block_of, np.array(ids), M))
    err = 0; count = 0; crossing = 0
    total = np.zeros((len(P), len(P)))
    for s in set_partitions(list(range(n))):
        if any(len(V) % 2 for V in s): continue
        col = {}
        for b, V in enumerate(s):
            for v in V: col[v] = b
        ids = np.array([k for k, p in enumerate(P) if all(col[a] == col[b] for a, b in p)])
        B = np.zeros((len(P), len(P)))
        if len(ids): B[np.ix_(ids, ids)] = np.linalg.inv(z ** E[np.ix_(ids, ids)])
        S = np.zeros((len(P), len(P)))
        for r, block_of, rid, M in Cr:
            if all(len({col[v] for v in V}) == 1 for V in r): S[np.ix_(rid, rid)] += M
        err = max(err, np.abs(B - S).max()); count += 1
        srt = sorted(sorted(V) for V in s)
        if any(a[0] < b[0] < a[i] < b[j] for a in srt for b in srt if a is not b for i in range(1, len(a)) for j in range(1, len(b)) if b[0] < a[i] < b[j]): crossing += 1
        total += (-1) ** (len(s) - 1) * factorial(len(s) - 1) * B
    err2 = np.abs(total - Csmall[m] if m >= 2 else 0).max()
    print("m=%d, z=%.2f: %d partitions with even blocks (%d crossing); max |B_s - sum C_r| = %.1e; max |C_m - Moebius sum over all partitions| = %.1e" % (m, z, count, crossing, err, err2))

for m in (2, 3, 4, 5): run(m, 0.2)
