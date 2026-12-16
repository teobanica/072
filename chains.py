# The cumulant matrices C_m(z) of Section 7, as exact power series and numerically.
# (1) sum of |C_m(z)_pq| on |z| = 1/4 against 12^m
# (2) the cumulant formula against cumulants computed directly from the moments
import numpy as np, itertools, random
from math import comb
from functools import lru_cache
from gram import nc_pairings, loops

def nc_partitions(points):
    if not points: return [()]
    res = []
    a = points[0]; rest = points[1:]
    for k in range(len(rest) + 1):
        for S in itertools.combinations(range(len(rest)), k):
            V = (a,) + tuple(rest[i] for i in S)
            idx = (-1,) + S + (len(rest),)
            gaps = [rest[idx[t] + 1:idx[t + 1]] for t in range(len(idx) - 1)]
            parts = [nc_partitions(g) for g in gaps]
            for combo in itertools.product(*parts):
                res.append((V,) + tuple(b for c in combo for b in c))
    return res

def catalan(n): return comb(2 * n, n) // (n + 1)

def mobius_to_one(pi, n):
    # mu(pi, 1_n) through the Kreweras complement: blocks = cycles of pi^{-1} c
    perm = {}
    for V in pi:
        for t, x in enumerate(V): perm[x] = V[(t + 1) % len(V)]
    inv = {v: k for k, v in perm.items()}
    seen = set(); mu = 1
    for s in range(n):
        if s in seen: continue
        x = s; L = 0
        while x not in seen:
            seen.add(x); L += 1; x = inv[(x + 1) % n]
        mu *= (-1) ** (L - 1) * catalan(L - 1)
    return mu

def setup(m):
    n = 2 * m
    P = nc_pairings(tuple(range(n)))
    index = {frozenset(frozenset(c) for c in p): k for k, p in enumerate(P)}
    E = np.array([[m - loops(p, q, n) for q in P] for p in P])
    J = np.array([[len(set(frozenset(c) for c in p) & set(frozenset(c) for c in q)) for q in P] for p in P])
    data = []
    for pi in nc_partitions(tuple(range(n))):
        if any(len(V) % 2 for V in pi): continue
        mu = mobius_to_one(pi, n)
        lists = [nc_pairings(V) for V in pi]
        idx = [index[frozenset(frozenset(c) for part in combo for c in part)] for combo in itertools.product(*lists)]
        data.append((mu, np.array(idx)))
    return P, E, J, data

def series_C(m, D):
    P, E, J, data = setup(m)
    N = len(P)
    C = np.zeros((D + 1, N, N), dtype=np.int64)
    for mu, idx in data:
        Em = E[np.ix_(idx, idx)]; k = len(idx)
        Me = [(Em == e).astype(np.int64) for e in range(D + 1)]
        Inv = [np.eye(k, dtype=np.int64)]
        for deg in range(1, D + 1):
            A = np.zeros((k, k), dtype=np.int64)
            for e in range(1, deg + 1): A -= Me[e] @ Inv[deg - e]
            Inv.append(A)
        for deg in range(D + 1):
            C[deg][np.ix_(idx, idx)] += mu * Inv[deg]
    return P, J, C

def numeric_C(m, z):
    P, E, J, data = setup(m)
    N = len(P); C = np.zeros((N, N), dtype=complex)
    for mu, idx in data:
        C[np.ix_(idx, idx)] += mu * np.linalg.inv(z ** E[np.ix_(idx, idx)].astype(float))
    return P, J, C

if __name__ == "__main__":
    print("(1) sum of |C_m(z)_pq| on |z| = 1/4")
    for m in range(2, 7):
        best = 0
        for k in range(24):
            z = 0.25 * np.exp(2j * np.pi * k / 24)
            P, J, C = numeric_C(m, z)
            best = max(best, np.abs(C).sum())
        print("  m=%d: max = %.3f, m-th root = %.3f (bound 12)" % (m, best, best ** (1 / m)))
    print("(2) cumulant formula against direct cumulants, m = 3, N = 5")
    Nq = 5; m = 3; random.seed(3)
    Pl = {k: nc_pairings(tuple(range(2 * k))) for k in range(1, m + 1)}
    Bm = {k: np.linalg.inv((1.0 / Nq) ** np.array([[k - loops(p, q, 2 * k) for q in Pl[k]] for p in Pl[k]], dtype=float)) for k in range(1, m + 1)}
    def delta(p, s): return all(s[a] == s[b] for a, b in p)
    @lru_cache(maxsize=None)
    def mom(w):
        n = len(w)
        if n == 0: return 1.0
        if n % 2: return 0.0
        k = n // 2; ii = [x[0] for x in w]; jj = [x[1] for x in w]
        return sum(Bm[k][a, b] for a, p in enumerate(Pl[k]) if delta(p, ii) for b, q in enumerate(Pl[k]) if delta(q, jj))
    @lru_cache(maxsize=None)
    def cum(w):
        n = len(w); tot = 0.0
        for k in range(0, n - 1):
            for S in itertools.combinations(range(1, n), k):
                V = (0,) + S; ext = V + (n,)
                pr = cum(tuple(w[i] for i in V)) if len(V) > 1 else mom(tuple(w[i] for i in V))
                for a, b in zip(ext[:-1], ext[1:]): pr *= mom(w[a + 1:b])
                tot += pr
        return mom(w) - tot
    P, J, C = numeric_C(m, 1.0 / Nq); C = C.real
    err = 0
    for trial in range(300):
        w = tuple((random.randrange(2), random.randrange(2)) for _ in range(2 * m))
        ii = [x[0] for x in w]; jj = [x[1] for x in w]
        f = sum(C[a, b] for a, p in enumerate(P) if delta(p, ii) for b, q in enumerate(P) if delta(q, jj))
        err = max(err, abs(f - cum(w)))
    print("  max discrepancy over 300 random index words: %.2e" % err)
