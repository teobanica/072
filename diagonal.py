# Numerical evaluation of the Euclidean norms of the cumulant tensors K_4, K_6, K_8 for the diagonal of O_N^+,
# compared with the bound (24 theta)^m (4/N)^((m-2)/2) of Section 9, theta = N^(-1/4).
import numpy as np
from chains import numeric_C

def blocks_join(parts, n):
    par = list(range(n))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for p in parts:
        for a, b in p: par[f(a)] = f(b)
    return len({f(x) for x in range(n)})

for m in (2, 3, 4):
    n = 2 * m
    P, J, _ = numeric_C(m, 0.1)
    Np = len(P)
    # on the diagonal, <I_pq, I_p'q'> = N^(number of blocks of the join of p, q, p', q')
    pq = [(a, b) for a in range(Np) for b in range(Np)]
    jb = {}
    for a, b in pq: jb[(a, b)] = [P[a], P[b]]
    cnt = np.zeros((len(pq), len(pq)), dtype=np.int64)
    for x, (a, b) in enumerate(pq):
        for y, (c, e) in enumerate(pq):
            if y < x: cnt[x, y] = cnt[y, x]; continue
            cnt[x, y] = blocks_join([P[a], P[b], P[c], P[e]], n)
    for N in (10, 100, 1000):
        _, _, C = numeric_C(m, 1.0 / N)
        c = np.array([C[a, b].real for a, b in pq])
        norm2 = float(c @ ((float(N) ** cnt) @ c))
        print("m=%d N=%8d  ||K_%d||_2 = %.4e   ||K||*N^(m-3/2) = %.4f   bound = %.3e" % (m, N, n, norm2 ** .5, norm2 ** .5 * N ** (m - 1.5), (24 * N ** -.25) ** m * (4 / N) ** ((m - 2) / 2)))
