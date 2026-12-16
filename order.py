# Exact order of vanishing at z = 0 of the entries C_m(z)_pq, compared with
# the bound m - 2 + l(p,q) coming from the Riemann-Hurwitz count.
import numpy as np
from collections import Counter
from chains import series_C
from gram import loops

for m in range(2, 7):
    D = 2 * m - 1
    P, J, C = series_C(m, D)
    N = len(P); stat = Counter()
    for a in range(N):
        for b in range(N):
            nz = [deg for deg in range(D + 1) if C[deg][a, b] != 0]
            stat[nz[0] - (m - 2 + loops(P[a], P[b], 2 * m))] += 1
    print("m=%d: %d pairs; (order of vanishing) - (m-2+l(p,q)): %s" % (m, N * N, dict(sorted(stat.items()))))

# The example with a crossing ordinary join, at m = 4.
m = 4
P, J, C = series_C(m, 6)
key = lambda p: frozenset(frozenset(c) for c in p)
p = ((0, 7), (1, 6), (2, 5), (3, 4)); q = ((0, 3), (1, 2), (4, 7), (5, 6)); r = ((0, 7), (1, 2), (3, 4), (5, 6))
idx = {key(x): k for k, x in enumerate(P)}
print("example: l(p,q) = %d, l(p,r) = %d, l(r,q) = %d, Taylor coefficients of C_4(z)_pq in degrees 0..6: %s" % (loops(p, q, 8), loops(p, r, 8), loops(r, q, 8), [int(C[d][idx[key(p)], idx[key(q)]]) for d in range(7)]))
