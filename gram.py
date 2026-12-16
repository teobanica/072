# Numerical test of the uniform Gram matrix estimate of Section 6: sum of |B_m(z)_pq| on the circle |z| = 1/4, against 12^m.
import numpy as np, itertools, sys

def nc_pairings(points):
    # noncrossing pairings of an ordered tuple of points
    if not points: return [()]
    res = []
    a = points[0]
    for k in range(1, len(points), 2):
        for inner in nc_pairings(points[1:k]):
            for outer in nc_pairings(points[k + 1:]):
                res.append(((a, points[k]),) + inner + outer)
    return res

def loops(p, q, n):
    # number of alternating cycles of the pairings p, q on n points
    pp = {}; qq = {}
    for a, b in p: pp[a] = b; pp[b] = a
    for a, b in q: qq[a] = b; qq[b] = a
    seen = [False] * n; c = 0
    for s in range(n):
        if seen[s]: continue
        c += 1; x = s
        while not seen[x]:
            seen[x] = True; y = pp[x]; seen[y] = True; x = qq[y]
    return c

if __name__ == "__main__":
    for m in range(1, 8):
        P = nc_pairings(tuple(range(2 * m)))
        n = len(P)
        E = np.array([[m - loops(p, q, 2 * m) for q in P] for p in P])
        best = 0
        for k in range(48):
            z = 0.25 * np.exp(2j * np.pi * k / 48)
            B = np.linalg.inv(z ** E)
            best = max(best, np.abs(B).sum())
        print("m=%d  pairings=%4d  max sum|B_m(z)| = %12.3f   m-th root = %.3f   (bound 12)" % (m, n, best, best ** (1 / m)))
