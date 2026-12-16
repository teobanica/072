# Sixth cumulant of the family X of Section 12, at the value of t where the fourth cumulant vanishes.
# The cumulant tensor is cA (2 pairings of type (12)(34)(56)) + cB (3 pairings of type (14)(23)(56)).
# Floating point Weingarten weights at order 18 (4862 noncrossing pairings).
import sys, itertools, numpy as np
from gram import nc_pairings
from radial import c4_poly, set_partitions

LOOPS = {}
def loop_matrix(m):
    if m in LOOPS: return LOOPS[m]
    P = nc_pairings(tuple(range(m)))
    n = len(P)
    inv = np.zeros((n, m), dtype=np.int64)
    for i, p in enumerate(P):
        for a, b in p: inv[i, a] = b; inv[i, b] = a
    L = np.zeros((n, n), dtype=np.int8)
    idx = np.arange(m)
    for s in range(0, n, 256):
        perm = inv[s:s + 256][:, None, :]
        shape = (perm.shape[0], n, m)
        comp = np.take_along_axis(np.broadcast_to(perm, shape), np.broadcast_to(inv[None, :, :], shape), axis=2)  # p(q(x))
        lab = np.broadcast_to(idx, shape).copy()
        for _ in range(m // 2):
            lab = np.minimum(lab, np.take_along_axis(lab, comp, axis=2))
        L[s:s + 256] = (lab == idx).sum(axis=2) // 2
    A = np.array([[a for a, b in p] for p in P]); B = np.array([[b for a, b in p] for p in P])
    LOOPS[m] = (A, B, L)
    return LOOPS[m]

def weights(N, m):
    A, B, L = loop_matrix(m)
    G = float(N) ** (L.astype(np.float64) - m / 2)             # scaled Gram matrix
    w = np.linalg.solve(G, np.ones(len(A))) / float(N) ** (m / 2)
    return A, B, w

class Row:
    def __init__(self, N):
        self.N = N; self.W = {}; self.memo = {}
    def tau(self, word):
        m = len(word)
        if m == 0: return 1.0
        # canonical pattern
        seen = {}; key = tuple(seen.setdefault(l, len(seen)) for l in word)
        if key in self.memo: return self.memo[key]
        if m not in self.W: self.W[m] = weights(self.N, m)
        A, B, w = self.W[m]
        arr = np.array(key)
        ok = (arr[A] == arr[B]).all(axis=1)
        v = float(w[ok].sum()); self.memo[key] = v
        return v

def moment(R, N, k, idx, theta):
    n = N - k; beta = n / N
    terms = [(1 - theta * beta, None), (theta / 2, 'L'), (theta / 2, 'R')]
    tot = 0.0
    for choice in itertools.product(terms, repeat=len(idx)):
        coef = 1.0; word = []; nc = 0
        for (c, t), i in zip(choice, idx):
            coef *= c
            if t == 'L': word += [('c', nc), ('c', nc), ('f', i)]; nc += 1
            elif t == 'R': word += [('f', i), ('c', nc), ('c', nc)]; nc += 1
            else: word.append(('f', i))
        s = 0.0
        for part in set_partitions(nc):
            lab = {}
            for b, block in enumerate(part):
                for c in block: lab[c] = 1000 + b
            f = 1.0
            for i in range(len(part)): f *= (n - i)
            s += f * R.tau(tuple(l[1] if l[0] == 'f' else lab[l[1]] for l in word))
        tot += coef * s
    return tot

if __name__ == "__main__":
    for N, k in ((16, 8), (32, 16), (64, 32)):
        c4, m2p = c4_poly(N, k)
        roots = np.roots([float(c) for c in c4[::-1]])
        theta = max(r.real for r in roots if abs(r.imag) < 1e-9 and r.real < 0)
        R = Row(N)
        m2 = moment(R, N, k, (1, 1), theta)
        c4v = moment(R, N, k, (1, 1, 2, 2), theta) - m2 ** 2
        # with vanishing fourth cumulant, the sixth cumulant is the moment minus m2^3 at these indices
        cA = moment(R, N, k, (1, 1, 2, 2, 3, 3), theta) - m2 ** 3
        cB = moment(R, N, k, (1, 2, 2, 1, 3, 3), theta) - m2 ** 3
        # coefficients for the unit covariance family X / sqrt(m2)
        a, b = cA / m2**3, cB / m2**3
        # The indicators in one orbit give one loop off the diagonal.
        # Pairs from different orbits give two loops.
        norm2 = (2*k**3 + 2*k)*a*a + (3*k**3 + 6*k)*b*b + 12*k*k*a*b
        assert abs(c4v / m2**2) < 1e-10
        print("N=%d k=%d t=%.5f  tau(X_1^2)=%.5f  c4/m2^2=%.2e  N^2 a=%.4f  N^2 b=%.4f   ||K_6||_2 ~ %.6f" % (
            N, k, theta, N*m2, c4v / m2**2, N**2*a, N**2*b, np.sqrt(norm2)))
        # same numbers without the correction
        m2 = moment(R, N, k, (1, 1), 0.0)
        c4v = moment(R, N, k, (1, 1, 2, 2), 0.0) - m2 ** 2
        print("      t=0: N c4/m2^2 = %.4f,  ||K_4||_2 ~ %.4f" % (N * c4v / m2 ** 2, abs(c4v) / m2 ** 2 * np.sqrt(2 * k * k + 2 * k)))
