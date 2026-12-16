# Radial correction of k entries of a row of O_N^+ (Section 12).
# x = first row, n = N-k, r = sum_{j>k} x_j^2 - n/N, and x_i + (t/2)(r x_i + x_i r) for i <= k.
# We compute exactly, as polynomials in t, the moments tau(X_1^2), tau(X_1^2 X_2^2), tau(X_1^4) of these variables,
# and the number c4 = tau(X_1^2 X_2^2) - tau(X_1^2)^2, which is the cumulant at the indices (1,1,2,2).
# The fourth cumulant tensor is c4 (delta_p + delta_q), and we solve c4 = 0.
import sys, itertools
from fractions import Fraction
from sphere import Sphere

def set_partitions(n):
    if n == 0:
        yield []; return
    for p in set_partitions(n - 1):
        for i in range(len(p)):
            yield p[:i] + [p[i] + [n - 1]] + p[i + 1:]
        yield p + [[n - 1]]

def falling(n, b):
    r = Fraction(1)
    for i in range(b): r *= (n - i)
    return r

def X_terms(i, beta):
    # list of (theta power, coefficient, word); letters: positive int = fixed index, 'c' = a summed couple
    return [(0, Fraction(1), (i,)), (1, -beta, (i,)), (1, Fraction(1, 2), ('c', 'c', i)), (1, Fraction(1, 2), (i, 'c', 'c'))]

def moment_poly(S, N, k, idx):
    # tau(X_{idx[0]} ... X_{idx[-1]}) as a list of coefficients in theta
    n = N - k; beta = Fraction(n, N)
    out = [Fraction(0)] * (len(idx) + 1)
    for choice in itertools.product(*[X_terms(i, beta) for i in idx]):
        deg = sum(c[0] for c in choice); coef = Fraction(1)
        word = []; nc = 0
        for c in choice:
            coef *= c[1]
            started = False
            for l in c[2]:
                if l == 'c':
                    if not started: nc += 1; started = True
                    word.append(('c', nc - 1))
                else: word.append(('f', l))
        tot = Fraction(0)
        for part in set_partitions(nc):
            lab = {}
            for b, block in enumerate(part):
                for c in block: lab[c] = 1000 + b
            w = tuple(l[1] if l[0] == 'f' else lab[l[1]] for l in word)
            tot += falling(n, len(part)) * S.tau(w)
        out[deg] += coef * tot
    return out

def polymul(p, q):
    r = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q): r[i + j] += a * b
    return r

def c4_poly(N, k, check=False):
    S = Sphere(N)
    m2 = moment_poly(S, N, k, (1, 1))
    m22 = moment_poly(S, N, k, (1, 1, 2, 2))
    sq = polymul(m2, m2)
    c4 = [m22[i] - sq[i] for i in range(5)]
    if check:
        # the cumulant at the indices (1,1,1,1) must be 2c, as for any combination c(delta_p + delta_q)
        m4 = moment_poly(S, N, k, (1, 1, 1, 1))
        assert all(m4[i] - 2 * sq[i] == 2 * c4[i] for i in range(5))
    return c4, m2

if __name__ == "__main__":
    import numpy as np
    for N, k in ((12, 6), (24, 12), (48, 24), (24, 6), (48, 12), (48, 36)):
        c4, m2 = c4_poly(N, k, check=(N <= 24))
        al = k / N; be = 1 - al
        roots = np.roots([float(c) for c in c4[::-1]])
        real = sorted(r.real for r in roots if abs(r.imag) < 1e-9)
        thA = (1 - 1 / np.sqrt(be)) / al; thB = (1 + 1 / np.sqrt(be)) / al
        # c4 is the coefficient for x; for X = sqrt(N) x(...) the coefficient is c = N^2 c4
        print("N=%d k=%d: coefficients of (k+1) c in t:" % (N, k), ["%.4f" % float(c * N ** 2 * (k + 1)) for c in c4])
        print("   first order behavior (1-alpha)(1-t alpha)^2 - 1:      ", ["%.4f" % v for v in (-al, -2 * al * be, al * al * be)])
        print("   real roots:", ["%.4f" % r for r in real], "  first order roots %.4f, %.4f" % (thA, thB))
