# Exact moments of the coordinate row of the free sphere, via the Weingarten formula:
# tau(x_{i_1}...x_{i_m}) = sum over noncrossing pairings p <= ker i of w_p, with w = G^{-1} 1.
from fractions import Fraction
from functools import lru_cache
from gram import nc_pairings, loops

class Sphere:
    def __init__(self, N):
        self.N = N; self.cache = {}
    def weights(self, m):
        if m in self.cache: return self.cache[m]
        P = nc_pairings(tuple(range(m)))
        n = len(P)
        G = [[Fraction(self.N) ** loops(p, q, m) for q in P] for p in P]
        # solve G w = 1 exactly
        A = [row[:] + [Fraction(1)] for row in G]
        for c in range(n):
            piv = next(r for r in range(c, n) if A[r][c] != 0)
            A[c], A[piv] = A[piv], A[c]
            inv = 1 / A[c][c]
            A[c] = [v * inv for v in A[c]]
            for r in range(n):
                if r != c and A[r][c] != 0:
                    f = A[r][c]
                    A[r] = [v - f * u for v, u in zip(A[r], A[c])]
        w = {tuple(sorted(p)): A[i][n] for i, p in enumerate(P)}
        self.cache[m] = (P, w)
        return self.cache[m]
    def tau(self, word):
        m = len(word)
        if m == 0: return Fraction(1)
        if m % 2: return Fraction(0)
        P, w = self.weights(m)
        return sum(w[tuple(sorted(p))] for p in P if all(word[a] == word[b] for a, b in p))
    def w(self, p):
        m = 2 * len(p)
        return self.weights(m)[1][tuple(sorted(tuple(sorted(b)) for b in p))]

if __name__ == "__main__":
    # tests: tau(x_1^2 x_2^2) = 1/(N(N+1)), tau(x_1^4) = 2/(N(N+1)), and sum_j tau(x_1^2 x_2^2 x_j^2) = tau(x_1^2 x_2^2)
    for N in (3, 5, 10):
        S = Sphere(N)
        a = S.tau((1, 1, 2, 2)); b = S.tau((1, 1, 1, 1))
        c = sum(S.tau((1, 1, 2, 2, j, j)) for j in range(1, N + 1))
        print("N=%d: tau(x1^2 x2^2) = %s, tau(x1^4) = %s, relation sum x_j^2 = 1 at order 6: %s" % (N, a, b, c == a))
        assert a == Fraction(1, N * (N + 1)) and b == 2 * a and c == a
