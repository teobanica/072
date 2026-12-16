# Test, in the Gaussian limit, of the formula for the conjugate variables of a partial row.
# For free standard semicirculars s_1,...,s_n put W = sum s_j^2 and
#   Theta(u) = W u + u W + 2 sum_j s_j u s_j        (as a map on elements)
#   Theta_t  = W x 1 + 1 x W + 2 sum_j s_j x s_j    (as a tensor, u x v acting by k -> u k v)
#   rho = Theta^{-1}(1),   V = sum_j [ s_j x rho s_j + s_j rho x s_j ] + 1 x Phi(rho) + Phi(rho) x 1
# where Phi(u) = sum_j s_j u s_j. The claim tested is
#   (4n-4) tau(rho) - 4 Tr( Theta_t^{-1} V ) = 1.
# Both inverses are expanded around 2n(I+Pi) and 2n respectively, up to a given order.
import sys
from functools import lru_cache
from gram import nc_pairings

def blocks(n_pts, pairs):
    par = list(range(n_pts))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in pairs: par[f(a)] = f(b)
    return len({f(x) for x in range(n_pts)})

@lru_cache(maxsize=None)
def NC(L): return nc_pairings(tuple(range(L))) if L % 2 == 0 else []

def run(n, M):
    @lru_cache(maxsize=None)
    def tau_word(L, sig):
        return float(sum(n ** blocks(L, sig + q) for q in NC(L)))
    @lru_cache(maxsize=None)
    def tr_tensor(L1, L2, sig):
        tot = 0
        for q1 in NC(L1):
            for q2 in NC(L2):
                q2s = tuple((a + L1, b + L1) for a, b in q2)
                tot += n ** blocks(L1 + L2, sig + q1 + q2s)
        return float(tot)
    def add(u, v, c=1.0):
        r = dict(u)
        for k, x in v.items(): r[k] = r.get(k, 0.0) + c * x
        return r
    def scal(u, c): return {k: c * x for k, x in u.items()}
    def shift(sig, s): return tuple((a + s, b + s) for a, b in sig)
    def mul(u, v):
        r = {}
        for (L, s), x in u.items():
            for (K, t), y in v.items():
                key = (L + K, s + shift(t, L)); r[key] = r.get(key, 0.0) + x * y
        return r
    def phi(u):
        return {(L + 2, ((0, L + 1),) + shift(s, 1)): x for (L, s), x in u.items()}
    def tau(u): return sum(x * tau_word(L, s) for (L, s), x in u.items())
    one = {(0, ()): 1.0}
    W = {(2, ((0, 1),)): 1.0}
    delta = add(W, one, -n)
    def E(u):
        return add(add(mul(delta, u), mul(u, delta)), add(scal(phi(u), 2.0), one, -2.0 * n * tau(u)))
    def A0(u): return scal(add(u, one, -tau(u) / 2), 1.0 / (2 * n))
    def theta_inv(u, order):
        term = A0(u); tot = dict(term)
        for m in range(order):
            term = scal(A0(E(term)), -1.0); tot = add(tot, term)
        return tot
    # tensors: (L1, L2, sig) with left positions 0..L1-1 and right positions L1..L1+L2-1
    def tmul(S, T):
        r = {}
        for (a1, a2, s), x in S.items():
            for (b1, b2, t), y in T.items():
                # (u x v)(u' x v') = u u' x v' v
                def mp_s(p): return p if p < a1 else b1 + b2 + p          # u -> 0.., v -> after u u' v'
                def mp_t(p): return a1 + p if p < b1 else a1 + p          # u' -> a1.., v' -> a1+b1..
                sig = tuple(tuple(sorted((mp_s(p), mp_s(q)))) for p, q in s) + tuple(tuple(sorted((mp_t(p), mp_t(q)))) for p, q in t)
                key = (a1 + b1, b2 + a2, tuple(sorted(sig))); r[key] = r.get(key, 0.0) + x * y
        return r
    def tens(u, v):
        r = {}
        for (L, s), x in u.items():
            for (K, t), y in v.items():
                key = (L, K, tuple(sorted(s + shift(t, L)))); r[key] = r.get(key, 0.0) + x * y
        return r
    def Tr(T): return sum(x * tr_tensor(a, b, s) for (a, b, s), x in T.items())
    out = []
    for order in range(M + 1):
        rho = theta_inv(one, order)
        # V = sum_j [ s_j x rho s_j + s_j rho x s_j ] + 1 x Phi(rho) + Phi(rho) x 1
        V = {}
        for (L, s), x in rho.items():
            k1 = (1, L + 1, tuple(sorted(((0, L + 1),) + shift(s, 1))))            # s_j x (rho s_j)
            k2 = (L + 1, 1, tuple(sorted(((0, L + 1),) + shift(s, 1))))            # (s_j rho) x s_j
            for k in (k1, k2): V[k] = V.get(k, 0.0) + x
        V = add(V, tens(one, phi(rho))); V = add(V, tens(phi(rho), one))
        T1 = add(add(tens(delta, one), tens(one, delta)), {(1, 1, ((0, 1),)): 2.0})
        term = scal(V, 1.0 / (2 * n)); tot = Tr(term)
        for m in range(order):
            term = scal(tmul(T1, term), -1.0 / (2 * n)); tot += Tr(term)
        val = (4 * n - 4) * tau(rho) - 4 * tot
        out.append(val)
    return out

if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for n in (100, 400, 2500):
        vals = run(n, M)
        print("n=%5d: truncation orders 0..%d give %s;  n*(last-1) = %.4f" % (n, M, ", ".join("%.6f" % v for v in vals), n * (vals[-1] - 1)))
