# Checks of the free Appell identities of Section 2 (Lemmas 2.2, 2.3, recursion for G)
# with random tracial cumulants, d = 2 variables, exact rational arithmetic.
import itertools, random
from fractions import Fraction
from functools import lru_cache
random.seed(1)
d = 2
MAXDEG = 10

def canon(w):
    return min(w[i:] + w[:i] for i in range(len(w)))

Kval = {}
def K(w):
    n = len(w)
    if n == 0: return Fraction(0)
    if n == 1: return Fraction(0)
    if n == 2: return Fraction(1 if w[0] == w[1] else 0)
    c = canon(w)
    if c not in Kval:
        Kval[c] = Fraction(random.randint(-5, 5), 7)
    return Kval[c]

@lru_cache(maxsize=None)
def mom(w):
    # moment of the word w by the moment-cumulant formula
    n = len(w)
    if n == 0: return Fraction(1)
    tot = Fraction(0)
    rest = list(range(1, n))
    # choose the block of position 0: subset of rest
    for k in range(0, n):
        for S in itertools.combinations(rest, k):
            V = (0,) + S
            kv = K(tuple(w[i] for i in V))
            if kv == 0: continue
            prod = kv
            ext = V + (n,)
            for a, b in zip(ext[:-1], ext[1:]):
                prod *= mom(w[a + 1:b])
                if prod == 0: break
            tot += prod
    return tot

def padd(P, Q, c=1):
    R = dict(P)
    for w, x in Q.items():
        R[w] = R.get(w, 0) + c * x
        if R[w] == 0: del R[w]
    return R
def pmul(P, Q):
    R = {}
    for w, x in P.items():
        for v, y in Q.items():
            R[w + v] = R.get(w + v, 0) + x * y
    return {w: x for w, x in R.items() if x != 0}
def pscal(P, c):
    return {w: c * x for w, x in P.items() if c * x != 0}
def tau(P):
    return sum(x * mom(w) for w, x in P.items())

@lru_cache(maxsize=None)
def W(w):
    if len(w) == 0: return {(): Fraction(1)}
    i, u = w[0], w[1:]
    P = pmul({(i,): Fraction(1)}, W(u))
    for k in range(len(u) + 1):
        p, a = u[:k], u[k:]
        P = padd(P, W(a), -K((i,) + p))
    return P
def Wd(w): return W(tuple(w))

@lru_cache(maxsize=None)
def m(u, v):
    return tau(pmul(W(u), W(v)))

def words(n):
    return list(itertools.product(range(d), repeat=n))
def cuts(w):
    return [(w[:k], w[k:]) for k in range(len(w) + 1)]

ok = True
# tau(W_w) = 0
for n in range(1, 7):
    for w in words(n):
        ok &= (tau(W(w)) == 0)
print("tau(W_w)=0 for 1<=|w|<=6:", ok)

# product formula of Lemma 2.2
ok = True; cnt = 0
for a_ in range(0, 4):
    for b_ in range(0, 4):
        for u in words(a_):
            for v in words(b_):
                L = pmul(W(u), W(v)); Rr = {}
                for (a, p) in cuts(u):
                    for (q, b) in cuts(v):
                        c = m(p, q)
                        if c != 0: Rr = padd(Rr, W(a + b), c)
                ok &= (L == Rr); cnt += 1
print("Lemma 2.2 product formula, |u|,|v|<=3:", ok, "(%d cases)" % cnt)

# triple product formula of Lemma 2.3
ok = True; cnt = 0
for (lu, lb, lv) in itertools.product(range(0, 3), range(0, 4), range(0, 3)):
    for u in words(lu):
        for b in words(lb):
            for v in words(lv):
                L = pmul(pmul(W(u), W(b)), W(v)); Rr = {}
                for (a, p) in cuts(u):
                    for (q, c) in cuts(v):
                        for i1 in range(len(b) + 1):
                            for i2 in range(i1 + 1, len(b) + 1):
                                r, h, s = b[:i1], b[i1:i2], b[i2:]
                                co = m(p, r) * m(s, q)
                                if co != 0: Rr = padd(Rr, W(a + h + c), co)
                        co = m(b, q + p)
                        if co != 0: Rr = padd(Rr, pmul(W(a), W(c)), co)
                ok &= (L == Rr); cnt += 1
print("Lemma 2.3 triple product formula, |u|,|v|<=2, |b|<=3:", ok, "(%d cases)" % cnt)

# recursion for the Gram matrix G_{uv} = m(reversed u, v)
ok = True; cnt = 0
def G(u, v): return m(u[::-1], v)
for lu in range(0, 5):
    for lv in range(0, 5):
        if lu + lv == 0: continue
        for u in words(lu):
            for v in words(lv):
                s = Fraction(0)
                for k in range(1, lu + 1):
                    for j in range(1, lv + 1):
                        p, a = u[:k], u[k:]; q, b = v[:j], v[j:]
                        s += K(p[::-1] + q) * G(a, b)
                ok &= (s == G(u, v)); cnt += 1
print("Recursion for G, |u|,|v|<=4:", ok, "(%d cases)" % cnt)

# conjugate variable test: tau(X_i W_w) = K_{iw}
ok = True
for n in range(0, 6):
    for w in words(n):
        for i in range(d):
            ok &= (tau(pmul({(i,): Fraction(1)}, W(w))) == (K((i,) + w) if n >= 1 else 0))
print("tau(X_i W_w) = K_{iw}:", ok)
