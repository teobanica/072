# Leading term of the free cumulant of order 2m of one entry sqrt(N) u_11:
# K_2m = (-1)^(m-1) a_m z^(m-1) + ..., z = 1/N, where (-1)^(m-1) a_m is the sum
# of the coefficients of z^(m-1) over all the entries of C_m(z).
# Comparison with a closed formula, and with the equation f = 1 + x f^2 (1 + f).
from math import comb
from chains import series_C
a = [1]
for m in range(2, 7):
    P, J, C = series_C(m, m - 1)
    lead = int(C[m - 1].sum()); low = [int(C[d].sum()) for d in range(m - 1)]
    n = m - 1
    formula = sum(2 ** (k + 1) * comb(2 * n, k) * comb(n, k + 1) for k in range(n)) // n
    a.append(abs(lead))
    print("m=%d: lower coefficients %s, leading coefficient %d, formula %d" % (m, low, lead, (-1) ** n * formula))
# power series check of f = 1 + x f^2 (1 + f), f = sum a_m x^(m-1)
D = len(a)
def mul(u, v): return [sum(u[i] * v[k - i] for i in range(k + 1)) for k in range(D)]
f = a[:]; g = mul(mul(f, f), [1 + f[0]] + f[1:])
rhs = [1] + g[:D - 1]
print("f = 1 + x f^2 (1+f) up to degree %d: %s" % (D - 1, rhs == f))
