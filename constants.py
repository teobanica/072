"""Verify the numerical bounds in Sections 10 and 12 by rational arithmetic."""
from fractions import Fraction as F

# Theorem 10.1: R >= 1, theta^2 <= 10^-9 and N >= 10^9.
x, y = F(311, 100), F(633, 10**7)
assert (64**2 * 24)**2 * F(1, 10**9) < x*x
assert F(4, 10**9) < y*y
fourth = F(48 * 64**4, 10**9)
ratio = 16*x*y/9
tail = 37*x**3*y
assert x*y < F(2, 10000) and 36/(1-ratio) < 37
assert fourth < F(806, 1000) and tail < F(71, 1000)
print("Theorem 10.1: fourth <= %.9f, higher < %.9f, total < %.9f" %
      (fourth, tail, fourth + tail))

# Section 12: worst-case bounds at sqrt(N), sqrt(n) >= 10^42.
A = 16 * 48
D = 9 * 4096 * 48**3
L = 10**42
gap = F(1, 10**18) - F(3, 2*L**2) - F(16*A**2, L)
assert gap > 0 and 2*A < L
y = F(64**2 * D, L)
cost = 144 * y**3 * L**2
assert y < F(1, 2) and cost < F(671, 1000)
print("A = %d, D = %d" % (A, D))
print("Root margin >= %.8e, |t| ||r|| <= %.8e" % (gap, F(2*A, L)))
print("At n = 10^84: y = %.8e, 144 n y^3 = %.9f" % (y, cost))
