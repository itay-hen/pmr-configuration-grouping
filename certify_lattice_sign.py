"""Exact-integer certificate for the explicit lattice sign bound of the accompanying manuscript.

Single unit, Eq. (sepmodel) with h=1/5, J1=27/20, J3=33/20, h1=1/2, h3=3/10, K=1,
lambda=3, mu=1, at beta=4.  The program proves, with integer and Fraction arithmetic
only (Python standard library), that

    r_4 = Tr exp(-4H) / Tr exp(-4H_abs) < 605/10000,

where H_abs has the diagonal of H and off-diagonal entries -|H_xy|, then that
exp(8*0.02)*0.0605 < 0.076, and finally the hypotheses used for the instance:
conditions (a)-(c) of the separation theorem, the lattice gap d(w)-d(s) >= 2K_u with
K_u <= 0.04, and the hypothesis of the product-unitary proposition at lambda=3.
Every inequality is asserted; the program exits with an error if one fails.
"""
from fractions import Fraction as F
import itertools, math, sys

def kron(A, B):
    return [[A[i][j]*B[k][l] for j in range(len(A)) for l in range(len(B))]
            for i in range(len(A)) for k in range(len(B))]

I2 = [[1, 0], [0, 1]]; X = [[0, 1], [1, 0]]; Z = [[1, 0], [0, -1]]
YY = [[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]]   # Y (x) Y, real

def op3(a, b, c):
    return kron(kron(a, b), c)

def add(*terms):
    n = len(terms[0][1]); out = [[0]*n for _ in range(n)]
    for coef, M in terms:
        for i in range(n):
            for j in range(n):
                out[i][j] += coef*M[i][j]
    return out

# 20*H as an integer matrix; qubits ordered (spin 1, spin 2 [hidden], spin 3)
M = add((4,  op3(I2, Z, I2)),            # h Z2,      h  = 1/5
        (27, op3(Z, Z, I2)),             # J1 Z1Z2,   J1 = 27/20
        (33, op3(I2, Z, Z)),             # J3 Z3Z2,   J3 = 33/20
        (10, op3(Z, I2, I2)),            # h1 Z1,     h1 = 1/2
        (6,  op3(I2, I2, Z)),            # h3 Z3,     h3 = 3/10
        (-20, op3(Z, I2, Z)),            # -K Z1Z3,   K  = 1
        (60, op3(X, I2, I2)),            # lambda X1, lambda = 3
        (60, kron(YY, I2)),              # lambda Y1Y2
        (20, op3(I2, I2, X)))            # mu X3,     mu = 1
n = 8
assert all(M[i][j] == M[j][i] for i in range(n) for j in range(n))
Mabs = [[M[i][j] if i == j else -abs(M[i][j]) for j in range(n)] for i in range(n)]

def matmul(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

def trace_exp_bounds(M, beta_over_20, shift, terms):
    """Bounds on Tr exp(-beta_over_20*(M - shift I)), exact rationals."""
    G = [[M[i][j] - (shift if i == j else 0) for j in range(n)] for i in range(n)]
    rho = max(sum(abs(x) for x in row) for row in G)   # >= spectral norm (G symmetric)
    x = F(beta_over_20)
    S = F(0); P = [[int(i == j) for j in range(n)] for i in range(n)]; fact = 1
    for k in range(terms + 1):
        if k:
            P = matmul(P, G); fact *= k
        S += (-x)**k*sum(P[i][i] for i in range(n))/fact
    y = x*rho
    first = y**(terms + 1)/math.factorial(terms + 1)
    ratio = y/(terms + 2)
    assert ratio < 1
    tail = n*first/(1 - ratio)                      # bound on |sum_{k>terms}|
    return S - tail, S + tail, tail

# common shift: the same diagonal for H and H_abs, so exp(-beta*shift) cancels in the ratio
diag = [M[i][i] for i in range(n)]
shift = (max(diag) + min(diag))//2
beta_over_20 = F(4, 20)
num_lo, num_hi, tn = trace_exp_bounds(M, beta_over_20, shift, 220)
den_lo, den_hi, td = trace_exp_bounds(Mabs, beta_over_20, shift, 220)
assert num_lo > 0 and den_lo > 0
r_hi = num_hi/den_lo
r_lo = num_lo/den_hi
assert r_hi < F(605, 10000)
print('r_4 in [%.15f, %.15f]; relative remainder bounds %.1e, %.1e'
      % (float(r_lo), float(r_hi), float(tn/num_lo), float(td/den_lo)))

# exp(8*0.02) * 0.0605 < 0.076
x = F(16, 100); e_hi = F(0); term = F(1)
for k in range(30):
    e_hi += term; term *= x/(k + 1)
e_hi += term/(1 - x)                                  # geometric tail bound
assert e_hi*F(605, 10000) < F(76, 1000)
print('exp(0.16)*0.0605 < %.6f < 0.076' % float(e_hi*F(605, 10000)))

# hypotheses of the explicit instance
h, J1, J3, h1, h3, K, lam = F(1, 5), F(27, 20), F(33, 20), F(1, 2), F(3, 10), F(1), F(3)
g = lambda x1, x3: h + J1*x1 + J3*x3
d = lambda x1, x3: h1*x1 + h3*x3 - K*x1*x3
assert abs(h) + abs(J1) < abs(J3)                                       # (a)
offsets = []
for s in ((1, 1), (-1, -1)):
    for w, edge in (((-s[0], s[1]), 1), ((s[0], -s[1]), 3)):
        offsets.append(d(*w) - d(*s))
        assert d(*w) >= d(*s)                                           # (b)
        if edge == 3:
            assert abs(g(*s)) >= abs(g(*w))                             # (c), spin-3 edge
        else:   # |g(s)| >= (1+sqrt2)|g(w)|  <=>  |g(s)| - |g(w)| >= sqrt2 |g(w)|
            lhs = abs(g(*s)) - abs(g(*w)); assert lhs >= 0 and lhs**2 >= 2*g(*w)**2
kappa = F(2, 100); K_u = 2*kappa                                        # two neighbors
assert min(offsets) >= 2*K_u                                            # lattice gap
assert h*h1*J1 > 0 and J3*K != 0 and (h/J1)**2 < h1**2/(lam**2 + h1**2) # product no-go
print('min d(w)-d(s) = %s >= 2K_u = %s; product-unitary hypothesis holds at lambda=3'
      % (min(offsets), 2*K_u))
print('all checks passed')
