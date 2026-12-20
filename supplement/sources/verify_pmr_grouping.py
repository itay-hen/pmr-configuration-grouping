"""Reproduce finite checks for the configuration-grouping papers with NumPy and SciPy."""
import itertools
import numpy as np
from scipy.linalg import expm, eigvalsh
from scipy.special import logsumexp

rng = np.random.default_rng(76134)
I = np.eye(5)
C = np.roll(I, 1, axis=0) + np.roll(I, -1, axis=0)
M = (5*I + 3*C)/11
eig, U = np.linalg.eigh(M)
assert eig.min() > 0 and eig.max() <= 1+1e-14
v = eig*(1-eig)
v[abs(v)<1e-14] = 0
B = (U*np.sqrt(v)) @ U.T
Q = np.block([[M,B],[B,I-M]])
assert np.linalg.norm(Q@Q-Q) < 1e-13
assert np.sum(M*C) > np.trace(M)
print("Largest eigenvalue of entrywise absolute Q", eigvalsh(abs(Q))[-1])

def grouped(times, labels, beta):
    if not labels:
        return 5*(1+np.exp(beta))
    weight = 1.
    for k,i in enumerate(labels):
        h = (k+1)%len(labels)
        dt = times[h]-times[k] + (beta if h==0 else 0)
        weight *= (I+np.expm1(dt)*M)[labels[h],i]
    return weight

# One ten-level site and five qubits. Compare histories at fixed times
# against direct products using unsplit flip operators and matrix exponentials.
J, g = .32, .17
worst = 0.
for trial in range(200):
    beta = rng.uniform(.1,4.)
    z = rng.choice([-1,1],5)
    initial = z.copy()
    flips = np.repeat(rng.integers(0,5,rng.integers(1,5)),2)
    rng.shuffle(flips)
    times = np.sort(rng.uniform(0,beta,len(flips)))
    prefactors = []
    D = np.eye(10)
    last = 0.
    for t,r in zip(times,flips):
        p = J*(1+z[(r+1)%5])
        prefactors.append(p)
        F = p*np.eye(10)
        F[r,r] += g
        D = F @ expm((t-last)*Q) @ D
        last = t
        z[r] *= -1
    assert np.array_equal(z,initial)
    # The common positive visible diagonal action cancels in the comparison.
    direct = np.trace(expm((beta-last)*Q) @ D)
    total = 0.
    for choice in itertools.product([0,1],repeat=len(flips)):
        keep = np.flatnonzero(choice)
        factor = np.prod(np.where(choice,g,prefactors))
        w = factor*grouped(times[keep],flips[keep].tolist(),beta)
        assert w >= 0
        total += w
    worst = max(worst, abs(total-direct)/max(1.,abs(direct)))
assert worst < 1e-11
print("Maximum scaled absolute error over 200 histories", worst)

# Full one-cell exact diagonalization. Only the hidden-site Q jumps
# can change sign. Its diagonal is positive in this convention.
T = np.zeros((32,32))
V = np.zeros((320,320))
for s in range(32):
    z = [1-2*((s>>k)&1) for k in range(5)]
    for r in range(5):
        sp = s^(1<<r)
        T[s,s] += J*z[r]*z[(r+1)%5]
        T[sp,s] += J*(1+z[(r+1)%5])
        V[32*r+sp,32*r+s] += g
A = np.kron(Q,np.eye(32))+np.kron(np.eye(10),T)+V
assert np.allclose(A,A.T)
absolute = np.kron(abs(Q),np.eye(32))+np.kron(np.eye(10),T)+V
assert np.allclose(absolute,abs(A)-np.diag(np.diag(abs(A)-A)))
for beta in (1.,4.,8.):
    print("One-cell average sign at beta",beta,
          np.exp(logsumexp(beta*eigvalsh(A))-logsumexp(beta*eigvalsh(absolute))))
