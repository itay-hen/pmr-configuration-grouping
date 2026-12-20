import itertools, numpy as np
# Hamiltonian in uniformization -H+(3V/2)N. sectors indexed by occupied masks ascending.
def edges(m):
    return [(6*b+j,6*b+(j+1)%6)for b in range(m) for j in range(6)]+[(6*b+j,6*((b+1)%m)+(j+3)%6)for b in range(m) for j in [0,2,4]]
def entry(a,b,x):
    return (-1)**(x&((1<<max(a,b))-(1<<(min(a,b)+1)))).bit_count()
def make(V):
    with open('spectra%d.txt'%V,'w') as o:
        for fermion in range(2):
            for k in range(7):
                states=[x for x in range(64) if x.bit_count()==k]
                A=np.zeros((len(states),)*2)
                for i,x in enumerate(states):
                    for a,b in edges(1)[:6]:
                        if (x>>a&1)==(x>>b&1):continue
                        A[i,i]+=V/2
                        A[i,states.index(x^(1<<a)^(1<<b))]=entry(a,b,x) if fermion else 1
                w,P=np.linalg.eigh(A)
                np.savetxt(o,w)
                np.savetxt(o,P)
if __name__=='__main__':
    for V in [1,2,3]:make(V)
    for m in [2,3]:
        A=np.zeros((6*m,6*m),int)
        for a,b in edges(m):A[a,b]=A[b,a]=1
        print(m, [np.linalg.matrix_power(A,k)[0,0]for k in range(2,7)])

