"""Exact local witness and graph geometry checks, without floating point."""
from collections import defaultdict,Counter
from itertools import product
import math
def geometry():
    # Tilings by hexagons. Port 0 has neighbor (1,0), and port 1 has (0,1).
    v=[(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]
    def cross(a):
        x,y,j=a
        return (x+v[j][0],y+v[j][1],(j+3)%6)
    def inside(a,dx):
        x,y,j=a
        return (x,y,(j+dx)%6)
    # centers 0, e0, e1. Each tile uses two adjacent ports.
    outgoing=[(0,0,0),(1,0,2),(0,1,4)]
    incoming=[cross(outgoing[j-1]) for j in range(3)]
    assert all(inside(a,-1)==b for a,b in zip(incoming,outgoing))
    guards=[inside(a,1) for a in incoming]+[inside(a,-1) for a in outgoing]
    allsites=incoming+outgoing+guards+[cross(a) for a in guards]
    assert len(set(allsites))==18
    print("Face ports",list(zip(incoming,outgoing)),"guards",guards)
def witness(signed=True):
    # Occupation order (L0,R0,L1,R1,L2,R2), then six guard sites.
    # guard partners do not occur between the prescribed outward and return pulses.
    # The guards are empty after the outward pulses.
    main=[(2*j+1,(2*j+2)%6) for j in [0,0,1,1,2,2,0,1,2]]
    edges=[(2*j,2*j+1) for j in range(3)]+[(j,j+6) for j in range(6)]
    # Encode parity exactly. State includes initial state, current state, letter count,
    # number of unrecorded moves, and whether a guard edge was used.
    D={(x,x,0,0,False):1 for x in range(64)}
    survivors=Counter()
    for n in range(19):
        nxt=defaultdict(int)
        for (x,y,i,k,guard),w in D.items():
            if i==9 and y<64:survivors[k,x,y,guard]+=w
            choices=[]
            if i<9:choices.append((*main[i],1))
            if k<9:
                for a,b in edges:
                    choices.extend([(a,b,0),(b,a,0)])
            for a,b,mark in choices:
                if not ((y>>a)&1) or ((y>>b)&1):continue
                u,v=sorted((a,b))
                neg=(y&((1<<v)-(1<<(u+1)))).bit_count()%2
                nxt[x,y^(1<<u)^(1<<v),i+mark,k+1-mark,guard or v>=6]+=w*(-1 if neg and signed else 1)
        D=nxt
    print("signed" if signed else "unsigned",survivors)
    assert list(survivors)==[(9,3,3,False)]
    assert survivors[9,3,3,False]==(-32 if signed else 32)
    print("coefficient incl reverse times 30!",2*survivors[9,3,3,False])
if __name__=='__main__':geometry();witness();witness(False)
