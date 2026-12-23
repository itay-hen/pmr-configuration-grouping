def sh(n,r,k):
    if n==3:return(r+1)%3
    if n==7:return(r+[1,2,4][k])%7
    if n in(4,9):
        q={4:2,9:3}[n];x,y=r%q,r//q;dx,dy=[(1,0),(0,1),(-1,-1)][k];return (y+dy)%q*q+(x+dx)%q
    eq=lambda dx,dy:(4*dx+2*dy)%12==0 and (-2*dx+2*dy)%12==0
    rep=[]
    for x in range(12):
        for y in range(12):
            if len(rep)<12 and not any(eq(x-a,y-b) for a,b in rep):rep.append((x,y))
    x=rep[r][0]+[1,0,-1][k];y=rep[r][1]+[0,1,-1][k]
    return next(i for i,(a,b) in enumerate(rep) if eq(x-a,y-b))
for n in((3,4,7,9,12) if __name__=="__main__" else ()):
    L=6*n;A=[set() for _ in range(L)];E=0
    for r in range(n):
        for j in range(6):
            a,b=6*r+j,6*r+(j+1)%6;A[a].add(b);A[b].add(a)
        for k in range(3):
            a,b=6*r+2*k,6*sh(n,r,k)+(2*k+3)%6;A[a].add(b);A[b].add(a)
    c={}
    def go(s,p):
        for w in A[p[-1]]:
            if w==s and len(p)>2:c[len(p)]=c.get(len(p),0)+1
            elif w>s and w not in p and len(p)<10:go(s,p+[w])
    for s in range(L):go(s,[s])
    print(n,L,sorted((k,x//2) for k,x in c.items()),'faces',3*n,{len(x) for x in A})
