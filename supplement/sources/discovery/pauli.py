"""Read H directly as one real coefficient and one Pauli string per line.
On the command line the first symbol is site 1, corresponding to the low bit internally.
"""
from discover import Model,bits
from collections import defaultdict
from fractions import Fraction
from argparse import ArgumentParser

def model_from_h(lines):
    d=defaultdict(Fraction); n=None
    for line in lines:
        line=line.partition('#')[0].strip()
        if not line:continue
        number,term=line.split()
        if n is None:n=len(term)
        if not len(term)==n or set(term)-set('IXYZ'):raise ValueError(line)
        d[term]+=Fraction(number)
    if not n:raise ValueError('empty Hamiltonian')
    jumps=[];masks=[];names=[]
    for term,coeff in d.items():
        if not coeff:continue
        x=sum(1<<i for i,t in enumerate(term) if t in 'XY')
        z=sum(1<<i for i,t in enumerate(term) if t in 'YZ')
        if x:
            jumps.append((x,z,int(coeff>0))) # off-diagonal coefficient in -H
            names.append(term)
        elif z:masks.append(z)
    return Model(n,jumps,masks),names

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('file')
    p.add_argument('--root',help='basis bit string, site 1 first')
    p.add_argument('--word',help='comma separated chronological Pauli labels',default='')
    args=p.parse_args()
    with open(args.file) as h:M,names=model_from_h(h)
    fmt=lambda x:format(x,'0%db'%M.n)[::-1]
    show=lambda w:','.join(names[i] for i in w)
    print('sites',M.n,'jumps',M.m,'diagonal masks',len(M.diag))
    if M.m!=len(set(M.f)): print('CAUTION: duplicate flip masks. Result applies to the term-resolved expansion.')
    res=M.discover(); print(res['status'])
    if res['status']!='positive':
        print(res['reason'])
        if 'root' in res:
            print('negative fiber representative',fmt(res['root']),show(res['word']))
        return
    K=res['erase']
    print('erase directions',*[fmt(h) for h in K])
    print('residual dimensions',res['dimW'],res['dimU'])
    if args.root is None and not args.word:return
    if args.root is None or len(args.root)!=M.n or set(args.root)-set('01'):raise ValueError('invalid root')
    x=int(args.root[::-1],2)
    w=tuple(names.index(i) for i in args.word.split(',') if i)
    if M.run(x,w)[0]!=x:raise ValueError('open walk')
    y,v=M.partner(x,w,K)
    print('phase',1j**M.run(x,w)[1])
    if (x,w)==(y,v):print('positive singleton')
    else:
        assert M.partner(y,v,K)==(x,w) and (M.run(x,w)[1]-M.run(y,v)[1])%4==2
        print('partner',fmt(y),show(v),'net zero')
    print('larger class signed multiplicity (real,imag)',M.signed_sum(x,w,K))
if __name__=='__main__':main()
