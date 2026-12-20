"""Compare every sampler input and rerun all 128 two-unit replicas in the rotated frame."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess as sp
here=Path(__file__).resolve().parent
a,b=[(here/x).read_bytes().splitlines() for x in ('prefix.dat','rotated.dat')]
assert a[:2]==b[:2] and a[3:]==b[3:]
def support(line):return [int(x)>0 for x in line.split()]
assert support(a[2])==support(b[2])
print('identical dimensions, feature map, terminal support and all 64-bit proposal thresholds')
with TemporaryDirectory() as t:
    (Path(t)/'prefix.dat').write_bytes((here/'rotated.dat').read_bytes())
    sp.run(['c++','-O3','-std=c++17',str(here/'fermion.cpp'),'-o','rotated'],cwd=t,check=True)
    out=sp.check_output(['./rotated','2','0','128'],cwd=t)
    assert out==(here/'fermi2.txt').read_bytes()
    print('all 128 two-unit replicas agree byte for byte using the same seeds on this build')
