#!/bin/bash
set -u
export OPENBLAS_NUM_THREADS=1
out="$(cd "$(dirname "$0")" && pwd)/reruns"
mkdir -p "$out"
cd "$(dirname "$out")/sources" || exit 1
for i in verify_pmr_grouping.py tests/{exact,gridcheck}.py general/{verify,occupations,routes}.py discovery/{tests,extra,hardness}.py extension/{verify_p,obstruction,verify_f,wick,ring}.py positive/{verification,basis,robust,rays,compare}.py cones/{cone_search,twoparticle,gadgets,histogram}.py efficient/{checks,chain}.py; do
log="${i//\//_}.txt"
(cd "$(dirname "$i")" && PYTHONPATH=".:${PYTHONPATH:-}" timeout 135 python3 "$(basename "$i")") > "$out/$log" 2>&1
echo "$i $?"
done | tee "$out/status.txt"
