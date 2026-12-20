#!/bin/bash
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
export OPENBLAS_NUM_THREADS=1
sed 's/753311+N/26410367+N/' ../probe_trace.cpp > "$work/p.cpp"
g++ -O3 -std=c++17 "$work/p.cpp" -o "$work/p"
pids=()
for n in 4 32;do
  r=40000; if [ $n = 32 ];then r=7000;fi
  for a in 0 1;do "$work/p" "$n" "$a" "$r" >"$work/${n}_$a.dat" & pids+=($!);done
done
python3 prefix.py >prefix.txt
g++ -O3 -std=c++17 fermion.cpp -o "$work/f"
"$work/f" 3 0 256 >fermi3.txt
for pid in "${pids[@]}";do wait "$pid";done
sort -nk1,1 -nk2,2 "$work"/*.dat >probe2.txt
