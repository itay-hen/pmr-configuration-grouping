#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 prefix.py >prefix.txt
c++ -O3 -std=c++17 fermion.cpp -o fermion
pids=()
for j in 0 1 2 3;do ./fermion 512 $((j*8)) $((j*8+8)) >"part$j.dat" & pids+=($!);done
./fermion 2 0 128 >fermi2.txt & pids+=($!)
./fermion 8 0 64 >fermi8.txt & pids+=($!)
./fermion 32 0 48 >fermi32.txt & pids+=($!)
for pid in "${pids[@]}";do wait "$pid";done
cat part{0,1,2,3}.dat >fermi512.txt
rm part{0,1,2,3}.dat
wc -l fermi*.txt
