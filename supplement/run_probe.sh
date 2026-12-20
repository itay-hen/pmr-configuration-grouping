#!/bin/bash
set -eu
cd "$(dirname "$0")"
exe=$(mktemp)
tmp=$(mktemp -d)
trap 'rm -f "$exe"; rm -r "$tmp"' EXIT
c++ -std=c++17 -O3 probe_trace.cpp -o "$exe"
for n in 32 16 8 4 2 1; do
  r=40000
  if [ "$n" = 32 ]; then r=7000; fi
  if [ "$n" = 16 ]; then r=12000; fi
  for a in 0 1;do
    "$exe" "$n" "$a" "$r" > "$tmp/${n}_${a}" &
    ids+=("$!")
  done
done
for pid in "${ids[@]}";do wait "$pid";done
echo 'N abs samples ratio se V_per_block se ESS max_fraction'
sort -nk1,1 -nk2,2 "$tmp"/*
