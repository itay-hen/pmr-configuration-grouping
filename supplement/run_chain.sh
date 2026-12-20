#!/bin/bash
set -eu
cd "$(dirname "$0")"
out="${1:-traces}"
mkdir -p "$out"
c++ -O3 -std=c++17 chain_mc.cpp -o "$out/chain_mc"
for N in 1 2 4 8 16 32; do
  count=6000
  if [ "$N" = 16 ]; then count=4000; fi
  if [ "$N" = 32 ]; then count=2500; fi
  for step in 4 0 1 2 3; do
    for i in {0..7}; do
      "$out/chain_mc" "$N" "$step" "$i" 500 "$count" > "$out/${N}_${step}_${i}.dat" &
    done
    for pid in $(jobs -p); do wait "$pid"; done
    echo "completed N=$N step=$step"
  done
done
rm "$out/chain_mc"
