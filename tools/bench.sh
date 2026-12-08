#!/bin/sh
# Three timed runs; prints each and the median tokens/sec.
set -e
MODEL=${1:-model/demo26m.bin}
N=${2:-128}
PROMPT=${3:-"The capital of France is"}
i=0
while [ $i -lt 3 ]; do
  ./dorm -m "$MODEL" -p "$PROMPT" -n "$N" --greedy --stats >/dev/null 2>/tmp/dorm_bench.$$
  grep -o 'tok_s=[0-9.]*' /tmp/dorm_bench.$$
  i=$((i + 1))
done
rm -f /tmp/dorm_bench.$$
