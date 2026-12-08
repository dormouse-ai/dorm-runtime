#!/bin/sh
# Five timed runs; prints each and the median tokens/sec.
set -e
MODEL=${1:-model/demo26m.bin}
N=${2:-128}
PROMPT=${3:-"The capital of France is"}
THREADS=${THREADS:-8}
KERNEL=${KERNEL:-packed}
i=0
: > /tmp/dorm_vals.$$
while [ $i -lt 5 ]; do
  ./dorm -m "$MODEL" -p "$PROMPT" -n "$N" --greedy --stats \
      --threads "$THREADS" --kernel "$KERNEL" >/dev/null 2>/tmp/dorm_bench.$$
  v=$(sed -n 's/.*tok_s=\([0-9.]*\).*/\1/p' /tmp/dorm_bench.$$)
  echo "tok_s=$v"
  echo "$v" >> /tmp/dorm_vals.$$
  i=$((i + 1))
done
echo -n "median tok_s="
sort -n /tmp/dorm_vals.$$ | sed -n '3p'
rm -f /tmp/dorm_bench.$$ /tmp/dorm_vals.$$
