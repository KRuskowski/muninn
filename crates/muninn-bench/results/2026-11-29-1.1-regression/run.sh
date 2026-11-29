#!/usr/bin/env bash
# The 1.0.2-vs-1.1 regression comparison: both trees' muninn-bench
# (release, -C target-cpu=native, built from origin/main and from the
# muninn-1-1 branch) run in one session on the same VM, alternating step
# by step, pinned to the physical cores 0-3 (their SMT siblings 8-11 and
# every other core left idle), so "all threads" is 4.
#
#   BASE=~/work/muninn-1-1-base NEW=~/work/muninn-1-1 run.sh OUT_DIR
set -uo pipefail
out=$1
base=${BASE:?}/target-bench/release/muninn-bench
new=${NEW:?}/target-bench/release/muninn-bench
data=${DATA:-$HOME/datasets}
work=${WORK:-$HOME/bench-work-1-1}
efs=10,16,24,32,48,64,96,128,192,256,384,512
pin=(taskset -c 0-3)
export BENCH_CPUS=0-3 BENCH_RUSTFLAGS="-C target-cpu=native"
export BENCH_MACHINE_TYPE=$(curl -s -m 2 -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/machine-type \
  2>/dev/null | sed 's|.*/||')
mkdir -p "$out/1.0.2/logs" "$out/1.1/logs" "$work"
run() { # tree step args...
  local tree=$1 step=$2; shift 2
  local bin=$base; [ "$tree" = 1.1 ] && bin=$new
  export BENCH_LABEL="$tree" BENCH_GIT_COMMIT=${COMMITS[$tree]}
  echo "=== $tree $step $(date -u +%T)" >&2
  "${pin[@]}" "$bin" "$step" "$@" --threads 4 --runs 3 --k 10 \
    --work-dir "$work" --out-dir "$out/$tree" \
    > "$out/$tree/logs/$step.log" 2>&1 || echo "FAILED $tree $step" >&2
}
declare -A COMMITS=([1.0.2]=${BASE_COMMIT:-unknown} [1.1]=${NEW_COMMIT:-unknown})
for tree in 1.0.2 1.1; do
  bin=$base; [ "$tree" = 1.1 ] && bin=$new
  "${pin[@]}" "$bin" sysinfo > "$out/$tree/system.json"
done
sift=$data/sift-128-euclidean
ms=$data/msmarco-passage
for tree in 1.0.2 1.1; do
  run $tree hnsw --data "$sift" --m 16 --efc 200 --ef $efs --quant none
done
for tree in 1.0.2 1.1; do
  run $tree engine-vector --data "$sift" --m 16 --efc 200 --ef $efs \
    --batch 1000 --durability each
done
for tree in 1.0.2 1.1; do
  run $tree engine-text --collection "$ms/collection.tsv" \
    --queries "$ms/queries.dev.small.tsv" --limit 1000000 \
    --analyzer default --batch 1000 --durability each
done
echo "=== done $(date -u +%T)" >&2
