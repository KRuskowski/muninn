#!/bin/bash
# One measurement session: muninn (new, base), hnswlib, faiss on three
# datasets, at 16 threads (all CPUs) and 4 threads (CPUs 0,1,8,9 = two
# physical cores), several builds each, full ef sweep.
set -u
S=~/pb/session; mkdir -p $S/logs
EFS=10,16,24,32,48,64,96,128,192,256,384,512
py=(~/benchenv/bin/python -I ~/work/muninn-perf-build/crates/muninn-bench/scripts/run_ann.py)
export BENCH_RUSTFLAGS="-C target-cpu=native" BENCH_RUSTC="$(rustc --version)"
export BENCH_MACHINE_TYPE=c4-standard-16
run() { # cpus threads rep engine ds
  local cpus=$1 th=$2 rep=$3 e=$4 ds=$5
  local out=$S/t$th/$e/rep$rep; mkdir -p $out ~/pb/swork
  local log=$S/logs/t$th-$e-$ds-rep$rep.log
  echo "$(date -u +%T) start t$th $e $ds rep$rep" >> $S/progress
  export BENCH_CPUS=$cpus
  case $e in
    muninn-new) BENCH_GIT_COMMIT=c8cc0eb taskset -c $cpus ~/pb/bin/muninn-bench-new hnsw --data ~/datasets/$ds --ef $EFS --threads $th --runs 1 --work-dir ~/pb/swork --out-dir $out > $log 2>&1 ;;
    muninn-base) BENCH_GIT_COMMIT=ac3828c8c74ad6b01aa6b0285779c6df2fd0e952 taskset -c $cpus ~/pb/bin/muninn-bench-base hnsw --data ~/datasets/$ds --ef $EFS --threads $th --runs 1 --work-dir ~/pb/swork --out-dir $out > $log 2>&1 ;;
    hnswlib|faiss) taskset -c $cpus "${py[@]}" --engine $e --data ~/datasets/$ds --ef $EFS --threads $th --runs 1 --work-dir ~/pb/swork --out-dir $out > $log 2>&1 ;;
  esac
  echo "$(date -u +%T) done  t$th $e $ds rep$rep rc=$? $(grep -m1 -E "built in|build" $log | head -c 120)" >> $S/progress
  rm -f ~/pb/swork/*
}
taskset -c 0-15 ~/pb/bin/muninn-bench-new sysinfo > $S/system.json
for cfg in "0-15 16 3" "0,1,8,9 4 2"; do
  set -- $cfg; cpus=$1; th=$2; reps=$3
  for rep in $(seq 1 $reps); do
    for ds in sift-128-euclidean glove-100-angular nytimes-256-angular; do
      for e in muninn-new muninn-base hnswlib faiss; do
        run $cpus $th $rep $e $ds
      done
    done
  done
done
echo "$(date -u +%T) SESSION DONE" >> $S/progress
