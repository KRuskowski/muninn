#!/usr/bin/env bash
# Builds and runs the fuzz targets in fuzz/ (needs nightly Rust and
# cargo-fuzz; Linux). See docs/FUZZING.md.
#
# usage: scripts/fuzz.sh [-t seconds] [-j jobs] [target...]
#   -t  run time per target (default 60)
#   -j  parallel fuzzing processes per target (default 1)
#   no targets: every target, one after the other
#
# File-format targets run under AddressSanitizer (they reach the unsafe
# zero-copy and SIMD code); the whole-database and server targets run
# without it, which is about four times faster, so they get further.
#
# Corpora and crash artifacts go to $MUNINN_FUZZ_DIR (default fuzz/work):
# <dir>/corpus/<target>/ and <dir>/artifacts/<target>/. The corpus is
# seeded with valid files on first use. Exits non-zero if any target
# found a crash.
set -euo pipefail
cd "$(dirname "$0")/../fuzz"
secs=60
jobs=1
while getopts "t:j:" o; do
  case $o in
    t) secs=$OPTARG ;;
    j) jobs=$OPTARG ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))
all=(container flat hnsw text payload idmap filter_index manifest tombstone
  wal engine_files engine_wal filter_json schema_json server auth mcp)
targets=("$@")
[ ${#targets[@]} -gt 0 ] || targets=("${all[@]}")
work=${MUNINN_FUZZ_DIR:-$PWD/work}
host=$(rustc +nightly -vV | sed -n 's/^host: //p')
# Each fuzzing process stays on one core; -j adds processes.
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-1}
plain() {
  case $1 in
    engine_files|engine_wal|server|schema_json|auth|mcp) return 0 ;;
    *) return 1 ;;
  esac
}
asan=()
nosan=()
for t in "${targets[@]}"; do
  if plain "$t"; then nosan+=("$t"); else asan+=("$t"); fi
done
for t in "${asan[@]}"; do
  cargo +nightly fuzz build -O --target-dir ../target/fuzz "$t"
done
for t in "${nosan[@]}"; do
  cargo +nightly fuzz build -O -s none --target-dir ../target/fuzz-nosan "$t"
done
if [ ! -d "$work/corpus" ]; then
  cargo +nightly run -q --release --example seeds \
    --target-dir ../target/fuzz-plain -- "$work/corpus"
fi
failed=()
for t in "${targets[@]}"; do
  case $t in
    filter_json|schema_json|server|wal|engine_wal|auth|mcp) max_len=16384 ;;
    *) max_len=65536 ;;
  esac
  if plain "$t"; then
    bin=../target/fuzz-nosan/$host/release
  else
    bin=../target/fuzz/$host/release
  fi
  mkdir -p "$work/corpus/$t" "$work/artifacts/$t" "$work/logs"
  echo "== $t: ${secs}s x $jobs"
  # -fork restarts a crashed or leaking process and keeps going, so one
  # run reports every distinct crash it finds.
  set +e
  "$bin/$t" "$work/corpus/$t" -fork="$jobs" -ignore_crashes=1 \
    -ignore_timeouts=1 -ignore_ooms=1 -max_total_time="$secs" \
    -max_len="$max_len" -timeout=20 -rss_limit_mb=2048 \
    -artifact_prefix="$work/artifacts/$t/" -print_final_stats=1 \
    > "$work/logs/$t.log" 2>&1
  set -e
  tail -n 3 "$work/logs/$t.log"
  if compgen -G "$work/artifacts/$t/*" > /dev/null; then
    failed+=("$t")
    # In -fork mode the inner process's output (the panic message) is
    # lost. Replay each new input on its own and keep what it prints next
    # to it; an input that runs clean then failed only in context.
    for a in "$work/artifacts/$t"/*; do
      case $a in *.log) continue ;; esac
      [ -e "$a.log" ] && continue
      set +e
      RUST_BACKTRACE=1 timeout 300 "$bin/$t" "$a" > "$a.log" 2>&1
      rc=$?
      set -e
      echo "== $(basename "$a"): replay exit $rc"
      grep -E -A3 "panicked|ERROR|SUMMARY" "$a.log" | head -n 12 || true
    done
  fi
done
if [ ${#failed[@]} -gt 0 ]; then
  echo "crashes found: ${failed[*]}" >&2
  exit 1
fi
