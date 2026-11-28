#!/usr/bin/env bash
# Publishes every publishable workspace crate to crates.io.
#
# usage: scripts/publish-crates.sh [--dry-run]
#
# `cargo publish --workspace` packages all crates (a dry run also
# verifies them by building each as crates.io will see it), then uploads them in dependency order and waits for each to appear in the
# index before uploading the crates that depend on it. Crates whose
# version is already on crates.io are excluded, so the script can be run
# again after a partial failure. The upload waits out crates.io's rate
# limit for new crates (see below) for up to $PUBLISH_TIMEOUT_MINUTES
# (default 50) minutes, and retries other failures twice after a
# minute. The upload uses --no-verify: the dry run (which verifies)
# runs first in release.yml. Refuses to start unless
# every crate ships LICENSE (scripts/check-crate-licenses.sh). Needs
# CARGO_REGISTRY_TOKEN unless --dry-run, plus curl and jq.
set -euo pipefail
cd "$(dirname "$0")/.."

dry_run=()
case ${1:-} in
  "") ;;
  --dry-run) dry_run=(--dry-run) ;;
  *)
    echo "usage: scripts/publish-crates.sh [--dry-run]" >&2
    exit 2
    ;;
esac

# Every package must carry the licence text.
scripts/check-crate-licenses.sh

# Verification builds the packaged crates as registry crates, which cargo
# never rebuilds for a version it has compiled before. A reused target
# directory can therefore verify against stale code of an earlier run of
# the same version, so verify in a fresh one.
target_dir=$(mktemp -d)

# Path of a crate's file in the sparse index (lowercase name).
index_path() {
  local n=${1,,}
  case ${#n} in
    1) echo "1/$n" ;;
    2) echo "2/$n" ;;
    3) echo "3/${n:0:1}/$n" ;;
    *) echo "${n:0:2}/${n:2:2}/$n" ;;
  esac
}

# The crates.io sparse index; the release-script tests point it elsewhere
# so that they don't depend on what is already published.
INDEX_URL=${CRATES_INDEX_URL:-https://index.crates.io}

# Whether version $2 of crate $1 is on crates.io.
published() {
  curl -fsS "$INDEX_URL/$(index_path "$1")" 2>/dev/null |
    jq -e --arg v "$2" 'select(.vers == $v)' >/dev/null
}

# "name version" of every workspace crate that may be published.
publishable() {
  cargo metadata --no-deps --format-version 1 --locked |
    jq -r '.packages[]
      | select(.publish == null or (.publish | length) > 0)
      | "\(.name) \(.version)"'
}

# crates.io limits how many new crates one account may publish: a burst
# of 5, then one every 10 minutes. Its 429 answer says when to try
# again; wait until then (an 8-crate first release takes about 30
# minutes) as long as the deadline allows. Other failures are retried
# twice after a minute.
deadline=$(($(date +%s) + ${PUBLISH_TIMEOUT_MINUTES:-50} * 60))
other_failures=0
log=$(mktemp)
trap 'rm -rf "$target_dir" "$log"' EXIT
while :; do
  excludes=()
  todo=()
  while read -r name version; do
    if published "$name" "$version"; then
      echo "$name $version is already on crates.io"
      excludes+=(--exclude "$name")
    else
      todo+=("$name")
    fi
  done < <(publishable)
  if [ ${#todo[@]} -eq 0 ]; then
    echo "every crate is already on crates.io"
    exit 0
  fi
  echo "publishing: ${todo[*]}"
  args=(--workspace --locked --target-dir "$target_dir" "${excludes[@]}")
  if [ ${#dry_run[@]} -gt 0 ]; then
    args+=(--dry-run)
  else
    # The crates-check job verified this commit already; the upload does
    # not build anything while the token is in the environment.
    args+=(--no-verify)
  fi
  if cargo publish "${args[@]}" 2>&1 | tee "$log"; then
    exit 0
  fi
  # A dry run uploads nothing, so a failure will not go away by waiting.
  [ ${#dry_run[@]} -eq 0 ] || exit 1
  now=$(date +%s)
  if grep -qiE '429|too many new crates|published too many' "$log"; then
    when=$(sed -n 's/.*try again after \(.*\) or email.*/\1/p' "$log" |
      tail -n 1)
    until=$(date -d "$when" +%s 2>/dev/null || echo $((now + 660)))
    wait=$((until - now + 10))
    min=${PUBLISH_MIN_WAIT_SECONDS:-30}
    [ "$wait" -ge "$min" ] || wait=$min
    [ "$wait" -le 1200 ] || wait=1200
    echo "crates.io rate limit for new crates: waiting ${wait}s"
  else
    other_failures=$((other_failures + 1))
    if [ "$other_failures" -gt 2 ]; then
      echo "publish-crates: cargo publish failed three times" >&2
      exit 1
    fi
    wait=60
  fi
  if [ $((now + wait)) -gt "$deadline" ]; then
    echo "publish-crates: out of time; re-run the job to publish the" \
      "rest: ${todo[*]}" >&2
    exit 1
  fi
  sleep "$wait"
done
