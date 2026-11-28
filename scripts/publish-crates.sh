#!/usr/bin/env bash
# Publishes every publishable workspace crate to crates.io.
#
# usage: scripts/publish-crates.sh [--dry-run]
#
# `cargo publish --workspace` packages and verifies all crates first, then
# uploads them in dependency order and waits for each to appear in the
# index before uploading the crates that depend on it. Crates whose
# version is already on crates.io are excluded, so the script can be run
# again after a partial failure; a failed upload is retried twice after
# a minute (the usual cause is a slow index). Needs CARGO_REGISTRY_TOKEN
# unless --dry-run, plus curl and jq.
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

# Whether version $2 of crate $1 is on crates.io.
published() {
  curl -fsS "https://index.crates.io/$(index_path "$1")" 2>/dev/null |
    jq -e --arg v "$2" 'select(.vers == $v)' >/dev/null
}

# "name version" of every workspace crate that may be published.
publishable() {
  cargo metadata --no-deps --format-version 1 --locked |
    jq -r '.packages[]
      | select(.publish == null or (.publish | length) > 0)
      | "\(.name) \(.version)"'
}

for attempt in 1 2 3; do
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
  echo "publishing (attempt $attempt): ${todo[*]}"
  if cargo publish --workspace --locked "${excludes[@]}" "${dry_run[@]}"
  then
    exit 0
  fi
  # A dry run uploads nothing, so a failure will not go away by waiting.
  [ ${#dry_run[@]} -eq 0 ] || exit 1
  [ "$attempt" -lt 3 ] && sleep 60
done
echo "publish-crates: cargo publish failed three times" >&2
exit 1
