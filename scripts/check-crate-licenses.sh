#!/usr/bin/env bash
# Checks that every crate published to crates.io ships the MIT licence
# text: each publishable workspace crate has a LICENSE identical to the
# root LICENSE, and `cargo package --list` includes it. (Cargo cannot
# include files from outside a crate's directory, so each crate keeps a
# copy.) Also checks python/LICENSE, the copy the Python wheels ship.
# Needs cargo and jq.
set -euo pipefail
cd "$(dirname "$0")/.."

failures=0
fail() {
  echo "check-crate-licenses: $*" >&2
  failures=$((failures + 1))
}

while read -r name dir; do
  if ! cmp -s LICENSE "$dir/LICENSE"; then
    fail "$dir/LICENSE is missing or differs from LICENSE (cp LICENSE $dir/)"
    continue
  fi
  if ! cargo package --list --allow-dirty --locked -p "$name" |
    grep -qx LICENSE; then
    fail "cargo package -p $name does not include LICENSE"
    continue
  fi
  echo "$name: LICENSE ok"
done < <(cargo metadata --no-deps --format-version 1 --locked |
  jq -r '.packages[]
    | select(.publish == null or (.publish | length) > 0)
    | "\(.name) \(.manifest_path | rtrimstr("/Cargo.toml"))"')

if [ -f python/pyproject.toml ] && ! cmp -s LICENSE python/LICENSE; then
  fail "python/LICENSE is missing or differs from LICENSE"
fi

[ "$failures" -eq 0 ] || exit 1
