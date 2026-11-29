#!/usr/bin/env bash
# Checks that every crate published to crates.io ships the MIT licence
# text and its own README: each publishable workspace crate has a LICENSE
# identical to the root LICENSE and a README.md with the package guide,
# and `cargo package --list` includes both. (Cargo cannot include files
# from outside a crate's directory, so each crate keeps a copy of the
# licence.) Also checks python/LICENSE, the copy the Python wheels ship.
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
  files=$(cargo package --list --allow-dirty --locked -p "$name")
  if ! grep -qx LICENSE <<<"$files"; then
    fail "cargo package -p $name does not include LICENSE"
    continue
  fi
  # crates.io shows this README on the crate's page: each crate has its
  # own, which says which muninn package to use.
  if [ ! -f "$dir/README.md" ] || ! grep -qx README.md <<<"$files" ||
    ! grep -q "Which package do I need" "$dir/README.md"; then
    fail "$dir/README.md is missing, not packaged, or lacks the package guide"
    continue
  fi
  echo "$name: LICENSE and README ok"
done < <(cargo metadata --no-deps --format-version 1 --locked |
  jq -r '.packages[]
    | select(.publish == null or (.publish | length) > 0)
    | "\(.name) \(.manifest_path | rtrimstr("/Cargo.toml"))"')

if [ -f python/pyproject.toml ] && ! cmp -s LICENSE python/LICENSE; then
  fail "python/LICENSE is missing or differs from LICENSE"
fi

[ "$failures" -eq 0 ] || exit 1
