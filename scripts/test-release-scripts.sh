#!/usr/bin/env bash
# Tests bump-version.sh and release-meta.sh on a scratch copy of the
# repository. Needs cargo (with network access for `cargo update`).
set -euo pipefail
cd "$(dirname "$0")/.."

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
failures=0

pass() { echo "ok: $*"; }
fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}
# expect_line FILE LINE: FILE has exactly this line.
expect_line() {
  if grep -qxF -- "$2" "$1"; then pass "$1: $2"; else fail "$1 lacks: $2"; fi
}

# A copy of the working tree without build output and history.
copy() {
  mkdir -p "$1"
  tar --exclude=./target --exclude=./.git --exclude='./python/dist' -cf - . |
    tar -xf - -C "$1"
}

# --- bump-version.sh -------------------------------------------------
repo=$scratch/repo
copy "$repo"
old=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' \
  "$repo/Cargo.toml")
mkdir -p "$repo/python"
cat >"$repo/python/pyproject.toml" <<'EOF'
[build-system]
requires = ["maturin>=1.5,<2"]
build-backend = "maturin"

[project]
name = "muninn-db"
version = "0.0.0"

[tool.maturin]
version = "do-not-touch"
EOF

if (cd "$repo" && scripts/bump-version.sh 1.0) >/dev/null 2>&1; then
  fail "bump-version accepted 1.0"
else
  pass "bump-version refuses 1.0"
fi
if (cd "$repo" && scripts/bump-version.sh "$old") >/dev/null 2>&1; then
  fail "bump-version accepted the current version"
else
  pass "bump-version refuses the current version"
fi

(cd "$repo" && RELEASE_DATE=2026-12-01 scripts/bump-version.sh 1.0.0)
expect_line "$repo/Cargo.toml" 'version = "1.0.0"'
n_path=$(grep -c 'path = "crates/' "$repo/Cargo.toml")
n_new=$(grep 'path = "crates/' "$repo/Cargo.toml" | grep -c 'version = "1.0.0"')
if [ "$n_path" -gt 0 ] && [ "$n_path" = "$n_new" ]; then
  pass "all $n_path path dependencies are 1.0.0"
else
  fail "$n_new of $n_path path dependencies are 1.0.0"
fi
for crate in "$repo"/crates/*/Cargo.toml; do
  name=$(awk -F'"' '/^name = "/ { print $2; exit }' "$crate")
  if grep -A1 -xF "name = \"$name\"" "$repo/Cargo.lock" |
    grep -qxF 'version = "1.0.0"'; then
    pass "Cargo.lock: $name 1.0.0"
  else
    fail "Cargo.lock: $name is not 1.0.0"
  fi
done
expect_line "$repo/python/pyproject.toml" 'version = "1.0.0"'
expect_line "$repo/python/pyproject.toml" 'version = "do-not-touch"'
if [ "$(grep -m2 '^## ' "$repo/CHANGELOG.md" | tr '\n' '|')" = \
  "## Unreleased|## 1.0.0 - 2026-12-01|" ]; then
  pass "CHANGELOG: Unreleased moved to 1.0.0 - 2026-12-01"
else
  fail "CHANGELOG headings: $(grep -m3 '^## ' "$repo/CHANGELOG.md")"
fi
if diff <(sed '/^## /d; /^$/d' CHANGELOG.md) \
  <(sed '/^## /d; /^$/d' "$repo/CHANGELOG.md") >/dev/null; then
  pass "CHANGELOG: only headings changed"
else
  fail "CHANGELOG: more than the headings changed"
fi

# --- release-meta.sh -------------------------------------------------
# first_item HEADING FILE: the first list item of section "## HEADING".
first_item() {
  awk -v h="## $1" 'index($0, h) == 1 { s = 1; next }
    s && /^## / { exit }
    s && /^- / { print; exit }' "$2"
}
# meta DIR TAG: runs release-meta.sh, output in $scratch/out, notes in
# $scratch/notes.
meta() {
  (cd "$1" && GITHUB_REPOSITORY_OWNER=SomeOwner \
    GITHUB_REPOSITORY=SomeOwner/muninn \
    scripts/release-meta.sh "$2" "$scratch/notes") >"$scratch/out" 2>/dev/null
}
expect_meta() {
  local dir=$1 tag=$2
  shift 2
  if ! meta "$dir" "$tag"; then
    fail "release-meta refused tag '$tag'"
    return
  fi
  for kv in "$@"; do expect_line "$scratch/out" "$kv"; done
}
refuse_meta() {
  if meta "$1" "$2"; then
    fail "release-meta accepted tag '$2' at $(basename "$1")"
  else
    pass "release-meta refuses tag '$2' at $(basename "$1")"
  fi
}

img=ghcr.io/someowner/muninn
expect_meta "$repo" v1.0.0 version=1.0.0 crate=1.0.0 prerelease=false \
  publish=true python=true image=$img \
  "docker_tags=$img:1.0.0,$img:1.0,$img:latest"
first=$(first_item 1.0.0 "$repo/CHANGELOG.md")
expect_line "$scratch/notes" "$first"
expect_line "$scratch/notes" "## Install"
if grep -q 'cargo add muninn-db' "$scratch/notes" &&
  grep -q 'pip install muninn-db' "$scratch/notes"; then
  pass "release notes: crates.io and PyPI instructions"
else
  fail "release notes lack crates.io or PyPI instructions"
fi

expect_meta "$repo" v1.0.0-rc.1 version=1.0.0-rc.1 crate=1.0.0 \
  prerelease=true publish=true "docker_tags=$img:1.0.0-rc.1"
expect_line "$scratch/notes" "$first"
install=$(sed -n '/^## Install$/,$p' "$scratch/notes")
if grep -q 'cargo add\|pip install' <<<"$install"; then
  fail "pre-release notes offer crates.io or PyPI"
else
  pass "pre-release notes do not offer crates.io or PyPI"
fi
expect_meta "$repo" "" version=1.0.0 publish=false prerelease=false
refuse_meta "$repo" v1.0.1
refuse_meta "$repo" v1.0.1-rc.1
refuse_meta "$repo" 1.0.0
refuse_meta "$repo" v1.0
refuse_meta "$repo" v01.0.0

# The unreleased tree: only a pre-release or a dry run, from Unreleased.
orig=$scratch/orig
copy "$orig"
rm -f "$orig/python/pyproject.toml"
refuse_meta "$orig" "v$old"
expect_meta "$orig" "v$old-rc.1" prerelease=true python=false
expect_meta "$orig" "" "version=$old" publish=false
first=$(first_item Unreleased CHANGELOG.md)
expect_line "$scratch/notes" "$first"

# A version section that is empty is refused.
printf '# Changelog\n\n## Unreleased\n\n## %s - 2026-01-01\n\n' "$old" \
  >"$orig/CHANGELOG.md"
refuse_meta "$orig" "v$old"

if [ "$failures" -gt 0 ]; then
  echo "$failures check(s) failed" >&2
  exit 1
fi
echo "all release script checks passed"
