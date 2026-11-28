#!/usr/bin/env bash
# Sets the version of every muninn package and dates the changelog.
#
# usage: scripts/bump-version.sh X.Y.Z
#
# Only release versions: a release candidate is tagged vX.Y.Z-rc.N on the
# commit already bumped to X.Y.Z (see docs/RELEASING.md), so it needs no
# bump of its own.
#
# - Cargo.toml (root): [workspace.package] version, which every crate
#   inherits, and the version of every path dependency.
# - crates/*/Cargo.toml: a literal [package] version or path-dependency
#   version, should a crate have one instead of inheriting.
# - python/pyproject.toml: [project] version, if it sets one statically
#   (with `dynamic = ["version"]` maturin takes it from Cargo.toml).
# - Cargo.lock: the workspace packages' entries (`cargo update -w`).
# - CHANGELOG.md: "## Unreleased" becomes "## X.Y.Z - YYYY-MM-DD" (UTC
#   date, or $RELEASE_DATE), under a new empty "## Unreleased".
#
# If any step fails, every file is restored. Nothing is committed:
# review with `git diff`, then commit. See docs/RELEASING.md.
set -Eeuo pipefail
cd "$(dirname "$0")/.."

die() {
  echo "bump-version: $*" >&2
  exit 1
}

[ $# -eq 1 ] || die "usage: scripts/bump-version.sh X.Y.Z"
new=$1
if [[ $new =~ ^[0-9]+\.[0-9]+\.[0-9]+- ]]; then
  die "$new is a pre-release: tag v$new on the commit bumped to" \
    "${new%%-*} instead (see docs/RELEASING.md)"
fi
[[ $new =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] ||
  die "not a version: $new (want X.Y.Z)"

# The [workspace.package] version of the root Cargo.toml.
old=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' \
  Cargo.toml)
[ -n "$old" ] || die "no [workspace.package] version in Cargo.toml"
[ "$old" != "$new" ] || die "the version is already $new"

date=${RELEASE_DATE:-$(date -u +%Y-%m-%d)}
[[ $date =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || die "bad date: $date"
grep -q '^## Unreleased[[:space:]]*$' CHANGELOG.md ||
  die 'CHANGELOG.md has no "## Unreleased" section'
if grep -qE "^## ${new//./\\.}( |$)" CHANGELOG.md; then
  die "CHANGELOG.md already has a section for $new"
fi

# Every file this script may change is restored if a step fails.
backup=$(mktemp -d)
files=(Cargo.toml Cargo.lock CHANGELOG.md crates/*/Cargo.toml)
[ -f python/pyproject.toml ] && files+=(python/pyproject.toml)
tar -cf "$backup/files.tar" "${files[@]}"
restore() {
  echo "bump-version: failed; restoring ${files[*]}" >&2
  tar -xf "$backup/files.tar"
  rm -rf "$backup"
}
trap restore ERR

# Rewrites file $1 with awk program $3, in which `v` is version $2, and
# reports whether anything changed.
rewrite() {
  local file=$1 version=$2 prog=$3 tmp
  tmp=$(mktemp)
  awk -v v="$version" "$prog" "$file" >"$tmp"
  if cmp -s "$file" "$tmp"; then
    rm -f "$tmp"
  else
    cat "$tmp" >"$file"
    rm -f "$tmp"
    echo "updated $file"
  fi
}

# In [package] / [workspace.package]: the version line. Anywhere: the
# version of a dependency given by path (one-line inline tables).
# shellcheck disable=SC2016 # $0 belongs to awk.
cargo_prog='
  /^\[/ { pkg = ($0 ~ /^\[(workspace\.)?package\][[:space:]]*$/) }
  pkg && /^version[[:space:]]*=[[:space:]]*"/ {
    sub(/"[^"]*"/, "\"" v "\"")
  }
  /path[[:space:]]*=[[:space:]]*"/ && /version[[:space:]]*=[[:space:]]*"/ {
    sub(/version[[:space:]]*=[[:space:]]*"[^"]*"/, "version = \"" v "\"")
  }
  { print }'
for manifest in Cargo.toml crates/*/Cargo.toml; do
  rewrite "$manifest" "$new" "$cargo_prog"
done


pyproject=python/pyproject.toml
# shellcheck disable=SC2016 # $0 belongs to awk.
if [ -f "$pyproject" ] && awk '
    /^\[/ { proj = ($0 ~ /^\[project\][[:space:]]*$/) }
    proj && /^version[[:space:]]*=/ { found = 1 }
    END { exit !found }' "$pyproject"; then
  # shellcheck disable=SC2016 # $0 belongs to awk.
  py_prog='
    /^\[/ { proj = ($0 ~ /^\[project\][[:space:]]*$/) }
    proj && /^version[[:space:]]*=/ { $0 = "version = \"" v "\"" }
    { print }'
  rewrite "$pyproject" "$new" "$py_prog"
fi

# Cargo.lock; this also checks that every path dependency now matches.
cargo update --workspace --quiet
echo "updated Cargo.lock"

# shellcheck disable=SC2016 # $0 belongs to awk.
changelog_prog='
  !done && /^## Unreleased[[:space:]]*$/ {
    print "## Unreleased"; print ""; print "## " v " - " d; done = 1; next
  }
  { print }'
tmp=$(mktemp)
awk -v v="$new" -v d="$date" "$changelog_prog" CHANGELOG.md >"$tmp"
cat "$tmp" >CHANGELOG.md
rm -f "$tmp"
echo "updated CHANGELOG.md: ## $new - $date"

trap - ERR
rm -rf "$backup"
echo "version $old -> $new; review with git diff, then commit"
