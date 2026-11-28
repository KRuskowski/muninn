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
# Turns a copy into an unreleased tree, whatever the checkout's version:
# 0.1.0, with the newest dated changelog section back as "Unreleased".
# The tests below then bump to 1.0.0 as they did before the first release.
unrelease() {
  sed -i '/^\[workspace\.package\]/,/^\[/s/^version = ".*"/version = "0.1.0"/' \
    "$1/Cargo.toml"
  sed -i -E '/path = "crates\//s/version = "[^"]*"/version = "0.1.0"/' \
    "$1/Cargo.toml"
  python3 - "$1/CHANGELOG.md" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
m = re.search(r"^## Unreleased\n\s*(?=^## )", s, re.M)
if m:
  s = s[:m.start()] + s[m.end():]
  s = re.sub(r"^## \d+\.\d+\.\d+ - \d{4}-\d{2}-\d{2}$", "## Unreleased", s,
             count=1, flags=re.M)
# Drop every older released section, so that bumping to 1.0.0 is possible.
m = re.search(r"^## \d+\.\d+\.\d+ - \d{4}-\d{2}-\d{2}$", s, re.M)
if m:
  s = s[:m.start()].rstrip("\n") + "\n"
open(p, "w").write(s)
PY
}

repo=$scratch/repo
copy "$repo"
unrelease "$repo"
cp "$repo/CHANGELOG.md" "$scratch/changelog.before"
old=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' \
  "$repo/Cargo.toml")
mkdir -p "$repo/python"
cat >"$repo/python/pyproject.toml" <<'EOF'
[build-system]
requires = ["maturin>=1.5,<2"]
build-backend = "maturin"

[project]
name = "muninn-vectordb"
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
if (cd "$repo" && scripts/bump-version.sh 1.0.0-rc.1) >/dev/null 2>&1; then
  fail "bump-version accepted a pre-release version"
else
  pass "bump-version refuses a pre-release version"
fi

# A failing step (here cargo) restores every file.
fake=$scratch/fakebin
mkdir -p "$fake"
printf '#!/bin/sh\nexit 101\n' >"$fake/cargo"
chmod +x "$fake/cargo"
before=$(cd "$repo" && cat Cargo.toml Cargo.lock CHANGELOG.md \
  crates/*/Cargo.toml python/pyproject.toml | cksum)
if (cd "$repo" && PATH=$fake:$PATH scripts/bump-version.sh 1.0.0) \
  >/dev/null 2>&1; then
  fail "bump-version succeeded although cargo failed"
fi
after=$(cd "$repo" && cat Cargo.toml Cargo.lock CHANGELOG.md \
  crates/*/Cargo.toml python/pyproject.toml | cksum)
if [ "$before" = "$after" ]; then
  pass "bump-version restores every file when a step fails"
else
  fail "bump-version left changed files behind after a failure"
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
if diff <(sed '/^## /d; /^$/d' "$scratch/changelog.before") \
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
    GITHUB_REPOSITORY=SomeOwner/muninn RELEASE_TAGS=${TAGS:-} \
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
  latest=true publish=true python=true image=$img \
  "docker_tags=$img:1.0.0,$img:1.0,$img:latest"
# "latest" and X.Y only for the highest release (backports keep them).
TAGS=$'v0.9.0\nv1.0.0\nv1.0.0-rc.1\nv2.0.0-rc.1' expect_meta "$repo" v1.0.0 \
  latest=true "docker_tags=$img:1.0.0,$img:1.0,$img:latest"
TAGS=$'v1.0.0\nv1.1.0' expect_meta "$repo" v1.0.0 latest=false \
  "docker_tags=$img:1.0.0,$img:1.0"
TAGS=$'v1.0.4\nv1.1.0' expect_meta "$repo" v1.0.0 latest=false \
  "docker_tags=$img:1.0.0"
first=$(first_item 1.0.0 "$repo/CHANGELOG.md")
expect_line "$scratch/notes" "$first"
expect_line "$scratch/notes" "## Install"
if grep -q 'cargo add muninn-db' "$scratch/notes" &&
  grep -q 'pip install muninn-vectordb' "$scratch/notes"; then
  pass "release notes: crates.io and PyPI instructions"
else
  fail "release notes lack crates.io or PyPI instructions"
fi

expect_meta "$repo" v1.0.0-rc.1 version=1.0.0-rc.1 crate=1.0.0 \
  prerelease=true latest=false publish=true "docker_tags=$img:1.0.0-rc.1"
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
refuse_meta "$repo" v1.0.0-rc.01
refuse_meta "$repo" v1.0.0-rc..1
refuse_meta "$repo" v1.0.0+build.1
expect_meta "$repo" v1.0.0-rc.0 prerelease=true
expect_meta "$repo" v1.0.0-0rc1 prerelease=true

# The unreleased tree: only a pre-release or a dry run, from Unreleased.
orig=$scratch/orig
copy "$orig"
unrelease "$orig"
rm -f "$orig/python/pyproject.toml"
refuse_meta "$orig" "v$old"
expect_meta "$orig" "v$old-rc.1" prerelease=true python=false
expect_meta "$orig" "" "version=$old" publish=false
first=$(first_item Unreleased "$orig/CHANGELOG.md")
expect_line "$scratch/notes" "$first"

# A version section that is empty is refused.
printf '# Changelog\n\n## Unreleased\n\n## %s - 2026-01-01\n\n' "$old" \
  >"$orig/CHANGELOG.md"
refuse_meta "$orig" "v$old"

# --- release.yml ------------------------------------------------------
# Every job downstream of a job with its own `if:` (which may be skipped)
# must use `!cancelled()` with explicit results: GitHub's implicit
# `success()` is false when anything up the chain was skipped, which
# would skip crates.io on a release without Python (actions/runner#491).
# The jobs that publish must also depend, transitively, on every check.
gate=$(python3 - .github/workflows/release.yml <<'EOF'
import re, sys
text = open(sys.argv[1]).read()
jobs_text = text.split("\njobs:\n", 1)[1]
blocks = re.split(r"(?m)^  ([a-z][a-z0-9-]*):\n", jobs_text)[1:]
jobs = {}
for name, body in zip(blocks[0::2], blocks[1::2]):
  m = re.search(r"(?m)^    needs: (.+)$", body)
  needs = re.findall(r"[a-z][a-z0-9-]*", m.group(1)) if m else []
  m = re.search(r"(?m)^    if: (>-\n(?:      .*\n)+|.*\n)", body)
  cond = m.group(1) if m else ""
  jobs[name] = (needs, cond)
def ancestors(job):
  seen = set()
  todo = list(jobs[job][0])
  while todo:
    j = todo.pop()
    if j not in seen:
      seen.add(j)
      todo += jobs[j][0]
  return seen
problems = []
for job, (needs, cond) in jobs.items():
  optional = [a for a in ancestors(job) if jobs[a][1]]
  if optional:
    if "!cancelled()" not in cond:
      problems.append(f"{job}: downstream of {sorted(optional)} without !cancelled()")
    for n in needs:
      if n != "meta" and f"needs.{n}.result" not in cond:
        problems.append(f"{job}: no explicit result check for {n}")
checks = {"binaries", "crates-check", "wheels", "sdist", "docker"}
for job in ("docker-push", "release", "crates", "pypi"):
  if job not in jobs:
    problems.append(f"{job}: no such job")
    continue
  missing = checks - ancestors(job)
  if missing:
    problems.append(f"{job}: does not wait for {sorted(missing)}")
print("\n".join(problems))
EOF
) || gate="the gating check itself failed"
if [ -z "$gate" ]; then
  pass "release.yml: jobs after optional jobs gate on explicit results"
else
  fail "release.yml gating: $gate"
fi
if grep -nE '^\s*(- )?uses: [^ ]+@' .github/workflows/release.yml \
  .github/workflows/release-check.yml | grep -vE '@[0-9a-f]{40} # ' ; then
  fail "release workflows: an action is not pinned to a commit SHA"
else
  pass "release workflows: every action is pinned to a commit SHA"
fi

# --- publish-crates.sh ----------------------------------------------
# A fake cargo answers the first upload with crates.io's rate-limit
# error and the second with success; every other cargo command is real.
# Nothing is uploaded.
real_cargo=$(command -v cargo)
cat >"$fake/cargo" <<EOF
#!/usr/bin/env bash
if [ "\$1" = publish ]; then
  printf '%s\n' "\$*" >>"$scratch/publish-calls"
  if [ ! -f "$scratch/limited" ]; then
    touch "$scratch/limited"
    echo "error: failed to publish muninn-db v1.0.0 to registry at" \
      "https://crates.io: the remote server responded with an error" \
      "(status 429 Too Many Requests): You have published too many new" \
      "crates in a short period of time. Please try again after" \
      "\$(date -u -R -d '-1 minute') or email help@crates.io to have" \
      "your limit increased." >&2
    exit 101
  fi
  exit 0
fi
exec "$real_cargo" "\$@"
EOF
out=$(cd "$repo" && PATH=$fake:$PATH PUBLISH_MIN_WAIT_SECONDS=1 \
  CRATES_INDEX_URL=http://127.0.0.1:9 \
  scripts/publish-crates.sh 2>&1) || fail "publish-crates.sh failed: $out"
if grep -q 'rate limit for new crates: waiting 1s' <<<"$out" &&
  [ "$(wc -l <"$scratch/publish-calls")" = 2 ]; then
  pass "publish-crates.sh waits out the rate limit and retries"
else
  fail "publish-crates.sh did not retry after the rate limit: $out"
fi
if grep -q -- '--no-verify' "$scratch/publish-calls" &&
  ! grep -q -- '--dry-run' "$scratch/publish-calls"; then
  pass "the real upload does not rebuild (--no-verify)"
else
  fail "upload arguments: $(cat "$scratch/publish-calls")"
fi

if [ "$failures" -gt 0 ]; then
  echo "$failures check(s) failed" >&2
  exit 1
fi
echo "all release script checks passed"
