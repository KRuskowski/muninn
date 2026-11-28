#!/usr/bin/env bash
# Works out what a release run builds and publishes, for release.yml.
#
# usage: scripts/release-meta.sh [TAG] NOTES_FILE >>"$GITHUB_OUTPUT"
#
# TAG is the pushed tag (vX.Y.Z or vX.Y.Z-PRE); empty for a dry run,
# which builds the version in Cargo.toml and publishes nothing. Prints
# key=value lines and writes the release notes (the CHANGELOG.md section
# plus install instructions) to NOTES_FILE. Fails, before anything is
# built, if the tag does not match Cargo.toml or the changelog has no
# section for the version.
#
#   version      the release version, from the tag (1.0.0, 1.0.0-rc.1)
#   crate        the version in Cargo.toml, which the binaries report
#   prerelease   true for a tag with a pre-release part (-rc.1)
#   publish      true for a tag push; false for a dry run
#   python       true when python/pyproject.toml exists
#   image        ghcr.io/<owner, lowercase>/muninn
#   docker_tags  comma-separated image tags: X.Y.Z, X.Y and latest for a
#                release; only the exact version for a pre-release
#
# $GITHUB_REPOSITORY_OWNER and $GITHUB_REPOSITORY name the image and the
# links in the notes.
set -euo pipefail
cd "$(dirname "$0")/.."

die() {
  echo "release-meta: $*" >&2
  exit 1
}

[ $# -eq 2 ] || die "usage: scripts/release-meta.sh [TAG] NOTES_FILE"
tag=$1
notes_file=$2

crate=$(sed -n '/^\[workspace\.package\]/,/^\[/s/^version = "\(.*\)"/\1/p' \
  Cargo.toml)
[ -n "$crate" ] || die "no [workspace.package] version in Cargo.toml"

if [ -z "$tag" ]; then
  version=$crate
  publish=false
else
  semver='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)'
  semver+='(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$'
  [[ $tag =~ $semver ]] || die "tag $tag is not vX.Y.Z or vX.Y.Z-PRE"
  version=${tag#v}
  publish=true
fi
base=${version%%-*}
prerelease=false
[ "$version" = "$base" ] || prerelease=true

# A release tag must name the Cargo.toml version. A pre-release tag may
# also name the version it leads up to (v1.0.0-rc.1 on 1.0.0), so the
# candidate that was tested is the commit that gets the release tag.
if [ "$version" != "$crate" ] &&
  ! { [ "$prerelease" = true ] && [ "$base" = "$crate" ]; }; then
  die "tag $tag does not match version $crate in Cargo.toml; run" \
    "scripts/bump-version.sh first (see docs/RELEASING.md)"
fi

# Prints the body of the CHANGELOG.md section whose heading is "## $1"
# or "## $1 - date", without surrounding blank lines.
section() {
  awk -v want="$1" '
    /^## / {
      if (found) exit
      h = substr($0, 4); sub(/[[:space:]]+-[[:space:]].*$/, "", h)
      sub(/[[:space:]]+$/, "", h)
      found = (h == want); next
    }
    found { lines[n++] = $0 }
    END {
      s = 0; while (s < n && lines[s] ~ /^[[:space:]]*$/) s++
      e = n - 1; while (e >= s && lines[e] ~ /^[[:space:]]*$/) e--
      for (i = s; i <= e; i++) print lines[i]
    }' CHANGELOG.md
}

# The section for the version; a pre-release or a dry run may fall back
# to the section it leads up to and then to "Unreleased".
candidates=("$version")
if [ "$prerelease" = true ] || [ "$publish" = false ]; then
  [ "$base" = "$version" ] || candidates+=("$base")
  candidates+=(Unreleased)
fi
body=
for c in "${candidates[@]}"; do
  body=$(section "$c")
  if [ -n "$body" ]; then
    echo "release notes from CHANGELOG.md section \"$c\"" >&2
    break
  fi
done
[ -n "$body" ] || die "CHANGELOG.md has no (non-empty) section for" \
  "$version; run scripts/bump-version.sh first (see docs/RELEASING.md)"

python=false
[ -f python/pyproject.toml ] && python=true

owner=${GITHUB_REPOSITORY_OWNER:-krruskowski}
repo=${GITHUB_REPOSITORY:-$owner/muninn}
image=ghcr.io/${owner,,}/muninn
if [ "$prerelease" = true ]; then
  docker_tags=$image:$version
else
  docker_tags=$image:$version,$image:${version%.*},$image:latest
fi

# shellcheck disable=SC2016 # The backticks are Markdown.
{
  printf '%s\n\n## Install\n\n' "$body"
  printf -- '- Binaries for Linux (x86-64, ARM64; glibc 2.28 or newer) and'
  printf ' Windows (x86-64) are attached below; `SHA256SUMS` lists their'
  printf ' checksums (`sha256sum -c SHA256SUMS --ignore-missing`).\n'
  printf -- '- Docker (linux/amd64, linux/arm64): `docker pull %s:%s`,' \
    "$image" "$version"
  printf ' see [docs/DOCKER.md](https://github.com/%s/blob/%s/docs/DOCKER.md).\n' \
    "$repo" "${tag:-main}"
  if [ "$prerelease" = false ]; then
    printf -- '- Rust: `cargo add muninn-db` (library, imported as'
    printf ' `muninn`) or `cargo install muninn-server` (the `muninn`'
    printf ' command).\n'
    if [ "$python" = true ]; then
      printf -- '- Python: `pip install muninn-db`.\n'
    fi
  else
    printf -- '- This is a pre-release: it is not published on crates.io'
    printf ' or PyPI.\n'
  fi
} >"$notes_file"

cat <<EOF
version=$version
crate=$crate
prerelease=$prerelease
publish=$publish
python=$python
image=$image
docker_tags=$docker_tags
EOF
