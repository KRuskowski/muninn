# Releasing muninn

A release is made by pushing a version tag. The workflow `.github/workflows/release.yml` then builds, checks and publishes everything:

| what | where | release `vX.Y.Z` | pre-release `vX.Y.Z-rc.N` | manual run (dry run) |
|---|---|---|---|---|
| `muninn` binaries: Linux x86-64 and ARM64 (`.tar.gz`), Windows x86-64 (`.zip`), each with LICENSE, README and CHANGELOG, plus `SHA256SUMS` | GitHub release | yes; marked latest if it is the highest version | yes, marked pre-release | built and checked only |
| Docker image, linux/amd64 + linux/arm64 (how to run it: [DOCKER.md](DOCKER.md)) | `ghcr.io/<owner>/muninn`, and `docker.io/<DOCKERHUB_USERNAME>/muninn` when the `dockerhub` environment is set up | tag `X.Y.Z`; `X.Y` if it is the highest `X.Y.*`; `latest` if it is the highest release (so a backport such as 1.0.5 after 1.1.0 moves neither `latest` nor the GitHub "Latest" mark) | tag `X.Y.Z-rc.N` only | built and smoke-tested only |
| Rust crates (`muninn-db`, `muninn-server`, `muninn-core`, ...) | crates.io | yes | **no** | `cargo publish --dry-run` only |
| Python wheels (manylinux x86_64/aarch64, Windows x64; abi3) and sdist, once `python/pyproject.toml` exists | PyPI, package `muninn-vectordb` | yes | **no** | built and checked only |

Release notes are the CHANGELOG.md section of the version, followed by install instructions.

## One-time setup

- Two GitHub environments (Settings, Environments), each limited to tags matching `v*` (Deployment branches and tags: Selected, tag pattern `v*`), holding the tokens as environment secrets, not repository secrets:
  - `crates-io` with `CARGO_REGISTRY_TOKEN` (a crates.io token with the publish-new and publish-update scopes). Only the `publish to crates.io` job runs in it.
  - `pypi` with `PYPI_API_TOKEN` (a PyPI token; scope it to the `muninn-vectordb` project after the first upload). Only the `publish to PyPI` job runs in it.

  - `dockerhub` with the secret `DOCKERHUB_TOKEN` (a Docker Hub access token with read and write access) and the variable `DOCKERHUB_USERNAME`. The `push docker image` job runs in it; without them the image goes to ghcr.io only.

  Required reviewers can be added to either environment to approve each upload.
- Recommended later: trusted publishing (OpenID Connect) instead of long-lived tokens. For PyPI, configure the publisher (workflow `release.yml`, environment `pypi`), add `id-token: write` to the `pypi` job's permissions and remove its `password` line. crates.io offers trusted publishing as well (`rust-lang/crates-io-auth-action`).
- GitHub's "immutable releases" setting may be on: the workflow creates the release as a draft, uploads every asset and only then publishes it.
- After the first image push, make the package public: the package `muninn` on the owner's GitHub profile, Package settings, Change visibility. The image label links it to the repository.
- The ARM64 jobs run on GitHub's `ubuntu-24.04-arm` runners, which are free for public repositories.

## Making a release

1. **Check main.** CI is green. Optionally do a dry run: Actions, `release`, Run workflow, on `main`. It builds every binary, image, crate and wheel and publishes nothing.
2. **Bump the version** on a branch:

   ```sh
   git switch -c release-1.0.0 main
   scripts/bump-version.sh 1.0.0
   ```

   Only release versions are accepted (a release candidate needs no bump, see step 3). This sets the version of every crate (the Python package takes it from there), updates Cargo.lock and renames the CHANGELOG "Unreleased" section to "1.0.0 - today's date" under a new empty "Unreleased". Read the new section as a user would: it becomes the release notes. Tidy it (merge duplicate lines from parallel work, order by importance), run `scripts/check.sh`, commit ("Release 1.0.0") and merge the pull request.
3. **Optionally, a release candidate.** Tag the merge commit `v1.0.0-rc.1` and push the tag (see below). It produces a GitHub pre-release and the image `ghcr.io/<owner>/muninn:1.0.0-rc.1`, nothing on crates.io or PyPI. The binaries report version 1.0.0, so the commit that passed as the candidate can be tagged as the release unchanged. Further candidates are `-rc.2` and so on.
4. **Tag the release** on the merge commit in `main` and push the tag:

   ```sh
   git tag -s v1.0.0 -m "muninn 1.0.0"
   git push origin v1.0.0
   ```

5. **Watch the run** (Actions, `release`). The jobs, in order:
   - `version and release notes`: checks that the tag matches the version in Cargo.toml, that CHANGELOG.md has a section for it and, for a release, that the tagged commit is on the default branch; fails otherwise, before anything is built. It also decides whether the release becomes "latest".
   - `binary ...` (three platforms), `crates (dry run)`, `wheel ...`, `python sdist`, `docker image`: build everything and check it. Linux binaries must run on glibc 2.28, the Windows binary must not need the Visual C++ runtime, every binary must report the right version and answer an HTTP request; the binaries staged for the image are checked for their architecture, and the image is started on both platforms and checked (refuses to start without an API key; version, API key, host check, backups over HTTP off by default, data surviving a restart, clean stop); every crate is packaged (with its LICENSE) and compiled as crates.io will see it; every wheel, and the sdist built from source, passes the pytest suite in a clean virtual environment.
   - `push docker image`: only once every check above passed, builds the image again from the same binaries and the digest-pinned base, and pushes it.
   - `GitHub release`: creates the release as a draft with the archives and `SHA256SUMS`, then publishes it.
   - `publish to crates.io` and `publish to PyPI`: last, because they cannot be undone. The crates are uploaded without building them again (`--no-verify`; `crates (dry run)` verified the same commit), in dependency order. **The first release takes about 30 minutes here:** crates.io lets an account publish 5 new crates at once and then one every 10 minutes, and all 8 crates are new; the job waits as crates.io asks (up to 50 minutes, job limit 60). If it still runs out of time, re-run it: published crates are skipped.
6. **Check the result**: the release page and its assets (`sha256sum -c SHA256SUMS --ignore-missing` after downloading), `docker run --rm ghcr.io/<owner>/muninn:1.0.0 --version`, the crates on crates.io (and their docs on docs.rs a little later), the project on PyPI.

## When something fails

Fix the cause, then use "Re-run failed jobs". Every job can be re-run safely: a draft GitHub release gets its assets replaced (a published one too, unless immutable releases are on, in which case the job says so), crates that are already on crates.io are skipped, files already on PyPI are skipped, and the image tags are pushed again. Only one release run happens at a time; a second tag waits for the first.

If the fix needs a code change:

- **Nothing published to crates.io or PyPI yet:** delete the GitHub release and the tag (`gh release delete v1.0.0 --cleanup-tag`), merge the fix, tag again. A pushed image tag is overwritten by the next push.
- **Some crates already on crates.io:** a published version can never be replaced. Release the fix as the next patch version (`scripts/bump-version.sh 1.0.1`). If a published version is broken, yank it: `cargo yank --version 1.0.0 <crate>`.

## Testing the release workflow

Before the first real release, test the workflow on a pre-release tag. The tag has to name the version in Cargo.toml (or be a pre-release of it), and point to a commit that contains `release.yml`. Before the 1.0.0 bump the version is 0.1.0, so:

```sh
git tag v0.1.0-rc.1 <commit on GitHub that has release.yml>
git push origin v0.1.0-rc.1
```

Expected: every build job green; a GitHub pre-release "muninn 0.1.0-rc.1" with three archives and `SHA256SUMS`, notes taken from "Unreleased"; the image `ghcr.io/<owner>/muninn:0.1.0-rc.1`; the wheels and the sdist built and tested if the tagged commit has `python/pyproject.toml` (skipped otherwise); `publish to crates.io` and `publish to PyPI` skipped. After the 1.0.0 bump, `v1.0.0-rc.1` works the same way. Clean up afterwards with `gh release delete v0.1.0-rc.1 --cleanup-tag` and by deleting the image version under the package's settings.

The crates.io and PyPI uploads can only be tested for real by a release; their dry-run equivalents (`crates (dry run)`, the wheel checks) run on every tag and manual run.

## Platforms

- Linux x86-64 and ARM64: glibc 2.28 or newer (Debian 10, Ubuntu 20.04, RHEL 8 and later). The binaries are linked against that glibc version with `cargo zigbuild`; SIMD kernels are chosen at run time, so one binary serves every processor generation.
- Windows x86-64: Windows 10 or later; the C runtime is linked statically.
- macOS is not supported.

## The Python package

The wheel jobs build `python/` (crate `crates/muninn-python`, pyo3 with the stable ABI for CPython 3.9 and later) with maturin 1.16.0 exactly as follows, so the Python project must keep this working:

```sh
cd python
maturin build --release --locked --out dist   # one cp39-abi3 wheel per platform
maturin sdist --out dist
```

The Linux wheels are built in the `manylinux_2_28` containers (glibc 2.28, like the binaries; a build directly on a newer distribution would get a newer, less compatible tag), the aarch64 wheel natively on an ARM64 runner, the Windows wheel natively. Each wheel is installed into a clean virtual environment and the pytest suite (`python/tests`) runs against it; the sdist is built from source the same way pip would and tested too. The Python package takes its version from the workspace version in Cargo.toml (`dynamic = ["version"]`), so `scripts/bump-version.sh` covers it; maturin writes pre-releases in PEP 440 form (`1.0.0rc1`). `python/LICENSE` is a copy of `LICENSE`, because maturin cannot include files from above `python/`.

## Release tooling

| file | purpose |
|---|---|
| `.github/workflows/release.yml` | the release workflow |
| `.github/workflows/release-check.yml` | on changes to the tooling: actionlint, shellcheck, the script tests, a Docker build from source with smoke test |
| `scripts/bump-version.sh` | sets the version everywhere and dates the changelog |
| `scripts/release-meta.sh` | checks the tag, writes the release notes and computes the image tags |
| `scripts/publish-crates.sh` | publishes the crates in dependency order, skipping those already published |
| `scripts/stage-docker-binaries.sh` | unpacks the Linux binaries for the image and checks each one's architecture |
| `.github/release-tools/requirements.txt` | the build tools (cargo-zigbuild, zig) with hashes, installed with `pip --require-hashes` |
| `.github/dependabot.yml` | weekly updates of the pinned actions (commit SHAs), the build tools and the base image digest |
| `scripts/check-crate-licenses.sh` | every published crate (and the Python package) ships a LICENSE identical to the root one; run by `publish-crates.sh` and `release-check.yml`. A new crate needs `cp LICENSE crates/<name>/` |
| `scripts/docker-smoke.sh` | smoke test of an image |
| `scripts/test-release-scripts.sh` | tests of bump-version.sh and release-meta.sh |
| `Dockerfile`, `.dockerignore` | the image; see [DOCKER.md](DOCKER.md) |
