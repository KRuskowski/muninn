# Installation

muninn comes in four forms. Pick the one that matches how you want to use it:

| you want | install |
|---|---|
| the `muninn` server and command-line tool | a [prebuilt binary](#prebuilt-binaries) or the [Docker image](#docker) |
| muninn inside a Rust program | [the `muninn-db` crate](#rust-library) |
| muninn inside a Python program | [the `muninn-db` package](#python-package) |
| the latest development version | [build from source](#building-from-source) |

Supported platforms are Linux on x86-64 and ARM64 (AArch64), and Windows on x86-64. macOS is not supported at the moment.

> **Note:** the prebuilt binaries, the Docker image and the crates.io and PyPI packages are published starting with the 1.0.0 release. Until then, [build from source](#building-from-source).

## Prebuilt binaries

Every [GitHub release](https://github.com/KRuskowski/muninn/releases) has an archive of the `muninn` binary for each supported platform, with the licence, README and changelog, and a `SHA256SUMS` file with their checksums:

| platform | archive |
|---|---|
| Linux x86-64 | `muninn-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz` |
| Linux ARM64 | `muninn-X.Y.Z-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x86-64 | `muninn-X.Y.Z-x86_64-pc-windows-msvc.zip` |

1. Download the archive for your platform and `SHA256SUMS` from the release page.
2. Check the download: `sha256sum -c SHA256SUMS --ignore-missing` on Linux; on Windows compare `Get-FileHash <archive>` in PowerShell with the line in `SHA256SUMS`.
3. Unpack it and put `muninn` (`muninn.exe` on Windows) somewhere on your `PATH`.
4. Check that it runs: `muninn --version`.

The Linux binaries need glibc 2.28 or newer (Debian 10, Ubuntu 20.04, RHEL 8 and later distributions) and nothing else; the Windows binary needs Windows 10 or newer and no extra runtime. The binary detects the processor's vector instructions (AVX2, AVX-512 or NEON) when it starts, so the same binary is fast on old and new machines.

## Docker

The image `ghcr.io/kruskowski/muninn`, also on Docker Hub as `kruskowski/muninn` (Linux x86-64 and ARM64; tags `X.Y.Z`, `X.Y` and `latest`) runs the server as an unprivileged user, with its data in the volume `/data`, listening on port 7700:

```sh
export MUNINN_API_KEY=$(openssl rand -hex 32)   # keep it somewhere safe
docker run -d --name muninn -p 127.0.0.1:7700:7700 -v muninn-data:/data \
  -e MUNINN_API_KEY ghcr.io/kruskowski/muninn:1.0.1
```

The image needs the API key: inside the container the server listens on all interfaces, and it refuses to do that without a key. Publishing the port on `127.0.0.1` keeps it local to the host, which is what the server is designed for. Before you make it reachable from other machines or containers, read [Running the server](operations/server.md), and allow the host names clients use with `-e MUNINN_ALLOWED_HOSTS=name1,name2`. Every setting, Docker Compose and Kubernetes examples, and how to stop and upgrade the container are in [docs/DOCKER.md](https://github.com/KRuskowski/muninn/blob/main/docs/DOCKER.md).

## Rust library

The library is published on crates.io as `muninn-db` and imported as `muninn` (the name `muninn` was already taken on crates.io):

```sh
cargo add muninn-db
```

```rust,ignore
use muninn::{Database, Options};
```

It needs Rust 1.89 or newer. The library pulls in no async runtime and few dependencies (rayon for parallel search, serde_json for payloads). Continue with [Getting started in Rust](getting-started/rust.md).

## Python package

The Python bindings are published on PyPI as `muninn-vectordb` and imported as `muninn_db`. Wheels are built for Python 3.9 and newer on the supported platforms, so no compiler is needed; numpy (1.19 or newer) is the only dependency:

```sh
pip install muninn-vectordb
```

To build the package from a source checkout instead (it needs the Rust toolchain, as below), install the `python` directory:

```sh
pip install ./python
```

Continue with [Getting started in Python](getting-started/python.md).

## Building from source

You need the Rust toolchain (rustup installs the version pinned in `rust-toolchain.toml` by itself) and git:

```sh
git clone https://github.com/KRuskowski/muninn
cd muninn
cargo build --release -p muninn-server
./target/release/muninn --version
```

The binary is `target/release/muninn` (`muninn.exe` on Windows). A release build takes a few minutes, because it optimises the whole program at once. To use an unreleased version of the library, point Cargo at the repository:

```toml
[dependencies]
muninn-db = { git = "https://github.com/KRuskowski/muninn" }
```
