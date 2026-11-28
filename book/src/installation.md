# Installation

muninn comes in four forms. Pick the one that matches how you want to use it:

| you want | install |
|---|---|
| the `muninn` server and command-line tool | a [prebuilt binary](#prebuilt-binaries) or the [Docker image](#docker) |
| muninn inside a Rust program | [the `muninn-db` crate](#rust-library) |
| muninn inside a Python program | [the `muninn-db` package](#python-package) |
| the latest development version | [build from source](#building-from-source) |

Supported platforms are Linux on x86-64 and ARM64 (AArch64), and Windows on x86-64. macOS is not supported at the moment.

> **Note:** the prebuilt binaries, the Docker image and the crates.io and PyPI packages are published starting with the 1.0.0 release. Until then, [build from source](#building-from-source). Archive and image details below are those planned for 1.0.0 and are confirmed when the release workflow lands ([#34](https://github.com/KRuskowski/muninn/issues/34)).

## Prebuilt binaries

Every [GitHub release](https://github.com/KRuskowski/muninn/releases) has an archive of the `muninn` binary for each supported platform, and their SHA-256 checksums:

1. Download the archive for your platform (Linux x86-64, Linux ARM64 or Windows x86-64) from the release page.
2. Compare its checksum with the published one: `sha256sum <archive>` on Linux, `Get-FileHash <archive>` in PowerShell on Windows.
3. Unpack it and put `muninn` (`muninn.exe` on Windows) somewhere on your `PATH`.
4. Check that it runs: `muninn --version`.

The binary has no runtime dependencies. It detects the processor's vector instructions (AVX2, AVX-512 or NEON) when it starts, so the same binary is fast on old and new machines.

## Docker

The image `ghcr.io/kruskowski/muninn` runs the server. Keep the data on a volume, and listen on all interfaces inside the container so the published port reaches it:

```sh
docker run -d --name muninn -p 127.0.0.1:7700:7700 -v muninn-data:/data \
  ghcr.io/kruskowski/muninn:1.0.0 serve --data /data --addr 0.0.0.0:7700
```

Publishing the port on `127.0.0.1` keeps it local to the host, which is what the server is designed for. Before you make it reachable from other machines, read [Running the server](operations/server.md): set an API key with `-e MUNINN_API_KEY=...` and allow the host name clients use with `--allowed-host`.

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

The Python bindings are published on PyPI as `muninn-db` and imported as `muninn_db`. Wheels are built for Python 3.9 and newer on the supported platforms, so no compiler is needed; numpy (1.19 or newer) is the only dependency:

```sh
pip install muninn-db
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
