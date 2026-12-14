# muninn-server

**The muninn HTTP server and `muninn` command-line tool.** muninn is an embedded vector database and full-text search engine written in Rust, built for speed. It stores documents that carry a vector, text fields and a JSON payload, and finds them by vector similarity, by keyword relevance (BM25), or by both at once, with filters on payload fields. It runs inside your program (Rust or Python) or as a small HTTP server.

This crate builds the `muninn` program:

- `muninn serve --data <dir>` offers every database operation over HTTP or HTTPS with JSON: collections, documents, vector, keyword and hybrid search with filters, bulk imports, backups, statistics and Prometheus metrics, with API keys, roles per collection, single sign-on through an identity provider (OpenID Connect tokens or a signing-in proxy), client certificates and an audit log. See the [HTTP API](https://github.com/KRuskowski/muninn/blob/main/docs/API.md).
- `muninn import`, `search`, `stats`, `compact`, `backup`, `restore` and `check` work on a data directory directly.

Most people should use a prebuilt binary or Docker (below) rather than this crate. To build the program from crates.io:

```sh
cargo install muninn-server   # installs the `muninn` command
muninn serve --data ./data    # listens on 127.0.0.1:7700
```

The crate is also a library (`muninn_server`) for embedding the HTTP API in your own Rust server; see [docs.rs](https://docs.rs/muninn-server).

## Which package do I need?

muninn is published as several crates, but almost everyone needs only one of these:

| you want to | use | install |
|---|---|---|
| use muninn as a library in a Rust program | [`muninn-db`](https://crates.io/crates/muninn-db) | `cargo add muninn-db`, then `use muninn::...` |
| run the HTTP server or the `muninn` command-line tool | [`muninn-server`](https://crates.io/crates/muninn-server) | a [prebuilt binary](https://github.com/KRuskowski/muninn/releases), Docker, or `cargo install muninn-server` |
| use muninn from Python | [`muninn-vectordb`](https://pypi.org/project/muninn-vectordb/) on PyPI | `pip install muninn-vectordb`, then `import muninn_db` |

The other crates are the building blocks `muninn-db` is made of. `muninn-db` re-exports what you need from them, so you don't add them yourself unless you want just one piece (for example only the vector index):

| crate | what it is |
|---|---|
| [`muninn-core`](https://crates.io/crates/muninn-core) | shared types: document ids, search hits, top-k, filters as bit sets, errors, the file container format |
| [`muninn-simd`](https://crates.io/crates/muninn-simd) | vector distance kernels (AVX-512, AVX2, NEON, scalar), picked at runtime |
| [`muninn-vector`](https://crates.io/crates/muninn-vector) | vector indexes: HNSW, exact search, SQ8 and binary compression |
| [`muninn-text`](https://crates.io/crates/muninn-text) | full-text search: analysis, inverted index, BM25 |
| [`muninn-filter`](https://crates.io/crates/muninn-filter) | the payload filter language and payload indexes |
| [`muninn-store`](https://crates.io/crates/muninn-store) | durable storage: write-ahead log, memory-mapped files, id map, manifest |
| [`muninn-embed`](https://crates.io/crates/muninn-embed) | text embedding models (BERT family) that turn text into vectors |

All muninn crates share one version number; use the same version of each.

## Installing muninn

- **Rust library:** `cargo add muninn-db` (Rust 1.89 or newer). The package is `muninn-db`; the library is imported as `muninn`.
- **Server and command-line tool:** download `muninn` for Linux (x86-64, ARM64; glibc 2.28 or newer) or Windows (x86-64) from the [GitHub releases](https://github.com/KRuskowski/muninn/releases), with `SHA256SUMS` to verify; or run it in Docker, `docker run --rm -p 127.0.0.1:7700:7700 -e MUNINN_API_KEY=... kruskowski/muninn` (also `ghcr.io/kruskowski/muninn`; see [Docker](https://github.com/KRuskowski/muninn/blob/main/docs/DOCKER.md)); or build it with `cargo install muninn-server`, which installs the `muninn` command.
- **Python:** `pip install muninn-vectordb` (Python 3.9 or newer; wheels for Linux x86-64/ARM64 and Windows), then `import muninn_db`.

Details for every option: [Installation](https://kruskowski.github.io/muninn/installation.html) in the user guide.

## Links

- User guide: <https://kruskowski.github.io/muninn/>
- Source, issues and releases: <https://github.com/KRuskowski/muninn>
- Changelog: <https://github.com/KRuskowski/muninn/blob/main/CHANGELOG.md>

Licensed under the MIT license.
