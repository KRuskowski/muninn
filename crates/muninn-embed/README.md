# muninn-embed

**A building block of [muninn](https://crates.io/crates/muninn-db).** Turns text into vectors with a BERT-family embedding model exported to ONNX (for example `bge-small-en-v1.5`), inside your process: the Hugging Face tokenizer (without its C parts) and [ONNX Runtime](https://onnxruntime.ai) through the `ort` crate. No Python, no service to run beside muninn. ONNX Runtime is loaded at run time, not linked: muninn's packages ship Microsoft's release library; with this crate alone, put ONNX Runtime 1.17 or newer beside your program or point `ORT_DYLIB_PATH` at it. Models are read from a local directory (`model.onnx`, `tokenizer.json`, `config.json`) and checked against pinned SHA-256 hashes; muninn never downloads anything on its own (`muninn model fetch` does, when asked).

**You probably want [`muninn-db`](https://crates.io/crates/muninn-db) instead**, with its `embed` feature: collections that embed their documents' text when they are written, and search by meaning with nothing but a query string. Add `muninn-embed` directly if you only want to turn text into vectors.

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

## About muninn

muninn is an embedded vector database and full-text search engine written in Rust, built for speed. It stores documents that carry a vector, text fields and a JSON payload, and finds them by vector similarity, by keyword relevance (BM25), or by both at once, with filters on payload fields. It runs inside your program (Rust or Python) or as a small HTTP server.

## Links

- User guide: <https://kruskowski.github.io/muninn/>
- Source, issues and releases: <https://github.com/KRuskowski/muninn>
- Changelog: <https://github.com/KRuskowski/muninn/blob/main/CHANGELOG.md>

Licensed under the MIT license.
