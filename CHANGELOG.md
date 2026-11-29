# Changelog

All notable changes to muninn are recorded here, written for people who use muninn rather than people who read its source.

## Unreleased

- The server can now be shared safely by several people and services. An access file (`muninn serve --auth-config FILE`) gives each of them their own API key with a role: `read` (search and fetch), `write` (also add and delete documents) or `admin` (also create and delete collections, make backups, read the metrics), optionally limited to some collections. Each caller sees only the collections it may read. The file holds only fingerprints of the keys, not the keys, and the server picks up changes to it within seconds, without a restart; a file with a mistake is reported and the previous rules stay in force. `muninn auth new-key` makes a new key and the line to add to the file, and `muninn auth check` tests a file before you use it. The existing `--api-key` keeps working and still may do everything.
- Single sign-on: services and programs can sign in with your identity provider (Authentik, Keycloak, Microsoft Entra ID and others that speak OpenID Connect) and send its access token instead of a key. The server checks each token's signature with the provider's published keys, which it fetches and keeps up to date by itself (a key change at the provider needs no restart), and refuses tokens that have expired, were issued by someone else or are meant for another application. The provider's groups, roles or scopes decide what each caller may do.
- muninn can also sit behind a proxy that signs users in, such as Authentik's proxy outpost: it then takes the user name and groups the proxy passes along, but only from the proxy's own address, so nobody else can pretend to be a user. Because such a sign-in lives in the browser, changes made that way are only accepted from muninn's own pages and from programs, never from other web sites the user happens to visit. Where the proxy's address is shared with others (for example inside Docker or Kubernetes), the proxy can also be required to send a secret header.
- Requests without valid credentials are refused with 401, and requests from known callers who lack the permission with 403 and a message saying what is missing.
- With an access file, the server writes an audit log: one line per request saying who it was, what they did, on which collection, and the answer, so you can see who did what. Keys and tokens never appear in it. The metrics can optionally count requests per caller. If a changed access file has a mistake, the server keeps the previous rules, says so in the log every minute until it is fixed, and shows it in the metrics, so you can be alerted.
- On a network address, `muninn serve` now warns at startup that keys and tokens travel unencrypted, so you remember to keep the network private or put a TLS proxy in front.
- The user guide has a new chapter, "Users, roles and single sign-on", with step-by-step examples for an Authentik service account and the Authentik proxy outpost, and notes for Keycloak and Entra ID.

## 1.1.0 - 2026-11-29

- Several programs can now read the same database at once: `Database::open_read_only` opens it for reading only, alongside any number of other readers, and changes nothing on disk, so it also works on read-only folders, on backups and restored copies, and inside sandboxes that forbid writing. While any reader has the database open, opening it for writing fails with "already open" (the message says that readers have it), and the other way round.
- Opening can wait for the other side instead of failing at once: `Options::lock_timeout` (for example 10 seconds) makes opening for writing or reading wait up to that long. Waiting is fair: a program waiting to write goes ahead of readers that arrive after it, so a steady stream of readers can no longer keep a writer out.
- `muninn check` and offline backups now run while other programs have the database open read-only (they still refuse while it is open for writing).
- Deleting some documents and adding or replacing others can now be done in one all-or-nothing step (`Collection::write`): searches and crash recovery see either the whole change or none of it. Data written this way uses a newer log format: muninn 1.0 cannot open a collection while its log still holds such a step (it reports the data as written by a newer version and keeps it; it may only remove files an interrupted flush left behind, nothing the data consists of); once the collection has been flushed, 1.0 opens it again. Closing does not flush, so call `flush` before going back to 1.0. 1.0's `muninn check` reports such a log as a problem; this version's says it holds newer data and nothing is damaged.
- `Collection::scan` goes through every document of a collection, or only those matching a filter, in the order they were written. It reads documents as you go, so it needs little memory even for large collections, and it does not hold up writes while it runs. `Collection::scan_page` returns the same in pages, with a cursor to continue from later; after a merge or compaction, continuing from a cursor may return documents again (never skips one), so deduplicate by id if that matters.
- Keyword searches over several text fields can weight the fields: `Query::boost("title", 4.0)` makes a match in the title count four times as much as before. Weights go up to one million; a boost the search cannot use (a field the query does not search, or a query without text) is refused with an error instead of being ignored.
- Results of two separate searches, for example a vector search in one collection and a keyword search in another, can be combined the way a hybrid search combines its two halves (`Fusion::fuse`). Search each side for `Query::hybrid_candidates(k)` results to get what a hybrid search would return; only documents with exactly equal scores may come in another order.
- The HTTP server offers the same: `POST /v1/collections/{name}/documents:write` deletes and writes documents in one all-or-nothing step; `GET /v1/collections/{name}/documents?limit=N&cursor=...` (or `POST .../documents:scan` with a filter) lists documents page by page in the order they were written; searches take `"boost": {"title": 4}`.
- `muninn serve --read-only` serves a database without changing it, for example a backup, a snapshot or a folder on read-only storage, and several such servers can share one database. Every write is answered with the new error code `read_only` (403). All commands that open a database take `--lock-timeout SECONDS` to wait for another program to close it.
- Python: `Database.open(path, read_only=True)` and `lock_timeout=seconds`; `Collection.write(upserts=..., deletes=...)`; `Collection.scan(filter)`, an iterator that reads documents a few hundred at a time and can be continued later from its `cursor`; `search(..., boost={"title": 4})`; `muninn_db.fuse(...)` (or `Rrf().fuse(...)`, `Weighted(...).fuse(...)`) and `muninn_db.hybrid_candidates(k)`. Writes to a read-only database raise the new `ReadOnlyError`.
- Opening data written by a newer muninn now leaves its folder exactly as it was, even where an interrupted flush had left files behind, and `muninn check` reports a log written by a newer muninn as newer data (nothing damaged) instead of as records it cannot decode.
- `muninn check` now reports damage to the write-ahead log below the last flush the way opening judges it (opening refuses such a collection); before, it called it a partly written last record, which is normal after a crash.

## 1.0.2 - 2026-11-29

- Every muninn crate on crates.io now has its own description page: it says what the crate is, that `muninn-db` is the one to add for Rust (`muninn-server` for the server and command-line tool, `muninn-vectordb` on PyPI for Python), and how to install muninn every way. Nothing else changes.

- The Docker image is also published on Docker Hub as `kruskowski/muninn` (the same image as `ghcr.io/kruskowski/muninn`), from 1.0.1 on.

## 1.0.1 - 2026-11-28

- The Python package is published on PyPI as `muninn-vectordb`: install it with `pip install muninn-vectordb`, and keep writing `import muninn_db`. PyPI refused the name `muninn-db` as too similar to an existing project, so 1.0.0 did not reach PyPI; 1.0.1 is the first version there. Nothing else changes: the Rust crate is still `muninn-db` on crates.io, and the downloads and Docker image are as in 1.0.0.

## 1.0.0 - 2026-11-28

The first release of muninn, an embedded vector database and full-text search engine. It runs inside your program (Rust or Python), or as a small HTTP server with a command-line tool.

### Highlights

- **Fast.** On a dedicated 16-CPU cloud server, muninn answers more vector searches per second than faiss, hnswlib and usearch on SIFT1M, GloVe-100 and NYTimes-256 at every accuracy level we measured, builds its index faster than all of them, and answers keyword searches 1.5 to 1.8 times as fast as tantivy on one million MS MARCO passages. Every number can be reproduced with one command; see the README and `crates/muninn-bench/results/`.
- **Vector, keyword and hybrid search in one database.** Documents combine a vector, any number of text fields and a JSON payload, and one search can ask for similar vectors, matching words, or both, with filters on payload fields.
- **Durable.** Every confirmed write survives a crash according to the durability setting you choose, every batch is all-or-nothing, and damaged files are reported instead of silently losing data.
- **Ready to run.** Downloads for Linux (x86-64 and ARM64) and Windows, a Docker image, `cargo add muninn-db` and `pip install muninn-vectordb`, a user guide at <https://kruskowski.github.io/muninn/>, and a compatibility promise for all 1.x versions.

### Searching

- **Vector search** with cosine, dot-product or Euclidean similarity: an approximate index (HNSW) for large collections and exact search for small ones, picked automatically. New vectors can be added at any time and are searchable as soon as the write returns.
- **Optional vector compression** (one byte or one bit per number) for faster searches with less memory traffic; the best candidates are re-checked against the original vectors, so accuracy stays high, also when a few vectors have extreme values or vectors are mostly zeros.
- **Keyword search** ranked by relevance (BM25, as in Elasticsearch and Lucene), for any language that separates words with spaces. Optional accent folding ("café" finds "cafe"), English stop words and English stemming ("running" finds "run"). Results are exactly the same as checking every document, only faster. Languages written without spaces (Chinese, Japanese, Thai) are not split into words yet.
- **Hybrid search** combines vector and keyword results by rank (reciprocal-rank fusion, the default) or by a weighted blend of scores.
- **Filters** on payload fields declared in the schema: labels, whole and decimal numbers, true/false, nested fields such as `meta.lang`, lists, ranges, presence, lists of ids, combined with and, or and not; also as JSON. Filters are applied while searching, so you always get as many results as you asked for when enough documents match, and selective filters make searches faster.
- Search tuning (`ef`, `rerank`, index parameters) is documented with measured accuracy and speed.

### Storing data

- A **database** is a directory of named **collections**. Documents have your own ids (numbers or text); writing an existing id replaces the document, and documents can be fetched and deleted.
- **Durability you choose:** confirmed only once on disk (safest, the default), flushed at a short interval such as every 10 ms, or left to the operating system. Concurrent writers share disk flushes.
- Every write goes to a **write-ahead log** first; after a crash or power cut, every confirmed write is recovered and a half-written batch is dropped cleanly. Damage in the log or in data files makes that collection refuse to open with a clear error, and nothing is deleted; other collections open normally.
- Large collections are written to disk and merged **in the background** while searches and writes continue; deleted documents stop taking space. Data files open instantly, however large they are.
- A data directory is opened by one program at a time.
- Tested with **10 million documents** (128-number vectors): loading took 22 minutes on 4 CPU cores and searches answer in well under a millisecond. Collections larger than memory work, but much more slowly; an explicit compaction needs memory of about twice the size of the vectors.

### Server and command line

- `muninn serve --data <dir>` offers every operation over **HTTP with JSON** (`docs/API.md`), including streamed bulk imports with one document per line. It listens on 127.0.0.1 by default.
- **Secure defaults:** requests must come from an allowed host name and declare JSON, so web pages cannot reach the server; an API key (`MUNINN_API_KEY`) is required before it listens on any other address (or start it with `--insecure-no-auth` behind other protection). Time limits and caps protect it from clients that hold connections or send too much data.
- Errors have one shape: a short code and a message saying exactly what is wrong. If one collection is damaged, the server still serves the others.
- Stopping the server always finishes and keeps every confirmed write.
- The `muninn` command also imports files, searches, prints statistics and compacts collections without a server.

### Operations

- **Online backups** with `muninn backup`: a consistent copy of a running database, with every write confirmed before the backup started and no half batch. On the same disk it takes seconds and almost no extra space (`--copy` for a full copy elsewhere). Also through a running server (`POST /v1/backup`, off unless `--backup-dir` is set) and from the Rust library. An interrupted backup never harms the database and cannot be mistaken for a finished one.
- **Restore** with `muninn restore`, or open a backup directory directly.
- **`muninn check`** verifies every byte of a database or backup without changing it, and reports damage separately from harmless leftovers of a crash.
- **Prometheus metrics** at `GET /metrics`: requests, response times, and per collection documents, size, log size, background work and backups.

### Python

- `pip install muninn-vectordb`, then `import muninn_db`: open a database, create collections, add documents one by one or in bulk straight from numpy arrays, and run vector, keyword and hybrid searches with filters, also many at once in parallel. Searches and writes release the GIL. Type hints are included. Wheels for Linux (x86-64, ARM64) and Windows, Python 3.9 and later.

### Installing

- Downloads of the `muninn` program for Linux x86-64 and ARM64 (glibc 2.28 or newer, about 2018 on) and Windows x86-64, with SHA-256 checksums.
- Docker image `ghcr.io/kruskowski/muninn` for x86-64 and ARM64, running as an unprivileged user with data in a volume (`docs/DOCKER.md`).
- Rust: `cargo add muninn-db` (imported as `muninn`). The library comes with example programs (`cargo run -p muninn-db --example quickstart`).
- Python: `pip install muninn-vectordb`.

### Compatibility

- muninn 1.x follows semantic versioning (`docs/COMPATIBILITY.md`): Rust programs keep compiling, HTTP `/v1` clients keep working, the command line keeps its commands and options, and every 1.x version opens data written by any earlier 1.x version. Every release is tested against sample databases of all earlier 1.x file formats.
- Data written by a newer version is refused with a clear "unsupported" error and left untouched, so going back to an older version never damages data.
- Supported platforms: Linux (x86-64, ARM64) and Windows (x86-64). The minimum Rust version is 1.89.
