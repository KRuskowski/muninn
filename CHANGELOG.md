# Changelog

All notable changes to muninn are recorded here, written for people who use muninn rather than people who read its source.

## Unreleased

### Searching by meaning, with the model inside muninn

muninn can now turn text into vectors itself. Give a collection an embedding model, and you store documents with nothing but their text and search them with a plain question: muninn finds the documents that mean the same thing, even when they use other words. The model runs inside muninn, on the processor, with ONNX Runtime (Microsoft's engine for such models), which comes with muninn; there is no separate service, no Python and no API key involved.

- **Collections with an embedding model.** Name a model in the schema (for example `{"text_fields": ["body"], "embedding": {"model": "bge-small-en-v1.5"}}`), and every document written without a vector gets one computed from its text. Vectors you provide are still stored as they are. With a known model you can leave out the vector field: it gets the model's size by itself.
- **Search by meaning from one string.** Search a collection with a model by meaning (`"mode": "semantic"`) or by meaning and keywords together (`"mode": "hybrid"`, usually the best), over HTTP, on the command line (`muninn search --text ... --mode hybrid`), in Python (`collection.search(text=..., mode="hybrid")`) and in Rust (`Query::semantic`, `Query::hybrid_text`). A text search without a mode is a keyword search, as before.
- **AI agents search by meaning.** Through muninn's MCP server, `search_text` now finds documents by meaning and keywords together in every collection that has a model, agents can store documents with text only, and `list_collections` tells them which collections can be searched this way. Agents never have to produce vectors.
- **Models on your machine, on your command.** `muninn model list` shows the models muninn knows (`bge-small-en-v1.5`, its smaller 8-bit version `bge-small-en-v1.5-int8`, `bge-base-en-v1.5`, `all-MiniLM-L6-v2`) and `muninn model fetch <name>` downloads one from Hugging Face, checking every file against its published fingerprint (SHA-256). muninn never downloads anything by itself. Other models of the same kind (BERT encoders exported to the ONNX format, as many on Hugging Face are) work too: put them in the models directory and give their settings. Models are kept in `~/.local/share/muninn/models` on Linux (`%LOCALAPPDATA%\muninn\models` on Windows), or wherever `MUNINN_MODELS` or `--models` points; in the Docker image in `/models`.
- **Turn text into vectors without a collection**: `muninn embed`, `muninn_db.embed(...)` and `muninn_db.Embedder` in Python, and the new Rust crate `muninn-embed`.
- **One collection, one model.** A collection remembers the fingerprints of the model's files (the model, its tokenizer and its configuration) and refuses to work with any other files under that name, so its search results are never spoiled by a mix of two models. If the model is missing, everything else keeps working (searches by keywords and by vector, reading documents, writing documents that carry a vector), and the error says how to get the model; once it is there, the collection embeds again without a restart. Recovering after a crash or restoring a backup never needs the model.
- **The vectors you already have stay valid.** With `bge-small-en-v1.5-int8`, muninn makes exactly the vectors fastembed makes for `BAAI/bge-small-en-v1.5`, bit for bit (with the same ONNX Runtime version on the same processor), so indexes built with fastembed can be searched and extended with muninn. The other models match their reference implementation (Hugging Face `transformers` and `sentence-transformers`).
- **Considerate of a shared machine.** Embedding uses half the processors by default (at most 8), so a large import leaves room for searches and other programs; `--embed-threads` and `Options::embed_threads` change that.

### Reading while another program writes

- Programs that only read a database can now stay open while another program keeps writing it, and see what it writes. Before, a reader kept every writer out for as long as it was open, so a long-running reader (for example an AI assistant's `muninn mcp --read-only`, which stays open for hours) locked out the program that keeps the data up to date, and both had to close and reopen around every task.
- `muninn mcp --data DIR --read-only` and `muninn serve --read-only` now work this way by themselves: an indexer or another program can open the same directory for writing at any time, and every request sees what was written up to then, with nothing to restart. Any number of such readers can be open at once.
- Each request sees every collection in a consistent state: all changes the writer had made up to that moment, each one whole, never half of one. Collections the writer creates or drops appear and disappear. Searches that are running at that moment finish on what they started with. Checking for news costs almost nothing when nothing changed.
- If you relied on read-only servers keeping writers out, start them with `--block-writers`: they then behave as before (writers are refused while they run, and they show the data as it was when they started).
- In Rust, open with `Database::open_read_only(dir, Options::default().beside_writer(true))` and call `Database::refresh()` to see what was written since; in Python, `Database.open(path, read_only=True, beside_writer=True)` and `db.refresh()`. Without that setting, a read-only open works as before.
- Such readers lock nothing and write nothing, so `muninn check`, offline backups and restores work as before. On Windows, a collection that is dropped while such a reader is using it can be created again under the same name only after that reader has looked for news once (its next request).

### Fixed

- A damaged vector index file that claims a dimension of 0 no longer crashes the program when vectors are added to it.

### Please read when upgrading

- Collections created with an embedding model cannot be opened by earlier versions of muninn: they refuse them as written by a newer version and leave them unchanged. Collections without a model are not affected and stay readable by earlier 1.x versions.
- The `muninn` program, the Docker image and the Python package now come with ONNX Runtime (Microsoft's release, version 1.32.0), so the downloads are larger. It sits beside the program in the release archives (`libonnxruntime.so` or `onnxruntime.dll`, with Microsoft's licence and, on Windows, the Visual C++ runtime files it needs): keep it there when you move the program, or point `ORT_DYLIB_PATH` at a copy. In the Rust library, embedding is the new `embed` feature of `muninn-db`, off by default, so programs that do not use it build as before; programs that turn it on provide ONNX Runtime 1.17 or newer themselves.

## 1.2.0 - 2026-12-04

This release makes the server ready to be shared on a network: it can encrypt its traffic itself, tell its users apart and give each of them only the rights they need, sign them in through your identity provider, let AI assistants search and edit it within the same rights, and keep a database in memory for steady search times. The files on disk have not changed: databases written by 1.1 open unchanged, and 1.1 can open databases written by 1.2.

### Please read when upgrading

- A server without an API key now refuses requests from web pages of other sites (requests carrying an `Origin` header that names a host not in the allowed list), also when `--allowed-host '*'` is set. Browsers send client certificates by themselves, so this keeps another site's page from using a visitor's certificate. Command-line tools and programs are not affected; with an API key, `*` behaves as before.
- `HEAD /v1/health` now answers without an API key, like `GET /v1/health` always did, so load balancers and container health checks can use either.

### Encrypted connections (HTTPS)

- The server can now encrypt its traffic itself: `muninn serve --tls-cert cert.pem --tls-key key.pem` (or `MUNINN_TLS_CERT` and `MUNINN_TLS_KEY`) serves HTTPS, so muninn can run on a network without a separate proxy in front of it. It needs no OpenSSL. Everything else stays as it was over HTTPS: the host name checks, the API key and all limits. A client that sends plain HTTP to the HTTPS port gets an error telling it to use `https://`.
- Certificates are renewed without a restart: the server notices within seconds when the certificate files change (and, on Linux, when it receives SIGHUP) and uses the new certificate for new connections. A renewal that went wrong (a broken or half-written file, a key that does not fit) is logged and the previous certificate stays in use, so the server keeps running. This makes short-lived certificates from Let's Encrypt, cert-manager in Kubernetes or a company certificate authority practical.
- Machines can be required to prove who they are with a certificate: with `--tls-client-ca ca.pem` the server only accepts connections from clients presenting a certificate signed by that certificate authority (mutual TLS). Such a server may listen on a network address without an API key. Replacing that file locks out the clients the new one does not sign, including connections they already have open; the log shows the fingerprint of the certificate authority now in use, so you can confirm it took effect.
- `muninn backup --server https://...` talks to HTTPS servers. It trusts the certificate authorities installed on the machine; `--tls-ca` adds another one, and `--tls-client-cert` with `--tls-client-key` presents a client certificate. When a connection fails, the message says what to do: trust the server's CA (or check that the server sends its intermediate certificates), pass a client certificate, or use `http://` for a server without HTTPS.
- For programs that embed the server: `ServerConfig::tls` with `TlsConfig` turns on HTTPS in `muninn_server::serve`.

### Users, roles and single sign-on

- The server can now be shared safely by several people and services. An access file (`muninn serve --auth-config FILE`) gives each of them their own API key with a role: `read` (search and fetch), `write` (also add and delete documents) or `admin` (also create and delete collections, make backups, read the metrics), optionally limited to some collections. Each caller sees only the collections it may read. The file holds only fingerprints of the keys, not the keys, and the server picks up changes to it within seconds, without a restart; a file with a mistake is reported and the previous rules stay in force. `muninn auth new-key` makes a new key and the line to add to the file, and `muninn auth check` tests a file before you use it. The existing `--api-key` keeps working and still may do everything.
- Single sign-on: services and programs can sign in with your identity provider (Authentik, Keycloak, Microsoft Entra ID and others that speak OpenID Connect) and send its access token instead of a key. The server checks each token's signature with the provider's published keys, which it fetches and keeps up to date by itself (a key change at the provider needs no restart), and refuses tokens that have expired, were issued by someone else or are meant for another application. The provider's groups, roles or scopes decide what each caller may do.
- muninn can also sit behind a proxy that signs users in, such as Authentik's proxy outpost: it then takes the user name and groups the proxy passes along, but only from the proxy's own address, so nobody else can pretend to be a user. Because such a sign-in lives in the browser, changes made that way are only accepted from muninn's own pages and from programs, never from other web sites the user happens to visit. Where the proxy's address is shared with others (for example inside Docker or Kubernetes), the proxy can also be required to send a secret header.
- Identity providers with a certificate from your own company CA work too: name the CA in the access file (`ca_file`), and a client certificate if the provider wants one.
- Requests without valid credentials are refused with 401, and requests from known callers who lack the permission with 403 and a message saying what is missing.
- With an access file, the server writes an audit log: one line per request saying who it was, what they did, on which collection, and the answer, so you can see who did what. Keys and tokens never appear in it. The metrics can optionally count requests per caller. If a changed access file has a mistake, the server keeps the previous rules, says so in the log every minute until it is fixed, and shows it in the metrics, so you can be alerted.
- On a network address without HTTPS, `muninn serve` now warns at startup that keys and tokens travel unencrypted, so you remember to turn on HTTPS, keep the network private or put a TLS proxy in front.
- The user guide has a new chapter, "Users, roles and single sign-on", with step-by-step examples for an Authentik service account and the Authentik proxy outpost, and notes for Keycloak and Entra ID.

### AI agents (MCP)

- AI assistants such as Claude Code, Claude Desktop and other tools that speak the Model Context Protocol (MCP) can now work with a muninn database themselves: list its collections, search by keywords, by a vector or for documents similar to a stored one, fetch documents, page through them with a filter, and, where allowed, add, replace and delete documents. Each answer is short and to the point, and when a request cannot be done (an unknown collection, a mistake in a filter, a missing permission) the assistant is told why, so it can correct itself.
- On your own machine, let the assistant start `muninn mcp --data DIR`: it opens an existing database directly, no server needed (a path that leads nowhere is refused, instead of quietly starting an empty database). For example `claude mcp add --transport stdio muninn -- muninn mcp --data /path/to/data`. With `--read-only` the assistant can only read, and several assistants can read the same database at once.
- On a server, `muninn serve --mcp` (or `MUNINN_MCP=1`) lets assistants connect over the network at `/mcp`. Everything that protects the server protects this too: HTTPS, API keys, single sign-on with your identity provider, roles per collection, host name checks, request limits and the audit log, which records every tool call. An assistant can do exactly what its key or its user may do: tools that change data are only offered to callers allowed to write. `--mcp-read-only` offers only the reading tools to everyone. The endpoint is off unless you turn it on.
- Assistants can sign their users in with your identity provider: the server tells them which provider to use and which scopes to ask for (`scopes` in the access file, so the token carries the groups your rules need), as the MCP authorization rules describe, so tools like Claude Code open the provider's sign-in page by themselves. Behind a reverse proxy, `--mcp-public-url` gives the address assistants use.
- `muninn mcp --url https://...` connects an assistant on another machine to a running server, with the same HTTPS and key options as `muninn backup`. This also works with assistants that can only start local programs, such as Claude Desktop.
- Works with assistants of every current protocol version, from the newest (2026-07-28) back to 2025-03-26. Turning text into vectors is not part of this release: assistants search by keywords, or bring their own vectors.
- The user guide has a new chapter, "AI agents (MCP)", with step-by-step setups for Claude Code and Claude Desktop.

### Keeping a database in memory

- A database can now be read into memory completely when it opens, so the first searches after a start are as fast as all later ones instead of waiting for the disk: `muninn serve --preload`, `Options::preload` in Rust, `preload=True` in Python. The server logs how far it got while it reads large collections, and data written later is read in as well. In our measurement with one million vectors, the first searches after a start took about half a second each without it and a tenth of a millisecond with it, at the cost of 2 seconds longer to open.
- A database can also be kept in memory for good, so the operating system can never push it out to disk when memory gets tight, which keeps search times steady: `muninn serve --lock-memory`, `Options::lock_memory`, `lock_memory=True`. This needs permission to lock that much memory, and that much free memory; if the limit is too small, or the machine or container has too little memory left, opening stops with a clear message saying how much is needed and what to change (for example `LimitMEMLOCK=infinity` for systemd or `--ulimit memlock=-1:-1` for Docker), instead of the system running out of memory. Data written later that does not fit is locked as soon as there is room again. Both settings only affect what is kept in memory: every write still goes to disk exactly as before. They also work for databases opened read-only.
- The statistics (`GET /v1/stats`, `muninn stats`, `stats()` in Rust and Python) and `/metrics` now show, per collection, how much data is on disk to be searched, how much of it is in memory right now, and how much is locked there (`mapped_bytes`, `resident_bytes`, `locked_bytes`; metrics `muninn_collection_mapped_bytes`, `_resident_bytes`, `_locked_bytes`), so you can see and alert when searches are about to wait for the disk.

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
