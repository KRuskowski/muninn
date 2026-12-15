# Configuration

## Database options

These apply to every collection of a database. In Rust they are the fields of `muninn::Options` (with builder methods for the common ones); the command line and the server take the first ones as flags; in Python they are keyword arguments of `Database` (or fields of `muninn_db.Options`); a value out of range raises `InvalidArgumentError`.

| Rust `Options` | command line | Python | default | meaning |
|---|---|---|---|---|
| `durability` (`.durability(...)`, `.sync_every(d)`) | `--durability each\|batch\|none` | `durability="each"` | `SyncEachWrite` (`each`) | when a write is confirmed; see [Durability](../concepts/durability.md) |
| the `max_delay` of `Durability::SyncBatch` | `--sync-interval-ms` | `sync_interval_ms` | 10 ms | longest delay before a confirmed write is on disk, in `batch` mode |
| `memtable_max_docs` | `--memtable-max-docs` | `memtable_max_docs` | 50 000 | documents held in memory per collection before they are written to a segment |
| `memtable_max_bytes` | | `memtable_max_bytes` | 256 MiB | ... or this many bytes, approximately |
| `max_pending_flushes` | | `max_pending_flushes` | 2 | writers wait while this many full memtables are still being written |
| `hnsw_min_docs` | | `hnsw_min_docs` | 10 000 | segments with fewer documents are searched exactly even with an HNSW schema |
| `auto_compact` | `--no-auto-compact` turns it off | `auto_compact` | on | merge segments in the background |
| `merge_factor` | | `merge_factor` | 4 | segments of similar size merged at a time (at least 2) |
| `compact_deleted_ratio` | | `compact_deleted_ratio` | 0.3 | a segment with at least this fraction deleted is rewritten |
| `max_merge_docs` | | `max_merge_docs` | 4 000 000 | largest segment background merging builds (`compact` ignores it) |
| `merge_idle_delay` | | `merge_idle_delay_ms` | 1 s | after this long without writes, segments written without a graph during a bulk load get one |
| `wal_segment_size` | | `wal_segment_size` | 64 MiB | size of one write-ahead log file before a new one is started |
| `lock_timeout` (`.lock_timeout(d)`) | `--lock-timeout S` | `lock_timeout` (seconds) | 0 | how long opening waits for another process to close the database, taking fair turns; 0 fails at once |
| `preload` (`.preload(true)`) | `muninn serve --preload` | `preload` | off | read every collection into RAM when the database opens; see [Keeping data in RAM](../operations/memory.md) |
| `lock_memory` (`.lock_memory(true)`) | `muninn serve --lock-memory` | `lock_memory` | off | also lock it there, so it is never paged out; needs a raised memory-lock limit |
| `preload_progress` (`.preload_progress(f)`) | (logged by the server) | | none | a function called with the progress of reading each collection in |
| `models_dir` (`.models_dir(dir)`) | `--models DIR` (`MUNINN_MODELS`) | `models_dir` | `MUNINN_MODELS`, else `muninn/models` in the user's data directory | where collections find their [embedding models](../concepts/embeddings.md) |
| `embed_threads` (`.embed_threads(n)`) | `--embed-threads N` | `embed_threads` | 0: half the processors, at most 8 | threads that compute embeddings; results do not depend on it |

[Segments, flushes and compaction](../concepts/storage.md) explains what these control, and [Tuning](../tuning.md) when to change them.

## Collection settings

Everything else is per collection and fixed in its [schema](../concepts/schema.md): dimensions, metric, index (`m`, `ef_construction`), quantization, text fields, analyzer, filterable fields and the [embedding model](../concepts/embeddings.md) with its settings.

## Per-query settings

| setting | HTTP / Python | Rust `Query` | command line | default |
|---|---|---|---|---|
| number of results | `k` | `.k(n)` | `-k` | 10 |
| HNSW search effort | `ef` | `.ef(n)` | `--ef` | 64 (at least `k`) |
| candidates re-scored after compressed search | `rerank` | `.rerank(n)` | | 4 × `k` (`sq8`), 16 × `k` (`binary`) |
| candidates per side of a hybrid search | `candidates` | `.candidates(n)` | | `max(4 × k, 40)` |
| text fields searched | `fields` | `.fields([...])` | `--fields a,b` | all |
| hybrid fusion | `fusion` | `.fusion(...)` | `--fusion JSON` | RRF with `k` 60 |
| payload filter | `filter` | `.filter(...)` | `--filter JSON` | none |
| id filter | `ids` | `.id_filter(...)` | | none |
| return payloads | `with_payload` | `.with_payload(true)` | `--with-payload` | no |
| text field weights | `boost` (`{"title": 4}`) | `.boost("title", 4.0)` | | 1 for every field |

## Server options

`muninn serve` adds the address, the API key, the access file (`--auth-config`, see [Users, roles and single sign-on](../operations/auth.md)), the allowed host names, HTTPS (`--tls-cert`, `--tls-key`, `--tls-client-ca`, `--tls-reload-interval`), request limits, timeouts, the number of network threads, the log level, the directory backups through the server may be written to (`--backup-dir`) and the MCP endpoint for AI agents (`--mcp`, `--mcp-read-only`, `--mcp-public-url`, see [AI agents (MCP)](../operations/mcp.md)); see [the command-line reference](cli.md#muninn-serve) for the full list with defaults, and [Running the server](../operations/server.md) for what they protect against.

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `MUNINN_API_KEY` | `muninn serve`, `muninn backup`, `muninn mcp` | the API key every request must send (`Authorization: Bearer <key>`), and the key `muninn backup` and `muninn mcp --url` send to a running server; same as `--api-key`, but not visible in the process list |
| `MUNINN_AUTH_CONFIG` | `muninn serve` | the access file: API keys with roles and collections, identity-provider tokens, trusted proxy headers, audit log; same as `--auth-config` |
| `MUNINN_TLS_CERT`, `MUNINN_TLS_KEY` | `muninn serve` | serve HTTPS with this certificate (chain) and private key, PEM files; same as `--tls-cert` and `--tls-key` (see [HTTPS](../operations/tls.md)) |
| `MUNINN_TLS_CLIENT_CA` | `muninn serve` | require client certificates signed by a CA in this PEM file; same as `--tls-client-ca` |
| `MUNINN_TLS_CA` | `muninn backup`, `muninn mcp` | trust the CAs in this PEM file for an `https://` server, in addition to the system's; same as `--tls-ca` |
| `MUNINN_TLS_CLIENT_CERT`, `MUNINN_TLS_CLIENT_KEY` | `muninn backup`, `muninn mcp` | the client certificate and key to present to a server that requires one; same as `--tls-client-cert` and `--tls-client-key` |
| `MUNINN_MCP` | `muninn serve` | `1` or `true`: serve the MCP endpoint `/mcp` for AI agents; same as `--mcp` |
| `MUNINN_MCP_READ_ONLY` | `muninn serve` | `1` or `true`: offer only the MCP tools that read; same as `--mcp-read-only` |
| `MUNINN_MCP_PUBLIC_URL` | `muninn serve` | the URL agents use for `/mcp` behind a reverse proxy, published in the OAuth metadata; same as `--mcp-public-url` |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | `muninn backup`, `muninn mcp` | when set, the CA certificates trusted for `https://` servers are read from this file or these directories instead of the system's store |
| `MUNINN_MODELS` | everything that opens a database, `muninn model`, `muninn embed`, Python | the models directory, where collections find their embedding models; same as `--models`. Default: `muninn/models` in the user's data directory (`~/.local/share` on Linux, `%LOCALAPPDATA%` on Windows); `/models` in the Docker image. See [Embeddings](../concepts/embeddings.md) |
| `ORT_DYLIB_PATH` | everything that embeds text, Python | the ONNX Runtime library file the embedding models run on (version 1.17 or newer), instead of the one muninn ships beside itself; see [Embeddings](../concepts/embeddings.md#onnx-runtime) |
| `MUNINN_ISA` | everything | limits the processor instructions used for vector comparisons to `scalar`, `avx2`, `avx512` or `neon`, for troubleshooting and comparisons; by default the fastest available is used |
| `RAYON_NUM_THREADS` | everything | threads used for searches and index builds; default one per CPU core |
