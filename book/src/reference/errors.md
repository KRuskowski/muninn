# Errors and limits

## Error kinds

Every interface reports the same kinds of error, with a message that says exactly what is wrong and where (which field, which line of an import, which part of a filter):

| HTTP code | status | Rust `muninn::Error` | Python `muninn_db.` | when |
|---|---|---|---|---|
| `invalid_argument` | 400 | `InvalidArgument`, `DimensionMismatch` | `InvalidArgumentError` | malformed JSON, unknown keys, a vector of the wrong dimension, an invalid schema or filter, an undeclared text or filterable field |
| `unauthenticated` | 401 | | | an API key or access file is set and the request has no valid credentials: no key, a wrong key, or a token that is expired, meant for another application, from another issuer or badly signed (the message says which) |
| `forbidden` | 403 | | | the caller is known but its role or collections do not allow the request; the `Host` or `Origin` header names a host that is not allowed; a backup while backups through the server are off, or into a path outside `--backup-dir` |
| `read_only` | 403 | `InvalidArgument` | `ReadOnlyError` (an `InvalidArgumentError`) | a write to a database opened read-only (`open_read_only`, `read_only=True`, `muninn serve --read-only`) |
| `not_found` | 404 | `NotFound` | `NotFoundError` | unknown collection, document or route |
| `method_not_allowed` | 405 | | | the route exists, but not with this method |
| `request_timeout` | 408 | | | the body did not arrive within `--body-timeout`, or a bulk import paused longer than `--bulk-idle-timeout` |
| `already_exists` | 409 | `AlreadyExists` | `AlreadyExistsError` | creating a collection whose name is taken; a backup or restore into a directory that is not empty |
| `payload_too_large` | 413 | | | the body exceeds `--body-limit`, or a bulk line exceeds `--bulk-line-limit` |
| `unsupported_media_type` | 415 | | | a body without `Content-Type: application/json` |
| `internal` | 500 | `Io`, `Corrupt`, `Unsupported` | `StorageError`, `CorruptionError`, `UnsupportedError` | disk errors, damaged files, data written by a newer muninn, a collection that could not be opened |
| `unavailable` | 503 | `Unavailable` | `UnavailableError` | with `Retry-After`: too many requests or too much data in flight, retry after that many seconds; without it: a collection stopped accepting writes after a disk failure and needs a restart |
| | | `ResourceLimit` | `ResourceLimitError` | opening with memory locking (`lock_memory`, `--lock-memory`) while the process may not lock that much memory; the message says how much is needed and how to raise the limit ([Keeping data in RAM](../operations/memory.md)) |

Over HTTP, every error has this body:

```json
{{#include ../../samples/http/10-error.out}}
```

In Rust, `muninn::Error` is marked non-exhaustive: later versions may add kinds, so a `match` on it needs a catch-all arm. The command line prints `error: <message>` on standard error and exits with status 1 (status 2 for a wrong command line). In Python, errors are exceptions derived from `muninn_db.MuninnError`; most also derive from the built-in exception that fits (`InvalidArgumentError` from `ValueError`, `NotFoundError` from `LookupError`, `StorageError` from `OSError`), and Python adds `DatabaseClosedError`, `DatabaseLockedError` (a directory open in another process) and `ForkedProcessError`.

**What is safe to retry.** A validation error (`invalid_argument`) means nothing was written; fix the request. `unavailable` with `Retry-After` means nothing was done; retry after the delay. After an `internal` error or a lost connection during a write, the write may or may not have been applied: retrying an upsert is safe, because writing the same document again replaces it.

## Limits

| what | limit |
|---|---|
| collection name | 1 to 64 ASCII letters, digits, `_` or `-` |
| vector dimensions | 1 to 65 536 |
| HNSW `m` | 2 to 256 |
| text and filterable field names | 1 to 255 bytes |
| filterable fields per collection | 4096 |
| document id | a number from 0 to 2^64 - 1, or a string of up to 64 KiB |
| payload nesting | 100 levels |
| words in a keyword query | 1024 different words |
| filter nesting | 32 levels |
| results per search (`k`) | 1 to 10 000 over HTTP and the command line |
| request body (HTTP) | 16 MiB by default (`--body-limit`); bulk imports are streamed and unlimited, 1 MiB per line by default (`--bulk-line-limit`) |
| bulk import batch (HTTP) | 1 to 100 000 documents (`?batch=`) |
| import batch (command line) | 1 to 1 000 000 documents (`--batch`) |
