# Monitoring

> **Being extended.** A Prometheus `/metrics` endpoint (requests, latencies, collection sizes, write-ahead log and merge activity) is being added in [#35](https://github.com/KRuskowski/muninn/issues/35). This page will describe it once it lands.

What is available now:

- **Health**: `GET /v1/health` answers `{"status": "ok", "version": "..."}` without an API key, for load balancers and container health checks.
- **Statistics**: `GET /v1/stats` (or `muninn stats` while the server is stopped) reports every collection's document counts, memtable, segments and log positions; [Segments, flushes and compaction](../concepts/storage.md#reading-the-statistics) explains each field. Its `unavailable` list names collections that could not be opened, with the reason.
- **Logs** on standard error: startup, shutdown and errors at the default level, every request with `--log-level debug`.
- **Response times**: every write and search response carries `took_us`, the server's own time for it in microseconds.

Worth alerting on:

| signal | meaning |
|---|---|
| a non-empty `unavailable` list | a collection's files are damaged; restore it from a backup |
| `503 unavailable` answers without `Retry-After` | a collection stopped accepting writes after a disk failure; fix the disk, then restart |
| frequent `503` answers with `Retry-After` | the server is at its request or memory limits; see [Running the server](server.md#limits) |
| `pending_flushes` staying at its maximum (2) | writes arrive faster than the disk can take them; writers are being slowed down |
| `deleted_docs` large compared with `live_docs` | space waiting to be reclaimed; it is merged away in the background, or run `compact` |
