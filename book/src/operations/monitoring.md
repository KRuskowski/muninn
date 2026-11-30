# Monitoring

## Prometheus metrics

`muninn serve` exposes metrics at `GET /metrics` in the Prometheus text format. The endpoint is protected like the rest of the API: when an API key is set, scrapes need `Authorization: Bearer <key>` (with an access file, a key with the `admin` role on all collections), and the `Host` the scraper uses must be allowed (`--allowed-host`, see [Running the server](server.md)). A scrape costs about as much as `GET /v1/stats`; counting requests costs a few atomic additions per request.

```sh
{{#include ../../samples/ops/05-metrics.sh}}
```

```text
{{#include ../../samples/ops/05-metrics.out}}
```

```sh
{{#include ../../samples/ops/06-requests.sh}}
```

```text
{{#include ../../samples/ops/06-requests.out}}
```

A scrape configuration:

```yaml
scrape_configs:
  - job_name: muninn
    authorization:
      credentials: "<api key>"   # only if the server has one
    static_configs:
      - targets: ["127.0.0.1:7700"]
```

Counters start from zero when the server starts.

### Requests

| metric | type | meaning |
|---|---|---|
| `muninn_http_requests_total{method, route, code}` | counter | requests answered; `route` is the route template such as `/v1/collections/{name}/search`, `other` for unknown routes and methods |
| `muninn_http_request_duration_seconds{method, route}` | histogram | time to answer, buckets from 100 µs to 60 s |
| `muninn_http_requests_in_flight` | gauge | requests being processed, the scrape included |

### Collections

All with the label `collection`.

| metric | type | meaning |
|---|---|---|
| `muninn_collection_documents` | gauge | documents that can be found |
| `muninn_collection_deleted_documents` | gauge | deleted or replaced documents still taking space until compaction |
| `muninn_collection_memtable_documents` | gauge | recent documents held in memory (already safe in the log) |
| `muninn_collection_pending_flushes` | gauge | full memtables waiting to be written to segments |
| `muninn_collection_segments` | gauge | on-disk segments |
| `muninn_collection_segment_bytes` | gauge | size of the segment files |
| `muninn_collection_wal_bytes` | gauge | size of the write-ahead log |
| `muninn_collection_mapped_bytes` | gauge | bytes of segment files memory-mapped |
| `muninn_collection_resident_bytes` | gauge | how many of them are in RAM right now; searches needing the rest wait for the disk ([Keeping data in RAM](memory.md)) |
| `muninn_collection_locked_bytes` | gauge | how many of them are locked in RAM (`--lock-memory`) |
| `muninn_collection_last_lsn`, `_durable_lsn`, `_checkpoint_lsn` | gauge | sequence numbers of the last write, the last write on stable storage, the last write in segments |
| `muninn_collection_writable` | gauge | 1 normally; 0 after a disk failure, until the server restarts |
| `muninn_wal_appended_bytes_total` | counter | bytes written to the log |
| `muninn_wal_syncs_total` | counter | log fsyncs |
| `muninn_flush_duration_seconds` | summary | memtables written to segments (`_count`) and the time spent (`_sum`) |
| `muninn_flush_failures_total` | counter | failed flush attempts (each is retried) |
| `muninn_compaction_duration_seconds` | summary | segment merges, background and explicit (`_count`), and the time spent (`_sum`) |
| `muninn_compaction_failures_total` | counter | failed merges |

[Segments, flushes and compaction](../concepts/storage.md) explains what these parts are.

### Server

| metric | type | meaning |
|---|---|---|
| `muninn_collections` | gauge | collections open |
| `muninn_collections_unavailable` | gauge | collections whose files could not be opened at startup |
| `muninn_backups_total{result}` | counter | backups made through the server, `ok` or `error` |
| `muninn_backup_last_success_timestamp_seconds` | gauge | when the last backup through the server succeeded (absent until one has) |
| `muninn_backup_last_duration_seconds` | gauge | how long it took |
| `muninn_build_info{version}` | gauge | always 1 |
| `process_start_time_seconds` | gauge | when the server started |

The backup metrics count backups made through the server (`POST /v1/backup`, including `muninn backup` against a running server). For backups made otherwise, watch the age of the newest `BACKUP.json` instead ([Backups and restore](backups.md)).

### Suggested alerts

| alert | expression |
|---|---|
| a collection refuses writes | `muninn_collection_writable == 0` |
| a collection failed to open | `muninn_collections_unavailable > 0` |
| flushes keep failing (disk full?) | `increase(muninn_flush_failures_total[10m]) > 0` |
| writes outpace the disk | `muninn_collection_pending_flushes >= 2` for 10 minutes |
| server errors | `sum(rate(muninn_http_requests_total{code=~"5.."}[5m])) > 0` |
| slow searches | `histogram_quantile(0.99, sum by (le) (rate(muninn_http_request_duration_seconds_bucket{route="/v1/collections/{name}/search"}[5m]))) > 0.1` |
| no recent backup | `time() - muninn_backup_last_success_timestamp_seconds > 26 * 3600` |
| space waiting to be reclaimed | `muninn_collection_deleted_documents > muninn_collection_documents` |
| a collection is partly out of RAM | `muninn_collection_resident_bytes < 0.95 * muninn_collection_mapped_bytes` |
| a segment could not be locked (`--lock-memory`) | `muninn_collection_locked_bytes < muninn_collection_mapped_bytes` |

## Other signals

- **Health**: `GET /v1/health` answers `{"status": "ok", "version": "..."}` without an API key, for load balancers and container health checks.
- **Statistics**: `GET /v1/stats` (or `muninn stats` while the server is stopped) reports every collection's document counts, memtable, segments and log positions; [Segments, flushes and compaction](../concepts/storage.md#reading-the-statistics) explains each field. Its `unavailable` list names collections that could not be opened, with the reason.
- **Logs** on standard error: startup, shutdown, backups and errors at the default level, every request with `--log-level debug`.
- **Response times**: every write and search response carries `took_us`, the server's own time for it in microseconds.
- **Integrity**: `muninn check` on a backup verifies every byte of it ([Checking data on disk](backups.md#checking-data-on-disk)).

`503 unavailable` answers without `Retry-After` mean a collection stopped accepting writes after a disk failure (fix the disk, then restart); frequent `503` answers with `Retry-After` mean the server is at its request or memory limits (see [Running the server](server.md#limits)).

With an access file, requests can also be counted per user or service (`per_principal = true` in `[metrics]`), and every request is written to the audit log; see [Users, roles and single sign-on](auth.md#per-principal-metrics).
