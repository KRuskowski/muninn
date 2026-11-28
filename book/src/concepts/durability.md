# Durability

Every write (an upsert or a delete batch) is first appended to the collection's write-ahead log, then applied. You choose when muninn confirms a write, that is, when `upsert` returns or the HTTP response is sent:

| mode | a write is confirmed | after a program crash | after a power cut or operating system crash | speed |
|---|---|---|---|---|
| `each` (the default) | once it is on disk (fsync) | nothing confirmed is lost | nothing confirmed is lost | each batch waits for the disk |
| `batch` | once the operating system has it; muninn puts it on disk at least every `--sync-interval-ms` (10 ms) | nothing confirmed is lost | at most the last interval (plus one disk flush) of confirmed writes is lost | much faster for small batches |
| `none` | once the operating system has it | nothing confirmed is lost | recent confirmed writes can be lost | fastest |

```rust,ignore
{{#include ../../../crates/muninn/examples/durability.rs:modes}}
```

On the command line and the server: `--durability each|batch|none` and `--sync-interval-ms`. In every mode, an unconfirmed write is never half there: a batch is atomic, so after a crash it is either completely present or completely absent.

## Choosing

- Keep `each` when every confirmed write matters (the default). Several writers at once share disk flushes (group commit), so throughput still grows with the number of writers, and large batches cost one flush each.
- Use `batch` for high write rates of small batches when losing the last few milliseconds in a power cut is acceptable, for example data you can re-import.
- Use `none` for bulk loads you can repeat from the source, then call `flush` (or let the server shut down cleanly), which puts everything on disk.

## Recovery

When a database is opened, each collection replays its log. Every confirmed write comes back, within the limits of its mode. A write that was being appended when the machine went down is detected (every log record is checksummed) and dropped cleanly, without stopping the collection from opening. If the log is damaged in the middle rather than cut off at the end, the collection refuses to open instead of silently dropping the writes after the damage; restore it from a [backup](../operations/backups.md).

Replay is quick, because the log only holds the writes since the last flush (see [Segments, flushes and compaction](storage.md)); the server flushes when it shuts down cleanly, so its next start has nothing to replay.

## Disk failures

If a write to disk fails in a way that leaves a collection's state uncertain (for example the disk is full or returns an error), the collection stops accepting writes and reports itself unavailable (`Error::Unavailable`; `503 unavailable` over HTTP, without `Retry-After`). Searches keep working. Fix the cause, then reopen the database (restart the server): reopening recovers every confirmed write.
