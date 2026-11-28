# Operating muninn

This guide covers what you need to run muninn in production: backups and restores, verifying data on disk, and monitoring with Prometheus. Endpoint details are in [API.md](API.md).

## Backups

A backup is a consistent copy of a database, or of some of its collections, made while muninn keeps serving searches and writes. It is itself a data directory: you can open it, check it, or restore it.

What a backup contains:

- Every write that was acknowledged before the backup started. Writes that arrive while it runs may or may not be in it.
- With `--durability batch` or `none`, a write is acknowledged once the operating system has it, before it is on disk. A backup may therefore contain recent writes that the database itself would still lose if the power failed right then; the backup is then slightly ahead of what the database recovers.
- Each batch entirely or not at all, never half a batch: a backup is exactly what a crash at one instant would have left on disk, so opening it is a normal recovery.
- Collections are captured one after another, each at its own instant. muninn has no transactions across collections, so nothing is lost by this, but two collections in one backup may reflect slightly different moments.

What a backup costs:

- Writes and searches are not blocked. Background flushes and merges are not blocked either, but files they make obsolete stay on disk until the backup has finished, so plan for some extra disk space during a backup of a busy collection. A backup does wait for a flush or merge that is just writing its result (it needs a moment of the lock they hold while they commit), so on a collection in the middle of a large merge it may start only once the merge is done.
- On the same file system as the database, segment files (the bulk of the data) are hard-linked rather than copied: the backup takes seconds and almost no extra space, whatever the size of the database. This is safe because muninn never changes a segment file after writing it; it only ever writes new ones and deletes old ones. The write-ahead log (the recent writes) is always copied.
- A hard-linked backup shares the disk with the database: if that disk fails, both are gone. Either copy the backup elsewhere afterwards (for example with `rsync -a`, which copies the files), or make it with `--copy` directly onto another disk.
- A hard link is the same file under a second name, not a copy. **Anything that changes a linked file in the backup changes the live database's file too**: `shred` or `shred -u`, editing or overwriting files in place (`rsync --inplace` into the backup, `dd`), and `chmod -R` / `chown -R` on the backup (permissions belong to the file, so the database's files change owner or mode as well). Deleting or renaming files in the backup, or the whole backup, is safe. If a backup will be moved around, modified, or handed to other tools, make it with `--copy`.

### Making a backup

With the command-line tool, while no server runs on the directory:

```sh
muninn backup --data /srv/muninn --to /backups/2026-11-28
```

This reads the directory without changing anything in it: no recovery runs, nothing is cut or cleaned up. The files are copied exactly as they are, and opening the backup later performs the recovery that opening the database would have performed, on the copy. A collection that opening would refuse (its log is damaged in the middle, say) is not backed up and is listed as skipped; run `muninn check` on the database to see why.

While a server runs on the directory, the same command asks the server to make the backup through the HTTP API. The server must have been started with `--backup-dir`, and `--to` must lie inside that directory. The command tells the server which directory it means, and the server refuses if it serves another one, so with several servers on one machine the wrong database is never backed up:

```sh
muninn serve --data /srv/muninn --backup-dir /backups
muninn backup --data /srv/muninn --to /backups/2026-11-28
# the server is at another address, or needs a key:
MUNINN_API_KEY=... muninn backup --server http://127.0.0.1:7700 --to /backups/2026-11-28
```

Directly over HTTP (the path is resolved inside the server's `--backup-dir`):

```sh
curl -sS -X POST -H 'Content-Type: application/json' \
  -d '{"path": "2026-11-28"}' http://127.0.0.1:7700/v1/backup
```

From Rust:

```rust
let report = db.backup_to("/backups/2026-11-28")?;
// a database no process has open, read-only:
muninn::backup_offline("/srv/muninn", "/backups/x", &Default::default())?;
// or one collection:
db.collection("docs")?.backup_to("/backups/docs-2026-11-28")?;
// or with options:
db.backup_with("/backups/x", &muninn::BackupOptions {
  copy: true,
  collections: Some(vec!["docs".into()]),
})?;
```

Options: `--collection NAME` (repeatable) backs up only those collections; `--copy` copies every file instead of hard-linking.

The target must be a new directory, or an existing empty one. A backup never overwrites anything, and the target may not lie inside the database directory. Two backups started into the same directory at once cannot mix: the first claims it, the second fails without touching it.

A nightly backup with cron, keeping a week:

```sh
0 3 * * * muninn backup --data /srv/muninn --to /backups/$(date +\%F) && find /backups -maxdepth 1 -mtime +7 -exec rm -rf {} +
```

### When a backup fails

A collection whose files could not be opened when the database started is not backed up, and neither is one deleted while the backup runs; the backup still completes for the others, lists the missing collections, and the command exits with status 1.

If the backup itself fails, or the machine or process dies in the middle of it, the database is not affected: a backup only reads the database's files (hard links add entries to the backup's directory, not the database's). The target is left recognisably unfinished: an `INCOMPLETE` file is the first thing a backup writes and the last thing it removes, after everything else is safely on disk. muninn refuses to open, restore or pass a directory holding that file. Delete the directory and run the backup again.

A finished backup holds `BACKUP.json`, describing when it was made, by which muninn version, and up to which write each collection goes.

### Checking a backup

Run `muninn check` on every backup you intend to rely on, for example right after making it:

```sh
muninn check --data /backups/2026-11-28
```

### Restoring

Stop the server, then restore into a new directory and start the server on it:

```sh
muninn restore --from /backups/2026-11-28 --data /srv/muninn-restored
muninn serve --data /srv/muninn-restored
```

`muninn restore` checks the backup first and refuses a damaged or unfinished one. It copies every file (the backup is left as it was and can be restored again) under the same unfinished-marker protocol as a backup.

You can also start a server directly on a backup directory. That restores it too, but the backup then becomes the live database and changes as it is used; keep another copy if you may need it again.

To restore a single collection, restore the backup into a scratch directory, stop the server, and move `collections/<name>` from the scratch directory into the database's `collections/` directory (replacing or renaming the old one first). A collection directory is self-contained.

## Checking data on disk

`muninn check` verifies every file of a data directory or backup without changing anything:

```sh
muninn check --data /srv/muninn
muninn check --data /srv/muninn --json     # machine-readable report
muninn check --data /srv/muninn --verbose  # also notes for healthy collections
```

It reads every byte: the checksum of every segment, tombstone and manifest file (opening a database only checks their structure, to stay fast), the structure of every segment as opening would see it, that the manifests agree with the files present, and the write-ahead log: every file header, the chain from one file to the next, every record's checksum, and that every record after the last flush can be decoded. It takes about as long as reading the whole directory once.

It reports:

- **Problems**: damage that makes opening a collection fail, makes muninn refuse it, or would lose data. For example a flipped bit in a segment file, a missing file, an unreadable manifest, damage in the middle of the log.
- **Notes**: harmless findings that the next open cleans up, for example a log that ends in a partly written record (what a crash or power cut normally leaves; the record was never acknowledged) or files left behind by an interrupted flush.

Exit status: `0` no problems, `1` problems found, `2` the check could not run (the directory does not exist, or a muninn server or command has it open).

A running database cannot be checked, because its files change while they are read. Check a backup of it instead: a fresh backup of a healthy database checks clean.

When a check finds problems in a collection, restore that collection from a backup that checks clean. If opening refused a collection because its log is damaged in the middle (a `WAL-DAMAGED` file in its directory says so), the writes after the damage cannot be recovered from that directory; deleting `WAL-DAMAGED` opens the collection with the writes before the damage.

From Rust: `muninn::check(dir)` returns a `CheckReport`; `muninn::restore(backup, dir)` restores.

## Monitoring with Prometheus

`muninn serve` exposes metrics at `GET /metrics` in the Prometheus text format. The endpoint is protected like the rest of the API: when an API key is set, scrapes need `Authorization: Bearer <key>`, and the `Host` the scraper uses must be allowed (`--allowed-host`). A scrape costs about as much as `GET /v1/stats`; request counting costs a few atomic additions per request.

```yaml
scrape_configs:
  - job_name: muninn
    authorization:
      credentials: "<api key>"   # only if the server has one
    static_configs:
      - targets: ["127.0.0.1:7700"]
```

### Metrics

Requests:

| metric | type | meaning |
|---|---|---|
| `muninn_http_requests_total{method, route, code}` | counter | requests answered; `route` is the route template such as `/v1/collections/{name}/search`, `other` for unknown routes and methods |
| `muninn_http_request_duration_seconds{method, route}` | histogram | time to answer, 100 µs to 60 s buckets |
| `muninn_http_requests_in_flight` | gauge | requests being processed, the scrape included |

Collections (label `collection`):

| metric | type | meaning |
|---|---|---|
| `muninn_collection_documents` | gauge | documents that can be found |
| `muninn_collection_deleted_documents` | gauge | deleted or replaced documents still taking space until compaction |
| `muninn_collection_memtable_documents` | gauge | recent documents held in memory (already safe in the log) |
| `muninn_collection_pending_flushes` | gauge | full memtables waiting to be written to segments |
| `muninn_collection_segments` | gauge | on-disk segments |
| `muninn_collection_segment_bytes` | gauge | size of the segment files |
| `muninn_collection_wal_bytes` | gauge | size of the write-ahead log |
| `muninn_collection_last_lsn`, `_durable_lsn`, `_checkpoint_lsn` | gauge | sequence numbers of the last write, the last write on stable storage, the last write in segments |
| `muninn_collection_writable` | gauge | 1 normally; 0 after a disk failure, until the server restarts |
| `muninn_wal_appended_bytes_total` | counter | bytes written to the log since startup |
| `muninn_wal_syncs_total` | counter | log fsyncs since startup |
| `muninn_flush_duration_seconds` | summary | memtables written to segments (`_count`) and time spent (`_sum`) |
| `muninn_flush_failures_total` | counter | failed flush attempts (each is retried) |
| `muninn_compaction_duration_seconds` | summary | segment merges, background and explicit (`_count`), and time spent (`_sum`) |
| `muninn_compaction_failures_total` | counter | failed merges |

Server:

| metric | type | meaning |
|---|---|---|
| `muninn_collections` | gauge | collections open |
| `muninn_collections_unavailable` | gauge | collections whose files could not be opened at startup |
| `muninn_backups_total{result}` | counter | backups made through the HTTP API, `ok` or `error` |
| `muninn_backup_last_success_timestamp_seconds` | gauge | when the last HTTP backup succeeded (absent until one has) |
| `muninn_backup_last_duration_seconds` | gauge | how long it took |
| `muninn_build_info{version}` | gauge | always 1 |
| `process_start_time_seconds` | gauge | server start time |

Counters start from zero when the server starts.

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

The backup metrics only count backups made through the HTTP API (including `muninn backup` against a running server). For backups made otherwise, check the age of the newest `BACKUP.json` instead.
