# Backups and restore

A backup is a consistent copy of a database, or of some of its collections, made while muninn keeps serving searches and writes. It is itself a data directory: you can check it, restore it, or open it.

## What a backup contains

- Every write that was acknowledged before the backup started. Writes that arrive while it runs may or may not be in it.
- Each batch entirely or not at all, never half a batch: a backup is exactly what a crash at one instant would have left on disk, so opening it is an ordinary recovery.
- Collections are captured one after another, each at its own instant. muninn has no transactions across collections, so nothing is lost by this, but two collections in one backup may reflect slightly different moments.
- With `--durability batch` or `none`, a write is acknowledged once the operating system has it, before it is on disk (see [Durability](../concepts/durability.md)). A backup may therefore hold recent writes that the database itself would still lose if the power failed right then.

## What a backup costs

- Writes and searches are not blocked. Flushes and merges are not blocked either, but files they make obsolete stay on disk until the backup has finished, so plan for some extra disk space during a backup of a busy collection. A backup does wait for a flush or merge that is just committing its result, so on a collection in the middle of a large merge it may start only once that merge is done.
- On the same file system as the database, segment files (the bulk of the data) are hard-linked rather than copied: the backup takes seconds and almost no extra space, however large the database. This is safe because muninn never changes a segment file after writing it; it only writes new ones and deletes old ones. The write-ahead log (the recent writes) is always copied.

### Hard links: read this before you touch a backup

A hard link is the same file under a second name, not a copy. So:

- A hard-linked backup shares the disk with the database: if that disk fails, both are gone. Copy the backup elsewhere afterwards (for example with `rsync -a`, which copies files), or make it with `--copy` directly onto another disk.
- **Anything that changes a linked file in the backup changes the live database's file too**: `shred` or `shred -u`, overwriting files in place (`rsync --inplace` into the backup, `dd`), and `chmod -R` or `chown -R` on the backup (owner and permissions belong to the file, so the database's files change too). Deleting or renaming files in the backup, or deleting the whole backup, is safe.
- If a backup will be moved around, modified, or handed to other tools, make it with `--copy`.

## Making a backup

### With the command line

While no server runs on the directory:

```sh
{{#include ../../samples/cli/07-backup.sh}}
```

```text
{{#include ../../samples/cli/07-backup.out}}
```

This only reads the data directory: no recovery runs and nothing is cut, cleaned up or flushed. The files are copied as they are, and opening the backup later performs the recovery that opening the database would have performed, on the copy. A collection that opening would refuse (its log is damaged in the middle, say) is not backed up and is listed as skipped; [`muninn check`](#checking-data-on-disk) on the database shows why.

`--collection NAME` (repeatable) backs up only those collections; `--copy` copies every file instead of hard-linking.

### From a running server

Backups through the server are off unless it is started with `--backup-dir DIR`; every backup then goes into a new directory inside `DIR`:

```sh
{{#include ../../samples/ops/00-serve.sh}}
```

While the server runs, `muninn backup --data` finds the directory in use and asks the server (at `--server`, by default `http://127.0.0.1:7700`; the API key is taken from `MUNINN_API_KEY` or `--api-key`). For a server with [HTTPS](tls.md), pass its `https://` address; `--tls-ca` names a CA to trust besides the system's, and `--tls-client-cert` with `--tls-client-key` a client certificate. `--to` must lie inside the server's `--backup-dir`. The command tells the server which directory it means, and the server refuses if it serves another one, so with several servers on one machine the wrong database is never backed up:

```sh
{{#include ../../samples/ops/03-backup-cli.sh}}
```

```text
{{#include ../../samples/ops/03-backup-cli.out}}
```

Or call the endpoint directly; `path` is resolved inside `--backup-dir` (see [the HTTP API](../reference/http-api.md#backup-post-v1backup)):

```sh
{{#include ../../samples/ops/02-backup.sh}}
```

```json
{{#include ../../samples/ops/02-backup.out}}
```

`last_lsn` is the last write in the backup; `skipped` lists collections that could not be backed up, with the reason.

### From Rust

```rust,ignore
{{#include ../../../crates/muninn/examples/backup.rs:backup}}
```

```text
{{#include ../../samples/rust/backup.out}}
```

`Collection::backup_to` backs up one collection; `muninn::backup_offline(source, target, &options)` backs up a database no program has open, reading only.

### Rules for the target

The target must be a new directory, or an existing empty one: a backup never overwrites anything, and the target may not lie inside the database directory. Two backups started into the same directory cannot mix: the first claims it, the second fails without touching it.

A nightly backup with cron, keeping a week:

```text
0 3 * * * muninn backup --data /srv/muninn --to /backups/$(date +\%F) && find /backups -mindepth 1 -maxdepth 1 -mtime +7 -exec rm -rf {} +
```

### When a backup fails

A collection whose files could not be opened, or one deleted while the backup runs, is not backed up; the backup completes for the others, lists the missing ones, and the command exits with status 1.

If the backup itself fails, or the machine or the process dies in the middle of it, the database is not affected: a backup only reads the database's files (hard links add entries to the backup's directory, not to the database's). The target is left recognisably unfinished: a file named `INCOMPLETE` is the first thing a backup writes and the last thing it removes, after everything else is safely on disk, and muninn refuses to open, check or restore a directory holding it. Delete the directory and run the backup again.

A finished backup holds `BACKUP.json`, saying when it was made, by which version of muninn, and up to which write each collection goes.

## Restoring

Check the backup, stop the server, restore into a new directory, and start the server on it:

```sh
{{#include ../../samples/cli/09-restore.sh}}
```

```text
{{#include ../../samples/cli/09-restore.out}}
```

```sh
{{#include ../../samples/cli/10-restored.sh}}
```

```json
{{#include ../../samples/cli/10-restored.out}}
```

`muninn restore` checks the backup first and refuses a damaged or unfinished one. It copies every file (the backup is left as it was and can be restored again), under the same unfinished-marker protocol as a backup. From Rust:

```rust,ignore
{{#include ../../../crates/muninn/examples/backup.rs:restore}}
```

You can also start a server directly on a backup directory. That restores it too, but the backup then becomes the live database and changes as it is used; keep another copy if you may need it again.

To restore a single collection, restore the backup into a scratch directory, stop the server, and move `collections/<name>` from the scratch directory into the database's `collections/` directory (rename or remove the old one first). A collection directory is self-contained.

## Checking data on disk

`muninn check` verifies every file of a data directory or backup without changing anything:

```sh
{{#include ../../samples/cli/08-check.sh}}
```

```text
{{#include ../../samples/cli/08-check.out}}
```

It reads every byte: the checksum of every data file (opening a database only checks their structure, to stay fast), the structure of every segment, that the manifests agree with the files present, and the write-ahead log: every file header, the chain from one file to the next, every record's checksum, and that every record after the last flush can be decoded. It judges what it finds exactly as opening would, and takes about as long as reading the directory once. `--json` prints a machine-readable report; `--verbose` also lists notes for healthy collections.

It reports:

- **Problems**: damage that makes opening a collection fail, makes muninn refuse it, or would lose data, such as a flipped bit in a segment file, a missing file, an unreadable manifest or damage in the middle of the log; and data written by a newer version of muninn, which this version refuses to open (nothing is damaged then; open it with the newer version).
- **Notes**: harmless findings the next open cleans up, such as a log ending in a partly written record (what a crash or power cut normally leaves; that write was never acknowledged) or files left behind by an interrupted flush.

Exit status: `0` no problems, `1` problems found, `2` the check could not run (the directory does not exist, or a muninn server or command has it open).

A database open for writing cannot be checked, because its files change while they are read: check a backup of it instead. One that programs only have open for reading (`Database::open_read_only`) can be checked, and backed up with `muninn backup --data`, while they keep it open. A fresh backup of a healthy database checks clean. From Rust:

```rust,ignore
{{#include ../../../crates/muninn/examples/backup.rs:check}}
```

When a check finds problems in a collection, restore that collection from a backup that checks clean. If opening refused a collection because its log is damaged in the middle (a `WAL-DAMAGED` file in its directory says so), the writes after the damage cannot be recovered from that directory; deleting `WAL-DAMAGED` opens the collection with the writes before the damage.
