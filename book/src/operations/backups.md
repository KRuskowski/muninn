# Backups and restore

> **Being extended.** Online backups of a running database (a library call, a `muninn backup` command and an HTTP endpoint), restore, and a `muninn check` command that verifies every file are being added in [#35](https://github.com/KRuskowski/muninn/issues/35). This page will describe them once they land. Until then, use the offline backup below.

## Offline backup

A copy of the data directory taken while no program has it open is a complete, consistent backup:

1. Stop the server (Ctrl-C or SIGTERM; it writes everything to disk before it exits), or close the database in your program (drop the `Database` and every `Collection` handle).
2. Copy the whole data directory.
3. Start the server again.

```sh
{{#include ../../samples/cli/07-backup.sh}}
```

```json
{{#include ../../samples/cli/07-backup.out}}
```

To restore, stop the server, replace the data directory with the copy, and start it again. To make the copy smaller and the restored database faster to open, compact the collections before stopping (`POST /v1/collections/{name}/compact` or `muninn compact`).

Do not copy the directory while it is open: the copy can mix files from before and after a flush or merge and may not open.
