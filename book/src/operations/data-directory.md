# The data directory

Everything a database holds lives in its data directory (`--data` on the command line, the path given to `Database::open` in Rust):

```text
data/
├── LOCK                         taken by the program that has the database open
└── collections/
    └── docs/                    one directory per collection
        ├── MANIFEST-<n>         the list of the collection's segments (the two newest are kept)
        ├── wal/<n>.wal          write-ahead log: writes not yet in segments
        ├── seg-<id>.vec         vectors and their index (HNSW graph or exact)
        ├── seg-<id>.t<i>        keyword index of text field i
        ├── seg-<id>.docs        stored documents (text and payload)
        ├── seg-<id>.ids         id lookup
        ├── seg-<id>.pidx        filter index (if the schema has filterable fields)
        └── seg-<id>.<v>.tomb    which documents of the segment are deleted
```

Every file is written under a temporary name, put on disk and then renamed, so a file under its final name is always complete, and every file carries checksums that are verified when it is read. The manifest is replaced the same way, so a crash during a flush or merge leaves the previous state intact; leftover temporary files are cleaned up automatically.

## Rules

- **One program writes at a time.** The `LOCK` file stops a second program from opening the same directory for writing; it gets an "already open" error. Stop the server before using `muninn import`, `search`, `stats`, `compact`, `check` or `restore` on its directory (`muninn backup` asks the running server instead).
- **Readers can stay open beside the writer.** Programs that only read can keep the directory open while one program writes it: `muninn mcp --data DIR --read-only` and `muninn serve --read-only` do this by themselves, and see every change the writer makes from their next request on. In your own programs, open with `Database::open_read_only` and `Options::beside_writer(true)` (Python: `Database.open(path, read_only=True, beside_writer=True)`) and call `refresh()` to see what was written since. Such readers lock nothing and write nothing, so the writer never waits for them, and each refresh shows every collection in a consistent state: every change the writer had made by then, whole, never half of one. A plain read-only open (without that setting, or `--block-writers` on the command line) instead keeps writers out for as long as it is open, and sees the database as it was when it opened.
- **Use a local disk.** muninn relies on memory-mapped files, file locks and fsync behaving as on a local file system (ext4, XFS, NTFS and the like). Network file systems (NFS, SMB) often do not, and are not supported.
- **Do not change files by hand.** Do not delete, edit or copy individual files of a collection. To remove a collection, drop it (`DELETE /v1/collections/{name}`, `Database::drop_collection`). If you need the disk space back, compact.
- **Do not copy it while it is open** and call that a backup: the copy can mix files from before and after a flush. Use `muninn backup`, which is consistent also while the database runs; see [Backups and restore](backups.md).

Files muninn no longer needs are deleted as soon as the change that replaced them is safely on disk: right after a merge for merged-away segments, right after a flush for the log. A reader beside the writer that still uses such a file keeps its copy readable until it moves on (at its next refresh). On Windows, a file that a running search, or a reader in another program, is still reading cannot be deleted; it goes at the next flush, merge or restart instead. For the same reason, on Windows a collection that is dropped while such a reader uses it can be created again under the same name only once that reader has refreshed.

## Dropped and damaged collections

Dropping a collection renames its directory to a hidden name at once (so the name can be reused) and deletes it when nothing uses its files any more, or at the next start. A collection whose files are damaged is left untouched and reported (see [Databases and collections](../concepts/collections.md#when-a-collection-is-damaged)); dropping it deletes its files.
