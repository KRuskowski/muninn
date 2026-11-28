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

- **One program at a time.** The `LOCK` file stops a second program from opening the same directory; it gets an "already open" error. Stop the server before using `muninn import`, `search`, `stats`, `compact`, `check` or `restore` on its directory (`muninn backup` asks the running server instead).
- **Use a local disk.** muninn relies on memory-mapped files, file locks and fsync behaving as on a local file system (ext4, XFS, NTFS and the like). Network file systems (NFS, SMB) often do not, and are not supported.
- **Do not change files by hand.** Do not delete, edit or copy individual files of a collection. To remove a collection, drop it (`DELETE /v1/collections/{name}`, `Database::drop_collection`). If you need the disk space back, compact.
- **Do not copy it while it is open** and call that a backup: the copy can mix files from before and after a flush. Use `muninn backup`, which is consistent also while the database runs; see [Backups and restore](backups.md).

Files muninn no longer needs are deleted as soon as the change that replaced them is safely on disk: right after a merge for merged-away segments, right after a flush for the log. On Windows, a file that a running search is still reading cannot be deleted; it goes at the next flush, merge or restart instead.

## Dropped and damaged collections

Dropping a collection renames its directory to a hidden name at once (so the name can be reused) and deletes it when nothing uses its files any more, or at the next start. A collection whose files are damaged is left untouched and reported (see [Databases and collections](../concepts/collections.md#when-a-collection-is-damaged)); dropping it deletes its files.
