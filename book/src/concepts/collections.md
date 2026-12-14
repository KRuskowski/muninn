# Databases and collections

A **database** is a directory on local disk. Inside it, each **collection** is a named set of documents that share one [schema](schema.md), with its own files, its own write-ahead log and its own background work. Collections are independent: a search, a write or a problem in one does not affect the others.

```text
data/                 the database directory
├── LOCK              held by the program that has the database open
└── collections/
    ├── docs/         one directory per collection
    └── notes/
```

## Opening a database

`Database::open(dir, options)` opens the directory, creating it if needed, and reopens every collection in it. Opening replays each collection's write-ahead log, so every write that was confirmed before the program stopped (or crashed) is back; see [Durability](durability.md).

Only one program at a time can have a database open: a second `Database::open`, a second `muninn serve`, or a `muninn import` on the same directory fails with an "already open" error until the first one closes. Within one program, share the `Database` (or the `Collection` handles taken from it) between threads instead of opening the directory twice. A `Database` closes when it and every `Collection` handle taken from it are dropped; the server closes it when it shuts down.

**Reading from several programs.** `Database::open_read_only(dir, options)` opens a database for reading only. Any number of programs can have it open read-only at the same time, but not while one has it open for writing, and `Database::open` fails while a read-only opener has it. A read-only opener sees every write confirmed before it opened, changes nothing in the directory and refuses every write, so it works on a read-only directory, on a backup, or inside a sandbox that only allows reading. (The one file it may create is an empty lock file in a backup or restored copy that has none yet, where the folder can be written.) Programs that take turns can each open a database for one task and close it again, so one writer and many readers share it over time. In Python: `Database.open(path, read_only=True)`; for the server: `muninn serve --read-only`, which answers writes with `403 read_only`.

**Reading while another program writes.** A program that reads for a long time (a search service, an AI assistant's `muninn mcp --read-only`) would keep the writer out for as long as it runs. Open it beside the writer instead: `Database::open_read_only(dir, Options::default().beside_writer(true))`. It then locks nothing, the writer can open the database and keep writing, and `Database::refresh()` shows what the writer wrote since the last refresh: new and changed documents, deletes, new and dropped collections. A refresh with nothing new is very cheap (a few file-system checks), so calling it before every request is fine; each refresh shows every collection in a consistent state, every write whole. Searches that are running during a refresh finish on what they started with. `muninn serve --read-only` and `muninn mcp --read-only` work this way by default (`--block-writers` gives the behaviour above).

**Waiting for the other side.** By default both kinds of opening fail at once with "already open" when the other side has the database; the message says whether readers or a writer (with its process id) have it. With `Options::default().lock_timeout(Duration::from_secs(10))` (Python `lock_timeout=10`, command line `--lock-timeout 10`) they wait up to that long instead. Waiting is fair: a writer that waits goes ahead of readers that arrive after it, so readers that keep opening the database cannot shut a writer out. If the holder crashes, the operating system releases the lock at once (on Windows within moments). The price of fairness: while a writer waits, newly arriving readers wait behind it, also when the writer cannot get in before its timeout runs out; they then fail with "about to be opened for writing" (the waiting writer may be another program or another `Database` in the same one), so keep a writer's timeout in proportion to how long readers keep the database open. A child process started while a program has a database open briefly holds a copy of its lock, until the child starts its program; a program that starts processes and reopens a database right after closing it should reopen with a short `lock_timeout`. `muninn check` and offline backups only read, so they run while readers have the database open.

The [options](../reference/configuration.md) given to `open` apply to every collection: durability, memory limits and background merging.

## Collections

```rust,ignore
{{#include ../../../crates/muninn/examples/documents.rs:create}}
```

- **Names** are 1 to 64 characters: ASCII letters, digits, `_` and `-`.
- **Creating** a collection fixes its schema; it cannot be changed later. To change it, create a new collection and copy the documents over.
- **Dropping** a collection deletes it and its files. The name can be reused immediately; handles to the old collection that are still held fail with "not found" from then on.
- **Listing**: `Database::list_collections` returns the names, sorted. `GET /v1/collections` and `muninn stats` do the same over HTTP and on the command line.

A `Collection` handle is cheap to clone, and every method can be called from many threads at once. Searches never wait for writes, flushes or merges, and writes never wait for searches.

## When a collection is damaged

If a collection's files are damaged (by a failing disk, or by someone editing them), the database still opens and the other collections work normally. The damaged collection is reported with the reason: `Database::open_failures` in Rust, the `unavailable` list of `GET /v1/collections` and `GET /v1/stats` over HTTP. Asking for it returns the error; dropping it deletes its files. Restore it from a [backup](../operations/backups.md).
