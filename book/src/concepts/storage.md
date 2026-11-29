# Segments, flushes and compaction

You do not need to manage any of this: muninn does it in the background. Knowing how it works helps with sizing, tuning and reading statistics.

## The life of a document

```text
upsert ──▶ write-ahead log ──▶ memtable ──(full)──▶ flush ──▶ segment
                                                              │
                         background merging ◀─────────────────┘
```

1. A write is appended to the **write-ahead log** and applied to the collection's **memtable**, an in-memory part searched exactly. It is searchable at once.
2. When the memtable holds 50 000 documents or about 256 MiB (`memtable_max_docs`, `memtable_max_bytes`), it is frozen and a background thread writes it to disk as a **segment**, while a new memtable takes the writes. This is a **flush**. Once the segment is safely on disk, the log entries it contains are deleted.
3. Segments never change once written. Each holds the documents' vectors with their index (HNSW, or exact for small segments), one keyword index per text field, a filter index, the stored documents and the id lookup. Segments are memory-mapped: opening a collection reads almost nothing up front, and the operating system keeps the parts in use in memory.
4. A delete or replacement marks the old version as deleted in its segment; it stops being found at once, and its space is reclaimed when the segment is merged.
5. **Background merging** combines neighbouring segments of similar size (4 at a time), rewrites segments in which 30% or more of the documents are deleted, and keeps the number of segments small, so searches stay fast and deleted documents stop taking space. Merging never builds segments above 4 000 000 documents on its own.

Searches run on a snapshot of the memtable and segments, in parallel over all of them, and never wait for flushes or merges (nor the other way round).

## Flush and compact yourself

`flush` writes the memtable to a segment now and shortens the log. It is not needed for durability, which the log provides; it is useful before a backup, or to make the next start faster.

`compact` flushes, then merges all segments into one and removes deleted and replaced documents for good. Searches and writes continue meanwhile. Use it after a bulk load, to end up with one large optimised index, or after deleting much of a collection.

```rust,ignore
{{#include ../../../crates/muninn/examples/durability.rs:lifecycle}}
```

```text
{{#include ../../samples/rust/durability.out}}
```

Over HTTP: `POST /v1/collections/{name}/flush` and `.../compact`. On the command line: `muninn compact`.

## Loading lots of data

While documents arrive faster than graphs can be built, muninn writes flushed segments without an HNSW graph and builds the graph later, when merging, so every vector is inserted into a graph about once instead of once per flush and again per merge. Those segments are searched exactly in the meantime (correct, just slower). About one to two seconds after the last write (`merge_idle_delay`, default 1 s), they are merged into graph segments whatever their size. In our test, loading 1 million SIFT vectors in durable batches of 1000 and compacting took about 2 minutes, close to the time needed to build the index alone.

When writes outpace the disk altogether, writers wait while two frozen memtables are still being written (`max_pending_flushes`), so memory stays bounded.

## Reading the statistics

`Collection::stats`, `GET /v1/stats` and `muninn stats` report per collection:

| field | meaning |
|---|---|
| `live_docs` | documents that can be found |
| `deleted_docs` | deleted or replaced documents still taking space until merging removes them |
| `memtable_docs` | documents in memory, not yet in a segment (safe in the log) |
| `pending_flushes` | frozen memtables waiting to be written |
| `segments` | the on-disk segments: `id`, `docs` (deleted ones included), `deleted`, and `vector_index` (`hnsw`, `flat`, or `none` without vectors) |
| `last_lsn`, `durable_lsn`, `checkpoint_lsn` | log sequence numbers of the last applied write, the last write on disk, and the last write contained in segments |
| `mapped_bytes`, `resident_bytes`, `locked_bytes` | bytes of segment files memory-mapped, how many of them are in RAM right now, and how many are locked there; see [Keeping data in RAM](../operations/memory.md) |

`durable_lsn` lagging behind `last_lsn` shows writes confirmed but not yet on disk (`batch` and `none` durability); `checkpoint_lsn` lagging shows writes only in the log and memtable.
