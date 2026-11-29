# Documents and ids

A document has:

- an **id**: a non-negative whole number (up to 2^64 - 1) or a string of up to 64 KiB. Numeric and string ids are separate: `7` and `"7"` are two different documents.
- a **vector**, required if the schema has a vector field and not allowed otherwise. It must have exactly the schema's number of dimensions.
- **text** for any of the schema's text fields. A document may leave fields out; fields the schema does not declare are refused.
- a **payload**: any JSON value, stored and returned exactly as given. [Filters](filters.md) read the schema's filterable fields from it. Payloads may be nested up to 100 levels deep.

## Writing

`upsert` adds documents, or replaces the whole document when the id already exists (nothing of the old version is kept). Every call is one atomic batch: if any document in it is invalid nothing is stored, a search sees all of the batch or none of it, and after a crash the batch is either there or not. When the call returns, the documents are searchable and as safe as the [durability](durability.md) setting promises.

```rust,ignore
{{#include ../../../crates/muninn/examples/documents.rs:ids}}
```

```rust,ignore
{{#include ../../../crates/muninn/examples/documents.rs:replace}}
```

**Batch sizes.** Each batch costs one write to the log and, with the default durability, one disk flush. Batches of hundreds to thousands of documents load data much faster than single documents. Several threads writing at once share disk flushes, so total throughput grows with the number of writers. The HTTP bulk endpoint and `muninn import` split a stream of documents into batches of 1000 by themselves.

**Deleting and writing in one batch.** `write(upserts, deletes)` deletes some documents and adds or replaces others as one atomic batch: a search sees all of it or none of it, and after a crash all of it is there or none of it. The deletes come first, so an id in both lists ends up with its new document. Over HTTP: `POST /v1/collections/{name}/documents:write` with `{"upserts": [...], "deletes": [...]}`; in Python: `docs.write(upserts=..., deletes=...)`. Older muninn releases cannot open a collection whose log still holds such a batch (they report it as data from a newer version); after a flush the log no longer holds it.

## Fetching

`get` returns the current version of a document, or nothing if there is none. In a cosine collection the vector comes back normalised to length 1, because that is how it is stored. Over HTTP: `GET /v1/collections/{name}/documents/{id}`; an id made only of digits is read as a number, add `?id_type=string` to fetch the string id `"12"`.

## Deleting

`delete` removes documents by id, atomically like `upsert`; ids that do not exist are ignored. `delete_counted` (and the HTTP `DELETE`, which answers with `deleted`) also says how many of the ids existed:

```rust,ignore
{{#include ../../../crates/muninn/examples/documents.rs:delete}}
```

## Listing

`scan(filter)` goes through every live document, or every one whose payload matches a [filter](filters.md), in the order they were written (a replaced document at the place of its last write). It reads one consistent state, taken when the scan starts, and hands documents out one at a time as you iterate, so it needs little memory however large the collection is, and writes go on while it runs (with a filter, each in-memory part is filtered once under the lock writes take, as a search does). Until it is dropped, the scan keeps what its state needs: the files and the recent writes held in memory at its start.

**Paging.** `scan_page(filter, cursor, limit)` returns up to `limit` documents and a cursor for the next page (none at the end). Each page reads the collection as it is at that moment, nothing is held in between: documents written after the cursor's position come on later pages, including documents replaced in the meantime (which then come a second time, with their new content), and deleted ones do not come any more. A page never skips a document. But when background merging (or `compact`) merged the part of the collection a cursor points into, or the database was reopened, the scan restarts at the beginning of the merged part, so documents of earlier pages may come again, up to the whole merged part (after `compact`, possibly everything). If repeats matter, deduplicate by id, or read one `scan` (one snapshot) to the end instead of paging. A cursor can be kept as text (`cursor.to_string()`, `str.parse()`). Over HTTP the pages are `GET /v1/collections/{name}/documents?limit=N&cursor=C`, or `POST .../documents:scan` with a filter; in Python `docs.scan(filter)` is an iterator over one snapshot, and `scan.cursor` continues later.

A deleted or replaced document stops being found at once. Its space is reclaimed later, when background merging rewrites the part of the collection that held it; see [Segments, flushes and compaction](storage.md).

## Ids: numbers or strings?

Use whatever identifies the document in your own system: a database row id, a file path, a URL, a UUID. Numeric ids take a little less space; string ids save you a mapping table. Both can be mixed in one collection.
