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

**Deleting and writing in one batch.** `write(upserts, deletes)` deletes some documents and adds or replaces others as one atomic batch: a search sees all of it or none of it, and after a crash all of it is there or none of it. The deletes come first, so an id in both lists ends up with its new document. Older muninn releases cannot open a collection whose log still holds such a batch (they report it as data from a newer version); after a flush the log no longer holds it.

## Fetching

`get` returns the current version of a document, or nothing if there is none. In a cosine collection the vector comes back normalised to length 1, because that is how it is stored. Over HTTP: `GET /v1/collections/{name}/documents/{id}`; an id made only of digits is read as a number, add `?id_type=string` to fetch the string id `"12"`.

## Deleting

`delete` removes documents by id, atomically like `upsert`; ids that do not exist are ignored. `delete_counted` (and the HTTP `DELETE`, which answers with `deleted`) also says how many of the ids existed:

```rust,ignore
{{#include ../../../crates/muninn/examples/documents.rs:delete}}
```

## Listing

`scan(filter)` returns every live document, or every one whose payload matches a [filter](filters.md), in the order they were written (a replaced document at the place of its last write). It reads one consistent state and loads all matches into memory at once, so use it for small collections or selective filters.

A deleted or replaced document stops being found at once. Its space is reclaimed later, when background merging rewrites the part of the collection that held it; see [Segments, flushes and compaction](storage.md).

## Ids: numbers or strings?

Use whatever identifies the document in your own system: a database row id, a file path, a URL, a UUID. Numeric ids take a little less space; string ids save you a mapping table. Both can be mixed in one collection.
