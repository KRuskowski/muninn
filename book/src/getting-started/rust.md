# Getting started in Rust

Add the library to your project. It is published as `muninn-db` and imported as `muninn`:

```sh
cargo add muninn-db serde_json
```

(`serde_json` is for writing payloads with the `json!` macro.) The complete program below is `crates/muninn/examples/quickstart.rs` in the repository; run it from a checkout with `cargo run -p muninn-db --example quickstart`.

## Open a database and create a collection

A database is a directory. A collection is a named set of documents with a fixed [schema](../concepts/schema.md): here a 3-dimensional vector compared by cosine similarity, a text field `title`, and a payload field `lang` that searches can filter on.

```rust,ignore
{{#include ../../../crates/muninn/examples/quickstart.rs:open}}
```

`Database::open` takes the directory to itself: a second program (or a second `Database` in the same program) that opens it gets an "already open" error until the first one is dropped. Programs that only read can open it beside the writer instead, with `Database::open_read_only(dir, Options::default().beside_writer(true))`, and call `refresh()` to see what the writer wrote since (see [Databases and collections](../concepts/collections.md)). The `match` creates the collection on the first run and reuses it afterwards.

## Add documents

```rust,ignore
{{#include ../../../crates/muninn/examples/quickstart.rs:upsert}}
```

`upsert` adds documents, or replaces the documents that already have these ids. The batch is atomic: after a crash it is either completely there or not at all, and no search sees half of it. When `upsert` returns, the documents are searchable and, with the default options, on disk.

## Search

```rust,ignore
{{#include ../../../crates/muninn/examples/quickstart.rs:search}}
```

It prints:

```text
{{#include ../../samples/rust/quickstart.out}}
```

- A **vector** query returns the `k` documents (default 10) with the most similar vectors. For cosine, the score is the cosine similarity: 1 is the same direction.
- A **text** query returns documents that contain any of the words, ranked by BM25: rarer words, more occurrences and shorter fields score higher. Only document 1 contains "vector" or "database"; the German title has no word in common with the query.
- A **hybrid** query runs both and fuses the two rankings; the filter keeps only English documents, and `with_payload(true)` returns each document's payload.

## The whole program

```rust,ignore
{{#include ../../../crates/muninn/examples/quickstart.rs:all}}
```

## Search by meaning

With the `embed` feature (`cargo add muninn-db --features embed`), a collection can turn text into vectors itself with an [embedding model](../concepts/embeddings.md): name it in the schema with `Embedding::known("bge-small-en-v1.5")?`, write documents with text only, and search with `Query::semantic(text)` (by meaning) or `Query::hybrid_text(text)` (meaning and keywords). Fetch the model once with `muninn model fetch bge-small-en-v1.5`. `muninn::embed::Embedder` turns text into vectors without a collection.

## Next steps

- More examples, each a complete program in `crates/muninn/examples/`: `documents` (ids, replacing, fetching, deleting), `search` (queries and scores), `filters`, `text` (analyzers), `tuning` and `durability`. The [Concepts](../concepts/index.md) chapters walk through them.
- The API documentation of every type is on [docs.rs/muninn-db](https://docs.rs/muninn-db).
- `Collection` handles are cheap to clone and can be used from many threads at once; searches run in parallel with writes and never block them.
