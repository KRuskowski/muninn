# muninn-db

**The muninn database library for Rust.** muninn is an embedded vector database and full-text search engine written in Rust, built for speed. It stores documents that carry a vector, text fields and a JSON payload, and finds them by vector similarity, by keyword relevance (BM25), or by both at once, with filters on payload fields. It runs inside your program (Rust or Python) or as a small HTTP server.

This is the crate to add if you use muninn from Rust:

```sh
cargo add muninn-db
```

The package is called `muninn-db` (the name `muninn` was taken on crates.io), but the library is imported as `muninn`:

```rust
use muninn::{
  Database, Document, Error, FieldSpec, Filter, Metric, Options, Query, Schema,
  VectorField,
};
use serde_json::json;

fn main() -> muninn::Result<()> {
  // Open the database directory, creating it if needed.
  let db = Database::open("quickstart-data", Options::default())?;

  // A collection whose documents have a 3-dimensional vector compared by
  // cosine similarity, a full-text field "title", and a payload field
  // "lang" that searches can filter on. Created on the first run only.
  let docs = match db.collection("docs") {
    Ok(docs) => docs,
    Err(Error::NotFound(_)) => db.create_collection(
      "docs",
      Schema::vector(VectorField::hnsw(3, Metric::Cosine))
        .text_fields(["title"])
        .filterable(FieldSpec::keyword("lang")),
    )?,
    Err(e) => return Err(e),
  };

  // Add (or replace) documents. The batch is stored all-or-nothing and
  // is on disk and searchable when the call returns.
  docs.upsert(&[
    Document::new(1u64)
      .vector([0.9, 0.1, 0.0])
      .text("title", "Embedded vector database written in Rust")
      .payload(json!({"lang": "en", "year": 2026})),
    Document::new(2u64)
      .vector([0.8, 0.3, 0.1])
      .text("title", "Eingebettete Vektordatenbank")
      .payload(json!({"lang": "de", "year": 2025})),
    Document::new(3u64)
      .vector([0.1, 0.2, 0.9])
      .text("title", "Keyword search with BM25 ranking")
      .payload(json!({"lang": "en", "year": 2024})),
  ])?;

  // The two documents whose vectors are most similar to the query.
  let hits = docs.search(&Query::vector([0.85, 0.2, 0.05]).k(2))?;
  for hit in &hits {
    println!("vector: {:?} score {:.3}", hit.id, hit.score);
  }

  // Documents containing any of the words, best BM25 match first.
  let hits = docs.search(&Query::text("vector database"))?;
  for hit in &hits {
    println!("text:   {:?} score {:.3}", hit.id, hit.score);
  }

  // Both at once (hybrid), only English documents, with their payload.
  let hits = docs.search(
    &Query::hybrid([0.85, 0.2, 0.05], "rust database")
      .filter(Filter::eq("lang", "en"))
      .with_payload(true),
  )?;
  for hit in &hits {
    println!(
      "hybrid: {:?} payload {}",
      hit.id,
      hit.payload.as_ref().unwrap()
    );
  }
  Ok(())
}
```

This example is `examples/quickstart.rs`; run it with `cargo run -p muninn-db --example quickstart` in a checkout. More examples, and the full API, are in the [user guide](https://kruskowski.github.io/muninn/) and on [docs.rs](https://docs.rs/muninn-db).

## Which package do I need?

muninn is published as several crates, but almost everyone needs only one of these:

| you want to | use | install |
|---|---|---|
| use muninn as a library in a Rust program | [`muninn-db`](https://crates.io/crates/muninn-db) | `cargo add muninn-db`, then `use muninn::...` |
| run the HTTP server or the `muninn` command-line tool | [`muninn-server`](https://crates.io/crates/muninn-server) | a [prebuilt binary](https://github.com/KRuskowski/muninn/releases), Docker, or `cargo install muninn-server` |
| use muninn from Python | [`muninn-vectordb`](https://pypi.org/project/muninn-vectordb/) on PyPI | `pip install muninn-vectordb`, then `import muninn_db` |

The other crates are the building blocks `muninn-db` is made of. `muninn-db` re-exports what you need from them, so you don't add them yourself unless you want just one piece (for example only the vector index):

| crate | what it is |
|---|---|
| [`muninn-core`](https://crates.io/crates/muninn-core) | shared types: document ids, search hits, top-k, filters as bit sets, errors, the file container format |
| [`muninn-simd`](https://crates.io/crates/muninn-simd) | vector distance kernels (AVX-512, AVX2, NEON, scalar), picked at runtime |
| [`muninn-vector`](https://crates.io/crates/muninn-vector) | vector indexes: HNSW, exact search, SQ8 and binary compression |
| [`muninn-text`](https://crates.io/crates/muninn-text) | full-text search: analysis, inverted index, BM25 |
| [`muninn-filter`](https://crates.io/crates/muninn-filter) | the payload filter language and payload indexes |
| [`muninn-store`](https://crates.io/crates/muninn-store) | durable storage: write-ahead log, memory-mapped files, id map, manifest |
| [`muninn-embed`](https://crates.io/crates/muninn-embed) | text embedding models (BERT family) that turn text into vectors |

All muninn crates share one version number; use the same version of each.

## Installing muninn

- **Rust library:** `cargo add muninn-db` (Rust 1.89 or newer). The package is `muninn-db`; the library is imported as `muninn`.
- **Server and command-line tool:** download `muninn` for Linux (x86-64, ARM64; glibc 2.28 or newer) or Windows (x86-64) from the [GitHub releases](https://github.com/KRuskowski/muninn/releases), with `SHA256SUMS` to verify; or run it in Docker, `docker run --rm -p 127.0.0.1:7700:7700 -e MUNINN_API_KEY=... kruskowski/muninn` (also `ghcr.io/kruskowski/muninn`; see [Docker](https://github.com/KRuskowski/muninn/blob/main/docs/DOCKER.md)); or build it with `cargo install muninn-server`, which installs the `muninn` command.
- **Python:** `pip install muninn-vectordb` (Python 3.9 or newer; wheels for Linux x86-64/ARM64 and Windows), then `import muninn_db`.

Details for every option: [Installation](https://kruskowski.github.io/muninn/installation.html) in the user guide.

## Links

- User guide: <https://kruskowski.github.io/muninn/>
- Source, issues and releases: <https://github.com/KRuskowski/muninn>
- Changelog: <https://github.com/KRuskowski/muninn/blob/main/CHANGELOG.md>

Licensed under the MIT license.
