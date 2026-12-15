# muninn

A local, embedded vector database and full-text search engine written in Rust, built for speed.

muninn stores documents that carry a vector, text fields and a JSON payload, and finds them by vector similarity, by keyword relevance (BM25), or by both at once (hybrid search), with filters on payload fields. It runs inside your program, or as a small HTTP server next to it. Every write goes to a write-ahead log first, and you choose how strictly writes are protected.

It can also turn text into vectors itself: give a collection an embedding model (for example `bge-small-en-v1.5`, downloaded once with `muninn model fetch`), and documents need only their text, while searches take a plain question and find documents by meaning. The model runs inside muninn, on the CPU; nothing else has to run beside it. See [Embeddings](https://kruskowski.github.io/muninn/concepts/embeddings.html).

**User guide: <https://kruskowski.github.io/muninn/>**: installation, getting started in Rust, over HTTP, on the command line and in Python, concepts, tuning, operations and reference.

Supported platforms: Linux (x86-64, ARM64) and Windows (x86-64).

## Install

| for | install |
|---|---|
| the `muninn` server and command-line tool | a binary from [GitHub releases](https://github.com/KRuskowski/muninn/releases), or Docker: `ghcr.io/kruskowski/muninn` or `kruskowski/muninn` on Docker Hub (see [docs/DOCKER.md](docs/DOCKER.md)) |
| Rust | `cargo add muninn-db` (imported as `muninn`) |
| Python | `pip install muninn-vectordb` (imported as `muninn_db`) |

Details: [Installation](https://kruskowski.github.io/muninn/installation.html).

## Quick start

### Rust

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

`cargo run -p muninn-db --example quickstart` runs it from a checkout. More: [Getting started in Rust](https://kruskowski.github.io/muninn/getting-started/rust.html).

### Server

```sh
muninn serve --data ./data &
J='Content-Type: application/json'
curl -sS -X PUT -H "$J" localhost:7700/v1/collections/docs \
  -d '{"vector": {"dim": 3}, "text_fields": ["title"], "filterable": {"lang": "keyword"}}'
curl -sS -X POST -H "$J" localhost:7700/v1/collections/docs/documents \
  -d '{"documents": [{"id": 1, "vector": [0.1, 0.2, 0.3], "text": {"title": "hello world"}, "payload": {"lang": "en"}}]}'
curl -sS -X POST -H "$J" localhost:7700/v1/collections/docs/search \
  -d '{"vector": [0.1, 0.2, 0.3], "text": "hello", "filter": {"eq": {"lang": "en"}}, "with_payload": true}'
```

The server listens on 127.0.0.1 only; before exposing it, read [Running the server](https://kruskowski.github.io/muninn/operations/server.html). More: [Getting started with the HTTP server](https://kruskowski.github.io/muninn/getting-started/http.html), [on the command line](https://kruskowski.github.io/muninn/getting-started/cli.html), [in Python](https://kruskowski.github.io/muninn/getting-started/python.html), and the [HTTP API reference](docs/API.md). In production: [Backups and restore](https://kruskowski.github.io/muninn/operations/backups.html) (consistent backups of a running server, `muninn check`) and [Monitoring](https://kruskowski.github.io/muninn/operations/monitoring.html) (Prometheus `/metrics`).

AI agents such as Claude Code and Claude Desktop can search and edit a database through the Model Context Protocol: `claude mcp add --transport stdio muninn -- muninn mcp --data /path/to/data`, or `muninn serve --mcp` for agents on other machines. See [AI agents (MCP)](https://kruskowski.github.io/muninn/operations/mcp.html).

## Performance

Measured on a dedicated GCP c4-standard-16 (16 vCPUs, Xeon Platinum 8581C) on 2026-11-28, commit ac3828c, against hnswlib 0.8.0, faiss 1.16.0, usearch 2.26.6 and tantivy 0.27.0, all on the same machine with the same settings (HNSW M=16, ef_construction=200, k=10). Full report, raw JSON and the exact protocol: `crates/muninn-bench/results/2026-11-28-dedicated-vm/REPORT.md` and `docs/BENCHMARKS.md`. Rerun with `crates/muninn-bench/scripts/bench_all.sh`.

Vector search, queries per second at a recall@10 target (one thread / 16 threads):

| dataset, recall | muninn | muninn SQ8 | faiss | hnswlib | usearch |
|---|---|---|---|---|---|
| SIFT1M, ≥ 0.95 | 15,806 / 164,146 | 22,465 / 246,086 | 10,172 / 89,752 | 8,644 / 77,839 | 5,401 / 53,381 |
| SIFT1M, ≥ 0.99 | 6,920 / 71,800 | 10,036 / 110,341 | 5,199 / 49,040 | 3,343 / 30,493 | 2,128 / 20,775 |
| GloVe-100, ≥ 0.9 | 1,944 / 20,797 | 2,608 / 29,151 | 1,676 / 17,616 | 1,718 / 16,260 | 1,098 / 11,743 |
| NYTimes-256, ≥ 0.9 | 3,176 / 31,933 | 5,476 / 57,882 | 1,968 / 20,436 | 2,146 / 19,408 | 1,168 / 11,976 |

Keyword search (BM25 top 10) on 1M MS MARCO passages, queries per second (one thread / 16 threads) and 99th-percentile latency:

| analyzer | muninn | tantivy |
|---|---|---|
| default | 1,990 / 19,695, p99 2.3 ms | 1,089 / 12,023, p99 5.5 ms |
| English (stop words, stemming) | 2,444 / 24,019, p99 1.9 ms | 1,576 / 17,349, p99 4.2 ms |

Through the whole database (durable inserts, flush, compaction, then search), vector search runs 2-7% and keyword search about 2% slower than the bare indexes above. Index build with 16 threads (measured separately on the same machine type at a later commit, `crates/muninn-bench/results/2026-11-28-build-scaling/`): muninn builds fastest of the three on every dataset, SIFT1M 17.6 s (hnswlib 27.5 s, faiss 28.0 s), GloVe-100 29.8 s (37.8 s, 35.0 s), NYTimes-256 9.8 s (12.0 s, 12.7 s); with 4 threads too.

## Building from source

```sh
cargo build --release -p muninn-server   # the muninn binary: target/release/muninn
scripts/check.sh                         # format, lints, tests
scripts/check-docs.sh                    # builds the user guide and runs its samples (needs mdbook)
```

The guide's sources are in `book/`, the design in `docs/ARCHITECTURE.md`, and what changed in `CHANGELOG.md`.

## License

MIT, see `LICENSE`.
