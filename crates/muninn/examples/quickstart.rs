// Quick start: store documents that carry a vector, a title and a JSON
// payload, then find them by similarity, by keywords and by both.
//
//   cargo run -p muninn-db --example quickstart
//
// The data goes to ./quickstart-data; running it again reuses it. The
// user guide (book/) and README.md show this file.

// ANCHOR: all
use muninn::{
  Database, Document, Error, FieldSpec, Filter, Metric, Options, Query, Schema,
  VectorField,
};
use serde_json::json;

fn main() -> muninn::Result<()> {
  // ANCHOR: open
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
        .with_text_fields(["title"])
        .with_filterable(FieldSpec::keyword("lang")),
    )?,
    Err(e) => return Err(e),
  };
  // ANCHOR_END: open

  // ANCHOR: upsert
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
  // ANCHOR_END: upsert

  // ANCHOR: search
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
  // ANCHOR_END: search
  Ok(())
}
// ANCHOR_END: all
