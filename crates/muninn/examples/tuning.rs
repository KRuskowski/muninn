// Tuning: HNSW graph settings, one-byte vector compression (SQ8), search
// effort, and options for loading many documents.
//
//   cargo run --release -p muninn-db --example tuning
//
// The user guide (book/) shows parts of this file.

use std::time::Duration;

use muninn::{
  Database, Document, IndexKind, Metric, Options, Quantization, Query, Schema,
  VectorField,
};

/// A deterministic pseudo-random 32-dimensional vector.
fn vector(i: usize) -> Vec<f32> {
  let mut x = i as u64;
  (0..32)
    .map(|_| {
      x = x
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
      (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    })
    .collect()
}

fn main() -> muninn::Result<()> {
  // ANCHOR: options
  // Bulk loading: acknowledge writes once they reached the operating
  // system and put them on disk every 100 ms, and keep more documents
  // in memory before writing a segment.
  let opts = Options::default()
    .sync_every(Duration::from_millis(100))
    .memtable_max_docs(100_000);
  // ANCHOR_END: options
  let db = Database::open("tuning-data", opts)?;
  if db
    .list_collections()?
    .iter()
    .any(|name| name == "embeddings")
  {
    db.drop_collection("embeddings")?;
  }
  // ANCHOR: schema
  // A denser graph (m = 24) built with more effort, and vectors
  // compressed to one byte per dimension for the first search pass.
  let field = VectorField {
    dim: 32,
    metric: Metric::Cosine,
    index: IndexKind::Hnsw {
      m: 24,
      ef_construction: 300,
    },
    quantization: Quantization::Sq8,
  };
  let c = db.create_collection("embeddings", Schema::vector(field))?;
  // ANCHOR_END: schema

  // ANCHOR: load
  // Large batches: one log write and one disk flush per batch.
  let n = 12_000;
  for start in (0..n).step_by(4_000) {
    let batch: Vec<Document> = (start..start + 4_000)
      .map(|i| Document::new(i as u64).vector(vector(i)))
      .collect();
    c.upsert(&batch)?;
  }
  // Merge everything into one segment with one graph.
  c.compact()?;
  let stats = c.stats()?;
  println!(
    "{} documents in {} segment(s), index {}",
    stats.live_docs,
    stats.segments.len(),
    stats.segments[0].vector_index
  );
  // ANCHOR_END: load

  // ANCHOR: search
  // More effort per query: a longer candidate list (ef) and more
  // compressed candidates re-scored with the original vectors (rerank).
  let q = Query::vector(vector(1234)).k(10).ef(128).rerank(100);
  let hits = c.search(&q)?;
  println!("best match {:?}, score {:.3}", hits[0].id, hits[0].score);
  // ANCHOR_END: search
  assert_eq!(hits[0].id, 1234u64.into());
  Ok(())
}
