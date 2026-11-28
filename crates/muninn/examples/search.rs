// Searching: vector, keyword and hybrid queries, how hybrid results are
// combined, and what the scores mean.
//
//   cargo run -p muninn-db --example search
//
// The user guide (book/) shows parts of this file.

use muninn::{
  AnalyzerConfig, Database, Document, Fusion, Metric, Options, Query, Schema,
  VectorField,
};

fn main() -> muninn::Result<()> {
  let db = Database::open("search-data", Options::default())?;
  if db.list_collections()?.iter().any(|name| name == "articles") {
    db.drop_collection("articles")?;
  }
  // ANCHOR: create
  // Two text fields, English text analysis, 4-dimensional vectors.
  let articles = db.create_collection(
    "articles",
    Schema::vector(VectorField::hnsw(4, Metric::Cosine))
      .with_text_fields(["title", "body"])
      .with_analyzer(AnalyzerConfig::english()),
  )?;
  // ANCHOR_END: create
  let doc = |id: &str, v: [f32; 4], title: &str, body: &str| {
    Document::new(id)
      .vector(v)
      .text("title", title)
      .text("body", body)
  };
  articles.upsert(&[
    doc(
      "hnsw",
      [0.9, 0.1, 0.1, 0.0],
      "Graph indexes for nearest neighbour search",
      "HNSW links every vector to its closest neighbours.",
    ),
    doc(
      "bm25",
      [0.1, 0.9, 0.2, 0.0],
      "Ranking documents by keywords",
      "BM25 favours rare words that occur often in short documents.",
    ),
    doc(
      "hybrid",
      [0.6, 0.6, 0.1, 0.1],
      "Hybrid search",
      "Combining vector search with keyword ranking finds more.",
    ),
    doc(
      "quant",
      [0.8, 0.0, 0.5, 0.1],
      "Compressing vectors",
      "Quantization stores one byte per dimension instead of four.",
    ),
  ])?;

  // ANCHOR: vector
  // Nearest neighbours. For cosine collections the score is the cosine
  // similarity: 1 for the same direction, 0 for unrelated vectors.
  let hits = articles.search(&Query::vector([1.0, 0.0, 0.2, 0.0]).k(3))?;
  for h in &hits {
    println!("vector  {:?} {:.3}", h.id, h.score);
  }
  // ANCHOR_END: vector
  assert_eq!(hits[0].id, "hnsw".into());

  // ANCHOR: text
  // Keyword search over every text field; a document scores its best
  // field. The English analyzer matches "ranks" with "ranking".
  let hits = articles.search(&Query::text("keyword ranks"))?;
  for h in &hits {
    println!("text    {:?} {:.3}", h.id, h.score);
  }
  // Only the "title" field.
  let hits = articles.search(&Query::text("search").fields(["title"]))?;
  for h in &hits {
    println!("title   {:?} {:.3}", h.id, h.score);
  }
  // ANCHOR_END: text

  // ANCHOR: hybrid
  // Hybrid search, combined by reciprocal-rank fusion (the default).
  // vector_score and text_score show what each side contributed.
  let q = Query::hybrid([1.0, 0.0, 0.2, 0.0], "keyword ranking");
  for h in &articles.search(&q)? {
    println!(
      "rrf     {:?} {:.4} vector {:?} text {:?}",
      h.id,
      h.score,
      h.vector_score.map(|s| (s * 1000.0).round() / 1000.0),
      h.text_score.map(|s| (s * 1000.0).round() / 1000.0),
    );
  }
  // A weighted blend of normalised scores instead: here the vector side
  // counts three times as much as the keywords.
  let q = q.fusion(Fusion::Weighted {
    vector: 0.75,
    text: 0.25,
  });
  for h in &articles.search(&q)? {
    println!("blend   {:?} {:.3}", h.id, h.score);
  }
  // ANCHOR_END: hybrid
  Ok(())
}
