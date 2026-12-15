//! Collections with an embedding model: vectors computed from text on
//! write and from queries on search, the model checked by its hash, and
//! the log replayed without it. Uses tiny random models (no download).
//!
//! With the `embed` feature off (`cargo test -p muninn-db --test
//! embed`), the tests at the end check that such collections still open,
//! take documents with vectors, and refuse to embed with a clear error.

mod common;

use common::TestDir;
use muninn::{
  Database, Document, Embedding, Error, Metric, Options, Pooling, Query,
  Schema, VectorField,
};
#[cfg(feature = "embed")]
use std::path::Path;

/// A schema embedding field `body` with the custom model `model`.
fn schema(model: &str) -> Schema {
  Schema::vector(VectorField::flat(32, Metric::Cosine))
    .text_fields(["title", "body"])
    .embedding(
      Embedding::custom(model, Pooling::Mean)
        .max_tokens(64)
        .fields(["title", "body"])
        .query_prefix("q: ")
        .document_prefix("d: "),
    )
}

#[cfg(feature = "embed")]
mod on {
  use super::*;
  use muninn::embed::testing::write_tiny_model;
  use muninn::embed::{Embedder, ModelSettings};

  fn models(dir: &TestDir) -> std::path::PathBuf {
    let m = dir.path().join("models");
    write_tiny_model(&m.join("tiny")).unwrap();
    m
  }

  fn opts(models: &Path) -> Options {
    Options::default().models_dir(models).embed_threads(3)
  }

  fn tiny(models: &Path) -> Embedder {
    Embedder::open(
      &models.join("tiny"),
      &ModelSettings::new(Pooling::Mean).max_tokens(64),
      1,
    )
    .unwrap()
  }

  #[test]
  fn documents_get_vectors_from_their_text() {
    let dir = TestDir::new("embed-write");
    let m = models(&dir);
    let db = Database::open(dir.path().join("db"), opts(&m)).unwrap();
    let c = db.create_collection("notes", schema("tiny")).unwrap();
    // The hashes of the files were read from the model at creation.
    let e = c.schema().embedding.clone().unwrap();
    for (file, h) in e.sha256.files() {
      assert_eq!(
        h,
        muninn::embed::sha256_file(&m.join("tiny").join(file)).unwrap()
      );
    }
    assert_eq!(e.fields, ["title", "body"]);
    let given = vec![0.5f32; 32];
    c.upsert(&[
      Document::new(1u64)
        .text("title", "the cat")
        .text("body", "fast"),
      Document::new(2u64).text("body", "a vector database"),
      Document::new(3u64)
        .text("body", "dog")
        .vector(given.clone()),
    ])
    .unwrap();
    let model = tiny(&m);
    let want = model
      .embed(&["d: the cat\nfast", "d: a vector database"])
      .unwrap();
    for (id, w) in [(1u64, &want[0]), (2, &want[1])] {
      let got = c.get(&id.into()).unwrap().unwrap().vector.unwrap();
      let cos: f32 = got.iter().zip(w).map(|(a, b)| a * b).sum();
      assert!(cos > 0.999_99, "doc {id}: cosine {cos}");
    }
    // A given vector is kept (cosine collections store it normalised).
    let got = c.get(&3u64.into()).unwrap().unwrap().vector.unwrap();
    assert!((got[0] - (1.0 / 32f32.sqrt())).abs() < 1e-6);

    // Searching by meaning: the query is embedded with its prefix.
    let q = model.embed(&["q: a vector database"]).unwrap().remove(0);
    let by_vec = c.search(&Query::vector(q).k(3)).unwrap();
    let by_text = c
      .search(&Query::semantic("a vector database").k(3))
      .unwrap();
    assert_eq!(by_text, by_vec);
    assert_eq!(by_text.len(), 3);
    // Hybrid from one string: both sides scored.
    let h = c.search(&Query::hybrid_text("database").k(3)).unwrap();
    assert_eq!(h[0].id, 2u64.into());
    assert!(h[0].vector_score.is_some() && h[0].text_score.is_some());
    // Bad arguments fail before anything is embedded.
    assert!(matches!(
      c.search(&Query::semantic("x").filter(muninn::Filter::eq("nope", 1))),
      Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
      c.search(&Query::hybrid_text("x").fields(["nope"])),
      Err(Error::InvalidArgument(_))
    ));
    // A document without a vector and without any of the fields.
    let err = c.upsert(&[Document::new(9u64)]).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err}");
    assert!(c.get(&9u64.into()).unwrap().is_none());
    // Combined writes embed too.
    c.write(&[Document::new(4u64).text("body", "rust")], &[1u64.into()])
      .unwrap();
    assert!(c.get(&4u64.into()).unwrap().unwrap().vector.is_some());
  }

  /// The log holds the vectors: reopening without the model replays it,
  /// and only embedding new text needs the model.
  #[test]
  fn replay_needs_no_model() {
    let dir = TestDir::new("embed-replay");
    let m = models(&dir);
    let db_dir = dir.path().join("db");
    let before;
    {
      let db = Database::open(&db_dir, opts(&m)).unwrap();
      let c = db.create_collection("notes", schema("tiny")).unwrap();
      c.upsert(&[Document::new(1u64).text("body", "the cat")])
        .unwrap();
      before = c.get(&1u64.into()).unwrap().unwrap();
    }
    std::fs::remove_dir_all(&m).unwrap();
    let db = Database::open(&db_dir, opts(&m)).unwrap();
    let c = db.collection("notes").unwrap();
    assert_eq!(c.get(&1u64.into()).unwrap().unwrap(), before);
    let v = before.vector.clone().unwrap();
    assert_eq!(c.search(&Query::vector(v)).unwrap()[0].id, 1u64.into());
    assert_eq!(c.search(&Query::text("cat")).unwrap()[0].id, 1u64.into());
    let err = c
      .upsert(&[Document::new(2u64).text("body", "dog")])
      .unwrap_err();
    match err {
      Error::Unavailable(m) => {
        assert!(m.contains("tiny") && m.contains("not in"), "{m}")
      }
      e => panic!("{e}"),
    }
    assert!(matches!(
      c.search(&Query::semantic("cat")),
      Err(Error::Unavailable(_))
    ));
    // With vectors, writes go on.
    c.upsert(&[Document::new(2u64).vector(vec![1.0; 32])])
      .unwrap();
    // Fetching the model makes the running collection embed again.
    models(&dir);
    c.upsert(&[Document::new(3u64).text("body", "dog")])
      .unwrap();
  }

  /// Other files under the model's name (any of the three) are
  /// refused, never used.
  #[test]
  fn a_different_model_is_refused() {
    let dir = TestDir::new("embed-mismatch");
    let m = models(&dir);
    let db_dir = dir.path().join("db");
    {
      let db = Database::open(&db_dir, opts(&m)).unwrap();
      db.create_collection("notes", schema("tiny")).unwrap();
    }
    for file in ["model.onnx", "tokenizer.json", "config.json"] {
      // Same name, one file changed.
      write_tiny_model(&m.join("tiny")).unwrap();
      let mut bytes = std::fs::read(m.join("tiny").join(file)).unwrap();
      bytes.push(b'\n');
      std::fs::write(m.join("tiny").join(file), bytes).unwrap();
      let db = Database::open(&db_dir, opts(&m)).unwrap();
      let c = db.collection("notes").unwrap();
      let err = c
        .upsert(&[Document::new(1u64).text("body", "cat")])
        .unwrap_err();
      match &err {
        Error::Unavailable(msg) => {
          assert!(msg.contains("refusing") && msg.contains(file), "{msg}")
        }
        e => panic!("{file}: {e}"),
      }
      assert!(c.get(&1u64.into()).unwrap().is_none());
      assert!(c.search(&Query::semantic("cat")).is_err());
    }
    write_tiny_model(&m.join("tiny")).unwrap();
    // A model whose vectors have another dimension.
    let db2 = Database::open(dir.path().join("db2"), opts(&m)).unwrap();
    let s = Schema::vector(VectorField::flat(8, Metric::Cosine))
      .text_fields(["body"])
      .embedding(Embedding::custom("tiny", Pooling::Cls).max_tokens(64));
    let c2 = db2.create_collection("small", s).unwrap();
    let err = c2
      .upsert(&[Document::new(1u64).text("body", "x")])
      .unwrap_err();
    assert!(err.to_string().contains("dimensions"), "{err}");
  }

  #[test]
  fn creating_needs_a_custom_model_present() {
    let dir = TestDir::new("embed-create");
    let m = models(&dir);
    let db = Database::open(dir.path().join("db"), opts(&m)).unwrap();
    let err = db.create_collection("x", schema("absent")).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err}");
    // Known models bring their hash, so they may be fetched later.
    let s = Schema::vector(VectorField::hnsw(384, Metric::Cosine))
      .text_fields(["body"])
      .embedding(Embedding::known("bge-small-en-v1.5").unwrap());
    let c = db.create_collection("bge", s).unwrap();
    let e = c.schema().embedding.clone().unwrap();
    assert_eq!(e.pooling, Pooling::Cls);
    assert!(e.query_prefix.starts_with("Represent this sentence"));
    let err = c
      .upsert(&[Document::new(1u64).text("body", "x")])
      .unwrap_err();
    assert!(err.to_string().contains("muninn model fetch"), "{err}");
  }

  /// Vectors do not depend on the number of embedding threads.
  #[test]
  fn thread_count_does_not_change_vectors() {
    let dir = TestDir::new("embed-threads");
    let m = models(&dir);
    let docs: Vec<Document> = (0..100u64)
      .map(|i| {
        Document::new(i).text("body", "the cat ".repeat(i as usize % 9 + 1))
      })
      .collect();
    let mut seen = Vec::new();
    for threads in [1, 4] {
      let db = Database::open(
        dir.path().join(format!("db{threads}")),
        opts(&m).embed_threads(threads),
      )
      .unwrap();
      let c = db.create_collection("n", schema("tiny")).unwrap();
      c.upsert(&docs).unwrap();
      seen.push(
        (0..100u64)
          .map(|i| c.get(&i.into()).unwrap().unwrap().vector.unwrap())
          .collect::<Vec<_>>(),
      );
    }
    assert_eq!(seen[0], seen[1]);
  }

  #[test]
  fn read_only_databases_refuse_before_embedding() {
    let dir = TestDir::new("embed-ro");
    let m = models(&dir);
    let db_dir = dir.path().join("db");
    {
      let db = Database::open(&db_dir, opts(&m)).unwrap();
      let c = db.create_collection("n", schema("tiny")).unwrap();
      c.upsert(&[Document::new(1u64).text("body", "cat")])
        .unwrap();
    }
    std::fs::remove_dir_all(&m).unwrap();
    let db = Database::open_read_only(&db_dir, opts(&m)).unwrap();
    let c = db.collection("n").unwrap();
    let err = c
      .upsert(&[Document::new(2u64).text("body", "x")])
      .unwrap_err();
    assert!(err.to_string().contains("read-only"), "{err}");
  }
}

/// The stored schema: format 2 with the embedding spelled out, format 1
/// (readable by older releases) without one.
#[test]
fn schema_json_with_and_without_embedding() {
  let s = Schema::vector(VectorField::flat(384, Metric::Cosine))
    .text_fields(["body"])
    .embedding(Embedding::known("bge-small-en-v1.5").unwrap());
  let j = s.to_json();
  assert_eq!(j["format"], 2);
  assert_eq!(j["embedding"]["model"], "bge-small-en-v1.5");
  assert_eq!(j["embedding"]["fields"], serde_json::json!(["body"]));
  assert_eq!(j["embedding"]["pooling"], "cls");
  let back = Schema::from_json(&j).unwrap();
  assert_eq!(back.to_json(), j);
  let plain = Schema::text(["body"]);
  assert_eq!(plain.to_json()["format"], 1);
  assert!(plain.to_json().get("embedding").is_none());
  // The short form names only the model.
  let short = Schema::from_json(&serde_json::json!({
    "vector": {"dim": 384, "metric": "cosine"},
    "text_fields": ["title", "body"],
    "embedding": {"model": "bge-small-en-v1.5", "fields": ["body"]},
  }))
  .unwrap();
  assert_eq!(short.embedding.as_ref().unwrap().fields, ["body"]);
  // Refused: wrong dimension, unknown model without pooling, unknown
  // field, a known model's name with other weights, no vector field.
  for bad in [
    serde_json::json!({"vector": {"dim": 8, "metric": "cosine"},
      "text_fields": ["b"], "embedding": {"model": "bge-small-en-v1.5"}}),
    serde_json::json!({"vector": {"dim": 8, "metric": "cosine"},
      "text_fields": ["b"], "embedding": {"model": "mine"}}),
    serde_json::json!({"vector": {"dim": 8, "metric": "cosine"},
      "text_fields": ["b"],
      "embedding": {"model": "mine", "pooling": "mean", "fields": ["c"]}}),
    serde_json::json!({"vector": {"dim": 384, "metric": "cosine"},
      "text_fields": ["b"], "embedding": {"model": "bge-small-en-v1.5",
      "sha256": {"model": "0".repeat(64), "tokenizer": "0".repeat(64),
                 "config": "0".repeat(64)}}}),
    serde_json::json!({"text_fields": ["b"],
      "embedding": {"model": "mine", "pooling": "mean"}}),
    serde_json::json!({"vector": {"dim": 8, "metric": "cosine"},
      "text_fields": ["b"],
      "embedding": {"model": "../x", "pooling": "mean"}}),
    serde_json::json!({"format": 1, "vector": {"dim": 8, "metric": "cosine"},
      "text_fields": ["b"],
      "embedding": {"model": "mine", "pooling": "mean"}}),
  ] {
    assert!(
      matches!(Schema::from_json(&bad), Err(Error::InvalidArgument(_))),
      "{bad}"
    );
  }
}

/// A collection without a model cannot search by meaning.
#[test]
fn collections_without_a_model_refuse_semantic_queries() {
  let dir = TestDir::new("embed-none");
  let db = Database::open(dir.path(), Options::default()).unwrap();
  let c = db
    .create_collection(
      "v",
      Schema::vector(VectorField::flat(4, Metric::L2)).text_fields(["b"]),
    )
    .unwrap();
  let err = c.search(&Query::semantic("x")).unwrap_err();
  assert!(err.to_string().contains("no embedding model"), "{err}");
}

#[cfg(not(feature = "embed"))]
#[test]
fn without_the_feature_collections_work_with_vectors() {
  let dir = TestDir::new("embed-off");
  let db = Database::open(dir.path(), Options::default()).unwrap();
  // A custom model's hash cannot be read: it must be given.
  let err = db.create_collection("x", schema("tiny")).unwrap_err();
  assert!(err.to_string().contains("sha256"), "{err}");
  let s = Schema::vector(VectorField::flat(32, Metric::Cosine))
    .text_fields(["title", "body"])
    .embedding(Embedding::custom("tiny", Pooling::Mean).sha256(
      muninn::ModelHashes::new(
        "ab".repeat(32),
        "cd".repeat(32),
        "ef".repeat(32),
      ),
    ));
  let c = db.create_collection("x", s).unwrap();
  c.upsert(&[Document::new(1u64)
    .vector(vec![1.0; 32])
    .text("body", "cat")])
    .unwrap();
  let err = c
    .upsert(&[Document::new(2u64).text("body", "dog")])
    .unwrap_err();
  assert!(err.to_string().contains("`embed` feature"), "{err}");
  assert!(c.search(&Query::semantic("cat")).is_err());
  assert_eq!(c.search(&Query::text("cat")).unwrap()[0].id, 1u64.into());
}
