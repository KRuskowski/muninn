//! Golden files: a small database holding every file format muninn
//! writes, the backwards-compatibility guard for 1.x.
//!
//! [`generate`] writes one golden directory:
//!
//! ```text
//! <dir>/db/                  a database (collections of every index kind,
//!                            flushed segments, tombstones, an unflushed
//!                            write-ahead-log tail), without its lock files
//! <dir>/docs/<coll>.jsonl    every id ever written and what `get` returns
//! <dir>/expected.json        schemas, statistics, queries and their hits
//! <dir>/files.json           every file: size, kind, format version and
//!                            what its own crate reads from it
//! ```
//!
//! Directories are committed under `tests/data/golden/<version>/` (run
//! `cargo run -p muninn-db --example golden -- tests/data/golden/<version>`
//! from the repository root) and never changed afterwards. The tests in
//! `tests/compat.rs` check that this build reads every one of them, file
//! by file and as a database. The file layouts are specified in
//! `docs/FORMAT.md`; `docs/COMPATIBILITY.md` says when to add a directory.
//!
//! The description formats here (queries, hits, documents, file facts)
//! are part of the committed data: extend them only in ways old
//! directories still parse.
#![allow(dead_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use muninn::core::Region;
use muninn::core::container::Container;
use muninn::filter::FrozenIndex;
use muninn::store::{
  FrozenIdMap, Manifest, PayloadStore, map_file, read_tombstones,
};
use muninn::text::{TextIndex, TextSearcher};
use muninn::vector::{FlatIndex, HnswIndex, VectorIndex};
use muninn::{
  AnalyzerConfig, Database, Document, Durability, Embedding, FieldSpec, Filter,
  Fusion, Id, IdFilter, IndexKind, Metric, ModelHashes, Options, Pooling,
  Quantization, Query, Result, Schema, SearchHit, VectorField,
};
use serde_json::{Value, json};

/// Where golden directories are committed.
pub const GOLDEN_DIR: &str =
  concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/data/golden");

/// Committed golden directories, oldest version first.
pub fn golden_dirs() -> Vec<PathBuf> {
  let mut v: Vec<(Vec<u64>, PathBuf)> = std::fs::read_dir(GOLDEN_DIR)
    .map(|rd| {
      rd.filter_map(|e| e.ok())
        .filter(|e| e.path().join("expected.json").is_file())
        .map(|e| {
          let name = e.file_name().to_string_lossy().into_owned();
          let key = name.split('.').map(|p| p.parse().unwrap_or(0)).collect();
          (key, e.path())
        })
        .collect()
    })
    .unwrap_or_default();
  v.sort();
  v.into_iter().map(|(_, p)| p).collect()
}

/// SplitMix64. Part of the generator, so never change it: old golden
/// directories do not depend on it, but reproducing one does.
struct Rng(u64);

impl Rng {
  fn new(seed: u64) -> Rng {
    Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
  }

  fn next(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
  }

  fn below(&mut self, n: u64) -> u64 {
    self.next() % n
  }
}

const WORDS: [&str; 48] = [
  "raven",
  "thought",
  "memory",
  "north",
  "rune",
  "river",
  "stone",
  "winter",
  "forest",
  "storm",
  "ship",
  "harbor",
  "silver",
  "iron",
  "wolf",
  "eagle",
  "mountain",
  "valley",
  "fire",
  "ice",
  "song",
  "saga",
  "king",
  "queen",
  "sword",
  "shield",
  "bridge",
  "tower",
  "night",
  "dawn",
  "star",
  "moon",
  "running",
  "flying",
  "searched",
  "quickly",
  "the",
  "and",
  "of",
  "café",
  "naïve",
  "über",
  "東京",
  "данные",
  "vector",
  "index",
  "fast",
  "durable",
];

/// Components are multiples of 1/32 in [-1, 1], so that dot products and
/// squared distances of raw vectors are exact in `f32` whatever the
/// summation order: every CPU computes the same scores and ties.
fn vector(rng: &mut Rng, dim: usize) -> Vec<f32> {
  (0..dim)
    .map(|_| (rng.below(65) as f32 - 32.0) / 32.0)
    .collect()
}

/// Heavy-tailed components, `±10^(k/2)` for `k` in -12..=12: one-byte
/// (SQ8) codes cannot resolve them, so such an index stores no codes
/// (the `qcoarse` layout).
fn heavy_vector(rng: &mut Rng, dim: usize) -> Vec<f32> {
  (0..dim)
    .map(|_| {
      let m = 10f32.powf((rng.below(25) as f32 - 12.0) / 2.0);
      if rng.below(2) == 0 { m } else { -m }
    })
    .collect()
}

fn words(rng: &mut Rng, n: usize) -> String {
  (0..n)
    .map(|_| WORDS[rng.below(WORDS.len() as u64) as usize])
    .collect::<Vec<_>>()
    .join(" ")
}

/// How a collection's documents look.
#[derive(Clone, Copy)]
enum Shape {
  /// String ids, vector, title and body, a payload with every filterable
  /// type.
  Articles,
  /// Numeric ids, vector only, payload `{"n": i}`.
  Vectors,
  /// Numeric ids, vector and body, no payload.
  VectorText,
  /// Numeric ids, title and body, payload `{"n": i, "even": bool}`.
  Notes,
}

/// One step of building a collection; numbers index documents.
enum Step {
  Upsert(std::ops::Range<u64>),
  /// Writes these documents again with different contents.
  Replace(std::ops::Range<u64>),
  Delete(Vec<u64>),
  /// Deletes some documents and writes others again, in one combined
  /// write (a WAL record of format 2).
  Write(std::ops::Range<u64>, Vec<u64>),
  Flush,
}

/// How a collection's vectors are drawn.
#[derive(Clone, Copy, PartialEq)]
enum Vectors {
  /// [`vector`].
  Grid,
  /// [`vector`], but documents 17 and 90 hold components of ±1e4, far
  /// outside the others: their SQ8 codes are marked (`qexact`).
  Outliers,
  /// [`heavy_vector`].
  Heavy,
}

struct Spec {
  name: &'static str,
  schema: Schema,
  shape: Shape,
  dim: usize,
  vectors: Vectors,
  steps: Vec<Step>,
}

fn specs() -> Vec<Spec> {
  use Step::*;
  let hnsw8 =
    |dim, metric| VectorField::hnsw(dim, metric).index(IndexKind::hnsw(8, 64));
  vec![
    Spec {
      name: "articles",
      schema: Schema::vector(
        hnsw8(16, Metric::Cosine).quantization(Quantization::Sq8),
      )
      .text_fields(["title", "body"])
      .analyzer(AnalyzerConfig::english())
      .filterable(FieldSpec::keyword("lang"))
      .filterable(FieldSpec::integer("year"))
      .filterable(FieldSpec::float("price"))
      .filterable(FieldSpec::boolean("meta.ok"))
      .filterable(FieldSpec::keyword("tags")),
      shape: Shape::Articles,
      dim: 16,
      vectors: Vectors::Grid,
      steps: vec![
        Upsert(0..100),
        Upsert(100..200),
        Flush,
        Upsert(200..350),
        Delete((0..200).step_by(10).collect()),
        Replace(5..15),
        Flush,
        Upsert(350..400),
        Delete(vec![201, 203, 360]),
        Replace(250..255),
        // Deletes a document of each segment and one of the log tail,
        // which the same write adds again.
        Write(398..403, vec![21, 260, 399]),
      ],
    },
    Spec {
      name: "vectors_l2",
      schema: Schema::vector(hnsw8(16, Metric::L2))
        .filterable(FieldSpec::integer("n")),
      shape: Shape::Vectors,
      dim: 16,
      vectors: Vectors::Grid,
      steps: vec![
        Upsert(0..150),
        Flush,
        Upsert(150..190),
        Flush,
        Upsert(190..230),
        Delete(vec![3, 151, 200]),
        Write(225..232, vec![5, 152, 226]),
      ],
    },
    Spec {
      name: "binary_dot",
      schema: Schema::vector(
        hnsw8(16, Metric::Dot).quantization(Quantization::Binary),
      ),
      shape: Shape::Vectors,
      dim: 16,
      vectors: Vectors::Grid,
      steps: vec![Upsert(0..160), Flush],
    },
    Spec {
      name: "flat_plain",
      schema: Schema::vector(VectorField::flat(8, Metric::L2))
        .text_fields(["body"]),
      shape: Shape::VectorText,
      dim: 8,
      vectors: Vectors::Grid,
      steps: vec![Upsert(0..120), Flush, Upsert(120..140), Delete(vec![7])],
    },
    Spec {
      name: "flat_sq8",
      schema: Schema::vector(
        VectorField::flat(16, Metric::L2).quantization(Quantization::Sq8),
      ),
      shape: Shape::Vectors,
      dim: 16,
      vectors: Vectors::Outliers,
      steps: vec![Upsert(0..120), Flush],
    },
    Spec {
      name: "flat_binary",
      schema: Schema::vector(
        VectorField::flat(16, Metric::Cosine)
          .quantization(Quantization::Binary),
      ),
      shape: Shape::Vectors,
      dim: 16,
      vectors: Vectors::Grid,
      steps: vec![Upsert(0..120), Flush],
    },
    Spec {
      name: "sq8_coarse",
      schema: Schema::vector(
        hnsw8(8, Metric::L2).quantization(Quantization::Sq8),
      ),
      shape: Shape::Vectors,
      dim: 8,
      vectors: Vectors::Heavy,
      steps: vec![Upsert(0..100), Flush],
    },
    // A collection that embeds text with a model (schema format 2). Its
    // documents carry their vectors, so no model is needed to write it.
    Spec {
      name: "embedded",
      schema: Schema::vector(VectorField::flat(8, Metric::Cosine))
        .text_fields(["body"])
        .embedding(
          Embedding::custom("golden-model", Pooling::Mean)
            .sha256(ModelHashes::new(
              "5ca1ab1e".repeat(8),
              "70ce1e55".repeat(8),
              "c0ff1ce0".repeat(8),
            ))
            .fields(["body"])
            .max_tokens(256)
            .query_prefix("query: ")
            .document_prefix("passage: "),
        ),
      shape: Shape::VectorText,
      dim: 8,
      vectors: Vectors::Grid,
      steps: vec![Upsert(0..60), Flush, Upsert(60..75), Delete(vec![4])],
    },
    Spec {
      name: "notes",
      schema: Schema::text(["title", "body"])
        .filterable(FieldSpec::integer("n"))
        .filterable(FieldSpec::boolean("even")),
      shape: Shape::Notes,
      dim: 0,
      vectors: Vectors::Grid,
      steps: vec![
        Upsert(0..150),
        Flush,
        Delete(vec![0, 1, 2, 50]),
        Flush,
        Upsert(150..170),
        Write(160..165, vec![3, 151, 152, 160]),
      ],
    },
  ]
}

/// Articles have string ids; notes mix numeric ids with string ids (every
/// tenth), so their id maps hold both kinds; the rest are numeric.
fn id_of(shape: Shape, i: u64) -> Id {
  match shape {
    Shape::Articles => Id::from(format!("art-{i}")),
    Shape::Notes if i.is_multiple_of(10) => Id::from(format!("note-{i}")),
    _ => Id::from(i),
  }
}

/// Bodies start with "muninn" nine times in ten, so that segments hold a
/// term in more than 128 documents: text postings then have full blocks
/// (the "lanes" layout), skip records and impacts.
fn common_word(rng: &mut Rng, body: String) -> String {
  if rng.below(10) < 9 {
    format!("muninn {body}")
  } else {
    body
  }
}

/// Document `i`, in its `rev`-th version (0 for the first write).
fn doc(spec: &Spec, i: u64, rev: u64) -> Document {
  let mut rng = Rng::new((i << 8) ^ rev ^ (spec.name.len() as u64) << 40);
  let mut d = Document::new(id_of(spec.shape, i));
  if spec.dim > 0 {
    let v = match spec.vectors {
      Vectors::Heavy => heavy_vector(&mut rng, spec.dim),
      Vectors::Outliers if i == 17 || i == 90 => (0..spec.dim)
        .map(|j| if j % 3 == 0 { -1e4 } else { 1e4 })
        .collect(),
      _ => vector(&mut rng, spec.dim),
    };
    d = d.vector(v);
  }
  match spec.shape {
    Shape::Articles => {
      let langs = ["en", "de", "fr"];
      let mut tags: Vec<&str> = (0..rng.below(3))
        .map(|_| ["a", "b", "c"][rng.below(3) as usize])
        .collect();
      // In fewer than 1 in 32 documents: the payload index stores its
      // documents as a sorted list rather than a bitset.
      if i.is_multiple_of(50) {
        tags.push("rare");
      }
      let n = 2 + rng.below(3) as usize;
      let title = words(&mut rng, n);
      let n = 5 + rng.below(12) as usize;
      let body = words(&mut rng, n);
      let body = common_word(&mut rng, body);
      d = d.text("title", title).text("body", body).payload(json!({
        "lang": langs[(i % 3) as usize],
        "year": 2000 + (i % 25),
        "price": (i % 40) as f64 / 4.0,
        "meta": {"ok": i.is_multiple_of(2), "rev": rev},
        "tags": tags,
      }));
    }
    Shape::Vectors => d = d.payload(json!({"n": i})),
    Shape::VectorText => {
      let n = 3 + rng.below(8) as usize;
      d = d.text("body", words(&mut rng, n));
    }
    Shape::Notes => {
      let n = 1 + rng.below(3) as usize;
      let title = words(&mut rng, n);
      let n = 4 + rng.below(10) as usize;
      let body = words(&mut rng, n);
      let body = common_word(&mut rng, body);
      d = d
        .text("title", title)
        .text("body", body)
        .payload(json!({"n": i, "even": i.is_multiple_of(2)}));
    }
  }
  d
}

/// The queries recorded for `spec`. Strict ones use search settings that
/// make every index exact (large `ef` and `rerank`), so their hits must
/// come back identically; the others use the defaults and must find most
/// of the recorded hits.
fn queries(spec: &Spec) -> Vec<Value> {
  let mut rng = Rng::new(0x51_7e57 ^ spec.name.len() as u64);
  let mut out = Vec::new();
  let k = 10;
  if spec.dim > 0 {
    for qi in 0..3 {
      let v = vector(&mut rng, spec.dim);
      out.push(json!({
        "vector": v, "k": k, "ef": 1000, "rerank": 1000, "strict": true,
        "with_payload": qi == 0,
      }));
      out.push(json!({"vector": v, "k": k, "strict": false}));
    }
  }
  let has_text = !spec.schema.text_fields.is_empty();
  if has_text {
    for q in ["raven memory", "the running wolves", "cafe uber 東京"] {
      out.push(json!({"text": q, "k": k, "strict": true}));
    }
  }
  match spec.shape {
    Shape::Articles => {
      let v = vector(&mut rng, spec.dim);
      let f = Filter::eq("lang", "en") & Filter::range("year", 2010..)
        | Filter::eq("meta.ok", true) & !Filter::is_in("tags", ["a"]);
      out.push(json!({
        "vector": v, "k": k, "ef": 1000, "rerank": 1000, "strict": true,
        "filter": f.to_json().unwrap(),
      }));
      out.push(json!({
        "text": "storm ship", "k": k, "strict": true, "fields": ["title"],
        "filter": Filter::range("price", 1.5..=7.25).to_json().unwrap(),
      }));
      out.push(json!({
        "vector": v, "text": "saga of the north", "k": k, "ef": 1000,
        "rerank": 1000, "strict": true, "with_payload": true,
      }));
      out.push(json!({
        "vector": v, "text": "silver searched", "k": k, "ef": 1000,
        "rerank": 1000, "strict": true,
        "fusion": {"weighted": {"vector": 0.7, "text": 0.3}},
        "ids": (0..400).step_by(3).map(|i| format!("art-{i}"))
          .collect::<Vec<_>>(),
      }));
    }
    Shape::Notes => {
      out.push(json!({
        "text": "stone bridge tower", "k": k, "strict": true,
        "filter": Filter::eq("even", true).to_json().unwrap(),
      }));
    }
    Shape::Vectors if spec.schema.filterable.len() == 1 => {
      let v = vector(&mut rng, spec.dim);
      out.push(json!({
        "vector": v, "k": k, "ef": 1000, "strict": true,
        "filter": Filter::range("n", 20..120).to_json().unwrap(),
      }));
    }
    _ => {}
  }
  out
}

/// Options the generator writes with. Explicit flushes decide the
/// segments; nothing is merged.
fn write_options() -> Options {
  Options::default()
    .durability(Durability::SyncEachWrite)
    .memtable_max_docs(1_000_000)
    .hnsw_min_docs(64)
    .auto_compact(false)
}

/// Options the tests open golden databases with.
pub fn read_options() -> Options {
  Options::default()
    .durability(Durability::NoSync)
    .memtable_max_docs(1_000_000)
    .auto_compact(false)
}

pub fn id_to_json(id: &Id) -> Value {
  match id {
    Id::U64(n) => json!(n),
    Id::Str(s) => json!(s),
  }
}

pub fn id_from_json(v: &Value) -> Id {
  match v {
    Value::String(s) => Id::from(s.as_str()),
    v => Id::from(v.as_u64().expect("id is a string or a u64")),
  }
}

fn floats(v: &Value) -> Vec<f32> {
  v.as_array()
    .expect("array of numbers")
    .iter()
    .map(|x| x.as_f64().unwrap() as f32)
    .collect()
}

/// Builds the query a description in `expected.json` stands for.
pub fn query_from_json(q: &Value) -> Query {
  let vector = q.get("vector").filter(|v| !v.is_null()).map(floats);
  let text = q.get("text").and_then(Value::as_str);
  let mut query = match (vector, text) {
    (Some(v), Some(t)) => Query::hybrid(v, t),
    (Some(v), None) => Query::vector(v),
    (None, Some(t)) => Query::text(t),
    (None, None) => panic!("query without vector or text: {q}"),
  };
  query = query.k(q["k"].as_u64().unwrap() as usize);
  if let Some(n) = q.get("ef").and_then(Value::as_u64) {
    query = query.ef(n as usize);
  }
  if let Some(n) = q.get("rerank").and_then(Value::as_u64) {
    query = query.rerank(n as usize);
  }
  if let Some(n) = q.get("candidates").and_then(Value::as_u64) {
    query = query.candidates(n as usize);
  }
  if let Some(f) = q.get("fields").and_then(Value::as_array) {
    query = query.fields(f.iter().map(|x| x.as_str().unwrap().to_string()));
  }
  if let Some(f) = q.get("filter") {
    query = query.filter(Filter::from_json(f).unwrap());
  }
  if let Some(ids) = q.get("ids").and_then(Value::as_array) {
    query = query.id_filter(IdFilter::ids(ids.iter().map(id_from_json)));
  }
  if let Some(f) = q.get("fusion") {
    if let Some(k) = f.get("rrf").and_then(Value::as_u64) {
      query = query.fusion(Fusion::Rrf { k: k as u32 });
    } else if let Some(w) = f.get("weighted") {
      query = query.fusion(Fusion::Weighted {
        vector: w["vector"].as_f64().unwrap() as f32,
        text: w["text"].as_f64().unwrap() as f32,
      });
    } else {
      panic!("unknown fusion {f}");
    }
  }
  query.with_payload(q.get("with_payload") == Some(&Value::Bool(true)))
}

pub fn hit_to_json(h: &SearchHit) -> Value {
  let mut o = json!({
    "id": id_to_json(&h.id),
    "score": h.score,
    "vector_score": h.vector_score,
    "text_score": h.text_score,
  });
  if let Some(p) = &h.payload {
    o["payload"] = p.clone();
  }
  o
}

/// A document as `docs/<collection>.jsonl` records it. The vector is the
/// hex of its `f32` values' little-endian bytes (`"vector_f32le"`): exact
/// and about half as long as decimal numbers.
pub fn doc_to_json(d: &Option<Document>) -> Value {
  match d {
    None => Value::Null,
    Some(d) => json!({
      "vector_f32le": d.vector.as_ref().map(|v| {
        v.iter()
          .flat_map(|x| x.to_le_bytes())
          .map(|b| format!("{b:02x}"))
          .collect::<String>()
      }),
      "text": d.text,
      "payload": d.payload,
    }),
  }
}

/// The vector of a recorded document, if it has one.
pub fn doc_vector(doc: &Value) -> Option<Vec<f32>> {
  let hex = doc["vector_f32le"].as_str()?;
  let bytes: Vec<u8> = (0..hex.len())
    .step_by(2)
    .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
    .collect();
  Some(
    bytes
      .chunks_exact(4)
      .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
      .collect(),
  )
}

/// What a file is, as recorded in `files.json`: its kind, format version
/// and facts read through the crate that owns the format. Fails if the
/// file is damaged (its checksum included).
pub fn describe(path: &Path) -> Result<Value> {
  let name = path.file_name().unwrap().to_string_lossy().into_owned();
  let in_wal = path
    .parent()
    .and_then(Path::file_name)
    .is_some_and(|n| n == "wal");
  if in_wal && name.ends_with(".wal") {
    return Ok(describe_wal(&std::fs::read(path)?));
  }
  let region = map_file(path)?;
  let c = Container::open(region.clone())?;
  c.verify_checksum()?;
  let kind = tag_name(&c.kind());
  let sections: Vec<String> = c.tags().map(|t| tag_name(&t)).collect();
  let mut facts = match kind.as_str() {
    "manifest" => {
      let m = Manifest::decode(region)?;
      let roles: BTreeSet<&String> =
        m.segments.iter().flat_map(|s| s.files.keys()).collect();
      json!({
        "generation": m.generation,
        "roles": roles,
        "segments": m.segments.len(),
        "wal_checkpoint_lsn": m.wal_checkpoint_lsn,
        "schema_format": m.schema["format"],
      })
    }
    "hnsw" => {
      let h = HnswIndex::open(region)?;
      json!({
        "len": h.len(), "dim": h.dim(), "metric": h.metric().to_u8(),
        "quantization": h.params().quantization.to_u8(),
      })
    }
    "flat" => {
      let f = FlatIndex::open(region)?;
      json!({
        "len": f.len(), "dim": f.dim(), "metric": f.metric().to_u8(),
        "quantization": f.quantization().to_u8(),
      })
    }
    "text" => {
      let t = TextIndex::open(region)?;
      // meta: num_docs u32, 0 u32, doc_count, total_doc_len, num_terms,
      // num_skips (docs/FORMAT.md, section 9). Skip records exist for
      // terms with more than one block of 128 documents, whose full
      // blocks use the "lanes" layout in version 2.
      let meta = c.section(muninn::core::container::tag("meta"))?;
      json!({
        "num_docs": t.num_docs(), "doc_count": t.doc_count(),
        "num_terms": t.num_terms(), "total_doc_len": t.total_doc_len(),
        "num_skips": meta.read::<u64>(32)?,
      })
    }
    "pindex" => {
      let p = FrozenIndex::open(region)?;
      let (lists, bitsets) = pindex_postings(&c)?;
      json!({
        "doc_count": p.doc_count(), "fields": p.schema().len(),
        "list_postings": lists, "bitset_postings": bitsets,
      })
    }
    "idmap" => {
      let m = FrozenIdMap::open(region)?;
      json!({"len": m.len(), "live_len": m.live_len()})
    }
    "payload" => {
      let p = PayloadStore::open(region)?;
      let mut formats = BTreeSet::new();
      for i in 0..p.len() {
        if let Some(&b) = p.get(i as u32)?.first() {
          formats.insert(b);
        }
      }
      json!({"len": p.len(), "record_formats": formats})
    }
    "tomb" => {
      let t = read_tombstones(path)?;
      json!({
        "segment_id": t.segment_id, "version": t.version,
        "deleted": t.deleted.count(),
      })
    }
    _ => json!({}),
  };
  if matches!(kind.as_str(), "hnsw" | "flat") && facts["quantization"] == 1 {
    facts["sq8"] = sq8_layout(&c)?;
  }
  Ok(json!({
    "kind": kind,
    "version": c.version(),
    "sections": sections,
    "facts": facts,
  }))
}

fn tag_name(t: &[u8; 8]) -> String {
  String::from_utf8_lossy(t)
    .trim_end_matches('\0')
    .to_string()
}

/// The SQ8 layout of a vector index (docs/FORMAT.md, "Quantisation
/// sections"): squared code norms stored (L2), vectors marked for exact
/// scoring, and whether the codes were given up as too coarse.
fn sq8_layout(c: &Container) -> Result<Value> {
  use muninn::core::container::tag;
  let qsq = c.section(tag("qsq"))?.len() / 4;
  let exact: u32 = match c.try_section(tag("qexact")) {
    Some(r) => r.cast::<u64>()?.iter().map(|w| w.count_ones()).sum(),
    None => 0,
  };
  let coarse = match c.try_section(tag("qcoarse")) {
    Some(r) => r.read::<u64>(0)?,
    None => 0,
  };
  Ok(json!({"qsq": qsq, "qexact_bits": exact, "qcoarse": coarse}))
}

/// Posting descriptors of a payload index (docs/FORMAT.md, section 10)
/// holding documents, by form: sorted id lists and bitsets.
fn pindex_postings(c: &Container) -> Result<(u64, u64)> {
  use muninn::core::container::tag;
  let (mut lists, mut bitsets) = (0, 0);
  let mut count = |off: u64, n: u64| {
    if n > 0 {
      if off >> 63 == 1 {
        bitsets += 1;
      } else {
        lists += 1;
      }
    }
  };
  let fields = c.section(tag("fields"))?;
  for (i, f) in fields.cast::<u64>()?.chunks_exact(12).enumerate() {
    for d in [3, 5, 7] {
      count(f[d], f[d + 1]);
    }
    if let Some(r) = c.try_section(tag(&format!("D{i:04x}"))) {
      for d in r.cast::<u64>()?.chunks_exact(2) {
        count(d[0], d[1]);
      }
    }
  }
  Ok((lists, bitsets))
}

/// A WAL segment: header version, record count and the record format
/// bytes (the first payload byte of every record). See `docs/FORMAT.md`.
fn describe_wal(b: &[u8]) -> Value {
  let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
  let version = if b.len() >= 32 { u32_at(8) } else { 0 };
  let mut records = 0u64;
  let mut formats = BTreeSet::new();
  let mut at = 32;
  while at + 8 <= b.len() {
    let len = u32_at(at) as usize;
    let end = at + 8 + len;
    if len == 0 || end > b.len() {
      break;
    }
    formats.insert(b[at + 8]);
    records += 1;
    at = end;
  }
  json!({
    "kind": "wal",
    "version": version,
    "facts": {"records": records, "record_formats": formats},
  })
}

/// Every file under `dir` except the database lock, as paths relative to
/// `dir` with `/` separators, sorted.
pub fn list_files(dir: &Path) -> Vec<String> {
  fn walk(base: &Path, at: &Path, out: &mut Vec<String>) {
    for e in std::fs::read_dir(at).unwrap() {
      let e = e.unwrap();
      let p = e.path();
      if e.file_type().unwrap().is_dir() {
        walk(base, &p, out);
      } else if e.file_name() != "LOCK" && e.file_name() != "LOCK.turn" {
        let rel = p.strip_prefix(base).unwrap();
        let parts: Vec<String> = rel
          .components()
          .map(|c| c.as_os_str().to_string_lossy().into_owned())
          .collect();
        out.push(parts.join("/"));
      }
    }
  }
  let mut out = Vec::new();
  walk(dir, dir, &mut out);
  out.sort();
  out
}

/// `files.json` for the database in `db`.
pub fn inventory(db: &Path) -> Result<Value> {
  let mut files = Vec::new();
  for rel in list_files(db) {
    let p = db.join(&rel);
    let mut d = describe(&p)?;
    d["path"] = json!(rel);
    d["bytes"] = json!(std::fs::metadata(&p)?.len());
    files.push(d);
  }
  Ok(Value::Array(files))
}

/// Writes a golden directory to `out` (which must not exist).
pub fn generate(out: &Path) -> Result<()> {
  if out.exists() {
    return Err(muninn::Error::AlreadyExists(out.display().to_string()));
  }
  let db_dir = out.join("db");
  std::fs::create_dir_all(out.join("docs"))?;
  let specs = specs();
  {
    let db = Database::open(&db_dir, write_options())?;
    for spec in &specs {
      let c = db.create_collection(spec.name, spec.schema.clone())?;
      let mut rev = std::collections::HashMap::new();
      for step in &spec.steps {
        match step {
          Step::Upsert(r) | Step::Replace(r) => {
            let docs: Vec<Document> = r
              .clone()
              .map(|i| {
                let v = rev.entry(i).or_insert(0u64);
                if matches!(step, Step::Replace(_)) {
                  *v += 1;
                }
                doc(spec, i, *v)
              })
              .collect();
            c.upsert(&docs)?;
          }
          Step::Delete(ids) => {
            let ids: Vec<Id> =
              ids.iter().map(|&i| id_of(spec.shape, i)).collect();
            c.delete(&ids)?;
          }
          Step::Write(r, ids) => {
            let docs: Vec<Document> = r
              .clone()
              .map(|i| {
                let v = rev.entry(i).or_insert(0u64);
                *v += 1;
                doc(spec, i, *v)
              })
              .collect();
            let ids: Vec<Id> =
              ids.iter().map(|&i| id_of(spec.shape, i)).collect();
            c.write(&docs, &ids)?;
          }
          Step::Flush => c.flush()?,
        }
      }
    }
  }
  // Reopened, as a reader will see it: the log tail is replayed.
  let mut collections = serde_json::Map::new();
  {
    let db = Database::open(&db_dir, read_options())?;
    for spec in &specs {
      let c = db.collection(spec.name)?;
      let max = spec
        .steps
        .iter()
        .filter_map(|s| match s {
          Step::Upsert(r) => Some(r.end),
          _ => None,
        })
        .max()
        .unwrap_or(0);
      let mut lines = String::new();
      for i in 0..max {
        let id = id_of(spec.shape, i);
        let d = c.get(&id)?;
        let line = json!({"id": id_to_json(&id), "doc": doc_to_json(&d)});
        lines.push_str(&line.to_string());
        lines.push('\n');
      }
      std::fs::write(
        out.join("docs").join(format!("{}.jsonl", spec.name)),
        lines,
      )?;
      let mut qs = Vec::new();
      for q in queries(spec) {
        let hits = c.search(&query_from_json(&q))?;
        let hits: Vec<Value> = hits.iter().map(hit_to_json).collect();
        qs.push(json!({"query": q, "hits": hits}));
      }
      let st = c.stats()?;
      let segments: Vec<Value> = st
        .segments
        .iter()
        .map(|s| {
          json!({
            "docs": s.docs, "deleted": s.deleted,
            "vector_index": s.vector_index,
          })
        })
        .collect();
      collections.insert(
        spec.name.to_string(),
        json!({
          "schema": c.schema().to_json(),
          "stats": {
            "live_docs": st.live_docs,
            "deleted_docs": st.deleted_docs,
            "memtable_docs": st.memtable_docs,
            "segments": segments,
          },
          "queries": qs,
        }),
      );
    }
  }
  let _ = std::fs::remove_file(db_dir.join("LOCK"));
  let _ = std::fs::remove_file(db_dir.join("LOCK.turn"));
  let expected = json!({
    "written_by": format!("muninn-db {}", env!("CARGO_PKG_VERSION")),
    "collections": collections,
  });
  std::fs::write(
    out.join("expected.json"),
    serde_json::to_string_pretty(&expected).unwrap() + "\n",
  )?;
  std::fs::write(
    out.join("files.json"),
    serde_json::to_string_pretty(&inventory(&db_dir)?).unwrap() + "\n",
  )?;
  Ok(())
}

/// Reads a JSON file.
pub fn read_json(p: &Path) -> Value {
  let s = std::fs::read_to_string(p)
    .unwrap_or_else(|e| panic!("{}: {e}", p.display()));
  serde_json::from_str(&s).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Region of a whole file read into memory (for tests that patch bytes).
pub fn region_of(bytes: &[u8]) -> Region {
  Region::copy_from(bytes)
}
