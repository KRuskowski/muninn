//! Whole-database harnesses: a small database with every kind of file
//! (HNSW and flat segments with SQ8 and binary codes, text indexes v2,
//! stored records, id maps of both id kinds, payload filter indexes,
//! tombstones, manifests, a write-ahead log tail with upserts, deletes and
//! a combined write) is built once per
//! process; each run copies it, damages one file or appends records to a
//! log, opens the database and uses every collection that opened.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use muninn::store::wal::SEGMENT_SUFFIX;
use muninn::{
  AnalyzerConfig, Collection, Database, Document, Durability, FieldKind,
  FieldSpec, Filter, Fusion, Id, IdFilter, Metric, Options, Quantization,
  Query, Schema, VectorField,
};
use muninn_store::{Wal, WalOptions};
use serde_json::json;

use crate::files::WORDS;
use crate::util::{
  Bytes, copy_dir, files_under, fix_crc, interrupted, io, ok, scratch_dir,
};

/// Options every harness database is opened with: no background merges,
/// so a run is deterministic, and small segments get HNSW graphs.
pub fn options() -> Options {
  Options::default()
    .durability(Durability::NoSync)
    .auto_compact(false)
    .hnsw_min_docs(8)
}

fn words(seed: u64, n: usize) -> String {
  let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
  let mut out = Vec::with_capacity(n);
  for _ in 0..n {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    out.push(WORDS[(x % WORDS.len() as u64) as usize]);
  }
  out.join(" ")
}

fn vector(seed: u64, dim: usize) -> Vec<f32> {
  (0..dim)
    .map(|i| ((seed * 31 + i as u64 * 7) % 13) as f32 - 6.0)
    .collect()
}

fn payload(i: u64) -> serde_json::Value {
  let lang = ["en", "de", "fr"][(i % 3) as usize];
  let tags = &["a", "b", "c"][..(i % 4).min(3) as usize];
  json!({
    "lang": lang,
    "year": 2000 + (i % 25) as i64,
    "price": i as f64 * 0.75,
    "ok": i % 2 == 0,
    "meta": { "tags": tags },
  })
}

/// A document fitting `schema`, numbered `i`.
pub fn doc(schema: &Schema, id: Id, i: u64) -> Document {
  let mut d = Document::new(id).payload(payload(i));
  if let Some(v) = &schema.vector {
    d = d.vector(vector(i, v.dim));
  }
  for (k, f) in schema.text_fields.iter().enumerate() {
    if (i + k as u64) % 5 != 0 {
      d = d.text(f.clone(), words(i * 3 + k as u64, 3 + (i % 6) as usize));
    }
  }
  d
}

fn id_for(string_ids: bool, i: u64) -> Id {
  if string_ids {
    Id::from(format!("doc-{i}"))
  } else {
    Id::from(i)
  }
}

/// The collections of the template database: name, schema, string ids.
pub fn collections() -> Vec<(&'static str, Schema, bool)> {
  let hv = Schema::vector(
    VectorField::hnsw(8, Metric::Cosine).quantization(Quantization::Sq8),
  )
  .text_fields(["title", "body"])
  .filterable(FieldSpec::keyword("lang"))
  .filterable(FieldSpec::integer("year"))
  .filterable(FieldSpec::float("price"))
  .filterable(FieldSpec::boolean("ok"))
  .filterable(FieldSpec::keyword("meta.tags"));
  let fb = Schema::vector(
    VectorField::flat(5, Metric::Dot).quantization(Quantization::Binary),
  )
  .filterable(FieldSpec::integer("year"));
  let hb = Schema::vector(
    VectorField::hnsw(4, Metric::L2).quantization(Quantization::Binary),
  );
  let tx = Schema::text(["body"])
    .analyzer(AnalyzerConfig::english())
    .filterable(FieldSpec::keyword("lang"));
  vec![
    ("hv", hv, false),
    ("fb", fb, true),
    ("hb", hb, false),
    ("tx", tx, false),
  ]
}

/// Fills a collection: two segments (the first with deletes and
/// replacements recorded in tombstones), then a log tail.
fn fill(c: &Collection, string_ids: bool) {
  let s = c.schema().clone();
  let batch = |r: std::ops::Range<u64>, salt: u64| -> Vec<Document> {
    r.map(|i| doc(&s, id_for(string_ids, i), i + salt))
      .collect()
  };
  ok(|| c.upsert(&batch(0..24, 0)));
  ok(|| c.flush());
  ok(|| c.upsert(&batch(20..40, 100)));
  let del: Vec<Id> = [1, 5, 9].iter().map(|&i| id_for(string_ids, i)).collect();
  ok(|| c.delete(&del));
  ok(|| c.flush());
  ok(|| c.upsert(&batch(38..44, 200)));
  ok(|| c.delete(&[id_for(string_ids, 2)]));
  // A combined write (WAL record format 2, op 3): deletes a document of
  // the first segment and one of the log tail, writes one of them again
  // and a new one.
  let del: Vec<Id> = [6, 40].iter().map(|&i| id_for(string_ids, i)).collect();
  ok(|| c.write(&batch(40..42, 300), &del));
}

/// The template database, built once per process.
pub fn template() -> &'static Path {
  static T: OnceLock<PathBuf> = OnceLock::new();
  T.get_or_init(|| {
    let dir = scratch_dir("template");
    let db = ok(|| Database::open(&dir, options()));
    for (name, schema, string_ids) in collections() {
      let c = ok(|| db.create_collection(name, schema.clone()));
      fill(&c, string_ids);
    }
    drop(db);
    let _ = std::fs::remove_file(dir.join(muninn_store::LOCK_FILE));
    dir
  })
}

fn queries(s: &Schema) -> Vec<Query> {
  let mut filters = vec![None];
  for f in &s.filterable {
    let n = f.name.as_str();
    filters.push(Some(match f.kind {
      FieldKind::Keyword => Filter::is_in(n, ["en", "a"]),
      FieldKind::Integer => Filter::range(n, 2003..2015),
      FieldKind::Float => Filter::lt(n, 12.5),
      _ => !Filter::eq(n, true),
    }));
  }
  let mut out = Vec::new();
  let v = s.vector.as_ref().map(|v| vector(7, v.dim));
  for f in filters {
    for k in [1, 10, 1000] {
      let mut qs = Vec::new();
      if let Some(v) = &v {
        qs.push(Query::vector(v.clone()).ef(k).rerank(2));
      }
      if !s.text_fields.is_empty() {
        qs.push(Query::text("alpha delta kilo"));
        if let Some(v) = &v {
          qs.push(Query::hybrid(v.clone(), "bravo golf").fusion(
            Fusion::Weighted {
              vector: 0.3,
              text: 0.7,
            },
          ));
        }
      }
      for q in qs {
        let q = q.k(k).with_payload(true);
        out.push(match &f {
          Some(f) => q.filter(f.clone()),
          None => q,
        });
      }
    }
  }
  if let Some(v) = v {
    out.push(
      Query::vector(v)
        .id_filter(IdFilter::ids([3u64, 4, 30]).or(IdFilter::ids(["doc-7"]))),
    );
  }
  out
}

/// Uses a collection the way an application would. Errors are fine;
/// panics are not. With `strict` (the data was written by muninn, not
/// damaged), results must also hold no id twice; damaged files (two docs
/// claiming one id in an id map, say) may legitimately give such
/// results. Returns whether the final compaction succeeded.
pub fn exercise(c: &Collection, strict: bool) -> bool {
  let s = c.schema().clone();
  for q in queries(&s) {
    if let Ok(hits) = c.search(&q)
      && strict
    {
      let mut ids: Vec<&Id> = hits.iter().map(|h| &h.id).collect();
      ids.sort();
      let n = ids.len();
      ids.dedup();
      assert_eq!(ids.len(), n, "duplicate ids in results");
    }
  }
  for i in 0..48 {
    let _ = c.get(&Id::from(i));
    let _ = c.get(&Id::from(format!("doc-{i}")));
  }
  let _ = c.stats();
  let _ = c.upsert(&[doc(&s, Id::from(3u64), 999)]);
  let _ = c.upsert(&[doc(&s, Id::from("doc-3"), 998)]);
  let _ = c.delete(&[Id::from(4u64), Id::from("doc-4")]);
  let _ = c.write(
    &[doc(&s, Id::from(7u64), 997), doc(&s, Id::from("doc-7"), 996)],
    &[Id::from(7u64), Id::from("doc-8"), Id::from(8u64)],
  );
  if let Ok(scan) = c.scan(None) {
    for d in scan.take(64) {
      let _ = d;
    }
  }
  let _ = c.flush();
  let ok = c.compact().is_ok();
  for q in queries(&s).into_iter().take(6) {
    let _ = c.search(&q);
  }
  ok
}

/// Opens the database in `dir` and exercises collection `name` (every
/// collection is opened, but using one keeps a run short), then reopens
/// it and checks that the collection opens again if it compacted.
fn open_and_use(dir: &Path, name: &str, strict: bool) {
  let compacted = {
    let Ok(db) = Database::open(dir, options()) else {
      return;
    };
    let _ = db.open_failures();
    let _ = db.list_collections();
    db.collection(name)
      .map(|c| exercise(&c, strict))
      .unwrap_or(false)
  };
  // An interrupted system call (libFuzzer's alarm signal) may fail an
  // open; that is the environment, not the data, so it is not checked.
  let db = match Database::open(dir, options()) {
    Ok(db) => db,
    Err(e) if interrupted(&e) => return,
    Err(e) => panic!("database does not reopen: {e}"),
  };
  if compacted {
    match db.collection(name) {
      Ok(c) => {
        let _ = exercise(&c, strict);
      }
      Err(e) if interrupted(&e) => {}
      Err(e) => panic!("{name} compacted, then failed to open: {e}"),
    }
  }
}

/// The collection a file of the database belongs to, if any.
fn collection_of(dir: &Path, file: &Path) -> String {
  let rel = file.strip_prefix(dir.join("collections")).ok();
  rel
    .and_then(|r| r.components().next())
    .map(|c| c.as_os_str().to_string_lossy().into_owned())
    .unwrap_or_else(|| "hv".to_string())
}

fn work_dir() -> PathBuf {
  thread_local! {
    static DIR: PathBuf = scratch_dir("work");
  }
  let d = DIR.with(|d| d.join("db"));
  let _ = std::fs::remove_dir_all(&d);
  copy_dir(template(), &d);
  d
}

/// Damages one file of the template database and opens it.
///
/// Input: file selector, mode, then mode-specific bytes. Modes (low two
/// bits): 0 flips bytes (`offset u32, xor u8` pairs), 1 cuts the file
/// and then flips, 2 overwrites bytes at an offset, 3 replaces the whole
/// file. Unless the top bit of the mode is set, container checksums are
/// repaired afterwards so the damage reaches the parsers.
pub fn engine_files(data: &[u8]) {
  let dir = work_dir();
  let files = files_under(&dir);
  let mut b = Bytes(data);
  let file = &files[b.u8() as usize % files.len()];
  let mode = b.u8();
  let mut bytes = io(|| std::fs::read(file));
  match mode & 3 {
    0 | 1 => {
      if mode & 3 == 1 {
        let n = b.u32() as usize % (bytes.len() + 1);
        bytes.truncate(n);
      }
      for _ in 0..16 {
        if b.is_empty() || bytes.is_empty() {
          break;
        }
        let i = b.u32() as usize % bytes.len();
        bytes[i] ^= b.u8();
      }
    }
    2 => {
      let at = b.u32() as usize % (bytes.len() + 1);
      let patch = b.take(usize::MAX);
      let end = (at + patch.len()).min(bytes.len());
      bytes[at..end].copy_from_slice(&patch[..end - at]);
    }
    _ => bytes = b.take(usize::MAX).to_vec(),
  }
  if mode & 0x80 == 0 {
    fix_crc(&mut bytes);
  }
  io(|| std::fs::write(file, &bytes));
  open_and_use(&dir, &collection_of(&dir, file), false);
}

/// Appends records to one collection's write-ahead log and opens the
/// database, so recovery decodes and applies them.
///
/// Input: collection selector, then records as `len u16, bytes`.
pub fn engine_wal(data: &[u8]) {
  let dir = work_dir();
  let mut b = Bytes(data);
  let names = collections();
  let name = names[b.u8() as usize % names.len()].0;
  let wal_dir = dir.join("collections").join(name).join("wal");
  {
    // A log write cut by an interrupted system call poisons the log; the
    // run is skipped then (the environment, not the data).
    let skip = |e: muninn::Error| {
      assert!(interrupted(&e), "writing the log failed: {e}");
    };
    let w = match Wal::open(&wal_dir, WalOptions::default()) {
      Ok(w) => w,
      Err(e) => return skip(e),
    };
    while !b.is_empty() {
      let n = b.u16() as usize;
      if let Err(e) = w.append(b.take(n)) {
        return skip(e);
      }
    }
    if let Err(e) = w.close() {
      return skip(e);
    }
  }
  open_and_use(&dir, name, true);
}

/// Seeds for `engine_wal`: every record in the template logs, framed as
/// the harness reads them, one file per collection.
pub fn wal_seeds() -> Vec<Vec<u8>> {
  let mut out = Vec::new();
  for (k, (name, ..)) in collections().iter().enumerate() {
    let d = template().join("collections").join(name).join("wal");
    let mut seed = vec![k as u8];
    let w = Wal::open(&d, WalOptions::default()).unwrap();
    w.replay(0, |_, p| {
      seed.extend_from_slice(&(p.len() as u16).to_le_bytes());
      seed.extend_from_slice(p);
      Ok(())
    })
    .unwrap();
    w.close().unwrap();
    out.push(seed);
  }
  out
}

/// Seeds for `engine_files`: one flip in each file of the template.
pub fn file_seeds() -> Vec<Vec<u8>> {
  let n = files_under(template()).len();
  (0..n).map(|i| vec![i as u8, 0, 0, 0, 0, 0, 0]).collect()
}

/// Every file of the template whose name ends in `suffix`.
pub fn template_files(suffix: &str) -> Vec<PathBuf> {
  files_under(template())
    .into_iter()
    .filter(|p| p.to_string_lossy().ends_with(suffix))
    .collect()
}

/// The WAL segment files of the template.
pub fn template_wal_files() -> Vec<PathBuf> {
  template_files(SEGMENT_SUFFIX)
}
