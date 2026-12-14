//! Compatibility guards for 1.x (see `docs/COMPATIBILITY.md`).
//!
//! - Every committed golden directory (`tests/data/golden/<version>`,
//!   written by `tests/golden/mod.rs`) is read file by file through the
//!   crate that owns each format, and as a database: every document,
//!   statistic and recorded search result must come back.
//! - This version must not write a format that no golden directory
//!   covers, so a format change cannot ship without its guard.
//! - Files written by a newer muninn are refused, and left untouched.

mod common;
mod golden;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use common::{TestDir, copy_dir, files_with_prefix};
use golden::{
  describe, doc_to_json, doc_vector, generate, golden_dirs, hit_to_json,
  id_from_json, list_files, query_from_json, read_json, read_options,
};
use muninn::{Collection, Database, Document, Error, Options, Schema};
use serde_json::{Value, json};

fn rel(g: &Path) -> String {
  g.file_name().unwrap().to_string_lossy().into_owned()
}

#[test]
fn golden_directories_exist() {
  let dirs = golden_dirs();
  assert!(
    !dirs.is_empty(),
    "no golden directory in {}",
    golden::GOLDEN_DIR
  );
}

/// Every file is still there, unchanged in size, and its own crate opens
/// it (checksum included) and reads the same facts from it.
#[test]
fn golden_files_open_with_the_recorded_contents() {
  for g in golden_dirs() {
    let want = read_json(&g.join("files.json"));
    let want = want.as_array().unwrap();
    let db = g.join("db");
    let listed: Vec<String> = want
      .iter()
      .map(|f| f["path"].as_str().unwrap().to_string())
      .collect();
    assert_eq!(list_files(&db), listed, "{}: file list", rel(&g));
    for f in want {
      let path = f["path"].as_str().unwrap();
      let p = db.join(path);
      let mut got =
        describe(&p).unwrap_or_else(|e| panic!("{}: {path}: {e}", rel(&g)));
      got["path"] = f["path"].clone();
      got["bytes"] = json!(std::fs::metadata(&p).unwrap().len());
      assert_eq!(&got, f, "{}: {path}", rel(&g));
    }
  }
}

fn close(a: Option<f32>, b: Option<f32>) -> bool {
  match (a, b) {
    (None, None) => true,
    (Some(a), Some(b)) => (a - b).abs() <= 1e-4 * b.abs().max(1.0),
    _ => false,
  }
}

fn opt_f32(v: &Value) -> Option<f32> {
  v.as_f64().map(|x| x as f32)
}

/// Compares one search with its recorded hits. Strict queries must
/// return the same hits in the same order; the others (approximate
/// search at default settings) at least 80% of them.
fn check_query(c: &Collection, q: &Value, ctx: &str) {
  let query = &q["query"];
  let got = c.search(&query_from_json(query)).unwrap();
  let got: Vec<Value> = got.iter().map(hit_to_json).collect();
  let want = q["hits"].as_array().unwrap();
  let same = |g: &Value, w: &Value| {
    g["id"] == w["id"]
      && ["score", "vector_score", "text_score"]
        .iter()
        .all(|k| close(opt_f32(&g[k]), opt_f32(&w[k])))
      && g.get("payload") == w.get("payload")
  };
  if query["strict"] == json!(true) {
    let ok =
      got.len() == want.len() && got.iter().zip(want).all(|(g, w)| same(g, w));
    assert!(ok, "{ctx}: query {query}\n got {got:?}\nwant {want:?}");
  } else {
    let found = want
      .iter()
      .filter(|w| got.iter().any(|g| same(g, w)))
      .count();
    assert!(
      found * 10 >= want.len() * 8,
      "{ctx}: query {query}: {found} of {} recorded hits\n got {got:?}\nwant \
       {want:?}",
      want.len()
    );
  }
}

/// The documents of `docs/<name>.jsonl`: id and what `get` returned.
fn recorded_docs(g: &Path, name: &str) -> Vec<(Value, Value)> {
  let p = g.join("docs").join(format!("{name}.jsonl"));
  std::fs::read_to_string(&p)
    .unwrap()
    .lines()
    .map(|l| {
      let v: Value = serde_json::from_str(l).unwrap();
      (v["id"].clone(), v["doc"].clone())
    })
    .collect()
}

/// How exactly stored vectors must come back.
#[derive(Clone, Copy)]
enum Vectors {
  /// Bit for bit: the files are read as they are.
  Exact,
  /// Within a few units in the last place: a merge normalises cosine
  /// vectors again, which may move their last bits.
  Merged,
}

/// `got` (as [`doc_to_json`] gives it) equals the recorded `want`;
/// vectors compare as `f32`.
fn same_doc(got: &Value, want: &Value, vectors: Vectors) -> bool {
  if got.is_null() || want.is_null() {
    return got.is_null() && want.is_null();
  }
  let same_vectors = match (doc_vector(got), doc_vector(want)) {
    (None, None) => true,
    (Some(g), Some(w)) => {
      g.len() == w.len()
        && g.iter().zip(&w).all(|(a, b)| match vectors {
          Vectors::Exact => a.to_bits() == b.to_bits(),
          Vectors::Merged => (a - b).abs() <= 1e-6 * b.abs().max(1e-3),
        })
    }
    _ => false,
  };
  same_vectors
    && got["text"] == want["text"]
    && got["payload"] == want["payload"]
}

fn check_docs(
  c: &Collection,
  docs: &[(Value, Value)],
  vectors: Vectors,
  ctx: &str,
) {
  for (id, want) in docs {
    let got = doc_to_json(&c.get(&id_from_json(id)).unwrap());
    assert!(
      same_doc(&got, want, vectors),
      "{ctx}: {id}\n got {got}\nwant {want}"
    );
  }
}

fn check_stats(c: &Collection, want: &Value, ctx: &str) {
  let st = c.stats().unwrap();
  let segments: Vec<Value> = st
    .segments
    .iter()
    .map(|s| {
      json!({
        "docs": s.docs, "deleted": s.deleted, "vector_index": s.vector_index,
      })
    })
    .collect();
  let got = json!({
    "live_docs": st.live_docs,
    "deleted_docs": st.deleted_docs,
    "memtable_docs": st.memtable_docs,
    "segments": segments,
  });
  assert_eq!(&got, want, "{ctx}: stats");
}

/// Opens a copy of golden directory `g`'s database.
fn open_copy(g: &Path, dir: &TestDir, opts: Options) -> Database {
  copy_dir(&g.join("db"), dir.path());
  let db = Database::open(dir.path(), opts).unwrap();
  assert_eq!(
    db.open_failures(),
    Vec::<(String, String)>::new(),
    "{}: collections failed to open",
    rel(g)
  );
  db
}

/// The database opens, and every schema, statistic, document and
/// recorded search result comes back.
#[test]
fn golden_databases_read_back_unchanged() {
  for g in golden_dirs() {
    let expected = read_json(&g.join("expected.json"));
    let colls = expected["collections"].as_object().unwrap();
    let dir = TestDir::new("golden-read");
    let db = open_copy(&g, &dir, read_options());
    let names: BTreeSet<String> = colls.keys().cloned().collect();
    let listed: BTreeSet<String> =
      db.list_collections().unwrap().into_iter().collect();
    assert_eq!(listed, names, "{}: collections", rel(&g));
    for (name, want) in colls {
      let ctx = format!("{}/{name}", rel(&g));
      let c = db.collection(name).unwrap();
      assert_eq!(
        c.schema(),
        &Schema::from_json(&want["schema"]).unwrap(),
        "{ctx}: schema"
      );
      check_stats(&c, &want["stats"], &ctx);
      check_docs(&c, &recorded_docs(&g, name), Vectors::Exact, &ctx);
      for q in want["queries"].as_array().unwrap() {
        check_query(&c, q, &ctx);
      }
    }
  }
}

/// Old files are not read-only: a golden database takes new writes and
/// deletes, compacts (rewriting every part in the current formats) and
/// reopens with every document intact. Vector results do not change;
/// text scores may, as compaction drops deleted documents from the
/// statistics.
#[test]
fn golden_databases_take_writes_compact_and_reopen() {
  for g in golden_dirs() {
    let expected = read_json(&g.join("expected.json"));
    let colls = expected["collections"].as_object().unwrap();
    let dir = TestDir::new("golden-write");
    let mut want_docs: BTreeMap<String, Vec<(Value, Value)>> = BTreeMap::new();
    let mut deleted: BTreeMap<String, Value> = BTreeMap::new();
    {
      let db = open_copy(&g, &dir, read_options());
      for name in colls.keys() {
        let ctx = format!("{}/{name}", rel(&g));
        let c = db.collection(name).unwrap();
        let mut docs = recorded_docs(&g, name);
        // A copy of the first live document under a new id, and the
        // deletion of the last live one.
        let (_, first) = docs.iter().find(|d| !d.1.is_null()).unwrap().clone();
        let mut d = Document::new("compat-new");
        if let Some(v) = doc_vector(&first) {
          d = d.vector(v);
        }
        for (f, t) in first["text"].as_object().unwrap() {
          d = d.text(f, t.as_str().unwrap());
        }
        d = d.payload(first["payload"].clone());
        c.upsert(&[d]).unwrap();
        let last = docs.iter().rposition(|d| !d.1.is_null()).unwrap();
        c.delete(&[id_from_json(&docs[last].0)]).unwrap();
        docs[last].1 = Value::Null;
        deleted.insert(name.clone(), docs[last].0.clone());
        docs.push((json!("compat-new"), first.clone()));
        c.compact().unwrap();
        let st = c.stats().unwrap();
        assert!(st.segments.len() <= 1, "{ctx}: {st:?}");
        assert_eq!(st.deleted_docs, 0, "{ctx}");
        assert_eq!(
          st.live_docs,
          colls[name]["stats"]["live_docs"].as_u64().unwrap(),
          "{ctx}: one added, one deleted"
        );
        check_docs(&c, &docs, Vectors::Merged, &ctx);
        want_docs.insert(name.clone(), docs);
      }
    }
    let db = Database::open(dir.path(), read_options()).unwrap();
    for (name, want) in colls {
      let ctx = format!("{}/{name} after compaction", rel(&g));
      let c = db.collection(name).unwrap();
      check_docs(&c, &want_docs[name], Vectors::Merged, &ctx);
      for q in want["queries"].as_array().unwrap() {
        let query = &q["query"];
        let vector_only = query.get("text").is_none()
          && query.get("vector").is_some()
          && query["strict"] == json!(true);
        if !vector_only {
          continue;
        }
        // Hits on the deleted document drop out; the new copy shares its
        // vector with a live document and may join the tail.
        let got = c.search(&query_from_json(query)).unwrap();
        let got: Vec<Value> =
          got.iter().map(|h| golden::id_to_json(&h.id)).collect();
        let kept: Vec<Value> = q["hits"]
          .as_array()
          .unwrap()
          .iter()
          .map(|h| h["id"].clone())
          .filter(|id| *id != deleted[name])
          .collect();
        let got_kept: Vec<Value> = got
          .iter()
          .filter(|id| *id != &json!("compat-new"))
          .take(kept.len())
          .cloned()
          .collect();
        // The copy can take one of the k places.
        assert!(got_kept.len() + 1 >= kept.len(), "{ctx}: {got:?}");
        assert_eq!(got_kept, kept[..got_kept.len()], "{ctx}: query {query}");
      }
    }
  }
}

/// The formats a `files.json` covers: `<kind>@<version>` per file with
/// its section tags (a section added without a version bump changes
/// them), the segment file roles inside manifests, the record formats
/// inside log and payload files and the schema format.
fn formats(files: &Value) -> BTreeSet<String> {
  let mut out = BTreeSet::new();
  for f in files.as_array().unwrap() {
    let kind = f["kind"].as_str().unwrap();
    out.insert(format!("{kind}@{}", f["version"]));
    if let Some(s) = f.get("sections") {
      out.insert(format!("{kind}@{} sections {s}", f["version"]));
    }
    if let Some(r) = f["facts"].get("roles") {
      out.insert(format!("{kind}@{} roles {r}", f["version"]));
    }
    for r in f["facts"]["record_formats"]
      .as_array()
      .into_iter()
      .flatten()
    {
      out.insert(format!("{kind}-record@{r}"));
    }
    if let Some(s) = f["facts"].get("schema_format") {
      out.insert(format!("schema@{s}"));
    }
  }
  out
}

/// A format change must come with a new golden directory: the formats
/// this version writes must be exactly those of the newest one.
#[test]
fn this_version_writes_the_formats_of_the_newest_golden_directory() {
  let dir = TestDir::new("golden-fresh");
  let out = dir.path().join("fresh");
  generate(&out).unwrap();
  let fresh = formats(&read_json(&out.join("files.json")));
  let newest = golden_dirs().pop().expect("a golden directory");
  let committed = formats(&read_json(&newest.join("files.json")));
  assert_eq!(
    fresh,
    committed,
    "this version writes other formats than golden directory {}: if a \
     format changed, run `cargo run -p muninn-db --example golden -- \
     tests/data/golden/<next version>` from the repository root and commit \
     the result (see docs/COMPATIBILITY.md)",
    rel(&newest)
  );
}

/// Every layout the formats allow is present in the newest golden
/// directory, so its guard covers them: text postings with full blocks
/// ("lanes"), skip records and impacts; payload postings both as sorted
/// lists and as bitsets; id maps with numeric, string and mixed ids;
/// flat and HNSW indexes without compression, with SQ8 and with binary
/// codes; SQ8 with stored code norms (L2), with marked vectors and given
/// up as coarse; tombstones; a log with records; every segment role.
#[test]
fn the_newest_golden_directory_covers_every_layout() {
  let g = golden_dirs().pop().unwrap();
  let files = read_json(&g.join("files.json"));
  let files = files.as_array().unwrap();
  let of = |kind: &str| -> Vec<&Value> {
    files.iter().filter(|f| f["kind"] == kind).collect()
  };
  let has = |kind: &str, what: &str, p: &dyn Fn(&Value) -> bool| {
    assert!(
      of(kind).iter().any(|f| p(f)),
      "{}: no {kind} file {what}",
      rel(&g)
    );
  };
  let sections = |f: &Value| -> Vec<String> {
    f["sections"]
      .as_array()
      .unwrap()
      .iter()
      .map(|s| s.as_str().unwrap().to_string())
      .collect()
  };
  let n = |f: &Value, k: &str| f["facts"][k].as_u64().unwrap_or(0);
  has("text", "with skip records (full blocks)", &|f| {
    n(f, "num_skips") > 0
  });
  has("pindex", "with list postings", &|f| {
    n(f, "list_postings") > 0
  });
  has("pindex", "with bitset postings", &|f| {
    n(f, "bitset_postings") > 0
  });
  has("idmap", "with mixed ids", &|f| {
    sections(f).contains(&"is_str".to_string())
  });
  has("idmap", "with numeric ids only", &|f| {
    let s = sections(f);
    s.contains(&"fwd_u64".to_string()) && !s.contains(&"str_off".to_string())
  });
  has("idmap", "with string ids only", &|f| {
    let s = sections(f);
    s.contains(&"str_off".to_string()) && !s.contains(&"fwd_u64".to_string())
  });
  for kind in ["hnsw", "flat"] {
    for q in 0..3 {
      has(kind, &format!("with quantization {q}"), &|f| {
        n(f, "quantization") == q
      });
    }
  }
  for k in ["qsq", "qexact_bits", "qcoarse"] {
    assert!(
      of("hnsw")
        .iter()
        .chain(of("flat").iter())
        .any(|f| f["facts"]["sq8"][k].as_u64() > Some(0)),
      "{}: no SQ8 index with {k}",
      rel(&g)
    );
  }
  has("tomb", "with deletes", &|f| n(f, "deleted") > 0);
  has(
    "manifest",
    "with an embedding model (schema format 2)",
    &|f| n(f, "schema_format") == 2,
  );
  has("wal", "with records", &|f| n(f, "records") > 0);
  has("wal", "with combined write records (format 2)", &|f| {
    f["facts"]["record_formats"]
      .as_array()
      .is_some_and(|r| r.iter().any(|x| x.as_u64() == Some(2)))
  });
  // ... also in a collection with vectors (records with vector bytes).
  let collection_of = |f: &Value| {
    f["path"]
      .as_str()
      .unwrap()
      .split('/')
      .nth(1)
      .unwrap()
      .to_string()
  };
  let with_vectors: BTreeSet<String> = of("manifest")
    .iter()
    .filter(|f| {
      f["facts"]["roles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r == "vectors")
    })
    .map(|f| collection_of(f))
    .collect();
  has(
    "wal",
    "with format 2 records of a vector collection",
    &|f| {
      with_vectors.contains(&collection_of(f))
        && f["facts"]["record_formats"]
          .as_array()
          .is_some_and(|r| r.iter().any(|x| x.as_u64() == Some(2)))
    },
  );
  let roles: BTreeSet<String> = of("manifest")
    .iter()
    .flat_map(|f| f["facts"]["roles"].as_array().unwrap().iter())
    .map(|r| r.as_str().unwrap().split(':').next().unwrap().to_string())
    .collect();
  let want: BTreeSet<String> = ["docs", "ids", "pindex", "text", "vectors"]
    .map(String::from)
    .into();
  assert_eq!(roles, want, "{}: segment roles", rel(&g));
}

/// Sets the format version of container file `p` and fixes its footer
/// checksum, as a newer muninn would have written it.
fn bump_container(p: &Path) {
  let mut b = std::fs::read(p).unwrap();
  let v = u32::from_le_bytes(b[16..20].try_into().unwrap()) + 1;
  b[16..20].copy_from_slice(&v.to_le_bytes());
  let foot = b.len() - 64;
  let crc = muninn::core::crc32c::crc32c(&b[..foot]);
  b[foot + 12..foot + 16].copy_from_slice(&crc.to_le_bytes());
  std::fs::write(p, b).unwrap();
}

/// Sets the format version of WAL segment `p` and fixes its header
/// checksum (bytes 0..12 and 16..32).
fn bump_wal_segment(p: &Path) {
  let mut b = std::fs::read(p).unwrap();
  let v = u32::from_le_bytes(b[8..12].try_into().unwrap()) + 1;
  b[8..12].copy_from_slice(&v.to_le_bytes());
  let mut h = b[0..12].to_vec();
  h.extend_from_slice(&b[16..32]);
  let crc = muninn::core::crc32c::crc32c(&h);
  b[12..16].copy_from_slice(&crc.to_le_bytes());
  std::fs::write(p, b).unwrap();
}

fn snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
  list_files(dir)
    .into_iter()
    .map(|f| {
      let b = std::fs::read(dir.join(&f)).unwrap();
      (f, b)
    })
    .collect()
}

/// Opening data written by a newer muninn (here: its newest manifest, or
/// its write-ahead log, carries a higher format version) fails with
/// `Unsupported` and changes nothing. Before, a newer manifest counted as
/// damaged: the collection opened from the previous manifest and its
/// clean-up deleted the newer manifest and segments; a newer log segment
/// was emptied.
#[test]
fn data_from_a_newer_version_is_refused_and_left_alone() {
  for target in ["manifest", "wal"] {
    let dir = TestDir::new("newer");
    let opts = Options::default().auto_compact(false);
    {
      let db = Database::open(dir.path(), opts.clone()).unwrap();
      let c = db.create_collection("c", Schema::text(["body"])).unwrap();
      for i in 0..3u64 {
        c.upsert(&[Document::new(i).text("body", format!("doc {i}"))])
          .unwrap();
        c.flush().unwrap();
      }
      c.upsert(&[Document::new(9u64).text("body", "in the log")])
        .unwrap();
    }
    let cdir = dir.path().join("collections").join("c");
    match target {
      "manifest" => {
        bump_container(files_with_prefix(&cdir, "MANIFEST-").last().unwrap())
      }
      _ => bump_wal_segment(
        files_with_prefix(&cdir.join("wal"), "").last().unwrap(),
      ),
    }
    let before = snapshot(&cdir);
    {
      let db = Database::open(dir.path(), opts.clone()).unwrap();
      let err = db.collection("c").unwrap_err();
      assert!(
        err.to_string().contains("newer"),
        "{target}: {err:?}; failures {:?}",
        db.open_failures()
      );
      let failures = db.open_failures();
      assert_eq!(failures.len(), 1, "{target}: {failures:?}");
      assert!(
        failures[0].1.contains("unsupported"),
        "{target}: {failures:?}"
      );
      assert!(matches!(err, Error::Unsupported(_)), "{target}: {err:?}");
    }
    let after = snapshot(&cdir);
    assert_eq!(
      after.keys().collect::<Vec<_>>(),
      before.keys().collect::<Vec<_>>(),
      "{target}: files were added or removed"
    );
    for (f, b) in &before {
      assert!(&after[f] == b, "{target}: {f} was changed");
    }
  }
}

/// A log record of a newer format (here a crafted format 3) refuses the
/// collection before any clean-up runs: the files a crashed flush left
/// uncommitted and the temporary files gc would delete stay, and the
/// directory is byte for byte as before. Before, opening deleted those
/// leftovers first and only then refused the log.
#[test]
fn a_newer_log_record_is_refused_before_any_clean_up() {
  let dir = TestDir::new("newer-record");
  let opts = Options::default().auto_compact(false);
  {
    let db = Database::open(dir.path(), opts.clone()).unwrap();
    let c = db.create_collection("c", Schema::text(["body"])).unwrap();
    c.upsert(&[Document::new(1u64).text("body", "flushed")])
      .unwrap();
    c.flush().unwrap();
    c.upsert(&[Document::new(2u64).text("body", "logged")])
      .unwrap();
  }
  let cdir = dir.path().join("collections").join("c");
  // A record from a newer muninn at the end of the log.
  let (wal, _) = muninn::store::Wal::recover(
    &cdir.join("wal"),
    muninn::store::WalOptions::default(),
    1,
    |_, _| Ok(()),
  )
  .unwrap();
  wal.append(&[3, 1, 0]).unwrap();
  wal.close().unwrap();
  // What a crash leaves: an uncommitted segment file (an id at or above
  // the manifest's next one) and a temporary file of a dead process.
  std::fs::write(cdir.join("seg-0000000009.docs"), b"uncommitted").unwrap();
  std::fs::write(cdir.join("seg-0000000001.docs.4242.0.tmp"), b"temp").unwrap();
  let before = snapshot(&cdir);
  {
    let db = Database::open(dir.path(), opts.clone()).unwrap();
    let err = db.collection("c").unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    assert!(err.to_string().contains("newer"), "{err}");
  }
  let after = snapshot(&cdir);
  assert_eq!(
    after.keys().collect::<Vec<_>>(),
    before.keys().collect::<Vec<_>>(),
    "files were added or removed"
  );
  for (f, b) in &before {
    assert!(&after[f] == b, "{f} was changed");
  }
}

/// One flipped bit in the header of a log segment that holds records
/// must stop the collection from opening (`WAL-DAMAGED`), not drop the
/// segment's records silently. Before, the segment was emptied and the
/// collection opened without them (articles: 378 documents became 331).
#[test]
fn damaged_log_segment_header_is_reported_not_dropped() {
  for g in golden_dirs() {
    let files = read_json(&g.join("files.json"));
    let damaged: BTreeSet<String> = files
      .as_array()
      .unwrap()
      .iter()
      .filter(|f| {
        f["kind"] == "wal" && f["facts"]["records"].as_u64() > Some(0)
      })
      .map(|f| {
        f["path"]
          .as_str()
          .unwrap()
          .split('/')
          .nth(1)
          .unwrap()
          .into()
      })
      .collect();
    assert!(!damaged.is_empty(), "{}: no log with records", rel(&g));
    let dir = TestDir::new("golden-wal-header");
    copy_dir(&g.join("db"), dir.path());
    for f in files.as_array().unwrap() {
      let path = f["path"].as_str().unwrap();
      if f["kind"] == "wal" && f["facts"]["records"].as_u64() > Some(0) {
        let p = dir.path().join(path);
        let mut b = std::fs::read(&p).unwrap();
        b[20] ^= 0x04;
        std::fs::write(&p, b).unwrap();
      }
    }
    let db = Database::open(dir.path(), read_options()).unwrap();
    let expected = read_json(&g.join("expected.json"));
    for name in expected["collections"].as_object().unwrap().keys() {
      let ctx = format!("{}/{name}", rel(&g));
      match db.collection(name) {
        Ok(c) => {
          assert!(!damaged.contains(name), "{ctx}: opened with a damaged log");
          check_docs(&c, &recorded_docs(&g, name), Vectors::Exact, &ctx);
        }
        Err(e) => {
          assert!(damaged.contains(name), "{ctx}: {e}");
          assert!(e.to_string().contains("damaged"), "{ctx}: {e}");
          let marker = dir.path().join("collections").join(name);
          assert!(marker.join("WAL-DAMAGED").exists(), "{ctx}");
        }
      }
    }
  }
}

/// A segment file role this version does not know (written by a newer
/// muninn into an intact manifest) refuses the collection and keeps the
/// file. Before, the role was ignored: the collection opened, and the next
/// compaction and garbage collection deleted the file.
#[test]
fn unknown_segment_file_roles_are_refused_and_kept() {
  let g = golden_dirs().pop().unwrap();
  let dir = TestDir::new("golden-role");
  copy_dir(&g.join("db"), dir.path());
  let cdir = dir.path().join("collections").join("articles");
  let newest = files_with_prefix(&cdir, "MANIFEST-").pop().unwrap();
  let mut m =
    muninn::store::Manifest::decode(muninn::store::map_file(&newest).unwrap())
      .unwrap();
  let seg = m.segments[0].id;
  let extra = format!("seg-{seg:010}.sparse");
  m.segments[0].files.insert("sparse".into(), extra.clone());
  let bytes = m.encode().unwrap();
  std::fs::write(&newest, bytes).unwrap();
  std::fs::write(cdir.join(&extra), b"from a newer muninn").unwrap();
  {
    let db = Database::open(dir.path(), read_options()).unwrap();
    match db.collection("articles") {
      Err(Error::Unsupported(m)) => assert!(m.contains("sparse"), "{m}"),
      other => panic!("{other:?}"),
    }
    assert!(db.collection("notes").is_ok());
  }
  assert!(cdir.join(&extra).exists(), "the newer file was deleted");
}

/// `Error::Unsupported` reaches users of the engine as itself.
#[test]
fn newer_index_files_are_unsupported_not_corrupt() {
  let dir = TestDir::new("newer-index");
  {
    let db = Database::open(dir.path(), Options::default()).unwrap();
    let c = db.create_collection("c", Schema::text(["body"])).unwrap();
    c.upsert(&[Document::new(1u64).text("body", "hello")])
      .unwrap();
    c.flush().unwrap();
  }
  let cdir = dir.path().join("collections").join("c");
  let text = files_with_prefix(&cdir, "seg-")
    .into_iter()
    .find(|p| p.extension().is_some_and(|e| e == "t0"))
    .unwrap();
  bump_container(&text);
  let db = Database::open(dir.path(), Options::default()).unwrap();
  match db.collection("c") {
    Err(Error::Unsupported(m)) => assert!(m.contains("newer"), "{m}"),
    other => panic!("{other:?}"),
  }
}
