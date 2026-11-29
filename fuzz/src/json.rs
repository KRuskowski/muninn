//! Filter and schema JSON.

use std::sync::OnceLock;

use muninn::Database;
use muninn_core::{BitSet, Region};
use muninn_filter::{FieldType, Filter, FrozenIndex, MemIndex, Schema};
use serde_json::{Value, json};

use crate::util::{interrupted, ok, scratch_dir};

/// The filter schema the fuzzed filters are checked and evaluated
/// against: short names of every type, so mutated filters hit them.
pub fn filter_schema() -> Schema {
  let mut s = Schema::new();
  for (n, t) in [
    ("a", FieldType::Keyword),
    ("b", FieldType::Integer),
    ("c", FieldType::Float),
    ("d", FieldType::Bool),
    ("lang", FieldType::Keyword),
    ("year", FieldType::Integer),
    ("price", FieldType::Float),
    ("m.x", FieldType::Integer),
    ("m.y", FieldType::Keyword),
  ] {
    s.add(n, t).unwrap();
  }
  s
}

pub fn payloads() -> Vec<Value> {
  let mut v = vec![
    json!({"a": "x", "b": 1, "c": 1.5, "d": true}),
    json!({"a": ["x", "y"], "b": [1, 2, 3], "c": [0.0, -2.5], "d": false}),
    json!({"a": 7, "b": "no", "c": true, "d": "yes"}),
    json!({"b": 9007199254740993i64, "c": 1e308, "m": {"x": 4, "y": "z"}}),
    json!({"m": [{"x": 1}, {"x": 2, "y": ["p", "q"]}], "lang": "en"}),
    json!({"year": -5, "price": -0.0, "a": ""}),
    json!(null),
    json!([1, 2, 3]),
    json!({"b": i64::MIN, "c": 3, "year": 2020, "price": 2020.0}),
  ];
  for i in 0..40i64 {
    let a = ["x", "y", "z", ""][(i % 4) as usize];
    let lang = ["en", "de"][(i % 2) as usize];
    let y = ["p", "q", "r"][(i % 3) as usize];
    v.push(json!({
      "a": a,
      "b": i - 20,
      "c": i as f64 / 3.0,
      "d": i % 3 == 0,
      "lang": lang,
      "year": 1990 + i,
      "m": {"x": i % 5, "y": y},
    }));
  }
  v
}

struct Indexes {
  schema: Schema,
  mem: MemIndex,
  frozen: FrozenIndex,
  n: usize,
}

fn indexes() -> &'static Indexes {
  static I: OnceLock<Indexes> = OnceLock::new();
  I.get_or_init(|| {
    let schema = filter_schema();
    let mut mem = MemIndex::new(schema.clone());
    let p = payloads();
    for (i, v) in p.iter().enumerate() {
      // Every third id is skipped: gaps must behave like empty payloads.
      mem.add((i * 3 / 2) as u32, v).unwrap();
    }
    let n = mem.num_docs();
    let buf = mem.write_to(Vec::new()).unwrap();
    let frozen = FrozenIndex::open(Region::copy_from(&buf)).unwrap();
    Indexes {
      schema,
      mem,
      frozen,
      n,
    }
  })
}

fn bits(b: &BitSet) -> Vec<u32> {
  b.iter().collect()
}

/// A filter in JSON: parse, round-trip, check against a schema, and
/// evaluate on an in-memory and an on-disk index, which must agree.
pub fn filter_json(data: &[u8]) {
  let Ok(text) = std::str::from_utf8(data) else {
    return;
  };
  let Ok(f) = Filter::parse(text) else {
    return;
  };
  let _ = f.depth();
  if let Ok(j) = f.to_json() {
    let back = Filter::from_json(&j).expect("a filter's JSON must parse");
    assert_eq!(back, f, "filter JSON round trip changed it: {j}");
  }
  let ix = indexes();
  if ix.schema.check(&f).is_err() {
    return;
  }
  for nd in [ix.n, ix.n + 100, 1] {
    let a = ix.mem.evaluate(&f, nd);
    let b = ix.frozen.evaluate(&f, nd);
    match (a, b) {
      (Ok(a), Ok(b)) => {
        assert_eq!(bits(&a), bits(&b), "memory and disk disagree on {f:?}");
        assert_eq!(a.capacity(), nd);
      }
      (Err(_), Err(_)) => {}
      (a, b) => panic!("only one index failed on {f:?}: {a:?} {b:?}"),
    }
    let _ = ix.mem.estimate(&f, nd);
    let _ = ix.frozen.estimate(&f, nd);
  }
}

fn database() -> &'static Database {
  static D: OnceLock<Database> = OnceLock::new();
  D.get_or_init(|| {
    let dir = scratch_dir("schema");
    ok(|| Database::open(&dir, crate::engine::options()))
  })
}

/// A collection schema in JSON, as the library, the server and the
/// payload filter layer read it. An accepted schema must round-trip and,
/// if small, create a working collection.
pub fn schema_json(data: &[u8]) {
  let Ok(v) = serde_json::from_slice::<Value>(data) else {
    return;
  };
  if let Ok(s) = Schema::from_json(&v) {
    let back = Schema::from_json(&s.to_json()).expect("round trip");
    assert_eq!(back, s);
  }
  let Ok(s) = muninn::Schema::from_json(&v) else {
    return;
  };
  let back = muninn::Schema::from_json(&s.to_json())
    .expect("a schema's JSON must parse");
  assert_eq!(back, s, "schema JSON round trip changed it");
  if s.validate().is_err() {
    return;
  }
  let small = s.vector.as_ref().is_none_or(|v| v.dim <= 4096)
    && s.text_fields.len() <= 64
    && s.filterable.len() <= 64;
  if !small {
    return;
  }
  let db = database();
  // A drop cut short by an interrupted system call may have left it.
  let _ = db.drop_collection("s");
  let Ok(c) = db.create_collection("s", s.clone()) else {
    return;
  };
  crate::engine::exercise(&c, true);
  drop(c);
  if let Err(e) = db.drop_collection("s") {
    assert!(interrupted(&e), "dropping the collection: {e}");
  }
}
