//! Valid inputs for every target, the starting corpus. Mutating valid
//! files reaches far deeper into a format than random bytes do.

use muninn::{Metric, Quantization};
use muninn_core::container::ContainerWriter;
use muninn_core::{AlignedBuf, BitSet, container::tag};
use muninn_filter::MemIndex;
use muninn_store::{
  ExternalId, IdMap, Manifest, SegmentEntry, write_payloads, write_tombstones,
};
use muninn_text::{Analyzer, AnalyzerConfig, MemTextIndex};
use muninn_vector::{FlatIndex, HnswIndex, HnswParams};
use serde_json::json;

use crate::files::WORDS;
use crate::util::scratch_dir;

fn rows(n: usize, dim: usize, seed: u64) -> Vec<f32> {
  let mut x = seed | 1;
  (0..n * dim)
    .map(|_| {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      (x % 2001) as f32 / 1000.0 - 1.0
    })
    .collect()
}

const METRICS: [Metric; 3] = [Metric::L2, Metric::Dot, Metric::Cosine];
const QUANTS: [Quantization; 3] =
  [Quantization::None, Quantization::Sq8, Quantization::Binary];

pub fn flat() -> Vec<Vec<u8>> {
  let mut out = Vec::new();
  for (i, &m) in METRICS.iter().enumerate() {
    for &q in &QUANTS {
      for (n, dim) in [(0, 3), (1, 1), (17, 4)] {
        let mut f =
          FlatIndex::from_vectors(dim, m, &rows(n, dim, i as u64)).unwrap();
        if q != Quantization::None {
          f.quantize(q);
        }
        out.push(f.write_to(Vec::new()).unwrap());
      }
    }
  }
  out
}

pub fn hnsw() -> Vec<Vec<u8>> {
  let mut out = Vec::new();
  for (i, &m) in METRICS.iter().enumerate() {
    for &q in &QUANTS {
      let p = HnswParams::default()
        .m(4)
        .ef_construction(16)
        .quantization(q);
      for n in [0, 1, 40] {
        let h =
          HnswIndex::build(4, m, p.clone(), &rows(n, 4, i as u64 + 9)).unwrap();
        out.push(h.write_to(Vec::new()).unwrap());
      }
      // Built one insert at a time: identity node order.
      let mut h = HnswIndex::new(3, m, p).unwrap();
      for r in rows(12, 3, 5).chunks(3) {
        h.insert(r).unwrap();
      }
      out.push(h.write_to(Vec::new()).unwrap());
    }
  }
  out
}

pub fn text() -> Vec<Vec<u8>> {
  let mut out = Vec::new();
  for cfg in [AnalyzerConfig::default(), AnalyzerConfig::english()] {
    for n in [0usize, 1, 25, 300] {
      let mut t = MemTextIndex::new(Analyzer::new(cfg.clone()).unwrap());
      for d in 0..n {
        if d % 7 == 3 {
          continue;
        }
        let words: Vec<&str> = (0..1 + d % 9)
          .map(|j| WORDS[(d * 5 + j * j) % WORDS.len()])
          .collect();
        t.add(d as u32, &words.join(" ")).unwrap();
      }
      out.push(t.write_to(Vec::new()).unwrap());
    }
  }
  out.push(
    include_bytes!(
      "../../crates/muninn-text/tests/data/v1-zipf-2026-1500-120.text"
    )
    .to_vec(),
  );
  out
}

pub fn payload() -> Vec<Vec<u8>> {
  let docs: Vec<Vec<u8>> = (0..9)
    .map(|i| {
      if i % 4 == 0 {
        Vec::new()
      } else {
        json!({"i": i, "s": "x".repeat(i)}).to_string().into_bytes()
      }
    })
    .collect();
  vec![
    write_payloads(Vec::new(), docs.iter().map(|d| d.as_slice())).unwrap(),
    write_payloads(Vec::new(), std::iter::empty()).unwrap(),
  ]
}

pub fn idmap() -> Vec<Vec<u8>> {
  let mut out = Vec::new();
  let kinds: [fn(u64) -> ExternalId; 3] = [
    |i| ExternalId::U64(i * 7),
    |i| ExternalId::Str(format!("doc-{i}")),
    |i| {
      if i % 2 == 0 {
        ExternalId::U64(i)
      } else {
        ExternalId::Str(format!("doc-{i}"))
      }
    },
  ];
  for k in kinds {
    let mut m = IdMap::new();
    for i in 0..20 {
      m.insert(k(i)).unwrap();
    }
    // Replaced and removed ids leave dead docs behind.
    m.insert(k(3)).unwrap();
    m.remove(k(5).as_borrowed());
    out.push(m.write_to(Vec::new()).unwrap());
  }
  out.push(IdMap::new().write_to(Vec::new()).unwrap());
  out
}

pub fn filter_index() -> Vec<Vec<u8>> {
  let schema = crate::json::filter_schema();
  let mut m = MemIndex::new(schema.clone());
  for (i, v) in crate::json::payloads().iter().enumerate() {
    m.add(i as u32 * 2, v).unwrap();
  }
  vec![
    m.write_to(Vec::new()).unwrap(),
    MemIndex::new(schema).write_to(Vec::new()).unwrap(),
  ]
}

pub fn manifest() -> Vec<Vec<u8>> {
  let mut m = Manifest::new(json!({"vector": {"dim": 4}}));
  let mut out = vec![m.encode().unwrap()];
  m.generation = 7;
  m.next_segment_id = 4;
  m.wal_checkpoint_lsn = 99;
  for id in [1, 3] {
    let mut e = SegmentEntry::new(id, 10 * id);
    e.files = [("vectors", "vec"), ("docs", "docs"), ("ids", "ids")]
      .iter()
      .map(|(r, x)| (r.to_string(), muninn_store::segment_file_name(id, x)))
      .collect();
    e.tombstones = (id == 1).then(|| "seg-1.0000000001.tomb".to_string());
    e.meta = json!({"vector_index": "hnsw"});
    m.segments.push(e);
  }
  out.push(m.encode().unwrap());
  out
}

pub fn tombstone() -> Vec<Vec<u8>> {
  let dir = scratch_dir("seed-tomb");
  let mut out = Vec::new();
  for cap in [0usize, 1, 64, 100] {
    let mut b = BitSet::new(cap);
    for i in (0..cap).step_by(3) {
      b.insert(i as u32);
    }
    let name = write_tombstones(&dir, 1, 2, &b).unwrap();
    out.push(std::fs::read(dir.join(name)).unwrap());
  }
  out
}

/// Seeds for the raw container target: one of each kind, plus a tiny
/// hand-made one.
pub fn container() -> Vec<Vec<u8>> {
  let mut w = ContainerWriter::new(AlignedBuf::new(), tag("x"), 1).unwrap();
  w.section(tag("a"), b"hello").unwrap();
  w.pod_section(tag("b"), &[1u64, 2, 3]).unwrap();
  let mut out = vec![w.finish().unwrap().as_slice().to_vec()];
  out.extend(payload().into_iter().take(1));
  out.extend(idmap().into_iter().take(1));
  out.extend(manifest().into_iter().take(1));
  out.extend(tombstone().into_iter().take(1));
  out
}

pub fn filter_json() -> Vec<Vec<u8>> {
  [
    r#"{"eq": {"a": "x"}}"#,
    r#"{"in": {"b": [1, 2, 3]}}"#,
    r#"{"range": {"c": {"gte": -1.5, "lt": 2}}}"#,
    r#"{"exists": "d"}"#,
    r#"{"not": {"eq": {"d": true}}}"#,
    r#"{"and": [{"eq": {"lang": "en"}}, {"range": {"year": {"gte": 2020}}}]}"#,
    r#"{"or": [{"eq": {"m.x": 3}}, {"in": {"m.y": ["p", "r"]}}, {"and": []}]}"#,
    r#"{"range": {"price": {"gt": 1e300, "lte": 9007199254740993}}}"#,
  ]
  .iter()
  .map(|s| s.as_bytes().to_vec())
  .collect()
}

pub fn schema_json() -> Vec<Vec<u8>> {
  let mut out: Vec<Vec<u8>> = crate::engine::collections()
    .iter()
    .map(|(_, s, _)| s.to_json().to_string().into_bytes())
    .collect();
  out.push(
    crate::json::filter_schema()
      .to_json()
      .to_string()
      .into_bytes(),
  );
  out.push(
    br#"{"vector": {"dim": 3, "metric": "l2", "index": {"kind": "hnsw", "m": 4, "ef_construction": 8}, "quantization": "sq8"}, "text_fields": ["t"], "analyzer": {"fold_diacritics": true, "english_stop_words": false, "stemmer": "porter_english", "max_token_bytes": 9}, "filterable": [{"name": "a.b", "kind": "integer"}]}"#
      .to_vec(),
  );
  out
}

fn with_header(sel: u8, frame: u8, body: &str) -> Vec<u8> {
  let mut v = vec![sel, frame];
  v.extend_from_slice(body.as_bytes());
  v
}

pub fn server() -> Vec<Vec<u8>> {
  let doc = r#"{"id": 5, "vector": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], "text": {"title": "alpha bravo", "body": "kilo"}, "payload": {"lang": "en", "year": 2021, "meta": {"tags": ["a"]}}}"#;
  let doc2 = r#"{"id": "s1", "vector": [1, 2, 3, 4, 5, 6, 7, 8e-3], "payload": {"price": 1.5, "ok": true}}"#;
  let fb = r#"{"id": "doc-1", "vector": [1, 0, -1, 0.5, 2]}"#;
  vec![
    with_header(
      0,
      255,
      r#"{"vector": [1, 2, 3, 4, 5, 6, 7, 8], "k": 5, "filter": {"eq": {"lang": "en"}}, "with_payload": true}"#,
    ),
    with_header(
      0,
      3,
      r#"{"vector": [1, 2, 3, 4, 5, 6, 7, 8], "text": "alpha golf", "fusion": {"weighted": {"vector": 0.7, "text": 0.3}}, "fields": ["title"], "ef": 10, "rerank": 4, "candidates": 50, "ids": [1, 2, "doc-3"]}"#,
    ),
    with_header(
      1,
      255,
      r#"{"vector": [1, 0, 0, 0, 1], "k": 3, "filter": {"range": {"year": {"gte": 2005}}}}"#,
    ),
    with_header(
      2,
      7,
      r#"{"text": "alpha the running", "k": 10000, "fusion": "rrf"}"#,
    ),
    with_header(3, 255, &format!(r#"{{"documents": [{doc}, {doc2}]}}"#)),
    with_header(3 | 8, 2, &format!(r#"{{"documents": [{fb}]}}"#)),
    with_header(4, 255, r#"{"ids": ["a1", 7, 0, 18446744073709551615]}"#),
    with_header(5, 255, &format!("{doc}\n\n{doc2}\n")),
    with_header(5, 0, &format!("{doc}\n{doc}\n")),
    with_header(
      6,
      255,
      r#"{"vector": {"dim": 3, "metric": "dot", "index": "flat"}, "text_fields": ["a"], "filterable": {"x": "keyword"}}"#,
    ),
    with_header(7, 255, "12\x01"),
    with_header(7, 255, "doc-1\x00"),
  ]
}

/// Every target's seeds, by target name.
pub fn all() -> Vec<(&'static str, Vec<Vec<u8>>)> {
  vec![
    ("container", container()),
    ("flat", flat()),
    ("hnsw", hnsw()),
    ("text", text()),
    ("payload", payload()),
    ("idmap", idmap()),
    ("filter_index", filter_index()),
    ("manifest", manifest()),
    ("tombstone", tombstone()),
    ("engine_files", crate::engine::file_seeds()),
    ("engine_wal", crate::engine::wal_seeds()),
    ("filter_json", filter_json()),
    ("schema_json", schema_json()),
    ("server", server()),
    ("auth", crate::auth::seeds()),
    ("mcp", crate::mcp::seeds()),
  ]
}
