//! Harnesses for the single-file formats: each opens the bytes as a file
//! of its kind and, if that succeeds, uses everything it opened.

use muninn_core::container::Container;
use muninn_core::{BitSet, DocFilter, DocId, Region};
use muninn_filter::{FieldType, Filter, FrozenIndex, Value};
use muninn_store::{
  ExternalIdRef, FrozenIdMap, Manifest, PayloadStore, read_tombstones,
};
use muninn_text::{MergeInput, TextIndex, TextSearcher};
use muninn_vector::{FlatIndex, HnswIndex, SearchParams, VectorIndex};

use crate::util::{fix_crc, scratch_dir};

/// Words the seed text indexes are built from (see `seeds.rs`), so that
/// queries find postings to decode.
pub const WORDS: [&str; 16] = [
  "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
  "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
];

/// Indexes larger than this are still opened but not exhaustively
/// walked, to keep one run fast.
const WALK: usize = 4096;

/// The largest dimension a collection accepts. A file may claim more
/// (with no vectors, nothing contradicts it), but queries of that size
/// would only measure the harness's own allocations.
const MAX_DIM: usize = 65_536;

/// Any container: structure, checksum, every section.
pub fn container(data: &[u8]) {
  let Ok(c) = Container::open(Region::copy_from(data)) else {
    return;
  };
  let _ = c.verify_checksum();
  let tags: Vec<_> = c.tags().collect();
  for t in tags {
    let s = c.section(t).expect("listed section must exist");
    let _ = s.cast::<u64>();
    let _ = s.read::<u32>(s.len().saturating_sub(4));
  }
}

fn queries(dim: usize, seed: &[f32]) -> Vec<Vec<f32>> {
  let mut out = vec![vec![0.0; dim], vec![1.0; dim]];
  if seed.len() == dim {
    out.push(seed.to_vec());
  }
  let mut q = vec![0.5; dim];
  if let Some(x) = q.first_mut() {
    *x = f32::NAN;
  }
  out.push(q);
  let mut q = vec![-2.0; dim];
  if let Some(x) = q.last_mut() {
    *x = f32::INFINITY;
  }
  out.push(q);
  out
}

fn filters(n: usize) -> Vec<BitSet> {
  let mut even = BitSet::new(n);
  for i in (0..n).step_by(2) {
    even.insert(i as DocId);
  }
  let mut one = BitSet::new(n);
  if n > 0 {
    one.insert((n / 2) as DocId);
  }
  vec![even, one, BitSet::new(n)]
}

fn exercise_vectors(idx: &dyn VectorIndex, seed: &[f32]) {
  let n = idx.len();
  let dim = idx.dim();
  let bad = vec![0.0; dim + 1];
  assert!(idx.search(&bad, &SearchParams::new(3), None).is_err());
  let fs = filters(n);
  for q in queries(dim, seed) {
    for p in [
      SearchParams::new(1),
      SearchParams::new(10).ef(1).rerank(1),
      SearchParams::new(n + 5)
        .ef(n + 7)
        .rerank(usize::MAX),
      SearchParams::new(usize::MAX),
    ] {
      if let Ok(hits) = idx.search(&q, &p, None) {
        assert!(hits.len() <= n.min(p.k));
        assert!(hits.iter().all(|h| (h.id as usize) < n), "id out of range");
      }
      for f in &fs {
        if let Ok(hits) = idx.search(&q, &p, Some(f as &dyn DocFilter)) {
          assert!(hits.iter().all(|h| f.contains(h.id)), "filter ignored");
        }
      }
    }
  }
}

/// A flat (exact) vector index file, with or without SQ8/binary codes.
pub fn flat(data: &[u8]) {
  let Ok(idx) = FlatIndex::open(Region::copy_from(data)) else {
    return;
  };
  if idx.dim() > MAX_DIM {
    return;
  }
  let n = idx.len();
  for i in 0..n.min(WALK) {
    assert_eq!(idx.vector(i as DocId).len(), idx.dim());
  }
  let seed = if n > 0 {
    idx.vector(0).to_vec()
  } else {
    vec![]
  };
  exercise_vectors(&idx, &seed);
  let _ = idx.memory_bytes();
  if let Ok(buf) = idx.write_to(Vec::new()) {
    let again = FlatIndex::open(Region::copy_from(&buf))
      .expect("a written flat index must open");
    assert_eq!(again.len(), n);
  }
  let mut m = idx.clone();
  let rows = vec![0.25; idx.dim() * 3];
  if m.add_batch(&rows).is_ok() {
    exercise_vectors(&m, &seed);
  }
}

/// An HNSW index file, with or without codes.
pub fn hnsw(data: &[u8]) {
  let Ok(idx) = HnswIndex::open(Region::copy_from(data)) else {
    return;
  };
  if idx.dim() > MAX_DIM {
    return;
  }
  let n = idx.len();
  for i in 0..n.min(WALK) {
    assert_eq!(idx.vector(i as DocId).len(), idx.dim());
  }
  let seed = if n > 0 {
    idx.vector(0).to_vec()
  } else {
    vec![]
  };
  exercise_vectors(&idx, &seed);
  let _ = idx.stats();
  if let Ok(buf) = idx.write_to(Vec::new()) {
    let again = HnswIndex::open(Region::copy_from(&buf))
      .expect("a written HNSW index must open");
    assert_eq!(again.len(), n);
  }
  if n <= WALK {
    let mut m = idx.clone();
    let rows: Vec<f32> =
      (0..idx.dim() * 5).map(|i| (i % 7) as f32 - 3.0).collect();
    if m.add_batch(&rows).is_ok() {
      exercise_vectors(&m, &seed);
      if let Ok(buf) = m.write_to(Vec::new()) {
        HnswIndex::open(Region::copy_from(&buf))
          .expect("a written HNSW index must open");
      }
    }
  }
}

fn text_queries() -> Vec<String> {
  let mut q: Vec<String> = WORDS.iter().map(|w| w.to_string()).collect();
  q.push(WORDS.join(" "));
  q.push("alpha alpha bravo zulu".into());
  q.push(String::new());
  q.push("Ünïcode ß 日本語 a".into());
  q
}

/// A text index file (format v1 or v2).
pub fn text(data: &[u8]) {
  let Ok(t) = TextIndex::open(Region::copy_from(data)) else {
    return;
  };
  let _ = t.verify_checksum();
  let n = t.num_docs();
  for i in 0..n.min(WALK) {
    let _ = t.doc_len(i as DocId);
  }
  let _ = t.doc_len(DocId::MAX);
  let fs = filters(n);
  for q in text_queries() {
    let _ = t.doc_freq(&q);
    for k in [1, 10, n + 1, usize::MAX] {
      let check = |hits: &[muninn_core::Hit]| {
        assert!(hits.len() <= k.min(n));
        assert!(hits.iter().all(|h| (h.id as usize) < n), "id out of range");
      };
      if let Ok(h) = t.search(&q, k, None) {
        check(&h);
      }
      if let Ok(h) = t.search_exhaustive(&q, k, None, None) {
        check(&h);
      }
      for f in &fs {
        if let Ok(h) = t.search(&q, k, Some(f as &dyn DocFilter)) {
          assert!(h.iter().all(|x| f.contains(x.id)), "filter ignored");
        }
      }
      if let Ok(stats) = t.stats_for(&q) {
        let _ = t.search_with_stats(&q, k, None, &stats);
      }
    }
  }
  if n <= WALK {
    let map: Vec<DocId> = (0..n as DocId).collect();
    let input = MergeInput {
      index: &t,
      doc_map: &map,
    };
    if let Ok(buf) = TextIndex::merge(&[input], n, Vec::new()) {
      TextIndex::open(Region::copy_from(&buf))
        .expect("a merged text index must open");
    }
    // Every other document dropped, the rest renumbered backwards.
    let half = n.div_ceil(2);
    let map: Vec<DocId> = (0..n)
      .map(|i| {
        if i % 2 == 0 {
          (half - 1 - i / 2) as DocId
        } else {
          muninn_text::DELETED
        }
      })
      .collect();
    let input = MergeInput {
      index: &t,
      doc_map: &map,
    };
    if let Ok(buf) = TextIndex::merge(&[input], half, Vec::new()) {
      TextIndex::open(Region::copy_from(&buf))
        .expect("a merged text index must open");
    }
  }
}

/// A payload (stored records) file.
pub fn payload(data: &[u8]) {
  let Ok(p) = PayloadStore::open(Region::copy_from(data)) else {
    return;
  };
  for i in 0..p.len().min(WALK) + 2 {
    let _ = p.get(i as DocId);
  }
  let _ = p.get(DocId::MAX);
}

/// An id map file.
pub fn idmap(data: &[u8]) {
  let Ok(m) = FrozenIdMap::open(Region::copy_from(data)) else {
    return;
  };
  let _ = m.live_len();
  for d in 0..m.len().min(WALK) + 2 {
    if let Ok(id) = m.external_id(d as DocId) {
      let _ = m.get(id);
    }
  }
  for k in [0u64, 1, 7, 1000, u64::MAX] {
    let _ = m.get_u64(k);
    let _ = m.get(ExternalIdRef::U64(k));
  }
  for s in ["", "a", "doc-1", "doc-17", "ü"] {
    let _ = m.get_str(s);
  }
}

fn field_filters(name: &str, ty: FieldType) -> Vec<Filter> {
  let vals: Vec<Value> = match ty {
    FieldType::Keyword => vec!["a".into(), "b".into(), "".into()],
    FieldType::Integer => vec![Value::Int(0), Value::Int(-3), Value::Int(7)],
    FieldType::Float => vec![Value::Float(0.5), Value::Float(-1e300)],
    _ => vec![Value::Bool(true), Value::Bool(false)],
  };
  let mut out = vec![
    Filter::exists(name),
    Filter::eq(name, vals[0].clone()),
    Filter::is_in(name, vals.clone()),
    !Filter::eq(name, vals[1].clone()),
  ];
  if matches!(ty, FieldType::Integer | FieldType::Float) {
    out.push(Filter::range(name, vals[1].clone()..vals[0].clone()));
    out.push(Filter::gte(name, Value::Int(i64::MIN)));
    out.push(Filter::lt(name, Value::Float(1e9)));
  }
  out
}

/// A payload filter index file.
pub fn filter_index(data: &[u8]) {
  let Ok(p) = FrozenIndex::open(Region::copy_from(data)) else {
    return;
  };
  let _ = p.verify_checksum();
  let schema = p.schema().clone();
  let n = p.doc_count();
  let mut all = Vec::new();
  for f in schema.fields().iter().take(16) {
    all.extend(field_filters(f.name(), f.field_type()));
  }
  all.push(Filter::eq("no.such.field", 1));
  let combined = Filter::and(all.iter().take(4).cloned())
    | Filter::or(all.iter().skip(2).take(4).cloned());
  all.push(combined);
  for f in &all {
    for nd in [n, n + 70, 0] {
      if let Ok(bits) = p.evaluate(f, nd) {
        assert_eq!(bits.capacity(), nd);
      }
      let _ = p.estimate(f, nd);
    }
  }
  if n <= WALK {
    let map: Vec<DocId> = (0..n as DocId).collect();
    if let Ok(buf) = FrozenIndex::merge(&schema, &[(&p, &map)], Vec::new()) {
      FrozenIndex::open(Region::copy_from(&buf))
        .expect("a merged filter index must open");
    }
  }
}

/// A manifest file. The checksum is repaired first, since the manifest
/// verifies it on open and nothing behind it would be reached otherwise.
pub fn manifest(data: &[u8]) {
  let mut b = data.to_vec();
  fix_crc(&mut b);
  let Ok(m) = Manifest::decode(Region::copy_from(&b)) else {
    return;
  };
  let _ = m.validate();
  let _ = m.referenced_files().count();
  if let Ok(enc) = m.encode() {
    let again = Manifest::decode(Region::copy_from(&enc))
      .expect("an encoded manifest must decode");
    assert_eq!(again, m);
  }
}

/// A tombstone file (checksum repaired first, as for the manifest).
pub fn tombstone(data: &[u8]) {
  thread_local! {
    static DIR: std::path::PathBuf = scratch_dir("tomb");
  }
  let mut b = data.to_vec();
  fix_crc(&mut b);
  let path = DIR.with(|d| d.join("t.tomb"));
  std::fs::write(&path, &b).unwrap();
  let Ok(t) = read_tombstones(&path) else {
    return;
  };
  let cap = t.deleted.capacity();
  let counted = t.deleted.iter().filter(|&d| (d as usize) < cap).count();
  assert_eq!(counted, t.deleted.count(), "bits beyond the capacity");
  for d in [0, cap / 2, cap, cap + 1, u32::MAX as usize] {
    let _ = t.deleted.contains(d as DocId);
  }
}
