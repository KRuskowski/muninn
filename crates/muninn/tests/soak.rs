//! Soak test: concurrent upserts, deletes, searches (vector, text,
//! hybrid, filtered, by id), flushes, compactions and crash/reopen
//! cycles, every result checked against a model.
//!
//! The model is tiny because every document is a pure function of its
//! key and version: key `k` at version `v` has a known vector, text and
//! payload, and its `v`-th operation is a delete or an upsert as a hash
//! of `(k, v)` decides. Each key belongs to one writer thread, which
//! records the version it started (`issued`) and the version that was
//! acknowledged (`acked`). Whatever a reader sees for a key must then be
//! that key at some version between the `acked` value read before the
//! read and the `issued` value read after it.
//!
//! Checks while everything runs concurrently:
//! - `get` returns exactly the document of an allowed version;
//! - every search hit is an allowed version of a live document, carries
//!   its exact payload, matches the filters, has the right vector score
//!   (or contains a query word), appears once, and hits come best first;
//! - a search returns `k` hits whenever `k` documents that did not
//!   change during the search match it;
//! - exact (flat) vector searches miss no unchanged document that scores
//!   strictly better than the last hit; for the HNSW collection the same
//!   comparison measures recall, which must stay high.
//!
//! At the end of each cycle, with writers stopped, every key must hold
//! its acknowledged version (or, after a failure, the version in flight)
//! and exact searches must equal brute force over the model. The cycle
//! then ends in one of three ways: a clean close, a crash at a failpoint
//! inside a flush or merge (the database is dropped where the background
//! worker died), or killing a child process that was writing. Reopening
//! must recover every acknowledged write and never half a batch.
//!
//! `soak_short` runs for `MUNINN_SOAK_SECS` seconds (default 8) in every
//! `cargo test`. The long run is
//! `MUNINN_SOAK_SECS=3600 cargo test -p muninn-db --release --test soak
//! -- --ignored soak_long --nocapture`; `MUNINN_SOAK_SEED` replays a run.

mod common;

use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

use common::{Rng, TestDir};
use muninn::{
  Collection, Database, Document, Durability, Failpoint, FieldSpec, Filter,
  Fusion, Id, IdFilter, Metric, Options, Quantization, Query, Schema,
  SearchHit, VectorField,
};
use serde_json::{Value, json};

const DIM: usize = 6;
const WRITERS: u64 = 3;
const WORDS: [&str; 12] = [
  "amber", "basil", "cedar", "dune", "ember", "fern", "grove", "heath", "iris",
  "juniper", "kelp", "lotus",
];
const GROUPS: [&str; 4] = ["a", "b", "c", "d"];
/// Collections: an exact one and an HNSW one with SQ8 codes.
const COLLS: [&str; 2] = ["exact", "graph"];
const CHILD_ENV: &str = "MUNINN_SOAK_CHILD";

/// Keys per writer: `MUNINN_SOAK_KEYS`, default 300.
fn kpw() -> u64 {
  static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
  *N.get_or_init(|| {
    std::env::var("MUNINN_SOAK_KEYS")
      .ok()
      .and_then(|s| s.parse().ok())
      .unwrap_or(300)
  })
}

fn nkeys() -> u64 {
  WRITERS * kpw()
}

// ---------------------------------------------------------------------
// The model: documents as functions of (key, version)
// ---------------------------------------------------------------------

fn mix(mut z: u64) -> u64 {
  z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
  z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
  z ^ (z >> 31)
}

fn h(k: u64, v: u64, salt: u64) -> u64 {
  mix(mix(k ^ (v << 20)) ^ salt)
}

/// Keys of the last writer have string ids, the others numeric ones.
fn id_of(k: u64) -> Id {
  if k / kpw() == WRITERS - 1 {
    Id::from(format!("s{k}"))
  } else {
    Id::from(k)
  }
}

fn key_of(id: &Id) -> u64 {
  match id {
    Id::U64(k) => *k,
    Id::Str(s) => s[1..].parse().unwrap(),
  }
}

/// Whether operation `v` (1-based) on key `k` deletes it. Every fourth
/// key is never deleted, so some documents are always there.
fn is_delete(k: u64, v: u64) -> bool {
  v > 1 && !k.is_multiple_of(4) && h(k, v, 1).is_multiple_of(5)
}

/// Small integers: squared L2 distances are exact in f32.
fn vector_of(k: u64, v: u64) -> Vec<f32> {
  (0..DIM as u64)
    .map(|i| (h(k, v, 10 + i) % 9) as f32 - 4.0)
    .collect()
}

fn text_of(k: u64, v: u64) -> String {
  let n = 2 + h(k, v, 20) % 4;
  (0..n)
    .map(|i| WORDS[(h(k, v, 30 + i) % WORDS.len() as u64) as usize])
    .collect::<Vec<_>>()
    .join(" ")
}

fn group_of(k: u64, v: u64) -> &'static str {
  GROUPS[(h(k, v, 40) % 4) as usize]
}

fn num_of(k: u64, v: u64) -> i64 {
  (h(k, v, 41) % 100) as i64
}

fn payload_of(k: u64, v: u64) -> Value {
  json!({"k": k, "v": v, "g": group_of(k, v), "n": num_of(k, v)})
}

fn doc_of(k: u64, v: u64) -> Document {
  Document::new(id_of(k))
    .vector(vector_of(k, v))
    .text("body", text_of(k, v))
    .payload(payload_of(k, v))
}

/// The document key `k` holds at version `v`, if any.
fn live_at(k: u64, v: u64) -> bool {
  v > 0 && !is_delete(k, v)
}

fn l2_score(q: &[f32], k: u64, v: u64) -> f32 {
  -vector_of(k, v)
    .iter()
    .zip(q)
    .map(|(a, b)| (a - b) * (a - b))
    .sum::<f32>()
}

// ---------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------

/// Per collection and key: last version started and last acknowledged.
struct Keys {
  issued: Vec<AtomicU64>,
  acked: Vec<AtomicU64>,
}

impl Keys {
  fn new(init: &[u64]) -> Keys {
    Keys {
      issued: init.iter().map(|&v| AtomicU64::new(v)).collect(),
      acked: init.iter().map(|&v| AtomicU64::new(v)).collect(),
    }
  }

  fn acked_snapshot(&self) -> Vec<u64> {
    self.acked.iter().map(|a| a.load(SeqCst)).collect()
  }

  fn issued_snapshot(&self) -> Vec<u64> {
    self.issued.iter().map(|a| a.load(SeqCst)).collect()
  }
}

/// One write call that returned an error (or never returned, for a
/// killed child): its keys may be at the old or the new version, but
/// all of them at the same one.
#[derive(Clone, Debug)]
struct Pending {
  coll: usize,
  keys: Vec<(u64, u64)>,
}

/// A query's filters, in engine and model form.
struct QFilter {
  payload: Option<Filter>,
  ids: Option<BTreeSet<u64>>,
  desc: String,
}

impl QFilter {
  fn passes(&self, k: u64, v: u64) -> bool {
    let p = match &self.payload {
      None => true,
      Some(_) => self.model_payload(k, v),
    };
    p && self.ids.as_ref().is_none_or(|s| s.contains(&k))
  }

  fn model_payload(&self, k: u64, v: u64) -> bool {
    // Mirrors `random_filter`.
    let g = group_of(k, v);
    let n = num_of(k, v);
    match self.desc.as_str() {
      "g=a" => g == "a",
      "g in b,c" => g == "b" || g == "c",
      "10<=n<60" => (10..60).contains(&n),
      "g!=d and n<50" => g != "d" && n < 50,
      "n>=90 or g=b" => n >= 90 || g == "b",
      d if d.starts_with("ids") => true,
      d => panic!("unknown filter {d}"),
    }
  }
}

fn random_filter(rng: &mut Rng) -> QFilter {
  let (payload, desc) = match rng.below(9) {
    0 => (Some(Filter::eq("g", "a")), "g=a"),
    1 => (Some(Filter::is_in("g", ["b", "c"])), "g in b,c"),
    2 => (Some(Filter::range("n", 10..60)), "10<=n<60"),
    3 => (
      Some(!Filter::eq("g", "d") & Filter::lt("n", 50)),
      "g!=d and n<50",
    ),
    4 => (
      Some(Filter::gte("n", 90) | Filter::eq("g", "b")),
      "n>=90 or g=b",
    ),
    5 => (None, "ids"),
    _ => (None, "none"),
  };
  let ids = (desc == "ids").then(|| {
    (0..20 + rng.below(60))
      .map(|_| rng.below(nkeys()))
      .collect::<BTreeSet<u64>>()
  });
  let desc = if desc == "none" {
    String::new()
  } else {
    desc.into()
  };
  QFilter { payload, ids, desc }
}

impl QFilter {
  fn passes_all(&self, k: u64, v: u64) -> bool {
    if self.desc.is_empty() {
      return true;
    }
    self.passes(k, v)
  }

  fn apply(&self, mut q: Query) -> Query {
    if let Some(f) = &self.payload {
      q = q.filter(f.clone());
    }
    if let Some(ids) = &self.ids {
      q = q.id_filter(IdFilter::ids(ids.iter().map(|&k| id_of(k))));
    }
    q
  }
}

fn schema(coll: usize) -> Schema {
  let v = if coll == 0 {
    VectorField::flat(DIM, Metric::L2)
  } else {
    VectorField::hnsw(DIM, Metric::L2)
      .quantization(Quantization::Sq8)
      .index(muninn::IndexKind::hnsw(8, 64))
  };
  Schema::vector(v)
    .text_fields(["body"])
    .filterable(FieldSpec::keyword("g"))
    .filterable(FieldSpec::integer("n"))
}

fn tokens(text: &str) -> BTreeSet<&str> {
  text.split(' ').collect()
}

// ---------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------

/// Statistics a cycle reports.
#[derive(Default)]
struct Stats {
  writes: AtomicU64,
  deletes: AtomicU64,
  gets: AtomicU64,
  searches: AtomicU64,
  /// HNSW recall: true neighbours found / expected, over checks.
  graph_found: AtomicU64,
  graph_expected: AtomicU64,
}

fn version_of(hit: &SearchHit, what: &str) -> (u64, u64) {
  let p = hit
    .payload
    .as_ref()
    .unwrap_or_else(|| panic!("{what}: hit without payload"));
  let k = p["k"].as_u64().unwrap();
  let v = p["v"].as_u64().unwrap();
  assert_eq!(key_of(&hit.id), k, "{what}: id does not match payload");
  (k, v)
}

/// Checks one hit against the version window of its key.
fn check_hit(
  hit: &SearchHit,
  before: &[u64],
  after: &[u64],
  f: &QFilter,
  what: &str,
) -> (u64, u64) {
  let (k, v) = version_of(hit, what);
  let i = k as usize;
  assert!(
    before[i] <= v && v <= after[i],
    "{what}: key {k} at version {v}, allowed {}..={}",
    before[i],
    after[i]
  );
  assert!(live_at(k, v), "{what}: key {k} version {v} is a delete");
  assert_eq!(
    hit.payload.as_ref().unwrap(),
    &payload_of(k, v),
    "{what}: payload of key {k}"
  );
  assert!(
    f.passes_all(k, v),
    "{what}: key {k} fails filter {}",
    f.desc
  );
  (k, v)
}

/// Keys that held one live version for the whole search.
fn stable(before: &[u64], after: &[u64]) -> Vec<(u64, u64)> {
  (0..nkeys())
    .filter(|&k| {
      let (b, a) = (before[k as usize], after[k as usize]);
      b == a && live_at(k, b)
    })
    .map(|k| (k, before[k as usize]))
    .collect()
}

fn check_sorted(hits: &[SearchHit], what: &str) {
  let mut seen = BTreeSet::new();
  for w in hits.windows(2) {
    assert!(w[0].score >= w[1].score, "{what}: hits out of order");
  }
  for h in hits {
    assert!(seen.insert(key_of(&h.id)), "{what}: duplicate {:?}", h.id);
  }
}

struct Ctx<'a> {
  c: &'a Collection,
  coll: usize,
  keys: &'a Keys,
  stats: &'a Stats,
  /// Readers tolerate errors (a failpoint stopped the collection).
  tolerant: bool,
}

impl Ctx<'_> {
  fn search(&self, q: &Query, what: &str) -> Option<Vec<SearchHit>> {
    self.stats.searches.fetch_add(1, SeqCst);
    match self.c.search(q) {
      Ok(h) => Some(h),
      Err(e) if self.tolerant => {
        let _ = e;
        None
      }
      Err(e) => panic!("{what}: search failed: {e}"),
    }
  }

  fn check_get(&self, rng: &mut Rng) {
    let k = rng.below(nkeys());
    let before = self.keys.acked[k as usize].load(SeqCst);
    self.stats.gets.fetch_add(1, SeqCst);
    let got = match self.c.get(&id_of(k)) {
      Ok(g) => g,
      Err(_) if self.tolerant => return,
      Err(e) => panic!("get failed: {e}"),
    };
    let after = self.keys.issued[k as usize].load(SeqCst);
    let ok = (before..=after).any(|v| match &got {
      None => !live_at(k, v),
      Some(d) => live_at(k, v) && d == &doc_of(k, v),
    });
    assert!(
      ok,
      "get key {k}: {got:?} matches no version {before}..={after}"
    );
  }

  fn check_vector(&self, rng: &mut Rng) {
    let q: Vec<f32> = (0..DIM).map(|_| rng.below(9) as f32 - 4.0).collect();
    let k = 1 + rng.below(25) as usize;
    let f = random_filter(rng);
    let before = self.keys.acked_snapshot();
    let query = f.apply(Query::vector(q.clone()).k(k).with_payload(true));
    let Some(hits) = self.search(&query, "vector") else {
      return;
    };
    let after = self.keys.issued_snapshot();
    let what = format!("{} vector k={k} filter {:?}", COLLS[self.coll], f.desc);
    check_sorted(&hits, &what);
    let mut found = BTreeSet::new();
    for hit in &hits {
      let (key, v) = check_hit(hit, &before, &after, &f, &what);
      let want = l2_score(&q, key, v);
      assert!(
        (hit.score - want).abs() <= 1e-3,
        "{what}: key {key} scored {} but is {want}",
        hit.score
      );
      assert_eq!(hit.vector_score, Some(hit.score), "{what}: vector_score");
      found.insert(key);
    }
    let cands: Vec<(u64, f32)> = stable(&before, &after)
      .into_iter()
      .filter(|&(key, v)| f.passes_all(key, v))
      .map(|(key, v)| (key, l2_score(&q, key, v)))
      .collect();
    let exact = self.coll == 0;
    if exact || f.desc.is_empty() {
      assert!(
        hits.len() >= k.min(cands.len()),
        "{what}: {} hits, {} unchanged documents match",
        hits.len(),
        cands.len()
      );
    }
    // Unchanged documents that must be in the results: strictly better
    // than the last hit, or any if fewer than k came back.
    let bar = if hits.len() == k {
      hits.last().map_or(f32::INFINITY, |h| h.score)
    } else {
      f32::NEG_INFINITY
    };
    let must: Vec<u64> =
      cands.iter().filter(|c| c.1 > bar).map(|c| c.0).collect();
    let missed: Vec<u64> = must
      .iter()
      .copied()
      .filter(|m| !found.contains(m))
      .collect();
    if exact {
      assert!(missed.is_empty(), "{what}: missed {missed:?}");
    } else {
      let found = (must.len() - missed.len()) as u64;
      self.stats.graph_found.fetch_add(found, SeqCst);
      self
        .stats
        .graph_expected
        .fetch_add(must.len() as u64, SeqCst);
    }
  }

  fn check_text(&self, rng: &mut Rng, hybrid: bool) {
    let words: Vec<&str> = (0..1 + rng.below(3))
      .map(|_| WORDS[rng.below(WORDS.len() as u64) as usize])
      .collect();
    let qtext = words.join(" ");
    let k = 1 + rng.below(25) as usize;
    let f = random_filter(rng);
    let qv: Vec<f32> = (0..DIM).map(|_| rng.below(9) as f32 - 4.0).collect();
    let before = self.keys.acked_snapshot();
    let base = if hybrid {
      let fusion = if rng.chance(0.5) {
        Fusion::Rrf { k: 60 }
      } else {
        Fusion::Weighted {
          vector: 0.4,
          text: 0.6,
        }
      };
      Query::hybrid(qv.clone(), qtext.clone()).fusion(fusion)
    } else {
      Query::text(qtext.clone())
    };
    let query = f.apply(base.k(k).with_payload(true));
    let what = format!(
      "{} {} {qtext:?} k={k} filter {:?}",
      COLLS[self.coll],
      if hybrid { "hybrid" } else { "text" },
      f.desc
    );
    let Some(hits) = self.search(&query, &what) else {
      return;
    };
    let after = self.keys.issued_snapshot();
    check_sorted(&hits, &what);
    let qwords: BTreeSet<&str> = words.iter().copied().collect();
    for hit in &hits {
      let (key, v) = check_hit(hit, &before, &after, &f, &what);
      let text = text_of(key, v);
      let has_word = !tokens(&text).is_disjoint(&qwords);
      match hit.text_score {
        Some(s) => {
          assert!(has_word, "{what}: key {key} has no query word: {text}");
          assert!(s > 0.0, "{what}: text score {s}");
        }
        None => assert!(hybrid, "{what}: text hit without text score"),
      }
      match hit.vector_score {
        Some(s) => {
          assert!(hybrid, "{what}: text hit with a vector score");
          let want = l2_score(&qv, key, v);
          assert!((s - want).abs() <= 1e-3, "{what}: vector score {s}");
        }
        None => assert!(hit.text_score.is_some(), "{what}: no score"),
      }
    }
    if !hybrid {
      let matching = stable(&before, &after)
        .into_iter()
        .filter(|&(key, v)| {
          f.passes_all(key, v) && !tokens(&text_of(key, v)).is_disjoint(&qwords)
        })
        .count();
      assert!(
        hits.len() >= k.min(matching),
        "{what}: {} hits, {matching} unchanged documents match",
        hits.len()
      );
    }
  }
}

/// Live documents per the model, for quiescent checks.
fn model_live(state: &[u64]) -> Vec<(u64, u64)> {
  (0..nkeys())
    .filter(|&k| live_at(k, state[k as usize]))
    .map(|k| (k, state[k as usize]))
    .collect()
}

/// With no writes running: every key holds `state`, and exact searches
/// equal brute force over the model.
fn check_quiescent(c: &Collection, coll: usize, state: &[u64], rng: &mut Rng) {
  let name = COLLS[coll];
  for k in 0..nkeys() {
    let got = c.get(&id_of(k)).unwrap();
    let v = state[k as usize];
    let want = live_at(k, v).then(|| doc_of(k, v));
    assert_eq!(got, want, "{name}: key {k} should be at version {v}");
  }
  let live = model_live(state);
  let st = c.stats().unwrap();
  assert_eq!(
    st.live_docs,
    live.len() as u64,
    "{name}: live document count"
  );
  for _ in 0..20 {
    let q: Vec<f32> = (0..DIM).map(|_| rng.below(9) as f32 - 4.0).collect();
    let k = 1 + rng.below(30) as usize;
    let f = random_filter(rng);
    let hits = c
      .search(&f.apply(Query::vector(q.clone()).k(k).with_payload(true)))
      .unwrap();
    let mut want: Vec<f32> = live
      .iter()
      .filter(|&&(key, v)| f.passes_all(key, v))
      .map(|&(key, v)| l2_score(&q, key, v))
      .collect();
    want.sort_by(|a, b| b.total_cmp(a));
    want.truncate(k);
    let got: Vec<f32> = hits.iter().map(|h| h.score).collect();
    if coll == 0 {
      assert_eq!(got, want, "{name}: quiescent search, filter {:?}", f.desc);
    } else if f.desc.is_empty() {
      assert_eq!(got.len(), want.len(), "{name}: quiescent hit count");
    }
    for h in &hits {
      check_hit(h, state, state, &f, name);
    }
  }
}

// ---------------------------------------------------------------------
// Workload
// ---------------------------------------------------------------------

/// Logs operations of a child process so the parent knows, after
/// killing it, what was started and what was acknowledged.
struct OpLog(Mutex<std::fs::File>);

impl OpLog {
  fn line(&self, s: &str) {
    // One write per line, unbuffered: what reached the OS survives the
    // kill.
    let mut f = self.0.lock().unwrap();
    f.write_all(s.as_bytes()).unwrap();
  }
}

struct Writer<'a> {
  db_colls: &'a [Collection],
  keys: &'a [Keys],
  stats: &'a Stats,
  oplog: Option<&'a OpLog>,
  pending: &'a Mutex<Vec<Pending>>,
  /// A failpoint may stop the collection: errors end the writer instead
  /// of the test.
  tolerant: bool,
}

impl Writer<'_> {
  /// One batch on keys owned by writer `w`. Returns false after an error
  /// (the batch is then pending and this writer stops).
  fn step(&self, w: u64, rng: &mut Rng, batch_no: &mut u64) -> bool {
    let coll = rng.below(COLLS.len() as u64) as usize;
    let keys = &self.keys[coll];
    let big = rng.chance(0.1);
    let n = 1 + rng.below(if big { 60 } else { 12 });
    let mut chosen = BTreeSet::new();
    for _ in 0..n {
      chosen.insert(w * kpw() + rng.below(kpw()));
    }
    let mut ups = Vec::new();
    let mut dels = Vec::new();
    for &k in &chosen {
      let v = keys.issued[k as usize].load(SeqCst) + 1;
      if is_delete(k, v) {
        dels.push((k, v));
      } else {
        ups.push((k, v));
      }
    }
    for (batch, is_del) in [(ups, false), (dels, true)] {
      if batch.is_empty() {
        continue;
      }
      *batch_no += 1;
      let tag = format!("{w}.{batch_no}");
      if let Some(log) = self.oplog {
        let ks: Vec<String> =
          batch.iter().map(|(k, v)| format!("{k}:{v}")).collect();
        log.line(&format!("I {tag} {coll} {}\n", ks.join(",")));
      }
      for &(k, v) in &batch {
        keys.issued[k as usize].store(v, SeqCst);
      }
      let c = &self.db_colls[coll];
      let r = if is_del {
        let ids: Vec<Id> = batch.iter().map(|&(k, _)| id_of(k)).collect();
        c.delete(&ids)
      } else {
        let docs: Vec<Document> =
          batch.iter().map(|&(k, v)| doc_of(k, v)).collect();
        c.upsert(&docs)
      };
      match r {
        Ok(()) => {
          for &(k, v) in &batch {
            keys.acked[k as usize].store(v, SeqCst);
          }
          if let Some(log) = self.oplog {
            log.line(&format!("A {tag}\n"));
          }
          let ctr = if is_del {
            &self.stats.deletes
          } else {
            &self.stats.writes
          };
          ctr.fetch_add(batch.len() as u64, SeqCst);
        }
        Err(e) => {
          assert!(self.tolerant, "write failed: {e}");
          self
            .pending
            .lock()
            .unwrap()
            .push(Pending { coll, keys: batch });
          return false;
        }
      }
    }
    true
  }
}

/// Random options for a cycle.
fn random_options(rng: &mut Rng) -> Options {
  let durability = match rng.below(3) {
    0 => Durability::SyncEachWrite,
    1 => Durability::SyncBatch {
      max_delay: Duration::from_millis(5),
    },
    _ => Durability::NoSync,
  };
  Options::default()
    .durability(durability)
    .memtable_max_docs([40, 150, 600][rng.below(3) as usize])
    .hnsw_min_docs(64)
    .merge_idle_delay(Duration::from_millis(
      [0, 20, 300][rng.below(3) as usize],
    ))
    .auto_compact(rng.chance(0.8))
    .merge_factor(2 + rng.below(3) as usize)
    .max_merge_docs([200, 5000][rng.below(2) as usize])
    .wal_segment_size([16 << 10, 1 << 20][rng.below(2) as usize])
}

const CRASH_POINTS: [Failpoint; 4] = [
  Failpoint::AfterSegmentWrite,
  Failpoint::AfterManifestCommit,
  Failpoint::AfterCompactionWrite,
  Failpoint::AfterCompactionCommit,
];

fn open_colls(db: &Database) -> Vec<Collection> {
  COLLS
    .iter()
    .enumerate()
    .map(|(i, name)| match db.collection(name) {
      Ok(c) => c,
      Err(_) => db.create_collection(name, schema(i)).unwrap(),
    })
    .collect()
}

/// Runs writers, readers and a maintenance thread for `dur`.
#[allow(clippy::too_many_arguments)]
fn run_workload(
  colls: &[Collection],
  keys: &[Keys],
  stats: &Stats,
  pending: &Mutex<Vec<Pending>>,
  oplog: Option<&OpLog>,
  seed: u64,
  dur: Duration,
  readers: usize,
  tolerant: bool,
) {
  let stop = AtomicBool::new(false);
  let deadline = Instant::now() + dur;
  std::thread::scope(|s| {
    for w in 0..WRITERS {
      let writer = Writer {
        db_colls: colls,
        keys,
        stats,
        oplog,
        pending,
        tolerant,
      };
      let stop = &stop;
      s.spawn(move || {
        let mut rng = Rng::new(seed ^ ((w + 1) * 7919));
        let mut batch_no = 0;
        while !stop.load(SeqCst) && Instant::now() < deadline {
          if !writer.step(w, &mut rng, &mut batch_no) {
            break;
          }
        }
      });
    }
    for r in 0..readers {
      let stop = &stop;
      s.spawn(move || {
        let mut rng = Rng::new(seed ^ ((r as u64 + 100) * 104_729));
        while !stop.load(SeqCst) && Instant::now() < deadline {
          let coll = rng.below(COLLS.len() as u64) as usize;
          let ctx = Ctx {
            c: &colls[coll],
            coll,
            keys: &keys[coll],
            stats,
            tolerant,
          };
          match rng.below(10) {
            0..=1 => ctx.check_get(&mut rng),
            2..=5 => ctx.check_vector(&mut rng),
            6..=7 => ctx.check_text(&mut rng, false),
            _ => ctx.check_text(&mut rng, true),
          }
        }
      });
    }
    let stop = &stop;
    s.spawn(move || {
      let mut rng = Rng::new(seed ^ 0xabcdef);
      while !stop.load(SeqCst) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50 + rng.below(400)));
        let c = &colls[rng.below(COLLS.len() as u64) as usize];
        let r = match rng.below(4) {
          0 => c.compact(),
          1 => c.stats().map(|_| ()),
          _ => c.flush(),
        };
        if let Err(e) = r {
          assert!(tolerant, "maintenance failed: {e}");
        }
      }
    });
    std::thread::sleep(dur);
    stop.store(true, SeqCst);
  });
}

/// Resolves pending batches after a reopen: each must be entirely at
/// its new version or entirely at the old one. Updates `keys` so that
/// acked == issued == what the database holds.
fn resolve(colls: &[Collection], keys: &[Keys], pending: &[Pending]) {
  for p in pending {
    let c = &colls[p.coll];
    let mut applied = Vec::new();
    for &(k, v) in &p.keys {
      let got = c.get(&id_of(k)).unwrap();
      let new = match &got {
        None => !live_at(k, v),
        Some(d) => live_at(k, v) && *d == doc_of(k, v),
      };
      let old_v = keys[p.coll].acked[k as usize].load(SeqCst);
      let old = match &got {
        None => !live_at(k, old_v),
        Some(d) => live_at(k, old_v) && *d == doc_of(k, old_v),
      };
      assert!(
        new || old,
        "key {k}: {got:?} is neither version {old_v} nor {v}"
      );
      // Both can hold (a delete of a deleted key): neutral.
      if new != old {
        applied.push(new);
      }
    }
    assert!(
      applied.iter().all(|&a| a) || applied.iter().all(|&a| !a),
      "batch {p:?} was applied in part: {applied:?}"
    );
    let done = applied.first().copied().unwrap_or(true);
    for &(k, v) in &p.keys {
      let ks = &keys[p.coll];
      if done {
        ks.acked[k as usize].store(v, SeqCst);
      } else {
        let a = ks.acked[k as usize].load(SeqCst);
        ks.issued[k as usize].store(a, SeqCst);
      }
    }
  }
}

fn check_all_quiescent(colls: &[Collection], keys: &[Keys], rng: &mut Rng) {
  for (i, c) in colls.iter().enumerate() {
    let a = keys[i].acked_snapshot();
    let is = keys[i].issued_snapshot();
    let diff: Vec<(usize, u64, u64)> = (0..a.len())
      .filter(|&k| a[k] != is[k])
      .map(|k| (k, a[k], is[k]))
      .collect();
    assert!(diff.is_empty(), "{}: unresolved writes {diff:?}", COLLS[i]);
    check_quiescent(c, i, &a, rng);
  }
}

fn state_path(dir: &Path) -> PathBuf {
  dir.join("soak-state.json")
}

fn save_state(dir: &Path, keys: &[Keys], seed: u64, opts_seed: u64) {
  let s = json!({
    "seed": seed,
    "opts_seed": opts_seed,
    "acked": keys.iter().map(|k| k.acked_snapshot()).collect::<Vec<_>>(),
  });
  std::fs::write(state_path(dir), s.to_string()).unwrap();
}

/// The child: runs writers (and readers) against the database until it
/// is killed, logging every write to `ops.log`.
#[test]
#[ignore = "run by the soak test as a child process"]
fn soak_child() {
  let Ok(dir) = std::env::var(CHILD_ENV) else {
    return;
  };
  let dir = PathBuf::from(dir);
  let s: Value =
    serde_json::from_slice(&std::fs::read(state_path(&dir)).unwrap()).unwrap();
  let seed = s["seed"].as_u64().unwrap();
  let mut orng = Rng::new(s["opts_seed"].as_u64().unwrap());
  let keys: Vec<Keys> = s["acked"]
    .as_array()
    .unwrap()
    .iter()
    .map(|a| {
      let v: Vec<u64> = a
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
      Keys::new(&v)
    })
    .collect();
  let db = Database::open(dir.join("db"), random_options(&mut orng)).unwrap();
  let colls = open_colls(&db);
  let log = OpLog(Mutex::new(
    std::fs::OpenOptions::new()
      .create(true)
      .append(true)
      .open(dir.join("ops.log"))
      .unwrap(),
  ));
  log.line("S\n");
  let stats = Stats::default();
  let pending = Mutex::new(Vec::new());
  run_workload(
    &colls,
    &keys,
    &stats,
    &pending,
    Some(&log),
    seed,
    Duration::from_secs(600),
    1,
    false,
  );
}

/// Reads a killed child's log into the model: acknowledged batches move
/// `acked`, started ones become pending.
fn read_oplog(dir: &Path, keys: &[Keys]) -> (Vec<Pending>, bool) {
  let text = std::fs::read_to_string(dir.join("ops.log")).unwrap_or_default();
  let started = text.starts_with("S\n");
  let mut open: HashMap<String, Pending> = HashMap::new();
  let lines: Vec<&str> = text.lines().collect();
  for (i, line) in lines.iter().enumerate() {
    // The last line may be torn by the kill: ignore it unless complete.
    if i == lines.len() - 1 && !text.ends_with('\n') {
      break;
    }
    let parts: Vec<&str> = line.split(' ').collect();
    match parts[0] {
      "I" => {
        let coll: usize = parts[2].parse().unwrap();
        let ks: Vec<(u64, u64)> = parts[3]
          .split(',')
          .map(|kv| {
            let (k, v) = kv.split_once(':').unwrap();
            (k.parse().unwrap(), v.parse().unwrap())
          })
          .collect();
        open.insert(parts[1].to_string(), Pending { coll, keys: ks });
      }
      "A" => {
        let p = open.remove(parts[1]).unwrap();
        for (k, v) in p.keys {
          keys[p.coll].acked[k as usize].store(v, SeqCst);
          keys[p.coll].issued[k as usize].store(v, SeqCst);
        }
      }
      _ => {}
    }
  }
  let pending: Vec<Pending> = open.into_values().collect();
  for p in &pending {
    for &(k, v) in &p.keys {
      keys[p.coll].issued[k as usize].store(v, SeqCst);
    }
  }
  (pending, started)
}

/// How a cycle ends.
#[derive(Debug, Clone, Copy)]
enum End {
  Clean,
  Failpoint(Failpoint),
  KillChild,
}

fn run_soak(total: Duration) {
  let seed = std::env::var("MUNINN_SOAK_SEED")
    .ok()
    .and_then(|s| s.parse().ok())
    .unwrap_or_else(|| {
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
    });
  println!("soak: seed {seed} (MUNINN_SOAK_SEED), {total:?}");
  let mut rng = Rng::new(seed);
  let tmp = TestDir::new("soak");
  let dbdir = tmp.path().join("db");
  let zero = vec![0u64; nkeys() as usize];
  let keys: Vec<Keys> = COLLS.iter().map(|_| Keys::new(&zero)).collect();
  let start = Instant::now();
  let mut cycle = 0u64;
  let mut totals = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
  let child_ok = std::env::current_exe().is_ok();
  while start.elapsed() < total || cycle < 3 {
    cycle += 1;
    let opts_seed = rng.next_u64();
    let mut orng = Rng::new(opts_seed);
    let mut opts = random_options(&mut orng);
    let end = match rng.below(10) {
      0..=2 => End::Failpoint(CRASH_POINTS[rng.below(4) as usize]),
      3..=4 if child_ok && cycle > 1 => End::KillChild,
      _ => End::Clean,
    };
    let left = total.saturating_sub(start.elapsed());
    let dur = Duration::from_millis(300 + rng.below(4000))
      .min(left.max(Duration::from_millis(300)));
    let stats = Stats::default();
    let pending: Vec<Pending>;
    match end {
      End::KillChild => {
        save_state(tmp.path(), &keys, rng.next_u64(), opts_seed);
        let _ = std::fs::remove_file(tmp.path().join("ops.log"));
        let mut child =
          std::process::Command::new(std::env::current_exe().unwrap())
            .args(["soak_child", "--exact", "--ignored", "--nocapture"])
            .env(CHILD_ENV, tmp.path())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        // Wait for the child to open the database, then let it write.
        let t0 = Instant::now();
        let log = tmp.path().join("ops.log");
        while !std::fs::read(&log).is_ok_and(|b| b.starts_with(b"S\n"))
          && t0.elapsed() < Duration::from_secs(60)
        {
          std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(dur);
        child.kill().unwrap();
        let status = child.wait().unwrap();
        let (p, started) = read_oplog(tmp.path(), &keys);
        let log = std::fs::read_to_string(tmp.path().join("ops.log"))
          .unwrap_or_default();
        let acks = log.lines().filter(|l| l.starts_with("A ")).count();
        stats.writes.fetch_add(acks as u64, SeqCst);
        assert!(started, "child never started (exit {status:?})");
        pending = p;
      }
      End::Clean | End::Failpoint(_) => {
        if let End::Failpoint(f) = end {
          opts = opts.failpoint(Some(f));
        }
        let tolerant = matches!(end, End::Failpoint(_));
        let db = Database::open(&dbdir, opts.clone()).unwrap();
        let colls = open_colls(&db);
        let pend = Mutex::new(Vec::new());
        run_workload(
          &colls,
          &keys,
          &stats,
          &pend,
          None,
          rng.next_u64(),
          dur,
          3,
          tolerant,
        );
        pending = pend.into_inner().unwrap();
        if pending.is_empty() && !tolerant {
          check_all_quiescent(&colls, &keys, &mut rng);
        }
        drop(colls);
        drop(db);
      }
    }
    // Reopen (no failpoint) and check recovery.
    let ro = random_options(&mut orng).failpoint(None);
    let db = Database::open(&dbdir, ro).unwrap();
    assert!(
      db.open_failures().is_empty(),
      "cycle {cycle}: collections failed to open: {:?}",
      db.open_failures()
    );
    let colls = open_colls(&db);
    resolve(&colls, &keys, &pending);
    check_all_quiescent(&colls, &keys, &mut rng);
    let segs = colls[1].stats().unwrap().segments;
    let graphs = segs.iter().filter(|s| s.vector_index == "hnsw").count();
    drop(colls);
    drop(db);
    let found = stats.graph_found.load(SeqCst);
    let expected = stats.graph_expected.load(SeqCst);
    totals.0 += stats.writes.load(SeqCst);
    totals.1 += stats.deletes.load(SeqCst);
    totals.2 += stats.searches.load(SeqCst);
    totals.3 += stats.gets.load(SeqCst);
    totals.4 += found;
    totals.5 += expected;
    println!(
      "soak cycle {cycle} ({end:?}, {dur:?}, {:?}): {} docs (child: \
       batches) written, {} \
       deleted, {} searches, {} gets, {} pending; HNSW recall {}/{}; \
       graph collection: {} segments, {graphs} with HNSW",
      opts.durability,
      stats.writes.load(SeqCst),
      stats.deletes.load(SeqCst),
      stats.searches.load(SeqCst),
      stats.gets.load(SeqCst),
      pending.len(),
      found,
      expected,
      segs.len(),
    );
  }
  let recall = if totals.5 == 0 {
    1.0
  } else {
    totals.4 as f64 / totals.5 as f64
  };
  println!(
    "soak done: {cycle} cycles in {:?}, {} docs written, {} deleted, {} \
     searches, {} gets, HNSW recall {recall:.4} over unchanged documents",
    start.elapsed(),
    totals.0,
    totals.1,
    totals.2,
    totals.3
  );
  assert!(recall >= 0.9, "HNSW recall {recall} too low");
}

fn soak_secs(default: u64) -> Duration {
  Duration::from_secs(
    std::env::var("MUNINN_SOAK_SECS")
      .ok()
      .and_then(|s| s.parse().ok())
      .unwrap_or(default),
  )
}

#[test]
fn soak_short() {
  run_soak(soak_secs(8));
}

#[test]
#[ignore = "long: set MUNINN_SOAK_SECS (default 3600)"]
fn soak_long() {
  run_soak(soak_secs(3600));
}
