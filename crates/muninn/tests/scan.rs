//! Scans: write order against a model, paging with cursors while the
//! collection changes, and writers not held up by a running scan.

mod common;

use std::collections::HashSet;
use std::time::Duration;

use common::{Rng, TestDir};
use muninn::{
  Collection, Database, Document, Durability, FieldSpec, Filter, Id, Metric,
  Options, ScanCursor, Schema, VectorField,
};
use serde_json::json;

fn schema() -> Schema {
  Schema::vector(VectorField::flat(2, Metric::L2))
    .text_fields(["body"])
    .filterable(FieldSpec::keyword("t"))
}

fn doc(id: u64, version: u64) -> Document {
  let t = if (id + version).is_multiple_of(3) {
    "a"
  } else {
    "b"
  };
  Document::new(id)
    .vector(vec![id as f32, version as f32])
    .text("body", format!("doc {id} version {version}"))
    .payload(json!({ "t": t, "version": version }))
}

fn all(c: &Collection, f: Option<&Filter>) -> Vec<Document> {
  c.scan(f)
    .unwrap()
    .collect::<muninn::Result<Vec<_>>>()
    .unwrap()
}

/// Every page of a paged scan, concatenated.
fn paged(c: &Collection, f: Option<&Filter>, limit: usize) -> Vec<Document> {
  let mut out = Vec::new();
  let mut cursor: Option<ScanCursor> = None;
  loop {
    let page = c.scan_page(f, cursor.as_ref(), limit).unwrap();
    assert!(page.documents.len() <= limit);
    out.extend(page.documents);
    match page.next {
      // Cursors survive their text form, as the HTTP API hands them out.
      Some(n) => cursor = Some(n.to_string().parse().unwrap()),
      None => return out,
    }
  }
}

/// `v` without later repeats of an entry.
fn first_seen(v: &[(Id, u64)]) -> Vec<(Id, u64)> {
  let mut seen = HashSet::new();
  v.iter()
    .filter(|e| seen.insert((*e).clone()))
    .cloned()
    .collect()
}

/// The model: (id, generation) of every live document, in write order.
fn expect(model: &[(u64, u64)], f: Option<&str>) -> Vec<(Id, u64)> {
  model
    .iter()
    .filter(|(id, g)| {
      f.is_none_or(|t| {
        (if (id + g).is_multiple_of(3) { "a" } else { "b" }) == t
      })
    })
    .map(|&(id, g)| (Id::from(id), g))
    .collect()
}

fn got(docs: &[Document]) -> Vec<(Id, u64)> {
  docs
    .iter()
    .map(|d| (d.id.clone(), d.payload["version"].as_u64().unwrap()))
    .collect()
}

/// Random upserts, deletes, combined writes, flushes and merges; after
/// each step, a scan and a paged scan (random page sizes) return exactly
/// the model's live documents in write order, whole documents included.
#[test]
fn scans_match_a_model_of_write_order() {
  for seed in 0..4u64 {
    let dir = TestDir::new("scan-model");
    let opts = Options::default()
      .durability(Durability::NoSync)
      .memtable_max_docs(7)
      .merge_factor(2)
      .auto_compact(seed % 2 == 0);
    let db = Database::open(dir.path(), opts.clone()).unwrap();
    let mut c = db.create_collection("c", schema()).unwrap();
    let mut rng = Rng::new(seed);
    let mut model: Vec<(u64, u64)> = Vec::new();
    let mut version = 0u64;
    let mut db = Some(db);
    for step in 0..120 {
      version += 1;
      let put = |model: &mut Vec<(u64, u64)>, id: u64, version: u64| {
        model.retain(|e| e.0 != id);
        model.push((id, version));
      };
      match rng.below(10) {
        0..=4 => {
          let n = 1 + rng.below(4);
          let docs: Vec<Document> =
            (0..n).map(|_| doc(rng.below(30), version)).collect();
          c.upsert(&docs).unwrap();
          for d in &docs {
            let Id::U64(id) = d.id else { unreachable!() };
            put(&mut model, id, version);
          }
        }
        5 => {
          let ids: Vec<u64> = (0..2).map(|_| rng.below(30)).collect();
          c.delete(&ids.iter().map(|&i| Id::from(i)).collect::<Vec<_>>())
            .unwrap();
          model.retain(|e| !ids.contains(&e.0));
        }
        6 | 7 => {
          let del: Vec<u64> = (0..2).map(|_| rng.below(30)).collect();
          let docs: Vec<Document> =
            (0..2).map(|_| doc(rng.below(30), version)).collect();
          c.write(&docs, &del.iter().map(|&i| Id::from(i)).collect::<Vec<_>>())
            .unwrap();
          model.retain(|e| !del.contains(&e.0));
          for d in &docs {
            let Id::U64(id) = d.id else { unreachable!() };
            put(&mut model, id, version);
          }
        }
        8 => c.flush().unwrap(),
        _ => {
          if rng.chance(0.3) {
            c.compact().unwrap();
          } else if rng.chance(0.3) {
            // Reopen: the log is replayed into new memtables.
            drop(c);
            drop(db.take());
            let d = Database::open(dir.path(), opts.clone()).unwrap();
            c = d.collection("c").unwrap();
            db = Some(d);
          }
        }
      }
      let want = expect(&model, None);
      let full = all(&c, None);
      assert_eq!(got(&full), want, "seed {seed} step {step}");
      for d in &full {
        let Id::U64(id) = d.id else { unreachable!() };
        let g = d.payload["version"].as_u64().unwrap();
        assert_eq!(*d, doc(id, g), "seed {seed} step {step}");
      }
      let limit = 1 + rng.below(9) as usize;
      // With background merging on, a merge may land between two pages;
      // the next page then restarts at the merged part (repeats, never
      // skips; see `pages_repeat_after_merges_but_never_skip`). Only
      // without it are pages exact. CI on Windows, where the worker is
      // slower, hit such a merge at seed 0 step 98.
      let pages = got(&paged(&c, None, limit));
      if opts.auto_compact {
        assert_eq!(first_seen(&pages), want, "seed {seed} step {step}");
      } else {
        assert_eq!(pages, want, "seed {seed} step {step}");
      }
      let f = Filter::eq("t", "a");
      assert_eq!(
        got(&all(&c, Some(&f))),
        expect(&model, Some("a")),
        "seed {seed} step {step}"
      );
      let pages = got(&paged(&c, Some(&f), limit));
      let want = expect(&model, Some("a"));
      if opts.auto_compact {
        assert_eq!(first_seen(&pages), want, "seed {seed} step {step}");
      } else {
        assert_eq!(pages, want, "seed {seed} step {step}");
      }
    }
    drop(db);
  }
}

/// Pages of an unchanged collection with a flush or a compaction (a
/// merge of everything) between pages, and background merging off so
/// these are the only changes: every live document comes, in write order counting each
/// at its first appearance, and a document that comes again has come
/// before (a page after a merge restarts at the merged part). This is the
/// interleaving CI on Windows met in `scans_match_a_model_of_write_order`
/// (a background merge between pages), made deterministic.
#[test]
fn pages_repeat_after_merges_but_never_skip() {
  let mut repeats = 0;
  for seed in 0..40u64 {
    let dir = TestDir::new("scan-merge-pages");
    let db = Database::open(
      dir.path(),
      Options::default()
        .durability(Durability::NoSync)
        .memtable_max_docs(1_000_000)
        .merge_factor(2)
        .auto_compact(false),
    )
    .unwrap();
    let c = db.create_collection("c", schema()).unwrap();
    let mut rng = Rng::new(seed);
    let mut model: Vec<(u64, u64)> = Vec::new();
    // A history of segments with replacements and deletes, and a tail in
    // memory.
    for version in 1..=(3 + rng.below(6)) {
      for _ in 0..(1 + rng.below(12)) {
        let id = rng.below(40);
        c.upsert(&[doc(id, version)]).unwrap();
        model.retain(|e| e.0 != id);
        model.push((id, version));
      }
      if rng.chance(0.3) {
        let id = rng.below(40);
        c.delete(&[Id::from(id)]).unwrap();
        model.retain(|e| e.0 != id);
      }
      if rng.chance(0.8) {
        c.flush().unwrap();
      }
    }
    let want = expect(&model, None);
    let limit = 1 + rng.below(5) as usize;
    let mut out: Vec<(Id, u64)> = Vec::new();
    let mut cursor: Option<ScanCursor> = None;
    loop {
      let page = c.scan_page(None, cursor.as_ref(), limit).unwrap();
      out.extend(got(&page.documents));
      let Some(next) = page.next else { break };
      cursor = Some(next);
      match rng.below(3) {
        0 => c.flush().unwrap(),
        1 => c.compact().unwrap(),
        _ => {}
      }
      assert!(out.len() < 100 * (want.len() + 1), "seed {seed}: no end");
    }
    let mut seen = HashSet::new();
    for e in &out {
      if !seen.insert(e.clone()) {
        repeats += 1;
      }
    }
    assert_eq!(first_seen(&out), want, "seed {seed}");
  }
  // The interleaving is real: repeats happened.
  assert!(repeats > 0);
}

/// Paging while the collection changes between pages, with flushes,
/// merges and a reopen in between: no document that stayed live and
/// unchanged during the whole scan is missed, every document that was
/// replaced during the scan comes with its newest version at the end,
/// and deleted ones never come after their delete. Without flushes,
/// merges and reopens no document comes twice.
#[test]
fn paging_survives_writes_flushes_merges_and_reopens() {
  for (seed, churn) in [(1u64, false), (2, true), (3, true), (4, true)] {
    let dir = TestDir::new("scan-paging");
    let opts = Options::default()
      .durability(Durability::NoSync)
      .memtable_max_docs(10)
      .merge_factor(2)
      .auto_compact(false);
    let mut db = Database::open(dir.path(), opts.clone()).unwrap();
    let mut c = db.create_collection("c", schema()).unwrap();
    let mut rng = Rng::new(seed);
    for id in 0..100u64 {
      c.upsert(&[doc(id, 0)]).unwrap();
      if churn && id % 25 == 24 {
        c.flush().unwrap();
      }
    }
    let mut touched: HashSet<u64> = HashSet::new();
    let mut deleted: HashSet<u64> = HashSet::new();
    let mut seen: Vec<(u64, u64)> = Vec::new();
    let mut cursor: Option<ScanCursor> = None;
    let mut version = 0;
    let mut pages = 0u32;
    loop {
      let page = c.scan_page(None, cursor.as_ref(), 7).unwrap();
      for d in &page.documents {
        let Id::U64(id) = d.id else { unreachable!() };
        assert!(!deleted.contains(&id), "seed {seed}: deleted {id} came");
        seen.push((id, d.payload["version"].as_u64().unwrap()));
      }
      let Some(next) = page.next else { break };
      cursor = Some(next);
      pages += 1;
      assert!(pages < 200, "seed {seed}: the scan does not end");
      // Change something between pages; new ids and rewrites go to the
      // end, so the scan reaches them as long as the writes stop.
      if pages < 20 {
        version += 1;
        let id = rng.below(100);
        if rng.chance(0.2) && !touched.contains(&id) {
          c.delete(&[Id::from(id)]).unwrap();
          deleted.insert(id);
        } else if !deleted.contains(&id) {
          c.upsert(&[doc(id, version)]).unwrap();
        }
        touched.insert(id);
        if churn {
          match rng.below(6) {
            0 => c.flush().unwrap(),
            1 => c.compact().unwrap(),
            2 if pages.is_multiple_of(5) => {
              drop(c);
              drop(db);
              db = Database::open(dir.path(), opts.clone()).unwrap();
              c = db.collection("c").unwrap();
            }
            _ => {}
          }
        }
      }
    }
    let ids: HashSet<u64> = seen.iter().map(|e| e.0).collect();
    for id in 0..100u64 {
      if !deleted.contains(&id) {
        assert!(ids.contains(&id), "seed {seed}: {id} was skipped");
      }
    }
    // The newest version of every rewritten document came.
    for d in all(&c, None) {
      let Id::U64(id) = d.id else { unreachable!() };
      let g = d.payload["version"].as_u64().unwrap();
      assert!(seen.contains(&(id, g)), "seed {seed}: {id}@{g} missing");
    }
    if !churn {
      // Each version at most once.
      let mut v = seen.clone();
      v.sort();
      v.dedup();
      assert_eq!(v.len(), seen.len(), "seed {seed}: a version came twice");
      // Unchanged documents exactly once.
      for id in (0..100u64).filter(|i| !touched.contains(i)) {
        assert_eq!(seen.iter().filter(|e| e.0 == id).count(), 1);
      }
    }
  }
}

/// A scan reads a snapshot: writes made while it runs are not seen, and
/// a cursor taken at its end continues with them.
#[test]
fn a_scan_reads_one_snapshot_and_its_cursor_continues() {
  let dir = TestDir::new("scan-snapshot");
  let db = Database::open(
    dir.path(),
    Options::default().memtable_max_docs(5).auto_compact(false),
  )
  .unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  for id in 0..12u64 {
    c.upsert(&[doc(id, 0)]).unwrap();
  }
  let mut s = c.scan(None).unwrap();
  let first: Vec<Id> = s.by_ref().take(3).map(|d| d.unwrap().id).collect();
  assert_eq!(first, [0u64, 1, 2].map(Id::from));
  c.upsert(&[doc(1, 1), doc(50, 1)]).unwrap();
  c.delete(&[Id::from(7u64)]).unwrap();
  c.flush().unwrap();
  c.compact().unwrap();
  let rest: Vec<Id> = s.by_ref().map(|d| d.unwrap().id).collect();
  assert_eq!(rest, (3..12u64).map(Id::from).collect::<Vec<_>>());
  // The scan's cursor is at the end of its snapshot; continuing from it
  // on the current state brings what was written since. The compaction
  // merged everything, so the scan restarts at the merged segment and
  // repeats documents, but skips none.
  let more: Vec<Id> = c
    .scan_from(None, &s.cursor())
    .unwrap()
    .map(|d| d.unwrap().id)
    .collect();
  assert!(
    more.ends_with(&[Id::from(1u64), Id::from(50u64)]),
    "{more:?}"
  );
  assert!(!more.contains(&Id::from(7u64)));
  // Without a merge in between, a cursor continues exactly.
  let mut s = c.scan(None).unwrap();
  let n = s.by_ref().count();
  assert_eq!(n, 12);
  c.upsert(&[doc(60, 2)]).unwrap();
  let more: Vec<Id> = c
    .scan_from(None, &s.cursor())
    .unwrap()
    .map(|d| d.unwrap().id)
    .collect();
  assert_eq!(more, [Id::from(60u64)]);
  // Bad cursors and filters are refused.
  assert!("1.s.x.0.0".parse::<ScanCursor>().is_err());
  assert!(c.scan(Some(&Filter::eq("undeclared", "x"))).is_err());
  let p = c.scan_page(None, None, 0).unwrap();
  assert!(p.documents.is_empty());
  assert!(p.next.is_some());
}

/// A scan held open never holds up writers: it keeps a snapshot, not a
/// lock. Segments are read without one, and memtables in pieces of 64
/// documents, each under the read lock only while its records are copied
/// (see `scan_does_not_build_documents_under_the_memtable_lock` in
/// `scan.rs` for the build of a piece). Before, a scan held every
/// memtable's read lock while it built all documents of the collection.
///
/// Writes run on another thread while the scan rests in a segment and then
/// in the middle of a piece of the active memtable; each must finish
/// (`HANG` only tells a writer that waits for the scan, which would wait
/// forever, from one that is merely slow). This test used to compare the
/// slowest upsert while scans ran with the slowest of a short idle run,
/// and failed on loaded machines whenever the operating system held up
/// the write of the log (a busy disk) during the much longer scanning
/// part: stalls that had nothing to do with the scan.
#[test]
fn writers_are_not_held_up_by_a_running_scan() {
  const HANG: Duration = Duration::from_secs(60);
  let dir = TestDir::new("scan-writers");
  let db = Database::open(
    dir.path(),
    Options::default()
      .durability(Durability::NoSync)
      .auto_compact(false),
  )
  .unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  let load = |ids: std::ops::Range<u64>| {
    let docs: Vec<Document> = ids.map(|i| doc(i, 0)).collect();
    c.upsert(&docs).unwrap();
  };
  // 1000 documents in a segment, 1000 in the active memtable.
  load(0..1000);
  c.flush().unwrap();
  load(1000..2000);
  // Runs `f` on another thread and waits for it, failing if it hangs.
  let write = |what: &str, f: Box<dyn FnOnce(&Collection) + Send>| {
    let (tx, rx) = std::sync::mpsc::channel();
    let c = c.clone();
    std::thread::spawn(move || {
      f(&c);
      let _ = tx.send(());
    });
    assert!(
      rx.recv_timeout(HANG).is_ok(),
      "{what} waited {HANG:?} for a scan held open"
    );
  };
  let mut s = c.scan(None).unwrap();
  let mut seen: Vec<Id> = Vec::new();
  let mut take = |s: &mut muninn::Scan, n: usize| {
    seen.extend(s.by_ref().take(n).map(|d| d.unwrap().id));
  };
  take(&mut s, 500);
  write(
    "an upsert while the scan rests in a segment",
    Box::new(|c| c.upsert(&[doc(5000, 0), doc(10, 1)]).unwrap()),
  );
  write(
    "a delete while the scan rests in a segment",
    Box::new(|c| c.delete(&[Id::from(900u64)]).unwrap()),
  );
  // Into the memtable, halfway through a piece of 64.
  take(&mut s, 500 + 64 * 3 + 32);
  write(
    "an upsert while the scan rests in the memtable",
    Box::new(|c| c.upsert(&[doc(5001, 0), doc(1500, 1)]).unwrap()),
  );
  write(
    "a write while the scan rests in the memtable",
    Box::new(|c| {
      c.write(&[doc(5002, 0)], &[Id::from(1900u64)]).unwrap();
    }),
  );
  // A flush freezes the memtable the scan is reading and writes it out.
  write(
    "a flush while the scan rests in the memtable",
    Box::new(|c| c.flush().unwrap()),
  );
  take(&mut s, usize::MAX);
  // The scan returned its snapshot: none of the writes made meanwhile.
  let want: Vec<Id> = (0..2000u64).map(Id::from).collect();
  assert_eq!(seen, want);
  drop(s);
  // The writes all happened.
  let now: HashSet<Id> = all(&c, None).into_iter().map(|d| d.id).collect();
  assert_eq!(now.len(), 2000 + 3 - 2);
  for id in [5000u64, 5001, 5002] {
    assert!(now.contains(&Id::from(id)), "{id}");
  }
  for id in [900u64, 1900] {
    assert!(!now.contains(&Id::from(id)), "{id}");
  }
}
