//! Online backup and restore: a backup holds every acknowledged write and
//! whole batches only, while writes, flushes and merges continue; a crash
//! during a backup leaves the source intact and the target refused; the
//! backup and the source never share a file that either would change.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use common::{Rng, TestDir, files_with_prefix};
use muninn::{
  BACKUP_INFO, BackupHold, BackupOptions, Collection, Database, Document,
  Error, Failpoint, FieldSpec, INCOMPLETE_MARKER, Id, Metric, Options, Query,
  Schema, VectorField,
};
use serde_json::json;

const DIM: usize = 4;

fn schema() -> Schema {
  Schema::vector(VectorField::hnsw(DIM, Metric::L2))
    .text_fields(["body"])
    .filterable(FieldSpec::integer("v"))
}

fn doc(id: u64, v: u64) -> Document {
  let x = id as f32;
  Document::new(id)
    .vector(vec![x.sin(), x.cos(), (x * 0.1).sin(), v as f32])
    .text("body", format!("doc {id} version {v}"))
    .payload(json!({"v": v}))
}

fn opts() -> Options {
  Options::default()
    .memtable_max_docs(40)
    .hnsw_min_docs(30)
    .merge_factor(2)
    .merge_idle_delay(Duration::from_millis(5))
}

/// id -> version.
type State = BTreeMap<u64, u64>;

fn version(c: &Collection, id: u64) -> Option<u64> {
  c.get(&Id::U64(id))
    .unwrap()
    .map(|d| d.payload["v"].as_u64().unwrap())
}

/// Checks `c` holds exactly `want`: by id, by count, and by a search over
/// everything (no duplicates, no extras), filtered on the payload too.
fn verify(c: &Collection, want: &State, ctx: &str) {
  for (id, v) in want {
    assert_eq!(version(c, *id), Some(*v), "{ctx}: doc {id}");
  }
  assert_eq!(c.stats().unwrap().live_docs, want.len() as u64, "{ctx}");
  let hits = c
    .search(&Query::vector(vec![0.0; DIM]).k(want.len() + 10).ef(500))
    .unwrap();
  assert_eq!(hits.len(), want.len(), "{ctx}: search count");
  let text = c.search(&Query::text("doc").k(want.len() + 10)).unwrap();
  assert_eq!(text.len(), want.len(), "{ctx}: text search count");
}

/// Fills a collection with segments (with and without graphs), deletes,
/// replaced documents and documents only in the log. Leaves no
/// background flush pending (with `memtable_max_docs` 40).
fn fill(c: &Collection) -> State {
  let mut want = State::new();
  let mut rng = Rng::new(7);
  for b in 0..12u64 {
    let docs: Vec<Document> = (0..20).map(|i| doc(b * 20 + i, b)).collect();
    c.upsert(&docs).unwrap();
    for d in &docs {
      let Id::U64(id) = d.id else { unreachable!() };
      want.insert(id, b);
    }
  }
  // Quiet from here on: no memtable fills up, so no flush runs in the
  // background unless asked for.
  c.flush().unwrap();
  for _ in 0..30 {
    let id = rng.below(240);
    c.upsert(&[doc(id, 100)]).unwrap();
    want.insert(id, 100);
  }
  let gone: Vec<Id> = (0..10).map(|i| Id::U64(i * 7)).collect();
  c.delete(&gone).unwrap();
  for i in 0..10 {
    want.remove(&(i * 7));
  }
  want
}

/// Every file under `dir` with its size and modification time.
fn listing(dir: &Path) -> BTreeMap<PathBuf, (u64, std::time::SystemTime)> {
  let mut out = BTreeMap::new();
  let mut stack = vec![dir.to_path_buf()];
  while let Some(d) = stack.pop() {
    for e in std::fs::read_dir(&d).unwrap() {
      let e = e.unwrap();
      let m = e.metadata().unwrap();
      if m.is_dir() {
        stack.push(e.path());
      } else {
        out.insert(e.path(), (m.len(), m.modified().unwrap()));
      }
    }
  }
  out
}

#[test]
fn backup_restores_every_document_and_leaves_the_source_alone() {
  let dir = TestDir::new("backup-roundtrip");
  let src = dir.path().join("src");
  let o = opts().auto_compact(false);
  let db = Database::open(&src, o.clone()).unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  let want = fill(&c);
  let st = c.stats().unwrap();
  assert!(st.segments.len() >= 2 && st.memtable_docs > 0, "{st:?}");
  assert!(st.deleted_docs > 0);
  let other = db.create_collection("notes", Schema::text(["t"])).unwrap();
  other
    .upsert(&[Document::new("n1").text("t", "hello")])
    .unwrap();

  let before = listing(&src);
  let bk = dir.path().join("bk");
  let r = db.backup_to(&bk).unwrap();
  assert_eq!(listing(&src), before, "the backup changed the source");
  assert_eq!(r.path, bk);
  assert!(r.skipped.is_empty());
  let names: Vec<_> = r.collections.iter().map(|c| c.name.as_str()).collect();
  assert_eq!(names, ["c", "notes"]);
  let rc = &r.collections[0];
  assert_eq!(rc.last_lsn, st.last_lsn);
  assert_eq!(rc.checkpoint_lsn, st.checkpoint_lsn);
  assert_eq!(rc.segments, st.segments.len());
  // Same file system: segment files are hard-linked, the log is copied.
  #[cfg(unix)]
  assert!(rc.linked > 0 && rc.linked < rc.files, "{rc:?}");
  assert!(bk.join(BACKUP_INFO).is_file());
  assert!(!bk.join(INCOMPLETE_MARKER).exists());
  let info: serde_json::Value =
    serde_json::from_slice(&std::fs::read(bk.join(BACKUP_INFO)).unwrap())
      .unwrap();
  assert_eq!(info["collections"]["c"]["last_lsn"], rc.last_lsn);

  let report = muninn::check(&bk).unwrap();
  assert!(report.is_ok(), "{:?}", report.all_problems());

  // The source keeps working while the backup exists.
  c.upsert(&[doc(9999, 1)]).unwrap();

  // Restore by copying into a new directory...
  let restored = dir.path().join("restored");
  let rr = muninn::restore(&bk, &restored).unwrap();
  assert_eq!(rr.collections, 2);
  assert!(!restored.join(BACKUP_INFO).exists());
  assert!(muninn::check(&restored).unwrap().is_ok());
  {
    let db2 = Database::open(&restored, o.clone()).unwrap();
    verify(&db2.collection("c").unwrap(), &want, "restored");
    let n = db2.collection("notes").unwrap();
    assert!(n.get(&Id::from("n1")).unwrap().is_some());
  }
  // ... and by opening the backup itself.
  let db3 = Database::open(&bk, o).unwrap();
  verify(&db3.collection("c").unwrap(), &want, "backup opened");
}

/// The backup's log must be its own copy: opening a backup appends to and
/// may cut its log, and that must never reach the source (nor the other
/// way round). Segment files may be shared because neither side ever
/// changes one.
#[test]
fn backup_and_source_evolve_independently() {
  let dir = TestDir::new("backup-independent");
  let src = dir.path().join("src");
  let o = opts().auto_compact(false);
  let db = Database::open(&src, o.clone()).unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  let want = fill(&c);
  let bk = dir.path().join("bk");
  db.backup_to(&bk).unwrap();
  // Diverge both sides: new writes, a flush and a compaction each.
  c.upsert(&[doc(5000, 1)]).unwrap();
  c.compact().unwrap();
  let mut want_src = want.clone();
  want_src.insert(5000, 1);
  {
    let b = Database::open(&bk, o.clone()).unwrap();
    let bc = b.collection("c").unwrap();
    bc.upsert(&[doc(6000, 2)]).unwrap();
    bc.delete(&[Id::U64(1)]).unwrap();
    bc.compact().unwrap();
    bc.upsert(&[doc(6001, 2)]).unwrap();
  }
  drop(c);
  drop(db);
  let db = Database::open(&src, o.clone()).unwrap();
  verify(&db.collection("c").unwrap(), &want_src, "source");
  let mut want_bk = want.clone();
  want_bk.insert(6000, 2);
  want_bk.insert(6001, 2);
  want_bk.remove(&1);
  let b = Database::open(&bk, o).unwrap();
  verify(&b.collection("c").unwrap(), &want_bk, "backup");
}

/// One writer's operations: op `n` (from 1) deletes two ids every fifth
/// time, else writes three ids with version `n`. Returns the ids, and
/// whether they are deleted.
fn op_ids(t: u64, n: u64) -> (Vec<u64>, bool) {
  let id = |k: u64| t * 1000 + k % 40;
  if n.is_multiple_of(5) {
    (vec![id(n + 5), id(n + 20)], true)
  } else {
    (vec![id(n), id(n + 13), id(n + 27)], false)
  }
}

/// Applies writer `t`'s operation `n` to `s`.
fn apply(t: u64, n: u64, s: &mut State) {
  let (ids, delete) = op_ids(t, n);
  for id in ids {
    if delete {
      s.remove(&id);
    } else {
      s.insert(id, n);
    }
  }
}

/// The smallest `k` in `lo..=hi` such that writer `t`'s first `k`
/// operations leave exactly `got`.
fn prefix_of(t: u64, got: &State, lo: u64, hi: u64) -> Option<u64> {
  let mut s = State::new();
  for k in 0..=hi {
    if k > 0 {
      apply(t, k, &mut s);
    }
    if k >= lo && s == *got {
      return Some(k);
    }
  }
  None
}

/// Writes of `t` found in `c`.
fn observed(c: &Collection, t: u64) -> State {
  (0..40)
    .filter_map(|k| version(c, t * 1000 + k).map(|v| (t * 1000 + k, v)))
    .collect()
}

/// Backups taken while four writers write, the memtable flushes every
/// few batches and merges run: each backup holds, per writer, exactly the
/// state after some prefix of its operations (batches whole, in order,
/// none missing), and that prefix covers every operation acknowledged
/// before the backup began.
#[test]
fn backups_under_concurrent_writes_hold_acknowledged_prefixes() {
  const WRITERS: u64 = 4;
  let dir = TestDir::new("backup-concurrent");
  let src = dir.path().join("src");
  let db = Arc::new(Database::open(&src, opts()).unwrap());
  let c = db.create_collection("c", schema()).unwrap();
  let acked: Arc<Vec<AtomicU64>> =
    Arc::new((0..WRITERS).map(|_| AtomicU64::new(0)).collect());
  let stop = Arc::new(AtomicBool::new(false));
  let writers: Vec<_> = (0..WRITERS)
    .map(|t| {
      let (c, acked, stop) = (c.clone(), acked.clone(), stop.clone());
      std::thread::spawn(move || {
        let mut n = 0;
        while !stop.load(Ordering::Relaxed) {
          n += 1;
          let (ids, delete) = op_ids(t, n);
          if delete {
            let ids: Vec<Id> = ids.into_iter().map(Id::U64).collect();
            c.delete(&ids).unwrap();
          } else {
            let docs: Vec<Document> =
              ids.into_iter().map(|id| doc(id, n)).collect();
            c.upsert(&docs).unwrap();
          }
          acked[t as usize].store(n, Ordering::Release);
        }
      })
    })
    .collect();
  // Driven by progress, not by time: before each backup, wait until
  // every writer has written since the last one, and flush once more
  // (besides the flushes full memtables trigger), so each backup runs
  // against segments, tombstones and a log that changed since the last,
  // however fast or slow the machine is.
  let progress = |since: &[u64]| {
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    loop {
      let now: Vec<u64> =
        acked.iter().map(|a| a.load(Ordering::Acquire)).collect();
      if now.iter().zip(since).all(|(n, s)| n > s) {
        return now;
      }
      assert!(
        std::time::Instant::now() < deadline,
        "writers made no progress"
      );
      std::thread::sleep(Duration::from_millis(1));
    }
  };
  let mut backups = Vec::new();
  let mut seen = vec![0; WRITERS as usize];
  for i in 0..6 {
    seen = progress(&seen);
    c.flush().unwrap();
    seen = progress(&seen);
    let before: Vec<u64> =
      acked.iter().map(|a| a.load(Ordering::Acquire)).collect();
    let bk = dir.path().join(format!("bk{i}"));
    db.backup_to(&bk).unwrap();
    backups.push((bk, before));
  }
  stop.store(true, Ordering::Relaxed);
  for w in writers {
    w.join().unwrap();
  }
  // At least the six explicit ones (each had new writes to flush).
  let flushes = c.metrics().unwrap().flushes;
  assert!(flushes >= 6, "only {flushes} flushes ran during the test");
  let last: Vec<u64> =
    acked.iter().map(|a| a.load(Ordering::Acquire)).collect();
  for (bk, before) in &backups {
    let report = muninn::check(bk).unwrap();
    assert!(
      report.is_ok(),
      "{}: {:?}",
      bk.display(),
      report.all_problems()
    );
    let b = Database::open(bk, opts()).unwrap();
    let bc = b.collection("c").unwrap();
    for t in 0..WRITERS {
      let got = observed(&bc, t);
      let lo = before[t as usize];
      let hit = prefix_of(t, &got, lo, last[t as usize]);
      assert!(
        hit.is_some(),
        "{}: writer {t} holds no prefix of at least {lo} operations: {got:?}",
        bk.display()
      );
    }
  }
}

/// Files a flush and a merge make obsolete while a backup copies are kept
/// until it is done: a merge deletes the merged segments and a flush
/// truncates the log, both while the backup is held after it pinned its
/// files and took its log snapshot, before it copies anything. Without
/// the pin the backup fails (files gone) or misses log records. The hold
/// makes the order certain however slow the machine or its disk is.
#[test]
fn flush_and_merge_during_a_backup_keep_its_files() {
  let dir = TestDir::new("backup-pins");
  let src = dir.path().join("src");
  let hold = BackupHold::new();
  let o = opts().auto_compact(false).backup_hold(Some(hold.clone()));
  let db = Arc::new(Database::open(&src, o).unwrap());
  let c = db.create_collection("c", schema()).unwrap();
  let want = fill(&c);
  let segs_before = c.stats().unwrap().segments.len();
  assert!(segs_before >= 2);
  let cdir = src.join("collections").join("c");
  let old_seg_files = files_with_prefix(&cdir, "seg-");
  let bk = dir.path().join("bk");
  let backup = {
    let (db, bk) = (db.clone(), bk.clone());
    std::thread::spawn(move || db.backup_to(&bk))
  };
  // Release the backup however this test ends, so the thread finishes.
  struct Release(BackupHold);
  impl Drop for Release {
    fn drop(&mut self) {
      self.0.release();
    }
  }
  let release = Release(hold.clone());
  assert!(
    hold.wait_held(1, Duration::from_secs(60)),
    "the backup never reached its hold"
  );
  // The backup has pinned and taken its log snapshot: write, flush (which
  // truncates the log), merge everything (which deletes the merged
  // segments once it committed twice). All of it is done when compact
  // returns; the backup then copies the log it needs, or fails.
  c.upsert(&[doc(7000, 1)]).unwrap();
  c.compact().unwrap();
  assert_eq!(c.stats().unwrap().segments.len(), 1);
  let kept = files_with_prefix(&cdir, "seg-");
  assert!(
    old_seg_files.iter().all(|f| kept.contains(f)),
    "a segment the backup pinned was deleted: {kept:?}"
  );
  drop(release);
  let r = backup.join().unwrap().expect("backup failed");
  // The merge really deleted the old segments in the source, after the
  // backup released them (the next tidy runs at the next flush).
  c.upsert(&[doc(7001, 1)]).unwrap();
  c.flush().unwrap();
  let now = files_with_prefix(&cdir, "seg-");
  assert!(
    old_seg_files.iter().all(|f| !now.contains(f)),
    "old segment files survived: {now:?}"
  );
  assert_eq!(r.collections[0].segments, segs_before);
  let report = muninn::check(&bk).unwrap();
  assert!(report.is_ok(), "{:?}", report.all_problems());
  // The backup holds what was acknowledged before its snapshot, nothing
  // written after it (doc 7000).
  let b = Database::open(&bk, opts()).unwrap();
  verify(&b.collection("c").unwrap(), &want, "backup");
}

/// A crash in the middle of a backup (after the first of two collections)
/// leaves a target that cannot be mistaken for a backup: opening,
/// checking and restoring it all refuse. The source is untouched and
/// keeps working, also after a reopen.
#[test]
fn crash_during_backup_leaves_source_intact_and_target_refused() {
  let dir = TestDir::new("backup-crash");
  let src = dir.path().join("src");
  let o = opts()
    .auto_compact(false)
    .failpoint(Some(Failpoint::CrashDuringBackup));
  let db = Database::open(&src, o).unwrap();
  let a = db.create_collection("a", schema()).unwrap();
  let want = fill(&a);
  let b = db.create_collection("b", Schema::text(["t"])).unwrap();
  b.upsert(&[Document::new(1u64).text("t", "x")]).unwrap();
  let before = listing(&src);
  let bk = dir.path().join("bk");
  let err = db.backup_to(&bk).unwrap_err();
  assert!(err.to_string().contains("CrashDuringBackup"), "{err}");
  // The target: first collection complete, second missing, marker kept.
  assert!(bk.join(INCOMPLETE_MARKER).is_file());
  assert!(bk.join("collections").join("a").is_dir());
  assert!(!bk.join("collections").join("b").exists());
  assert!(!bk.join(BACKUP_INFO).exists());
  let e = Database::open(&bk, opts()).unwrap_err();
  assert!(
    matches!(&e, Error::Corrupt(m) if m.contains("unfinished backup")),
    "{e}"
  );
  let report = muninn::check(&bk).unwrap();
  assert!(!report.is_ok());
  assert!(report.problems[0].contains(INCOMPLETE_MARKER), "{report:?}");
  let e = muninn::restore(&bk, dir.path().join("r")).unwrap_err();
  assert!(e.to_string().contains("failed verification"), "{e}");
  assert!(!dir.path().join("r").exists());
  // The source: unchanged on disk, still serving, intact after reopen.
  assert_eq!(listing(&src), before);
  verify(&a, &want, "source after crashed backup");
  a.upsert(&[doc(8000, 3)]).unwrap();
  drop((a, b));
  drop(db);
  let db = Database::open(&src, opts()).unwrap();
  let mut want2 = want.clone();
  want2.insert(8000, 3);
  verify(&db.collection("a").unwrap(), &want2, "source reopened");
  drop(db);
  assert!(muninn::check(&src).unwrap().is_ok());
}

#[test]
fn targets_must_be_new_or_empty_and_outside_the_database() {
  let dir = TestDir::new("backup-targets");
  let src = dir.path().join("src");
  let db = Database::open(&src, opts().auto_compact(false)).unwrap();
  let c = db.create_collection("c", Schema::text(["t"])).unwrap();
  c.upsert(&[Document::new(1u64).text("t", "x")]).unwrap();

  let full = dir.path().join("full");
  std::fs::create_dir(&full).unwrap();
  std::fs::write(full.join("keep.txt"), "mine").unwrap();
  let e = db.backup_to(&full).unwrap_err();
  assert!(matches!(e, Error::AlreadyExists(_)), "{e}");
  assert_eq!(
    std::fs::read_to_string(full.join("keep.txt")).unwrap(),
    "mine"
  );

  for inside in [src.join("bk"), src.join("collections").join("bk")] {
    let e = db.backup_to(&inside).unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
    assert!(!inside.exists(), "{}", inside.display());
  }
  assert_eq!(db.list_collections().unwrap(), ["c"]);

  // An existing empty directory (a mount point, say) is fine.
  let empty = dir.path().join("empty");
  std::fs::create_dir(&empty).unwrap();
  db.backup_to(&empty).unwrap();
  assert!(muninn::check(&empty).unwrap().is_ok());

  // Copy mode links nothing; naming collections limits the backup.
  let copied = dir.path().join("copied");
  let r = db
    .backup_with(
      &copied,
      &BackupOptions::default()
        .copy(true)
        .collections(Some(vec!["c".into()])),
    )
    .unwrap();
  assert_eq!(r.collections.len(), 1);
  assert_eq!(r.collections[0].linked, 0);
  let e = db
    .backup_with(
      dir.path().join("nope"),
      &BackupOptions::default()
        .copy(false)
        .collections(Some(vec!["missing".into()])),
    )
    .unwrap_err();
  assert!(matches!(e, Error::NotFound(_)), "{e}");
  assert!(!dir.path().join("nope").exists());

  // Restores refuse targets that hold anything.
  let e = muninn::restore(&copied, &full).unwrap_err();
  assert!(matches!(e, Error::AlreadyExists(_)), "{e}");
}

#[test]
fn collection_backup_holds_only_that_collection() {
  let dir = TestDir::new("backup-collection");
  let db = Database::open(dir.path().join("src"), opts()).unwrap();
  let a = db.create_collection("a", schema()).unwrap();
  let want = fill(&a);
  db.create_collection("b", Schema::text(["t"])).unwrap();
  let bk = dir.path().join("bk");
  let r = a.backup_to(&bk).unwrap();
  assert_eq!(r.collections.len(), 1);
  let b = Database::open(&bk, opts()).unwrap();
  assert_eq!(b.list_collections().unwrap(), ["a"]);
  verify(&b.collection("a").unwrap(), &want, "collection backup");
}

/// A collection that could not be opened is reported, not silently
/// dropped, and does not stop the others from being backed up.
#[test]
fn unavailable_collections_are_skipped_and_reported() {
  let dir = TestDir::new("backup-unavailable");
  let src = dir.path().join("src");
  {
    let db = Database::open(&src, opts()).unwrap();
    for n in ["good", "bad"] {
      let c = db.create_collection(n, Schema::text(["t"])).unwrap();
      c.upsert(&[Document::new(1u64).text("t", "x")]).unwrap();
      c.flush().unwrap();
    }
  }
  let bad = src.join("collections").join("bad");
  for m in files_with_prefix(&bad, "MANIFEST-") {
    std::fs::write(m, b"garbage").unwrap();
  }
  let db = Database::open(&src, opts()).unwrap();
  let bk = dir.path().join("bk");
  let r = db.backup_to(&bk).unwrap();
  assert_eq!(r.collections.len(), 1);
  assert_eq!(r.skipped.len(), 1);
  assert_eq!(r.skipped[0].0, "bad");
  let b = Database::open(&bk, opts()).unwrap();
  assert_eq!(b.list_collections().unwrap(), ["good"]);
  assert!(b.open_failures().is_empty());
}

/// A collection dropped while a backup copies it is reported as skipped;
/// the backup of the others succeeds. (Its files vanish under the copy,
/// which must not fail the whole backup.)
#[test]
fn a_collection_dropped_during_the_backup_is_skipped() {
  let dir = TestDir::new("backup-drop");
  let o = opts()
    .auto_compact(false)
    .failpoint(Some(Failpoint::SlowBackup));
  let db = Arc::new(Database::open(dir.path().join("src"), o).unwrap());
  let keep = db.create_collection("a_keep", schema()).unwrap();
  let want = fill(&keep);
  let c = db.create_collection("c", schema()).unwrap();
  fill(&c);
  drop(c);
  let bk = dir.path().join("bk");
  let h = {
    let (db, bk) = (db.clone(), bk.clone());
    std::thread::spawn(move || db.backup_to(&bk))
  };
  // "a_keep" pauses 500 ms, then "c" pauses: drop "c" during its pause.
  std::thread::sleep(Duration::from_millis(700));
  db.drop_collection("c").unwrap();
  let r = h.join().unwrap().expect("backup failed");
  assert_eq!(r.collections.len(), 1, "{r:?}");
  assert_eq!(r.skipped.len(), 1, "{r:?}");
  assert_eq!(r.skipped[0].0, "c");
  assert!(r.skipped[0].1.contains("dropped"), "{r:?}");
  let report = muninn::check(&bk).unwrap();
  assert!(report.is_ok(), "{:?}", report.all_problems());
  let b = Database::open(&bk, opts()).unwrap();
  assert_eq!(b.list_collections().unwrap(), ["a_keep"]);
  verify(&b.collection("a_keep").unwrap(), &want, "kept");
}

/// Dropping a collection and creating a new one of the same name while a
/// backup copies the old one must not produce a backup that mixes the
/// old manifest with the new collection's files: the old one is
/// reported as dropped, and nothing of the new one appears.
#[test]
fn drop_and_recreate_during_a_backup_never_mixes_collections() {
  let dir = TestDir::new("backup-recreate");
  let o = opts()
    .auto_compact(false)
    .failpoint(Some(Failpoint::SlowBackup));
  let db = Arc::new(Database::open(dir.path().join("src"), o).unwrap());
  let c = db.create_collection("c", schema()).unwrap();
  for i in 1..=5 {
    c.upsert(&[doc(i, 1)]).unwrap();
  }
  drop(c);
  let bk = dir.path().join("bk");
  let h = {
    let (db, bk) = (db.clone(), bk.clone());
    std::thread::spawn(move || db.backup_to(&bk))
  };
  std::thread::sleep(Duration::from_millis(100));
  db.drop_collection("c").unwrap();
  let c2 = db.create_collection("c", schema()).unwrap();
  for i in 101..=110 {
    c2.upsert(&[doc(i, 2)]).unwrap();
  }
  let r = h.join().unwrap().expect("backup failed");
  assert!(r.collections.is_empty(), "{r:?}");
  assert_eq!(r.skipped.len(), 1, "{r:?}");
  assert!(!bk.join("collections").join("c").exists());
  let report = muninn::check(&bk).unwrap();
  assert!(report.is_ok(), "{:?}", report.all_problems());
  assert!(report.collections.is_empty());
}

/// An offline backup reads the source without changing a byte of it,
/// even where opening it would repair: a torn last log record stays, a
/// collection with damage in the middle of its log is skipped and left
/// as it is (opening would write WAL-DAMAGED and set files aside), and
/// the lock file is not rewritten. The backup recovers on its own copy.
#[test]
fn offline_backup_reads_only() {
  let dir = TestDir::new("backup-offline");
  let src = dir.path().join("src");
  let o = opts()
    .auto_compact(false)
    .wal_segment_size(1024)
    .memtable_max_docs(1_000_000);
  let mut want = State::new();
  {
    let db = Database::open(&src, o.clone()).unwrap();
    for name in ["damaged", "torn"] {
      let c = db.create_collection(name, schema()).unwrap();
      c.upsert(&(0..20).map(|i| doc(i, 1)).collect::<Vec<_>>())
        .unwrap();
      c.flush().unwrap();
      for i in 20..60 {
        c.upsert(&[doc(i, 2)]).unwrap();
      }
    }
    for i in 0..20 {
      want.insert(i, 1);
    }
    for i in 20..59 {
      want.insert(i, 2);
    }
  }
  let wal = |n: &str| {
    files_with_prefix(&src.join("collections").join(n).join("wal"), "0")
  };
  // Tear the last record of "torn" (doc 59), damage the first log file
  // of "damaged" in the middle of the log.
  let last = wal("torn").pop().unwrap();
  let f = std::fs::OpenOptions::new().write(true).open(&last).unwrap();
  f.set_len(f.metadata().unwrap().len() - 7).unwrap();
  drop(f);
  let first = wal("damaged")[0].clone();
  assert!(wal("damaged").len() > 2);
  let mut b = std::fs::read(&first).unwrap();
  b[60] ^= 0x55;
  std::fs::write(&first, b).unwrap();

  let bytes = |d: &Path| -> BTreeMap<PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![d.to_path_buf()];
    while let Some(d) = stack.pop() {
      for e in std::fs::read_dir(&d).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_dir() {
          stack.push(e.path());
        } else {
          out.insert(e.path(), std::fs::read(e.path()).unwrap());
        }
      }
    }
    out
  };
  let before = bytes(&src);
  let bk = dir.path().join("bk");
  let r = muninn::backup_offline(&src, &bk, &BackupOptions::default()).unwrap();
  assert_eq!(bytes(&src), before, "the offline backup changed the source");
  assert_eq!(r.collections.len(), 1, "{r:?}");
  assert_eq!(r.skipped.len(), 1);
  assert_eq!(r.skipped[0].0, "damaged");
  assert!(r.skipped[0].1.contains("damaged before its end"), "{r:?}");
  let rc = &r.collections[0];
  assert_eq!(rc.name, "torn");
  assert_eq!(rc.last_lsn, rc.checkpoint_lsn + 39);
  let report = muninn::check(&bk).unwrap();
  assert!(report.is_ok(), "{:?}", report.all_problems());
  let b = Database::open(&bk, opts()).unwrap();
  verify(&b.collection("torn").unwrap(), &want, "offline backup");
  drop(b);

  // A database someone has open is refused (back up through it).
  let db = Database::open(&src, o).unwrap();
  let e = muninn::backup_offline(
    &src,
    dir.path().join("bk2"),
    &BackupOptions::default(),
  )
  .unwrap_err();
  assert!(
    matches!(&e, Error::Io(io) if io.kind() == std::io::ErrorKind::WouldBlock),
    "{e}"
  );
  assert!(!dir.path().join("bk2").exists());
  drop(db);
}
