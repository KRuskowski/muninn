//! `muninn::check`: finds deliberately damaged files of every kind,
//! accepts what a crash normally leaves, agrees with what opening the
//! database would do, and changes nothing.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::{TestDir, copy_dir, files_with_prefix};
use muninn::{
  CheckReport, Database, Document, FieldSpec, INCOMPLETE_MARKER, Id, Metric,
  Options, Schema, VectorField,
};
use serde_json::json;

const DIM: usize = 4;

fn opts() -> Options {
  Options {
    memtable_max_docs: 1_000_000,
    hnsw_min_docs: 30,
    wal_segment_size: 1024,
    ..Options::default()
  }
  .auto_compact(false)
}

fn doc(id: u64) -> Document {
  let x = id as f32;
  Document::new(id)
    .vector(vec![x.sin(), x.cos(), (x * 0.1).sin(), 1.0])
    .text("body", format!("document {id}"))
    .payload(json!({"n": id}))
}

/// A database with two segments (HNSW and flat), persisted deletes, and
/// documents only in the log spread over several log files, closed as a
/// crash leaves it (nothing flushed at the end). Returns its directory.
fn build(dir: &Path) -> PathBuf {
  let db_dir = dir.join("db");
  let db = Database::open(&db_dir, opts()).unwrap();
  let c = db
    .create_collection(
      "c",
      Schema::vector(VectorField::hnsw(DIM, Metric::L2))
        .with_text_fields(["body"])
        .with_filterable(FieldSpec::integer("n")),
    )
    .unwrap();
  c.upsert(&(0..60).map(doc).collect::<Vec<_>>()).unwrap();
  c.flush().unwrap();
  c.upsert(&(60..70).map(doc).collect::<Vec<_>>()).unwrap();
  c.delete(&[Id::U64(3), Id::U64(4)]).unwrap();
  c.flush().unwrap();
  for i in 70..130 {
    c.upsert(&[doc(i)]).unwrap();
  }
  db_dir
}

fn coll(db: &Path) -> PathBuf {
  db.join("collections").join("c")
}

/// The newest manifest's file with this extension.
fn file_ending(db: &Path, ext: &str) -> PathBuf {
  let mut v: Vec<PathBuf> = files_with_prefix(&coll(db), "seg-")
    .into_iter()
    .filter(|p| p.to_str().unwrap().ends_with(ext))
    .collect();
  v.sort();
  v.pop().unwrap_or_else(|| panic!("no *{ext} file"))
}

fn flip(p: &Path, at: usize) {
  let mut b = std::fs::read(p).unwrap();
  let at = at.min(b.len() - 1);
  b[at] ^= 0x10;
  std::fs::write(p, b).unwrap();
}

fn wal_files(db: &Path) -> Vec<PathBuf> {
  files_with_prefix(&coll(db).join("wal"), "0")
}

/// Every file under `dir` with its contents.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
  let mut out = BTreeMap::new();
  let mut stack = vec![dir.to_path_buf()];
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
}

fn problems(r: &CheckReport) -> String {
  r.all_problems().join("\n")
}

/// Whether opening (a copy of) `db` refuses collection `c`.
fn open_refuses(db: &Path, scratch: &Path) -> bool {
  let copy = scratch.join("open-copy");
  let _ = std::fs::remove_dir_all(&copy);
  copy_dir(db, &copy);
  let d = Database::open(&copy, opts()).unwrap();
  let refused = d.open_failures().iter().any(|(n, _)| n == "c");
  drop(d);
  let _ = std::fs::remove_dir_all(&copy);
  refused
}

#[test]
fn a_healthy_database_after_a_crash_passes() {
  let dir = TestDir::new("check-clean");
  let db = build(dir.path());
  let r = muninn::check(&db).unwrap();
  assert!(r.is_ok(), "{}", problems(&r));
  let c = &r.collections[0];
  assert_eq!(c.name, "c");
  assert_eq!(c.segments, 2);
  assert_eq!(c.documents, 68);
  assert_eq!(c.log_records, 60);
  assert_eq!(c.last_lsn, c.checkpoint_lsn + 60);
  assert!(c.files_verified >= 10, "{c:?}");
  assert!(wal_files(&db).len() > 1, "log should span several files");
  assert!(c.notes.is_empty(), "{:?}", c.notes);
}

#[test]
fn flipped_bytes_in_every_kind_of_file_are_found() {
  for ext in [".vec", ".t0", ".docs", ".ids", ".pidx", ".tomb"] {
    let dir = TestDir::new("check-flip");
    let db = build(dir.path());
    let f = file_ending(&db, ext);
    // Inside the data, past the 64-byte header: only the checksum can
    // tell (opening the database does not read it).
    let len = std::fs::metadata(&f).unwrap().len() as usize;
    flip(&f, 64 + (len - 128) / 2);
    let r = muninn::check(&db).unwrap();
    let name = f.file_name().unwrap().to_str().unwrap();
    assert!(!r.is_ok(), "{ext}: damage not found");
    assert!(
      problems(&r).contains(name),
      "{ext}: {name} not named in: {}",
      problems(&r)
    );
  }
}

#[test]
fn missing_and_unreadable_manifests_and_files_are_found() {
  let dir = TestDir::new("check-missing");
  let db = build(dir.path());
  let vec = file_ending(&db, ".vec");
  std::fs::remove_file(&vec).unwrap();
  let r = muninn::check(&db).unwrap();
  let p = problems(&r);
  assert!(p.contains("missing"), "{p}");
  assert!(
    p.contains(vec.file_name().unwrap().to_str().unwrap()),
    "{p}"
  );

  let dir = TestDir::new("check-manifest");
  let db = build(dir.path());
  let manifests = files_with_prefix(&coll(&db), "MANIFEST-");
  assert_eq!(manifests.len(), 2);
  flip(manifests.last().unwrap(), 200);
  let r = muninn::check(&db).unwrap();
  let p = problems(&r);
  assert!(p.contains("is damaged") && p.contains("falls back"), "{p}");
  for m in &manifests {
    std::fs::write(m, b"not a manifest").unwrap();
  }
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("no manifest is readable"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));
}

#[test]
fn log_damage_is_judged_as_opening_would() {
  // A torn last record: normal after a crash, a note only.
  let dir = TestDir::new("check-wal-torn");
  let db = build(dir.path());
  let last = wal_files(&db).pop().unwrap();
  let f = std::fs::OpenOptions::new().write(true).open(&last).unwrap();
  f.set_len(f.metadata().unwrap().len() - 5).unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(r.is_ok(), "{}", problems(&r));
  assert!(
    r.collections[0]
      .notes
      .iter()
      .any(|n| n.contains("partly written")),
    "{:?}",
    r.collections[0].notes
  );
  assert!(!open_refuses(&db, dir.path()));

  // Damage in the middle: the writes after it would be lost.
  let dir = TestDir::new("check-wal-middle");
  let db = build(dir.path());
  flip(&wal_files(&db)[0], 100);
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("damaged before its end"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));

  // A log file missing from the middle of the chain.
  let dir = TestDir::new("check-wal-gap");
  let db = build(dir.path());
  let files = wal_files(&db);
  assert!(files.len() >= 3);
  std::fs::remove_file(&files[1]).unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(!r.is_ok());
  assert!(open_refuses(&db, dir.path()));

  // The first log file after the checkpoint missing.
  let dir = TestDir::new("check-wal-head");
  let db = build(dir.path());
  std::fs::remove_file(&wal_files(&db)[0]).unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("lacks records"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));

  // The whole log missing.
  let dir = TestDir::new("check-wal-dir");
  let db = build(dir.path());
  std::fs::remove_dir_all(coll(&db).join("wal")).unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("directory wal is missing"), "{r:?}");
}

/// A record with a valid checksum that is not a muninn write (a bug, or
/// a file from elsewhere) makes opening fail; check says so.
#[test]
fn undecodable_log_records_are_found() {
  let dir = TestDir::new("check-wal-garbage");
  let db = build(dir.path());
  let wal = muninn::store::Wal::open(
    &coll(&db).join("wal"),
    muninn::store::WalOptions::default(),
  )
  .unwrap();
  wal.append(b"\x07 not a muninn record").unwrap();
  wal.close().unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("cannot be decoded"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));
}

/// Checking changes nothing, even where opening would repair (cut the
/// log, write a damage marker, delete leftovers).
#[test]
fn check_changes_nothing() {
  let dir = TestDir::new("check-readonly");
  let db = build(dir.path());
  flip(&wal_files(&db)[0], 100);
  let c = coll(&db);
  std::fs::write(c.join("seg-0000000099.vec"), b"leftover").unwrap();
  std::fs::write(c.join("MANIFEST-1.2.3.tmp"), b"tmp").unwrap();
  let before = snapshot(&db);
  let r = muninn::check(&db).unwrap();
  assert!(!r.is_ok());
  assert!(r.collections[0].notes.len() >= 2, "{r:?}");
  assert_eq!(snapshot(&db), before, "check changed files");
  // Opening the same directory does change it (it records the damage).
  drop(Database::open(&db, opts()).unwrap());
  assert_ne!(snapshot(&db), before);
}

#[test]
fn running_unfinished_and_foreign_directories() {
  let dir = TestDir::new("check-states");
  let db = build(dir.path());
  {
    let open = Database::open(&db, opts()).unwrap();
    let e = muninn::check(&db).unwrap_err();
    assert!(e.to_string().contains("running muninn"), "{e}");
    drop(open);
  }
  assert!(muninn::check(&db).unwrap().is_ok());
  std::fs::write(db.join(INCOMPLETE_MARKER), b"").unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(r.problems[0].contains("unfinished"), "{r:?}");
  std::fs::remove_file(db.join(INCOMPLETE_MARKER)).unwrap();

  let foreign = dir.path().join("foreign");
  std::fs::create_dir(&foreign).unwrap();
  let r = muninn::check(&foreign).unwrap();
  assert!(r.problems[0].contains("not a muninn database"), "{r:?}");
  assert!(muninn::check(dir.path().join("absent")).is_err());
}
