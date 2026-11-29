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
  Options::default()
    .memtable_max_docs(1_000_000)
    .hnsw_min_docs(30)
    .wal_segment_size(1024)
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
        .text_fields(["body"])
        .filterable(FieldSpec::integer("n")),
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

  // Damage below the checkpoint: the log after the last flush is put
  // back as it was before the flush, with its last record damaged. That
  // record was synced before the manifest named its checkpoint, so no
  // crash tears it: opening refuses. Before, check called it a partly
  // written record (a note), judging by the log's end raised to the
  // checkpoint.
  let dir = TestDir::new("check-wal-below-cp");
  let db = dir.path().join("db");
  {
    let d = Database::open(&db, opts()).unwrap();
    let c = d
      .create_collection(
        "c",
        Schema::vector(VectorField::hnsw(DIM, Metric::L2))
          .text_fields(["body"])
          .filterable(FieldSpec::integer("n")),
      )
      .unwrap();
    for i in 0..20 {
      c.upsert(&[doc(i)]).unwrap();
    }
    copy_dir(&coll(&db).join("wal"), &dir.path().join("saved-wal"));
    c.flush().unwrap();
  }
  std::fs::remove_dir_all(coll(&db).join("wal")).unwrap();
  copy_dir(&dir.path().join("saved-wal"), &coll(&db).join("wal"));
  let last = wal_files(&db).pop().unwrap();
  let len = std::fs::metadata(&last).unwrap().len() as usize;
  flip(&last, len - 3);
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("damaged before its end"), "{r:?}");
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
  // Format byte 0 is no format at all (a byte above the newest format
  // would be a record from a newer muninn instead).
  wal.append(b"\x00 not a muninn record").unwrap();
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

/// Rewrites a WAL segment header to format `version` with a valid
/// checksum: what a newer muninn would have written.
fn set_wal_version(p: &Path, version: u32) {
  let mut b = std::fs::read(p).unwrap();
  b[8..12].copy_from_slice(&version.to_le_bytes());
  let mut c = muninn::core::crc32c::Crc32c::new();
  c.update(&b[0..12]);
  c.update(&b[16..32]);
  b[12..16].copy_from_slice(&c.finish().to_le_bytes());
  std::fs::write(p, b).unwrap();
}

/// Rewrites the newest manifest with `edit` applied to its JSON, with a
/// valid checksum (as a newer muninn would write it).
fn rewrite_manifest(db: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
  use muninn::core::container::{Container, ContainerWriter, tag};
  use muninn::store::{MANIFEST_KIND, MANIFEST_VERSION};
  let m = files_with_prefix(&coll(db), "MANIFEST-").pop().unwrap();
  let bytes = std::fs::read(&m).unwrap();
  let c = Container::open(muninn::core::Region::copy_from(&bytes)).unwrap();
  let mut v: serde_json::Value =
    serde_json::from_slice(c.section(tag("json")).unwrap().bytes()).unwrap();
  edit(&mut v);
  let mut w =
    ContainerWriter::new(Vec::new(), MANIFEST_KIND, MANIFEST_VERSION).unwrap();
  w.section(tag("json"), &serde_json::to_vec_pretty(&v).unwrap())
    .unwrap();
  std::fs::write(&m, w.finish().unwrap()).unwrap();
}

/// Data from a newer muninn is reported as such and, like opening,
/// refused, never treated as damage to fall back from or repair: a log
/// segment of a newer format, a manifest key and a segment file role
/// this version does not know.
#[test]
fn data_from_a_newer_muninn_is_refused_like_opening() {
  let newer = |r: &CheckReport| {
    let p = problems(r);
    assert!(!r.is_ok(), "{r:?}");
    assert!(p.contains("newer muninn") && p.contains("refuses"), "{p}");
    assert!(!p.contains("falls back"), "{p}");
  };
  let dir = TestDir::new("check-newer-wal");
  let db = build(dir.path());
  set_wal_version(&wal_files(&db)[1], 2);
  newer(&muninn::check(&db).unwrap());
  assert!(open_refuses(&db, dir.path()));

  // A log record of a newer format (crafted: format 3): not damage.
  let dir = TestDir::new("check-newer-record");
  let db = build(dir.path());
  let wal = muninn::store::Wal::open(
    &coll(&db).join("wal"),
    muninn::store::WalOptions::default(),
  )
  .unwrap();
  wal.append(&[3, 1, 0]).unwrap();
  wal.close().unwrap();
  let r = muninn::check(&db).unwrap();
  newer(&r);
  assert!(problems(&r).contains("nothing is damaged"), "{r:?}");
  assert!(!problems(&r).contains("cannot be decoded"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));

  let dir = TestDir::new("check-newer-manifest");
  let db = build(dir.path());
  rewrite_manifest(&db, |v| v["future_key"] = serde_json::json!(1));
  let r = muninn::check(&db).unwrap();
  newer(&r);
  assert!(problems(&r).contains("future_key"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));

  let dir = TestDir::new("check-newer-role");
  let db = build(dir.path());
  rewrite_manifest(&db, |v| {
    v["segments"][0]["files"]["future"] = serde_json::json!("seg-x.future");
  });
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("\"future\""), "{r:?}");
  newer(&r);
  assert!(open_refuses(&db, dir.path()));
}

/// A damaged header on a log file longer than a header holds records:
/// opening sets it aside (lost writes, a problem). On a file no longer
/// than a header, a creation a crash tore, opening empties it (a note).
#[test]
fn damaged_log_headers_are_judged_by_file_length_like_opening() {
  let dir = TestDir::new("check-wal-header-long");
  let db = build(dir.path());
  let last = wal_files(&db).pop().unwrap();
  assert!(std::fs::metadata(&last).unwrap().len() > 32);
  flip(&last, 3);
  let r = muninn::check(&db).unwrap();
  assert!(problems(&r).contains("set aside"), "{r:?}");
  assert!(open_refuses(&db, dir.path()));

  let dir = TestDir::new("check-wal-header-short");
  let db = build(dir.path());
  let last = wal_files(&db).pop().unwrap();
  let mut b = std::fs::read(&last).unwrap();
  b.truncate(32);
  b[3] ^= 1;
  std::fs::write(&last, b).unwrap();
  let r = muninn::check(&db).unwrap();
  assert!(r.is_ok(), "{}", problems(&r));
  assert!(!open_refuses(&db, dir.path()));
}
