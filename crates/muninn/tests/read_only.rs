//! Opening a database for reading only: shared with other readers,
//! exclusive of the writer, and changing nothing on disk.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use common::TestDir;
use muninn::{
  Database, Document, Error, FieldSpec, Id, Options, Query, Schema,
};
use serde_json::json;

fn schema() -> Schema {
  Schema::text(["body"]).filterable(FieldSpec::keyword("t"))
}

fn doc(id: u64, body: &str) -> Document {
  Document::new(id)
    .text("body", body)
    .payload(json!({"t": "x"}))
}

/// Every file below `dir` with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
  let mut out = BTreeMap::new();
  let mut stack = vec![dir.to_path_buf()];
  while let Some(d) = stack.pop() {
    for e in std::fs::read_dir(&d).unwrap() {
      let p = e.unwrap().path();
      if p.is_dir() {
        stack.push(p);
      } else {
        let rel = p.strip_prefix(dir).unwrap().display().to_string();
        out.insert(rel, std::fs::read(&p).unwrap());
      }
    }
  }
  out
}

fn would_block(e: &Error) -> bool {
  matches!(e, Error::Io(io) if io.kind() == std::io::ErrorKind::WouldBlock)
}

#[test]
fn readers_share_and_exclude_the_writer() {
  let dir = TestDir::new("ro-share");
  {
    let db = Database::open(dir.path(), Options::default()).unwrap();
    let c = db.create_collection("c", schema()).unwrap();
    c.upsert(&[doc(1, "flushed")]).unwrap();
    c.flush().unwrap();
    // Left in the log only.
    c.upsert(&[doc(2, "logged")]).unwrap();
    c.write(&[doc(3, "batched")], &[Id::from(1u64)]).unwrap();
    // A reader cannot open while the writer has it.
    let e = Database::open_read_only(dir.path(), Options::default());
    assert!(would_block(&e.unwrap_err()));
  }
  let before = snapshot(dir.path());
  let a = Database::open_read_only(dir.path(), Options::default()).unwrap();
  let b = Database::open_read_only(dir.path(), Options::default()).unwrap();
  assert!(a.is_read_only());
  assert!(would_block(
    &Database::open(dir.path(), Options::default()).unwrap_err()
  ));
  for db in [&a, &b] {
    let c = db.collection("c").unwrap();
    let mut got: Vec<Id> =
      c.scan(None).unwrap().into_iter().map(|d| d.id).collect();
    got.sort_by_key(|i| format!("{i:?}"));
    assert_eq!(got, [Id::from(2u64), Id::from(3u64)]);
    assert_eq!(c.search(&Query::text("logged")).unwrap().len(), 1);
    assert_eq!(
      c.get(&Id::from(3u64)).unwrap().unwrap().text["body"],
      "batched"
    );
    assert_eq!(c.stats().unwrap().live_docs, 2);
    c.metrics().unwrap();
    // Every way of writing is refused.
    assert!(matches!(
      c.upsert(&[doc(9, "x")]),
      Err(Error::InvalidArgument(_))
    ));
    assert!(c.delete(&[Id::from(2u64)]).is_err());
    assert!(c.write(&[doc(9, "x")], &[]).is_err());
    assert!(c.flush().is_err());
    assert!(c.compact().is_err());
    assert!(db.create_collection("d", schema()).is_err());
    assert!(db.drop_collection("c").is_err());
    assert!(db.backup_to(dir.path().join("../ro-backup")).is_err());
  }
  drop(a);
  drop(b);
  // Nothing on disk changed, not even the lock file.
  assert_eq!(snapshot(dir.path()), before);
  // The writer gets it back, with everything.
  let db = Database::open(dir.path(), Options::default()).unwrap();
  assert_eq!(db.collection("c").unwrap().stats().unwrap().live_docs, 2);
}

#[test]
fn a_read_only_open_ignores_a_torn_tail_and_needs_no_write_access() {
  let dir = TestDir::new("ro-torn");
  {
    let db = Database::open(dir.path(), Options::default()).unwrap();
    let c = db.create_collection("c", schema()).unwrap();
    c.upsert(&[doc(1, "one")]).unwrap();
    c.upsert(&[doc(2, "two")]).unwrap();
  }
  let wal = dir.path().join("collections/c/wal");
  let seg = std::fs::read_dir(&wal)
    .unwrap()
    .map(|e| e.unwrap().path())
    .max()
    .unwrap();
  let len = std::fs::metadata(&seg).unwrap().len();
  let f = std::fs::OpenOptions::new().write(true).open(&seg).unwrap();
  f.set_len(len - 2).unwrap();
  drop(f);
  let before = snapshot(dir.path());
  #[cfg(unix)]
  let restore = {
    use std::os::unix::fs::PermissionsExt;
    let mut dirs = vec![];
    let mut stack = vec![dir.path().to_path_buf()];
    while let Some(d) = stack.pop() {
      for e in std::fs::read_dir(&d).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
          stack.push(p.clone());
        }
        let ro = if p.is_dir() { 0o555 } else { 0o444 };
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(ro))
          .unwrap();
        dirs.push(p);
      }
    }
    std::fs::set_permissions(
      dir.path(),
      std::fs::Permissions::from_mode(0o555),
    )
    .unwrap();
    dirs.push(dir.path().to_path_buf());
    dirs
  };
  let opened = Database::open_read_only(dir.path(), Options::default());
  #[cfg(unix)]
  for p in restore.iter().rev() {
    use std::os::unix::fs::PermissionsExt;
    let rw = if p.is_dir() { 0o755 } else { 0o644 };
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(rw)).unwrap();
  }
  let db = opened.unwrap();
  let c = db.collection("c").unwrap();
  let got: Vec<Id> = c.scan(None).unwrap().into_iter().map(|d| d.id).collect();
  assert_eq!(got, [Id::from(1u64)]);
  drop(c);
  drop(db);
  assert_eq!(snapshot(dir.path()), before);
}

#[test]
fn a_read_only_open_of_nothing_is_not_found() {
  let dir = TestDir::new("ro-none");
  let e =
    Database::open_read_only(dir.path().join("missing"), Options::default())
      .unwrap_err();
  assert!(
    matches!(e, Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound)
  );
  // A database without collections opens empty.
  drop(Database::open(dir.path(), Options::default()).unwrap());
  let db = Database::open_read_only(dir.path(), Options::default()).unwrap();
  assert!(db.list_collections().unwrap().is_empty());
}
