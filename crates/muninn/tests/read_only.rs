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
      c.scan(None).unwrap().map(|d| d.unwrap().id).collect();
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
  let got: Vec<Id> = c.scan(None).unwrap().map(|d| d.unwrap().id).collect();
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

/// Sets every file and directory below and including `dir` read-only
/// (or back); returns whether this process can still create files there
/// (it can as root, which makes read-only checks meaningless).
#[cfg(unix)]
fn set_read_only(dir: &Path, ro: bool) -> bool {
  use std::os::unix::fs::PermissionsExt;
  let mut all = vec![dir.to_path_buf()];
  let mut i = 0;
  while i < all.len() {
    if all[i].is_dir() {
      for e in std::fs::read_dir(&all[i]).unwrap() {
        all.push(e.unwrap().path());
      }
    }
    i += 1;
  }
  // Directories last when locking, first when unlocking.
  if ro {
    all.reverse();
  }
  for p in &all {
    let mode = match (p.is_dir(), ro) {
      (true, true) => 0o555,
      (false, true) => 0o444,
      (true, false) => 0o755,
      (false, false) => 0o644,
    };
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap();
  }
  let probe = dir.join(".probe");
  let writable = std::fs::write(&probe, b"").is_ok();
  let _ = std::fs::remove_file(&probe);
  writable
}

/// Backups and restored copies have no lock file until a writer opens
/// them; a read-only opener creates an empty one, or, in a read-only
/// folder, opens without a lock. Before, all three failed with a bare
/// "No such file or directory" naming no path.
#[test]
fn backups_and_restored_copies_open_read_only() {
  let dir = TestDir::new("ro-backup");
  let src = dir.path().join("src");
  let backup = dir.path().join("backup");
  {
    let db = Database::open(&src, Options::default()).unwrap();
    let c = db.create_collection("c", schema()).unwrap();
    c.upsert(&[doc(1, "flushed")]).unwrap();
    c.flush().unwrap();
    c.upsert(&[doc(2, "logged")]).unwrap();
    db.backup_to(&backup).unwrap();
  }
  let live = |p: &Path| {
    let db = Database::open_read_only(p, Options::default()).unwrap();
    assert!(db.is_read_only());
    db.collection("c").unwrap().stats().unwrap().live_docs
  };
  // A fresh backup, and the copy restored from it.
  assert_eq!(live(&backup), 2);
  let restored = dir.path().join("restored");
  muninn::restore(&backup, &restored).unwrap();
  assert_eq!(live(&restored), 2);
  // A backup without lock files, as muninn 1.0 made them: a lock file is
  // created where the folder can be written.
  let old = dir.path().join("old-backup");
  common::copy_dir(&backup, &old);
  let _ = std::fs::remove_file(old.join("LOCK.turn"));
  assert!(!old.join("LOCK").exists());
  assert_eq!(live(&old), 2);
  assert!(old.join("LOCK").exists());
  // In a read-only folder nothing is created, and no lock is needed.
  #[cfg(unix)]
  {
    let ro = dir.path().join("ro-backup");
    common::copy_dir(&backup, &ro);
    let _ = std::fs::remove_file(ro.join("LOCK.turn"));
    let writable = set_read_only(&ro, true);
    let before = snapshot(&ro);
    let db = Database::open_read_only(&ro, Options::default());
    let after = snapshot(&ro);
    set_read_only(&ro, false);
    let db = db.unwrap();
    assert_eq!(db.collection("c").unwrap().stats().unwrap().live_docs, 2);
    if !writable {
      assert_eq!(after, before, "a read-only open created files");
    }
  }
  // Errors name the path.
  let missing = dir.path().join("nothing-here");
  let e = Database::open_read_only(&missing, Options::default()).unwrap_err();
  assert!(e.to_string().contains("nothing-here"), "{e}");
}

/// `check` and offline backups only read, so they take the lock shared:
/// they run while readers have the database open, but not while a writer
/// does. Before, they took it exclusively and failed beside any reader.
#[test]
fn check_and_offline_backups_run_beside_readers() {
  let dir = TestDir::new("ro-check");
  let db_dir = dir.path().join("db");
  {
    let db = Database::open(&db_dir, Options::default()).unwrap();
    let c = db.create_collection("c", schema()).unwrap();
    c.upsert(&[doc(1, "one")]).unwrap();
  }
  let r = Database::open_read_only(&db_dir, Options::default()).unwrap();
  let report = muninn::check(&db_dir).unwrap();
  assert!(report.is_ok(), "{report:?}");
  muninn::backup_offline(
    &db_dir,
    dir.path().join("offline"),
    &muninn::BackupOptions::default(),
  )
  .unwrap();
  drop(r);
  let w = Database::open(&db_dir, Options::default()).unwrap();
  assert!(would_block(&muninn::check(&db_dir).unwrap_err()));
  assert!(would_block(
    &muninn::backup_offline(
      &db_dir,
      dir.path().join("offline-2"),
      &muninn::BackupOptions::default(),
    )
    .unwrap_err()
  ));
  assert!(!dir.path().join("offline-2").exists());
  drop(w);
}

/// A backup of a read-only collection is refused before anything is
/// created at the target. Before, the target folder and its marker were
/// made first, so where they cannot be made (a sandbox, here a target
/// below a plain file) the error was about that instead.
#[test]
fn a_read_only_backup_is_refused_before_touching_the_target() {
  let dir = TestDir::new("ro-backup-refused");
  let db_dir = dir.path().join("db");
  {
    let db = Database::open(&db_dir, Options::default()).unwrap();
    db.create_collection("c", schema()).unwrap();
  }
  let blocker = dir.path().join("a-file");
  std::fs::write(&blocker, b"").unwrap();
  let r = Database::open_read_only(&db_dir, Options::default()).unwrap();
  let c = r.collection("c").unwrap();
  for target in [blocker.join("bk"), dir.path().join("bk")] {
    let e = c.backup_to(&target).unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e:?}");
    assert!(e.to_string().contains("read-only"), "{e}");
    let e = r.backup_to(&target).unwrap_err();
    assert!(matches!(e, Error::InvalidArgument(_)), "{e:?}");
    assert!(!target.exists());
  }
}

/// `check` passes the turnstile like a reader: while a writer waits for
/// readers to close, check queues behind it instead of cutting in, and
/// new readers are told that someone waits to open it for writing. Once
/// the writer gave up, both get in again. Before, check took the lock
/// file directly and got in while the writer waited.
#[test]
fn check_does_not_cut_in_front_of_a_waiting_writer() {
  let dir = TestDir::new("ro-check-turn");
  {
    let db = Database::open(dir.path(), Options::default()).unwrap();
    db.create_collection("c", schema()).unwrap();
  }
  let r = Database::open_read_only(dir.path(), Options::default()).unwrap();
  let p = dir.path().to_path_buf();
  let writer = std::thread::spawn(move || {
    Database::open(
      &p,
      Options::default().lock_timeout(std::time::Duration::from_millis(1500)),
    )
    .map(|_| ())
  });
  std::thread::sleep(std::time::Duration::from_millis(300));
  let e = muninn::check(dir.path()).unwrap_err();
  assert!(would_block(&e), "{e:?}");
  assert!(e.to_string().contains("about to be opened"), "{e}");
  let e = Database::open_read_only(dir.path(), Options::default()).unwrap_err();
  let msg = e.to_string();
  assert!(msg.contains("about to be opened for writing"), "{msg}");
  assert!(msg.contains("a Database in this one"), "{msg}");
  // The writer cannot win while `r` stays open; it gives up.
  assert!(would_block(&writer.join().unwrap().unwrap_err()));
  assert!(muninn::check(dir.path()).unwrap().is_ok());
  drop(r);
}
