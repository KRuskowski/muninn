//! Following a log that a writer appends to (`Tail`): what it delivers
//! is always a gap-free run of whole records, it never changes a file,
//! and it notices when the log no longer continues where it stopped.

mod common;

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use common::TestDir;
use muninn_store::{Durability, Lsn, Tail, Wal, WalOptions};

fn opts(size: u64) -> WalOptions {
  WalOptions::default()
    .durability(Durability::NoSync)
    .segment_size(size)
}

fn rec(i: u64) -> Vec<u8> {
  format!("record {i} {}", "x".repeat((i % 50) as usize)).into_bytes()
}

/// A tail from `from`, collecting what it reads into `got`.
fn open(dir: &Path, from: Lsn, got: &mut Vec<Lsn>) -> Tail {
  let (t, r) = Tail::open(dir, from, |l, p| {
    assert_eq!(p, rec(l), "record {l}");
    got.push(l);
    Ok(())
  })
  .unwrap();
  assert_eq!(r.lost, None);
  t
}

fn more(t: &mut Tail, got: &mut Vec<Lsn>) -> muninn_store::TailRead {
  t.read_more(|l, p| {
    assert_eq!(p, rec(l), "record {l}");
    got.push(l);
    Ok(())
  })
  .unwrap()
}

fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
  let mut v: Vec<_> = std::fs::read_dir(dir)
    .unwrap()
    .map(|e| {
      let p = e.unwrap().path();
      let b = std::fs::read(&p).unwrap();
      (p, b)
    })
    .collect();
  v.sort();
  v
}

/// Appends, rotations (also to a file without records yet) and nothing
/// new: the tail reads every record once, in order, and changes nothing.
#[test]
fn a_tail_follows_appends_and_rotations() {
  let dir = TestDir::new("tail-follow");
  let wal = Wal::open(dir.path(), opts(512)).unwrap();
  for i in 1..=5 {
    wal.append(&rec(i)).unwrap();
  }
  let mut got = Vec::new();
  let mut t = open(dir.path(), 3, &mut got);
  assert_eq!(got, [3, 4, 5]);
  assert_eq!(t.last_lsn(), 5);
  let before = files(dir.path());
  assert_eq!(more(&mut t, &mut got).records, 0);
  assert_eq!(files(dir.path()), before, "the tail changed a file");
  // A rotation to an empty file, then nothing: no record, no loop.
  wal.rotate().unwrap();
  assert_eq!(wal.segment_count(), 2);
  assert_eq!(more(&mut t, &mut got).records, 0);
  assert_eq!(more(&mut t, &mut got).records, 0);
  // Many small files (segment size 512).
  for i in 6..=200 {
    wal.append(&rec(i)).unwrap();
    if i.is_multiple_of(37) {
      let r = more(&mut t, &mut got);
      assert_eq!(r.lost, None);
    }
  }
  assert!(wal.segment_count() > 5);
  let r = more(&mut t, &mut got);
  assert_eq!(r.lost, None);
  assert_eq!(got, (3..=200).collect::<Vec<_>>());
  assert_eq!(t.last_lsn(), 200);
}

/// A record written in part (as seen while the writer writes it, or
/// left by a crash) stops the tail in front of it; once complete it is
/// read. A tail never delivers a broken record.
#[test]
fn a_record_written_in_part_is_read_once_complete() {
  let dir = TestDir::new("tail-partial");
  let wal = Wal::open(dir.path(), opts(1 << 20)).unwrap();
  wal.append(&rec(1)).unwrap();
  drop(wal);
  let seg = std::fs::read_dir(dir.path())
    .unwrap()
    .map(|e| e.unwrap().path())
    .next()
    .unwrap();
  // Record 2 as the writer would write it: length, masked CRC, payload.
  let mut whole = Vec::new();
  {
    let other = TestDir::new("tail-partial-model");
    let w = Wal::open(other.path(), opts(1 << 20)).unwrap();
    w.append(&rec(1)).unwrap();
    let base = std::fs::metadata(
      std::fs::read_dir(other.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path(),
    )
    .unwrap()
    .len();
    w.append(&rec(2)).unwrap();
    drop(w);
    let p = std::fs::read_dir(other.path())
      .unwrap()
      .next()
      .unwrap()
      .unwrap()
      .path();
    whole.extend_from_slice(&std::fs::read(p).unwrap()[base as usize..]);
  }
  let mut got = Vec::new();
  let mut t = open(dir.path(), 1, &mut got);
  assert_eq!(got, [1]);
  let mut f = OpenOptions::new().append(true).open(&seg).unwrap();
  f.write_all(&whole[..whole.len() - 3]).unwrap();
  let r = more(&mut t, &mut got);
  assert_eq!((r.records, r.lost), (0, None));
  f.write_all(&whole[whole.len() - 3..]).unwrap();
  let r = more(&mut t, &mut got);
  assert_eq!((r.records, r.lost), (1, None));
  assert_eq!(got, [1, 2]);
}

/// When the writer deletes the file the tail reads (after a newer
/// checkpoint) or cuts it below what the tail read, the tail says the
/// log is lost rather than read on from the wrong place.
#[test]
fn a_tail_notices_when_the_log_no_longer_continues() {
  let dir = TestDir::new("tail-lost");
  let wal = Wal::open(dir.path(), opts(256)).unwrap();
  for i in 1..=40 {
    wal.append(&rec(i)).unwrap();
  }
  let mut got = Vec::new();
  let mut t = open(dir.path(), 1, &mut got);
  assert_eq!(got.len(), 40);
  wal.rotate().unwrap();
  wal.append(&rec(41)).unwrap();
  wal.truncate_before(41).unwrap();
  // The tail was at the end of a file that is gone now.
  let r = more(&mut t, &mut got);
  assert!(r.lost.is_some(), "{r:?}");

  let dir = TestDir::new("tail-cut");
  let wal = Wal::open(dir.path(), opts(1 << 20)).unwrap();
  for i in 1..=10 {
    wal.append(&rec(i)).unwrap();
  }
  drop(wal);
  let mut got = Vec::new();
  let mut t = open(dir.path(), 1, &mut got);
  let seg = std::fs::read_dir(dir.path())
    .unwrap()
    .map(|e| e.unwrap().path())
    .next()
    .unwrap();
  let len = std::fs::metadata(&seg).unwrap().len();
  OpenOptions::new()
    .write(true)
    .open(&seg)
    .unwrap()
    .set_len(len - 5)
    .unwrap();
  let r = more(&mut t, &mut got);
  assert!(r.lost.unwrap().contains("cut"));
}

/// A log whose first file starts after `from` and continues records
/// that are gone (`prev_lsn >= from`) lacks the records the tail must
/// start with: lost, whether or not that file holds records yet.
#[test]
fn a_gap_before_the_first_file_is_lost() {
  let dir = TestDir::new("tail-gap");
  let wal = Wal::open(dir.path(), opts(1 << 20).min_next_lsn(50)).unwrap();
  wal.append(&rec(50)).unwrap();
  drop(wal);
  let (_, r) = Tail::open(dir.path(), 10, |_, _| Ok(())).unwrap();
  assert!(r.lost.is_some(), "{r:?}");
  // From where the log starts, nothing is missing.
  let mut got = Vec::new();
  let t = open(dir.path(), 50, &mut got);
  assert_eq!((t.scan_start_lsn(), got), (50, vec![50]));
}

/// The race behind the first CI failure of `beside_writer`: a reader
/// wants the log from a checkpoint on, but the writer has meanwhile
/// committed a newer checkpoint, deleted the files holding those records
/// and rotated to a new file that holds no record yet. The tail must
/// report the records as lost (it used to read "nothing after the
/// checkpoint", and the reader then showed deletes the manifest's
/// tombstones had persisted without the writes logged with them).
#[test]
fn records_truncated_before_an_empty_first_file_are_lost() {
  let dir = TestDir::new("tail-truncated-empty");
  let wal = Wal::open(dir.path(), opts(1 << 20)).unwrap();
  for i in 1..=5 {
    wal.append(&rec(i)).unwrap();
  }
  // The writer's next file, `6.wal`, holds no record yet.
  wal.rotate().unwrap();
  assert_eq!(wal.segment_count(), 2);
  assert_eq!(wal.truncate_before(6).unwrap(), 1);
  let (t, r) = Tail::open(dir.path(), 3, |l, _| panic!("record {l}")).unwrap();
  assert!(r.lost.is_some(), "records 3..=5 are gone: {r:?} {t:?}");
  // A tail from 6 on is fine.
  let (_, r) = Tail::open(dir.path(), 6, |l, _| panic!("record {l}")).unwrap();
  assert_eq!(r.lost, None);
}

/// A writer that crashed while writing a record and restarted: its
/// recovery cuts the torn bytes and appends new records with the same
/// LSNs in the same file. A tail that stopped in front of the torn
/// record goes on with the new records; it never applied the torn one.
#[test]
fn a_tail_goes_on_after_a_writer_restart_cuts_a_torn_tail() {
  let dir = TestDir::new("tail-restart");
  let wal = Wal::open(dir.path(), opts(1 << 20)).unwrap();
  for i in 1..=3 {
    wal.append(&rec(i)).unwrap();
  }
  drop(wal);
  let seg = std::fs::read_dir(dir.path())
    .unwrap()
    .map(|e| e.unwrap().path())
    .next()
    .unwrap();
  let mut got = Vec::new();
  let mut t = open(dir.path(), 1, &mut got);
  // The crashed writer's half record 4 (a payload that is not `rec(4)`).
  let mut f = OpenOptions::new().append(true).open(&seg).unwrap();
  f.write_all(&[200, 0, 0, 0, 1, 2, 3, 4, 9, 9]).unwrap();
  drop(f);
  assert_eq!(more(&mut t, &mut got).records, 0);
  // The restarted writer: recovery cuts the torn bytes, new records 4..
  let wal = Wal::open(dir.path(), opts(1 << 20)).unwrap();
  for i in 4..=6 {
    wal.append(&rec(i)).unwrap();
  }
  let r = more(&mut t, &mut got);
  assert_eq!((r.records, r.lost), (3, None));
  assert_eq!(got, [1, 2, 3, 4, 5, 6]);
}
