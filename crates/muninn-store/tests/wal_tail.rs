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

/// A log whose first file starts after `from` lacks the records in
/// between: `scan_start_lsn` tells.
#[test]
fn a_gap_before_the_log_shows_in_scan_start() {
  let dir = TestDir::new("tail-gap");
  let wal = Wal::open(dir.path(), opts(1 << 20).min_next_lsn(50)).unwrap();
  wal.append(&rec(50)).unwrap();
  drop(wal);
  let mut got = Vec::new();
  let t = open(dir.path(), 10, &mut got);
  assert_eq!(t.scan_start_lsn(), 50);
  assert_eq!(got, [50]);
}
