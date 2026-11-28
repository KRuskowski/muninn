//! Reading the log from outside: snapshots for online backup, and the
//! read-only inspection behind `muninn check`.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use common::TestDir;
use muninn_store::wal::{DISCARDED_SUFFIX, inspect};
use muninn_store::{Durability, Lsn, Wal, WalOptions, WalSnapshot};

fn small(size: u64) -> WalOptions {
  WalOptions::default()
    .durability(Durability::NoSync)
    .segment_size(size)
}

/// Copies the files of `snap` into `to` the way an online backup does:
/// every segment whole, the active one only up to `active_len`.
fn copy_snapshot(snap: &WalSnapshot, to: &Path) {
  std::fs::create_dir_all(to).unwrap();
  for (i, (_, path)) in snap.segments.iter().enumerate() {
    let mut bytes = std::fs::read(path).unwrap();
    if i + 1 == snap.segments.len() {
      bytes.truncate(snap.active_len as usize);
    }
    std::fs::write(to.join(path.file_name().unwrap()), bytes).unwrap();
  }
}

fn all_records(dir: &Path) -> Vec<(Lsn, Vec<u8>)> {
  let mut got = Vec::new();
  let (_, _) = Wal::recover(dir, small(1 << 20), 1, |l, p| {
    got.push((l, p.to_vec()));
    Ok(())
  })
  .unwrap();
  got
}

/// Snapshots taken while four threads append (and the log rotates every
/// few kilobytes) copy into logs that recover cleanly, without a torn
/// tail, ending exactly at the snapshot's LSN, holding every record
/// appended before the snapshot, byte for byte. Copying the active file
/// whole instead of up to `active_len` picks up records (or parts of
/// records) appended after the snapshot.
#[test]
fn snapshot_copies_are_clean_prefixes_while_appends_continue() {
  let d = TestDir::new("wal-snapshot");
  let src = d.path().join("src");
  let wal = Arc::new(Wal::open(&src, small(4096)).unwrap());
  let stop = Arc::new(AtomicBool::new(false));
  let acked: Arc<Vec<AtomicU64>> =
    Arc::new((0..4).map(|_| AtomicU64::new(0)).collect());
  let threads: Vec<_> = (0..4u64)
    .map(|t| {
      let (wal, stop, acked) = (wal.clone(), stop.clone(), acked.clone());
      std::thread::spawn(move || {
        let mut i = 0u64;
        while !stop.load(Ordering::Relaxed) {
          i += 1;
          let len = (i * 37 + t * 11) % 300;
          let p: Vec<u8> = (0..len).map(|j| (j + t + i) as u8).collect();
          let lsn = wal.append(&p).unwrap();
          acked[t as usize].fetch_max(lsn, Ordering::Release);
        }
      })
    })
    .collect();
  let mut snaps = Vec::new();
  for n in 0..25 {
    std::thread::sleep(std::time::Duration::from_millis(2));
    let before: Lsn = acked
      .iter()
      .map(|a| a.load(Ordering::Acquire))
      .max()
      .unwrap();
    let snap = wal.snapshot();
    let to = d.path().join(format!("copy{n}"));
    copy_snapshot(&snap, &to);
    assert!(snap.last_lsn >= before, "{} < {before}", snap.last_lsn);
    snaps.push((snap, to));
  }
  stop.store(true, Ordering::Relaxed);
  for t in threads {
    t.join().unwrap();
  }
  let wal = Arc::try_unwrap(wal).unwrap();
  assert!(wal.segment_count() > 10, "{} segments", wal.segment_count());
  wal.close().unwrap();
  let truth: BTreeMap<Lsn, Vec<u8>> = all_records(&src).into_iter().collect();
  for (snap, to) in &snaps {
    let mut got = Vec::new();
    let (_, rec) = Wal::recover(to, small(4096), 1, |l, p| {
      got.push((l, p.to_vec()));
      Ok(())
    })
    .unwrap();
    assert!(
      rec.truncated.is_none(),
      "{}: {:?}",
      to.display(),
      rec.truncated
    );
    assert!(rec.discarded.is_empty());
    assert_eq!(rec.last_lsn, snap.last_lsn, "{}", to.display());
    assert_eq!(got.len() as u64, snap.last_lsn);
    for (l, p) in got {
      assert_eq!(truth.get(&l), Some(&p), "LSN {l}");
    }
  }
}

#[test]
fn disk_bytes_counts_every_segment() {
  let d = TestDir::new("wal-disk-bytes");
  let wal = Wal::open(d.path(), small(1000)).unwrap();
  for i in 0..100u64 {
    wal.append(&[i as u8; 77]).unwrap();
  }
  let on_disk: u64 = std::fs::read_dir(d.path())
    .unwrap()
    // Through the path, not DirEntry::metadata: on Windows a directory
    // listing reports the size an open file had when it was last closed.
    .map(|e| std::fs::metadata(e.unwrap().path()).unwrap().len())
    .sum();
  assert!(wal.segment_count() > 5);
  assert_eq!(wal.disk_bytes(), on_disk);
}

fn segments(dir: &Path) -> Vec<PathBuf> {
  let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
    .unwrap()
    .map(|e| e.unwrap().path())
    .filter(|p| p.extension().is_some_and(|e| e == "wal"))
    .collect();
  v.sort();
  v
}

fn copy_dir(from: &Path, to: &Path) {
  std::fs::create_dir_all(to).unwrap();
  for e in std::fs::read_dir(from).unwrap() {
    let e = e.unwrap();
    std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
  }
}

fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
  std::fs::read_dir(dir)
    .unwrap()
    .map(|e| {
      let p = e.unwrap().path();
      let b = std::fs::read(&p).unwrap();
      (p, b)
    })
    .collect()
}

fn name(p: &Path) -> String {
  p.file_name().unwrap().to_string_lossy().into_owned()
}

/// For every kind of damage, `inspect` predicts exactly what `recover`
/// then does (where it cuts, what it sets aside, where the log ends,
/// which records it replays), and changes no byte on disk.
#[test]
fn inspect_predicts_recovery_without_changing_anything() {
  type Damage = fn(&[PathBuf]);
  let cases: Vec<(&str, Lsn, Damage)> = vec![
    ("clean", 1, |_| {}),
    ("clean-from-middle", 60, |_| {}),
    ("torn-tail", 1, |s| {
      let f = std::fs::OpenOptions::new()
        .write(true)
        .open(s.last().unwrap())
        .unwrap();
      let len = f.metadata().unwrap().len();
      f.set_len(len - 3).unwrap();
    }),
    ("crc-in-first-segment", 1, |s| {
      let mut b = std::fs::read(&s[0]).unwrap();
      b[100] ^= 1;
      std::fs::write(&s[0], b).unwrap();
    }),
    ("crc-in-skipped-segment", 90, |s| {
      let mut b = std::fs::read(&s[0]).unwrap();
      b[100] ^= 1;
      std::fs::write(&s[0], b).unwrap();
    }),
    ("bad-header-last", 1, |s| {
      let p = s.last().unwrap();
      let mut b = std::fs::read(p).unwrap();
      b[3] ^= 1;
      std::fs::write(p, b).unwrap();
    }),
    ("bad-header-middle", 1, |s| {
      let mut b = std::fs::read(&s[2]).unwrap();
      b[20] ^= 1;
      std::fs::write(&s[2], b).unwrap();
    }),
    // A damaged header on a file no longer than a header (a creation a
    // crash tore) is emptied; nothing is set aside.
    ("short-file-bad-header", 1, |s| {
      let p = s.last().unwrap();
      let mut b = std::fs::read(p).unwrap();
      b.truncate(32);
      b[3] ^= 1;
      std::fs::write(p, b).unwrap();
    }),
    ("incomplete-header", 1, |s| {
      let p = s.last().unwrap();
      let mut b = std::fs::read(p).unwrap();
      b.truncate(20);
      std::fs::write(p, b).unwrap();
    }),
    ("missing-middle-segment", 1, |s| {
      std::fs::remove_file(&s[2]).unwrap();
    }),
    ("zero-tail", 1, |s| {
      let mut b = std::fs::read(s.last().unwrap()).unwrap();
      b.extend_from_slice(&[0; 64]);
      std::fs::write(s.last().unwrap(), b).unwrap();
    }),
  ];
  for (label, from, damage) in cases {
    let d = TestDir::new(&format!("wal-inspect-{label}"));
    let a = d.path().join("a");
    {
      let wal = Wal::open(&a, small(600)).unwrap();
      for i in 0..120u64 {
        wal.append(&vec![i as u8; (i % 50) as usize]).unwrap();
      }
      wal.close().unwrap();
    }
    let segs = segments(&a);
    assert!(segs.len() > 6, "{label}: {} segments", segs.len());
    damage(&segs);
    let b = d.path().join("b");
    copy_dir(&a, &b);
    let before = contents(&a);
    let mut seen = Vec::new();
    let ins = inspect(&a, from, |l, p| {
      seen.push((l, p.to_vec()));
      Ok(())
    })
    .unwrap();
    assert_eq!(contents(&a), before, "{label}: inspect changed files");
    let mut replayed = Vec::new();
    let (_, rec) = Wal::recover(&b, small(600), from, |l, p| {
      replayed.push((l, p.to_vec()));
      Ok(())
    })
    .unwrap();
    assert_eq!(seen, replayed, "{label}");
    assert_eq!(ins.records_visited, rec.records_replayed, "{label}");
    assert_eq!(ins.scan_start_lsn, rec.scan_start_lsn, "{label}");
    assert_eq!(ins.last_lsn, rec.last_lsn, "{label}");
    let cut_at =
      |t: &muninn_store::wal::Truncation| (name(&t.segment), t.offset);
    assert_eq!(
      ins.cut.as_ref().map(cut_at),
      rec.truncated.as_ref().map(cut_at),
      "{label}"
    );
    let discarded: Vec<String> = rec
      .discarded
      .iter()
      .map(|p| name(p).trim_end_matches(DISCARDED_SUFFIX).to_string())
      .collect();
    let predicted: Vec<String> =
      ins.would_discard.iter().map(|p| name(p)).collect();
    assert_eq!(predicted, discarded, "{label}");
    // What recovery set aside, a later inspection reports.
    let again = inspect(&b, from, |_, _| Ok(())).unwrap();
    assert_eq!(again.discarded_files.len(), rec.discarded.len(), "{label}");
    assert!(again.cut.is_none(), "{label}: {:?}", again.cut);
  }
}

#[test]
fn inspect_of_a_missing_directory_is_not_found() {
  let d = TestDir::new("wal-inspect-missing");
  let e = inspect(&d.path().join("nope"), 1, |_, _| Ok(())).unwrap_err();
  assert!(
    matches!(&e, muninn_core::Error::Io(io)
      if io.kind() == std::io::ErrorKind::NotFound),
    "{e}"
  );
}

/// Rewrites the header of segment `p` to format `version`, with a valid
/// checksum (bytes 12..16 hold the CRC-32C of bytes 0..12 and 16..32).
fn set_version(p: &Path, version: u32) {
  let mut b = std::fs::read(p).unwrap();
  b[8..12].copy_from_slice(&version.to_le_bytes());
  let mut c = muninn_core::crc32c::Crc32c::new();
  c.update(&b[0..12]);
  c.update(&b[16..32]);
  b[12..16].copy_from_slice(&c.finish().to_le_bytes());
  std::fs::write(p, b).unwrap();
}

/// A segment written by a newer muninn (intact header, higher version):
/// recovery refuses it and leaves every file as it is, and inspection
/// says the same without changing anything. A damaged header on a long
/// file is a set-aside file for both (checked in the differential test
/// above as "bad-header-last" and "bad-header-middle").
#[test]
fn inspect_refuses_newer_segments_like_recovery() {
  let d = TestDir::new("wal-inspect-newer");
  let a = d.path().join("a");
  {
    let wal = Wal::open(&a, small(600)).unwrap();
    for i in 0..60u64 {
      wal.append(&[i as u8; 40]).unwrap();
    }
    wal.close().unwrap();
  }
  let segs = segments(&a);
  set_version(&segs[1], muninn_store::wal::SEGMENT_VERSION + 1);
  let before = contents(&a);
  let e = inspect(&a, 1, |_, _| Ok(())).unwrap_err();
  assert!(matches!(e, muninn_core::Error::Unsupported(_)), "{e}");
  assert!(e.to_string().contains("newer"), "{e}");
  let e = Wal::recover(&a, small(600), 1, |_, _| Ok(())).unwrap_err();
  assert!(matches!(e, muninn_core::Error::Unsupported(_)), "{e}");
  assert_eq!(contents(&a), before);
}
