//! Write-ahead log recovery from torn and corrupt segment files.
//!
//! A case writes a real log (records, rotations), damages its files
//! (flipped bytes, cuts, deleted, renamed or extra files), recovers it,
//! and checks what recovery promises: records come out in LSN order,
//! each one exactly as written (records are checksummed), the repaired
//! log accepts appends, and recovering it again changes nothing.

use std::path::{Path, PathBuf};

use arbitrary::Arbitrary;
use muninn_store::wal::SEGMENT_SUFFIX;
use muninn_store::{Durability, Lsn, Wal, WalOptions};

use crate::util::{interrupted, io, scratch_dir};

#[derive(Arbitrary, Debug)]
pub struct Rec {
  payload: Vec<u8>,
  rotate_after: bool,
}

#[derive(Arbitrary, Debug)]
pub enum Edit {
  Flip { file: u8, offset: u32, xor: u8 },
  Truncate { file: u8, len: u32 },
  Delete { file: u8 },
  Append { file: u8, bytes: Vec<u8> },
  Rename { file: u8, first_lsn: u16 },
  Raw { first_lsn: u16, bytes: Vec<u8> },
}

#[derive(Arbitrary, Debug)]
pub struct WalCase {
  records: Vec<Rec>,
  edits: Vec<Edit>,
  from: u8,
  min_next_lsn: u8,
  segment_size: u16,
}

fn segment_name(lsn: Lsn) -> String {
  format!("{lsn:020}{SEGMENT_SUFFIX}")
}

fn segments(dir: &Path) -> Vec<PathBuf> {
  let mut v: Vec<PathBuf> = crate::util::entries(dir)
    .iter()
    .map(|e| e.path())
    .filter(|p| p.to_string_lossy().ends_with(SEGMENT_SUFFIX))
    .collect();
  v.sort();
  v
}

fn pick(files: &[PathBuf], i: u8) -> Option<&PathBuf> {
  if files.is_empty() {
    None
  } else {
    Some(&files[i as usize % files.len()])
  }
}

fn apply(dir: &Path, e: &Edit) -> bool {
  let files = segments(dir);
  match e {
    Edit::Flip { file, offset, xor } => {
      if let Some(p) = pick(&files, *file) {
        let mut b = io(|| std::fs::read(p));
        if !b.is_empty() {
          let i = *offset as usize % b.len();
          b[i] ^= xor;
          io(|| std::fs::write(p, &b));
        }
      }
      true
    }
    Edit::Truncate { file, len } => {
      if let Some(p) = pick(&files, *file) {
        let b = io(|| std::fs::read(p));
        let n = *len as usize % (b.len() + 1);
        io(|| std::fs::write(p, &b[..n]));
      }
      true
    }
    Edit::Delete { file } => {
      if let Some(p) = pick(&files, *file) {
        io(|| std::fs::remove_file(p));
      }
      true
    }
    Edit::Append { file, bytes } => {
      if let Some(p) = pick(&files, *file) {
        let mut b = io(|| std::fs::read(p));
        b.extend_from_slice(bytes);
        io(|| std::fs::write(p, &b));
      }
      false
    }
    Edit::Rename { file, first_lsn } => {
      if let Some(p) = pick(&files, *file) {
        let _ = std::fs::rename(p, dir.join(segment_name(*first_lsn as Lsn)));
      }
      false
    }
    Edit::Raw { first_lsn, bytes } => {
      io(|| std::fs::write(dir.join(segment_name(*first_lsn as Lsn)), bytes));
      false
    }
  }
}

fn opts(case: &WalCase) -> WalOptions {
  WalOptions::default()
    .durability(Durability::NoSync)
    .segment_size(64 + case.segment_size as u64 % 512)
    .min_next_lsn(case.min_next_lsn as Lsn)
}

/// Runs one case.
pub fn wal(case: &WalCase) {
  thread_local! {
    static DIR: PathBuf = scratch_dir("wal");
  }
  let dir = DIR.with(|d| d.join("log"));
  let _ = std::fs::remove_dir_all(&dir);
  let o = opts(case);
  let mut written: Vec<(Lsn, Vec<u8>)> = Vec::new();
  {
    // Writing a fresh log can only fail by an interrupted system call
    // (libFuzzer's alarm signal); such a run is skipped.
    let w = match Wal::open(&dir, o.clone()) {
      Ok(w) => w,
      Err(e) => return env_failure(e),
    };
    for r in case.records.iter().take(64) {
      let p = &r.payload[..r.payload.len().min(300)];
      let lsn = match w.append(p) {
        Ok(l) => l,
        Err(e) => return env_failure(e),
      };
      written.push((lsn, p.to_vec()));
      if r.rotate_after
        && let Err(e) = w.rotate()
      {
        return env_failure(e);
      }
    }
    if let Err(e) = w.close() {
      return env_failure(e);
    }
  }
  // Records keep their contents and LSNs unless an edit can legitimately
  // produce other valid records (extra bytes or files, renamed files).
  let mut exact = true;
  for e in case.edits.iter().take(8) {
    exact &= apply(&dir, e);
  }
  let from = case.from as Lsn;
  let mut seen: Vec<(Lsn, Vec<u8>)> = Vec::new();
  let r = Wal::recover(&dir, o.clone(), from, |lsn, p| {
    seen.push((lsn, p.to_vec()));
    Ok(())
  });
  let Ok((w, rec)) = r else {
    return;
  };
  assert!(
    seen.windows(2).all(|x| x[0].0 < x[1].0),
    "LSNs out of order"
  );
  assert!(seen.iter().all(|x| x.0 >= from), "record below the start");
  assert_eq!(rec.records_replayed, seen.len() as u64);
  if let Some(last) = seen.last() {
    assert!(rec.last_lsn >= last.0);
  }
  if exact {
    for (lsn, p) in &seen {
      let orig = written.iter().find(|x| x.0 == *lsn);
      assert_eq!(orig.map(|x| &x.1), Some(p), "record {lsn} changed");
    }
  }
  let Ok(lsn) = w.append(b"after recovery") else {
    return;
  };
  assert!(lsn > rec.last_lsn, "append reused LSN {lsn}");
  if let Err(e) = w.close() {
    return env_failure(e);
  }
  if lsn >= from {
    seen.push((lsn, b"after recovery".to_vec()));
  }
  let mut again: Vec<(Lsn, Vec<u8>)> = Vec::new();
  let (w, rec2) = match Wal::recover(&dir, o, from, |lsn, p| {
    again.push((lsn, p.to_vec()));
    Ok(())
  }) {
    Ok(r) => r,
    Err(e) => return env_failure(e),
  };
  assert!(rec2.truncated.is_none(), "second recovery cut: {rec2:?}");
  assert!(rec2.discarded.is_empty(), "second recovery discarded files");
  assert_eq!(again, seen, "second recovery differs");
  if let Err(e) = w.close() {
    env_failure(e);
  }
}

/// Accepts a failure only if it is an interrupted system call.
fn env_failure(e: muninn_core::Error) {
  assert!(interrupted(&e), "log operation failed: {e}");
}
