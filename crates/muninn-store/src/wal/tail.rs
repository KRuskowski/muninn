//! Reading a log that a writer in another process appends to.
//!
//! A [`Tail`] reads records the way recovery replays them (same chain
//! checks, same checksums), but it never changes, maps or keeps open a
//! file of the log: each read opens a file, reads it with plain `read`
//! calls and closes it again. The writer may meanwhile append, rotate to
//! a new file, delete files below its checkpoint and, when it restarts
//! after a crash, cut a torn tail or set files aside. None of that can
//! hurt the reader:
//!
//! - Bytes are copied out with `read`, so a file the writer truncates
//!   never faults the reader (a map would, with `SIGBUS`), and on Windows
//!   the writer can truncate, rename and delete files the reader has
//!   read (std opens files with `FILE_SHARE_READ | FILE_SHARE_WRITE |
//!   FILE_SHARE_DELETE`, and nothing is mapped).
//! - A record the writer is still writing may be seen in part: its
//!   checksum fails, and the tail stops in front of it, exactly as at a
//!   torn tail. The next read starts at the same record again.
//! - Anything else that breaks the chain the tail was following (the
//!   file it was reading is gone or shorter than what it read, a cut
//!   before the end of a file that a newer file follows, a file that
//!   does not continue the previous one, a first file that follows
//!   records the tail needs but that are gone) is reported in
//!   [`TailRead::lost`]: the caller starts over from a newer checkpoint.
//!
//! What a tail delivers is always a gap-free run of whole, checksummed
//! records in LSN order: a prefix of the log as the writer wrote it. A
//! record may be delivered before the writer's `append` returned (it was
//! handed to the OS, so it survives a crash of the writer).

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use muninn_core::Result;

use super::format::{HEADER_LEN, decode_header, scan_records_from};
use super::{Lsn, check_not_newer, list_segments, segment_path};

/// What one read of a [`Tail`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TailRead {
  /// Records passed to the visitor.
  pub records: u64,
  /// Set when the log no longer continues where the tail stopped (see
  /// the module docs), with the reason. The records passed to the
  /// visitor before were whole and in order; the tail cannot go on, so
  /// read again from a newer checkpoint with [`Tail::open`].
  pub lost: Option<String>,
}

/// The file a tail reads and how far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct At {
  /// First LSN of the file (its name).
  first_lsn: Lsn,
  /// Bytes at its start that hold the header and the records read.
  offset: u64,
}

/// A read position in a log that another process may be writing; see
/// the module docs.
#[derive(Clone, Debug)]
pub struct Tail {
  dir: PathBuf,
  /// `None` while the log has no file (a new log, or one whose only
  /// file is still being created).
  at: Option<At>,
  /// LSN of the next record.
  next_lsn: Lsn,
  /// The `from` of [`Tail::open`]. A log that ended below it continues
  /// in a file starting at it (the writer skips ahead to its checkpoint
  /// when it reopens such a log).
  floor: Lsn,
  scan_start_lsn: Lsn,
}

/// Whether opening a file failed because it is gone. On Windows a file
/// that was deleted while another process had it open stays visible
/// until that handle closes, and opening it fails with "access denied".
fn gone(e: &std::io::Error) -> bool {
  e.kind() == ErrorKind::NotFound
    || (cfg!(windows) && e.kind() == ErrorKind::PermissionDenied)
}

/// Reads `path` from `offset` to its end. `None` if the file is gone.
fn read_from(path: &Path, offset: u64) -> Result<Option<Vec<u8>>> {
  let mut f = match File::open(path) {
    Ok(f) => f,
    Err(e) if gone(&e) => return Ok(None),
    Err(e) => return Err(e.into()),
  };
  let mut buf = Vec::new();
  if offset > 0 {
    f.seek(SeekFrom::Start(offset))?;
  }
  f.read_to_end(&mut buf)?;
  Ok(Some(buf))
}

/// What the header of a file must say about the log before it.
#[derive(Clone, Copy, Debug)]
enum Chain {
  /// Anything (the first file read, starting at or before `from`).
  Any,
  /// It continues a log that ends exactly at this LSN.
  Exactly(Lsn),
  /// It continues a log that ended at or before this LSN: a first file
  /// that starts after the LSN the tail starts from must not follow
  /// records at or after it, or those records are gone (the writer
  /// deleted the files holding them, after a newer checkpoint), even
  /// when the file holds no record yet.
  AtMost(Lsn),
}

/// How reading one whole file ended.
enum FileEnd {
  /// Read up to `offset`; `torn` if bytes after it did not hold a whole
  /// record (a record being written, or a torn tail).
  Read { offset: u64, torn: bool },
  /// The file holds no complete header yet: it is being created.
  Unborn,
  /// The chain is broken; the reason.
  Lost(String),
}

impl Tail {
  /// Reads the log in `dir` from LSN `from` on: passes every whole record
  /// with LSN `>= from` to `visit`, in order, and returns a tail that
  /// [`Tail::read_more`] continues from. Fails with
  /// [`muninn_core::Error::Unsupported`] for a file of a newer format,
  /// with an I/O error of kind `NotFound` if `dir` does not exist, and
  /// with any error `visit` returns.
  ///
  /// A log that lacks records from `from` on (the writer deleted the
  /// files holding them after a newer checkpoint) is [`TailRead::lost`]:
  /// the first file read then starts after `from` and its header says
  /// that the log already held records at or after `from` when the file
  /// was created, whether or not the file holds records yet.
  pub fn open<F>(dir: &Path, from: Lsn, visit: F) -> Result<(Tail, TailRead)>
  where
    F: FnMut(Lsn, &[u8]) -> Result<()>,
  {
    let mut t = Tail {
      dir: dir.to_path_buf(),
      at: None,
      next_lsn: from,
      floor: from,
      scan_start_lsn: from,
    };
    let r = t.read_listed(from, true, visit)?;
    Ok((t, r))
  }

  /// First LSN of the first file read by [`Tail::open`] (`from` if the
  /// log had no file).
  pub fn scan_start_lsn(&self) -> Lsn {
    self.scan_start_lsn
  }

  /// LSN of the last record read, or the one before the first record the
  /// tail waits for.
  pub fn last_lsn(&self) -> Lsn {
    self.next_lsn.saturating_sub(1)
  }

  /// Passes the records appended since the last read to `visit`, in
  /// order. When nothing was appended this costs a `stat` of the file
  /// read last and one of the name the next file would have. Fails with
  /// any error `visit` returns; check [`TailRead::lost`].
  pub fn read_more<F>(&mut self, mut visit: F) -> Result<TailRead>
  where
    F: FnMut(Lsn, &[u8]) -> Result<()>,
  {
    let Some(mut at) = self.at else {
      // No file yet: look again.
      return self.read_listed(self.next_lsn, false, visit);
    };
    let mut out = TailRead::default();
    loop {
      let path = segment_path(&self.dir, at.first_lsn);
      let len = match std::fs::metadata(&path) {
        Ok(m) => m.len(),
        Err(e) if gone(&e) => {
          out.lost = Some(format!("{} is gone", path.display()));
          return Ok(out);
        }
        Err(e) => return Err(e.into()),
      };
      if len < at.offset {
        out.lost = Some(format!(
          "{} was cut to {len} bytes, below the {} bytes read",
          path.display(),
          at.offset
        ));
        return Ok(out);
      }
      if len > at.offset {
        let Some(buf) = read_from(&path, at.offset)? else {
          out.lost = Some(format!("{} is gone", path.display()));
          return Ok(out);
        };
        let next = self.next_lsn;
        let end = scan_records_from(&buf, 0, next, Lsn::MAX, |lsn, p| {
          out.records += 1;
          visit(lsn, p)
        })?;
        at.offset += end.offset as u64;
        self.next_lsn = end.next_lsn;
        self.at = Some(at);
        if end.stop.is_some() {
          // A record being written: read it next time.
          return Ok(out);
        }
      }
      // The file read so far ends with a whole record: the writer may
      // have moved on to the next file, named after the next LSN.
      let first_lsn = self.next_lsn.max(self.floor);
      if first_lsn == at.first_lsn {
        // A file without records yet: the next one cannot exist.
        return Ok(out);
      }
      let next_path = segment_path(&self.dir, first_lsn);
      match std::fs::metadata(&next_path) {
        Ok(_) => {}
        Err(e) if gone(&e) => return Ok(out),
        Err(e) => return Err(e.into()),
      }
      let prev_end = self.next_lsn - 1;
      let chain = Chain::Exactly(prev_end);
      match self.read_file(&next_path, first_lsn, chain, |l, p| {
        out.records += 1;
        visit(l, p)
      })? {
        FileEnd::Read { offset, torn } => {
          at = At { first_lsn, offset };
          self.at = Some(at);
          if torn {
            return Ok(out);
          }
        }
        FileEnd::Unborn => return Ok(out),
        FileEnd::Lost(why) => {
          out.lost = Some(why);
          return Ok(out);
        }
      }
    }
  }

  /// Lists the log's files and reads every record from `from` on, as
  /// [`Tail::open`] does (`first`), or to continue a tail that had no
  /// file yet.
  fn read_listed<F>(
    &mut self,
    from: Lsn,
    first: bool,
    mut visit: F,
  ) -> Result<TailRead>
  where
    F: FnMut(Lsn, &[u8]) -> Result<()>,
  {
    let mut out = TailRead::default();
    let segs = list_segments(&self.dir)?;
    if segs.is_empty() {
      return Ok(out);
    }
    let last = segs.len() - 1;
    let start = segs
      .iter()
      .rposition(|s| s.first_lsn <= from)
      .unwrap_or(0)
      .min(last);
    if first {
      self.scan_start_lsn = segs[start].first_lsn;
    }
    // A first file that starts after `from` must not follow records at
    // or after `from` (checked before any record is visited): those are
    // gone. Continuing a live state, it must follow exactly the record
    // before `from` (a deliberate skip ahead).
    let gap = segs[start].first_lsn > from;
    let mut chain = match (gap, first) {
      (false, _) => Chain::Any,
      (true, true) => Chain::AtMost(from - 1),
      (true, false) => Chain::Exactly(from - 1),
    };
    for (i, seg) in segs.iter().enumerate().skip(start) {
      let end = self.read_file(&seg.path, seg.first_lsn, chain, |l, p| {
        if l >= from {
          out.records += 1;
          visit(l, p)
        } else {
          Ok(())
        }
      })?;
      match end {
        FileEnd::Read { offset, torn } => {
          self.at = Some(At {
            first_lsn: seg.first_lsn,
            offset,
          });
          chain = Chain::Exactly(self.next_lsn - 1);
          if torn {
            if i != last {
              out.lost = Some(format!(
                "{} ends in an incomplete record, and {} follows it",
                seg.path.display(),
                segs[i + 1].path.display()
              ));
            }
            return Ok(out);
          }
        }
        // Being created; unless it starts after `from` (then its header
        // must show that nothing is missing before it).
        FileEnd::Unborn if i == last && !(i == start && gap) => {
          return Ok(out);
        }
        FileEnd::Unborn => {
          out.lost = Some(format!(
            "{} has an incomplete header, and newer files follow it",
            seg.path.display()
          ));
          return Ok(out);
        }
        FileEnd::Lost(why) => {
          out.lost = Some(why);
          return Ok(out);
        }
      }
    }
    Ok(out)
  }

  /// Reads the whole file `path`, which must start at `first_lsn` and
  /// continue the log as `chain` says; passes its records to `visit` and
  /// moves `next_lsn` past them.
  fn read_file<F>(
    &mut self,
    path: &Path,
    first_lsn: Lsn,
    chain: Chain,
    mut visit: F,
  ) -> Result<FileEnd>
  where
    F: FnMut(Lsn, &[u8]) -> Result<()>,
  {
    let Some(bytes) = read_from(path, 0)? else {
      return Ok(FileEnd::Lost(format!("{} is gone", path.display())));
    };
    check_not_newer(path, &bytes)?;
    let header = match decode_header(&bytes) {
      Ok(h) => h,
      // The writer creates a file and then writes its header.
      Err(_) if bytes.len() < HEADER_LEN => return Ok(FileEnd::Unborn),
      Err(why) => {
        return Ok(FileEnd::Lost(format!("{}: {why}", path.display())));
      }
    };
    if header.first_lsn != first_lsn {
      return Ok(FileEnd::Lost(format!(
        "{}: header says first LSN {}",
        path.display(),
        header.first_lsn
      )));
    }
    let broken = match chain {
      Chain::Any => None,
      Chain::Exactly(pe) => (header.prev_lsn != pe).then(|| {
        format!(
          "{} continues from LSN {}, but the log read ends at {pe}",
          path.display(),
          header.prev_lsn
        )
      }),
      Chain::AtMost(pe) => (header.prev_lsn > pe).then(|| {
        format!(
          "{} continues from LSN {}: the records from LSN {} on are gone",
          path.display(),
          header.prev_lsn,
          pe + 1
        )
      }),
    };
    if let Some(why) = broken {
      return Ok(FileEnd::Lost(why));
    }
    let end =
      scan_records_from(&bytes, HEADER_LEN, first_lsn, Lsn::MAX, &mut visit)?;
    self.next_lsn = end.next_lsn;
    Ok(FileEnd::Read {
      offset: end.offset as u64,
      torn: end.stop.is_some(),
    })
  }
}
