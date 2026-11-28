//! Online backup and restore.
//!
//! A backup is a database directory: `collections/<name>/` with one
//! manifest, the segment and tombstone files it names, and the
//! write-ahead log from the manifest's checkpoint on (see
//! `Core::backup_into` for how one collection is captured consistently
//! while it keeps serving). Restoring is opening that directory, or
//! copying it into place with [`restore`].
//!
//! # Crash safety
//!
//! The source directory is only read: segment files are hard-linked
//! (which adds directory entries in the target, not in the source) or
//! copied, log files are copied. The target is marked unfinished before
//! anything else is written to it: the first file created there is
//! [`INCOMPLETE_MARKER`], made durable before any data, and it is
//! removed last, after every file and directory of the backup is fsynced
//! and [`BACKUP_INFO`] is written. [`crate::Database::open`],
//! [`crate::check`] and [`restore`] refuse a directory holding the
//! marker, so a crash at any point leaves the source as it was and the
//! target clearly incomplete, never a database that opens with part of
//! the data.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use muninn_core::{Error, Result};
use muninn_store::fs::{sync_dir, write_atomic};

use crate::collection::Collection;
use crate::options::{Failpoint, Options};

/// File in a backup (or restore) target that marks it unfinished. It is
/// created first and removed last; a directory holding it is refused by
/// [`crate::Database::open`], [`crate::check`] and [`restore`].
pub const INCOMPLETE_MARKER: &str = "INCOMPLETE";

/// File written into a finished backup, describing it (JSON).
pub const BACKUP_INFO: &str = "BACKUP.json";

const MARKER_TEXT: &str = "This directory is an unfinished muninn backup or \
  restore: it was interrupted, or is still being written. It cannot be \
  opened. Delete the directory and run the backup (or restore) again.\n";

/// How to make a backup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BackupOptions {
  /// Copy segment files even when they could be hard-linked. By default
  /// a backup on the same file system as the database hard-links them:
  /// instant and without extra disk space, which is safe because muninn
  /// never changes a segment file after writing it, but such a backup
  /// shares the disk (and its failures) with the database.
  pub copy: bool,
  /// Back up only these collections (by default, all of them).
  pub collections: Option<Vec<String>>,
}

/// One collection in a backup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CollectionBackup {
  /// The collection's name.
  pub name: String,
  /// Log sequence number of the last write in the backup. Every write
  /// acknowledged before the backup started is included.
  pub last_lsn: u64,
  /// Writes up to this log sequence number are in the backup's segments;
  /// opening the backup replays the rest from its log.
  pub checkpoint_lsn: u64,
  /// Segments in the backup.
  pub segments: usize,
  /// Files in the backup.
  pub files: usize,
  /// Of those, files hard-linked rather than copied.
  pub linked: usize,
  /// Bytes of all files.
  pub bytes: u64,
}

/// What a backup wrote.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BackupReport {
  /// The backup directory.
  pub path: PathBuf,
  /// The collections in it.
  pub collections: Vec<CollectionBackup>,
  /// Collections not backed up, with the reason: ones that could not be
  /// opened (damaged files), and ones dropped while the backup ran.
  pub skipped: Vec<(String, String)>,
  /// Time the backup took.
  pub elapsed: Duration,
}

/// What [`restore`] wrote.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RestoreReport {
  /// The new data directory.
  pub path: PathBuf,
  /// Collections restored.
  pub collections: usize,
  /// Files copied.
  pub files: usize,
  /// Bytes copied.
  pub bytes: u64,
  /// Time the restore took.
  pub elapsed: Duration,
}

/// Hard-links files where possible, else copies them. After the first
/// failed link (another file system, or one without hard links) it only
/// copies.
pub(crate) struct Transfer {
  copy: AtomicBool,
}

impl Transfer {
  pub(crate) fn new(copy: bool) -> Self {
    Self {
      copy: AtomicBool::new(copy),
    }
  }

  /// Puts `src` at `dst`; returns its size and whether it was linked.
  pub(crate) fn link_or_copy(
    &self,
    src: &Path,
    dst: &Path,
  ) -> Result<(u64, bool)> {
    if !self.copy.load(Ordering::Relaxed) {
      match std::fs::hard_link(src, dst) {
        Ok(()) => return Ok((std::fs::metadata(dst)?.len(), true)),
        Err(e)
          if matches!(
            e.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::AlreadyExists
          ) =>
        {
          return Err(e.into());
        }
        Err(_) => self.copy.store(true, Ordering::Relaxed),
      }
    }
    Ok((copy_file(src, dst, None)?, false))
  }
}

/// Copies `src` to the new file `dst` (only its first `len` bytes, if
/// given) and fsyncs the copy. Returns the bytes copied.
pub(crate) fn copy_file(
  src: &Path,
  dst: &Path,
  len: Option<u64>,
) -> Result<u64> {
  let mut from = File::open(src)?;
  let mut to = OpenOptions::new().write(true).create_new(true).open(dst)?;
  let n = match len {
    Some(len) => {
      let n = std::io::copy(&mut (&mut from).take(len), &mut to)?;
      if n != len {
        return Err(Error::Io(std::io::Error::new(
          std::io::ErrorKind::UnexpectedEof,
          format!("{} is shorter than {len} bytes", src.display()),
        )));
      }
      n
    }
    None => std::io::copy(&mut from, &mut to)?,
  };
  to.sync_all()?;
  Ok(n)
}

/// A backup or restore target being written.
struct Target {
  path: PathBuf,
  /// The directory did not exist before (else it existed and was empty).
  created: bool,
}

impl Target {
  /// Claims `path`, which must not exist or be an empty directory, and
  /// must not overlap `source`; writes the marker before anything else.
  fn prepare(path: &Path, source: &Path) -> Result<Target> {
    let created = match std::fs::read_dir(path) {
      Ok(mut entries) => {
        if entries.next().is_some() {
          return Err(Error::AlreadyExists(format!(
            "{} is not empty (backups and restores never overwrite \
             anything); target",
            path.display()
          )));
        }
        false
      }
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
        std::fs::create_dir_all(path)?;
        if let Some(parent) =
          path.parent().filter(|p| !p.as_os_str().is_empty())
        {
          sync_dir(parent)?;
        }
        true
      }
      Err(e) => {
        return Err(Error::Io(std::io::Error::new(
          e.kind(),
          format!("target {}: {e}", path.display()),
        )));
      }
    };
    let t = Target {
      path: path.to_path_buf(),
      created,
    };
    let (ct, cs) =
      (std::fs::canonicalize(path)?, std::fs::canonicalize(source)?);
    if ct.starts_with(&cs) || cs.starts_with(&ct) {
      t.abandon();
      return Err(Error::invalid(format!(
        "target {} and {} overlap; choose a directory outside of it",
        path.display(),
        source.display()
      )));
    }
    if let Err(e) =
      write_atomic(&path.join(INCOMPLETE_MARKER), MARKER_TEXT.as_bytes())
    {
      t.abandon();
      return Err(e);
    }
    Ok(t)
  }

  /// Marks the target finished. Everything in it must be durable.
  fn finish(&self) -> Result<()> {
    std::fs::remove_file(self.path.join(INCOMPLETE_MARKER))?;
    sync_dir(&self.path)
  }

  /// Removes what was written, best effort, after an error.
  fn abandon(&self) {
    if self.created {
      let _ = std::fs::remove_dir_all(&self.path);
      return;
    }
    // An existing directory (a mount point, say) stays; it was empty.
    if let Ok(entries) = std::fs::read_dir(&self.path) {
      for e in entries.flatten() {
        let p = e.path();
        if p.file_name().is_some_and(|n| n == INCOMPLETE_MARKER) {
          continue;
        }
        let _ = if e.file_type().is_ok_and(|t| t.is_dir()) {
          std::fs::remove_dir_all(&p)
        } else {
          std::fs::remove_file(&p)
        };
      }
    }
    let _ = std::fs::remove_file(self.path.join(INCOMPLETE_MARKER));
  }
}

fn unix_millis() -> u64 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Backs up `entries` (collections, or why they could not be opened) of
/// the database in `source` into `target`; see the module docs.
pub(crate) fn backup_collections(
  target: &Path,
  source: &Path,
  opts: &Options,
  entries: Vec<(String, Result<Collection>)>,
  bopts: &BackupOptions,
) -> Result<BackupReport> {
  let start = Instant::now();
  let t = Target::prepare(target, source)?;
  let mut crashed = false;
  let res = (|| -> Result<BackupReport> {
    let cdir = t.path.join(crate::database::COLLECTIONS_DIR);
    std::fs::create_dir(&cdir)?;
    let xfer = Transfer::new(bopts.copy);
    let mut report = BackupReport {
      path: t.path.clone(),
      ..BackupReport::default()
    };
    for (name, c) in entries {
      let c = match c {
        Ok(c) => c,
        Err(e) => {
          report.skipped.push((name, e.to_string()));
          continue;
        }
      };
      let dst = cdir.join(&name);
      match c.h.core.backup_into(&dst, &xfer) {
        Ok(r) => report.collections.push(r),
        // Dropped while the backup ran: its files are gone.
        Err(Error::NotFound(m)) => {
          let _ = std::fs::remove_dir_all(&dst);
          report
            .skipped
            .push((name, format!("{m} during the backup")));
        }
        Err(e) => return Err(e),
      }
      if opts.failpoint == Some(Failpoint::CrashDuringBackup) {
        crashed = true;
        return Err(Error::Io(std::io::Error::other(
          "failpoint CrashDuringBackup",
        )));
      }
    }
    sync_dir(&cdir)?;
    report.elapsed = start.elapsed();
    write_atomic(&t.path.join(BACKUP_INFO), &info_json(&report))?;
    Ok(report)
  })();
  match res.and_then(|r| t.finish().map(|()| r)) {
    Ok(mut r) => {
      r.elapsed = start.elapsed();
      Ok(r)
    }
    Err(e) => {
      if !crashed {
        t.abandon();
      }
      Err(e)
    }
  }
}

fn info_json(r: &BackupReport) -> Vec<u8> {
  let collections: serde_json::Map<String, serde_json::Value> = r
    .collections
    .iter()
    .map(|c| {
      (
        c.name.clone(),
        serde_json::json!({
          "last_lsn": c.last_lsn,
          "checkpoint_lsn": c.checkpoint_lsn,
          "segments": c.segments,
          "files": c.files,
          "bytes": c.bytes,
        }),
      )
    })
    .collect();
  let skipped: serde_json::Map<String, serde_json::Value> = r
    .skipped
    .iter()
    .map(|(n, why)| (n.clone(), serde_json::Value::String(why.clone())))
    .collect();
  let v = serde_json::json!({
    "format": 1,
    "muninn_version": env!("CARGO_PKG_VERSION"),
    "created_unix_ms": unix_millis(),
    "duration_ms": u64::try_from(r.elapsed.as_millis()).unwrap_or(u64::MAX),
    "collections": collections,
    "skipped": skipped,
  });
  let mut out = serde_json::to_vec_pretty(&v).unwrap_or_default();
  out.push(b'\n');
  out
}

/// Restores the backup in `backup` as a new database directory `data`
/// (which must not exist, or be empty). The backup is verified first
/// with [`crate::check`] and refused if it has problems or is
/// unfinished; then every file is copied (never linked) and fsynced, under
/// the same unfinished-marker protocol as a backup. The backup itself is
/// not changed and can be restored again.
///
/// Opening the backup directory directly also restores it, but then it
/// becomes the live database and changes as it is used.
pub fn restore(
  backup: impl AsRef<Path>,
  data: impl AsRef<Path>,
) -> Result<RestoreReport> {
  let (backup, data) = (backup.as_ref(), data.as_ref());
  let start = Instant::now();
  let check = crate::check::check(backup)?;
  if !check.is_ok() {
    let first = check.all_problems().into_iter().next().unwrap_or_default();
    return Err(Error::corrupt(format!(
      "{} failed verification with {} problem(s), the first: {first}",
      backup.display(),
      check.problem_count()
    )));
  }
  let t = Target::prepare(data, backup)?;
  let mut report = RestoreReport {
    path: data.to_path_buf(),
    collections: check.collections.len(),
    ..RestoreReport::default()
  };
  let res =
    copy_tree(backup, data, true, &mut report).and_then(|()| t.finish());
  match res {
    Ok(()) => {
      report.elapsed = start.elapsed();
      Ok(report)
    }
    Err(e) => {
      t.abandon();
      Err(e)
    }
  }
}

/// Copies the directory tree `from` into the existing directory `to`,
/// fsyncing every file and directory. At the top level, the lock file,
/// the marker and the backup description are left out.
fn copy_tree(
  from: &Path,
  to: &Path,
  top: bool,
  report: &mut RestoreReport,
) -> Result<()> {
  let mut entries: Vec<_> =
    std::fs::read_dir(from)?.collect::<std::io::Result<_>>()?;
  entries.sort_by_key(|e| e.file_name());
  for e in entries {
    let name = e.file_name();
    if top
      && [muninn_store::LOCK_FILE, INCOMPLETE_MARKER, BACKUP_INFO]
        .iter()
        .any(|n| name == *n)
    {
      continue;
    }
    let ty = e.file_type()?;
    let dst = to.join(&name);
    if ty.is_dir() {
      std::fs::create_dir(&dst)?;
      copy_tree(&e.path(), &dst, false, report)?;
    } else if ty.is_file() {
      report.bytes += copy_file(&e.path(), &dst, None)?;
      report.files += 1;
    }
  }
  sync_dir(to)
}
