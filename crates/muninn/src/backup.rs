//! Online backup and restore.
//!
//! A backup is a database directory: `collections/<name>/` with one
//! manifest, the segment and tombstone files it names, and the
//! write-ahead log from the manifest's checkpoint on (see
//! `Core::backup_into` for how one collection is captured consistently
//! while it keeps serving, and [`backup_offline`] for a database no one
//! has open). Restoring is opening that directory, or copying it into
//! place with [`restore`].
//!
//! # Crash safety
//!
//! The source directory is only read, by online and offline backups
//! alike: segment files are hard-linked
//! (which adds directory entries in the target, not in the source) or
//! copied, log files are copied. The target is marked unfinished before
//! anything else is written to it: the first file created there is
//! [`INCOMPLETE_MARKER`], created exclusively (two backups racing for one
//! target cannot both claim it) and made durable before any data, and it
//! is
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

use muninn_store::{Manifest, ManifestStore, manifest_file_name};

use crate::collection::{Collection, DROPPED_MARKER, WAL_DAMAGED, WAL_DIR};
use crate::options::Failpoint;
use crate::schema::Schema;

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
#[non_exhaustive]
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

impl BackupOptions {
  /// Sets [`BackupOptions::copy`].
  pub fn copy(mut self, copy: bool) -> Self {
    self.copy = copy;
    self
  }

  /// Sets [`BackupOptions::collections`].
  pub fn collections(mut self, names: Option<Vec<String>>) -> Self {
    self.collections = names;
    self
  }
}

/// One collection in a backup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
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
#[non_exhaustive]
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
#[non_exhaustive]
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

/// Creates `path` and every missing ancestor one level at a time,
/// fsyncing each new entry into its parent so the directories survive a
/// crash. Returns whether `path` itself was created by this call (false
/// if it already existed, possibly created concurrently by someone
/// else).
fn create_dirs_durably(path: &Path) -> Result<bool> {
  let mut missing = Vec::new();
  let mut at = path;
  while std::fs::symlink_metadata(at).is_err() {
    missing.push(at);
    match at.parent() {
      Some(p) if !p.as_os_str().is_empty() => at = p,
      _ => break,
    }
  }
  let mut created = false;
  for d in missing.into_iter().rev() {
    match std::fs::create_dir(d) {
      Ok(()) => {
        created = d == path;
        let parent = d.parent().filter(|p| !p.as_os_str().is_empty());
        sync_dir(parent.unwrap_or(Path::new(".")))?;
      }
      Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
        created = false;
      }
      Err(e) => return Err(e.into()),
    }
  }
  Ok(created)
}

/// A backup or restore target being written.
struct Target {
  path: PathBuf,
  /// This backup created the directory (else it existed and was empty).
  created: bool,
}

impl Target {
  /// Claims `path`, which must not exist or be an empty directory, and
  /// must not overlap `source`: creates it if needed, then creates the
  /// marker exclusively. Of several backups racing for one target, only
  /// one gets past the marker; the others fail without touching it.
  fn prepare(path: &Path, source: &Path) -> Result<Target> {
    let t = Self::make_dir(path)?;
    let (ct, cs) =
      (std::fs::canonicalize(path)?, std::fs::canonicalize(source)?);
    if ct.starts_with(&cs) || cs.starts_with(&ct) {
      t.remove_if_created();
      return Err(Error::invalid(format!(
        "target {} and {} overlap; choose a directory outside of it",
        path.display(),
        source.display()
      )));
    }
    if let Err(e) = t.claim() {
      t.remove_if_created();
      return Err(e);
    }
    Ok(t)
  }

  /// Ensures `path` is an empty directory, creating it (and its parents)
  /// if it does not exist.
  fn make_dir(path: &Path) -> Result<Target> {
    let not_empty = || {
      Error::AlreadyExists(format!(
        "{} is not empty (backups and restores never overwrite \
         anything); target",
        path.display()
      ))
    };
    let created = match std::fs::symlink_metadata(path) {
      Ok(m) if m.is_dir() => false,
      Ok(_) => return Err(not_empty()),
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
        create_dirs_durably(path)?
      }
      Err(e) => {
        return Err(Error::Io(std::io::Error::new(
          e.kind(),
          format!("target {}: {e}", path.display()),
        )));
      }
    };
    if !created && std::fs::read_dir(path)?.next().is_some() {
      return Err(not_empty());
    }
    Ok(Target {
      path: path.to_path_buf(),
      created,
    })
  }

  /// Creates the marker, failing if it exists (another backup holds the
  /// target), and makes it durable.
  fn claim(&self) -> Result<()> {
    use std::io::Write;
    let p = self.path.join(INCOMPLETE_MARKER);
    let mut f = OpenOptions::new()
      .write(true)
      .create_new(true)
      .open(&p)
      .map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
          Error::AlreadyExists(format!(
            "{} is being written by another backup or restore; target",
            self.path.display()
          ))
        } else {
          e.into()
        }
      })?;
    f.write_all(MARKER_TEXT.as_bytes())?;
    f.sync_all()?;
    sync_dir(&self.path)
  }

  /// Removes the directory if this backup created it and it is still
  /// empty (before the claim).
  fn remove_if_created(&self) {
    if self.created {
      let _ = std::fs::remove_dir(&self.path);
    }
  }

  /// Marks the target finished. Everything in it must be durable.
  fn finish(&self) -> Result<()> {
    std::fs::remove_file(self.path.join(INCOMPLETE_MARKER))?;
    sync_dir(&self.path)
  }

  /// Removes what this backup wrote, best effort, after an error. Only
  /// called after a successful claim, so everything in the directory
  /// besides was written by this backup: the directory was empty when it
  /// was claimed, and nothing else gets past the marker.
  fn abandon(&self) {
    if self.created {
      let _ = std::fs::remove_dir_all(&self.path);
      return;
    }
    // An existing directory (a mount point, say) stays, emptied again.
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

/// Writes one collection's backup into `dst` (a new directory): the
/// files `m` names, taken from `src` (linked or copied), the log files
/// `wal` (copied, each up to its length if given), and `m` itself.
pub(crate) fn write_collection(
  name: &str,
  src: &Path,
  dst: &Path,
  xfer: &Transfer,
  m: &Manifest,
  wal: &[(PathBuf, Option<u64>)],
  last_lsn: u64,
) -> Result<CollectionBackup> {
  let wal_dst = dst.join(WAL_DIR);
  std::fs::create_dir_all(&wal_dst)?;
  let mut out = CollectionBackup {
    name: name.to_string(),
    last_lsn,
    checkpoint_lsn: m.wal_checkpoint_lsn,
    segments: m.segments.len(),
    ..CollectionBackup::default()
  };
  for f in m.referenced_files() {
    let (bytes, linked) = xfer.link_or_copy(&src.join(f), &dst.join(f))?;
    out.files += 1;
    out.bytes += bytes;
    out.linked += usize::from(linked);
  }
  for (path, len) in wal {
    let file = path
      .file_name()
      .ok_or_else(|| Error::invalid("log segment without a file name"))?;
    out.bytes += copy_file(path, &wal_dst.join(file), *len)?;
    out.files += 1;
  }
  let manifest = m.encode()?;
  write_atomic(&dst.join(manifest_file_name(m.generation)), &manifest)?;
  out.files += 1;
  out.bytes += manifest.len() as u64;
  sync_dir(&wal_dst)?;
  sync_dir(dst)?;
  Ok(out)
}

/// Where a collection in a backup comes from.
pub(crate) enum Source {
  /// An open collection, or why it could not be opened.
  Live(Result<Collection>),
  /// The directory of a collection of a database no one has open.
  Offline(PathBuf),
}

/// Backs up `entries` of the database in `source` into `target`; see the
/// module docs. `failpoint` comes from the source's options.
pub(crate) fn backup_collections(
  target: &Path,
  source: &Path,
  failpoint: Option<Failpoint>,
  entries: Vec<(String, Source)>,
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
    for (name, src) in entries {
      let dst = cdir.join(&name);
      let r = match src {
        Source::Live(Err(e)) => Ok(Err(e.to_string())),
        Source::Live(Ok(c)) => match c.h.core.backup_into(&dst, &xfer) {
          Ok(r) => Ok(Ok(r)),
          // Dropped while the backup ran.
          Err(Error::NotFound(m)) => Ok(Err(format!("{m} during the backup"))),
          Err(e) => Err(e),
        },
        Source::Offline(dir) => offline_collection(&name, &dir, &dst, &xfer),
      };
      match r? {
        Ok(r) => report.collections.push(r),
        Err(why) => {
          let _ = std::fs::remove_dir_all(&dst);
          report.skipped.push((name, why));
        }
      }
      if failpoint == Some(Failpoint::CrashDuringBackup) {
        crashed = true;
        return Err(Error::Io(std::io::Error::other(
          "failpoint CrashDuringBackup",
        )));
      }
    }
    sync_dir(&cdir)?;
    // Empty lock files, so that read-only openers can lock the backup
    // even where it is read-only later (see `DirLock::acquire_shared`).
    muninn_store::DirLock::create_files(&t.path)?;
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

/// Backs up the database in `source`, which must not be open in any
/// process, without writing anything to it: no recovery runs, no lock
/// file is written, nothing is cut, cleaned up or flushed. For each
/// collection it copies the newest readable manifest, the files it
/// names (hard-linked where possible, see [`BackupOptions::copy`]) and
/// the write-ahead log after the manifest's checkpoint exactly as it is
/// on disk, so opening the backup performs the recovery that opening the
/// source would have performed, on the copy. A partly written last log
/// record (what a crash leaves) is copied too and cut when the backup is
/// opened.
///
/// Collections that opening would refuse (damage in the middle of the
/// log, no readable manifest, a log record that cannot be decoded) are
/// not backed up; they are listed in [`BackupReport::skipped`]; run
/// [`crate::check`] on the source for details. Fails with an I/O error of
/// kind `WouldBlock` if a muninn process has `source` open for writing:
/// back up through it instead ([`crate::Database::backup_to`], or the
/// server's backup endpoint). Read-only openers may keep it open.
pub fn backup_offline(
  source: impl AsRef<Path>,
  target: impl AsRef<Path>,
  opts: &BackupOptions,
) -> Result<BackupReport> {
  let source = source.as_ref();
  let cdir = source.join(crate::database::COLLECTIONS_DIR);
  if !cdir.is_dir() {
    return Err(Error::invalid(format!(
      "{} is not a muninn data directory",
      source.display()
    )));
  }
  if source.join(INCOMPLETE_MARKER).exists() {
    return Err(Error::corrupt(format!(
      "{} is an unfinished backup or restore ({INCOMPLETE_MARKER} exists)",
      source.display()
    )));
  }
  let _lock = crate::check::lock(source)?;
  let mut names = Vec::new();
  for e in std::fs::read_dir(&cdir)? {
    let e = e?;
    let Some(n) = e.file_name().to_str().map(String::from) else {
      continue;
    };
    if e.file_type()?.is_dir()
      && crate::database::check_name(&n).is_ok()
      && !e.path().join(DROPPED_MARKER).exists()
    {
      names.push(n);
    }
  }
  names.sort();
  if let Some(want) = &opts.collections {
    for w in want {
      if !names.contains(w) {
        return Err(Error::NotFound(format!("collection {w:?}")));
      }
    }
    names.retain(|n| want.contains(n));
  }
  let entries = names
    .into_iter()
    .map(|n| {
      let dir = cdir.join(&n);
      (n, Source::Offline(dir))
    })
    .collect();
  backup_collections(target.as_ref(), source, None, entries, opts)
}

/// Backs up the collection directory `dir` of a closed database without
/// writing to it. `Ok(Err(reason))`: opening would refuse it, skipped.
fn offline_collection(
  name: &str,
  dir: &Path,
  dst: &Path,
  xfer: &Transfer,
) -> Result<std::result::Result<CollectionBackup, String>> {
  if let Ok(msg) = std::fs::read_to_string(dir.join(WAL_DAMAGED)) {
    return Ok(Err(format!("{WAL_DAMAGED}: {}", msg.trim())));
  }
  // Reading the manifests writes nothing.
  let m = match ManifestStore::open(dir) {
    Ok((_, Some(m))) => m,
    Ok((_, None)) => return Ok(Err("it has no manifest".into())),
    Err(Error::Io(e)) => return Err(Error::Io(e)),
    Err(e) => return Ok(Err(e.to_string())),
  };
  let schema = match Schema::from_stored(&m.schema) {
    Ok(s) => s,
    Err(e) => return Ok(Err(format!("invalid schema: {e}"))),
  };
  for e in &m.segments {
    if let Err(err) = crate::segment::check_roles(e, &schema) {
      return Ok(Err(err.to_string()));
    }
  }
  let cp = m.wal_checkpoint_lsn;
  let mut undecodable = None;
  let ins =
    match muninn_store::wal::inspect(&dir.join(WAL_DIR), cp + 1, |lsn, rec| {
      if let Err(e) = crate::codec::decode(rec, &schema) {
        undecodable
          .get_or_insert(format!("log record {lsn} cannot be decoded: {e}"));
      }
      Ok(())
    }) {
      Ok(ins) => ins,
      // Opening would start a new, empty log.
      Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
        muninn_store::wal::Inspection::default()
      }
      // Opening would refuse a log from a newer muninn.
      Err(Error::Unsupported(m)) => return Ok(Err(m)),
      Err(e) => return Err(e),
    };
  if let Some(why) = undecodable {
    return Ok(Err(why));
  }
  let last = if ins.segments.is_empty() {
    cp
  } else {
    ins.last_lsn.max(cp)
  };
  if !ins.segments.is_empty()
    && ins.scan_start_lsn > cp + 1
    && last >= ins.scan_start_lsn
  {
    return Ok(Err(format!(
      "the write-ahead log lacks records {} to {} after the last checkpoint",
      cp + 1,
      ins.scan_start_lsn - 1
    )));
  }
  if !ins.would_discard.is_empty() {
    return Ok(Err(
      "the write-ahead log is damaged before its end; run muninn check".into(),
    ));
  }
  let segs = &ins.segments;
  let wal: Vec<(PathBuf, Option<u64>)> = segs
    .iter()
    .enumerate()
    .filter(|(i, _)| segs.get(i + 1).is_none_or(|n| n.first_lsn > cp + 1))
    .map(|(_, s)| (s.path.clone(), None))
    .collect();
  write_collection(name, dir, dst, xfer, &m, &wal, last).map(Ok)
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
  let res = copy_tree(backup, data, true, &mut report)
    .and_then(|()| muninn_store::DirLock::create_files(data))
    .and_then(|()| t.finish());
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
/// fsyncing every file and directory. At the top level, the lock files,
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
      && [
        muninn_store::LOCK_FILE,
        muninn_store::TURN_FILE,
        INCOMPLETE_MARKER,
        BACKUP_INFO,
      ]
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

#[cfg(test)]
mod tests {
  use super::*;

  fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir()
      .join(format!("muninn-backup-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
  }

  /// Two backups that both found the target empty race for it: only the
  /// first claims it, and the second's failure leaves the first's files
  /// alone.
  #[test]
  fn only_one_backup_claims_a_target() {
    let root = scratch("claim");
    let t = root.join("a").join("b").join("target");
    let first = Target::make_dir(&t).unwrap();
    assert!(first.created);
    let second = Target::make_dir(&t).unwrap();
    assert!(!second.created);
    first.claim().unwrap();
    std::fs::write(t.join("data"), b"first backup's file").unwrap();
    let e = second.claim().unwrap_err();
    assert!(matches!(e, Error::AlreadyExists(_)), "{e}");
    assert!(t.join("data").exists());
    assert!(t.join(INCOMPLETE_MARKER).exists());
    // A third, later backup sees a non-empty target.
    assert!(matches!(
      Target::prepare(&t, &root.join("a")),
      Err(Error::AlreadyExists(_)) | Err(Error::InvalidArgument(_))
    ));
    first.abandon();
    assert!(!t.exists());
    let _ = std::fs::remove_dir_all(&root);
  }

  #[test]
  fn creates_every_missing_level() {
    let root = scratch("levels");
    let t = root.join("x").join("y").join("z");
    assert!(create_dirs_durably(&t).unwrap());
    assert!(t.is_dir());
    assert!(!create_dirs_durably(&t).unwrap());
    let _ = std::fs::remove_dir_all(&root);
  }
}
