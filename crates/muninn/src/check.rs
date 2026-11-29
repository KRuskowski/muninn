//! Read-only integrity verification of a database directory.
//!
//! [`check`] opens every file a database needs and verifies it the way
//! opening the database would, and more: the full CRC-32C of every
//! container file (opening only checks structure, to stay fast), the
//! structure of every segment, tombstone file and manifest, that the
//! manifests agree with the files present, and the write-ahead log's
//! chain of segments, its record checksums and that every record after
//! the checkpoint decodes. It changes nothing: no lock file is written,
//! no log is replayed or cut, no file is removed.
//!
//! Findings are *problems* (damage: opening fails, refuses, or would
//! lose data) or *notes* (harmless leftovers that the next open cleans
//! up, such as the partly written last log record a crash leaves).

use std::collections::HashSet;
use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};

use muninn_core::container::Container;
use muninn_core::{Error, Result};
use muninn_store::{
  KEEP_MANIFESTS, LOCK_FILE, MANIFEST_PREFIX, Manifest, map_file,
  read_tombstones,
};

use crate::backup::{BACKUP_INFO, INCOMPLETE_MARKER};
use crate::collection::{DROPPED_MARKER, WAL_DAMAGED, WAL_DIR};
use crate::database::{COLLECTIONS_DIR, check_name, is_leftover_name};
use crate::schema::Schema;
use crate::segment::Segment;

/// The result of [`check`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CheckReport {
  /// The directory checked.
  pub path: PathBuf,
  /// Problems with the database as a whole.
  pub problems: Vec<String>,
  /// Harmless findings about the database as a whole.
  pub notes: Vec<String>,
  /// Every collection directory, sorted by name.
  pub collections: Vec<CollectionCheck>,
}

impl CheckReport {
  /// True if no problem was found (notes are fine).
  pub fn is_ok(&self) -> bool {
    self.problem_count() == 0
  }

  /// Problems found, in the database and all collections.
  pub fn problem_count(&self) -> usize {
    self.problems.len()
      + self
        .collections
        .iter()
        .map(|c| c.problems.len())
        .sum::<usize>()
  }

  /// Every problem, prefixed with its collection's name.
  pub fn all_problems(&self) -> Vec<String> {
    let mut v = self.problems.clone();
    for c in &self.collections {
      v.extend(c.problems.iter().map(|p| format!("{}: {p}", c.name)));
    }
    v
  }
}

/// What [`check`] found in one collection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CollectionCheck {
  /// The collection's name.
  pub name: String,
  /// Damage: opening fails, refuses, or would lose data.
  pub problems: Vec<String>,
  /// Harmless findings, cleaned up when the database is next opened.
  pub notes: Vec<String>,
  /// Segments in the current manifest.
  pub segments: usize,
  /// Documents in those segments, without deleted ones (documents only
  /// in the log are not counted).
  pub documents: u64,
  /// Container files whose checksum was verified.
  pub files_verified: usize,
  /// Their total size in bytes.
  pub bytes_verified: u64,
  /// Writes up to this log sequence number are in segments.
  pub checkpoint_lsn: u64,
  /// Log records after the checkpoint (replayed on open).
  pub log_records: u64,
  /// Log sequence number of the last write (in segments or the log).
  pub last_lsn: u64,
}

/// Verifies the database in `dir` without changing anything; see the
/// module docs. Fails (rather than reporting) only if `dir` cannot be
/// read at all, or if a running muninn has it open for writing: files
/// change under a writer, so stop it first, or check a backup instead.
/// Read-only openers ([`crate::Database::open_read_only`]) may keep it
/// open meanwhile.
pub fn check(dir: impl AsRef<Path>) -> Result<CheckReport> {
  let dir = dir.as_ref();
  if !std::fs::metadata(dir)?.is_dir() {
    return Err(Error::invalid(format!(
      "{} is not a directory",
      dir.display()
    )));
  }
  let _lock = lock(dir)?;
  let mut r = CheckReport {
    path: dir.to_path_buf(),
    ..CheckReport::default()
  };
  if dir.join(INCOMPLETE_MARKER).exists() {
    r.problems.push(format!(
      "{INCOMPLETE_MARKER} exists: this is an unfinished backup or restore \
       and cannot be opened; delete it and make it again"
    ));
  }
  if dir.join(BACKUP_INFO).is_file() {
    r.notes
      .push(format!("this is a backup (see {BACKUP_INFO})"));
  }
  let cdir = dir.join(COLLECTIONS_DIR);
  let entries = match std::fs::read_dir(&cdir) {
    Ok(e) => e,
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
      r.problems.push(format!(
        "no {COLLECTIONS_DIR} directory: not a muninn database"
      ));
      return Ok(r);
    }
    Err(e) => return Err(e.into()),
  };
  let mut entries: Vec<_> = entries.collect::<std::io::Result<_>>()?;
  entries.sort_by_key(|e| e.file_name());
  for e in entries {
    let name = e.file_name().to_string_lossy().into_owned();
    if !e.file_type()?.is_dir() {
      r.notes
        .push(format!("{COLLECTIONS_DIR}/{name}: unexpected file"));
    } else if is_leftover_name(&name) {
      r.notes.push(format!(
        "{COLLECTIONS_DIR}/{name}: left over from an interrupted create or \
         drop; deleted when the database is next opened"
      ));
    } else if check_name(&name).is_err() {
      r.notes.push(format!(
        "{COLLECTIONS_DIR}/{name}: ignored, not a valid collection name"
      ));
    } else {
      r.collections.push(check_collection(&e.path(), &name));
    }
  }
  Ok(r)
}

/// Takes the database lock shared, without creating or writing the lock
/// file: readers ([`crate::Database::open_read_only`]) may keep the
/// database open meanwhile, but nothing can open it for writing while it
/// is checked. `None` if there is no lock file (a backup, say).
pub(crate) fn lock(dir: &Path) -> Result<Option<File>> {
  let f = match File::open(dir.join(LOCK_FILE)) {
    Ok(f) => f,
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
    Err(e) => return Err(e.into()),
  };
  match f.try_lock_shared() {
    Ok(()) => Ok(Some(f)),
    Err(TryLockError::WouldBlock) => Err(Error::Io(std::io::Error::new(
      std::io::ErrorKind::WouldBlock,
      format!(
        "{} is open for writing in a running muninn (server or command); \
         stop it first, open it read-only, or check a backup of it",
        dir.display()
      ),
    ))),
    Err(TryLockError::Error(e)) => Err(e.into()),
  }
}

/// Opens a container file and verifies its checksum; returns its size.
fn verify_container(path: &Path) -> Result<u64> {
  let region = map_file(path).map_err(|e| match e {
    Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
      Error::corrupt("the file is missing")
    }
    e => e,
  })?;
  let len = region.len() as u64;
  Container::open(region)?.verify_checksum()?;
  Ok(len)
}

fn manifest_generation(name: &str) -> Option<u64> {
  let g = name.strip_prefix(MANIFEST_PREFIX)?;
  if g.is_empty() || !g.bytes().all(|b| b.is_ascii_digit()) {
    return None;
  }
  g.parse().ok()
}

fn segment_id(name: &str) -> Option<u64> {
  let rest = name.strip_prefix("seg-")?;
  let digits = &rest[..rest.find('.').unwrap_or(rest.len())];
  if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
    return None;
  }
  digits.parse().ok()
}

fn check_collection(dir: &Path, name: &str) -> CollectionCheck {
  let mut c = CollectionCheck {
    name: name.to_string(),
    ..CollectionCheck::default()
  };
  if dir.join(DROPPED_MARKER).exists() {
    c.notes.push(
      "dropped; its files are deleted when the database is next opened".into(),
    );
    return c;
  }
  if let Err(e) = check_collection_files(dir, &mut c) {
    c.problems.push(format!("cannot be read: {e}"));
  }
  c
}

fn check_collection_files(dir: &Path, c: &mut CollectionCheck) -> Result<()> {
  match std::fs::read_to_string(dir.join(WAL_DAMAGED)) {
    Ok(msg) => c.problems.push(format!(
      "{WAL_DAMAGED} exists, so opening refuses this collection: {}",
      msg.trim()
    )),
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
    Err(e) => return Err(e.into()),
  }
  let mut generations = Vec::new();
  let mut names = Vec::new();
  for e in std::fs::read_dir(dir)? {
    let e = e?;
    let n = e.file_name().to_string_lossy().into_owned();
    if let Some(g) = manifest_generation(&n) {
      generations.push((g, n));
    } else if e.file_type()?.is_file() {
      names.push(n);
    }
  }
  names.sort();
  if generations.is_empty() {
    c.problems.push("has no manifest".into());
    return Ok(());
  }
  // The newest valid generations, as opening picks them.
  generations.sort_unstable_by(|a, b| b.cmp(a));
  let mut retained: Vec<Manifest> = Vec::new();
  for (g, n) in &generations {
    if retained.len() == KEEP_MANIFESTS {
      c.notes.push(format!(
        "{n}: superseded manifest, deleted when the database is next opened"
      ));
      continue;
    }
    match map_file(&dir.join(n)).and_then(Manifest::decode) {
      Ok(m) if m.generation == *g => retained.push(m),
      // As opening: a manifest from a newer muninn is refused, never
      // skipped for an older one (that would lose the newer changes).
      Err(Error::Unsupported(m)) => {
        c.problems.push(format!(
          "{n}: {m}; this version refuses to open the collection (nothing \
           is damaged: open it with the newer muninn)"
        ));
        return Ok(());
      }
      Ok(m) => c.problems.push(format!(
        "{n} holds generation {} instead of {g}",
        m.generation
      )),
      Err(e) => c.problems.push(format!(
        "{n} is damaged ({e}); opening falls back to an older manifest, \
         losing the changes it recorded"
      )),
    }
  }
  let Some(m) = retained.first().cloned() else {
    c.problems.push(
      "no manifest is readable, so the collection cannot be opened".into(),
    );
    return Ok(());
  };
  c.checkpoint_lsn = m.wal_checkpoint_lsn;
  c.last_lsn = m.wal_checkpoint_lsn;
  let schema = match Schema::from_stored(&m.schema) {
    Ok(s) => s,
    Err(e) => {
      c.problems
        .push(format!("the manifest's schema is invalid: {e}"));
      return Ok(());
    }
  };
  // As opening: files of roles this version does not know.
  for man in &retained {
    for e in &man.segments {
      if let Err(err) = crate::segment::check_roles(e, &schema) {
        c.problems.push(format!(
          "{err}; this version refuses to open the collection (nothing is \
           damaged: open it with the newer muninn)"
        ));
        return Ok(());
      }
    }
  }

  // Every file of every retained manifest, and every segment.
  let mut seen = HashSet::new();
  let mut failed = HashSet::new();
  let mut opened = HashSet::new();
  for (k, man) in retained.iter().enumerate() {
    let fallback = if k == 0 {
      ""
    } else {
      " (needed only if the newest manifest becomes unreadable)"
    };
    for f in man.referenced_files() {
      if !seen.insert(f.to_string()) {
        continue;
      }
      match verify_container(&dir.join(f)) {
        Ok(bytes) => {
          c.files_verified += 1;
          c.bytes_verified += bytes;
        }
        Err(e) => {
          failed.insert(f.to_string());
          c.problems.push(format!("{f}: {e}{fallback}"));
        }
      }
    }
    for e in &man.segments {
      let mut deleted = 0;
      if let Some(t) = &e.tombstones
        && !failed.contains(t)
      {
        match read_tombstones(&dir.join(t)) {
          Ok(ts) if ts.segment_id != e.id => c.problems.push(format!(
            "{t} belongs to segment {}, not {}{fallback}",
            ts.segment_id, e.id
          )),
          Ok(ts) if ts.deleted.capacity() as u64 > e.doc_count => {
            c.problems.push(format!(
              "{t} covers {} documents, segment {} has {}{fallback}",
              ts.deleted.capacity(),
              e.id,
              e.doc_count
            ));
          }
          Ok(ts) => deleted = ts.deleted.count() as u64,
          Err(err) => c.problems.push(format!("{t}: {err}{fallback}")),
        }
      }
      if k == 0 {
        c.segments += 1;
        c.documents += e.doc_count.saturating_sub(deleted);
      }
      if !opened.insert(e.id) || e.files.values().any(|f| failed.contains(f)) {
        continue;
      }
      if let Err(err) = Segment::open(dir, e, &schema) {
        c.problems
          .push(format!("segment {}: {err}{fallback}", e.id));
      }
    }
  }

  // Files no retained manifest names.
  for n in &names {
    if n.ends_with(muninn_store::fs::TEMP_SUFFIX) {
      c.notes.push(format!(
        "{n}: temporary file of an interrupted write, deleted when the \
         database is next opened"
      ));
    } else if let Some(id) = segment_id(n).filter(|_| !seen.contains(n)) {
      let why = if id >= m.next_segment_id {
        "written by an interrupted flush or merge"
      } else {
        "no longer used"
      };
      c.notes.push(format!(
        "{n}: {why}, deleted when the database is next opened"
      ));
    }
  }

  check_log(dir, &m, &schema, c);
  Ok(())
}

/// The write-ahead log after the checkpoint of `m`, judged the way
/// opening the collection would.
fn check_log(
  dir: &Path,
  m: &Manifest,
  schema: &Schema,
  c: &mut CollectionCheck,
) {
  let cp = m.wal_checkpoint_lsn;
  let mut undecodable = 0u64;
  let mut first_bad = None;
  // A record of a newer format is not damage (as `Core::open` judges it).
  let mut newer = None;
  let res =
    muninn_store::wal::inspect(&dir.join(WAL_DIR), cp + 1, |lsn, rec| {
      match crate::codec::decode(rec, schema) {
        Ok(_) => {}
        Err(Error::Unsupported(m)) => {
          newer.get_or_insert(format!("LSN {lsn}: {m}"));
        }
        Err(e) => {
          undecodable += 1;
          first_bad.get_or_insert(format!("LSN {lsn}: {e}"));
        }
      }
      Ok(())
    });
  let ins = match res {
    Ok(ins) => ins,
    Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
      c.problems.push(format!(
        "the write-ahead log directory {WAL_DIR} is missing: writes after \
         the last flush (LSN {cp}) cannot be recovered"
      ));
      return;
    }
    Err(Error::Unsupported(m)) => {
      c.problems.push(format!(
        "{m}; this version refuses to open the collection (nothing is \
         damaged: open it with the newer muninn)"
      ));
      return;
    }
    Err(e) => {
      c.problems.push(format!("write-ahead log: {e}"));
      return;
    }
  };
  c.log_records = ins.records_visited;
  if let Some(m) = newer {
    c.problems.push(format!(
      "the write-ahead log holds a record of a newer format ({m}); this \
       version refuses to open the collection (nothing is damaged: open it \
       with the newer muninn)"
    ));
  }
  if let Some(first) = first_bad {
    c.problems.push(format!(
      "{undecodable} log record(s) cannot be decoded, so opening fails; the \
       first at {first}"
    ));
  }
  // As `Core::open`: recovery ends the log at the last valid record, but
  // never below the checkpoint.
  let (scan_start, last) = if ins.segments.is_empty() {
    (cp + 1, cp)
  } else {
    (ins.scan_start_lsn, ins.last_lsn.max(cp))
  };
  c.last_lsn = last;
  if scan_start > cp + 1 && last >= scan_start {
    c.problems.push(format!(
      "the write-ahead log lacks records {} to {} after the last \
       checkpoint, so opening fails",
      cp + 1,
      scan_start - 1
    ));
  }
  // As `Core::open`, judged by where the records found end (`end_lsn`
  // there, `last_lsn` here), not by `last`, which never falls below the
  // checkpoint.
  let below_checkpoint = ins.cut.is_some() && ins.last_lsn < cp;
  let file = |p: &Path| {
    p.file_name()
      .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
  };
  if let Some(cut) = &ins.cut {
    let at = format!(
      "{} in {WAL_DIR}/{} at byte {}",
      cut.reason,
      file(&cut.segment),
      cut.offset
    );
    if !ins.would_discard.is_empty() || below_checkpoint {
      c.problems.push(format!(
        "the write-ahead log is damaged before its end ({at}); the writes \
         after it, in {} later file(s), would be lost, so opening refuses \
         the collection",
        ins.would_discard.len()
      ));
    } else {
      c.notes.push(format!(
        "the write-ahead log ends in a partly written record ({at}): \
         normal after a crash, cut when the database is next opened"
      ));
    }
  }
  for p in &ins.discarded_files {
    c.notes.push(format!(
      "{WAL_DIR}/{}: log file set aside by an earlier recovery",
      file(p)
    ));
  }
}
