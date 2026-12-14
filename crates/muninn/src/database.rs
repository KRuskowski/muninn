//! The database: a directory of collections.
//!
//! ```text
//! <dir>/LOCK                         the lock: one writer, or any number
//!                                    of read-only openers
//! <dir>/collections/<name>/          one collection (see muninn-store)
//! <dir>/INCOMPLETE                   unfinished backup or restore: the
//!                                    directory is refused
//! <dir>/BACKUP.json                  description of a finished backup
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use muninn_core::{Error, Result};
use muninn_store::DirLock;
use muninn_store::fs::sync_dir;

use crate::backup::{BackupOptions, BackupReport, INCOMPLETE_MARKER};
use crate::collection::{
  Collection, Core, DROPPED_MARKER, Handle, Refreshed, remove_collection_dir,
};
use crate::options::Options;
use crate::schema::Schema;

pub(crate) const COLLECTIONS_DIR: &str = "collections";

/// Prefix of a dropped collection's directory, renamed aside until its
/// files are released. Never a valid collection name.
const DROPPED_PREFIX: &str = ".dropped-";

/// Why a collection could not be opened.
#[derive(Clone, Debug)]
struct Failure {
  reason: String,
  /// The error was [`Error::Unsupported`].
  unsupported: bool,
  /// The error was [`Error::Unavailable`]: a reader beside a writer
  /// could not get a consistent state; [`Database::refresh`] tries again.
  unavailable: bool,
  /// Beside a writer: what the collection directory looked like when it
  /// failed ([`fingerprint`]); [`Database::refresh`] tries it again once
  /// that changes. `None`: try again at every refresh.
  seen: Option<Vec<String>>,
}

impl Failure {
  fn new(e: &Error, seen: Option<Vec<String>>) -> Failure {
    Failure {
      reason: e.to_string(),
      unsupported: matches!(e, Error::Unsupported(_)),
      unavailable: matches!(e, Error::Unavailable(_)),
      // A writer that changed files while they were read: try again.
      seen: seen.filter(|_| !matches!(e, Error::Unavailable(_))),
    }
  }
}

/// The names in a collection directory that change whenever its writer
/// commits or records damage (manifests and markers), so that a failed
/// collection is tried again only when something changed.
fn fingerprint(dir: &Path) -> Option<Vec<String>> {
  let mut v: Vec<String> = std::fs::read_dir(dir)
    .ok()?
    .filter_map(|e| e.ok()?.file_name().into_string().ok())
    .filter(|n| {
      n.starts_with(muninn_store::MANIFEST_PREFIX)
        || n == crate::collection::WAL_DAMAGED
        || n == DROPPED_MARKER
    })
    .collect();
  v.sort();
  Some(v)
}

/// An open database. Dropping it (and every [`Collection`] handle taken
/// from it) stops background work and releases the directory.
///
/// Opening replays every collection's write-ahead log, so all
/// acknowledged writes are back, per the durability mode they were made
/// with. A collection that cannot be opened (damaged files) does not stop
/// the others: it is listed by [`Database::open_failures`] and asking for
/// it returns the error.
pub struct Database {
  dir: PathBuf,
  opts: Options,
  /// `None` beside a writer ([`Options::beside_writer`]).
  lock: Option<Arc<DirLock>>,
  collections: Mutex<BTreeMap<String, Collection>>,
  /// Collections that failed to open, with the reason.
  failures: Mutex<BTreeMap<String, Failure>>,
  /// Opened with [`Database::open_read_only`].
  read_only: bool,
  /// Opened read-only beside a writer ([`Options::beside_writer`]).
  beside: bool,
  /// One [`Database::refresh`] at a time.
  refreshing: Mutex<()>,
}

impl std::fmt::Debug for Database {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Database").field("dir", &self.dir).finish()
  }
}

/// Directory names in `collections/` left by an interrupted
/// `create_collection` or by a dropped collection whose files were still
/// in use; deleted at the next open.
pub(crate) fn is_leftover_name(name: &str) -> bool {
  name.starts_with(DROPPED_PREFIX)
    || name.ends_with(".creating")
    || name.ends_with(".dropped")
}

/// Collection names: 1 to 64 ASCII letters, digits, `_` or `-`.
pub(crate) fn check_name(name: &str) -> Result<()> {
  let ok = !name.is_empty()
    && name.len() <= 64
    && name
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
  if !ok {
    return Err(Error::invalid(format!(
      "collection name {name:?} must be 1 to 64 letters, digits, '_' or '-'"
    )));
  }
  Ok(())
}

impl Database {
  /// Opens (creating if needed) the database in `dir`. Fails if another
  /// process (or another `Database` in this one) has it open, for
  /// writing or read-only, and for an unfinished backup or restore (see
  /// [`Database::backup_to`]). By default it fails at once; with
  /// [`Options::lock_timeout`] it waits up to that long, and readers that
  /// arrive while it waits wait behind it.
  pub fn open(dir: impl AsRef<Path>, opts: Options) -> Result<Database> {
    Database::open_with(dir.as_ref(), opts, false)
  }

  /// Opens the database in `dir` for reading only, while no process has
  /// it open for writing; any number of read-only openers may have it at
  /// once, and [`Database::open`] fails while one does. Both fail at once
  /// by default; with [`Options::lock_timeout`] they wait their turn.
  ///
  /// With [`Options::beside_writer`] it takes no lock instead: it opens
  /// whether or not a writer has the database open, writers can open it
  /// meanwhile, and [`Database::refresh`] picks up what they write. The
  /// rest of this description is about the default.
  /// Nothing in `dir` is written, deleted or repaired, so this works
  /// where the directory is read-only (a sandbox, a mounted snapshot, a
  /// backup on read-only media).
  ///
  /// The only file this may create is an empty lock file in a database
  /// directory that has none yet (a backup or a restored copy that no
  /// writer has opened). Where this process cannot write the directory
  /// and the lock file is missing (a backup made before muninn 1.1 on
  /// read-only storage, say), the database is opened without a lock. That
  /// keeps writers out only as far as nobody can write the directory; if
  /// another user can, a writer could open it meanwhile, and this reader
  /// keeps seeing the state it opened (nothing is damaged).
  ///
  /// The database reflects what was on disk when it was opened: every
  /// acknowledged write of earlier writers, replayed from their logs.
  /// Writes, flushes, compactions, backups, creating and dropping
  /// collections fail with [`Error::InvalidArgument`]. A log with damage
  /// before its end, which only a writer may set aside, makes that
  /// collection fail to open. Fails with an I/O error of kind `NotFound`
  /// if `dir` holds no database.
  pub fn open_read_only(
    dir: impl AsRef<Path>,
    opts: Options,
  ) -> Result<Database> {
    Database::open_with(dir.as_ref(), opts, true)
  }

  fn open_with(dir: &Path, opts: Options, read_only: bool) -> Result<Database> {
    opts.validate()?;
    if opts.beside_writer && !read_only {
      return Err(Error::invalid(
        "Options::beside_writer is for Database::open_read_only; a \
         database opened for writing has no other writer to follow",
      ));
    }
    let beside = read_only && opts.beside_writer;
    let dir = dir.to_path_buf();
    if dir.join(INCOMPLETE_MARKER).exists() {
      return Err(Error::corrupt(format!(
        "{} is an unfinished backup or restore ({INCOMPLETE_MARKER} \
         exists) and cannot be opened; delete it and make it again",
        dir.display()
      )));
    }
    let lock = if read_only {
      if !dir.join(COLLECTIONS_DIR).is_dir()
        && !dir.join(muninn_store::LOCK_FILE).exists()
      {
        return Err(Error::Io(std::io::Error::new(
          std::io::ErrorKind::NotFound,
          format!("{} holds no muninn database", dir.display()),
        )));
      }
      if beside {
        None
      } else {
        Some(Arc::new(DirLock::acquire_shared_waiting(
          &dir,
          opts.lock_timeout,
        )?))
      }
    } else {
      std::fs::create_dir_all(&dir)?;
      Some(Arc::new(DirLock::acquire_waiting(&dir, opts.lock_timeout)?))
    };
    let cdir = dir.join(COLLECTIONS_DIR);
    if !cdir.exists() && !read_only {
      std::fs::create_dir_all(&cdir)?;
      sync_dir(&dir)?;
    }
    let mut collections = BTreeMap::new();
    let mut failures = BTreeMap::new();
    let mut leftovers = Vec::new();
    let entries = match std::fs::read_dir(&cdir) {
      Ok(rd) => rd.collect::<Vec<_>>(),
      Err(e) if read_only && e.kind() == std::io::ErrorKind::NotFound => {
        Vec::new()
      }
      Err(e) => return Err(e.into()),
    };
    for e in entries {
      let e = e?;
      if !e.file_type()?.is_dir() {
        continue;
      }
      let e_path = e.path();
      let Some(name) = e.file_name().to_str().map(String::from) else {
        continue;
      };
      if check_name(&name).is_err() {
        // Interrupted create_collection, or a dropped collection whose
        // files were still in use when it was dropped.
        if is_leftover_name(&name) {
          leftovers.push(e.path());
        }
        continue;
      }
      if e.path().join(DROPPED_MARKER).exists() {
        leftovers.push(e.path());
        continue;
      }
      let opened = if beside {
        match Core::open_beside(&e.path(), &name, &opts) {
          Ok(Some(core)) => Ok(core),
          // Dropped by the writer meanwhile.
          Ok(None) => continue,
          Err(e) => Err(e),
        }
      } else if read_only {
        Core::open_read_only(&e.path(), &name, &opts)
      } else {
        Core::open(&e.path(), &name, &opts)
      };
      match opened {
        Ok(core) => {
          let h = Handle::start(core, lock.clone())?;
          collections.insert(name, Collection { h });
        }
        // An I/O error may be transient (or the whole disk): report it
        // rather than pretend the database opened. A memory lock limit
        // (Options::lock_memory) is not a problem of the collection's
        // files either: the whole open fails, saying what to raise.
        Err(Error::Io(e)) => return Err(Error::Io(e)),
        Err(e @ Error::ResourceLimit(_)) => return Err(e),
        Err(e) => {
          let seen = beside.then(|| fingerprint(&e_path)).flatten();
          failures.insert(name, Failure::new(&e, seen));
        }
      }
    }
    // Best effort: a directory that cannot be removed yet (files still
    // open elsewhere) is never opened and is tried again next time. A
    // read-only opener leaves them to the next writer.
    if !read_only {
      for p in leftovers {
        let _ = remove_collection_dir(&p);
      }
    }
    Ok(Database {
      dir,
      opts,
      lock,
      collections: Mutex::new(collections),
      failures: Mutex::new(failures),
      read_only,
      beside,
      refreshing: Mutex::new(()),
    })
  }

  /// Picks up what a writer in another process wrote since the database
  /// was opened or last refreshed, for a database opened with
  /// [`Database::open_read_only`] and [`Options::beside_writer`]. Returns
  /// whether anything may have changed. Without `beside_writer` there is
  /// nothing to pick up (no writer can have the database open beside
  /// this one) and it returns `Ok(false)` at once.
  ///
  /// Each collection then shows a newer consistent state: every batch
  /// the writer had written by then, never part of one. Collections the
  /// writer created appear, those it dropped disappear; a collection
  /// dropped and created again under the same name is another one.
  /// [`Collection`] handles taken before stay usable while their
  /// collection lives, and show its newest state; handles of dropped
  /// collections fail with [`Error::NotFound`], so take a new handle with
  /// [`Database::collection`]. Searches running meanwhile finish on the
  /// state they started with.
  ///
  /// When nothing changed it costs a few `stat` calls per collection and
  /// one listing of the collections; otherwise it reads the new log
  /// records, and, after the writer flushed or merged, the new segment
  /// files (segments it has open already are kept). Refreshes run one at
  /// a time. A collection that cannot be refreshed keeps serving the
  /// state it had, and the first such error is returned after every
  /// other collection was refreshed. Collections that could not be
  /// opened are tried again once their files change.
  pub fn refresh(&self) -> Result<bool> {
    if !self.beside {
      return Ok(false);
    }
    let _one = self.refreshing.lock().unwrap_or_else(|e| e.into_inner());
    let mut changed = false;
    let mut first_err: Option<Error> = None;
    let cdir = self.dir.join(COLLECTIONS_DIR);
    let held: Vec<(String, Collection)> = self
      .map()?
      .iter()
      .map(|(n, c)| (n.clone(), c.clone()))
      .collect();
    for (name, c) in held {
      match c.h.core.refresh() {
        Ok(Refreshed::Unchanged) => {}
        Ok(Refreshed::Changed) => changed = true,
        Ok(Refreshed::Gone) => {
          let mut map = self.map()?;
          if map.get(&name).is_some_and(|m| Arc::ptr_eq(&m.h, &c.h)) {
            map.remove(&name);
          }
          drop(map);
          c.h.core.mark_dropped();
          // Unmaps its files (once running searches let go), so that the
          // writer can delete them on Windows.
          c.h.core.release_files();
          changed = true;
        }
        Err(e) => {
          first_err.get_or_insert(e);
        }
      }
    }
    let on_disk = match std::fs::read_dir(&cdir) {
      Ok(rd) => rd.collect::<std::io::Result<Vec<_>>>()?,
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
      Err(e) => return Err(e.into()),
    };
    let mut names = Vec::new();
    for e in on_disk {
      let Ok(name) = e.file_name().into_string() else {
        continue;
      };
      if check_name(&name).is_err() || !e.path().is_dir() {
        continue;
      }
      names.push(name);
    }
    for name in &names {
      if self.map()?.contains_key(name) {
        continue;
      }
      let path = cdir.join(name);
      let seen = fingerprint(&path);
      if let Some(f) = self.failure(name)
        && f.seen.is_some()
        && f.seen == seen
      {
        continue;
      }
      match Core::open_beside(&path, name, &self.opts) {
        Ok(Some(core)) => {
          let c = Collection {
            h: Handle::start(core, None)?,
          };
          self.map()?.insert(name.clone(), c);
          if let Ok(mut f) = self.failures.lock() {
            f.remove(name);
          }
          changed = true;
        }
        Ok(None) => {}
        Err(e) => {
          if let Ok(mut f) = self.failures.lock() {
            changed |=
              f.get(name).is_none_or(|old| old.reason != e.to_string());
            f.insert(name.clone(), Failure::new(&e, seen));
          }
        }
      }
    }
    if let Ok(mut f) = self.failures.lock() {
      let before = f.len();
      f.retain(|n, _| names.contains(n));
      changed |= f.len() != before;
    }
    match first_err {
      Some(e) => Err(e),
      None => Ok(changed),
    }
  }

  /// Whether the database was opened with [`Database::open_read_only`].
  pub fn is_read_only(&self) -> bool {
    self.read_only
  }

  fn check_writable(&self) -> Result<()> {
    if self.read_only {
      return Err(Error::invalid(format!(
        "{} is open read-only (Database::open_read_only)",
        self.dir.display()
      )));
    }
    Ok(())
  }

  fn map(&self) -> Result<MutexGuard<'_, BTreeMap<String, Collection>>> {
    self.collections.lock().map_err(|_| {
      Error::Io(std::io::Error::other("database lock poisoned by a panic"))
    })
  }

  /// Collections that could not be opened, with the reason. Their files
  /// are left untouched; [`Database::drop_collection`] deletes them.
  pub fn open_failures(&self) -> Vec<(String, String)> {
    self
      .failures
      .lock()
      .map(|f| {
        f.iter()
          .map(|(k, v)| (k.clone(), v.reason.clone()))
          .collect()
      })
      .unwrap_or_default()
  }

  fn failure(&self, name: &str) -> Option<Failure> {
    self.failures.lock().ok().and_then(|f| f.get(name).cloned())
  }

  /// The database directory.
  pub fn path(&self) -> &Path {
    &self.dir
  }

  /// Creates a collection. Fails with `AlreadyExists` if the name is
  /// taken.
  ///
  /// A schema with an embedding model ([`crate::Embedding`]) records the
  /// SHA-256 of the model's weights: a known model's published hash, or,
  /// for another model, the hash of its file in the models directory,
  /// which must then be there.
  pub fn create_collection(
    &self,
    name: &str,
    mut schema: Schema,
  ) -> Result<Collection> {
    self.check_writable()?;
    check_name(name)?;
    schema.validate()?;
    crate::embedder::resolve_weights(&mut schema, &self.opts)?;
    let mut map = self.map()?;
    if map.contains_key(name) {
      return Err(Error::AlreadyExists(format!("collection {name:?}")));
    }
    let path = self.dir.join(COLLECTIONS_DIR).join(name);
    if path.join(DROPPED_MARKER).exists() {
      // A dropped collection that could not be set aside; its files are
      // free by now unless a search was still running.
      let _ = remove_collection_dir(&path);
    }
    if path.exists() {
      return Err(Error::AlreadyExists(format!(
        "{} exists but is not an open collection",
        path.display()
      )));
    }
    Core::create_dir(&path, &schema)?;
    let core = Core::open(&path, name, &self.opts)?;
    let c = Collection {
      h: Handle::start(core, self.lock.clone())?,
    };
    map.insert(name.to_string(), c.clone());
    Ok(c)
  }

  /// A handle to an existing collection.
  pub fn collection(&self, name: &str) -> Result<Collection> {
    if let Some(c) = self.map()?.get(name) {
      return Ok(c.clone());
    }
    match self.failure(name) {
      // Data from a newer muninn: say so, rather than call it damaged.
      Some(f) if f.unsupported => Err(Error::Unsupported(format!(
        "collection {name:?} could not be opened: {}",
        f.reason
      ))),
      Some(f) if f.unavailable => Err(Error::Unavailable(format!(
        "collection {name:?} could not be opened: {}",
        f.reason
      ))),
      Some(f) => Err(Error::Corrupt(format!(
        "collection {name:?} could not be opened: {}",
        f.reason
      ))),
      None => Err(Error::NotFound(format!("collection {name:?}"))),
    }
  }

  /// Names of all collections, sorted.
  pub fn list_collections(&self) -> Result<Vec<String>> {
    Ok(self.map()?.keys().cloned().collect())
  }

  /// Deletes a collection and its files. The name can be reused at
  /// once; handles to the old collection still held fail with `NotFound`
  /// from then on.
  ///
  /// The directory is renamed aside at once and deleted when the last
  /// handle and running search release it (Windows cannot delete files
  /// that are open or mapped). Anything left over, for example after a
  /// crash, is deleted when the database is next opened.
  pub fn drop_collection(&self, name: &str) -> Result<()> {
    self.check_writable()?;
    if self.failure(name).is_some() && !self.map()?.contains_key(name) {
      let path = self.dir.join(COLLECTIONS_DIR).join(name);
      let aside = self.set_aside(name, &path)?;
      let _ = remove_collection_dir(&aside);
      if let Ok(mut f) = self.failures.lock() {
        f.remove(name);
      }
      return Ok(());
    }
    let c = self
      .map()?
      .remove(name)
      .ok_or_else(|| Error::NotFound(format!("collection {name:?}")))?;
    c.h.core.mark_dropped();
    c.h.stop();
    c.h.core.release_files();
    let path = c.h.core.dir.clone();
    let doomed = match self.set_aside(name, &path) {
      Ok(aside) => aside,
      Err(_) => {
        // The rename was refused (a file in use without delete
        // sharing). Mark the directory so it is never opened again.
        muninn_store::fs::write_atomic(&path.join(DROPPED_MARKER), b"")?;
        path
      }
    };
    // Usually nothing holds the files any more; if a running search still
    // maps a segment, the directory goes when the collection is released,
    // or at the next open.
    if remove_collection_dir(&doomed).is_err() {
      c.h.core.remove_on_release(doomed);
    }
    drop(c);
    Ok(())
  }

  /// Writes a consistent copy of the database to `target` while it keeps
  /// serving reads and writes. `target` must not exist or be an empty
  /// directory, outside this database's directory.
  ///
  /// The copy is itself a database directory: [`Database::open`] on it
  /// (or [`crate::restore`] into a new directory) restores the data.
  /// Each collection holds every write acknowledged before this call
  /// began, and each batch entirely or not at all; collections are
  /// captured one after another, each at its own instant. Writes are not
  /// blocked; flushes and merges are not blocked either, but the files
  /// they make obsolete stay on disk until the backup is done.
  ///
  /// Segment files are hard-linked when the target is on the same file
  /// system (instant, no extra space; see [`BackupOptions::copy`]), log
  /// files are copied. If the backup fails or the process dies, the
  /// target holds a marker file that makes [`Database::open`],
  /// [`crate::check`] and [`crate::restore`] refuse it, and the source is
  /// untouched. Collections that could not be opened are not backed up;
  /// they are listed in [`BackupReport::skipped`].
  pub fn backup_to(&self, target: impl AsRef<Path>) -> Result<BackupReport> {
    self.backup_with(target, &BackupOptions::default())
  }

  /// [`Database::backup_to`] with options. Naming a collection that does
  /// not exist or could not be opened is an error.
  pub fn backup_with(
    &self,
    target: impl AsRef<Path>,
    opts: &BackupOptions,
  ) -> Result<BackupReport> {
    self.check_writable()?;
    let entries = match &opts.collections {
      Some(names) => {
        let mut names = names.clone();
        names.sort();
        names.dedup();
        let mut v = Vec::with_capacity(names.len());
        for n in names {
          let c = self.collection(&n)?;
          v.push((n, Ok(c)));
        }
        v
      }
      None => {
        let mut v: Vec<(String, Result<Collection>)> = self
          .list_collections()?
          .into_iter()
          .map(|n| {
            let c = self.collection(&n);
            (n, c)
          })
          .collect();
        for (n, why) in self.open_failures() {
          v.push((n, Err(Error::corrupt(why))));
        }
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
      }
    };
    let entries = entries
      .into_iter()
      .map(|(n, c)| (n, crate::backup::Source::Live(c)))
      .collect();
    crate::backup::backup_collections(
      target.as_ref(),
      &self.dir,
      self.opts.failpoint,
      entries,
      opts,
    )
  }

  /// Renames a collection directory to a hidden, unique name, durably.
  fn set_aside(&self, name: &str, path: &Path) -> Result<PathBuf> {
    static N: AtomicU64 = AtomicU64::new(0);
    let cdir = self.dir.join(COLLECTIONS_DIR);
    let aside = cdir.join(format!(
      "{DROPPED_PREFIX}{name}-{}-{}",
      std::process::id(),
      N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::rename(path, &aside)?;
    sync_dir(&cdir)?;
    Ok(aside)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn names() {
    for ok in ["a", "docs_v2", "A-1", &"x".repeat(64)] {
      check_name(ok).unwrap();
    }
    for bad in ["", "a.b", "a/b", "..", "é", &"x".repeat(65)] {
      assert!(check_name(bad).is_err(), "{bad:?}");
    }
  }
}
