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
  Collection, Core, DROPPED_MARKER, Handle, remove_collection_dir,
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
  lock: Arc<DirLock>,
  collections: Mutex<BTreeMap<String, Collection>>,
  /// Collections that failed to open, with the reason.
  failures: Mutex<BTreeMap<String, Failure>>,
  /// Opened with [`Database::open_read_only`].
  read_only: bool,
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
      Arc::new(DirLock::acquire_shared_waiting(&dir, opts.lock_timeout)?)
    } else {
      std::fs::create_dir_all(&dir)?;
      Arc::new(DirLock::acquire_waiting(&dir, opts.lock_timeout)?)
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
      let opened = if read_only {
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
          let unsupported = matches!(e, Error::Unsupported(_));
          failures.insert(
            name,
            Failure {
              reason: e.to_string(),
              unsupported,
            },
          );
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
    })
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
  pub fn create_collection(
    &self,
    name: &str,
    schema: Schema,
  ) -> Result<Collection> {
    self.check_writable()?;
    check_name(name)?;
    schema.validate()?;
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
