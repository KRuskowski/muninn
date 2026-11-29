//! Per-directory lock: one writer, or any number of readers.
//!
//! A database directory is opened for writing by at most one [`DirLock`]
//! at a time, across processes and within one process. The lock is the
//! operating system's file lock on `<dir>/LOCK` ([`File::try_lock`]:
//! `flock` on Unix, `LockFileEx` on Windows); the kernel releases it when
//! the holder exits or crashes, so a stale lock file never blocks a
//! restart. (On Windows the release after a killed process happens soon,
//! but not necessarily at once: the system frees the lock once it has
//! cleaned up the process.)
//!
//! Readers that change nothing take a shared lock instead
//! ([`DirLock::acquire_shared`]): any number of them at once, but never
//! together with the writer. A shared lock never writes the lock file. A
//! directory without one (a backup or a restored copy made before muninn
//! 1.1) gets an empty one; where the directory is read-only and that is
//! impossible, the reader goes without a lock, which is safe because no
//! writer can work in a read-only directory either.
//!
//! # Waiting for a turn
//!
//! File locks are not fair: while readers keep opening and closing a
//! directory, a writer that retries may never find it free. So openers
//! that wait ([`DirLock::acquire_waiting`],
//! [`DirLock::acquire_shared_waiting`]) take turns through a second lock
//! file, the turnstile `<dir>/LOCK.turn`. A reader takes the turnstile
//! shared for the moment it takes `LOCK`; a writer takes it exclusively
//! and keeps it while it waits for `LOCK`. Readers that arrive while a
//! writer waits cannot pass the turnstile, so the writer gets `LOCK` as
//! soon as the readers before it are done. Waiting openers retry every
//! few milliseconds until their time runs out. A missing turnstile is
//! created like the lock file; a reader in a read-only directory without
//! one goes without it.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use muninn_core::{Error, Result};

/// Name of the lock file inside a locked directory.
pub const LOCK_FILE: &str = "LOCK";

/// Name of the turnstile next to the lock file (see the module docs).
pub const TURN_FILE: &str = "LOCK.turn";

/// Longest pause between two attempts of a waiting opener.
const MAX_POLL: Duration = Duration::from_millis(10);

/// How long a reader waits at least for a turnstile that a writer holds
/// for the moment it takes the lock, so that readers opening at the same
/// time as a writer that does not wait do not fail for nothing.
const TURN_GRACE: Duration = Duration::from_millis(50);

/// Holds the lock on a directory until dropped: exclusive
/// ([`DirLock::acquire`]) or shared ([`DirLock::acquire_shared`]).
#[derive(Debug)]
pub struct DirLock {
  /// `None` for a reader in a read-only directory without a lock file.
  _file: Option<File>,
  path: PathBuf,
  shared: bool,
}

/// An I/O error of the same kind with `path` in front of the message.
fn at(path: &Path, e: std::io::Error) -> Error {
  Error::Io(std::io::Error::new(
    e.kind(),
    format!("{}: {e}", path.display()),
  ))
}

/// Whether creating a file failed because the directory may not be
/// written (a read-only file system, permissions, a sandbox).
fn is_read_only(e: &std::io::Error) -> bool {
  matches!(
    e.kind(),
    ErrorKind::ReadOnlyFilesystem | ErrorKind::PermissionDenied
  )
}

/// Opens `path` for reading, creating it empty if it is missing. `None`
/// if it is missing and cannot be created because the directory is
/// read-only.
fn open_or_create_for_reading(path: &Path) -> Result<Option<File>> {
  match File::open(path) {
    Ok(f) => return Ok(Some(f)),
    Err(e) if e.kind() == ErrorKind::NotFound => {}
    Err(e) => return Err(at(path, e)),
  }
  match OpenOptions::new()
    .write(true)
    .create(true)
    .truncate(false)
    .open(path)
  {
    Ok(_) => File::open(path).map(Some).map_err(|e| at(path, e)),
    Err(e) if is_read_only(&e) => Ok(None),
    Err(e) => Err(at(path, e)),
  }
}

fn would_block(msg: String) -> Error {
  Error::Io(std::io::Error::new(ErrorKind::WouldBlock, msg))
}

/// The pid a writer recorded in its lock file, where the platform lets
/// other processes read a locked file (not on Windows, where locks are
/// mandatory).
fn holder_pid(path: &Path) -> String {
  std::fs::read_to_string(path)
    .ok()
    .map(|s| s.trim().to_string())
    .filter(|s| !s.is_empty())
    .map(|pid| format!(" (held by process {pid})"))
    .unwrap_or_default()
}

/// " after waiting ..." for an opener that waited.
fn waited(wait: Duration) -> String {
  if wait.is_zero() {
    String::new()
  } else {
    format!("; gave up after waiting {wait:?}")
  }
}

/// Sleeps before the next attempt: a little longer each time, at most
/// [`MAX_POLL`], never past `deadline`.
fn pause(attempt: &mut u32, deadline: Instant) {
  let d = Duration::from_micros(250 << (*attempt).min(6)).min(MAX_POLL);
  *attempt += 1;
  let left = deadline.saturating_duration_since(Instant::now());
  std::thread::sleep(d.min(left));
}

impl DirLock {
  /// Locks `dir` (which must exist) for writing or fails immediately.
  ///
  /// When another holder has the directory, the error is an I/O error of
  /// kind [`std::io::ErrorKind::WouldBlock`] naming the directory and who
  /// has it: readers ("opened read-only by another process"), or a writer
  /// with, where the platform lets other processes read a locked file
  /// (Unix), the process id it recorded.
  pub fn acquire(dir: &Path) -> Result<DirLock> {
    DirLock::acquire_waiting(dir, Duration::ZERO)
  }

  /// Like [`DirLock::acquire`], but waits up to `wait` for the directory
  /// to become free, taking its turn ahead of readers that arrive later
  /// (see the module docs). Zero waits not at all.
  pub fn acquire_waiting(dir: &Path, wait: Duration) -> Result<DirLock> {
    let path = dir.join(LOCK_FILE);
    let open_rw = |p: &Path| {
      OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(p)
        .map_err(|e| at(p, e))
    };
    let mut file = open_rw(&path)?;
    let turn_path = dir.join(TURN_FILE);
    let turn = open_rw(&turn_path)?;
    let deadline = Instant::now() + wait;
    let mut have_turn = false;
    let mut attempt = 0;
    loop {
      // Keep the turnstile once we have it: readers that come now wait.
      if !have_turn {
        match turn.try_lock() {
          Ok(()) => have_turn = true,
          Err(TryLockError::WouldBlock) => {}
          Err(TryLockError::Error(e)) => return Err(at(&turn_path, e)),
        }
      }
      match file.try_lock() {
        Ok(()) => break,
        Err(TryLockError::WouldBlock) => {}
        Err(TryLockError::Error(e)) => return Err(at(&path, e)),
      }
      if Instant::now() >= deadline {
        // Readers hold the lock if a shared lock can be had now.
        let who = match file.try_lock_shared() {
          Ok(()) => {
            let _ = file.unlock();
            " read-only by another process".to_string()
          }
          Err(_) => format!(" by another muninn instance{}", holder_pid(&path)),
        };
        return Err(would_block(format!(
          "{} is already open{who}{}",
          dir.display(),
          waited(wait)
        )));
      }
      pause(&mut attempt, deadline);
    }
    drop(turn);
    // Diagnostic only: record our pid for the error message above.
    file.set_len(0).map_err(|e| at(&path, e))?;
    file.seek(SeekFrom::Start(0)).map_err(|e| at(&path, e))?;
    writeln!(file, "{}", std::process::id()).map_err(|e| at(&path, e))?;
    Ok(DirLock {
      _file: Some(file),
      path,
      shared: false,
    })
  }

  /// Takes a shared lock on `dir` or fails immediately: any number of
  /// shared holders may have the directory at once, but none while
  /// [`DirLock::acquire`] holds it, and `acquire` fails while any shared
  /// holder lives. The lock file is never written.
  ///
  /// A missing lock file is created empty. If that is impossible because
  /// the directory is read-only (a read-only file system, no write
  /// permission, a sandbox), the lock is not taken at all
  /// ([`DirLock::is_locked`] is false): no writer can open a read-only
  /// directory, so readers need no protection there. A missing `dir` is
  /// an I/O error of kind `NotFound` naming it.
  ///
  /// When a writer has the directory, the error is an I/O error of kind
  /// [`std::io::ErrorKind::WouldBlock`] naming the directory and, on
  /// Unix, the writer's process id.
  pub fn acquire_shared(dir: &Path) -> Result<DirLock> {
    DirLock::acquire_shared_waiting(dir, Duration::ZERO)
  }

  /// Like [`DirLock::acquire_shared`], but waits up to `wait` for a
  /// writer to close the directory. A writer that is already waiting for
  /// its turn goes first (see the module docs).
  pub fn acquire_shared_waiting(dir: &Path, wait: Duration) -> Result<DirLock> {
    let path = dir.join(LOCK_FILE);
    if !dir.is_dir() {
      return Err(at(
        dir,
        std::io::Error::new(ErrorKind::NotFound, "no such directory"),
      ));
    }
    let Some(file) = open_or_create_for_reading(&path)? else {
      return Ok(DirLock {
        _file: None,
        path,
        shared: true,
      });
    };
    let turn_path = dir.join(TURN_FILE);
    let turn = open_or_create_for_reading(&turn_path)?;
    let start = Instant::now();
    let deadline = start + wait;
    let mut attempt = 0;
    loop {
      let passed = match &turn {
        None => true,
        Some(t) => match t.try_lock_shared() {
          Ok(()) => true,
          Err(TryLockError::WouldBlock) => false,
          Err(TryLockError::Error(e)) => return Err(at(&turn_path, e)),
        },
      };
      if passed {
        let got = file.try_lock_shared();
        if let Some(t) = &turn {
          let _ = t.unlock();
        }
        match got {
          Ok(()) => {
            return Ok(DirLock {
              _file: Some(file),
              path,
              shared: true,
            });
          }
          Err(TryLockError::WouldBlock) => {}
          Err(TryLockError::Error(e)) => return Err(at(&path, e)),
        }
      }
      let now = Instant::now();
      // A writer holding the turnstile only while it takes the lock is
      // done within moments; one that waits for readers to leave keeps
      // it.
      let grace = !passed && now < start + TURN_GRACE;
      if now >= deadline && !grace {
        let why = if passed {
          format!(
            "is already open for writing by another muninn instance{}",
            holder_pid(&path)
          )
        } else {
          "is about to be opened for writing: another process is waiting \
           for its turn"
            .to_string()
        };
        return Err(would_block(format!(
          "{} {why}{}",
          dir.display(),
          waited(wait)
        )));
      }
      pause(&mut attempt, deadline.max(start + TURN_GRACE));
    }
  }

  /// Creates the empty lock files of a new database directory that no
  /// writer has opened yet (a backup, a restored copy), so that readers
  /// can lock it even where it becomes read-only later.
  pub fn create_files(dir: &Path) -> Result<()> {
    for name in [LOCK_FILE, TURN_FILE] {
      let p = dir.join(name);
      OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&p)
        .map_err(|e| at(&p, e))?;
    }
    Ok(())
  }

  /// Path of the lock file.
  pub fn path(&self) -> &Path {
    &self.path
  }

  /// Whether this is a shared (read-only) lock.
  pub fn is_shared(&self) -> bool {
    self.shared
  }

  /// Whether a lock is actually held: false only for a shared opener of
  /// a read-only directory without a lock file (see
  /// [`DirLock::acquire_shared`]).
  pub fn is_locked(&self) -> bool {
    self._file.is_some()
  }
}
