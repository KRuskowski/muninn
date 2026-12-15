//! Database options.

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub use muninn_store::Durability;

/// Settings for a [`crate::Database`] and every collection in it.
///
/// Start from [`Options::default`] and change what you need with the
/// builder methods (one per setting) or by assigning fields:
///
/// ```
/// use std::time::Duration;
/// use muninn::Options;
///
/// let opts = Options::default()
///   .sync_every(Duration::from_millis(10))
///   .memtable_max_docs(100_000);
/// let mut same = Options::default();
/// same.durability = opts.durability;
/// same.memtable_max_docs = 100_000;
/// ```
///
/// New settings may be added in minor versions, so the struct cannot be
/// built with a struct literal outside this crate.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Options {
  /// When a write is acknowledged; see [`Durability`]. Default:
  /// [`Durability::SyncEachWrite`] (on stable storage before `upsert`
  /// returns).
  pub durability: Durability,
  /// The in-memory part of a collection is written to a segment once it
  /// holds this many documents. Default 50 000.
  pub memtable_max_docs: usize,
  /// ... or this many bytes (approximate). Default 256 MiB.
  pub memtable_max_bytes: usize,
  /// Writers wait while this many full memtables are still being
  /// written to segments, so memory stays bounded when writes outpace
  /// the disk. Default 2.
  pub max_pending_flushes: usize,
  /// Segments with fewer documents than this get an exact (flat) vector
  /// index even when the schema asks for HNSW: scanning is faster than a
  /// graph at that size. Default 10 000.
  pub hnsw_min_docs: usize,
  /// While writes arrive faster than segments are built, flushed
  /// segments skip the HNSW graph and background merging inserts their
  /// vectors into a graph segment in bulk, so every vector goes into a
  /// graph about once. Such segments are searched exactly until then.
  /// When no write arrives for this long, they are merged whatever their
  /// size: in practice one to two delays after the last write. Zero
  /// merges them as soon as the worker is idle, even while writes
  /// continue; delays below 1 ms count as 1 ms. Default 1 s.
  pub merge_idle_delay: Duration,
  /// Merge segments in the background. Default true.
  pub auto_compact: bool,
  /// Background merging merges this many neighbouring segments of
  /// similar size at a time. Default 4.
  pub merge_factor: usize,
  /// A segment in which at least this fraction of documents is deleted
  /// is rewritten without them. Default 0.3.
  pub compact_deleted_ratio: f64,
  /// Background merges never combine segments into one above this many
  /// documents (an explicit [`crate::Collection::compact`] ignores the
  /// limit). A single segment may still be rewritten on its own when it
  /// is larger, for example a flushed memtable that gets its HNSW graph
  /// later (when `memtable_max_docs` exceeds this). Default 4 000 000.
  pub max_merge_docs: usize,
  /// Size of one write-ahead-log file before a new one is started.
  /// Default 64 MiB.
  pub wal_segment_size: u64,
  /// How long [`crate::Database::open`] and
  /// [`crate::Database::open_read_only`] wait for another process to
  /// close the database before they fail with "already open". Waiting
  /// openers take turns: a writer that waits goes ahead of readers that
  /// arrive after it, so a stream of readers cannot keep it out (see
  /// `DirLock` in `muninn-store`). Default zero: fail at once;
  /// `Duration::MAX` waits for as long as it takes.
  ///
  /// The price of that fairness: while a writer waits, readers that want
  /// to open the database wait too, even if the writer cannot get in
  /// before its own timeout (the current readers hold on longer). They
  /// fail with "about to be opened for writing" once their own wait runs
  /// out, until the writer got in or gave up. Keep writer timeouts in
  /// proportion to how long readers keep the database open.
  ///
  /// A child process started while this process has a database open
  /// holds a copy of its lock until it starts its program (moments). A
  /// program that starts processes and reopens a database right after
  /// closing it should therefore reopen with a short `lock_timeout`.
  pub lock_timeout: Duration,
  /// Makes [`crate::Database::open_read_only`] open the database beside
  /// a writer in another process instead of keeping writers out: the
  /// directory lock is not taken at all, so a program that writes (an
  /// indexer, `muninn serve`) can open the database, and keep writing,
  /// while this reader is open, and any number of such readers can be
  /// open at once. [`crate::Database::refresh`] picks up what the writer
  /// wrote since: new and changed documents, deletes, flushes and merges,
  /// collections created and dropped. Default false (a read-only open
  /// keeps writers out while it lives, and sees the database as it was
  /// when it opened).
  ///
  /// Each collection is read in one consistent state: everything the
  /// writer had written up to some moment, every batch whole or not at
  /// all, never part of one. Opening and refreshing retry for a moment
  /// when the writer replaces files while they are being read, and fail
  /// with [`crate::Error::Unavailable`] if they cannot get a consistent
  /// state within about two seconds. That happens when the writer
  /// replaces its log faster than a reader can load (a flush after every
  /// single write, in a tight loop): each load then finds the log it
  /// needs already truncated. Writers that flush when a memtable fills
  /// or after a batch leave readers ample time. A reader may see a write a moment
  /// before the writer's call returns (it is in the writer's log by
  /// then, and a crash of the writer keeps it).
  ///
  /// Nothing is written or locked: [`Options::lock_timeout`] does not
  /// apply, and `muninn check`, offline backups and restores work as
  /// without such readers (they only exclude writers). Only for
  /// [`crate::Database::open_read_only`]; [`crate::Database::open`]
  /// refuses it.
  pub beside_writer: bool,
  /// Read every collection's segment files into RAM when the database
  /// is opened, so the first searches run as fast as later ones instead
  /// of waiting for the disk. Opening returns once everything is read
  /// (in parallel, several reads in flight; see
  /// [`Options::preload_progress`] to follow it). Segments written later
  /// by flushes and merges are read in as well. The OS may still evict
  /// the pages under memory pressure; [`Options::lock_memory`] prevents
  /// that. Works with [`crate::Database::open_read_only`] too. Data
  /// larger than the free RAM makes the preload evict what it read
  /// earlier, so it then only costs time. Default false.
  ///
  /// [`crate::CollectionStats::resident_bytes`] shows how much is in RAM.
  pub preload: bool,
  /// Keep every collection's segment files locked in RAM, so the OS can
  /// never page them out (`mlock` on Unix; `VirtualLock` on Windows,
  /// after raising the process's working set). Implies
  /// [`Options::preload`]: everything is read in on open, then locked.
  /// Segments written later by flushes and merges are locked too, and
  /// unlocked when merges replace them. Only caching changes: writes
  /// still go to disk exactly as without it.
  ///
  /// The process must be allowed to lock that much memory. On Linux the
  /// limit is `RLIMIT_MEMLOCK` (often 8 MiB, or 64 KiB in containers):
  /// raise it with `ulimit -l`, `LimitMEMLOCK=` (systemd) or `--ulimit
  /// memlock=` (Docker), or grant `CAP_IPC_LOCK`. If the limit is too
  /// small, opening fails with [`crate::Error::ResourceLimit`], naming
  /// how much was needed. The memory must also be there: if locking
  /// would leave less than a twentieth of the available memory free
  /// (Linux: `MemAvailable` and the cgroup's `memory.max`; Windows:
  /// available physical memory), opening fails the same way rather than
  /// running the system out of memory. If a segment written later cannot
  /// be locked, the collection keeps working with that segment unlocked
  /// ([`crate::CollectionStats::locked_bytes`] then falls short of
  /// `mapped_bytes`) and locking is retried about once a second, so it
  /// succeeds once there is room, for example after a merge released its
  /// inputs. Segments a merge replaced are unlocked by the collection's
  /// background thread, not by a search. Default false.
  pub lock_memory: bool,
  /// Called while [`Options::preload`] (or [`Options::lock_memory`])
  /// reads a collection's files on open: once when it starts, about once
  /// a second while it runs, and once when it is done. Use it to log
  /// progress for large databases. Default none.
  pub preload_progress: Option<PreloadCallback>,
  /// Where collections with an embedding model ([`crate::Embedding`])
  /// find it: each model is a subdirectory named like the model. Default
  /// `None`: the directory in the `MUNINN_MODELS` environment variable,
  /// else `muninn/models` in the user's data directory (see
  /// [`crate::embed::models_dir`]). Nothing is ever downloaded into it
  /// by itself (`muninn model fetch` does that).
  pub models_dir: Option<std::path::PathBuf>,
  /// Threads that compute embeddings, shared by every collection using
  /// one model with the same settings. Default 0: half the logical
  /// processors, at least 1 and at most 8 (see
  /// [`crate::embed::default_threads`]), so that embedding a large write
  /// leaves room for searches and other programs. Results do not depend
  /// on it.
  pub embed_threads: usize,
  /// Fault injection for crash tests. Not part of the stable API.
  #[doc(hidden)]
  pub failpoint: Option<Failpoint>,
  /// Tests: pretend this many bytes of memory were available before
  /// anything was locked (less what this process has locked since),
  /// instead of asking the OS, when [`Options::lock_memory`] checks
  /// there is room.
  /// Not part of the stable API.
  #[doc(hidden)]
  pub available_memory: Option<u64>,
  /// Test hook: backups stop where this says. Not part of the stable API.
  #[doc(hidden)]
  pub backup_hold: Option<BackupHold>,
}

/// How far reading a collection into RAM got (see
/// [`Options::preload_progress`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PreloadProgress {
  /// The collection being read.
  pub collection: String,
  /// Bytes read so far.
  pub done_bytes: u64,
  /// Bytes of the collection's segment files.
  pub total_bytes: u64,
  /// Time since this collection's preload started.
  pub elapsed: Duration,
  /// The last call for this collection: everything is read.
  pub finished: bool,
}

/// A callback that receives [`PreloadProgress`] reports; set with
/// [`Options::preload_progress`]. It is called from the thread that
/// opens the database.
///
/// Like the rest of [`Options`], it is unwind safe whatever the callback
/// captures: a callback that panics makes the open that called it panic
/// and leaves nothing half-done behind (the database is not opened).
#[derive(Clone)]
pub struct PreloadCallback(Arc<AssertUnwindSafe<Box<ProgressFn>>>);

type ProgressFn = dyn Fn(&PreloadProgress) + Send + Sync;

impl PreloadCallback {
  /// Wraps `f`.
  pub fn new(f: impl Fn(&PreloadProgress) + Send + Sync + 'static) -> Self {
    Self(Arc::new(AssertUnwindSafe(Box::new(f))))
  }

  pub(crate) fn call(&self, p: &PreloadProgress) {
    (self.0)(p);
  }
}

impl std::fmt::Debug for PreloadCallback {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str("PreloadCallback(..)")
  }
}

impl Default for Options {
  fn default() -> Self {
    Self {
      durability: Durability::SyncEachWrite,
      memtable_max_docs: 50_000,
      memtable_max_bytes: 256 << 20,
      max_pending_flushes: 2,
      hnsw_min_docs: 10_000,
      merge_idle_delay: Duration::from_secs(1),
      auto_compact: true,
      merge_factor: 4,
      compact_deleted_ratio: 0.3,
      max_merge_docs: 4_000_000,
      wal_segment_size: 64 << 20,
      lock_timeout: Duration::ZERO,
      beside_writer: false,
      preload: false,
      lock_memory: false,
      preload_progress: None,
      models_dir: None,
      embed_threads: 0,
      failpoint: None,
      available_memory: None,
      backup_hold: None,
    }
  }
}

impl Options {
  /// Sets how long opening waits for another process to close the
  /// database (see [`Options::lock_timeout`]).
  pub fn lock_timeout(mut self, wait: Duration) -> Self {
    self.lock_timeout = wait;
    self
  }

  /// Opens read-only beside a writer (see [`Options::beside_writer`]).
  pub fn beside_writer(mut self, on: bool) -> Self {
    self.beside_writer = on;
    self
  }

  /// Sets the durability mode.
  pub fn durability(mut self, d: Durability) -> Self {
    self.durability = d;
    self
  }

  /// Writes are on disk at most `max_delay` after they are acknowledged
  /// (see [`Durability::SyncBatch`]).
  pub fn sync_every(self, max_delay: Duration) -> Self {
    self.durability(Durability::SyncBatch { max_delay })
  }

  /// Sets the memtable document limit.
  pub fn memtable_max_docs(mut self, n: usize) -> Self {
    self.memtable_max_docs = n;
    self
  }

  /// Sets the approximate memtable size limit in bytes.
  pub fn memtable_max_bytes(mut self, n: usize) -> Self {
    self.memtable_max_bytes = n;
    self
  }

  /// Sets how many full memtables may wait to be written before writers
  /// wait.
  pub fn max_pending_flushes(mut self, n: usize) -> Self {
    self.max_pending_flushes = n;
    self
  }

  /// Sets the segment size below which an exact index is built instead
  /// of HNSW.
  pub fn hnsw_min_docs(mut self, n: usize) -> Self {
    self.hnsw_min_docs = n;
    self
  }

  /// Sets how long writes must pause before graphless segments are
  /// merged regardless of size.
  pub fn merge_idle_delay(mut self, d: Duration) -> Self {
    self.merge_idle_delay = d;
    self
  }

  /// Turns background merging on or off.
  pub fn auto_compact(mut self, on: bool) -> Self {
    self.auto_compact = on;
    self
  }

  /// Sets how many neighbouring segments a background merge combines.
  pub fn merge_factor(mut self, n: usize) -> Self {
    self.merge_factor = n;
    self
  }

  /// Sets the deleted fraction at which a segment is rewritten.
  pub fn compact_deleted_ratio(mut self, ratio: f64) -> Self {
    self.compact_deleted_ratio = ratio;
    self
  }

  /// Sets the largest segment, in documents, a background merge builds.
  pub fn max_merge_docs(mut self, n: usize) -> Self {
    self.max_merge_docs = n;
    self
  }

  /// Sets the size of one write-ahead-log file in bytes.
  pub fn wal_segment_size(mut self, bytes: u64) -> Self {
    self.wal_segment_size = bytes;
    self
  }

  /// Reads every collection into RAM on open (see [`Options::preload`]).
  pub fn preload(mut self, on: bool) -> Self {
    self.preload = on;
    self
  }

  /// Keeps every collection locked in RAM (see
  /// [`Options::lock_memory`]).
  pub fn lock_memory(mut self, on: bool) -> Self {
    self.lock_memory = on;
    self
  }

  /// Sets the preload progress callback (see
  /// [`Options::preload_progress`]).
  pub fn preload_progress(
    mut self,
    f: impl Fn(&PreloadProgress) + Send + Sync + 'static,
  ) -> Self {
    self.preload_progress = Some(PreloadCallback::new(f));
    self
  }

  /// Sets the models directory (see [`Options::models_dir`]).
  pub fn models_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
    self.models_dir = Some(dir.into());
    self
  }

  /// Sets the embedding threads (see [`Options::embed_threads`]).
  pub fn embed_threads(mut self, n: usize) -> Self {
    self.embed_threads = n;
    self
  }

  /// The models directory in effect.
  #[cfg(feature = "embed")]
  pub(crate) fn resolved_models_dir(
    &self,
  ) -> muninn_core::Result<std::path::PathBuf> {
    self
      .models_dir
      .clone()
      .or_else(muninn_embed::models_dir)
      .ok_or_else(|| {
        muninn_core::Error::invalid(
          "no models directory: set MUNINN_MODELS or Options::models_dir",
        )
      })
  }

  /// Fault injection for crash tests. Not part of the stable API.
  #[doc(hidden)]
  pub fn failpoint(mut self, f: Option<Failpoint>) -> Self {
    self.failpoint = f;
    self
  }

  /// Test hook (see [`BackupHold`]). Not part of the stable API.
  #[doc(hidden)]
  pub fn backup_hold(mut self, h: Option<BackupHold>) -> Self {
    self.backup_hold = h;
    self
  }

  pub(crate) fn validate(&self) -> muninn_core::Result<()> {
    let bad = |m: &str| Err(muninn_core::Error::invalid(m.to_string()));
    if self.memtable_max_docs == 0 || self.memtable_max_bytes == 0 {
      return bad("memtable limits must be positive");
    }
    if self.max_pending_flushes == 0 {
      return bad("max_pending_flushes must be positive");
    }
    if self.merge_factor < 2 {
      return bad("merge_factor must be at least 2");
    }
    if !(self.compact_deleted_ratio > 0.0 && self.compact_deleted_ratio <= 1.0)
    {
      return bad("compact_deleted_ratio must be in (0, 1]");
    }
    Ok(())
  }
}

/// Where a crash test makes the background worker stop dead, as if the
/// process had been killed there. The collection then refuses writes;
/// drop the database and reopen it to recover.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failpoint {
  /// After a flush wrote its segment files, before the manifest commit.
  AfterSegmentWrite,
  /// After a flush committed the manifest, before the in-memory switch
  /// and the log truncation.
  AfterManifestCommit,
  /// After a compaction wrote its segment, before the manifest commit.
  AfterCompactionWrite,
  /// After a compaction committed the manifest and published the merged
  /// segment, before the second commit that lets the merged-away
  /// segments be deleted.
  AfterCompactionCommit,
  /// Not a crash: the worker pauses 20 ms inside the windows where a
  /// flush or merge has captured state that concurrent writes may change
  /// before it publishes, so tests can hit those races reliably.
  SlowPublish,
  /// Not a crash: a flush pauses 300 ms after rotating the log, before it
  /// captures tombstones, so a test can write during the flush.
  SlowFlush,
  /// The worker panics at the start of a flush.
  PanicInFlush,
  /// A full compaction fails (an I/O-like error) after writing its
  /// segment files, before the manifest commit.
  FailCompaction,
  /// A flush reports an error right after its manifest commit, as when
  /// the directory fsync after the rename fails.
  FailAfterCommit,
  /// Not a crash: a backup pauses 500 ms after it pinned the files it
  /// copies and took its log snapshot, before copying, so a test can
  /// flush and merge meanwhile.
  SlowBackup,
  /// A database backup stops dead after copying its first collection,
  /// as if the process had been killed there: it returns an error and
  /// leaves the target as it is.
  CrashDuringBackup,
  /// Not a crash: a reader beside a writer ([`Options::beside_writer`])
  /// pauses 20 ms between reading a collection's manifest and segments
  /// and reading its log, when opening and at each full refresh, so
  /// tests can make the writer move on in between.
  SlowFollow,
  /// [`Failpoint::SlowFollow`], and a load that finds a newer manifest
  /// generation committed while it read accepts the consistent state of
  /// the older one at once, instead of trying again for the newest
  /// (normally only after 10 tries), so that tests exercise that path
  /// on machines too slow to reach it otherwise.
  SlowFollowStale,
}

/// Test hook that stops a backup at a known point, so a test can change
/// the collection there without guessing how long the backup takes. Each
/// collection a backup copies stops after it pinned the files it copies
/// and took its log snapshot, before copying anything, until
/// [`BackupHold::release`] (or [`BackupHold::MAX_HOLD`] passed, so a test
/// that fails before releasing cannot hang a backup forever). Clones share
/// one hold. Not part of the stable API.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct BackupHold(Arc<HoldShared>);

#[derive(Debug, Default)]
struct HoldShared {
  /// Backups that reached the hold, and how many were let go.
  counts: Mutex<(u64, u64)>,
  cv: Condvar,
}

impl BackupHold {
  /// The longest a backup waits at the hold.
  pub const MAX_HOLD: Duration = Duration::from_secs(120);

  /// A hold no backup has reached yet.
  pub fn new() -> Self {
    Self::default()
  }

  /// Waits until `n` backups (in total) reached the hold, at most
  /// `timeout`. Returns whether they did.
  pub fn wait_held(&self, n: u64, timeout: Duration) -> bool {
    let end = Instant::now() + timeout;
    let mut c = self.lock();
    while c.0 < n {
      let left = end.saturating_duration_since(Instant::now());
      if left.is_zero() {
        return false;
      }
      c = match self.0.cv.wait_timeout(c, left) {
        Ok((g, _)) => g,
        Err(e) => e.into_inner().0,
      };
    }
    true
  }

  /// Lets every backup waiting at the hold go on.
  pub fn release(&self) {
    let mut c = self.lock();
    c.1 = c.0;
    self.0.cv.notify_all();
  }

  /// Called by a backup: registers that it is held and waits until
  /// released.
  pub(crate) fn hold(&self) {
    let end = Instant::now() + Self::MAX_HOLD;
    let mut c = self.lock();
    c.0 += 1;
    let me = c.0;
    self.0.cv.notify_all();
    while c.1 < me {
      let left = end.saturating_duration_since(Instant::now());
      if left.is_zero() {
        return;
      }
      c = match self.0.cv.wait_timeout(c, left) {
        Ok((g, _)) => g,
        Err(e) => e.into_inner().0,
      };
    }
  }

  fn lock(&self) -> std::sync::MutexGuard<'_, (u64, u64)> {
    self.0.counts.lock().unwrap_or_else(|e| e.into_inner())
  }
}
