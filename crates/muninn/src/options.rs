//! Database options.

use std::time::Duration;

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
  /// Fault injection for crash tests. Not part of the stable API.
  #[doc(hidden)]
  pub failpoint: Option<Failpoint>,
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
      failpoint: None,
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

  /// Fault injection for crash tests. Not part of the stable API.
  #[doc(hidden)]
  pub fn failpoint(mut self, f: Option<Failpoint>) -> Self {
    self.failpoint = f;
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
}
