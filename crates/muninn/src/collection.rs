//! A collection: write path, recovery, flush and compaction.
//!
//! # Write path
//!
//! `upsert`/`delete` validate and encode the batch as one WAL record and
//! append it. Appends run concurrently, so concurrent writers share
//! fsyncs (group commit). Records are then *applied* strictly in LSN
//! order: a writer waits on a condition variable until every lower LSN is
//! applied. The memtable therefore always equals what replaying the log
//! produces, including for conflicting writes to one id. Applying holds
//! the state mutex and the active memtable's write lock, and ends by
//! publishing a new [`Version`], so a search sees all of a batch or none
//! of it.
//!
//! An upsert first deletes the id's current version wherever it lives: the
//! active memtable's id map is authoritative for it; other sources are
//! probed newest first (frozen memtables, then segments) and a hit counts
//! only if not already deleted. At most one live doc per id exists, so the
//! first hit is the only one. No global id map is kept: it would cost
//! memory per document and an O(documents) rebuild at open, while the
//! probes cost one hash lookup per source and compaction keeps sources few.
//!
//! # Flush
//!
//! When the active memtable is full it is frozen (a new one takes writes
//! at once) together with its checkpoint: the LSN of the last record it
//! holds. A single background worker per collection writes it as a
//! segment, persists changed tombstones of every segment, commits a
//! manifest with the new segment and checkpoint, swaps the frozen
//! memtable for the segment in a new version (same doc ids, same
//! tombstones, so searches see no gap and no duplicates), commits the
//! manifest a second time, unchanged, and only then deletes WAL files
//! below the checkpoint. The manifest store keeps two generations and
//! falls back to the older one if the newest is unreadable; until the
//! second commit that older one is the state before the flush, which
//! needs the log from its own checkpoint on. Merges commit twice too, so
//! the segments they replace are deleted as soon as the merge is done.
//! Disk use is therefore bounded by the live segments, the log since the
//! last flush (at most the memtables in memory), and the output of a
//! merge in progress. (On Windows a file still mapped by a running search
//! cannot be deleted; gc skips it, and the next flush, merge or open
//! removes it.)
//!
//! While writes outpace the worker (more frozen memtables wait, or the
//! collection already ends with such segments), a flush in a collection
//! with an HNSW schema writes its segment with a flat index: its vectors
//! are about to be inserted into a larger graph by a merge anyway (see
//! [`pick_fold`] and `segment::write_merged`, which extends the graph of
//! a merge's first segment instead of rebuilding it). A bulk load then
//! puts every vector into a graph about once, instead of once per flush
//! plus once per merge level.
//!
//! Persisted tombstones may include deletes logged after the checkpoint.
//! Replaying those records again is harmless: deleting an already deleted
//! doc changes nothing, and an upsert that finds no live version simply
//! inserts.
//!
//! # Compaction
//!
//! The worker also merges runs of neighbouring segments (so the order of
//! documents across segments stays the write order) and rewrites segments
//! with many deletes. Deletes that arrive while a merge runs are carried
//! over to the merged segment when it is published. Obsolete files are
//! removed by the manifest store's gc, only from the worker, which is the
//! only thread that creates segments.
//!
//! # Online backup
//!
//! [`Core::backup_into`] copies a consistent state while writes, flushes
//! and merges go on. Holding `disk` only for a moment, it takes the
//! committed manifest and *pins* it: until the backup is done, gc keeps
//! the files the manifest names and log truncation keeps every record
//! after its checkpoint (see [`Core::tidy`]). It then takes a
//! [`muninn_store::WalSnapshot`]: the log's files and the length of
//! whole records in the active one, which covers every write
//! acknowledged before the backup started. Segment and tombstone files
//! are immutable once named by a manifest, so they are hard-linked (or
//! copied); log files are always copied, the active one only up to the
//! snapshot's length, because the backup's own recovery and appends must
//! never touch the source's files. Opening the copy replays the log from
//! the manifest's checkpoint: the state as of the snapshot, every batch
//! whole or absent, like a crash at that instant. Nothing is written to
//! the source directory.
//!
//! # Locks
//!
//! Order: `disk` → `state` → memtable `inner` → `current`; `pins` is
//! taken alone or under `disk`. Readers take only memtable `inner` (read)
//! and then `current` (read).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use muninn_core::{BitSet, DocId, Error, Result};
use muninn_store::wal::MAX_RECORD_LEN;
use muninn_store::{
  Lsn, Manifest, ManifestStore, Wal, WalOptions, read_tombstones,
  write_tombstones,
};
use muninn_text::DELETED;

use crate::backup::{CollectionBackup, Transfer};
use crate::codec::{self, Op};
use crate::memory;
use crate::memtable::{MemInner, Memtable, read, write};
use crate::options::{Failpoint, Options};
use crate::schema::{IndexKind, Schema};
use crate::segment::{self, Segment};
use crate::types::{
  CollectionMetrics, CollectionStats, Document, Id, SegmentStats,
};
use crate::version::{Source, Version, View};

mod follow;
pub(crate) use follow::Refreshed;

/// Name of the WAL directory inside a collection directory.
pub(crate) const WAL_DIR: &str = "wal";

/// Marker file left by a recovery that found the log damaged before its
/// end; the collection refuses to open while it exists.
pub(crate) const WAL_DAMAGED: &str = "WAL-DAMAGED";

/// Shortest wait between checks for a pause in writes (see
/// [`Options::merge_idle_delay`]).
const MIN_IDLE_CHECK: Duration = Duration::from_millis(1);

/// How often an idle worker releases and retries memory locks
/// ([`Options::lock_memory`]; see `Core::memory_upkeep`).
const MEMORY_UPKEEP_EVERY: Duration = Duration::from_secs(1);

/// How often the worker checks whether writes paused for `delay` (see
/// [`Options::merge_idle_delay`]): `None` for a zero delay, which merges
/// at once; otherwise the delay, but never more often than every
/// [`MIN_IDLE_CHECK`], so the worker never spins.
fn idle_check(delay: Duration) -> Option<Duration> {
  (!delay.is_zero()).then(|| delay.max(MIN_IDLE_CHECK))
}

/// How long the worker waits before retrying after a failed job.
const RETRY_DELAY: Duration = Duration::from_millis(500);

/// A frozen memtable waiting for the worker.
#[derive(Clone, Copy, Debug)]
struct Frozen {
  mem_id: u64,
  /// LSN of the last record the memtable holds.
  checkpoint: Lsn,
  seq: u64,
}

/// Mutable collection state; see the module docs.
pub(crate) struct State {
  /// The newest version; `current` holds a copy for readers.
  version: Arc<Version>,
  applied_lsn: Lsn,
  /// Checkpoint of the committed manifest.
  checkpoint_lsn: Lsn,
  /// Checkpoint of the newest frozen memtable (or the manifest's).
  frozen_upto: Lsn,
  frozen: VecDeque<Frozen>,
  freeze_seq: u64,
  flushed_seq: u64,
  compact_req: u64,
  compact_done: u64,
  /// Highest full-compaction request that failed, and why.
  compact_failed: u64,
  compact_error: Option<String>,
  auto_compact_pending: bool,
  /// Segments without a graph wait at the end of the collection for a
  /// merge that builds one (see [`pick_fold`]); the applied LSN when the
  /// worker last looked. If no write arrives for
  /// [`Options::merge_idle_delay`], they are merged anyway.
  fold_waiting: Option<Lsn>,
  next_mem_id: u64,
  /// Writes are refused: an earlier write or the worker failed in a way
  /// that left memory and log out of step.
  poisoned: Option<String>,
  /// Last background error, and a counter bumped on each one.
  bg_error: Option<String>,
  err_gen: u64,
  shutdown: bool,
}

impl State {
  /// The state of a collection just loaded: `version` holds the segments
  /// of the manifest with checkpoint `cp` and an empty active memtable;
  /// memtables made from now on get ids from `next_mem_id` on.
  fn new(version: Arc<Version>, cp: Lsn, next_mem_id: u64) -> State {
    State {
      version,
      applied_lsn: cp,
      checkpoint_lsn: cp,
      frozen_upto: cp,
      frozen: VecDeque::new(),
      freeze_seq: 0,
      flushed_seq: 0,
      compact_req: 0,
      compact_done: 0,
      compact_failed: 0,
      compact_error: None,
      auto_compact_pending: true,
      fold_waiting: None,
      next_mem_id,
      poisoned: None,
      bg_error: None,
      err_gen: 0,
      shutdown: false,
    }
  }
}

/// What only the worker touches: the manifest store and which tombstones
/// are on disk.
struct Disk {
  store: ManifestStore,
  manifest: Manifest,
  /// Per segment id: tombstone file version, and the bitset written (the
  /// very `Arc` a view held, so an unchanged view is `ptr_eq`).
  tombs: HashMap<u64, (u64, Option<Arc<BitSet>>)>,
}

/// Files running backups still copy; see [`Core::backup_into`].
#[derive(Default)]
struct Pins {
  next: u64,
  /// Per backup: the segment ids of its manifest, and the first log
  /// record it needs.
  active: HashMap<u64, (Vec<u64>, Lsn)>,
}

/// Releases a backup's pin when dropped, also on errors and panics.
struct PinGuard<'a> {
  core: &'a Core,
  id: u64,
}

impl Drop for PinGuard<'_> {
  fn drop(&mut self) {
    let mut p = self.core.pins.lock().unwrap_or_else(|e| e.into_inner());
    p.active.remove(&self.id);
  }
}

/// Background work counters, for monitoring. Durations in nanoseconds.
#[derive(Default)]
struct Counters {
  flushes: AtomicU64,
  flush_nanos: AtomicU64,
  flush_failures: AtomicU64,
  merges: AtomicU64,
  merge_nanos: AtomicU64,
  merge_failures: AtomicU64,
}

fn nanos(d: Duration) -> u64 {
  u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// The shared core of a collection.
pub(crate) struct Core {
  pub dir: PathBuf,
  pub name: String,
  pub schema: Schema,
  /// `schema`'s filterable fields, for checking query filters.
  pub filter_schema: muninn_filter::Schema,
  pub opts: Options,
  /// `None` once the collection is dropped (its files are released), and
  /// always for a read-only collection.
  wal: RwLock<Option<Wal>>,
  /// Opened with [`Core::open_read_only`]: nothing on disk is changed.
  read_only: bool,
  /// Distinguishes this open of the collection from every other, so
  /// scan cursors naming a memtable (whose ids restart at each open)
  /// are not resolved against another open's memtables.
  pub(crate) epoch: u64,
  state: Mutex<State>,
  /// Writers waiting for their turn or for room, and flush/compact
  /// callers waiting for the worker.
  cv: Condvar,
  worker_cv: Condvar,
  pub(crate) current: RwLock<Arc<Version>>,
  disk: Mutex<Disk>,
  dropped: AtomicBool,
  pins: Mutex<Pins>,
  counters: Counters,
  /// The embedding model, once loaded (see `embedder.rs`).
  pub(crate) model: crate::embedder::ModelSlot,
  /// Locks of dropped segments, released by the worker (see
  /// `memory::ReleaseQueue`). After `current`, so locks of segments
  /// dropped with the core are released here too.
  released: Arc<memory::ReleaseQueue>,
  /// Set for a collection opened beside a writer (see `follow.rs`).
  follow: Option<Mutex<follow::Follower>>,
  /// Must stay the last field: fields drop in declaration order, so this
  /// runs after the WAL and the segment maps owned above are released.
  remover: DirRemover,
}

/// Marker file in a dropped collection's directory that could not be
/// renamed aside; such a directory is deleted, never opened.
pub(crate) const DROPPED_MARKER: &str = "DROPPED";

/// Total size of the files directly in `dir` (0 where unreadable).
fn dir_bytes(dir: &Path) -> u64 {
  std::fs::read_dir(dir)
    .map(|rd| {
      rd.filter_map(|e| e.ok()?.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
    })
    .unwrap_or(0)
}

/// Deletes a dropped collection's directory. A directory carrying the
/// [`DROPPED_MARKER`] loses the marker last, so a removal that fails
/// half-way (files still in use) never leaves remains that look like a
/// collection.
pub(crate) fn remove_collection_dir(path: &Path) -> std::io::Result<()> {
  let marker = path.join(DROPPED_MARKER);
  if !marker.exists() {
    return std::fs::remove_dir_all(path);
  }
  for e in std::fs::read_dir(path)? {
    let e = e?;
    if e.file_name() == DROPPED_MARKER {
      continue;
    }
    if e.file_type()?.is_dir() {
      std::fs::remove_dir_all(e.path())?;
    } else {
      std::fs::remove_file(e.path())?;
    }
  }
  std::fs::remove_file(&marker)?;
  std::fs::remove_dir(path)
}

/// Deletes a dropped collection's directory once the collection is
/// released. On Windows a directory cannot be removed while files in it
/// are open or mapped, so deleting at drop time would fail whenever a
/// handle or a running search still uses the collection. If something
/// outside the core (a search still holding a snapshot) keeps files
/// mapped, removal fails here and `Database::open` sweeps the directory.
struct DirRemover(Mutex<Option<PathBuf>>);

impl Drop for DirRemover {
  fn drop(&mut self) {
    let path = match self.0.get_mut() {
      Ok(p) => p.take(),
      Err(e) => e.into_inner().take(),
    };
    if let Some(p) = path {
      let _ = remove_collection_dir(&p);
    }
  }
}

/// A value unlikely to repeat across opens: the clock, the process id
/// and a per-process counter, hashed with a random key.
fn new_epoch() -> u64 {
  use std::hash::{BuildHasher, Hasher};
  static N: AtomicU64 = AtomicU64::new(0);
  let mut h = std::collections::hash_map::RandomState::new().build_hasher();
  h.write_u128(
    std::time::SystemTime::now()
      .duration_since(std::time::UNIX_EPOCH)
      .map_or(0, |d| d.as_nanos()),
  );
  h.write_u32(std::process::id());
  h.write_u64(N.fetch_add(1, Ordering::Relaxed));
  h.finish()
}

fn read_only_err(name: &str) -> Error {
  Error::invalid(format!(
    "collection {name:?} is open read-only (Database::open_read_only)"
  ))
}

fn poisoned_err(msg: &str) -> Error {
  Error::Unavailable(format!(
    "collection refuses writes after an earlier failure ({msg}); reopen \
     the database to recover"
  ))
}

fn publish(current: &RwLock<Arc<Version>>, st: &mut State, v: Version) {
  let v = Arc::new(v);
  st.version = v.clone();
  *write(current) = v;
}

/// Applies one WAL record to the memtable and publishes the result.
/// Shared by live writes and recovery. Returns how many live documents
/// the record deleted or replaced.
fn apply_record(
  schema: &Schema,
  current: &RwLock<Arc<Version>>,
  st: &mut State,
  rec: &[u8],
) -> Result<usize> {
  let op = codec::decode(rec, schema)?;
  let v = st.version.clone();
  let n = v.views.len();
  let active = v.active().clone();
  let mut g = write(&active.inner);
  let frozen: Vec<(usize, RwLockReadGuard<'_, MemInner>)> = (v.nseg..n - 1)
    .map(|i| (i, read(&v.views[i].memtable().expect("frozen").inner)))
    .collect();
  let mut tombs: Vec<Option<BitSet>> = vec![None; n];
  let mut kill = |id: &Id, g: &mut MemInner| {
    let mark = |i: usize, d: DocId, tombs: &mut Vec<Option<BitSet>>| {
      let t = tombs[i].get_or_insert_with(|| (*v.views[i].tomb).clone());
      t.grow(d as usize + 1);
      t.insert(d);
    };
    let dead = |i: usize, d: DocId, tombs: &Vec<Option<BitSet>>| match &tombs[i]
    {
      Some(t) => t.contains(d),
      None => v.views[i].is_deleted(d),
    };
    if let Some(d) = g.ids.remove(id.as_borrowed()) {
      mark(n - 1, d, &mut tombs);
      return true;
    }
    for (i, fg) in frozen.iter().rev() {
      if let Some(d) = fg.ids.get(id.as_borrowed())
        && !dead(*i, d, &tombs)
      {
        mark(*i, d, &mut tombs);
        return true;
      }
    }
    for i in (0..v.nseg).rev() {
      let seg = v.views[i].segment().expect("segment");
      if let Some(d) = seg.ids.get(id.as_borrowed())
        && !dead(i, d, &tombs)
      {
        mark(i, d, &mut tombs);
        return true;
      }
    }
    false
  };
  let res = (|| -> Result<usize> {
    let mut killed = 0;
    match &op {
      Op::Upsert(docs) => {
        for d in docs {
          killed += usize::from(kill(&d.id, &mut g));
          active.insert(&mut g, d)?;
        }
      }
      Op::Delete(ids) => {
        for id in ids {
          killed += usize::from(kill(id, &mut g));
        }
      }
      Op::Write(ids, docs) => {
        for id in ids {
          killed += usize::from(kill(id, &mut g));
        }
        for d in docs {
          kill(&d.id, &mut g);
          active.insert(&mut g, d)?;
        }
      }
    }
    Ok(killed)
  })();
  // Publish even a partial batch's rows only together with the error
  // path poisoning the collection; on success, everything at once.
  let killed = res?;
  active.publish(&g);
  let mut nv = (*v).clone();
  for (i, t) in tombs.into_iter().enumerate() {
    if let Some(t) = t {
      nv.views[i].deleted = t.count();
      nv.views[i].tomb = Arc::new(t);
    }
  }
  nv.views[n - 1].len = g.docs;
  drop(frozen);
  publish(current, st, nv);
  drop(g);
  Ok(killed)
}

/// Freezes the active memtable and starts a new one.
fn freeze(
  schema: &Schema,
  current: &RwLock<Arc<Version>>,
  st: &mut State,
) -> Result<()> {
  let m = Memtable::new(st.next_mem_id, schema, st.applied_lsn + 1)?;
  st.next_mem_id += 1;
  let old = st.version.active().id;
  let mut nv = (*st.version).clone();
  nv.views.push(View::mem(Arc::new(m)));
  st.freeze_seq += 1;
  st.frozen.push_back(Frozen {
    mem_id: old,
    checkpoint: st.applied_lsn,
    seq: st.freeze_seq,
  });
  st.frozen_upto = st.applied_lsn;
  publish(current, st, nv);
  Ok(())
}

/// Whether the active memtable reached a flush threshold.
fn is_full(opts: &Options, st: &State) -> bool {
  let a = st.version.active_view();
  if a.len as usize >= opts.memtable_max_docs {
    return true;
  }
  let bytes = read(&st.version.active().inner).bytes;
  bytes >= opts.memtable_max_bytes
}

/// Files of segments a crashed flush or merge wrote but never committed:
/// ids at or above the manifest's `next_segment_id`. The store's gc
/// keeps those, because in a running collection they belong to work in
/// flight; at open nothing is in flight (the directory is locked).
fn uncommitted(dir: &Path, next_id: u64) -> Result<Vec<PathBuf>> {
  let mut out = Vec::new();
  for e in std::fs::read_dir(dir)? {
    let e = e?;
    let name = e.file_name();
    let Some(rest) = name.to_str().and_then(|n| n.strip_prefix("seg-")) else {
      continue;
    };
    let digits: String =
      rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() || !e.file_type()?.is_file() {
      continue;
    }
    if digits.parse::<u64>().is_ok_and(|id| id >= next_id) {
      out.push(e.path());
    }
  }
  Ok(out)
}

/// Removes `files` (from [`uncommitted`]). A file still in use (Windows
/// refuses to delete mapped files) is left for a later attempt; it is
/// never referenced by a manifest.
fn remove_files(dir: &Path, files: &[PathBuf]) -> Result<()> {
  let removed = files
    .iter()
    .filter(|p| std::fs::remove_file(p).is_ok())
    .count();
  if removed > 0 {
    muninn_store::fs::sync_dir(dir)?;
  }
  Ok(())
}

/// Fails with [`Error::Unsupported`] if the log after `cp` holds a
/// segment or a record of a newer format. Damage is left to recovery.
fn check_log_formats(dir: &Path, cp: Lsn) -> Result<()> {
  match muninn_store::wal::inspect(&dir.join(WAL_DIR), cp + 1, |_, rec| {
    codec::check_format(rec)
  }) {
    Ok(_) => Ok(()),
    Err(e @ Error::Unsupported(_)) => Err(e),
    // Missing or damaged: recovery decides.
    Err(_) => Ok(()),
  }
}

/// Above this many segments, background merging first merges the
/// smallest neighbours, and gets turns even while writers wait for
/// flushes.
fn max_segments(opts: &Options) -> usize {
  3 * opts.merge_factor + 8
}

/// What the merge policy knows about a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegSize {
  live: u64,
  total: u64,
  /// It has an HNSW graph.
  graph: bool,
}

/// A fold may rewrite a graph segment up to this many times the size of
/// the documents it adds to it. Rewriting is sequential I/O, cheap next
/// to the graph inserts it saves, but not free.
const FOLD_MAX_REWRITE: u64 = 16;

/// Whether `segs` ends with segments that have no graph (in a collection
/// whose schema asks for one), waiting for [`pick_fold`].
fn has_trailing_flats(segs: &[SegSize]) -> bool {
  segs.last().is_some_and(|s| !s.graph)
}

/// The merge that gives segments flushed without a graph one. Such
/// segments form runs; normally one run at the end of the collection,
/// but a merge by another rule can leave part of a run between graph
/// segments. A run is merged into the graph segment before it when that
/// is cheap (its graph is extended, see `segment::write_merged`),
/// otherwise its oldest segments are merged into a segment of their own,
/// never above `max_merge_docs` documents.
///
/// The run at the end waits until it is worth it: `merge_factor`
/// segments, or at least a memtable's worth and a `merge_factor`th of
/// the graph segment, so that bulk loads insert every vector into a graph
/// once instead of building a graph per flush and rebuilding it per
/// merge. With `quiet` (no writes for a while) it is merged whatever its
/// size, so searches do not keep scanning it exactly. A run left between
/// graph segments no longer grows, so it is handled at once.
fn pick_fold(
  segs: &[SegSize],
  opts: &Options,
  quiet: bool,
) -> Option<std::ops::Range<usize>> {
  let n = segs.len();
  let mut i = 0;
  while i < n {
    if segs[i].graph {
      i += 1;
      continue;
    }
    let end = segs[i..].iter().position(|s| s.graph).map_or(n, |e| i + e);
    if let Some(r) = fold_run(segs, i..end, end == n, opts, quiet) {
      return Some(r);
    }
    i = end;
  }
  None
}

/// [`pick_fold`] for the graphless run `run`; `tail` if it ends the
/// collection.
fn fold_run(
  segs: &[SegSize],
  run: std::ops::Range<usize>,
  tail: bool,
  opts: &Options,
  quiet: bool,
) -> Option<std::ops::Range<usize>> {
  let (start, end) = (run.start, run.end);
  let run_docs: u64 = segs[run.clone()].iter().map(|s| s.live).sum();
  let run_len = end - start;
  let base = start.checked_sub(1).map(|i| segs[i]);
  let f = opts.merge_factor as u64;
  let unit = opts.memtable_max_docs as u64;
  let cap = opts.max_merge_docs as u64;
  let urgent = !tail
    || run_len as u64 >= f
    || run_docs >= unit.max(base.map_or(0, |b| b.live / f));
  if !urgent && !quiet {
    return None;
  }
  // Extending the graph before the run rewrites that whole segment, so
  // it is done only while the rewrite stays proportionate to the
  // documents added (a stranded run included: rewriting millions of
  // documents for a few dozen is not worth it).
  if let Some(b) = base
    && b.live == b.total
    && b.live + run_docs <= cap
    && b.live <= FOLD_MAX_REWRITE * run_docs
  {
    return Some(start - 1..end);
  }
  // Otherwise a segment of their own: the oldest group of neighbouring
  // segments that fits under the cap and is worth a rewrite (two or more
  // segments, or one large enough for a graph; a single segment may be
  // larger than the cap, its graph is no larger than the segment). A
  // small segment that fits with neither neighbour is skipped, so it
  // never holds up the segments after it.
  let mut i = start;
  while i < end {
    let mut stop = i;
    let mut docs = 0;
    while stop < end && (stop == i || docs + segs[stop].live <= cap) {
      docs += segs[stop].live;
      stop += 1;
    }
    if docs >= opts.hnsw_min_docs as u64 || stop - i >= 2 {
      return Some(i..stop);
    }
    i = stop;
  }
  None
}

/// Picks segments to merge in the background: a contiguous range of
/// `segs`. `lazy` says flushes may leave graphs to merges (see
/// [`pick_fold`]); `quiet` that no write arrived for a while.
fn pick_merge(
  segs: &[SegSize],
  opts: &Options,
  lazy: bool,
  quiet: bool,
) -> Option<std::ops::Range<usize>> {
  // 0. Drop segments whose documents are all deleted: nearly free, and
  // under heavy writes the rules below could otherwise keep them around.
  if let Some(i) = segs.iter().position(|s| s.live == 0) {
    let end = segs[i..]
      .iter()
      .position(|s| s.live > 0)
      .map_or(segs.len(), |e| i + e);
    return Some(i..end);
  }
  if lazy && let Some(r) = pick_fold(segs, opts, quiet) {
    return Some(r);
  }
  let segs: Vec<(u64, u64)> = segs.iter().map(|s| (s.live, s.total)).collect();
  let n = segs.len();
  let base = opts.memtable_max_docs.max(1) as u64;
  let f = opts.merge_factor;
  let cap = opts.max_merge_docs as u64;
  // 1. Bound the number of segments: merge the smallest neighbours.
  if n > max_segments(opts) {
    let best = (0..n - 1)
      .map(|i| (segs[i].0 + segs[i + 1].0, i))
      .filter(|&(s, _)| s <= cap)
      .min();
    if let Some((_, i)) = best {
      return Some(i..i + 2);
    }
  }
  // 2. Size tiers: `f` neighbours of similar size.
  let tier = |live: u64| {
    let (mut t, mut cap) = (0u32, base);
    while live > cap {
      cap = cap.saturating_mul(f as u64);
      t += 1;
    }
    t
  };
  if n >= f {
    for i in 0..=n - f {
      let w = &segs[i..i + f];
      let t = tier(w[0].0);
      let sum: u64 = w.iter().map(|s| s.0).sum();
      if w.iter().all(|s| tier(s.0) == t) && sum <= cap {
        return Some(i..i + f);
      }
    }
  }
  // 3. Reclaim space from segments with many deletes. Last, so constant
  // deletes cannot starve the merges above.
  for (i, &(live, total)) in segs.iter().enumerate() {
    if total > 0
      && (total - live) as f64 / total as f64 >= opts.compact_deleted_ratio
    {
      return Some(i..i + 1);
    }
  }
  None
}

fn seg_size(s: &Segment, deleted: usize) -> SegSize {
  SegSize {
    live: u64::from(s.len) - deleted as u64,
    total: u64::from(s.len),
    graph: matches!(s.vectors, Some(segment::VecIndex::Hnsw(_))),
  }
}

/// The merge policy's view of a version's segments.
fn seg_sizes(v: &Version) -> Vec<SegSize> {
  v.views[..v.nseg]
    .iter()
    .map(|w| seg_size(w.segment().expect("segment"), w.deleted))
    .collect()
}

#[derive(Clone, Copy)]
enum Job {
  Flush(Frozen),
  /// `quiet`: no write arrived for [`Options::merge_idle_delay`].
  Compact {
    full: bool,
    req: u64,
    quiet: bool,
  },
}

impl Core {
  /// Creates the on-disk skeleton of a new collection at `dir` (which must
  /// not exist), atomically: built under a temporary name, then renamed.
  pub(crate) fn create_dir(dir: &Path, schema: &Schema) -> Result<()> {
    let parent = muninn_store::fs::temp_path_for(dir);
    let tmp = parent.with_extension("creating");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let (mut store, cur) = ManifestStore::open(&tmp)?;
    debug_assert!(cur.is_none());
    let mut m = Manifest::new(schema.to_json());
    store.commit(&mut m)?;
    Wal::open(&tmp.join(WAL_DIR), WalOptions::default())?.close()?;
    std::fs::rename(&tmp, dir)?;
    muninn_store::fs::sync_dir(dir.parent().unwrap_or(Path::new(".")))?;
    Ok(())
  }

  /// Opens the collection at `dir`: loads the manifest and segments and
  /// replays the WAL.
  pub(crate) fn open(dir: &Path, name: &str, opts: &Options) -> Result<Core> {
    let core = Core::open_with(dir, name, opts, false)?;
    core.load_into_memory()?;
    Ok(core)
  }

  /// Opens the collection at `dir` for reading only: like
  /// [`Core::open`], but nothing on disk is written, deleted or repaired.
  /// The WAL is read as recovery would read it; a torn tail is ignored
  /// (recovery would cut it), damage before the end is refused, since
  /// only a writer may set it aside.
  pub(crate) fn open_read_only(
    dir: &Path,
    name: &str,
    opts: &Options,
  ) -> Result<Core> {
    let core = Core::open_with(dir, name, opts, true)?;
    core.load_into_memory()?;
    Ok(core)
  }

  /// [`Options::preload`] and [`Options::lock_memory`] at open: reads
  /// every segment into RAM, then locks it there. A lock limit that is
  /// too small fails the open with [`Error::ResourceLimit`].
  fn load_into_memory(&self) -> Result<()> {
    if !(self.opts.preload || self.opts.lock_memory) {
      return Ok(());
    }
    let v = self.snapshot();
    let segs: Vec<&Segment> = v.views[..v.nseg]
      .iter()
      .filter_map(View::segment)
      .map(|s| &**s)
      .collect();
    let report = self
      .opts
      .preload_progress
      .as_ref()
      .map(|cb| (self.name.as_str(), cb));
    memory::preload(&segs, report)?;
    if self.opts.lock_memory {
      memory::lock_all(&self.name, &segs, &self.opts, &self.released)?;
    }
    Ok(())
  }

  /// [`Options::preload`] and [`Options::lock_memory`] for a segment a
  /// flush or merge just wrote, before it is published. Failing to lock
  /// it is not fatal: the segment serves unlocked, the stats show it
  /// (`locked_bytes` below `mapped_bytes`), and the reason is kept as a
  /// background warning.
  fn keep_in_memory(&self, seg: &Segment) {
    if !(self.opts.preload || self.opts.lock_memory) {
      return;
    }
    if let Err(e) = memory::preload(&[seg], None) {
      self.warn(&format!("segment {} was not read into RAM: {e}", seg.id));
    }
    if self.opts.lock_memory
      && let Err(e) = memory::lock(seg, &self.opts, &self.released)
    {
      self.warn(&format!("segment {} is not locked in RAM: {e}", seg.id));
    }
  }

  /// Memory work between jobs, on the worker: releases the locks of
  /// dropped segments, then (with [`Options::lock_memory`]) tries again
  /// to lock segments that could not be locked when they were written,
  /// for example a merge's output while its inputs were still locked.
  fn memory_upkeep(&self) {
    let released = std::mem::take(
      &mut *self.released.lock().unwrap_or_else(|e| e.into_inner()),
    );
    drop(released);
    if !self.opts.lock_memory {
      return;
    }
    let v = self.snapshot();
    for seg in v.views[..v.nseg].iter().filter_map(View::segment) {
      if seg.locks.get().is_none()
        && let Err(e) = memory::lock(seg, &self.opts, &self.released)
      {
        self.warn(&format!("segment {} is not locked in RAM: {e}", seg.id));
      }
    }
  }

  fn open_with(
    dir: &Path,
    name: &str,
    opts: &Options,
    read_only: bool,
  ) -> Result<Core> {
    match std::fs::read_to_string(dir.join(WAL_DAMAGED)) {
      Ok(msg) => {
        return Err(Error::corrupt(format!("{}: {msg}", dir.display())));
      }
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
      Err(e) => return Err(e.into()),
    }
    let (store, m) = ManifestStore::open(dir)?;
    let m = m.ok_or_else(|| {
      Error::corrupt(format!("{} has no manifest", dir.display()))
    })?;
    let schema = Schema::from_stored(&m.schema)?;
    for r in store.retained() {
      for e in &r.segments {
        crate::segment::check_roles(e, &schema)?;
      }
    }
    let mut views = Vec::with_capacity(m.segments.len() + 1);
    let mut tombs = HashMap::new();
    for e in &m.segments {
      let seg = Arc::new(Segment::open(dir, e, &schema)?);
      let mut view = View {
        len: seg.len,
        src: Source::Seg(seg.clone()),
        tomb: Arc::new(BitSet::new(0)),
        deleted: 0,
      };
      match &e.tombstones {
        Some(name) => {
          let t = read_tombstones(&dir.join(name))?;
          if t.segment_id != e.id || t.deleted.capacity() > seg.len as usize {
            return Err(Error::corrupt(format!(
              "tombstones {name} do not belong to segment {}",
              e.id
            )));
          }
          let bits = Arc::new(t.deleted);
          view.deleted = bits.count();
          view.tomb = bits.clone();
          tombs.insert(e.id, (t.version, Some(bits)));
        }
        None => {
          tombs.insert(e.id, (0, None));
        }
      }
      views.push(view);
    }
    let nseg = views.len();
    if !read_only {
      // Clean-up deletes files, so first refuse what a newer muninn wrote
      // (manifest, schema, segment files and tombstones above, the log
      // here): a collection this version cannot open must stay exactly
      // as it is.
      let doomed = uncommitted(dir, m.next_segment_id)?;
      if !doomed.is_empty() || !store.gc(false, &[])?.is_empty() {
        check_log_formats(dir, m.wal_checkpoint_lsn)?;
      }
      remove_files(dir, &doomed)?;
      store.gc(true, &[])?;
    }
    views.push(View::mem(Arc::new(Memtable::new(
      1,
      &schema,
      m.wal_checkpoint_lsn + 1,
    )?)));
    let version = Arc::new(Version { views, nseg });
    let current = RwLock::new(version.clone());
    let cp = m.wal_checkpoint_lsn;
    let mut st = State::new(version, cp, 2);
    if read_only {
      let insp = muninn_store::wal::inspect(
        &dir.join(WAL_DIR),
        cp + 1,
        |lsn, payload| {
          apply_record(&schema, &current, &mut st, payload)?;
          st.applied_lsn = lsn;
          if is_full(opts, &st) {
            freeze(&schema, &current, &mut st)?;
          }
          Ok(())
        },
      )?;
      if insp.scan_start_lsn > cp + 1 && insp.last_lsn >= insp.scan_start_lsn {
        return Err(Error::corrupt(format!(
          "{}: the write-ahead log lacks records {} to {} after the last \
           checkpoint",
          dir.display(),
          cp + 1,
          insp.scan_start_lsn - 1
        )));
      }
      // A torn tail is what a crash leaves; recovery would cut it, and
      // reading up to it is what recovery would replay. Damage that
      // recovery would set aside or that reaches below the checkpoint
      // needs a writer to record it.
      let below_checkpoint = insp.cut.is_some() && insp.last_lsn < cp;
      if !insp.would_discard.is_empty() || below_checkpoint {
        return Err(Error::corrupt(format!(
          "{}: the write-ahead log is damaged before its end ({:?}); open \
           the database for writing to recover what survived",
          dir.display(),
          insp.cut
        )));
      }
      st.applied_lsn = st.applied_lsn.max(insp.last_lsn);
      return Core::assemble(
        dir, name, schema, opts, None, st, current, store, m, tombs,
      );
    }
    let wal_opts = WalOptions::default()
      .durability(opts.durability)
      .segment_size(opts.wal_segment_size)
      .min_next_lsn(cp + 1);
    let (wal, rec) =
      Wal::recover(&dir.join(WAL_DIR), wal_opts, cp + 1, |lsn, payload| {
        apply_record(&schema, &current, &mut st, payload)?;
        st.applied_lsn = lsn;
        if is_full(opts, &st) {
          freeze(&schema, &current, &mut st)?;
        }
        Ok(())
      })?;
    if rec.scan_start_lsn > cp + 1 && rec.last_lsn >= rec.scan_start_lsn {
      return Err(Error::corrupt(format!(
        "{}: the write-ahead log lacks records {} to {} after the last \
         checkpoint",
        dir.display(),
        cp + 1,
        rec.scan_start_lsn - 1
      )));
    }
    // A torn tail (the normal result of a crash) is cut silently. A cut
    // that set later log files aside, or that lands below the checkpoint
    // (records that were synced before the manifest was committed, so no
    // crash can tear them), means damage in the middle of the log:
    // acknowledged writes after it would be lost. `end_lsn`, not
    // `last_lsn`: the latter is never below the checkpoint, because the
    // log skips ahead to it. The WAL has already repaired its files, so
    // record the refusal in a marker that later opens honour.
    let below_checkpoint = rec.truncated.is_some() && rec.end_lsn < cp;
    if !rec.discarded.is_empty() || below_checkpoint {
      let msg = format!(
        "the write-ahead log is damaged before its end: {:?}; files set \
         aside: {:?}; log ends at LSN {}, checkpoint {cp}. Writes after \
         the damage are not recovered. Copy the files away for analysis; \
         delete {WAL_DAMAGED} to open the collection with the writes that \
         survived",
        rec.truncated, rec.discarded, rec.end_lsn
      );
      muninn_store::fs::write_atomic(&dir.join(WAL_DAMAGED), msg.as_bytes())?;
      return Err(Error::corrupt(format!("{}: {msg}", dir.display())));
    }
    st.applied_lsn = st.applied_lsn.max(wal.last_lsn());
    Core::assemble(
      dir,
      name,
      schema,
      opts,
      Some(wal),
      st,
      current,
      store,
      m,
      tombs,
    )
  }

  /// The opened parts as a `Core`; read-only without a WAL.
  #[allow(clippy::too_many_arguments)]
  fn assemble(
    dir: &Path,
    name: &str,
    schema: Schema,
    opts: &Options,
    wal: Option<Wal>,
    st: State,
    current: RwLock<Arc<Version>>,
    store: ManifestStore,
    manifest: Manifest,
    tombs: HashMap<u64, (u64, Option<Arc<BitSet>>)>,
  ) -> Result<Core> {
    Ok(Core {
      dir: dir.to_path_buf(),
      name: name.to_string(),
      filter_schema: schema.filter_schema()?,
      read_only: wal.is_none(),
      epoch: new_epoch(),
      schema,
      opts: opts.clone(),
      wal: RwLock::new(wal),
      state: Mutex::new(st),
      cv: Condvar::new(),
      worker_cv: Condvar::new(),
      current,
      disk: Mutex::new(Disk {
        store,
        manifest,
        tombs,
      }),
      dropped: AtomicBool::new(false),
      pins: Mutex::new(Pins::default()),
      counters: Counters::default(),
      model: Default::default(),
      released: Arc::default(),
      follow: None,
      remover: DirRemover(Mutex::new(None)),
    })
  }

  fn lock(&self) -> Result<MutexGuard<'_, State>> {
    self
      .state
      .lock()
      .map_err(|_| poisoned_err("a thread panicked while writing"))
  }

  fn wait<'a>(
    &self,
    g: MutexGuard<'a, State>,
  ) -> Result<MutexGuard<'a, State>> {
    self
      .cv
      .wait(g)
      .map_err(|_| poisoned_err("a thread panicked while writing"))
  }

  /// The database directory this collection lives in.
  pub(crate) fn db_dir(&self) -> PathBuf {
    self
      .dir
      .parent()
      .and_then(Path::parent)
      .map_or_else(|| self.dir.clone(), Path::to_path_buf)
  }

  /// The newest snapshot.
  pub(crate) fn snapshot(&self) -> Arc<Version> {
    read(&self.current).clone()
  }

  pub(crate) fn check_live(&self) -> Result<()> {
    if self.dropped.load(Ordering::Acquire) {
      return Err(Error::NotFound(format!(
        "collection {:?} was dropped",
        self.name
      )));
    }
    Ok(())
  }

  pub(crate) fn mark_dropped(&self) {
    self.dropped.store(true, Ordering::Release);
  }

  /// Runs `f` on the open WAL; `NotFound` once the collection is dropped.
  /// Fails for a read-only collection.
  pub(crate) fn check_writable(&self) -> Result<()> {
    if self.read_only {
      return Err(read_only_err(&self.name));
    }
    Ok(())
  }

  fn with_wal<T>(&self, f: impl FnOnce(&Wal) -> Result<T>) -> Result<T> {
    self.check_writable()?;
    let g = read(&self.wal);
    match g.as_ref() {
      Some(w) => f(w),
      None => Err(Error::NotFound(format!(
        "collection {:?} was dropped",
        self.name
      ))),
    }
  }

  /// Releases the files of a dropped collection, so its directory can be
  /// deleted (on Windows open or mapped files block that): closes the WAL
  /// and replaces the snapshot with an empty one, which unmaps every
  /// segment no running search still holds. Call after the worker
  /// stopped.
  pub(crate) fn release_files(&self) {
    let wal = write(&self.wal).take();
    if let Some(w) = wal {
      let _ = w.close();
    }
    if let Ok(m) = Memtable::new(u64::MAX, &self.schema, 0) {
      let empty = Arc::new(Version {
        views: vec![View::mem(Arc::new(m))],
        nseg: 0,
      });
      let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
      st.version = empty.clone();
      st.frozen.clear();
      *write(&self.current) = empty;
    }
    // The worker has stopped: release the locks (and maps) here.
    drop(std::mem::take(
      &mut *self.released.lock().unwrap_or_else(|e| e.into_inner()),
    ));
  }

  /// Deletes `path` (the dropped collection's directory) when the last
  /// reference to this collection goes away.
  pub(crate) fn remove_on_release(&self, path: PathBuf) {
    *self.remover.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(path);
  }

  /// Validates, logs and applies one batch. Returns how many live
  /// documents it deleted or replaced.
  fn write(&self, rec: Vec<u8>) -> Result<usize> {
    self.check_live()?;
    if rec.len() > MAX_RECORD_LEN {
      return Err(Error::invalid(format!(
        "batch encodes to {} bytes, above the {MAX_RECORD_LEN}-byte limit; \
         split it",
        rec.len()
      )));
    }
    {
      let st = self.lock()?;
      if let Some(m) = &st.poisoned {
        return Err(poisoned_err(m));
      }
    }
    // A failed append consumed no LSN that a later append could follow:
    // the WAL refuses every append after an I/O failure, and an append
    // that succeeded implies every lower LSN succeeded too. So writers
    // that got an LSN always find their predecessors applied.
    let lsn = self.with_wal(|w| w.append(&rec))?;
    let mut st = self.lock()?;
    loop {
      if let Some(m) = &st.poisoned {
        return Err(poisoned_err(m));
      }
      if st.applied_lsn + 1 >= lsn {
        break;
      }
      st = self.wait(st)?;
    }
    if st.applied_lsn + 1 != lsn {
      let msg = format!("LSN {lsn} after applied {}", st.applied_lsn);
      st.poisoned = Some(msg.clone());
      self.cv.notify_all();
      return Err(poisoned_err(&msg));
    }
    // Room for the memtable: a bounded number of pending flushes. If the
    // worker keeps failing, stop waiting (the record is logged and must
    // be applied in order); the failure surfaces through flush().
    let gen0 = st.err_gen;
    while st.frozen.len() > self.opts.max_pending_flushes
      && !st.shutdown
      && st.err_gen == gen0
    {
      if let Some(m) = &st.poisoned {
        return Err(poisoned_err(m));
      }
      st = self.wait(st)?;
    }
    let killed = match apply_record(&self.schema, &self.current, &mut st, &rec)
    {
      Ok(k) => k,
      Err(e) => {
        st.poisoned = Some(format!("applying LSN {lsn}: {e}"));
        self.cv.notify_all();
        return Err(e);
      }
    };
    st.applied_lsn = lsn;
    if is_full(&self.opts, &st) {
      freeze(&self.schema, &self.current, &mut st)?;
      self.worker_cv.notify_one();
    }
    self.cv.notify_all();
    Ok(killed)
  }

  pub(crate) fn upsert(&self, docs: &[Document]) -> Result<()> {
    if docs.is_empty() {
      return Ok(());
    }
    let filled = self.embed_missing(docs)?;
    let docs = filled.as_deref().unwrap_or(docs);
    self.write(codec::encode_upsert(&self.schema, docs)?)?;
    Ok(())
  }

  /// `docs` with the vectors of those that have none computed from their
  /// text, if the collection has an embedding model and any lacks one.
  /// Runs before anything is logged, so the log holds the vectors.
  fn embed_missing(&self, docs: &[Document]) -> Result<Option<Vec<Document>>> {
    if self.schema.embedding.is_none()
      || docs.iter().all(|d| d.vector.is_some())
    {
      return Ok(None);
    }
    // Refuse what would be refused anyway before the costly part.
    self.check_live()?;
    self.check_writable()?;
    crate::embedder::fill_vectors(
      &self.name,
      &self.schema,
      &self.opts,
      &self.model,
      docs,
    )
  }

  pub(crate) fn delete(&self, ids: &[Id]) -> Result<usize> {
    if ids.is_empty() {
      return Ok(0);
    }
    self.write(codec::encode_delete(ids)?)
  }

  /// Deletes, then upserts, in one record; returns how many of `ids`
  /// named a live document.
  pub(crate) fn write_batch(
    &self,
    docs: &[Document],
    ids: &[Id],
  ) -> Result<usize> {
    match (docs.is_empty(), ids.is_empty()) {
      (true, true) => Ok(0),
      (false, true) => self.upsert(docs).map(|()| 0),
      (true, false) => self.delete(ids),
      (false, false) => {
        let filled = self.embed_missing(docs)?;
        let docs = filled.as_deref().unwrap_or(docs);
        self.write(codec::encode_write(&self.schema, docs, ids)?)
      }
    }
  }

  /// Waits until `done(state)` or a failure; flush failures count only if
  /// `flush_errors`. Returns the state lock.
  fn wait_for<'a>(
    &'a self,
    mut st: MutexGuard<'a, State>,
    flush_errors: bool,
    done: impl Fn(&State) -> bool,
  ) -> Result<MutexGuard<'a, State>> {
    let gen0 = st.err_gen;
    loop {
      if done(&st) {
        return Ok(st);
      }
      if let Some(m) = &st.poisoned {
        return Err(poisoned_err(m));
      }
      if flush_errors && st.err_gen != gen0 {
        let msg = st.bg_error.clone().unwrap_or_default();
        return Err(Error::Io(std::io::Error::other(format!(
          "background flush failed: {msg}"
        ))));
      }
      if st.shutdown {
        return Err(Error::invalid("collection is closing"));
      }
      st = self.wait(st)?;
    }
  }

  /// Writes everything applied so far to segments.
  pub(crate) fn flush(&self) -> Result<()> {
    self.check_live()?;
    self.check_writable()?;
    let mut st = self.lock()?;
    if let Some(m) = &st.poisoned {
      return Err(poisoned_err(m));
    }
    if st.applied_lsn > st.frozen_upto {
      freeze(&self.schema, &self.current, &mut st)?;
    }
    let target = st.freeze_seq;
    self.worker_cv.notify_one();
    drop(self.wait_for(st, true, |s| s.flushed_seq >= target)?);
    Ok(())
  }

  /// Flushes, then merges every segment into one without deleted docs.
  pub(crate) fn compact(&self) -> Result<()> {
    self.flush()?;
    let mut st = self.lock()?;
    st.compact_req += 1;
    let req = st.compact_req;
    self.worker_cv.notify_one();
    let st = self.wait_for(st, false, |s| s.compact_done >= req)?;
    if st.compact_failed >= req {
      let msg = st.compact_error.clone().unwrap_or_default();
      return Err(Error::Io(std::io::Error::other(format!(
        "compaction failed: {msg}"
      ))));
    }
    Ok(())
  }

  /// Stops the worker after its current job.
  pub(crate) fn shutdown(&self) {
    if let Ok(mut st) = self.state.lock() {
      st.shutdown = true;
    }
    self.worker_cv.notify_all();
    self.cv.notify_all();
  }

  fn failpoint(&self, at: Failpoint) -> Result<()> {
    if self.opts.failpoint == Some(at) {
      let mut st = self.lock()?;
      st.poisoned = Some(format!("failpoint {at:?}"));
      st.shutdown = true;
      self.cv.notify_all();
      return Err(Error::Io(std::io::Error::other(format!(
        "failpoint {at:?}"
      ))));
    }
    Ok(())
  }

  /// See [`Failpoint::SlowPublish`].
  fn pause(&self) {
    if self.opts.failpoint == Some(Failpoint::SlowPublish) {
      std::thread::sleep(Duration::from_millis(20));
    }
  }

  /// The worker thread's loop.
  pub(crate) fn run_worker(self: Arc<Self>) {
    let mut retry_wait = false;
    let mut flushed_last = false;
    loop {
      let job = {
        let Ok(mut st) = self.state.lock() else {
          return;
        };
        if retry_wait && !st.shutdown {
          st = match self.worker_cv.wait_timeout(st, RETRY_DELAY) {
            Ok((g, _)) => g,
            Err(_) => return,
          };
        }
        loop {
          if st.shutdown || st.poisoned.is_some() {
            return;
          }
          let compaction = if st.compact_req > st.compact_done {
            Some(Job::Compact {
              full: true,
              req: st.compact_req,
              quiet: false,
            })
          } else if self.opts.auto_compact && st.auto_compact_pending {
            Some(Job::Compact {
              full: false,
              req: 0,
              quiet: false,
            })
          } else {
            None
          };
          // Flushes first, but under sustained writes alternate with
          // compaction so merges (and explicit compact calls) are not
          // starved; writers blocked on the flush backlog win, unless
          // segments pile up: every flush adds one, and each write and
          // flush costs a little per segment, so letting flushes win
          // then would only slow them down further.
          let blocked = st.frozen.len() > self.opts.max_pending_flushes
            && st.version.nseg <= max_segments(&self.opts);
          match (st.frozen.front(), compaction) {
            (Some(f), Some(c)) => {
              if blocked || !flushed_last {
                break Job::Flush(*f);
              }
              break c;
            }
            (Some(f), None) => break Job::Flush(*f),
            (None, Some(c)) => break c,
            (None, None) => {}
          }
          // Segments waiting for a graph: merge them once writes pause
          // (at once with a zero delay; checking again at most every
          // millisecond otherwise, so the worker never spins).
          if let Some(lsn) = st.fold_waiting {
            let Some(check) = idle_check(self.opts.merge_idle_delay) else {
              st.fold_waiting = None;
              break Job::Compact {
                full: false,
                req: 0,
                quiet: true,
              };
            };
            let (g, timeout) = match self.worker_cv.wait_timeout(st, check) {
              Ok(r) => r,
              Err(_) => return,
            };
            st = g;
            if timeout.timed_out() && st.fold_waiting.is_some() {
              if st.applied_lsn == lsn && st.frozen.is_empty() {
                st.fold_waiting = None;
                break Job::Compact {
                  full: false,
                  req: 0,
                  quiet: true,
                };
              }
              st.fold_waiting = Some(st.applied_lsn);
            }
            continue;
          }
          if self.opts.lock_memory {
            // Locks to release or retry show up without a job: a search
            // drops the last reference to a merged-away segment.
            let (g, timeout) =
              match self.worker_cv.wait_timeout(st, MEMORY_UPKEEP_EVERY) {
                Ok(r) => r,
                Err(_) => return,
              };
            st = g;
            if timeout.timed_out() {
              drop(st);
              self.memory_upkeep();
              st = match self.state.lock() {
                Ok(g) => g,
                Err(_) => return,
              };
            }
            continue;
          }
          st = match self.worker_cv.wait(st) {
            Ok(g) => g,
            Err(_) => return,
          };
        }
      };
      flushed_last = matches!(job, Job::Flush(_));
      let started = Instant::now();
      // A panic in a job is a broken invariant: poison the collection and
      // wake everyone waiting on the worker instead of leaving them
      // waiting for a thread that is gone.
      let res =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job {
          Job::Flush(f) => self.flush_one(f).map(|_| None),
          Job::Compact { full, req, quiet } => self
            .compact_once(full, quiet)
            .map(|merged| Some((full, req, merged))),
        }));
      let res = match res {
        Ok(r) => r,
        Err(panic) => {
          let msg = panic
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".into());
          self.poison(&format!("background worker panicked: {msg}"));
          return;
        }
      };
      retry_wait = false;
      self.count_job(&job, &res, started.elapsed());
      // Before callers waiting for this job are woken, so a finished
      // merge has released (and retried) its memory locks.
      self.memory_upkeep();
      let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
      if st.poisoned.is_some() {
        self.cv.notify_all();
        return;
      }
      match (res, job) {
        (Ok(Some((full, req, merged))), _) => {
          if full {
            st.compact_done = st.compact_done.max(req);
          } else if !merged {
            st.auto_compact_pending = false;
          }
        }
        (Ok(None), _) => {}
        (Err(e), Job::Compact { full, req, .. }) => {
          // Not retried: an explicit compact() reports the failure to its
          // caller; background merging tries again after the next flush.
          if full {
            st.compact_done = st.compact_done.max(req);
            st.compact_failed = st.compact_failed.max(req);
            st.compact_error = Some(e.to_string());
          } else {
            st.auto_compact_pending = false;
            st.compact_error = Some(e.to_string());
          }
          drop(st);
          self.remove_failed_output();
          self.cv.notify_all();
          continue;
        }
        (Err(e), Job::Flush(_)) => {
          // The frozen memtable stays (its writes are in the log) and the
          // flush is retried after a pause.
          st.bg_error = Some(e.to_string());
          st.err_gen += 1;
          retry_wait = true;
          drop(st);
          self.remove_failed_output();
          self.cv.notify_all();
          continue;
        }
      }
      drop(st);
      self.cv.notify_all();
    }
  }

  /// Counts a finished background job for [`Core::metrics`].
  fn count_job(
    &self,
    job: &Job,
    res: &Result<Option<(bool, u64, bool)>>,
    took: Duration,
  ) {
    let c = &self.counters;
    let add = |n: &AtomicU64, v: u64| n.fetch_add(v, Ordering::Relaxed);
    match (job, res) {
      (Job::Flush(_), Ok(_)) => {
        add(&c.flushes, 1);
        add(&c.flush_nanos, nanos(took));
      }
      (Job::Flush(_), Err(_)) => {
        add(&c.flush_failures, 1);
      }
      (Job::Compact { .. }, Ok(Some((_, _, true)))) => {
        add(&c.merges, 1);
        add(&c.merge_nanos, nanos(took));
      }
      (Job::Compact { .. }, Ok(_)) => {}
      (Job::Compact { .. }, Err(_)) => {
        add(&c.merge_failures, 1);
      }
    }
  }

  /// Refuses further writes, wakes every waiter and stops the worker.
  fn poison(&self, msg: &str) {
    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
    st.poisoned.get_or_insert_with(|| msg.to_string());
    st.shutdown = true;
    drop(st);
    self.cv.notify_all();
    self.worker_cv.notify_all();
  }

  /// Deletes files a failed job wrote for a segment it never committed
  /// (ids at or above the manifest's `next_segment_id`). Only the worker
  /// creates segments, and it is between jobs, so nothing is in flight.
  fn remove_failed_output(&self) {
    let next = match self.disk.lock() {
      Ok(d) => d.manifest.next_segment_id,
      Err(_) => return,
    };
    // Best effort: the files are harmless, and the next open retries.
    if let Ok(files) = uncommitted(&self.dir, next) {
      let _ = remove_files(&self.dir, &files);
    }
  }

  /// Writes the oldest frozen memtable as a segment and publishes it.
  fn flush_one(&self, f: Frozen) -> Result<()> {
    self.with_wal(Wal::rotate)?;
    match self.opts.failpoint {
      Some(Failpoint::SlowFlush) => {
        std::thread::sleep(Duration::from_millis(300))
      }
      Some(Failpoint::PanicInFlush) => panic!("failpoint PanicInFlush"),
      _ => {}
    }
    let mut disk = self.disk.lock().map_err(|_| poisoned_err("disk lock"))?;
    let v = self.snapshot();
    let mem = v.views[v.nseg..]
      .iter()
      .filter_map(View::memtable)
      .find(|m| m.id == f.mem_id)
      .cloned()
      .ok_or_else(|| Error::invalid("frozen memtable vanished"))?;
    drop(v);
    let seg_id = disk.manifest.next_segment_id;
    // While writes outpace the worker (more memtables wait behind this
    // one, or earlier flushes already left their graphs to a merge), the
    // segment gets no graph: a merge soon inserts its vectors into a
    // larger graph, so building one now would be work thrown away.
    let graph = !self.lazy_graph() || {
      let st = self.lock()?;
      st.frozen.len() <= 1 && !has_trailing_flats(&seg_sizes(&st.version))
    };
    let seg = {
      let g = read(&mem.inner);
      if g.docs > 0 {
        let entry = segment::write_from_memtable(
          &self.dir,
          seg_id,
          &mem,
          &g,
          &self.schema,
          &self.opts,
          graph,
        )?;
        let mut s = Segment::open(&self.dir, &entry, &self.schema)?;
        s.from_mem = Some(mem.id);
        self.keep_in_memory(&s);
        Some(Arc::new(s))
      } else {
        None
      }
    };
    self.failpoint(Failpoint::AfterSegmentWrite)?;
    // Tombstones to persist: every segment's current ones, and the new
    // segment's (the frozen memtable's, same doc ids).
    let mut targets: Vec<(u64, Arc<BitSet>, usize, u32)> = Vec::new();
    {
      let st = self.lock()?;
      let v = &st.version;
      for view in &v.views[..v.nseg] {
        let s = view.segment().expect("segment");
        targets.push((s.id, view.tomb.clone(), view.deleted, s.len));
      }
      if let Some(s) = &seg {
        let view = v.views[v.nseg..]
          .iter()
          .find(|w| w.memtable().is_some_and(|m| m.id == f.mem_id))
          .ok_or_else(|| Error::invalid("frozen memtable vanished"))?;
        targets.push((s.id, view.tomb.clone(), view.deleted, s.len));
      }
    }
    // The captured tombstones may include deletes logged after the
    // checkpoint and not yet synced. Persisting them before their log
    // records are durable would let a power cut keep a delete (for
    // example the old version of a replaced document) while losing the
    // write that caused it. One sync per flush makes them durable first.
    self.with_wal(Wal::sync)?;
    self.pause();
    let mut m = disk.manifest.clone();
    let prev_checkpoint = m.wal_checkpoint_lsn;
    if let Some(s) = &seg {
      m.segments.push(s.entry.clone());
      m.next_segment_id = seg_id + 1;
    }
    let mut written = Vec::new();
    for (id, tomb, deleted, len) in targets {
      let (ver, persisted) = disk.tombs.get(&id).cloned().unwrap_or((0, None));
      let changed = match &persisted {
        Some(p) => !Arc::ptr_eq(p, &tomb),
        None => deleted > 0,
      };
      if !changed {
        continue;
      }
      let mut bits = (*tomb).clone();
      bits.grow(len as usize);
      let name = write_tombstones(&self.dir, id, ver + 1, &bits)?;
      if let Some(e) = m.segments.iter_mut().find(|e| e.id == id) {
        e.tombstones = Some(name);
      }
      written.push((id, ver + 1, tomb));
    }
    m.wal_checkpoint_lsn = f.checkpoint.max(prev_checkpoint);
    self.commit(&mut disk, &mut m)?;
    if self.opts.failpoint == Some(Failpoint::FailAfterCommit) {
      return Err(self.fatal("failpoint FailAfterCommit"));
    }
    disk.manifest = m;
    for (id, ver, t) in written {
      disk.tombs.insert(id, (ver, Some(t)));
    }
    if let Some(s) = &seg {
      disk.tombs.entry(s.id).or_insert((0, None));
    }
    self.failpoint(Failpoint::AfterManifestCommit)?;
    {
      let mut st = self.lock()?;
      let mut nv = (*st.version).clone();
      let i = nv.nseg;
      let is_f = nv.views[i].memtable().is_some_and(|m| m.id == f.mem_id);
      if !is_f {
        drop(st);
        return Err(self.fatal("frozen memtables out of order"));
      }
      match &seg {
        Some(s) => {
          let old = &nv.views[i];
          nv.views[i] = View {
            src: Source::Seg(s.clone()),
            len: s.len,
            tomb: old.tomb.clone(),
            deleted: old.deleted,
          };
          nv.nseg += 1;
        }
        None => {
          nv.views.remove(i);
        }
      }
      st.frozen.pop_front();
      st.checkpoint_lsn = f.checkpoint.max(st.checkpoint_lsn);
      st.auto_compact_pending = true;
      publish(&self.current, &mut st, nv);
      self.note_waiting_flats(&mut st);
      self.cv.notify_all();
    }
    self.seal(&mut disk)?;
    self.tidy(&disk);
    // Only now does `flush()` return: the log is short again.
    self.lock()?.flushed_seq = f.seq;
    self.cv.notify_all();
    Ok(())
  }

  /// Commits the current manifest once more, unchanged. The store keeps
  /// the two newest generations and falls back to the older one if the
  /// newest is unreadable, so until this second commit the generation
  /// before the change stays in charge of its files and of the log from
  /// its checkpoint on. Afterwards both retained generations describe the
  /// same state, so [`Core::tidy`] can release everything the change made
  /// obsolete: merged-away segments right after a compaction, the log
  /// right after a flush. A manifest is a few kilobytes, so this costs two
  /// small fsyncs per flush or merge.
  fn seal(&self, disk: &mut Disk) -> Result<()> {
    let mut m = disk.manifest.clone();
    self.commit(disk, &mut m)?;
    disk.manifest = m;
    Ok(())
  }

  /// Deletes log files below the oldest retained manifest's checkpoint
  /// and segment files no retained manifest names, except what running
  /// backups pinned. Cleanup only: the change is already durable and
  /// visible, and a failure leaves extra files that the next flush or
  /// merge removes.
  fn tidy(&self, disk: &Disk) {
    let oldest = disk
      .store
      .retained()
      .iter()
      .map(|m| m.wal_checkpoint_lsn)
      .min()
      .unwrap_or(0);
    let (pinned, pinned_from) = self.pinned();
    let keep_from = (oldest + 1).min(pinned_from);
    if let Err(e) = self.with_wal(|w| w.truncate_before(keep_from)) {
      self.warn(&format!("WAL truncation failed: {e}"));
    }
    if let Err(e) = disk.store.gc(true, &pinned) {
      self.warn(&format!("removing obsolete files failed: {e}"));
    }
  }

  /// Commits a manifest. Any error is fatal: once the commit has started
  /// the manifest may be durable (the rename can succeed and the
  /// directory sync fail), so retrying the job could rewrite files a
  /// committed manifest names. Reopening recovers from whatever is on
  /// disk.
  fn commit(&self, disk: &mut Disk, m: &mut Manifest) -> Result<()> {
    disk
      .store
      .commit(m)
      .map_err(|e| self.fatal(&format!("manifest commit failed: {e}")))
  }

  /// Poisons the collection and returns the error to report.
  fn fatal(&self, msg: &str) -> Error {
    self.poison(msg);
    poisoned_err(msg)
  }

  /// Records a background problem that needs no action from callers.
  fn warn(&self, msg: &str) {
    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
    st.bg_error = Some(msg.to_string());
  }

  /// Whether flushes may leave a segment's graph to a later merge: the
  /// schema asks for HNSW and background merging is on.
  fn lazy_graph(&self) -> bool {
    self.opts.auto_compact
      && self
        .schema
        .vector
        .as_ref()
        .is_some_and(|f| matches!(f.index, IndexKind::Hnsw { .. }))
  }

  /// Arms the quiet-period merge of segments waiting for a graph (see
  /// [`pick_fold`]) if there is one to do, else disarms it.
  fn note_waiting_flats(&self, st: &mut State) {
    let sizes = seg_sizes(&st.version);
    if self.lazy_graph()
      && has_trailing_flats(&sizes)
      && pick_fold(&sizes, &self.opts, true).is_some()
    {
      let lsn = st.applied_lsn;
      st.fold_waiting.get_or_insert(lsn);
    } else {
      st.fold_waiting = None;
    }
  }

  /// One merge (all segments if `full`, else what the policy picks).
  /// Returns whether anything was merged.
  fn compact_once(&self, full: bool, quiet: bool) -> Result<bool> {
    let mut disk = self.disk.lock().map_err(|_| poisoned_err("disk lock"))?;
    let v = self.snapshot();
    let segs: Vec<(Arc<Segment>, Arc<BitSet>, usize)> = v.views[..v.nseg]
      .iter()
      .map(|w| {
        (
          w.segment().expect("segment").clone(),
          w.tomb.clone(),
          w.deleted,
        )
      })
      .collect();
    drop(v);
    let range = if full {
      if segs.len() > 1 || segs.iter().any(|s| s.2 > 0) {
        0..segs.len()
      } else {
        return Ok(false);
      }
    } else {
      let sizes: Vec<SegSize> =
        segs.iter().map(|(s, _, d)| seg_size(s, *d)).collect();
      match pick_merge(&sizes, &self.opts, self.lazy_graph(), quiet) {
        Some(r) => r,
        None => {
          let mut st = self.lock()?;
          self.note_waiting_flats(&mut st);
          return Ok(false);
        }
      }
    };
    let run = &segs[range.clone()];
    let id = disk.manifest.next_segment_id;
    let inputs: Vec<(&Segment, &BitSet)> =
      run.iter().map(|(s, t, _)| (&**s, &**t)).collect();
    let merged =
      segment::write_merged(&self.dir, id, &inputs, &self.schema, &self.opts)?;
    let merged = match merged {
      Some((entry, maps)) => {
        let s = Segment::open(&self.dir, &entry, &self.schema)?;
        self.keep_in_memory(&s);
        Some((Arc::new(s), maps))
      }
      None => None,
    };
    self.failpoint(Failpoint::AfterCompactionWrite)?;
    self.pause();
    if full && self.opts.failpoint == Some(Failpoint::FailCompaction) {
      return Err(Error::Io(std::io::Error::other("failpoint FailCompaction")));
    }
    let run_ids: HashSet<u64> = run.iter().map(|(s, _, _)| s.id).collect();
    let mut m = disk.manifest.clone();
    let pos = m
      .segments
      .iter()
      .position(|e| run_ids.contains(&e.id))
      .ok_or_else(|| Error::invalid("merged segments not in manifest"))?;
    let in_order = m.segments[pos..]
      .iter()
      .take(run.len())
      .map(|e| e.id)
      .eq(run.iter().map(|(s, _, _)| s.id));
    if !in_order {
      return Err(Error::invalid("manifest and memory disagree on segments"));
    }
    let replacement: Vec<_> =
      merged.iter().map(|(s, _)| s.entry.clone()).collect();
    m.segments.splice(pos..pos + run.len(), replacement);
    if merged.is_some() {
      m.next_segment_id = id + 1;
    }
    // Docs deleted by writes not yet durable are about to disappear from
    // disk for good: make those writes durable first.
    self.with_wal(Wal::sync)?;
    self.commit(&mut disk, &mut m)?;
    disk.manifest = m;
    for sid in &run_ids {
      disk.tombs.remove(sid);
    }
    if let Some((s, _)) = &merged {
      disk.tombs.insert(s.id, (0, None));
    }
    {
      let mut st = self.lock()?;
      let mut nv = (*st.version).clone();
      let same = nv.views[range.clone()]
        .iter()
        .zip(run)
        .all(|(w, (s, _, _))| w.segment().is_some_and(|x| Arc::ptr_eq(x, s)));
      if !same {
        drop(st);
        return Err(self.fatal("segments changed during a merge"));
      }
      let new_view = merged.as_ref().map(|(s, maps)| {
        let mut bits = BitSet::new(s.len as usize);
        for (k, w) in nv.views[range.clone()].iter().enumerate() {
          let t0 = &run[k].1;
          for d in w.tomb.iter() {
            if !t0.contains(d) {
              let new = maps[k][d as usize];
              if new != DELETED {
                bits.insert(new);
              }
            }
          }
        }
        let deleted = bits.count();
        View {
          src: Source::Seg(s.clone()),
          len: s.len,
          tomb: Arc::new(bits),
          deleted,
        }
      });
      let removed = range.len();
      let added = usize::from(new_view.is_some());
      nv.views.splice(range.clone(), new_view);
      nv.nseg = nv.nseg + added - removed;
      publish(&self.current, &mut st, nv);
      self.note_waiting_flats(&mut st);
      self.cv.notify_all();
    }
    self.failpoint(Failpoint::AfterCompactionCommit)?;
    self.seal(&mut disk)?;
    self.tidy(&disk);
    Ok(true)
  }

  /// Segment ids running backups pinned, and the first log record they
  /// need (`Lsn::MAX` if none).
  fn pinned(&self) -> (Vec<u64>, Lsn) {
    let p = self.pins.lock().unwrap_or_else(|e| e.into_inner());
    let ids = p.active.values().flat_map(|(s, _)| s.iter().copied());
    let from = p.active.values().map(|(_, l)| *l).min();
    (ids.collect(), from.unwrap_or(Lsn::MAX))
  }

  /// Pins the files of `m` (see the module docs) until the guard drops.
  /// Call with `disk` held, so no tidy runs in between.
  fn pin(&self, m: &Manifest) -> PinGuard<'_> {
    let mut p = self.pins.lock().unwrap_or_else(|e| e.into_inner());
    p.next += 1;
    let id = p.next;
    let segs = m.segments.iter().map(|e| e.id).collect();
    p.active.insert(id, (segs, m.wal_checkpoint_lsn + 1));
    PinGuard { core: self, id }
  }

  /// Writes a consistent copy of the collection into `dst` (a new, empty
  /// directory) while it keeps serving reads and writes; see the module
  /// docs. The copy holds every write acknowledged before the call.
  /// `xfer` decides between hard links and copies for segment files.
  pub(crate) fn backup_into(
    &self,
    dst: &Path,
    xfer: &Transfer,
  ) -> Result<CollectionBackup> {
    self.check_live()?;
    let (m, _pin) = {
      let disk = self.disk.lock().map_err(|_| poisoned_err("disk lock"))?;
      let m = disk.manifest.clone();
      let pin = self.pin(&m);
      (m, pin)
    };
    let snap = self.with_wal(|w| Ok(w.snapshot()))?;
    if self.opts.failpoint == Some(Failpoint::SlowBackup) {
      std::thread::sleep(Duration::from_millis(500));
    }
    if let Some(h) = &self.opts.backup_hold {
      h.hold();
    }
    // The log from the segment holding the checkpoint's successor on, as
    // `Wal::truncate_before(checkpoint + 1)` would leave it; the active
    // segment only up to the snapshot's length.
    let segs = &snap.segments;
    let wal: Vec<(PathBuf, Option<u64>)> = segs
      .iter()
      .enumerate()
      .filter(|(i, _)| {
        segs
          .get(i + 1)
          .is_none_or(|n| n.0 > m.wal_checkpoint_lsn + 1)
      })
      .map(|(i, (_, p))| {
        (p.clone(), (i + 1 == segs.len()).then_some(snap.active_len))
      })
      .collect();
    let last = snap.last_lsn.max(m.wal_checkpoint_lsn);
    let res = crate::backup::write_collection(
      &self.name, &self.dir, dst, xfer, &m, &wal, last,
    );
    // Files are copied by path. A drop marks the collection before it
    // renames the directory away (and a new collection of the same name
    // may then take the path), so if the collection is still live now,
    // every file came from this collection. If it was dropped, what was
    // copied may be missing or belong to another collection: report the
    // drop, whatever the copy returned.
    self.check_live()?;
    res
  }

  /// Counters of background work and disk use.
  pub(crate) fn metrics(&self) -> Result<CollectionMetrics> {
    self.check_live()?;
    let v = self.snapshot();
    let segment_bytes = v.views[..v.nseg]
      .iter()
      .filter_map(View::segment)
      .map(|s| s.bytes)
      .sum();
    let (wal_bytes, ws) = if self.read_only {
      (dir_bytes(&self.dir.join(WAL_DIR)), Default::default())
    } else {
      self.with_wal(|w| Ok((w.disk_bytes(), w.stats())))?
    };
    let refusing = self.lock().map(|st| st.poisoned.is_some()).unwrap_or(true);
    let c = &self.counters;
    let get = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let secs = |n: &AtomicU64| get(n) as f64 / 1e9;
    Ok(CollectionMetrics {
      flushes: get(&c.flushes),
      flush_seconds: secs(&c.flush_nanos),
      flush_failures: get(&c.flush_failures),
      compactions: get(&c.merges),
      compaction_seconds: secs(&c.merge_nanos),
      compaction_failures: get(&c.merge_failures),
      segment_bytes,
      wal_bytes,
      wal_appended_bytes: ws.bytes,
      wal_syncs: ws.syncs,
      refusing_writes: refusing,
    })
  }

  /// Sizes and counters; with `measure`, also how much is resident.
  pub(crate) fn stats(&self, measure: bool) -> Result<CollectionStats> {
    self.check_live()?;
    let (v, last, cp, pending) = {
      let st = self.lock()?;
      (
        st.version.clone(),
        st.applied_lsn,
        st.checkpoint_lsn,
        st.frozen.len(),
      )
    };
    let mut s = CollectionStats {
      pending_flushes: pending,
      last_lsn: last,
      durable_lsn: if self.read_only {
        last
      } else {
        self.with_wal(|w| Ok(w.durable_lsn())).unwrap_or(0)
      },
      checkpoint_lsn: cp,
      ..Default::default()
    };
    let mem = memory::residency(
      v.views.iter().filter_map(View::segment).map(|s| &**s),
      measure,
    );
    s.mapped_bytes = mem.mapped;
    s.resident_bytes = mem.resident;
    s.locked_bytes = mem.locked;
    for w in &v.views {
      let live = u64::from(w.len) - w.deleted as u64;
      s.live_docs += live;
      s.deleted_docs += w.deleted as u64;
      match &w.src {
        Source::Mem(_) => s.memtable_docs += u64::from(w.len),
        Source::Seg(seg) => s.segments.push(SegmentStats {
          id: seg.id,
          docs: u64::from(seg.len),
          deleted: w.deleted as u64,
          vector_index: seg.vectors.as_ref().map_or("none", |x| x.kind_name()),
        }),
      }
    }
    Ok(s)
  }
}

/// A collection handle. Cheap to clone; all clones share one collection.
/// Every method may be called from many threads at once.
#[derive(Clone)]
pub struct Collection {
  pub(crate) h: Arc<Handle>,
}

impl std::fmt::Debug for Collection {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Collection")
      .field("name", &self.h.core.name)
      .finish()
  }
}

/// Owns the worker thread; stops it when the last handle goes away.
pub(crate) struct Handle {
  pub core: Arc<Core>,
  worker: Mutex<Option<JoinHandle<()>>>,
  /// Keeps the database directory locked while any handle lives (none
  /// for a reader beside a writer).
  _lock: Option<Arc<muninn_store::DirLock>>,
}

impl Handle {
  pub(crate) fn start(
    core: Core,
    lock: Option<Arc<muninn_store::DirLock>>,
  ) -> Result<Arc<Handle>> {
    let core = Arc::new(core);
    // A read-only collection never flushes or merges: no worker.
    let worker = if core.read_only {
      None
    } else {
      let c = core.clone();
      Some(
        std::thread::Builder::new()
          .name(format!("muninn-{}", core.name))
          .spawn(move || c.run_worker())?,
      )
    };
    Ok(Arc::new(Handle {
      core,
      worker: Mutex::new(worker),
      _lock: lock,
    }))
  }

  /// Stops the worker and waits for it.
  pub(crate) fn stop(&self) {
    self.core.shutdown();
    let t = self.worker.lock().ok().and_then(|mut g| g.take());
    if let Some(t) = t {
      let _ = t.join();
    }
  }
}

impl Drop for Handle {
  fn drop(&mut self) {
    self.stop();
  }
}

impl Collection {
  /// The collection's name.
  pub fn name(&self) -> &str {
    &self.h.core.name
  }

  /// The collection's schema.
  pub fn schema(&self) -> &Schema {
    &self.h.core.schema
  }

  /// Inserts or replaces documents, atomically: after a crash the whole
  /// batch is there or none of it, and no search sees part of it. Returns
  /// once the batch is as durable as [`crate::Options::durability`]
  /// promises and visible to searches.
  ///
  /// An error means the batch may or may not have been applied (for
  /// example when the disk failed after logging it); validation errors
  /// (wrong dimension, unknown field) mean it was not.
  pub fn upsert(&self, docs: &[Document]) -> Result<()> {
    self.h.core.upsert(docs)
  }

  /// Deletes documents by id, atomically like [`Collection::upsert`].
  /// Unknown ids are ignored.
  pub fn delete(&self, ids: &[Id]) -> Result<()> {
    self.h.core.delete(ids)?;
    Ok(())
  }

  /// Deletes `deletes` and upserts `upserts` as one atomic batch, like
  /// [`Collection::upsert`]: after a crash all of it is there or none of
  /// it, and no search sees part of it. The deletes come first, so an id
  /// in both lists ends up holding its new document. Unknown ids among
  /// `deletes` are ignored.
  ///
  /// A batch that both deletes and upserts is logged in a record format
  /// that releases before this method existed cannot read; they refuse a
  /// collection holding one (as newer data) until it has been flushed.
  pub fn write(&self, upserts: &[Document], deletes: &[Id]) -> Result<()> {
    self.h.core.write_batch(upserts, deletes).map(|_| ())
  }

  /// Like [`Collection::write`], and returns how many of `deletes` named
  /// a document that existed before the batch (an id listed twice counts
  /// once), as [`Collection::delete_counted`] does.
  pub fn write_counted(
    &self,
    upserts: &[Document],
    deletes: &[Id],
  ) -> Result<usize> {
    self.h.core.write_batch(upserts, deletes)
  }

  /// Like [`Collection::delete`], and returns how many of `ids` named a
  /// document that existed (an id listed twice counts once). The count
  /// is exact even with concurrent writers: it is taken when the batch is
  /// applied, in log order.
  pub fn delete_counted(&self, ids: &[Id]) -> Result<usize> {
    self.h.core.delete(ids)
  }

  /// The current version of a document, if it exists. For cosine
  /// collections the returned vector is normalised.
  pub fn get(&self, id: &Id) -> Result<Option<Document>> {
    self.h.core.check_live()?;
    crate::search::get(&self.h.core, id)
  }

  /// Every live document whose payload matches `filter` (every live
  /// document without one), in the order they were written; a replaced
  /// document comes at the position of its last write. Filter fields must
  /// be declared filterable.
  ///
  /// The scan reads one consistent snapshot, taken now: no write is seen
  /// in part, and writes made while it runs are not seen. Documents are
  /// read as the iterator advances, a few at a time, so the documents
  /// held in memory stay few however large the collection is. Writers
  /// are held up at most for copying a few documents, and with a filter
  /// once per in-memory part for evaluating the filter on it (under the
  /// same lock a search takes). The snapshot keeps what it needs until
  /// the `Scan` is dropped (like a running search): the files of its
  /// segments, and its in-memory parts (recent writes, at most a few
  /// memtables) even after they were flushed. Drop scans you no longer
  /// read.
  ///
  /// ```no_run
  /// # fn f(c: &muninn::Collection) -> muninn::Result<()> {
  /// for doc in c.scan(None)? {
  ///   let doc = doc?;
  ///   println!("{:?}", doc.id);
  /// }
  /// # Ok(())
  /// # }
  /// ```
  pub fn scan(&self, filter: Option<&crate::Filter>) -> Result<crate::Scan> {
    crate::Scan::new(self, filter, None)
  }

  /// Continues a scan where `cursor` (from [`crate::Scan::cursor`] or a
  /// [`crate::ScanPage`]) left off, on a new snapshot: documents written
  /// after the cursor's position are returned, those before it are not.
  /// A document written again (replaced) since the cursor was made is
  /// returned again at its new position, a deleted one is not returned.
  /// No document is ever skipped. But after a merge (background merging,
  /// or [`Collection::compact`]) of the part of the collection the cursor
  /// points into, or after the collection was reopened for a position
  /// among unflushed writes, the scan restarts at the beginning of the
  /// merged part: documents may come again, up to the whole merged part,
  /// and after `compact()` possibly the whole collection. Callers that
  /// must not see a document twice deduplicate by id, or hold one
  /// [`crate::Scan`] (one snapshot) instead of resuming. A cursor only
  /// makes sense for the collection that made it.
  pub fn scan_from(
    &self,
    filter: Option<&crate::Filter>,
    cursor: &crate::ScanCursor,
  ) -> Result<crate::Scan> {
    crate::Scan::new(self, filter, Some(cursor))
  }

  /// One page of a scan: up to `limit` documents from `cursor` on (from
  /// the beginning without one), and the cursor of the next page, `None`
  /// once the scan reached the end. Each page reads its own snapshot, so
  /// nothing is held between pages; see [`Collection::scan_from`] for
  /// what that means when the collection changes in between.
  pub fn scan_page(
    &self,
    filter: Option<&crate::Filter>,
    cursor: Option<&crate::ScanCursor>,
    limit: usize,
  ) -> Result<crate::ScanPage> {
    let mut s = crate::Scan::new(self, filter, cursor)?;
    let documents = s.by_ref().take(limit).collect::<Result<Vec<_>>>()?;
    let next = if s.has_more()? {
      Some(s.cursor())
    } else {
      None
    };
    Ok(crate::ScanPage { documents, next })
  }

  pub(crate) fn core(&self) -> &Core {
    &self.h.core
  }

  /// Searches; see [`crate::Query`].
  pub fn search(&self, q: &crate::Query) -> Result<Vec<crate::SearchHit>> {
    self.h.core.check_live()?;
    crate::search::search(&self.h.core, q)
  }

  /// Writes everything written so far into segments and shortens the
  /// write-ahead log. Not needed for durability (the log provides it);
  /// useful before a backup or to make the next open faster.
  pub fn flush(&self) -> Result<()> {
    self.h.core.flush()
  }

  /// Flushes, then merges all segments into one, dropping deleted and
  /// replaced documents for good. Searches and writes continue meanwhile.
  pub fn compact(&self) -> Result<()> {
    self.h.core.compact()
  }

  /// Sizes and counters, including how much of the collection is in RAM
  /// right now ([`CollectionStats::resident_bytes`]). Measuring that asks
  /// the OS about every page of the segment files (`mincore` on Unix,
  /// `QueryWorkingSetEx` on Windows): about 0.3 ms per GiB of segment
  /// files on Linux. Code that only needs counts, often, should call
  /// [`Collection::stats_without_residency`].
  pub fn stats(&self) -> Result<CollectionStats> {
    self.h.core.stats(true)
  }

  /// [`Collection::stats`] without measuring how much is in RAM:
  /// [`CollectionStats::resident_bytes`] is `None`, everything else is
  /// the same, and the call costs microseconds whatever the size.
  pub fn stats_without_residency(&self) -> Result<CollectionStats> {
    self.h.core.stats(false)
  }

  /// Counters of background work and disk use, for monitoring.
  pub fn metrics(&self) -> Result<CollectionMetrics> {
    self.h.core.metrics()
  }

  /// Writes a consistent copy of this collection to `target` while it
  /// keeps serving reads and writes: a database directory holding only
  /// this collection, which [`crate::Database::open`] opens like any
  /// other. See [`crate::Database::backup_to`].
  pub fn backup_to(
    &self,
    target: impl AsRef<Path>,
  ) -> Result<crate::BackupReport> {
    self.backup_with(target, &crate::BackupOptions::default())
  }

  /// [`Collection::backup_to`] with options (`collections` is ignored).
  pub fn backup_with(
    &self,
    target: impl AsRef<Path>,
    opts: &crate::BackupOptions,
  ) -> Result<crate::BackupReport> {
    // Before anything is created at the target.
    self.h.core.check_writable()?;
    crate::backup::backup_collections(
      target.as_ref(),
      &self.h.core.db_dir(),
      self.h.core.opts.failpoint,
      vec![(
        self.name().to_string(),
        crate::backup::Source::Live(Ok(self.clone())),
      )],
      opts,
    )
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn opts() -> Options {
    Options {
      memtable_max_docs: 100,
      merge_factor: 4,
      ..Options::default()
    }
  }

  /// Graph segments of (live, total) docs.
  fn g(s: &[(u64, u64)]) -> Vec<SegSize> {
    s.iter()
      .map(|&(live, total)| SegSize {
        live,
        total,
        graph: true,
      })
      .collect()
  }

  fn flat(live: u64) -> SegSize {
    SegSize {
      live,
      total: live,
      graph: false,
    }
  }

  fn pick(s: &[(u64, u64)], o: &Options) -> Option<std::ops::Range<usize>> {
    pick_merge(&g(s), o, false, false)
  }

  #[test]
  fn idle_check_merges_at_once_or_waits_at_least_a_millisecond() {
    assert_eq!(idle_check(Duration::ZERO), None);
    for d in [Duration::from_nanos(1), Duration::from_micros(1)] {
      assert_eq!(idle_check(d), Some(MIN_IDLE_CHECK), "{d:?}");
    }
    assert_eq!(idle_check(MIN_IDLE_CHECK), Some(MIN_IDLE_CHECK));
    let d = Duration::from_millis(5);
    assert_eq!(idle_check(d), Some(d));
  }

  #[test]
  fn policy_bounds_count_then_tiers_then_deletes() {
    let o = opts();
    assert_eq!(pick(&[(100, 100), (10, 100)], &o), Some(1..2));
    // A tier window wins over a segment with many deletes.
    let s = [(10, 100), (90, 90), (100, 100), (50, 50), (80, 80)];
    assert_eq!(pick(&s, &o), Some(0..4));
    assert_eq!(pick(&[(100, 100); 3], &o), None);
    let s = [(1000, 1000), (90, 90), (100, 100), (50, 50), (80, 80)];
    assert_eq!(pick(&s, &o), Some(1..5));
    // A different tier in the window blocks it.
    let s = [(90, 90), (1000, 1000), (100, 100), (50, 50), (80, 80)];
    assert_eq!(pick(&s, &o), None);
    // Too many segments: smallest neighbouring pair.
    let mut s = vec![(1000u64, 1000u64); 3 * 4 + 9];
    for (i, x) in s.iter_mut().enumerate() {
      if i % 2 == 0 {
        *x = (5000 + i as u64, 5000 + i as u64);
      }
    }
    s[7] = (1, 1);
    let r = pick(&s, &o).unwrap();
    assert!(r.contains(&7) && r.len() == 2);
  }

  #[test]
  fn fold_waits_for_enough_flat_segments_then_extends_the_graph() {
    let o = Options {
      memtable_max_docs: 100,
      merge_factor: 4,
      hnsw_min_docs: 50,
      ..Options::default()
    };
    let fold = |s: &[SegSize], quiet| pick_merge(s, &o, true, quiet);
    // One memtable's worth after a small graph: fold into it.
    let mut s = g(&[(100, 100)]);
    s.push(flat(100));
    assert_eq!(fold(&s, false), Some(0..2));
    // A large graph waits for a quarter of its size or four segments...
    let mut s = g(&[(1000, 1000)]);
    s.extend([flat(100), flat(100)]);
    assert_eq!(fold(&s, false), None);
    s.push(flat(100));
    assert_eq!(fold(&s, false), Some(0..4));
    let mut s = g(&[(1000, 1000)]);
    s.extend([flat(100), flat(100)]);
    // ... or for writes to pause.
    assert_eq!(fold(&s, true), Some(0..3));
    // Without lazy graphs the old policy applies.
    assert_eq!(pick_merge(&s, &o, false, true), None);
    // A graph with deletes is not extended (it must lose them first):
    // the run gets a graph of its own.
    let mut s = g(&[(900, 1000)]);
    s.extend([flat(100); 4]);
    assert_eq!(fold(&s, false), Some(1..5));
    // Nor is one too large to rewrite for so few documents.
    let mut s = g(&[(100_000, 100_000)]);
    s.extend([flat(100); 4]);
    assert_eq!(fold(&s, false), Some(1..5));
    // A single small flat segment with nothing to fold into stays.
    assert_eq!(fold(&[flat(10)], true), None);
    assert_eq!(fold(&[flat(60)], true), Some(0..1));
    assert!(!has_trailing_flats(&g(&[(1, 1)])));
  }

  /// Background merges never produce segments above `max_merge_docs`,
  /// also when a long graphless tail cannot be folded into a graph.
  #[test]
  fn fold_respects_max_merge_docs() {
    let o = Options {
      memtable_max_docs: 1000,
      merge_factor: 4,
      hnsw_min_docs: 10,
      max_merge_docs: 2500,
      ..Options::default()
    };
    let s = vec![flat(1000); 4];
    let r = pick_merge(&s, &o, true, false);
    let docs: u64 = r.clone().map_or(0, |r| s[r].iter().map(|x| x.live).sum());
    assert!(docs <= o.max_merge_docs as u64, "{r:?} merges {docs} docs");
    // The oldest segments that fit go first.
    assert_eq!(r, Some(0..2));
  }

  /// A graphless run left between graph segments (for example by the
  /// segment-count rule merging the end of a run) is still folded.
  #[test]
  fn stranded_graphless_segments_are_folded() {
    let o = Options {
      memtable_max_docs: 100,
      merge_factor: 4,
      hnsw_min_docs: 50,
      ..Options::default()
    };
    // G, F, G': F is folded into G when the rewrite is proportionate.
    let mut s = g(&[(1_000, 1_000)]);
    s.push(flat(100));
    s.extend(g(&[(200, 200)]));
    assert_eq!(pick_merge(&s, &o, true, false), Some(0..2));
    // Not for a few documents into a large G: a small F stays (it is
    // scanned exactly, which is cheap at that size) ...
    let mut s = g(&[(10_000, 10_000)]);
    s.push(flat(30));
    s.extend(g(&[(200, 200)]));
    assert_eq!(pick_merge(&s, &o, true, true), None);
    // ... and a large enough F gets a graph of its own, as it does when
    // G has deletes and cannot be extended.
    s[1] = flat(60);
    assert_eq!(pick_merge(&s, &o, true, false), Some(1..2));
    let mut s = g(&[(900, 1_000)]);
    s.push(flat(60));
    s.extend(g(&[(200, 200)]));
    assert_eq!(pick_merge(&s, &o, true, false), Some(1..2));
  }

  /// A small graphless segment that fits under `max_merge_docs` with no
  /// neighbour must not keep the segments after it from getting graphs
  /// (they would stay graphless forever, and so would every later flush).
  #[test]
  fn small_head_that_cannot_pair_does_not_stop_folding() {
    let o = Options {
      memtable_max_docs: 50_000,
      merge_factor: 4,
      hnsw_min_docs: 10_000,
      max_merge_docs: 50_000,
      ..Options::default()
    };
    let mut s = vec![flat(1000)];
    for _ in 0..40 {
      s.push(flat(50_000));
    }
    assert_eq!(pick_merge(&s, &o, true, true), Some(1..2));
  }

  /// Applies `pick_merge` until it picks nothing, modelling each merge as
  /// one segment of the summed live documents (with a graph if large
  /// enough). Returns the final segments, or `None` if it did not end.
  fn settle(
    mut s: Vec<SegSize>,
    o: &Options,
    quiet: bool,
  ) -> Option<Vec<SegSize>> {
    for _ in 0..10_000 {
      let Some(r) = pick_merge(&s, o, true, quiet) else {
        return Some(s);
      };
      assert!(!r.is_empty() && r.end <= s.len(), "{r:?} of {}", s.len());
      let live: u64 = s[r.clone()].iter().map(|x| x.live).sum();
      if r.len() > 1 {
        assert!(live <= o.max_merge_docs as u64, "{r:?} merges {live}");
      }
      let out = (live > 0).then_some(SegSize {
        live,
        total: live,
        graph: live >= o.hnsw_min_docs as u64,
      });
      s.splice(r, out);
    }
    None
  }

  /// Property: from any mix of segments, background merging settles,
  /// leaves no graphless segment large enough for a graph, and gets the
  /// segment count under its bound whenever merges under the cap can.
  #[test]
  fn merge_policy_always_settles_with_graphs() {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = |n: u64| {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      x % n
    };
    for case in 0..3000 {
      let unit = [100u64, 1000][rnd(2) as usize];
      let cap = match rnd(4) {
        0 => unit,
        1 => unit / 2,
        2 => 3 * unit,
        _ => 10 * unit,
      };
      let o = Options {
        memtable_max_docs: unit as usize,
        max_merge_docs: cap as usize,
        hnsw_min_docs: [1, 10, 50, 500][rnd(4) as usize],
        merge_factor: 2 + rnd(3) as usize,
        ..Options::default()
      };
      let s: Vec<SegSize> = (0..rnd(60))
        .map(|_| {
          let total = 1 + rnd(2 * unit);
          let live = if rnd(4) == 0 { rnd(total + 1) } else { total };
          SegSize {
            live,
            total,
            graph: rnd(3) == 0 && live >= o.hnsw_min_docs as u64,
          }
        })
        .collect();
      for quiet in [true, false] {
        let end = settle(s.clone(), &o, quiet)
          .unwrap_or_else(|| panic!("case {case}: no end for {s:?} {o:?}"));
        if quiet {
          let stuck: Vec<_> = end
            .iter()
            .filter(|x| !x.graph && x.live >= o.hnsw_min_docs as u64)
            .collect();
          assert!(stuck.is_empty(), "case {case}: {end:?} {o:?}");
        }
        let can_shrink = end.windows(2).any(|w| w[0].live + w[1].live <= cap);
        assert!(
          end.len() <= max_segments(&o) || !can_shrink,
          "case {case}: {} segments: {end:?} {o:?}",
          end.len()
        );
      }
    }
  }

  #[test]
  fn fully_deleted_segments_go_first() {
    let o = opts();
    let s = [(100, 100), (0, 50), (0, 80), (10, 90), (0, 5)];
    assert_eq!(pick(&s, &o), Some(1..3));
    let s = [(100, 100), (100, 100), (0, 5)];
    assert_eq!(pick(&s, &o), Some(2..3));
  }
}
