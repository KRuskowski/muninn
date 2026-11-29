//! Keeping segments in RAM: [`crate::Options::preload`] and
//! [`crate::Options::lock_memory`], and the residency figures of
//! [`crate::CollectionStats`].
//!
//! Every segment keeps the whole-file memory map of each of its files
//! (`Segment::maps`). Preloading splits all maps of a collection into
//! pieces of [`CHUNK`] bytes and reads them on up to [`MAX_THREADS`]
//! threads, so a large collection has many reads in flight and one huge
//! file does not run on one thread; the opening thread meanwhile reports
//! progress about once a second. Locking then pins each map with a
//! [`MemoryLock`] (pages are resident already, so it costs page-table
//! work only). The locks live in the segment and are released when it is
//! dropped, which happens when a merge has replaced it and the last
//! search using it is done.
//!
//! Locking implies preloading: `mlock` and `VirtualLock` read every page
//! anyway, but one page at a time on one thread.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use muninn_core::{Error, Region, Result};
use muninn_store::{MemoryLock, human_bytes, locked_bytes};

use crate::options::{PreloadCallback, PreloadProgress};
use crate::segment::Segment;

/// Bytes read by one piece of preloading work.
const CHUNK: usize = 8 << 20;

/// Most threads reading at once. More reads in flight than this rarely
/// helps a single disk, and preloading should not crowd out the rest of
/// the machine.
const MAX_THREADS: usize = 8;

/// How often progress is reported while a preload runs.
const REPORT_EVERY: Duration = Duration::from_secs(1);

/// Mapped, resident and locked bytes of some segments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Residency {
  pub mapped: u64,
  pub resident: u64,
  pub locked: u64,
}

/// What `segs` map, hold in RAM right now and keep locked.
pub(crate) fn residency<'a>(
  segs: impl IntoIterator<Item = &'a Segment>,
) -> Residency {
  let mut r = Residency::default();
  for s in segs {
    let mapped: u64 = s.maps.iter().map(|m| m.len() as u64).sum();
    r.mapped += mapped;
    for m in &s.maps {
      // Only a figure for monitoring: a failure (none is known to
      // happen on a live map) counts as nothing resident.
      r.resident += muninn_store::resident_bytes(m).unwrap_or(0);
    }
    if s.locks.get().is_some() {
      r.locked += mapped;
    }
  }
  r
}

/// Reads every page of `segs` into RAM, in parallel. With `report`
/// (collection name and callback), reports progress from the calling
/// thread: at the start, about every [`REPORT_EVERY`], and at the end.
pub(crate) fn preload(
  segs: &[&Segment],
  report: Option<(&str, &PreloadCallback)>,
) -> Result<()> {
  let mut chunks: Vec<Region> = Vec::new();
  for s in segs {
    for m in &s.maps {
      let mut at = 0;
      while at < m.len() {
        let end = (at + CHUNK).min(m.len());
        chunks.push(m.slice(at..end)?);
        at = end;
      }
    }
  }
  let total: u64 = chunks.iter().map(|c| c.len() as u64).sum();
  if total == 0 {
    return Ok(());
  }
  let start = Instant::now();
  let next = AtomicUsize::new(0);
  let done = AtomicU64::new(0);
  let failed: Mutex<Option<Error>> = Mutex::new(None);
  let say = |finished: bool| {
    if let Some((name, cb)) = report {
      cb.call(&PreloadProgress {
        collection: name.to_string(),
        done_bytes: done.load(Ordering::Relaxed),
        total_bytes: total,
        elapsed: start.elapsed(),
        finished,
      });
    }
  };
  let work = || {
    loop {
      let i = next.fetch_add(1, Ordering::Relaxed);
      let Some(c) = chunks.get(i) else {
        break;
      };
      if let Err(e) = muninn_store::preload(c) {
        let mut f = failed.lock().unwrap_or_else(|e| e.into_inner());
        f.get_or_insert(e);
        // The other threads drain the queue without reading.
        next.store(chunks.len(), Ordering::Relaxed);
        break;
      }
      done.fetch_add(c.len() as u64, Ordering::Relaxed);
    }
  };
  say(false);
  let threads = std::thread::available_parallelism()
    .map_or(1, |n| n.get())
    .clamp(1, MAX_THREADS)
    .min(chunks.len());
  std::thread::scope(|s| {
    let (tx, rx) = channel::<()>();
    let mut spawned = 0;
    for _ in 0..threads {
      let tx = tx.clone();
      let work = &work;
      let t = std::thread::Builder::new()
        .name("muninn-preload".into())
        .spawn_scoped(s, move || {
          work();
          drop(tx);
        });
      if t.is_ok() {
        spawned += 1;
      }
    }
    drop(tx);
    if spawned == 0 {
      work();
      return;
    }
    // Every reader holds a sender; the channel closes when all are done.
    loop {
      match rx.recv_timeout(REPORT_EVERY) {
        Ok(()) => {}
        Err(RecvTimeoutError::Timeout) => say(false),
        Err(RecvTimeoutError::Disconnected) => break,
      }
    }
  });
  if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
    return Err(e);
  }
  say(true);
  Ok(())
}

/// Locks every map of `seg` in RAM, unless already locked. On failure
/// nothing of `seg` stays locked.
pub(crate) fn lock(seg: &Segment) -> Result<()> {
  if seg.locks.get().is_some() {
    return Ok(());
  }
  let locks = seg
    .maps
    .iter()
    .map(MemoryLock::new)
    .collect::<Result<Vec<_>>>()?;
  // Only the thread that opened the segment locks it, so the slot is
  // still empty; were it not, the extra locks would just be dropped.
  let _ = seg.locks.set(locks);
  Ok(())
}

/// Locks every map of `segs` (the segments of collection `name`). A
/// limit that is too small fails with [`Error::ResourceLimit`], naming
/// what the whole collection needs.
pub(crate) fn lock_all(name: &str, segs: &[&Segment]) -> Result<()> {
  let before = locked_bytes();
  let need: u64 = segs
    .iter()
    .flat_map(|s| &s.maps)
    .map(|m| m.len() as u64)
    .sum();
  for s in segs {
    if let Err(e) = lock(s) {
      return Err(match e {
        Error::ResourceLimit(m) => Error::ResourceLimit(format!(
          "collection {name:?} cannot be kept in RAM (lock_memory): its \
           segment files need {} locked, {} together with what this \
           process locked before. {m}",
          human_bytes(need),
          human_bytes(before + need),
        )),
        e => e,
      });
    }
  }
  Ok(())
}
