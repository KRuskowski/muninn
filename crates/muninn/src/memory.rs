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

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use muninn_core::{Error, Region, Result};
use muninn_store::{MemoryLock, human_bytes, locked_bytes};

use crate::options::{Options, PreloadCallback, PreloadProgress};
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
  /// `None` if not measured, or if the OS did not say.
  pub resident: Option<u64>,
  pub locked: u64,
}

/// Bytes of the files `seg` maps.
pub(crate) fn mapped_bytes(seg: &Segment) -> u64 {
  seg.maps.iter().map(|m| m.len() as u64).sum()
}

/// What `segs` map, keep locked and, with `measure`, hold in RAM right
/// now (one `mincore` / `QueryWorkingSetEx` pass over every map; see
/// `muninn_store::resident_bytes` for the cost).
pub(crate) fn residency<'a>(
  segs: impl IntoIterator<Item = &'a Segment>,
  measure: bool,
) -> Residency {
  let mut r = Residency {
    resident: measure.then_some(0),
    ..Residency::default()
  };
  for s in segs {
    let mapped = mapped_bytes(s);
    r.mapped += mapped;
    if let Some(total) = r.resident {
      // Unknown rather than a false "not in RAM" when the OS does not say.
      r.resident = s
        .maps
        .iter()
        .map(muninn_store::resident_bytes)
        .sum::<Result<u64>>()
        .ok()
        .map(|b| total + b);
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

/// Locks of dropped segments, released by the collection's worker rather
/// than by whichever thread (often a search) dropped the last reference
/// to the segment: unlocking costs time in proportion to the size, and
/// on Windows it waits for any lock being taken meanwhile. The locks
/// keep their maps alive, so unmapping is deferred with them.
pub(crate) type ReleaseQueue = Mutex<Vec<Vec<MemoryLock>>>;

/// Of the available memory, this fraction (1/20) must stay free after
/// locking, so the rest of the system is not starved.
const KEEP_FREE_DIVISOR: u64 = 20;

/// Why locking `need` more bytes is refused for lack of memory, or
/// `None` if there is room (or if the OS does not say how much there is).
fn no_room(opts: &Options, need: u64) -> Option<String> {
  let (avail, by) = match opts.available_memory {
    // Like the OS's figure, it shrinks by what is locked.
    Some(b) => (
      b.saturating_sub(locked_bytes()),
      "Options::available_memory",
    ),
    None => {
      let a = muninn_store::available_memory()?;
      (a.bytes, a.limited_by)
    }
  };
  let keep = avail / KEEP_FREE_DIVISOR;
  if need <= avail.saturating_sub(keep) {
    return None;
  }
  Some(format!(
    "only {} of memory is available ({by}), and {} of that should stay \
     free. Locking more would leave the system short of memory, and the \
     out-of-memory killer could end this or another program. Add memory, \
     raise the memory limit of the container or cgroup, or keep less data \
     locked (open without lock_memory)",
    human_bytes(avail),
    human_bytes(keep),
  ))
}

/// Locks every map of `seg` in RAM; the locks go to `queue` when the
/// segment is dropped. On failure nothing of `seg` stays locked.
fn lock_maps(seg: &Segment, queue: &Arc<ReleaseQueue>) -> Result<()> {
  let locks = seg
    .maps
    .iter()
    .map(MemoryLock::new)
    .collect::<Result<Vec<_>>>()?;
  // Only one thread locks a collection's segments (the opener, then its
  // worker), so the slots are still empty; were they not, the extra
  // locks would just be dropped.
  let _ = seg.release_to.set(queue.clone());
  let _ = seg.locks.set(locks);
  Ok(())
}

/// Locks `seg` unless it is locked already, if the memory available has
/// room for it.
pub(crate) fn lock(
  seg: &Segment,
  opts: &Options,
  queue: &Arc<ReleaseQueue>,
) -> Result<()> {
  if seg.locks.get().is_some() {
    return Ok(());
  }
  let need = mapped_bytes(seg);
  if let Some(why) = no_room(opts, need) {
    return Err(Error::ResourceLimit(format!(
      "segment {} needs {} locked, but {why}",
      seg.id,
      human_bytes(need)
    )));
  }
  lock_maps(seg, queue)
}

/// Locks every map of `segs` (the segments of collection `name`). Too
/// little memory, or a limit that is too small, fails with
/// [`Error::ResourceLimit`], naming what the whole collection needs.
pub(crate) fn lock_all(
  name: &str,
  segs: &[&Segment],
  opts: &Options,
  queue: &Arc<ReleaseQueue>,
) -> Result<()> {
  let need: u64 = segs.iter().map(|s| mapped_bytes(s)).sum();
  let prefix = format!(
    "collection {name:?} cannot be kept in RAM (lock_memory): its segment \
     files need {} locked",
    human_bytes(need)
  );
  if let Some(why) = no_room(opts, need) {
    return Err(Error::ResourceLimit(format!("{prefix}, but {why}")));
  }
  let before = locked_bytes();
  for s in segs {
    if let Err(e) = lock_maps(s, queue) {
      return Err(match e {
        Error::ResourceLimit(m) => Error::ResourceLimit(format!(
          "{prefix}, {} together with what this process locked before. {m}",
          human_bytes(before + need),
        )),
        e => e,
      });
    }
  }
  Ok(())
}
