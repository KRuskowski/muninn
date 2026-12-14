//! Reading a collection beside a writer in another process
//! ([`Options::beside_writer`]).
//!
//! Such a reader takes no lock and writes nothing, so it cannot keep the
//! writer from changing files while it reads them. It relies on how the
//! writer changes them instead (see `docs/ARCHITECTURE.md`): manifests
//! are new files per generation, segment and tombstone files are never
//! changed once a manifest names them, the log only grows at its end
//! (until a restart cuts a torn tail) and files are deleted only once a
//! newer manifest no longer needs them. So a reader loads optimistically
//! and checks afterwards:
//!
//! 1. read the newest manifest generation `G`, open the segments and
//!    tombstones it names (a segment already open is kept: its files
//!    never change);
//! 2. replay the log from `G`'s checkpoint with a [`Tail`], which reads
//!    the files with plain reads, never maps or repairs them, and stops
//!    in front of a record still being written;
//! 3. check that the log had no gap, no file vanished, the directory is
//!    still the one opened, and `MANIFEST-<G+1>` does not exist yet.
//!
//! A file that vanished meanwhile, a gap or a newer generation means the
//! writer moved on: the load starts over (after a short pause, bounded;
//! see [`MAX_ATTEMPTS`]). Every load that passes is a consistent state:
//! the segments of `G` hold every record up to its checkpoint, and the
//! log after it is a gap-free prefix of what the writer wrote. A newer
//! generation alone does not make it inconsistent (the files of `G` were
//! all read), only stale, so after [`FRESH_ATTEMPTS`] such a load is
//! accepted rather than retried forever while the writer keeps flushing.
//!
//! [`Core::refresh`] first checks, with a few `stat` calls, whether the
//! directory is still the same and whether a newer generation exists. If
//! not, it only reads what the log gained since (incremental). If so, it
//! loads again, keeping the segments it has open, and swaps the new
//! state in at once: a search holds its own `Arc<Version>`, so it sees
//! either the state before the refresh or the one after.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use muninn_core::{BitSet, Error, Result};
use muninn_store::fs::DirIdentity;
use muninn_store::{
  Lsn, Manifest, ManifestStore, Tail, manifest_file_name, read_tombstones,
};

use super::{
  Core, DROPPED_MARKER, State, WAL_DAMAGED, WAL_DIR, apply_record, freeze,
  is_full, poisoned_err,
};
use crate::memtable::{Memtable, write};
use crate::options::{Failpoint, Options};
use crate::schema::Schema;
use crate::segment::Segment;
use crate::version::{Source, Version, View};

/// Loads tried before giving up with [`Error::Unavailable`]. With the
/// pauses between them (growing to [`MAX_PAUSE`]), about two seconds.
const MAX_ATTEMPTS: u32 = 100;

/// After this many loads that found a newer generation committed while
/// they read, a load is accepted all the same (it is consistent, only
/// not the newest); see the module docs.
const FRESH_ATTEMPTS: u32 = 10;

/// Longest pause between two loads.
const MAX_PAUSE: Duration = Duration::from_millis(20);

#[cfg(test)]
thread_local! {
  /// Loads retried, and full reloads by refreshes, on this thread.
  static COUNTS: std::cell::Cell<(u64, u64)> =
    const { std::cell::Cell::new((0, 0)) };
}

/// Counts a retried load (`retry`) or a full reload, for the tests.
fn count(retry: bool) {
  #[cfg(test)]
  COUNTS.with(|c| {
    let (r, f) = c.get();
    c.set(if retry { (r + 1, f) } else { (r, f + 1) });
  });
  #[cfg(not(test))]
  let _ = retry;
}

/// What a collection read beside a writer keeps between refreshes.
pub(crate) struct Follower {
  /// The collection directory, held open (see [`DirIdentity`]).
  ident: DirIdentity,
  /// [`ManifestStore::max_generation`] of the state loaded: the writer's
  /// next commit is the generation after it.
  max_generation: u64,
  /// Where the log was read up to.
  tail: Tail,
  /// The last incremental read failed part-way: load again in full.
  reload: bool,
}

/// What [`Core::refresh`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refreshed {
  /// Nothing new.
  Unchanged,
  /// The collection now shows newer writes.
  Changed,
  /// The collection was dropped (and perhaps created again: then it is
  /// another collection, to be opened anew).
  Gone,
}

type Tombs = HashMap<u64, (u64, Option<Arc<BitSet>>)>;

/// A state loaded from disk, not yet visible to searches.
struct Loaded {
  ident: DirIdentity,
  store: ManifestStore,
  manifest: Manifest,
  schema: Schema,
  st: State,
  current: RwLock<Arc<Version>>,
  tombs: Tombs,
  tail: Tail,
  /// Segments this load opened (rather than took from `reuse`).
  opened: Vec<Arc<Segment>>,
}

enum Outcome {
  Loaded(Box<Loaded>),
  Gone,
}

/// Why one load did not produce a state.
enum Attempt {
  /// The writer changed something meanwhile; try again.
  Retry(String),
  /// The collection directory is gone or is another one.
  Gone,
  Fail(Error),
}

/// Whether an I/O error means the file is gone. On Windows a file that
/// was deleted while another process had it open stays visible until
/// that handle closes, and opening it fails with "access denied".
fn gone(e: &std::io::Error) -> bool {
  e.kind() == std::io::ErrorKind::NotFound
    || (cfg!(windows) && e.kind() == std::io::ErrorKind::PermissionDenied)
}

impl From<Error> for Attempt {
  fn from(e: Error) -> Self {
    match &e {
      Error::Io(io) if gone(io) => Attempt::Retry(e.to_string()),
      _ => Attempt::Fail(e),
    }
  }
}

/// Whether the collection at `dir` was dropped: renamed aside, deleted,
/// or marked because it could not be renamed (Windows).
fn dropped_at(dir: &Path) -> bool {
  !dir.is_dir() || dir.join(DROPPED_MARKER).exists()
}

/// Applies one log record, as recovery does.
fn replay(
  schema: &Schema,
  opts: &Options,
  current: &RwLock<Arc<Version>>,
  st: &mut State,
  lsn: Lsn,
  rec: &[u8],
) -> Result<()> {
  apply_record(schema, current, st, rec)?;
  st.applied_lsn = lsn;
  if is_full(opts, st) {
    freeze(schema, current, st)?;
  }
  Ok(())
}

/// What a load starts from: for a refresh, the collection as it is.
struct Known<'a> {
  ident: &'a DirIdentity,
  schema: &'a Schema,
  /// Open segments by id, to keep rather than open again.
  segments: HashMap<u64, Arc<Segment>>,
}

/// Loads a consistent state of the collection at `dir`, retrying while
/// the writer changes files under it (see the module docs).
fn load(
  dir: &Path,
  name: &str,
  opts: &Options,
  known: Option<&Known<'_>>,
  next_mem_id: u64,
) -> Result<Outcome> {
  let mut last = String::new();
  for attempt in 0..MAX_ATTEMPTS {
    if attempt > 0 {
      let pause = Duration::from_micros(250 << attempt.min(7));
      std::thread::sleep(pause.min(MAX_PAUSE));
    }
    let fresh = if opts.failpoint == Some(Failpoint::SlowFollowStale) {
      1
    } else {
      FRESH_ATTEMPTS
    };
    let stale_ok = attempt + 1 >= fresh;
    match load_once(dir, opts, known, next_mem_id, stale_ok) {
      Ok(l) => return Ok(Outcome::Loaded(Box::new(l))),
      Err(Attempt::Gone) => return Ok(Outcome::Gone),
      Err(Attempt::Fail(e)) => return Err(e),
      Err(Attempt::Retry(why)) => {
        count(true);
        last = why;
      }
    }
  }
  Err(Error::Unavailable(format!(
    "collection {name:?}: could not read a consistent state beside its \
     writer in {MAX_ATTEMPTS} attempts; the last problem: {last}"
  )))
}

/// One try of [`load`].
fn load_once(
  dir: &Path,
  opts: &Options,
  known: Option<&Known<'_>>,
  next_mem_id: u64,
  stale_ok: bool,
) -> std::result::Result<Loaded, Attempt> {
  if dropped_at(dir) {
    return Err(Attempt::Gone);
  }
  let ident = DirIdentity::open(dir)?;
  if let Some(k) = known
    && !k.ident.is_at(dir)?
  {
    return Err(Attempt::Gone);
  }
  match std::fs::read_to_string(dir.join(WAL_DAMAGED)) {
    Ok(msg) => {
      return Err(Attempt::Fail(Error::corrupt(format!(
        "{}: {msg}",
        dir.display()
      ))));
    }
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
    Err(e) => return Err(Error::from(e).into()),
  }
  let (store, m) = ManifestStore::open(dir)?;
  let m = m.ok_or_else(|| {
    Attempt::Fail(Error::corrupt(format!("{} has no manifest", dir.display())))
  })?;
  let schema = Schema::from_stored(&m.schema)?;
  if let Some(k) = known
    && k.schema.to_json() != schema.to_json()
  {
    return Err(Attempt::Gone);
  }
  for r in store.retained() {
    for e in &r.segments {
      crate::segment::check_roles(e, &schema)?;
    }
  }
  let mut views = Vec::with_capacity(m.segments.len() + 1);
  let mut tombs = Tombs::new();
  let mut opened = Vec::new();
  for e in &m.segments {
    let seg = match known.and_then(|k| k.segments.get(&e.id)) {
      Some(s) => s.clone(),
      None => {
        let s = Arc::new(Segment::open(dir, e, &schema)?);
        opened.push(s.clone());
        s
      }
    };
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
          return Err(Attempt::Fail(Error::corrupt(format!(
            "tombstones {name} do not belong to segment {}",
            e.id
          ))));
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
  let cp = m.wal_checkpoint_lsn;
  views.push(View::mem(Arc::new(Memtable::new(
    next_mem_id,
    &schema,
    cp + 1,
  )?)));
  let version = Arc::new(Version { views, nseg });
  let current = RwLock::new(version.clone());
  let mut st = State::new(version, cp, next_mem_id + 1);
  if matches!(
    opts.failpoint,
    Some(Failpoint::SlowFollow | Failpoint::SlowFollowStale)
  ) {
    std::thread::sleep(Duration::from_millis(20));
  }
  let (tail, read) = Tail::open(&dir.join(WAL_DIR), cp + 1, |lsn, rec| {
    replay(&schema, opts, &current, &mut st, lsn, rec)
  })?;
  if let Some(why) = read.lost {
    return Err(Attempt::Retry(why));
  }
  let start = tail.scan_start_lsn();
  if start > cp + 1 && tail.last_lsn() >= start {
    return Err(Attempt::Retry(format!(
      "the log lacks records {} to {} after the checkpoint",
      cp + 1,
      start - 1
    )));
  }
  let next = manifest_file_name(store.max_generation() + 1);
  if !stale_ok && dir.join(&next).exists() {
    return Err(Attempt::Retry(format!("{next} was committed meanwhile")));
  }
  if !ident.is_at(dir)? {
    return Err(Attempt::Retry(format!(
      "{} was replaced meanwhile",
      dir.display()
    )));
  }
  st.applied_lsn = st.applied_lsn.max(tail.last_lsn());
  Ok(Loaded {
    ident,
    store,
    manifest: m,
    schema,
    st,
    current,
    tombs,
    tail,
    opened,
  })
}

impl Core {
  /// Opens the collection at `dir` beside a writer (see the module
  /// docs). `None` if it was dropped meanwhile.
  pub(crate) fn open_beside(
    dir: &Path,
    name: &str,
    opts: &Options,
  ) -> Result<Option<Core>> {
    let l = match load(dir, name, opts, None, 1)? {
      Outcome::Gone => return Ok(None),
      Outcome::Loaded(l) => *l,
    };
    let follower = Follower {
      ident: l.ident,
      max_generation: l.store.max_generation(),
      tail: l.tail,
      reload: false,
    };
    let mut core = Core::assemble(
      dir, name, l.schema, opts, None, l.st, l.current, l.store, l.manifest,
      l.tombs,
    )?;
    core.follow = Some(Mutex::new(follower));
    core.load_into_memory()?;
    Ok(Some(core))
  }

  /// Picks up what the writer wrote since the last open or refresh (see
  /// the module docs). Always [`Refreshed::Unchanged`] for a collection
  /// not opened beside a writer.
  pub(crate) fn refresh(&self) -> Result<Refreshed> {
    let Some(f) = &self.follow else {
      return Ok(Refreshed::Unchanged);
    };
    let mut f = f.lock().map_err(|_| poisoned_err("a refresh panicked"))?;
    if self.dropped.load(Ordering::Acquire) {
      return Ok(Refreshed::Gone);
    }
    if !f.ident.is_at(&self.dir)? || self.dir.join(DROPPED_MARKER).exists() {
      return Ok(Refreshed::Gone);
    }
    let newer = self
      .dir
      .join(manifest_file_name(f.max_generation + 1))
      .exists();
    if !newer && !f.reload {
      let mut st = self.lock()?;
      let res = f.tail.read_more(|lsn, rec| {
        replay(&self.schema, &self.opts, &self.current, &mut st, lsn, rec)
      });
      drop(st);
      match res {
        Ok(r) if r.lost.is_none() => {
          return Ok(if r.records > 0 {
            Refreshed::Changed
          } else {
            Refreshed::Unchanged
          });
        }
        // The log went on elsewhere: load again.
        Ok(_) => {}
        Err(e) => {
          // A record that could not be applied may have left part of
          // itself in the memtable (unpublished): start over next time.
          f.reload = true;
          return Err(e);
        }
      }
    }
    self.reload(&mut f)
  }

  /// Loads the collection again and swaps the new state in.
  fn reload(&self, f: &mut Follower) -> Result<Refreshed> {
    count(false);
    let (segments, next_mem_id) = {
      let st = self.lock()?;
      let v = &st.version;
      let segs = v.views[..v.nseg]
        .iter()
        .filter_map(View::segment)
        .map(|s| (s.id, s.clone()))
        .collect();
      (segs, st.next_mem_id)
    };
    let known = Known {
      ident: &f.ident,
      schema: &self.schema,
      segments,
    };
    let l =
      match load(&self.dir, &self.name, &self.opts, Some(&known), next_mem_id)?
      {
        Outcome::Gone => return Ok(Refreshed::Gone),
        Outcome::Loaded(l) => *l,
      };
    drop(known);
    for seg in &l.opened {
      self.keep_in_memory(seg);
    }
    {
      let mut disk = self.disk.lock().map_err(|_| poisoned_err("disk lock"))?;
      let mut st = self.lock()?;
      let version = l.st.version.clone();
      *st = l.st;
      *write(&self.current) = version;
      f.max_generation = l.store.max_generation();
      disk.store = l.store;
      disk.manifest = l.manifest;
      disk.tombs = l.tombs;
    }
    f.tail = l.tail;
    f.reload = false;
    // Memory locks of segments that no snapshot holds any more; there is
    // no worker to release them.
    drop(std::mem::take(
      &mut *self.released.lock().unwrap_or_else(|e| e.into_inner()),
    ));
    Ok(Refreshed::Changed)
  }
}

#[cfg(test)]
mod tests {
  use std::path::PathBuf;
  use std::time::Instant;

  use super::*;
  use crate::{Database, Document, Id, Metric, VectorField};

  /// Retried loads and full reloads on this thread since the last call.
  fn counts() -> (u64, u64) {
    COUNTS.with(|c| c.replace((0, 0)))
  }

  struct Tmp(PathBuf);

  impl Tmp {
    fn new(name: &str) -> Tmp {
      static N: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);
      let p = std::env::temp_dir().join(format!(
        "muninn-follow-{name}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
      ));
      let _ = std::fs::remove_dir_all(&p);
      Tmp(p)
    }
  }

  impl Drop for Tmp {
    fn drop(&mut self) {
      let _ = std::fs::remove_dir_all(&self.0);
    }
  }

  fn schema() -> Schema {
    Schema::vector(VectorField::flat(2, Metric::L2)).text_fields(["t"])
  }

  fn doc(id: u64) -> Document {
    Document::new(id)
      .vector(vec![id as f32, 1.0])
      .text("t", format!("w{id}"))
  }

  fn beside() -> Options {
    Options::default().beside_writer(true)
  }

  fn core(db: &Database, name: &str) -> Arc<Core> {
    db.collection(name).unwrap().h.core.clone()
  }

  fn segment_ptrs(c: &Core) -> Vec<(u64, usize)> {
    let v = c.snapshot();
    v.views[..v.nseg]
      .iter()
      .filter_map(View::segment)
      .map(|s| (s.id, Arc::as_ptr(s) as usize))
      .collect()
  }

  /// Refreshes with nothing new stay incremental (no reload), new log
  /// records are read incrementally, and a flush (new generation) makes
  /// a full reload that keeps the segments already open.
  #[test]
  fn refresh_is_incremental_until_the_writer_commits() {
    let t = Tmp::new("incremental");
    let w = Database::open(&t.0, Options::default()).unwrap();
    let wc = w.create_collection("c", schema()).unwrap();
    wc.upsert(&[doc(1), doc(2)]).unwrap();
    wc.flush().unwrap();
    let r = Database::open_read_only(&t.0, beside()).unwrap();
    let rc = core(&r, "c");
    let segs = segment_ptrs(&rc);
    assert_eq!(segs.len(), 1);
    counts();
    // Nothing new: a few stats, no reload. Measured for the record.
    let n = 2000;
    let t0 = Instant::now();
    for _ in 0..n {
      assert!(!r.refresh().unwrap());
    }
    let idle = t0.elapsed() / n;
    assert_eq!(counts(), (0, 0));
    // New records: read from the log only.
    let t0 = Instant::now();
    let mut incremental = Duration::ZERO;
    for i in 0..200 {
      wc.upsert(&[doc(100 + i)]).unwrap();
      let t1 = Instant::now();
      assert!(r.refresh().unwrap());
      incremental += t1.elapsed();
    }
    let _ = t0;
    assert_eq!(counts(), (0, 0));
    assert_eq!(segment_ptrs(&rc), segs);
    assert_eq!(rc.stats(false).unwrap().live_docs, 202);
    // A flush commits a new generation: reload, keeping segment 1.
    wc.flush().unwrap();
    let t1 = Instant::now();
    assert!(r.refresh().unwrap());
    let full = t1.elapsed();
    assert_eq!(counts().1, 1);
    let now = segment_ptrs(&rc);
    assert_eq!(now.len(), 2);
    assert_eq!(now[0], segs[0], "the open segment was not kept");
    assert_eq!(rc.stats(false).unwrap().live_docs, 202);
    println!(
      "refresh, nothing new: {idle:?}; one new record: {:?}; after a \
       flush (full reload, 1 new segment): {full:?}",
      incremental / 200
    );
  }

  /// A file the newest manifest names that is missing is what a reader
  /// sees when the writer deletes it after committing a newer manifest:
  /// the load retries, and succeeds once the files agree again.
  #[test]
  fn a_load_retries_while_a_file_is_missing() {
    let t = Tmp::new("retry");
    let w = Database::open(&t.0, Options::default()).unwrap();
    let wc = w.create_collection("c", schema()).unwrap();
    wc.upsert(&[doc(1)]).unwrap();
    wc.flush().unwrap();
    wc.upsert(&[doc(2)]).unwrap();
    drop(wc);
    drop(w);
    let cdir = t.0.join("collections").join("c");
    let vectors = std::fs::read_dir(&cdir)
      .unwrap()
      .map(|e| e.unwrap().path())
      .find(|p| p.extension().is_some_and(|x| x == "vec"))
      .unwrap();
    let aside = cdir.join("aside");
    std::fs::rename(&vectors, &aside).unwrap();
    counts();
    let back = std::thread::spawn({
      let (aside, vectors) = (aside.clone(), vectors.clone());
      move || {
        std::thread::sleep(Duration::from_millis(60));
        std::fs::rename(aside, vectors).unwrap();
      }
    });
    let r = Database::open_read_only(&t.0, beside()).unwrap();
    back.join().unwrap();
    let (retries, _) = counts();
    assert!(retries > 0, "the load never had to retry");
    let rc = r.collection("c").unwrap();
    assert_eq!(rc.stats().unwrap().live_docs, 2);
    assert!(rc.get(&Id::from(2u64)).unwrap().is_some());
  }

  /// A file that stays missing is reported as `Unavailable` after the
  /// retries, never as damage, and the collection is tried again (and
  /// opens) once the file is back.
  #[test]
  fn a_load_gives_up_with_unavailable_and_recovers() {
    let t = Tmp::new("give-up");
    let w = Database::open(&t.0, Options::default()).unwrap();
    let wc = w.create_collection("c", schema()).unwrap();
    wc.upsert(&[doc(1)]).unwrap();
    wc.flush().unwrap();
    drop(wc);
    drop(w);
    let cdir = t.0.join("collections").join("c");
    let tomb_or_vec = std::fs::read_dir(&cdir)
      .unwrap()
      .map(|e| e.unwrap().path())
      .find(|p| p.extension().is_some_and(|x| x == "vec"))
      .unwrap();
    let aside = cdir.join("aside");
    std::fs::rename(&tomb_or_vec, &aside).unwrap();
    let r = Database::open_read_only(&t.0, beside()).unwrap();
    assert!(matches!(
      r.collection("c"),
      Err(Error::Unavailable(m)) if m.contains("consistent")
    ));
    std::fs::rename(&aside, &tomb_or_vec).unwrap();
    assert!(r.refresh().unwrap());
    assert_eq!(r.collection("c").unwrap().stats().unwrap().live_docs, 1);
  }

  /// A manifest committed while a load reads the log makes it start
  /// over; a load is still accepted when the writer keeps committing.
  #[test]
  fn a_load_starts_over_when_a_newer_generation_appears() {
    let t = Tmp::new("generation");
    let w = Database::open(&t.0, Options::default()).unwrap();
    let wc = w.create_collection("c", schema()).unwrap();
    wc.upsert(&[doc(1)]).unwrap();
    let cdir = t.0.join("collections").join("c");
    let opts = beside().failpoint(Some(Failpoint::SlowFollow));
    // A writer that commits again and again, a little slower than one
    // slowed load (SlowFollow pauses 20 ms between the manifest and the
    // log): loads keep seeing newer generations and start over, and
    // still end with a consistent state. A writer that truncates its log
    // faster than a load can read it starves the reader instead; see
    // `a_reader_outrun_by_its_writer_fails_unavailable`.
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flusher = std::thread::spawn({
      let (wc, stop) = (wc.clone(), stop.clone());
      move || {
        let mut i = 10;
        while !stop.load(Ordering::Relaxed) {
          wc.upsert(&[doc(i)]).unwrap();
          wc.flush().unwrap();
          std::thread::sleep(Duration::from_millis(30));
          i += 1;
        }
      }
    });
    counts();
    let mut retries = 0;
    for _ in 0..50 {
      let core = Core::open_beside(&cdir, "c", &opts).unwrap().unwrap();
      assert!(core.stats(false).unwrap().live_docs >= 1);
      retries += counts().0;
      if retries > 0 {
        break;
      }
    }
    stop.store(true, Ordering::Relaxed);
    flusher.join().unwrap();
    assert!(retries >= 1, "no load saw the writer commit");
  }

  /// A writer that flushes after every write in a tight loop truncates
  /// the log each slowed load needs before the load reads it. Such a
  /// load must end with a consistent state or with `Unavailable`, never
  /// with a state that leaves out logged writes.
  #[test]
  fn a_reader_outrun_by_its_writer_fails_unavailable() {
    let t = Tmp::new("outrun");
    let w = Database::open(&t.0, Options::default()).unwrap();
    let wc = w.create_collection("c", schema()).unwrap();
    wc.upsert(&[doc(1)]).unwrap();
    let cdir = t.0.join("collections").join("c");
    let opts = beside().failpoint(Some(Failpoint::SlowFollow));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let written = Arc::new(std::sync::atomic::AtomicU64::new(1));
    let flusher = std::thread::spawn({
      let (wc, stop, written) = (wc.clone(), stop.clone(), written.clone());
      move || {
        let mut i = 10;
        while !stop.load(Ordering::Relaxed) {
          wc.upsert(&[doc(i)]).unwrap();
          written.fetch_add(1, Ordering::SeqCst);
          wc.flush().unwrap();
          i += 1;
        }
      }
    });
    for _ in 0..3 {
      let before = written.load(Ordering::SeqCst);
      match Core::open_beside(&cdir, "c", &opts) {
        Ok(core) => {
          let live = core.unwrap().stats(false).unwrap().live_docs;
          assert!(live >= before, "a load left out writes: {live} < {before}");
        }
        Err(Error::Unavailable(_)) => {}
        Err(e) => panic!("unexpected error: {e}"),
      }
    }
    stop.store(true, Ordering::Relaxed);
    flusher.join().unwrap();
  }
}
