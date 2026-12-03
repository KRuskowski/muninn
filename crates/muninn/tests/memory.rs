//! `Options::preload` and `Options::lock_memory`, checked against what
//! the OS reports: segments are resident after a cold open, locked
//! segments follow flushes and merges (Linux: `VmLck` in
//! /proc/self/status), and a lock limit that is too small fails the open
//! with a clear error, or leaves a later segment unlocked without
//! stopping the collection.
//!
//! "Cold" on Linux: every file of the database is dropped from the page
//! cache with `posix_fadvise(POSIX_FADV_DONTNEED)` (no root needed)
//! before it is opened. On Windows a new map starts outside the
//! process's working set, which is what residency measures there.
//!
//! The limit tests run this test binary again as a child process (with
//! `MUNINN_MEM_CHILD` set it runs only `mem_child`), which lowers its own
//! `RLIMIT_MEMLOCK` first. Tests that lock take [`serial`], because locked
//! memory is counted per process.

mod common;

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use common::{Rng, TestDir};
use muninn::{
  Database, Document, FieldSpec, Metric, Options, PreloadProgress, Query,
  Schema, VectorField,
};

const DIM: usize = 64;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
  SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a fresh open of an evicted database starts out (almost) not
/// resident; see the module docs.
const COLD_OPENS: bool = cfg!(any(target_os = "linux", windows));

fn schema() -> Schema {
  Schema::vector(VectorField::flat(DIM, Metric::L2))
    .text_fields(["body"])
    .filterable(FieldSpec::integer("n"))
}

/// Documents `from..from + n`; each one's vector depends on its id only.
fn docs(from: u64, n: u64) -> Vec<Document> {
  (from..from + n)
    .map(|i| {
      let mut rng = Rng::new(i);
      let v: Vec<f32> = (0..DIM).map(|_| rng.normal()).collect();
      Document::new(i)
        .vector(v)
        .text("body", format!("word{} common text {i}", i % 100))
        .payload(serde_json::json!({ "n": i }))
    })
    .collect()
}

/// Options for every open here. The lock timeout rides out a lock a
/// child process of another test still holds for a moment: a child
/// forked while a database is open keeps a copy of its lock until it
/// runs its program (see `Options::lock_timeout`).
fn opts() -> Options {
  Options::default()
    .auto_compact(false)
    .lock_timeout(Duration::from_secs(10))
}

/// A database in `dir` with `segments` segments of `per` documents each,
/// closed again.
fn make_db(dir: &Path, segments: u64, per: u64) {
  let db = Database::open(dir, opts()).unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  for s in 0..segments {
    c.upsert(&docs(s * per, per)).unwrap();
    c.flush().unwrap();
  }
}

/// Drops every file under `dir` from the page cache (Linux; a no-op
/// elsewhere). Files must not be mapped (pages mapped by a process stay).
fn evict_dir(dir: &Path) {
  for e in std::fs::read_dir(dir).unwrap() {
    let e = e.unwrap();
    if e.file_type().unwrap().is_dir() {
      evict_dir(&e.path());
    } else {
      evict(&e.path());
    }
  }
}

#[cfg(target_os = "linux")]
fn evict(path: &Path) {
  use std::os::fd::AsRawFd;
  let f = std::fs::File::open(path).unwrap();
  // SAFETY: a valid open descriptor; the advice only drops clean cached
  // pages and never changes the file.
  let rc = unsafe {
    libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
  };
  assert_eq!(rc, 0);
}

#[cfg(not(target_os = "linux"))]
fn evict(_path: &Path) {}

/// Locked memory of this process according to the OS, in bytes.
#[cfg(target_os = "linux")]
fn os_locked() -> Option<u64> {
  let s = std::fs::read_to_string("/proc/self/status").unwrap();
  let kib: u64 = s
    .lines()
    .find_map(|l| l.strip_prefix("VmLck:"))
    .and_then(|v| v.split_whitespace().next()?.parse().ok())
    .unwrap();
  Some(kib * 1024)
}

#[cfg(not(target_os = "linux"))]
fn os_locked() -> Option<u64> {
  None
}

fn search_works(db: &Database) {
  let c = db.collection("c").unwrap();
  let q = docs(3, 1)[0].vector.clone().unwrap();
  let hits = c.search(&Query::vector(q).k(1)).unwrap();
  assert_eq!(hits[0].id, 3u64.into());
  assert!(!c.search(&Query::text("word7").k(5)).unwrap().is_empty());
}

#[test]
fn preload_makes_every_segment_resident_on_open() {
  let dir = TestDir::new("mem-preload");
  let path = dir.path().join("db");
  make_db(&path, 3, 8000);

  evict_dir(&path);
  let db = Database::open(&path, opts()).unwrap();
  let c = db.collection("c").unwrap();
  let s = c.stats().unwrap();
  assert_eq!(s.segments.len(), 3);
  assert_eq!(s.mapped_bytes, c.metrics().unwrap().segment_bytes);
  assert!(s.mapped_bytes > 5 << 20, "{}", s.mapped_bytes);
  if COLD_OPENS {
    // Opening reads headers and small tables only.
    assert!(
      s.resident_bytes.unwrap() < s.mapped_bytes / 2,
      "without preload {:?} of {} resident",
      s.resident_bytes,
      s.mapped_bytes
    );
  }
  assert_eq!(s.locked_bytes, 0);
  drop((c, db));

  evict_dir(&path);
  let seen: Arc<Mutex<Vec<PreloadProgress>>> = Arc::default();
  let log = seen.clone();
  let o = opts()
    .preload(true)
    .preload_progress(move |p| log.lock().unwrap().push(p.clone()));
  let db = Database::open(&path, o).unwrap();
  let s = db.collection("c").unwrap().stats().unwrap();
  assert_eq!(s.resident_bytes, Some(s.mapped_bytes));
  assert_eq!(s.locked_bytes, 0);
  let seen = seen.lock().unwrap();
  let (first, last) = (&seen[0], &seen[seen.len() - 1]);
  assert_eq!((first.done_bytes, first.finished), (0, false));
  assert!(last.finished);
  assert_eq!(last.collection, "c");
  assert_eq!(last.done_bytes, s.mapped_bytes);
  assert_eq!(last.total_bytes, s.mapped_bytes);
  assert_eq!(seen.iter().filter(|p| p.finished).count(), 1);
  search_works(&db);
}

#[test]
fn read_only_opens_preload_and_lock_too() {
  let _g = serial();
  let dir = TestDir::new("mem-ro");
  let path = dir.path().join("db");
  make_db(&path, 2, 4000);
  evict_dir(&path);
  let lb0 = muninn::store::locked_bytes();
  let os0 = os_locked();
  // lock_memory alone: locking implies reading everything in.
  let db = Database::open_read_only(&path, opts().lock_memory(true)).unwrap();
  let s = db.collection("c").unwrap().stats().unwrap();
  assert!(s.mapped_bytes > 0);
  assert_eq!(s.resident_bytes, Some(s.mapped_bytes));
  assert_eq!(s.locked_bytes, s.mapped_bytes);
  let held = muninn::store::locked_bytes() - lb0;
  assert!(held >= s.mapped_bytes, "{held}");
  if let (Some(a), Some(b)) = (os0, os_locked()) {
    assert_eq!(b - a, held);
  }
  search_works(&db);
  drop(db);
  assert_eq!(muninn::store::locked_bytes(), lb0);
  assert_eq!(os_locked(), os0);
}

/// Every segment a flush or merge writes is locked before it is
/// published; segments a merge replaced are unlocked once released.
#[test]
fn locked_segments_follow_flushes_and_merges() {
  let _g = serial();
  let dir = TestDir::new("mem-merge");
  let lb0 = muninn::store::locked_bytes();
  let os0 = os_locked();
  let page = muninn::store::page_size() as u64;
  // Five files per segment: vectors, text, documents, ids, payload index.
  let slack = |segments: usize| segments as u64 * 5 * page;
  let check = |db: &Database, segments: usize| {
    let s = db.collection("c").unwrap().stats().unwrap();
    assert_eq!(s.segments.len(), segments);
    assert_eq!(s.locked_bytes, s.mapped_bytes);
    assert_eq!(s.resident_bytes, Some(s.mapped_bytes));
    let held = muninn::store::locked_bytes() - lb0;
    assert!(
      held >= s.mapped_bytes && held <= s.mapped_bytes + slack(segments),
      "{held} locked for {} mapped",
      s.mapped_bytes
    );
    if let (Some(a), Some(b)) = (os0, os_locked()) {
      assert_eq!(b - a, held, "the OS and muninn disagree");
    }
    held
  };
  let db = Database::open(dir.path(), opts().lock_memory(true)).unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  for round in 0..3u64 {
    c.upsert(&docs(round * 3000, 3000)).unwrap();
    c.flush().unwrap();
    check(&db, round as usize + 1);
  }
  let before = check(&db, 3);
  // Delete some documents, so the merged segment is smaller than its
  // inputs, then merge everything into one.
  let gone: Vec<muninn::Id> = (5000..7000u64).map(Into::into).collect();
  c.delete(&gone).unwrap();
  c.compact().unwrap();
  let after = check(&db, 1);
  assert!(
    after < before,
    "{after} locked after the merge, {before} before"
  );
  search_works(&db);
  drop((c, db));
  assert_eq!(muninn::store::locked_bytes(), lb0);
  assert_eq!(os_locked(), os0);
}

#[test]
fn stats_report_mapped_resident_and_locked_bytes() {
  let dir = TestDir::new("mem-stats");
  let db = Database::open(dir.path(), opts()).unwrap();
  let c = db.create_collection("c", schema()).unwrap();
  c.upsert(&docs(0, 500)).unwrap();
  // Documents in the memtable are not mapped.
  let s = c.stats().unwrap();
  assert_eq!(
    (s.mapped_bytes, s.resident_bytes, s.locked_bytes),
    (0, Some(0), 0)
  );
  c.flush().unwrap();
  let s = c.stats().unwrap();
  let on_disk: u64 = std::fs::read_dir(dir.path().join("collections/c"))
    .unwrap()
    .map(|e| e.unwrap())
    .filter(|e| {
      let n = e.file_name().into_string().unwrap();
      n.starts_with("seg-") && !n.ends_with(".tomb")
    })
    .map(|e| e.metadata().unwrap().len())
    .sum();
  assert!(on_disk > 0);
  assert_eq!(s.mapped_bytes, on_disk);
  assert!(s.resident_bytes.unwrap() <= s.mapped_bytes);
  assert_eq!(s.locked_bytes, 0);
  // The cheap variant leaves residency out and has everything else.
  let q = c.stats_without_residency().unwrap();
  assert_eq!(q.resident_bytes, None);
  let mut q2 = q.clone();
  q2.resident_bytes = s.resident_bytes;
  assert_eq!(q2, s);
}

/// Locking needs room in memory, not only permission: with less memory
/// available than the collection's files, opening fails (instead of the
/// OS killing processes to free memory), and segments written later that
/// do not fit stay unlocked.
#[test]
fn lock_memory_refuses_more_than_the_available_memory() {
  let _g = serial();
  let dir = TestDir::new("mem-room");
  let path = dir.path().join("db");
  make_db(&path, 2, 4000);
  let mapped = {
    let db = Database::open(&path, opts()).unwrap();
    db.collection("c").unwrap().stats().unwrap().mapped_bytes
  };
  let lb0 = muninn::store::locked_bytes();
  let os0 = os_locked();
  let mut o = opts().lock_memory(true);
  o.available_memory = Some(mapped);
  let e = Database::open(&path, o).unwrap_err();
  let muninn::Error::ResourceLimit(m) = &e else {
    panic!("not a ResourceLimit error: {e:?}");
  };
  for want in [
    "collection \"c\" cannot be kept in RAM (lock_memory)",
    "available (Options::available_memory)",
    "out-of-memory killer",
  ] {
    assert!(m.contains(want), "{want:?} missing from {m:?}");
  }
  assert_eq!(muninn::store::locked_bytes(), lb0);
  assert_eq!(os_locked(), os0);
  // Room for what is there, not for a second segment of the same size.
  let mut o = opts().lock_memory(true);
  o.available_memory = Some(mapped * 3 / 2);
  let db = Database::open(&path, o).unwrap();
  let c = db.collection("c").unwrap();
  let s = c.stats().unwrap();
  assert_eq!(s.locked_bytes, s.mapped_bytes);
  c.upsert(&docs(10_000, 8000)).unwrap();
  c.flush().unwrap();
  let s2 = c.stats().unwrap();
  assert_eq!(s2.segments.len(), 3);
  assert_eq!(s2.locked_bytes, s.locked_bytes, "{s2:?}");
  search_works(&db);
}

/// `Options`, `Database` and `Collection` stay unwind safe (and `Send`,
/// `Sync`), as in 1.1: losing an auto trait breaks code that relies on
/// it.
#[test]
fn public_handles_stay_unwind_safe() {
  fn check<T>()
  where
    T: std::panic::UnwindSafe + std::panic::RefUnwindSafe + Send + Sync,
  {
  }
  check::<Options>();
  check::<muninn::PreloadCallback>();
  check::<Database>();
  check::<muninn::Collection>();
  check::<muninn::CollectionStats>();
}

// ---------------------------------------------------------------------
// Lock limits, in a child process with a lowered RLIMIT_MEMLOCK
// ---------------------------------------------------------------------

/// Sets this process's soft `RLIMIT_MEMLOCK` to `bytes`.
#[cfg(target_os = "linux")]
fn set_memlock_limit(bytes: u64) {
  let mut r = libc::rlimit {
    rlim_cur: 0,
    rlim_max: 0,
  };
  // SAFETY: getrlimit and setrlimit read and write one valid rlimit.
  unsafe {
    assert_eq!(libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r), 0);
    r.rlim_cur = bytes.min(r.rlim_max);
    assert_eq!(libc::setrlimit(libc::RLIMIT_MEMLOCK, &r), 0);
  }
}

/// The child process's part; does nothing in a normal test run.
#[cfg(target_os = "linux")]
#[test]
fn mem_child() {
  let Ok(role) = std::env::var("MUNINN_MEM_CHILD") else {
    return;
  };
  let path = std::path::PathBuf::from(std::env::var("MUNINN_MEM_DB").unwrap());
  let limit: u64 = std::env::var("MUNINN_MEM_LIMIT").unwrap().parse().unwrap();
  if role != "merge" {
    set_memlock_limit(limit);
  }
  match role.as_str() {
    // Opening with lock_memory must fail, saying why and what to do.
    "lock" => {
      let e = Database::open(&path, opts().lock_memory(true)).unwrap_err();
      println!("error: {e}");
      let muninn::Error::ResourceLimit(m) = &e else {
        panic!("not a ResourceLimit error: {e:?}");
      };
      for want in [
        "collection \"c\" cannot be kept in RAM (lock_memory)",
        "RLIMIT_MEMLOCK",
        "ulimit -l",
        "LimitMEMLOCK=infinity",
        "--ulimit memlock=-1:-1",
        "CAP_IPC_LOCK",
      ] {
        assert!(m.contains(want), "{want:?} missing from {m:?}");
      }
      // The size the collection needs is named.
      let mapped = {
        let db = Database::open(&path, opts()).unwrap();
        db.collection("c").unwrap().stats().unwrap().mapped_bytes
      };
      let need = muninn::store::human_bytes(mapped);
      assert!(m.contains(&format!("need {need} locked")), "{m:?}");
      assert!(m.contains("is 64.0 KiB (65536 bytes)"), "{m:?}");
      // Nothing stays locked, by muninn's count and the kernel's, and the
      // database opens without the option.
      assert_eq!(muninn::store::locked_bytes(), 0);
      assert_eq!(os_locked(), Some(0));
      let db = Database::open(&path, opts().preload(true)).unwrap();
      search_works(&db);
    }
    // Segments written after the open that do not fit under the limit
    // stay unlocked; the collection keeps working.
    "grow" => {
      let db = Database::open(&path, opts().lock_memory(true)).unwrap();
      let c = db.create_collection("c", schema()).unwrap();
      c.upsert(&docs(0, 100)).unwrap();
      c.flush().unwrap();
      let small = c.stats().unwrap();
      assert!(small.mapped_bytes < limit / 2, "{}", small.mapped_bytes);
      assert_eq!(small.locked_bytes, small.mapped_bytes);
      c.upsert(&docs(100, 8000)).unwrap();
      c.flush().unwrap();
      let s = c.stats().unwrap();
      assert_eq!(s.segments.len(), 2);
      assert!(s.mapped_bytes > limit, "{}", s.mapped_bytes);
      assert_eq!(s.locked_bytes, small.locked_bytes);
      search_works(&db);
      c.upsert(&docs(9000, 10)).unwrap();
      assert_eq!(c.stats().unwrap().live_docs, 8110);
    }
    // A merge needs its output locked while its inputs still are: with
    // a limit of 1.5 times the data the output cannot be locked at
    // first, and is locked once the merge has released the inputs.
    "merge" => {
      let db = Database::open(&path, opts().lock_memory(true)).unwrap();
      let c = db.create_collection("c", schema()).unwrap();
      for i in 0..3 {
        c.upsert(&docs(i * 3000, 3000)).unwrap();
        c.flush().unwrap();
      }
      let s = c.stats().unwrap();
      assert_eq!(s.locked_bytes, s.mapped_bytes);
      let held = os_locked().unwrap();
      set_memlock_limit(held * 3 / 2);
      c.compact().unwrap();
      let start = std::time::Instant::now();
      let s = loop {
        let s = c.stats().unwrap();
        if s.locked_bytes == s.mapped_bytes
          || start.elapsed() > std::time::Duration::from_secs(20)
        {
          break s;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
      };
      assert_eq!(s.segments.len(), 1);
      assert_eq!(s.locked_bytes, s.mapped_bytes, "the merged segment");
      assert!(os_locked().unwrap() <= held * 3 / 2);
      search_works(&db);
    }
    other => panic!("unknown role {other}"),
  }
}

/// Runs `mem_child` in a new process as `role`, with `RLIMIT_MEMLOCK` at
/// `limit` bytes. Returns false (after saying so) when the test cannot
/// work: as root, CAP_IPC_LOCK ignores the limit.
#[cfg(target_os = "linux")]
fn run_child(role: &str, db: &Path, limit: u64) -> bool {
  // SAFETY: geteuid has no preconditions.
  if unsafe { libc::geteuid() } == 0 {
    eprintln!("skipped: running as root, which may lock without limit");
    return false;
  }
  let out = std::process::Command::new(std::env::current_exe().unwrap())
    .args(["--exact", "mem_child", "--nocapture", "--test-threads=1"])
    .env("MUNINN_MEM_CHILD", role)
    .env("MUNINN_MEM_DB", db)
    .env("MUNINN_MEM_LIMIT", limit.to_string())
    .output()
    .unwrap();
  let text = String::from_utf8_lossy(&out.stdout).into_owned()
    + &String::from_utf8_lossy(&out.stderr);
  println!("{text}");
  assert!(out.status.success(), "child {role} failed:\n{text}");
  assert!(
    text.contains("1 passed"),
    "child {role} ran nothing:\n{text}"
  );
  true
}

#[cfg(target_os = "linux")]
#[test]
fn lock_memory_fails_clearly_when_the_limit_is_too_small() {
  let dir = TestDir::new("mem-limit");
  let path = dir.path().join("db");
  make_db(&path, 2, 4000);
  run_child("lock", &path, 64 << 10);
}

#[cfg(target_os = "linux")]
#[test]
fn segments_beyond_the_limit_stay_unlocked_and_serve() {
  let dir = TestDir::new("mem-grow");
  run_child("grow", &dir.path().join("db"), 512 << 10);
}

#[cfg(target_os = "linux")]
#[test]
fn a_merged_segment_is_locked_once_its_inputs_are_released() {
  let dir = TestDir::new("mem-merge-limit");
  run_child("merge", &dir.path().join("db"), u64::MAX);
}
