//! Readers beside a writer (`Options::beside_writer`): they take no
//! lock, so a writer can open and keep writing the database, and
//! `Database::refresh` picks up what it wrote. In this process first,
//! then with the writer and readers in separate processes, under load,
//! through flushes, merges, compactions, log truncation, collections
//! created and dropped, writer restarts and writer crashes.

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

use common::{TestDir, copy_dir};
use muninn::{
  Collection, Database, Document, Error, Id, Metric, Options, Query, Schema,
  VectorField,
};
use serde_json::json;

const DIM: usize = 4;

fn schema() -> Schema {
  Schema::vector(VectorField::flat(DIM, Metric::L2)).text_fields(["body"])
}

fn doc(id: u64) -> Document {
  let v: Vec<f32> = (0..DIM).map(|i| ((id + i as u64) % 7) as f32).collect();
  Document::new(id)
    .vector(v)
    .text("body", format!("word doc{id}"))
    .payload(json!({"seq": id}))
}

fn beside() -> Options {
  Options::default().beside_writer(true)
}

fn would_block(e: &Error) -> bool {
  matches!(e, Error::Io(io) if io.kind() == std::io::ErrorKind::WouldBlock)
}

/// Ids of every live document, by a scan.
fn ids(c: &Collection) -> BTreeSet<u64> {
  c.scan(None)
    .unwrap()
    .map(|d| match d.unwrap().id {
      Id::U64(i) => i,
      other => panic!("unexpected id {other:?}"),
    })
    .collect()
}

fn writer(dir: &Path) -> Database {
  Database::open(
    dir,
    Options::default()
      .lock_timeout(Duration::from_secs(5))
      .memtable_max_docs(1000),
  )
  .unwrap()
}

#[test]
fn a_reader_beside_the_writer_does_not_keep_it_out() {
  let dir = TestDir::new("beside-open");
  drop(writer(dir.path()));
  let r = Database::open_read_only(dir.path(), beside()).unwrap();
  assert!(r.is_read_only());
  // Without the option the writer could not open now.
  let w = writer(dir.path());
  let c = w.create_collection("c", schema()).unwrap();
  c.upsert(&[doc(1), doc(2)]).unwrap();
  assert!(r.list_collections().unwrap().is_empty());
  assert!(r.refresh().unwrap());
  assert_eq!(r.list_collections().unwrap(), ["c"]);
  let rc = r.collection("c").unwrap();
  assert_eq!(ids(&rc), BTreeSet::from([1, 2]));
  // Nothing new.
  assert!(!r.refresh().unwrap());
  c.delete(&[Id::from(1u64)]).unwrap();
  c.upsert(&[doc(3)]).unwrap();
  assert!(r.refresh().unwrap());
  assert_eq!(ids(&rc), BTreeSet::from([2, 3]));
  // A flush commits new manifests and truncates the log.
  c.flush().unwrap();
  c.upsert(&[doc(4)]).unwrap();
  assert!(r.refresh().unwrap());
  assert_eq!(ids(&rc), BTreeSet::from([2, 3, 4]));
  c.compact().unwrap();
  assert!(r.refresh().unwrap());
  assert_eq!(ids(&rc), BTreeSet::from([2, 3, 4]));
  assert_eq!(rc.stats().unwrap().segments.len(), 1);
  let hits = rc.search(&Query::text("word").k(10)).unwrap();
  assert_eq!(hits.len(), 3);
  // Reads only.
  assert!(matches!(
    rc.upsert(&[doc(9)]),
    Err(Error::InvalidArgument(_))
  ));
  // The writer closes and comes back; the reader stays.
  drop(c);
  drop(w);
  let w = writer(dir.path());
  w.collection("c").unwrap().upsert(&[doc(5)]).unwrap();
  assert!(r.refresh().unwrap());
  assert_eq!(ids(&rc), BTreeSet::from([2, 3, 4, 5]));
}

/// The default is unchanged: a read-only open keeps writers out, and has
/// nothing to refresh.
#[test]
fn without_the_option_a_reader_still_keeps_the_writer_out() {
  let dir = TestDir::new("beside-default");
  drop(writer(dir.path()));
  let r = Database::open_read_only(dir.path(), Options::default()).unwrap();
  let e = Database::open(dir.path(), Options::default()).unwrap_err();
  assert!(would_block(&e), "{e}");
  assert!(!r.refresh().unwrap());
  // And a reader beside the writer coexists with a locked reader too.
  let b = Database::open_read_only(dir.path(), beside()).unwrap();
  assert!(!b.refresh().unwrap());
}

#[test]
fn the_option_is_only_for_read_only_opens() {
  let dir = TestDir::new("beside-writer-refused");
  let e = Database::open(dir.path(), beside()).unwrap_err();
  assert!(matches!(e, Error::InvalidArgument(_)), "{e}");
  // A writer's refresh has nothing to do.
  let w = writer(dir.path());
  assert!(!w.refresh().unwrap());
}

/// Collections the writer creates appear and those it drops disappear;
/// one dropped and created again under its name is another collection:
/// old handles fail with NotFound, new ones show the new contents.
#[test]
fn collections_created_and_dropped_appear_and_disappear() {
  let dir = TestDir::new("beside-collections");
  let w = writer(dir.path());
  let a = w.create_collection("a", schema()).unwrap();
  a.upsert(&[doc(1)]).unwrap();
  let r = Database::open_read_only(dir.path(), beside()).unwrap();
  let ra = r.collection("a").unwrap();
  assert_eq!(ids(&ra), BTreeSet::from([1]));
  w.create_collection("b", schema())
    .unwrap()
    .upsert(&[doc(7)])
    .unwrap();
  w.drop_collection("a").unwrap();
  assert!(r.refresh().unwrap());
  assert_eq!(r.list_collections().unwrap(), ["b"]);
  assert!(matches!(ra.stats(), Err(Error::NotFound(_))));
  assert!(matches!(r.collection("a"), Err(Error::NotFound(_))));
  // Dropped and created again between two refreshes, with the same
  // schema and the same segment ids: still another collection.
  let rb = r.collection("b").unwrap();
  assert_eq!(ids(&rb), BTreeSet::from([7]));
  w.collection("b").unwrap().flush().unwrap();
  w.drop_collection("b").unwrap();
  let b2 = w.create_collection("b", schema()).unwrap();
  b2.upsert(&[doc(8), doc(9)]).unwrap();
  b2.flush().unwrap();
  assert!(r.refresh().unwrap());
  assert!(matches!(rb.stats(), Err(Error::NotFound(_))));
  assert_eq!(ids(&r.collection("b").unwrap()), BTreeSet::from([8, 9]));
  assert!(!r.refresh().unwrap());
}

/// A scan (or search) that started before a refresh finishes on the
/// state it started with.
#[test]
fn a_scan_running_during_a_refresh_keeps_its_snapshot() {
  let dir = TestDir::new("beside-snapshot");
  let w = writer(dir.path());
  let c = w.create_collection("c", schema()).unwrap();
  c.upsert(&(0..200).map(doc).collect::<Vec<_>>()).unwrap();
  let r = Database::open_read_only(dir.path(), beside()).unwrap();
  let rc = r.collection("c").unwrap();
  let mut scan = rc.scan(None).unwrap();
  let first = scan.next().unwrap().unwrap();
  c.delete(&(0..200).map(Id::from).collect::<Vec<_>>())
    .unwrap();
  c.compact().unwrap();
  assert!(r.refresh().unwrap());
  assert_eq!(rc.stats().unwrap().live_docs, 0);
  let rest = scan.inspect(|d| assert!(d.is_ok())).count();
  assert_eq!(1 + rest, 200, "{first:?}");
}

/// The documents a writer may have written after `seq` steps of
/// [`step`]: every id up to `seq`, less those deleted by then.
fn expected(seq: u64) -> BTreeSet<u64> {
  (0..=seq)
    .filter(|&i| !(i + 10 <= seq && (i + 10).is_multiple_of(3)))
    .collect()
}

/// Step `i` of the writers' workload, as one batch: upsert document `i`
/// and, every third step, delete the document of ten steps before.
fn step(c: &Collection, i: u64) -> muninn::Result<()> {
  if i.is_multiple_of(3) && i >= 10 {
    c.write(&[doc(i)], &[Id::from(i - 10)])
  } else {
    c.upsert(&[doc(i)])
  }
}

/// Checks that `db` shows a state some prefix of the workload produced,
/// and returns its last step (`None` before the first).
fn check_prefix(db: &Database, ctx: &str) -> Option<u64> {
  if let Ok(t) = db.collection("tmp") {
    // Filled one document at a time, in order.
    match t.scan(None) {
      Ok(s) => {
        let got: Vec<u64> = s
          .map(|d| match d.unwrap().id {
            Id::U64(i) => i,
            other => panic!("{ctx}: tmp id {other:?}"),
          })
          .collect::<BTreeSet<_>>()
          .into_iter()
          .collect();
        let want: Vec<u64> = (0..got.len() as u64).collect();
        assert_eq!(got, want, "{ctx}: tmp is not a prefix");
      }
      Err(Error::NotFound(_)) => {}
      Err(e) => panic!("{ctx}: tmp: {e}"),
    }
  }
  let c = match db.collection("main") {
    Ok(c) => c,
    Err(Error::NotFound(_)) => return None,
    Err(e) => panic!("{ctx}: main: {e}"),
  };
  let got = ids(&c);
  let last = *got.last()?;
  let want = expected(last);
  if got != want {
    let extra: Vec<_> = got.difference(&want).take(10).collect();
    let missing: Vec<_> = want.difference(&got).take(10).collect();
    panic!(
      "{ctx}: not the state after step {last}: extra {extra:?}, missing \
       {missing:?}"
    );
  }
  let st = c.stats().unwrap();
  assert_eq!(st.live_docs, want.len() as u64, "{ctx}: live count");
  let hits = c
    .search(&Query::vector(vec![0.0; DIM]).k(want.len() + 5))
    .unwrap();
  assert_eq!(hits.len(), want.len(), "{ctx}: search count");
  let d = c.get(&Id::from(last)).unwrap().expect("last doc");
  assert_eq!(d.payload["seq"], last, "{ctx}: payload");
  Some(last)
}

/// The race behind the first CI failure of the process test, rebuilt on
/// disk. A flush persists deletes logged after its checkpoint `c` (here
/// record `c + 1`, which deletes document 1 and writes document 6), so
/// a reader of that manifest must replay the log from `c + 1`. If the
/// writer meanwhile commits a newer checkpoint, deletes the log files
/// holding `c + 1` and rotates to a file without records, the reader
/// finds no record after `c`. It used to take that as "nothing after
/// the checkpoint" and showed document 1 deleted without document 6:
/// not the state after any write. It must see the gap and refuse.
#[test]
fn a_load_never_shows_persisted_deletes_without_their_log_records() {
  let tmp = TestDir::new("beside-gap");
  let wdir = tmp.path().join("w");
  let w = Database::open(
    &wdir,
    Options::default()
      .auto_compact(false)
      .failpoint(Some(muninn::Failpoint::SlowFlush)),
  )
  .unwrap();
  let c = w.create_collection("main", schema()).unwrap();
  for i in 0..=5 {
    step(&c, i).unwrap();
  }
  // The flush freezes at c, rotates the log and pauses 300 ms before it
  // captures the tombstones: record c + 1 is logged meanwhile.
  let f = std::thread::spawn({
    let c = c.clone();
    move || c.flush().unwrap()
  });
  std::thread::sleep(Duration::from_millis(120));
  c.write(&[doc(6)], &[Id::from(1u64)]).unwrap();
  f.join().unwrap();
  // Generation G: checkpoint c, tombstones with document 1 deleted.
  let snap = tmp.path().join("snap");
  copy_dir(&wdir, &snap);
  // The writer moves on: checkpoint c + 1, the log file holding c + 1
  // deleted, the new one empty. The copy gets this log.
  c.flush().unwrap();
  let wal = Path::new("collections").join("main").join("wal");
  std::fs::remove_dir_all(snap.join(&wal)).unwrap();
  copy_dir(&wdir.join(&wal), &snap.join(&wal));
  let r = Database::open_read_only(&snap, beside()).unwrap();
  match r.collection("main") {
    Ok(m) => {
      let got = ids(&m);
      assert!(
        got == expected(5) || got == BTreeSet::from([0, 2, 3, 4, 5, 6]),
        "not the state after any write: {got:?}"
      );
    }
    Err(Error::Unavailable(m)) => assert!(m.contains("gone"), "{m}"),
    Err(e) => panic!("{e}"),
  }
  // The writer's own directory is consistent and follows normally.
  let r = Database::open_read_only(&wdir, beside()).unwrap();
  assert_eq!(
    ids(&r.collection("main").unwrap()),
    BTreeSet::from([0, 2, 3, 4, 5, 6])
  );
}

/// Readers that open while the writer flushes, merges and compacts (the
/// pauses of `Failpoint::SlowFollowStale` and `SlowPublish` widen the
/// windows) always see a prefix of the writes, and never go back.
#[test]
fn readers_opening_during_flushes_and_merges_see_a_prefix() {
  let dir = TestDir::new("beside-open-during");
  let w = Database::open(
    dir.path(),
    Options::default()
      .memtable_max_docs(25)
      .merge_factor(2)
      .wal_segment_size(4096)
      .merge_idle_delay(Duration::ZERO)
      .failpoint(Some(muninn::Failpoint::SlowPublish)),
  )
  .unwrap();
  let c = w.create_collection("main", schema()).unwrap();
  let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
  let writer = std::thread::spawn({
    let (c, stop) = (c.clone(), stop.clone());
    move || {
      let mut i = 0;
      while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        step(&c, i).unwrap();
        if i.is_multiple_of(40) {
          c.flush().unwrap();
        }
        if i.is_multiple_of(150) {
          c.compact().unwrap();
        }
        i += 1;
      }
      i
    }
  });
  let readers: Vec<_> = (0..3)
    .map(|k| {
      let path = dir.path().to_path_buf();
      std::thread::spawn(move || {
        let mut last = 0;
        let mut opens: u64 = 0;
        let t0 = std::time::Instant::now();
        while t0.elapsed() < Duration::from_secs(3) {
          let mut o = beside();
          if (opens + k as u64).is_multiple_of(2) {
            o = o.failpoint(Some(muninn::Failpoint::SlowFollowStale));
          }
          let db = Database::open_read_only(&path, o).unwrap();
          opens += 1;
          for r in 0..5 {
            if r > 0 {
              db.refresh().unwrap();
            }
            if let Some(s) = check_prefix(&db, &format!("reader {k}")) {
              assert!(s >= last, "reader {k} went back from {last} to {s}");
              last = s;
            }
          }
        }
        (opens, last)
      })
    })
    .collect();
  let mut seen = 0;
  for r in readers {
    let (opens, last) = r.join().unwrap();
    assert!(opens > 3, "only {opens} opens");
    seen = seen.max(last);
  }
  stop.store(true, std::sync::atomic::Ordering::Relaxed);
  let n = writer.join().unwrap();
  assert!(seen > 0 && seen < n, "seen {seen} of {n}");
}

// ---------------------------------------------------------------------
// Separate processes
// ---------------------------------------------------------------------

const ROLE: &str = "MUNINN_BESIDE_ROLE";
const DIR: &str = "MUNINN_BESIDE_DIR";
const STOP: &str = "MUNINN_BESIDE_STOP";
const OUT: &str = "MUNINN_BESIDE_OUT";

/// The child process's part; does nothing in a normal test run.
#[test]
fn beside_child() {
  let Ok(role) = std::env::var(ROLE) else {
    return;
  };
  let dir = std::path::PathBuf::from(std::env::var(DIR).unwrap());
  let stop = std::path::PathBuf::from(std::env::var(STOP).unwrap());
  let out = std::path::PathBuf::from(std::env::var(OUT).unwrap());
  match role.as_str() {
    "writer" => run_writer(&dir, &stop, &out),
    "reader-reopen" => run_reader(&dir, &stop, &out, true),
    "reader-long" => run_reader(&dir, &stop, &out, false),
    other => panic!("unknown role {other}"),
  }
}

/// Writes the workload until `stop` exists, flushing, compacting and
/// dropping and creating the collection `tmp` on the way. Continues
/// where the database ends (after a restart or a crash). Touches `out`
/// once it has the database open.
fn run_writer(dir: &Path, stop: &Path, out: &Path) {
  let db = Database::open(
    dir,
    Options::default()
      .lock_timeout(Duration::from_secs(30))
      .sync_every(Duration::from_millis(5))
      .memtable_max_docs(40)
      .merge_factor(2)
      .merge_idle_delay(Duration::ZERO)
      .wal_segment_size(8192),
  )
  .unwrap();
  let c = match db.collection("main") {
    Ok(c) => c,
    Err(Error::NotFound(_)) => db.create_collection("main", schema()).unwrap(),
    Err(e) => panic!("{e}"),
  };
  let mut i = ids(&c).last().map_or(0, |l| l + 1);
  std::fs::write(out, i.to_string()).unwrap();
  while !stop.exists() {
    step(&c, i).unwrap();
    if i.is_multiple_of(97) {
      c.flush().unwrap();
    }
    if i.is_multiple_of(251) {
      c.compact().unwrap();
    }
    if i.is_multiple_of(61) {
      match db.drop_collection("tmp") {
        Ok(()) | Err(Error::NotFound(_)) => {}
        Err(e) => panic!("drop tmp: {e}"),
      }
      match db.create_collection("tmp", schema()) {
        Ok(t) => {
          for j in 0..(i % 5 + 1) {
            t.upsert(&[doc(j)]).unwrap();
          }
        }
        // Windows: a reader in another process may still have files of
        // the dropped collection mapped, so its directory cannot go yet.
        Err(Error::AlreadyExists(_)) if cfg!(windows) => {}
        Err(e) => panic!("create tmp: {e}"),
      }
    }
    i += 1;
  }
  drop(c);
  drop(db);
}

/// Checks the database beside the writers until `stop` exists: opens it
/// again and again (`reopen`), or once and refreshes it from then on.
/// Writes "<checks> <opens> <changes> <unavailable> <last step>" to
/// `out`.
fn run_reader(dir: &Path, stop: &Path, out: &Path, reopen: bool) {
  let mut last: Option<u64> = None;
  let (mut checks, mut opens, mut changes, mut unavailable) = (0, 0, 0, 0);
  let t0 = std::time::Instant::now();
  let mut db: Option<Database> = None;
  while !stop.exists() {
    assert!(t0.elapsed() < Duration::from_secs(300), "never stopped");
    let fresh = db.is_none() || (reopen && checks % 7 == 0);
    if fresh {
      let mut o = beside();
      // Pauses loads (so the writer moves on while they read) and makes
      // them accept an older generation at once; the long-lived reader
      // gets it at every reload.
      if !reopen || opens % 2 == 0 {
        o = o.failpoint(Some(muninn::Failpoint::SlowFollowStale));
      }
      db = None;
      match Database::open_read_only(dir, o) {
        Ok(d) => db = Some(d),
        Err(Error::Unavailable(_)) => {
          unavailable += 1;
          continue;
        }
        Err(e) => panic!("open: {e}"),
      }
      opens += 1;
    } else {
      match db.as_ref().unwrap().refresh() {
        Ok(true) => changes += 1,
        Ok(false) => {}
        Err(Error::Unavailable(_)) => unavailable += 1,
        Err(e) => panic!("refresh: {e}"),
      }
    }
    let d = db.as_ref().unwrap();
    // A collection the writer replaced while it was read is retried at
    // the next refresh.
    if matches!(d.collection("main"), Err(Error::Unavailable(_))) {
      unavailable += 1;
      continue;
    }
    let ctx = format!("reader (opens {opens}, checks {checks})");
    if let Some(s) = check_prefix(d, &ctx) {
      if let Some(l) = last {
        assert!(s >= l, "{ctx}: went back from step {l} to {s}");
      }
      last = Some(s);
    } else {
      assert!(last.is_none(), "{ctx}: main vanished");
    }
    checks += 1;
  }
  std::fs::write(
    out,
    format!(
      "{checks} {opens} {changes} {unavailable} {}",
      last.map_or(-1, |l| l as i64)
    ),
  )
  .unwrap();
}

fn spawn(
  role: &str,
  dir: &Path,
  stop: &Path,
  out: &Path,
) -> std::process::Child {
  std::process::Command::new(std::env::current_exe().unwrap())
    .args(["--exact", "beside_child", "--nocapture", "--test-threads=1"])
    .env(ROLE, role)
    .env(DIR, dir)
    .env(STOP, stop)
    .env(OUT, out)
    .stdout(std::process::Stdio::null())
    .spawn()
    .unwrap()
}

/// Kills the children still running when the test fails.
struct Kids(Vec<std::process::Child>);

impl Drop for Kids {
  fn drop(&mut self) {
    for c in &mut self.0 {
      let _ = c.kill();
      let _ = c.wait();
    }
  }
}

fn wait_for(p: &Path) {
  let t = std::time::Instant::now();
  while !p.exists() {
    assert!(
      t.elapsed() < Duration::from_secs(60),
      "{} never came",
      p.display()
    );
    std::thread::sleep(Duration::from_millis(5));
  }
}

/// A writer process under load, restarted cleanly and killed (as by
/// `kill -9`) in turns, and two reader processes beside it, one opening
/// the database again and again, one keeping it open and refreshing
/// (like a long-lived MCP server). Every state either reader sees is the
/// state after some step of the workload, never goes back, and is never
/// ahead of what the writers left behind.
#[test]
fn readers_in_other_processes_follow_a_writer_through_restarts_and_crashes() {
  let tmp = TestDir::new("beside-processes");
  let dir = tmp.path().join("db");
  drop(writer(&dir));
  let rstop = tmp.path().join("readers.stop");
  let outs: Vec<_> = ["reader-reopen", "reader-long"]
    .iter()
    .map(|role| (*role, tmp.path().join(format!("{role}.out"))))
    .collect();
  let mut readers = Kids(
    outs
      .iter()
      .map(|(r, o)| spawn(r, &dir, &rstop, o))
      .collect(),
  );
  let mut starts = Vec::new();
  for (n, kill) in [true, false, true, false, true].into_iter().enumerate() {
    let wstop = tmp.path().join(format!("writer-{n}.stop"));
    let ready = tmp.path().join(format!("writer-{n}.ready"));
    let mut w = Kids(vec![spawn("writer", &dir, &wstop, &ready)]);
    wait_for(&ready);
    starts.push(std::fs::read_to_string(&ready).unwrap());
    std::thread::sleep(Duration::from_millis(1500));
    let mut w = w.0.pop().unwrap();
    if kill {
      w.kill().unwrap();
      w.wait().unwrap();
    } else {
      std::fs::write(&wstop, b"").unwrap();
      assert!(w.wait().unwrap().success(), "writer {n} failed");
    }
  }
  std::fs::write(&rstop, b"").unwrap();
  // Every reader is waited for before any result is judged: a failing
  // assertion here deletes the database (`tmp`), which a reader still
  // running would report as its own failure, hiding the first one.
  let status: Vec<_> =
    readers.0.iter_mut().map(|c| c.wait().unwrap()).collect();
  let mut seen = 0;
  for ((_, out), st) in outs.iter().zip(status) {
    assert!(st.success(), "{} failed", out.display());
    let s = std::fs::read_to_string(out).unwrap();
    let f: Vec<i64> = s.split(' ').map(|x| x.parse().unwrap()).collect();
    println!(
      "{}: checks {} opens {} changes {} unavailable {} last {}",
      out.display(),
      f[0],
      f[1],
      f[2],
      f[3],
      f[4]
    );
    assert!(f[0] > 20, "{}: only {} checks", out.display(), f[0]);
    assert!(f[4] > 0, "{}: saw no writes", out.display());
    seen = seen.max(f[4] as u64);
  }
  println!("writers started at steps {starts:?}");
  // Every writer went on from where the one before ended.
  let starts: Vec<u64> = starts.iter().map(|s| s.parse().unwrap()).collect();
  assert!(starts.windows(2).all(|w| w[0] < w[1]), "{starts:?}");
  // What the readers saw survived the crashes.
  let w = writer(&dir);
  let last = check_prefix(&w, "after the writers").unwrap();
  assert!(
    last >= seen,
    "readers saw step {seen}, the data ends at {last}"
  );
}
