//! The database lock across processes: waiting with
//! `Options::lock_timeout`, fair turns for a writer among readers that
//! keep reopening, error messages naming the holder, and release when a
//! holder is killed.
//!
//! The other processes are this test binary again, started with
//! `MUNINN_LOCK_CHILD` set: it then runs only `lock_child`, which plays
//! the part the variable names.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use common::TestDir;
use muninn::{Database, Document, Error, Options, Schema};

fn would_block(e: &Error) -> bool {
  matches!(e, Error::Io(io) if io.kind() == std::io::ErrorKind::WouldBlock)
}

fn env_ms(name: &str) -> Duration {
  Duration::from_millis(
    std::env::var(name)
      .ok()
      .and_then(|v| v.parse().ok())
      .unwrap_or(0),
  )
}

/// The child process's part; does nothing in a normal test run.
#[test]
fn lock_child() {
  let Ok(role) = std::env::var("MUNINN_LOCK_CHILD") else {
    return;
  };
  let db_dir = PathBuf::from(std::env::var("MUNINN_LOCK_DB").unwrap());
  let signal = PathBuf::from(std::env::var("MUNINN_LOCK_SIGNAL").unwrap());
  let stop = signal.with_extension("stop");
  let hold = env_ms("MUNINN_LOCK_HOLD");
  let opts = Options::default().lock_timeout(Duration::from_secs(30));
  match role.as_str() {
    // Opens read-only, holds `hold`, closes, pauses briefly; again and
    // again until the stop file appears.
    "reader-loop" => {
      std::thread::sleep(env_ms("MUNINN_LOCK_DELAY"));
      while !stop.exists() {
        let db = Database::open_read_only(&db_dir, opts.clone()).unwrap();
        std::fs::write(&signal, b"").unwrap();
        std::thread::sleep(hold);
        drop(db);
        std::thread::sleep(Duration::from_millis(100));
      }
    }
    // Holds the database for writing (or read-only) for `hold`.
    "writer" | "reader" => {
      let db = if role == "writer" {
        Database::open(&db_dir, opts).unwrap()
      } else {
        Database::open_read_only(&db_dir, opts).unwrap()
      };
      std::fs::write(&signal, b"").unwrap();
      std::thread::sleep(hold);
      drop(db);
    }
    other => panic!("unknown role {other}"),
  }
}

/// Starts this test binary as a child playing `role` on the database in
/// `db`; it touches `signal` once it has the database open.
fn spawn(
  role: &str,
  db: &Path,
  signal: &Path,
  hold_ms: u64,
  delay_ms: u64,
) -> Child {
  Command::new(std::env::current_exe().unwrap())
    .args(["--exact", "lock_child", "--nocapture", "--test-threads=1"])
    .env("MUNINN_LOCK_CHILD", role)
    .env("MUNINN_LOCK_DB", db)
    .env("MUNINN_LOCK_SIGNAL", signal)
    .env("MUNINN_LOCK_HOLD", hold_ms.to_string())
    .env("MUNINN_LOCK_DELAY", delay_ms.to_string())
    .spawn()
    .unwrap()
}

fn wait_for(p: &Path) {
  let t = Instant::now();
  while !p.exists() {
    assert!(
      t.elapsed() < Duration::from_secs(60),
      "{} never came",
      p.display()
    );
    std::thread::sleep(Duration::from_millis(5));
  }
}

/// Options for every open that must succeed right after a holder closed
/// in this process: a child process that another test forks at that
/// moment holds a copy of the closed lock file until it starts its
/// program (the `flock` stays with the copy), which takes moments, and
/// longer on a busy machine. CI hit that on the first open after
/// `make_db`.
fn settle() -> Options {
  Options::default().lock_timeout(Duration::from_secs(5))
}

/// A database with one collection, closed again.
fn make_db(dir: &TestDir) -> PathBuf {
  let db = dir.path().join("db");
  let d = Database::open(&db, Options::default()).unwrap();
  let c = d.create_collection("c", Schema::text(["body"])).unwrap();
  c.upsert(&[Document::new(1u64).text("body", "one")])
    .unwrap();
  db
}

/// Four readers keep the database open in overlapping turns (each holds
/// it 1 s, pauses 0.1 s and reopens; they started 0.3 s apart), so it is
/// never free. A writer with a 10 s `lock_timeout` takes the turnstile,
/// new readers queue behind it, and it gets in as soon as the readers
/// that had the database close it. Without the turnstile the writer
/// timed out after 10 s: retrying never found the lock free.
#[test]
fn a_waiting_writer_gets_its_turn_among_readers_that_keep_reopening() {
  let dir = TestDir::new("lock-turn");
  let db = make_db(&dir);
  let signals: Vec<PathBuf> = (0..4)
    .map(|i| dir.path().join(format!("reader-{i}")))
    .collect();
  let mut kids: Vec<Child> = signals
    .iter()
    .enumerate()
    .map(|(i, s)| spawn("reader-loop", &db, s, 1000, 300 * i as u64))
    .collect();
  for s in &signals {
    wait_for(s);
  }
  // Every reader is in its loop now.
  std::thread::sleep(Duration::from_millis(500));
  let t = Instant::now();
  let w = Database::open(
    &db,
    Options::default().lock_timeout(Duration::from_secs(10)),
  );
  let waited = t.elapsed();
  // Stop the readers (they reopen once more after the writer closes).
  for s in &signals {
    std::fs::write(s.with_extension("stop"), b"").unwrap();
  }
  let w = w.unwrap_or_else(|e| panic!("after {waited:?}: {e}"));
  eprintln!("the writer waited {waited:?}");
  assert!(
    waited < Duration::from_secs(5),
    "the writer waited {waited:?}"
  );
  drop(w);
  for k in &mut kids {
    assert!(k.wait().unwrap().success());
  }
}

/// A reader that waits gets in once the writer closes; a reader or a
/// writer whose wait runs out says who has the database and that it gave
/// up waiting.
#[test]
fn waiting_openers_get_in_when_the_holder_closes_or_time_out() {
  let dir = TestDir::new("lock-wait");
  let db = make_db(&dir);
  let signal = dir.path().join("writer");
  let mut kid = spawn("writer", &db, &signal, 1500, 0);
  wait_for(&signal);
  let held_since = Instant::now();
  let short = Options::default().lock_timeout(Duration::from_millis(200));
  for e in [
    Database::open_read_only(&db, short.clone()).unwrap_err(),
    Database::open(&db, short.clone()).unwrap_err(),
  ] {
    assert!(would_block(&e), "{e:?}");
    let msg = e.to_string();
    assert!(msg.contains("gave up after waiting 200ms"), "{msg}");
    #[cfg(unix)]
    assert!(
      msg.contains(&format!("held by process {}", kid.id())),
      "{msg}"
    );
  }
  // Without a timeout: at once.
  let t = Instant::now();
  let e = Database::open_read_only(&db, Options::default()).unwrap_err();
  assert!(would_block(&e) && !e.to_string().contains("gave up"), "{e}");
  assert!(t.elapsed() < Duration::from_millis(150));
  let long = Options::default().lock_timeout(Duration::from_secs(20));
  let r = Database::open_read_only(&db, long).unwrap();
  assert!(held_since.elapsed() >= Duration::from_millis(1000));
  assert!(r.collection("c").is_ok());
  assert!(kid.wait().unwrap().success());
}

/// The lock is the kernel's: killing its holder (SIGKILL, no clean-up)
/// frees the database at once.
#[cfg(unix)]
#[test]
fn killing_the_holder_releases_the_lock() {
  let dir = TestDir::new("lock-kill");
  let db = make_db(&dir);
  for role in ["writer", "reader"] {
    let signal = dir.path().join(role);
    let mut kid = spawn(role, &db, &signal, 600_000, 0);
    wait_for(&signal);
    assert!(Database::open(&db, Options::default()).is_err());
    kid.kill().unwrap();
    kid.wait().unwrap();
    let w = Database::open(&db, settle()).unwrap();
    assert_eq!(w.list_collections().unwrap(), ["c"]);
  }
}

/// While readers have the database, the writer's error says so and does
/// not name a process: readers record none, and the pid left in the lock
/// file is that of an earlier writer. Before, the error named that
/// earlier writer ("held by process ..."), here this very process.
#[test]
fn a_writer_shut_out_by_readers_is_told_so() {
  let dir = TestDir::new("lock-readers");
  let db = make_db(&dir);
  // `settle`: make_db just closed its writer (see `settle`).
  let r = Database::open_read_only(&db, settle()).unwrap();
  let e = Database::open(&db, Options::default()).unwrap_err();
  assert!(would_block(&e), "{e:?}");
  let msg = e.to_string();
  assert!(msg.contains("read-only by another process"), "{msg}");
  assert!(!msg.contains("held by process"), "{msg}");
  drop(r);
  // And a reader shut out by a writer is told about the writer. (Wait a
  // little: a child that another test forks this moment holds a copy of
  // the lock file until it starts its program.)
  let w = Database::open(&db, settle()).unwrap();
  let msg = Database::open_read_only(&db, Options::default())
    .unwrap_err()
    .to_string();
  assert!(msg.contains("open for writing"), "{msg}");
  #[cfg(unix)]
  assert!(
    msg.contains(&format!("held by process {}", std::process::id())),
    "{msg}"
  );
  drop(w);
}
