//! Keeping the database in RAM through the server: mapped, resident and
//! locked bytes in `/v1/stats` and `/metrics`, `muninn serve --preload
//! --lock-memory` (with its progress log), and the error when the lock
//! limit is too small.

mod common;

use common::{TestDir, app_with, call};
use muninn::Options;
use muninn_server::ServerConfig;
use serde_json::Value;

const SCHEMA: &str = r#"{"vector": {"dim": 8, "metric": "l2"},
  "text_fields": ["body"]}"#;

fn docs_json(from: u64, n: u64) -> String {
  let docs: Vec<Value> = (from..from + n)
    .map(|i| {
      let v: Vec<f32> = (0..8).map(|d| ((i * 8 + d) as f32).sin()).collect();
      serde_json::json!({"id": i, "vector": v, "text": {"body": format!("w{i}")}})
    })
    .collect();
  serde_json::json!({ "documents": docs }).to_string()
}

/// The value of the sample `name{collection="docs"}` in `text`.
fn sample(text: &str, name: &str) -> f64 {
  let key = format!("{name}{{collection=\"docs\"}} ");
  text
    .lines()
    .find_map(|l| l.strip_prefix(&key))
    .unwrap_or_else(|| panic!("no {key:?} in\n{text}"))
    .parse()
    .unwrap()
}

async fn metrics_text(a: &axum::Router) -> String {
  use tower::ServiceExt;
  let req = axum::http::Request::builder()
    .uri("/metrics")
    .header("host", "127.0.0.1:7700")
    .body(axum::body::Body::empty())
    .unwrap();
  let resp = a.clone().oneshot(req).await.unwrap();
  assert_eq!(resp.status(), 200);
  let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  String::from_utf8(b.to_vec()).unwrap()
}

#[tokio::test]
async fn stats_and_metrics_report_mapped_resident_and_locked_bytes() {
  let dir = TestDir::new("mem-metrics");
  let opts = Options::default().auto_compact(false).lock_memory(true);
  let a = app_with(dir.path(), ServerConfig::default(), opts);
  assert_eq!(call(&a, "PUT", "/v1/collections/docs", SCHEMA).await.0, 201);
  let r = call(
    &a,
    "POST",
    "/v1/collections/docs/documents",
    docs_json(0, 2000),
  )
  .await;
  assert_eq!(r.0, 200, "{}", r.1);
  // In memory only: nothing mapped yet.
  let (_, v) = call(&a, "GET", "/v1/collections/docs", "").await;
  assert_eq!(v["stats"]["mapped_bytes"], 0, "{v}");
  // Describing a collection does not measure residency (it is cheap).
  assert_eq!(v["stats"]["resident_bytes"], Value::Null, "{v}");
  assert_eq!(v["stats"]["locked_bytes"], 0, "{v}");
  assert_eq!(
    call(&a, "POST", "/v1/collections/docs/flush", "").await.0,
    200
  );
  let (_, v) = call(&a, "GET", "/v1/stats", "").await;
  let s = &v["collections"]["docs"];
  let mapped = s["mapped_bytes"].as_u64().unwrap();
  assert!(mapped > 2000 * 8 * 4, "{v}");
  // A segment written by a flush is locked, so it is all resident.
  assert_eq!(s["resident_bytes"].as_u64(), Some(mapped), "{v}");
  assert_eq!(s["locked_bytes"].as_u64(), Some(mapped), "{v}");
  let (_, d) = call(&a, "GET", "/v1/collections/docs", "").await;
  assert_eq!(d["stats"]["mapped_bytes"].as_u64(), Some(mapped), "{d}");
  assert_eq!(d["stats"]["locked_bytes"].as_u64(), Some(mapped), "{d}");
  assert_eq!(d["stats"]["resident_bytes"], Value::Null, "{d}");
  let text = metrics_text(&a).await;
  assert_eq!(
    sample(&text, "muninn_collection_mapped_bytes"),
    mapped as f64
  );
  assert_eq!(
    sample(&text, "muninn_collection_resident_bytes"),
    mapped as f64
  );
  assert_eq!(
    sample(&text, "muninn_collection_locked_bytes"),
    mapped as f64
  );
  assert!(text.contains("# TYPE muninn_collection_resident_bytes gauge"));
}

/// The server state stays unwind safe, as in 1.1.
#[test]
fn app_state_stays_unwind_safe() {
  fn check<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
  check::<muninn_server::AppState>();
}

/// A database with collection `docs` and one segment, closed again.
#[cfg(unix)]
fn make_data(dir: &std::path::Path) {
  use muninn::{Database, Document, Metric, Schema, VectorField};
  let db = Database::open(dir, Options::default()).unwrap();
  let c = db
    .create_collection(
      "docs",
      Schema::vector(VectorField::flat(8, Metric::L2)).text_fields(["body"]),
    )
    .unwrap();
  let docs: Vec<Document> = (0..3000u64)
    .map(|i| {
      let v: Vec<f32> = (0..8).map(|d| ((i * 8 + d) as f32).sin()).collect();
      Document::new(i).vector(v).text("body", format!("w{i}"))
    })
    .collect();
  c.upsert(&docs).unwrap();
  c.flush().unwrap();
}

/// `muninn serve --preload --lock-memory`: logs reading the collection
/// into RAM, then how much is locked, and serves it all resident.
#[cfg(unix)]
#[test]
fn serve_preloads_and_locks_and_logs_progress() {
  use std::io::{BufRead, BufReader};
  use std::net::SocketAddr;
  use std::process::{Command, Stdio};

  let dir = TestDir::new("mem-serve");
  let data = dir.path().join("data");
  make_data(&data);
  let mut child = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(["serve", "--data", data.to_str().unwrap()])
    .args(["--addr", "127.0.0.1:0", "--lock-timeout", "5"])
    .args(["--preload", "--lock-memory"])
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
  let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
  let mut log = Vec::new();
  let addr: SocketAddr = loop {
    let line = lines.next().expect("server exited early").unwrap();
    log.push(line.clone());
    if let Some((_, a)) = line.split_once("listening on http://") {
      break a.trim().parse().unwrap();
    }
  };
  let log = log.join("\n");
  let r = common::http(addr, "GET", "/v1/stats", None);
  let _ = child.kill();
  let _ = child.wait();
  assert_eq!(r.0, 200, "{}", r.1);
  let s = &r.1["collections"]["docs"];
  let mapped = s["mapped_bytes"].as_u64().unwrap();
  assert!(mapped > 0, "{}", r.1);
  assert_eq!(s["resident_bytes"].as_u64(), Some(mapped), "{}", r.1);
  assert_eq!(s["locked_bytes"].as_u64(), Some(mapped), "{}", r.1);
  // As the log writes sizes: one decimal in the largest unit.
  assert!((1 << 10..1 << 20).contains(&mapped), "{mapped}");
  let size = format!("{:.1} KiB", mapped as f64 / 1024.0);
  for want in [
    format!("collection \"docs\": reading {size} into RAM"),
    format!("collection \"docs\": {size} read into RAM in"),
    "locked in RAM".to_string(),
  ] {
    assert!(log.contains(&want), "{want:?} missing from\n{log}");
  }
}

/// With a 64 KiB lock limit, `muninn serve --lock-memory` does not start
/// and says what to raise.
#[cfg(target_os = "linux")]
#[test]
fn serve_with_lock_memory_and_a_tiny_limit_fails_clearly() {
  use std::io::Read;
  use std::process::{Command, Stdio};
  use std::time::{Duration, Instant};

  // SAFETY: geteuid has no preconditions.
  if unsafe { libc::geteuid() } == 0 {
    eprintln!("skipped: running as root, which may lock without limit");
    return;
  }
  let dir = TestDir::new("mem-limit");
  let data = dir.path().join("data");
  make_data(&data);
  let mut child = Command::new("sh")
    .args(["-c", "ulimit -l 64 && exec \"$0\" \"$@\""])
    .arg(env!("CARGO_BIN_EXE_muninn"))
    .args(["serve", "--data", data.to_str().unwrap()])
    .args(["--addr", "127.0.0.1:0", "--lock-timeout", "5"])
    .arg("--lock-memory")
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
  let mut stderr = child.stderr.take().unwrap();
  let log = std::thread::spawn(move || {
    let mut s = String::new();
    let _ = stderr.read_to_string(&mut s);
    s
  });
  // A server that starts anyway would run until killed.
  let deadline = Instant::now() + Duration::from_secs(60);
  let status = loop {
    if let Some(st) = child.try_wait().unwrap() {
      break Some(st);
    }
    if Instant::now() > deadline {
      let _ = child.kill();
      let _ = child.wait();
      break None;
    }
    std::thread::sleep(Duration::from_millis(50));
  };
  let err = log.join().unwrap();
  let status = status.unwrap_or_else(|| panic!("the server started:\n{err}"));
  assert!(!status.success(), "{err}");
  for want in [
    "error: resource limit: collection \"docs\" cannot be kept in RAM",
    "RLIMIT_MEMLOCK) is 64.0 KiB",
    "LimitMEMLOCK=infinity",
    "--ulimit memlock=-1:-1",
  ] {
    assert!(err.contains(want), "{want:?} missing from\n{err}");
  }
  assert!(!err.contains("listening on"), "{err}");
}
