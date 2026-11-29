//! Operations: Prometheus metrics, backups over HTTP, and the `backup`,
//! `restore` and `check` commands.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Output};

use axum::body::Body;
use axum::http::Request;
use common::{TestDir, app, assert_error, call};
use muninn::{Database, Document, Id, Options, Schema};
use muninn_server::ServerConfig;
use serde_json::{Value, json};
use tower::ServiceExt;

const SCHEMA: &str = r#"{"vector": {"dim": 2, "index": "flat"},
  "text_fields": ["t"], "filterable": {"n": "integer"}}"#;

fn docs(from: u64, n: u64) -> String {
  let d: Vec<Value> = (from..from + n)
    .map(|i| {
      json!({"id": i, "vector": [1.0, i as f32], "text": {"t": format!("doc {i}")},
             "payload": {"n": i}})
    })
    .collect();
  json!({ "documents": d }).to_string()
}

/// GET with explicit headers; returns status, content type and text.
async fn get_raw(
  a: &axum::Router,
  uri: &str,
  headers: &[(&str, &str)],
) -> (u16, String, String) {
  let mut req = Request::builder().method("GET").uri(uri);
  for (k, v) in headers {
    req = req.header(*k, *v);
  }
  let resp = a
    .clone()
    .oneshot(req.body(Body::empty()).unwrap())
    .await
    .unwrap();
  let status = resp.status().as_u16();
  let ct = resp
    .headers()
    .get("content-type")
    .map(|v| v.to_str().unwrap().to_string())
    .unwrap_or_default();
  let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  (status, ct, String::from_utf8(b.to_vec()).unwrap())
}

const HOST: (&str, &str) = ("host", "127.0.0.1:7700");

/// Options for opening a database that this process just closed (here:
/// checked): a child process another test of this binary starts at that
/// moment holds a copy of the lock file until it has started its
/// program, which can take milliseconds under load.
fn settle() -> Options {
  Options::default().lock_timeout(std::time::Duration::from_secs(5))
}

/// Parses the text exposition format strictly: every sample belongs to a
/// declared metric family, names and labels are well formed, values are
/// numbers. Returns `"name{labels}" -> value`.
fn parse_metrics(text: &str) -> BTreeMap<String, f64> {
  let ident = |s: &str| {
    !s.is_empty()
      && s.chars().enumerate().all(|(i, c)| {
        c == '_'
          || c == ':'
          || c.is_ascii_alphabetic()
          || (i > 0 && c.is_ascii_digit())
      })
  };
  let mut types: BTreeMap<String, String> = BTreeMap::new();
  let mut out = BTreeMap::new();
  for line in text.lines() {
    if let Some(rest) = line.strip_prefix("# ") {
      let mut parts = rest.splitn(3, ' ');
      let kind = parts.next().unwrap();
      let name = parts.next().unwrap();
      assert!(ident(name), "bad name in {line:?}");
      if kind == "TYPE" {
        let t = parts.next().unwrap();
        assert!(
          ["counter", "gauge", "histogram", "summary"].contains(&t),
          "{line}"
        );
        assert!(types.insert(name.into(), t.into()).is_none(), "dup {name}");
      } else {
        assert_eq!(kind, "HELP", "{line}");
      }
      continue;
    }
    let (series, value) = line.rsplit_once(' ').expect(line);
    let v: f64 = match value {
      "+Inf" => f64::INFINITY,
      "-Inf" => f64::NEG_INFINITY,
      v => v
        .parse()
        .unwrap_or_else(|_| panic!("bad value in {line:?}")),
    };
    let name = series.split('{').next().unwrap();
    assert!(ident(name), "bad name in {line:?}");
    let labels = &series[name.len()..];
    if !labels.is_empty() {
      let inner = labels
        .strip_prefix('{')
        .and_then(|l| l.strip_suffix('}'))
        .expect(line);
      for kv in inner.split("\",") {
        let (k, v) = kv.split_once("=\"").expect(line);
        assert!(ident(k), "bad label in {line:?}");
        assert!(!v.trim_end_matches('"').contains('"'), "{line}");
      }
    }
    let family = ["_bucket", "_sum", "_count"]
      .iter()
      .find_map(|s| {
        name.strip_suffix(s).filter(|f| {
          types
            .get(*f)
            .is_some_and(|t| t == "histogram" || t == "summary")
        })
      })
      .unwrap_or(name);
    assert!(types.contains_key(family), "undeclared {name}");
    assert!(out.insert(series.to_string(), v).is_none(), "dup {series}");
  }
  out
}

#[tokio::test]
async fn metrics_count_requests_and_report_collections() {
  let dir = TestDir::new("metrics");
  let a = app(dir.path(), ServerConfig::default());
  assert_eq!(call(&a, "PUT", "/v1/collections/docs", SCHEMA).await.0, 201);
  let r = call(&a, "POST", "/v1/collections/docs/documents", docs(0, 5)).await;
  assert_eq!(r.0, 200, "{}", r.1);
  for _ in 0..2 {
    let q = r#"{"vector": [1.0, 0.0], "k": 2}"#;
    assert_eq!(
      call(&a, "POST", "/v1/collections/docs/search", q).await.0,
      200
    );
  }
  assert_eq!(
    call(&a, "POST", "/v1/collections/docs/flush", "").await.0,
    200
  );
  let r = call(
    &a,
    "DELETE",
    "/v1/collections/docs/documents",
    r#"{"ids": [1]}"#,
  )
  .await;
  assert_eq!(r.0, 200);
  assert_eq!(call(&a, "GET", "/v1/nope", "").await.0, 404);
  assert_eq!(call(&a, "POST", "/v1/health", "").await.0, 405);
  let r = get_raw(&a, "/v1/health", &[("host", "evil.example")]).await;
  assert_eq!(r.0, 403);

  let (status, ct, text) = get_raw(&a, "/metrics", &[HOST]).await;
  assert_eq!(status, 200);
  assert_eq!(ct, "text/plain; version=0.0.4; charset=utf-8");
  let m = parse_metrics(&text);
  let get = |k: &str| *m.get(k).unwrap_or_else(|| panic!("no {k} in\n{text}"));
  let search = "method=\"POST\",route=\"/v1/collections/{name}/search\"";
  assert_eq!(
    get(&format!(
      "muninn_http_requests_total{{{search},code=\"200\"}}"
    )),
    2.0
  );
  assert_eq!(
    get(
      "muninn_http_requests_total{method=\"PUT\",route=\"/v1/collections/{name}\",code=\"201\"}"
    ),
    1.0
  );
  assert_eq!(
    get(
      "muninn_http_requests_total{method=\"other\",route=\"other\",code=\"404\"}"
    ),
    1.0
  );
  assert_eq!(
    get(
      "muninn_http_requests_total{method=\"other\",route=\"other\",code=\"405\"}"
    ),
    1.0
  );
  assert_eq!(
    get(
      "muninn_http_requests_total{method=\"GET\",route=\"/v1/health\",code=\"403\"}"
    ),
    1.0
  );
  // Histogram: cumulative buckets in the order of their bounds (not the
  // map's text order, where "+Inf" and "10" come before "2.5"), never
  // decreasing, ending in the count. Which bucket a request lands in
  // depends on the machine, so no bucket's own value is asserted.
  let prefix =
    format!("muninn_http_request_duration_seconds_bucket{{{search},le=\"");
  let mut buckets: Vec<(f64, f64)> = m
    .iter()
    .filter_map(|(k, v)| {
      let le = k.strip_prefix(&prefix)?.strip_suffix("\"}")?;
      let le = if le == "+Inf" {
        f64::INFINITY
      } else {
        le.parse().ok()?
      };
      Some((le, *v))
    })
    .collect();
  buckets.sort_by(|a, b| a.0.total_cmp(&b.0));
  assert_eq!(buckets.len(), 19, "{buckets:?}");
  assert_eq!(buckets[0].0, 0.0001);
  assert!(buckets.windows(2).all(|w| w[0].1 <= w[1].1), "{buckets:?}");
  assert_eq!(
    get(&format!(
      "muninn_http_request_duration_seconds_bucket{{{search},le=\"+Inf\"}}"
    )),
    2.0
  );
  assert_eq!(
    get(&format!(
      "muninn_http_request_duration_seconds_count{{{search}}}"
    )),
    2.0
  );
  assert!(
    get(&format!(
      "muninn_http_request_duration_seconds_sum{{{search}}}"
    )) > 0.0
  );
  assert_eq!(get("muninn_http_requests_in_flight"), 1.0);

  let c = "collection=\"docs\"";
  assert_eq!(get("muninn_collections"), 1.0);
  assert_eq!(get("muninn_collections_unavailable"), 0.0);
  assert_eq!(get(&format!("muninn_collection_documents{{{c}}}")), 4.0);
  assert_eq!(
    get(&format!("muninn_collection_deleted_documents{{{c}}}")),
    1.0
  );
  assert_eq!(get(&format!("muninn_collection_segments{{{c}}}")), 1.0);
  assert_eq!(get(&format!("muninn_collection_writable{{{c}}}")), 1.0);
  assert!(get(&format!("muninn_collection_segment_bytes{{{c}}}")) > 0.0);
  assert!(get(&format!("muninn_collection_wal_bytes{{{c}}}")) > 0.0);
  assert!(get(&format!("muninn_wal_appended_bytes_total{{{c}}}")) > 0.0);
  assert_eq!(
    get(&format!("muninn_flush_duration_seconds_count{{{c}}}")),
    1.0
  );
  assert!(get(&format!("muninn_flush_duration_seconds_sum{{{c}}}")) > 0.0);
  assert_eq!(get(&format!("muninn_flush_failures_total{{{c}}}")), 0.0);
  assert_eq!(
    get(&format!("muninn_compaction_duration_seconds_count{{{c}}}")),
    0.0
  );
  assert!(
    m.keys()
      .any(|k| k.starts_with("muninn_build_info{version="))
  );

  // The scrape itself is counted on the next one.
  let (_, _, text) = get_raw(&a, "/metrics", &[HOST]).await;
  let m = parse_metrics(&text);
  assert_eq!(
    m["muninn_http_requests_total{method=\"GET\",route=\"/metrics\",code=\"200\"}"],
    1.0
  );
}

#[tokio::test]
async fn metrics_need_the_api_key_like_everything_else() {
  let dir = TestDir::new("metrics-auth");
  let cfg = ServerConfig::default().api_key(Some("s3cret".into()));
  let a = app(dir.path(), cfg);
  assert_eq!(get_raw(&a, "/metrics", &[HOST]).await.0, 401);
  let auth = ("authorization", "Bearer s3cret");
  let (status, _, text) = get_raw(&a, "/metrics", &[HOST, auth]).await;
  assert_eq!(status, 200);
  let m = parse_metrics(&text);
  assert_eq!(
    m["muninn_http_requests_total{method=\"GET\",route=\"/metrics\",code=\"401\"}"],
    1.0
  );
  // Host checks apply as well.
  let r = get_raw(&a, "/metrics", &[("host", "evil.example"), auth]).await;
  assert_eq!(r.0, 403);
}

#[tokio::test]
async fn backups_over_http_are_off_unless_a_backup_dir_is_set() {
  let dir = TestDir::new("backup-off");
  let a = app(dir.path(), ServerConfig::default());
  let m = assert_error(
    &call(&a, "POST", "/v1/backup", r#"{"path": "x"}"#).await,
    403,
    "forbidden",
  );
  assert!(m.contains("--backup-dir"), "{m}");
}

#[tokio::test]
async fn backup_endpoint_writes_restorable_backups_inside_the_backup_dir() {
  let dir = TestDir::new("backup-http");
  let base = dir.path().join("backups");
  std::fs::create_dir(&base).unwrap();
  let cfg = ServerConfig::default().backup_dir(Some(base.clone()));
  let a = app(&dir.path().join("data"), cfg);
  assert_eq!(call(&a, "PUT", "/v1/collections/docs", SCHEMA).await.0, 201);
  let r = call(&a, "POST", "/v1/collections/docs/documents", docs(0, 30)).await;
  assert_eq!(r.0, 200);
  assert_eq!(
    call(&a, "POST", "/v1/collections/docs/flush", "").await.0,
    200
  );
  let r = call(&a, "POST", "/v1/collections/docs/documents", docs(30, 5)).await;
  assert_eq!(r.0, 200);

  let r = call(&a, "POST", "/v1/backup", r#"{"path": "nightly/b1"}"#).await;
  assert_eq!(r.0, 200, "{}", r.1);
  let b1 = base.join("nightly").join("b1");
  assert_eq!(r.1["path"], b1.to_str().unwrap());
  assert_eq!(r.1["collections"]["docs"]["segments"], 1);
  // Two batches: the write before the flush, and the one after.
  assert_eq!(r.1["collections"]["docs"]["last_lsn"], 2);
  assert_eq!(r.1["skipped"], json!({}));
  assert!(muninn::check(&b1).unwrap().is_ok());
  {
    let db = Database::open(&b1, settle()).unwrap();
    let c = db.collection("docs").unwrap();
    assert_eq!(c.stats().unwrap().live_docs, 35);
  }

  // Never into an existing backup, outside the directory, or upwards.
  let r = call(&a, "POST", "/v1/backup", r#"{"path": "nightly/b1"}"#).await;
  assert_error(&r, 409, "already_exists");
  let r = call(&a, "POST", "/v1/backup", r#"{"path": "../escape"}"#).await;
  assert_error(&r, 400, "invalid_argument");
  assert!(!dir.path().join("escape").exists());
  let outside = dir.path().join("outside");
  let body = json!({"path": outside}).to_string();
  assert_error(
    &call(&a, "POST", "/v1/backup", body).await,
    403,
    "forbidden",
  );
  assert!(!outside.exists());
  let body = json!({"path": base}).to_string();
  assert_error(
    &call(&a, "POST", "/v1/backup", body).await,
    403,
    "forbidden",
  );
  #[cfg(unix)]
  {
    std::fs::create_dir(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, base.join("link")).unwrap();
    let r = call(&a, "POST", "/v1/backup", r#"{"path": "link/b"}"#).await;
    assert_error(&r, 403, "forbidden");
    assert!(!outside.join("b").exists());
  }
  let r = call(
    &a,
    "POST",
    "/v1/backup",
    r#"{"path": "b", "collections": ["nope"]}"#,
  )
  .await;
  assert_error(&r, 404, "not_found");
  let r = call(&a, "POST", "/v1/backup", r#"{"path": "b", "copy": 1}"#).await;
  assert_error(&r, 400, "invalid_argument");
  let r =
    call(&a, "POST", "/v1/backup", r#"{"path": "b", "extra": true}"#).await;
  assert_error(&r, 400, "invalid_argument");

  // An absolute path inside the directory, with copies instead of links.
  let b2 = base.join("b2");
  let body =
    json!({"path": b2, "copy": true, "collections": ["docs"]}).to_string();
  let r = call(&a, "POST", "/v1/backup", body).await;
  assert_eq!(r.0, 200, "{}", r.1);
  assert_eq!(r.1["collections"]["docs"]["linked"], 0);

  let (_, _, text) = get_raw(&a, "/metrics", &[HOST]).await;
  let m = parse_metrics(&text);
  assert_eq!(m["muninn_backups_total{result=\"ok\"}"], 2.0);
  assert_eq!(m["muninn_backups_total{result=\"error\"}"], 2.0);
  assert!(m["muninn_backup_last_success_timestamp_seconds"] > 1.7e9);
}

fn muninn(args: &[&str]) -> Output {
  Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(args)
    .output()
    .unwrap()
}

fn text(o: &Output) -> String {
  format!(
    "stdout: {}\nstderr: {}",
    String::from_utf8_lossy(&o.stdout),
    String::from_utf8_lossy(&o.stderr)
  )
}

/// Writes the database of [`make_data`] into `MUNINN_OPS_MAKE_DATA`, in a
/// child process; does nothing in a normal test run.
#[test]
fn make_data_child() {
  if let Ok(dir) = std::env::var("MUNINN_OPS_MAKE_DATA") {
    write_data(Path::new(&dir));
  }
}

/// A database for the commands to work on, written by a child process
/// (this test binary again) rather than in this one. A child process
/// that another test of this binary starts meanwhile would hold a copy
/// of the lock file of a database opened here until it has started its
/// program, which the kernel finishes only after `spawn` returned (the
/// copy outlives the close for milliseconds under load), and the
/// commands run right after would find the database "already open". CI
/// hit that; a lock wait would not help commands without one (`backup`,
/// `check`, `restore`).
fn make_data(dir: &Path) {
  let o = Command::new(std::env::current_exe().unwrap())
    .args(["--exact", "make_data_child", "--test-threads=1"])
    .env("MUNINN_OPS_MAKE_DATA", dir)
    .output()
    .unwrap();
  assert!(o.status.success(), "{}", text(&o));
}

fn write_data(dir: &Path) {
  let db = Database::open(dir, Options::default()).unwrap();
  let c = db.create_collection("docs", Schema::text(["t"])).unwrap();
  let docs: Vec<Document> = (0..50u64)
    .map(|i| Document::new(i).text("t", format!("doc {i}")))
    .collect();
  c.upsert(&docs).unwrap();
  c.flush().unwrap();
  c.upsert(&[Document::new(1000u64).text("t", "in the log only")])
    .unwrap();
  c.delete(&[Id::U64(0)]).unwrap();
}

/// `backup`, `check` and `restore` on a directory no server runs on.
#[test]
fn backup_check_and_restore_commands() {
  let dir = TestDir::new("cli-backup");
  let p = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
  make_data(Path::new(&p("data")));

  let o = muninn(&["backup", "--data", &p("data"), "--to", &p("bk")]);
  assert!(o.status.success(), "{}", text(&o));
  let out = String::from_utf8_lossy(&o.stdout);
  assert!(out.contains("backed up 1 collection(s)"), "{out}");
  assert!(out.contains("docs: up to write"), "{out}");

  let o = muninn(&["check", "--data", &p("bk")]);
  assert_eq!(o.status.code(), Some(0), "{}", text(&o));
  assert!(String::from_utf8_lossy(&o.stdout).contains("no problems"));
  let o = muninn(&["check", "--data", &p("bk"), "--json"]);
  let v: Value = serde_json::from_slice(&o.stdout).unwrap();
  assert_eq!(v["ok"], true);
  // The delete is still only in the log.
  assert_eq!(v["collections"][0]["documents"], 50);
  assert_eq!(v["collections"][0]["log_records"], 2);

  let o = muninn(&["restore", "--from", &p("bk"), "--data", &p("restored")]);
  assert!(o.status.success(), "{}", text(&o));
  let o = muninn(&["stats", "--data", &p("restored")]);
  let v: Value = serde_json::from_slice(&o.stdout).unwrap();
  assert_eq!(v["collections"]["docs"]["stats"]["live_docs"], 50, "{v}");

  // A damaged copy (copied, so the damage stays out of the source).
  let o =
    muninn(&["backup", "--data", &p("data"), "--to", &p("bad"), "--copy"]);
  assert!(o.status.success(), "{}", text(&o));
  let docs = std::fs::read_dir(Path::new(&p("bad")).join("collections/docs"))
    .unwrap()
    .map(|e| e.unwrap().path())
    .find(|f| f.extension().is_some_and(|e| e == "docs"))
    .unwrap();
  let mut b = std::fs::read(&docs).unwrap();
  let mid = b.len() / 2;
  b[mid] ^= 0xff;
  std::fs::write(&docs, b).unwrap();
  let o = muninn(&["check", "--data", &p("bad")]);
  assert_eq!(o.status.code(), Some(1), "{}", text(&o));
  let out = String::from_utf8_lossy(&o.stdout);
  assert!(out.contains("PROBLEM") && out.contains("checksum"), "{out}");
  let o = muninn(&["restore", "--from", &p("bad"), "--data", &p("r2")]);
  assert!(!o.status.success());
  assert!(String::from_utf8_lossy(&o.stderr).contains("failed verification"));
  assert!(!Path::new(&p("r2")).exists());
  assert!(muninn::check(p("data")).unwrap().is_ok(), "source damaged");

  // Errors: missing directory (2), backup into a non-empty target.
  let o = muninn(&["check", "--data", &p("absent")]);
  assert_eq!(o.status.code(), Some(2), "{}", text(&o));
  let o = muninn(&["backup", "--data", &p("data"), "--to", &p("bk")]);
  assert!(!o.status.success());
  assert!(
    String::from_utf8_lossy(&o.stderr).contains("not empty"),
    "{}",
    text(&o)
  );
  let o = muninn(&["backup", "--data", &p("absent"), "--to", &p("x")]);
  assert!(!o.status.success());
  assert!(!Path::new(&p("absent")).exists());
}

/// `muninn backup --data DIR` while a server runs on DIR: the command
/// asks the server, which writes the backup into its backup directory.
#[cfg(unix)]
#[test]
fn backup_command_goes_through_a_running_server() {
  use std::io::{BufRead, BufReader};
  use std::net::SocketAddr;
  use std::process::Stdio;

  let dir = TestDir::new("cli-backup-serve");
  let p = |n: &str| dir.path().join(n).to_str().unwrap().to_string();
  make_data(Path::new(&p("data")));
  let mut child = Server(Some(
    Command::new(env!("CARGO_BIN_EXE_muninn"))
      .args(["serve", "--data", &p("data"), "--addr", "127.0.0.1:0"])
      .args(["--backup-dir", &p("backups")])
      .env("MUNINN_API_KEY", "k3y")
      .stderr(Stdio::piped())
      .spawn()
      .unwrap(),
  ));
  let mut lines = BufReader::new(child.get().stderr.take().unwrap()).lines();
  let addr: SocketAddr = loop {
    let line = lines.next().expect("server exited early").unwrap();
    if let Some((_, a)) = line.split_once("listening on http://") {
      break a.trim().parse().unwrap();
    }
  };
  let log = std::thread::spawn(move || {
    lines.map(|l| l.unwrap()).collect::<Vec<_>>().join("\n")
  });
  let url = format!("http://{addr}");
  let backup = |to: &str, key: &str| {
    Command::new(env!("CARGO_BIN_EXE_muninn"))
      .args(["backup", "--data", &p("data"), "--server", &url, "--to", to])
      .env("MUNINN_API_KEY", key)
      .output()
      .unwrap()
  };
  let b1 = Path::new(&p("backups")).join("b1");
  let o = backup(b1.to_str().unwrap(), "k3y");
  assert!(o.status.success(), "{}", text(&o));
  assert!(String::from_utf8_lossy(&o.stderr).contains("asking the server"));
  assert!(
    String::from_utf8_lossy(&o.stdout).contains("backed up 1 collection(s)")
  );
  let o = backup(&p("elsewhere"), "k3y");
  assert!(!o.status.success());
  let err = String::from_utf8_lossy(&o.stderr);
  assert!(err.contains("refused the backup (403)"), "{err}");
  let o = backup(&p("backups/b2"), "wrong");
  assert!(
    String::from_utf8_lossy(&o.stderr).contains("(401)"),
    "{}",
    text(&o)
  );
  // Another database, in use here, while the server at --server serves
  // "data": the command must not back up the wrong one.
  make_data(Path::new(&p("other")));
  let other = Database::open(p("other"), Options::default()).unwrap();
  let o = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(["backup", "--data", &p("other"), "--server", &url])
    .args(["--to", &p("backups/b3")])
    .env("MUNINN_API_KEY", "k3y")
    .output()
    .unwrap();
  drop(other);
  assert!(!o.status.success(), "{}", text(&o));
  assert!(
    String::from_utf8_lossy(&o.stderr).contains("this server serves"),
    "{}",
    text(&o)
  );
  assert!(!Path::new(&p("backups/b3")).exists());

  let status = Command::new("kill")
    .args(["-TERM", &child.get().id().to_string()])
    .status()
    .unwrap();
  assert!(status.success());
  let exit = child.get().wait().unwrap();
  child.0 = None;
  let log = log.join().unwrap();
  assert!(exit.success(), "{exit:?}\n{log}");
  assert!(
    log.contains("backup of 1 collection(s) written to"),
    "{log}"
  );
  let r = muninn::check(&b1).unwrap();
  assert!(r.is_ok(), "{:?}", r.all_problems());
  let db = Database::open(&b1, settle()).unwrap();
  assert_eq!(
    db.collection("docs").unwrap().stats().unwrap().live_docs,
    50
  );
}

/// Every file under `dir` with its contents.
fn tree(dir: &Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
  let mut out = BTreeMap::new();
  let mut stack = vec![dir.to_path_buf()];
  while let Some(d) = stack.pop() {
    for e in std::fs::read_dir(&d).unwrap() {
      let e = e.unwrap();
      if e.file_type().unwrap().is_dir() {
        stack.push(e.path());
      } else {
        out.insert(e.path(), std::fs::read(e.path()).unwrap());
      }
    }
  }
  out
}

/// `muninn backup --data` on a stopped database writes nothing to it,
/// not even where opening would repair (a torn last log record).
#[test]
fn offline_backup_command_leaves_the_source_byte_identical() {
  let dir = TestDir::new("cli-backup-readonly");
  let data = dir.path().join("data");
  make_data(&data);
  let wal = data.join("collections").join("docs").join("wal");
  let mut logs: Vec<_> = std::fs::read_dir(&wal)
    .unwrap()
    .map(|e| e.unwrap().path())
    .collect();
  logs.sort();
  let last = logs.pop().unwrap();
  let f = std::fs::OpenOptions::new().write(true).open(&last).unwrap();
  f.set_len(f.metadata().unwrap().len() - 5).unwrap();
  drop(f);
  let before = tree(&data);
  let bk = dir.path().join("bk");
  let o = muninn(&[
    "backup",
    "--data",
    data.to_str().unwrap(),
    "--to",
    bk.to_str().unwrap(),
  ]);
  assert!(o.status.success(), "{}", text(&o));
  assert_eq!(tree(&data), before, "the backup command changed the source");
  let r = muninn::check(&bk).unwrap();
  assert!(r.is_ok(), "{:?}", r.all_problems());
}

#[tokio::test]
async fn backup_endpoint_checks_the_data_dir_and_odd_paths() {
  let dir = TestDir::new("backup-http-paths");
  let base = dir.path().join("backups");
  std::fs::create_dir(&base).unwrap();
  let data = dir.path().join("data");
  let cfg = ServerConfig::default().backup_dir(Some(base.clone()));
  let a = app(&data, cfg);
  assert_eq!(call(&a, "PUT", "/v1/collections/docs", SCHEMA).await.0, 201);

  // The caller names the data directory it means.
  let other = dir.path().join("other");
  std::fs::create_dir(&other).unwrap();
  let body = json!({"path": "b1", "data_dir": other}).to_string();
  let m = assert_error(
    &call(&a, "POST", "/v1/backup", body).await,
    400,
    "invalid_argument",
  );
  assert!(m.contains("this server serves"), "{m}");
  assert!(!base.join("b1").exists());
  let body = json!({"path": "b1", "data_dir": data}).to_string();
  let r = call(&a, "POST", "/v1/backup", body).await;
  assert_eq!(r.0, 200, "{}", r.1);
  // The directory as users write it (no Windows `\\?\` prefix), naming
  // the data directory.
  let reported = r.1["data_dir"].as_str().unwrap();
  assert!(!reported.starts_with(r"\\?\"), "{reported}");
  assert_eq!(
    std::fs::canonicalize(reported).unwrap(),
    std::fs::canonicalize(&data).unwrap()
  );

  // NUL, and a path naming an existing file: client errors, not 500.
  let r = call(&a, "POST", "/v1/backup", r#"{"path": "a\u0000b"}"#).await;
  assert_error(&r, 400, "invalid_argument");
  std::fs::write(base.join("file"), b"x").unwrap();
  let r = call(&a, "POST", "/v1/backup", r#"{"path": "file"}"#).await;
  assert_error(&r, 409, "already_exists");

  // An absolute path is judged by its text before the file system is
  // asked: a link outside pointing into the backup directory does not
  // make a path outside it acceptable.
  #[cfg(unix)]
  {
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    std::os::unix::fs::symlink(&base, elsewhere.join("in")).unwrap();
    let body = json!({"path": elsewhere.join("in").join("b2")}).to_string();
    assert_error(
      &call(&a, "POST", "/v1/backup", body).await,
      403,
      "forbidden",
    );
    assert!(!base.join("b2").exists());
  }
}

/// A server process, killed if the test fails before stopping it (so it
/// never outlives the test holding its output pipes). Only the Unix-only
/// server test uses it.
#[cfg(unix)]
struct Server(Option<std::process::Child>);

#[cfg(unix)]
impl Server {
  fn get(&mut self) -> &mut std::process::Child {
    self.0.as_mut().unwrap()
  }
}

#[cfg(unix)]
impl Drop for Server {
  fn drop(&mut self) {
    if let Some(c) = self.0.as_mut() {
      let _ = c.kill();
      let _ = c.wait();
    }
  }
}
