//! What a large `/mcp` request costs in memory, against the same data
//! sent to `/v1`: the request limits count raw body bytes, so a tool call
//! must not take many times its body while it is parsed. Measured with a
//! counting allocator (this file is its own test binary, with a single
//! test, so nothing else allocates meanwhile).

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::TestDir;
use muninn::{Database, Options};
use muninn_server::{AppState, McpMode, ServerConfig};
use serde_json::Value;
use tower::ServiceExt;

/// Bytes allocated now, and the most since the last reset.
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

fn grew(by: usize) {
  let now = CURRENT.fetch_add(by, Ordering::Relaxed) + by;
  PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every method forwards to the system allocator with the same
// arguments and only adds bookkeeping, so the GlobalAlloc contract the
// caller upholds for us is the one the system allocator needs.
unsafe impl GlobalAlloc for Counting {
  unsafe fn alloc(&self, l: Layout) -> *mut u8 {
    // SAFETY: `l` comes from the caller, as GlobalAlloc::alloc requires.
    let p = unsafe { System.alloc(l) };
    if !p.is_null() {
      grew(l.size());
    }
    p
  }

  unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
    // SAFETY: `p` was allocated by `System` (through this allocator)
    // with layout `l`, as the caller guarantees.
    unsafe { System.dealloc(p, l) };
    CURRENT.fetch_sub(l.size(), Ordering::Relaxed);
  }

  unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
    // SAFETY: as for `dealloc`, and `n` is valid for `l`'s alignment, as
    // the caller guarantees.
    let q = unsafe { System.realloc(p, l, n) };
    if !q.is_null() {
      if n > l.size() {
        grew(n - l.size());
      } else {
        CURRENT.fetch_sub(l.size() - n, Ordering::Relaxed);
      }
    }
    q
  }
}

#[global_allocator]
static ALLOC: Counting = Counting;

async fn post(app: &Router, uri: &str, body: String) -> (StatusCode, Value) {
  let req = Request::builder()
    .method("POST")
    .uri(uri)
    .header("host", "127.0.0.1:7700")
    .header("content-type", "application/json")
    .body(Body::from(body))
    .unwrap();
  let resp = app.clone().oneshot(req).await.unwrap();
  let status = resp.status();
  let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  (status, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

/// The most bytes allocated at once while `body` is answered, beyond
/// what was allocated before (the body itself already is).
async fn peak(app: &Router, uri: &str, body: String) -> (usize, Value) {
  let base = CURRENT.load(Ordering::Relaxed);
  PEAK.store(base, Ordering::Relaxed);
  let (_, v) = post(app, uri, body).await;
  (PEAK.load(Ordering::Relaxed).saturating_sub(base), v)
}

/// `[0,0,...]` with `n` numbers: 2 bytes of JSON each, 4 as `f32`s.
fn zeros(n: usize) -> String {
  let mut s = String::with_capacity(2 * n + 2);
  s.push('[');
  for i in 0..n {
    if i > 0 {
      s.push(',');
    }
    s.push('0');
  }
  s.push(']');
  s
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn large_mcp_requests_cost_what_v1_requests_cost() {
  let dir = TestDir::new("mcp-memory");
  let db = Database::open(
    dir.path(),
    Options::default()
      .auto_compact(false)
      .lock_timeout(Duration::from_secs(10)),
  )
  .unwrap();
  let schema = muninn::Schema::vector(muninn::VectorField::flat(
    3,
    muninn::Metric::Cosine,
  ));
  db.create_collection("docs", schema).unwrap();
  let app = muninn_server::router(AppState::new(
    Arc::new(db),
    ServerConfig::default().mcp(McpMode::ReadWrite),
  ));
  // About 4 MiB of JSON: a vector the collection refuses (wrong
  // dimension), so only parsing is measured.
  let v = zeros(2_000_000);
  let v1_upsert = format!(r#"{{"documents":[{{"id":5,"vector":{v}}}]}}"#);
  let upsert = format!(
    r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":
    "upsert_documents","arguments":{{"collection":"docs","documents":
    [{{"id":5,"vector":{v}}}]}}}}}}"#
  );
  let search = format!(
    r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":
    "search_vector","arguments":{{"collection":"docs","vector":{v}}}}}}}"#
  );
  let body = upsert.len();
  // The HTTP API on the same vector (refused for its dimension too).
  let mut v1 = Vec::new();
  for (uri, b) in [
    ("/v1/collections/docs/documents", v1_upsert),
    (
      "/v1/collections/docs/search",
      format!(r#"{{"vector":{v}}}"#),
    ),
  ] {
    let (p, r) = peak(&app, uri, b).await;
    assert!(r.to_string().contains("dimension"), "{r}");
    v1.push(p);
  }
  let mib = |b: usize| b as f64 / f64::from(1 << 20);
  for (what, b, v1_peak) in [
    ("upsert", upsert.clone(), v1[0]),
    ("search", search, v1[1]),
    ("batch of one upsert", format!("[{upsert}]"), v1[0]),
  ] {
    let (p, v) = peak(&app, "/mcp", b).await;
    let refused = v.to_string();
    assert!(refused.contains("dimension"), "{what}: {refused}");
    println!(
      "{what}: body {:.1} MiB, peak {:.1} MiB (/v1: {:.1} MiB)",
      mib(body),
      mib(p),
      mib(v1_peak)
    );
    // Parsing the vector takes twice its JSON, as in /v1; a tree of JSON
    // values took over thirty times.
    assert!(
      p <= v1_peak + v1_peak / 4 + (1 << 20) && p <= 4 * body,
      "{what}: peak {:.1} MiB for a {:.1} MiB body (/v1: {:.1} MiB)",
      mib(p),
      mib(body),
      mib(v1_peak)
    );
  }
}
