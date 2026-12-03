//! MCP messages, sent in process through the real router to `/mcp` with
//! an access file: JSON-RPC parsing (single messages and batches), both
//! protocol eras (the `initialize` handshake and per-request `_meta` with
//! its HTTP headers), and every tool with fuzzed arguments.
//!
//! The first byte chooses the request around the body: the
//! `MCP-Protocol-Version` header (none, 2025-03-26, 2025-06-18 or
//! 2026-07-28), the caller (a reader or a writer of every collection),
//! the read-only request header, and whether the harness dresses the
//! body as a 2026-07-28 request (adds `_meta` and the matching
//! `Mcp-Method` and `Mcp-Name` headers, so fuzzed arguments get past the
//! version checks to the tools).
//!
//! Besides "no panic": never a 500, every answer is JSON (a JSON-RPC
//! message, or the API's error body), and a reader's call never changes
//! the database.

use std::sync::{Arc, OnceLock};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{HeaderValue, Request, StatusCode};
use muninn::{Database, Id};
use muninn_server::{Access, AppState, McpMode, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::engine::{collections, doc, options};
use crate::util::{ok, scratch_dir};

const MODERN: &str = "2026-07-28";

/// Keys `reader` (read) and `writer` (write), both on every collection:
/// the SHA-256 of "reader-key" and "writer-key".
fn access_file() -> String {
  let entry = |name: &str, role: &str| {
    let d = ring::digest::digest(
      &ring::digest::SHA256,
      format!("{name}-key").as_bytes(),
    );
    let hex: String = d.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    format!("[[key]]\nname = \"{name}\"\nrole = \"{role}\"\nsha256 = \"{hex}\"\n")
  };
  entry("reader", "read") + &entry("writer", "write")
}

struct Env {
  rt: tokio::runtime::Runtime,
  app: Router,
  db: Arc<Database>,
}

fn env() -> &'static Env {
  static E: OnceLock<Env> = OnceLock::new();
  E.get_or_init(|| {
    let dir = scratch_dir("mcp");
    let db = Arc::new(ok(|| Database::open(&dir, options())));
    for (name, schema, string_ids) in collections() {
      let c = ok(|| db.create_collection(name, schema.clone()));
      let docs: Vec<_> = (0..20u64)
        .map(|i| {
          let id = if string_ids {
            Id::from(format!("doc-{i}"))
          } else {
            Id::from(i)
          };
          doc(&schema, id, i)
        })
        .collect();
      ok(|| c.upsert(&docs));
    }
    let access = Access::from_toml(&access_file()).unwrap();
    let app = muninn_server::router(AppState::new(
      db.clone(),
      ServerConfig::default()
        .access(Some(access))
        .mcp(McpMode::ReadWrite)
        .body_limit(1 << 20),
    ));
    let rt = tokio::runtime::Builder::new_current_thread()
      .enable_all()
      .build()
      .unwrap();
    Env { rt, app, db }
  })
}

/// Every collection's last write, to tell whether a call wrote.
fn last_writes(db: &Database) -> Vec<u64> {
  collections()
    .iter()
    .map(|(name, _, _)| {
      db.collection(name)
        .and_then(|c| c.stats_without_residency())
        .map_or(0, |s| s.last_lsn)
    })
    .collect()
}

/// Dresses `body` as a 2026-07-28 request: `_meta` in its params, and the
/// `Mcp-Method` and `Mcp-Name` headers it needs.
fn modern(body: &[u8]) -> Option<(Vec<u8>, Option<String>, Option<String>)> {
  let Ok(Value::Object(mut m)) = serde_json::from_slice::<Value>(body) else {
    return None;
  };
  let method = m.get("method").and_then(Value::as_str).map(String::from);
  let params = m.entry("params").or_insert_with(|| json!({}));
  let name = params.get("name").and_then(Value::as_str).map(String::from);
  if let Value::Object(p) = params {
    p.insert(
      "_meta".into(),
      json!({
        "io.modelcontextprotocol/protocolVersion": MODERN,
        "io.modelcontextprotocol/clientCapabilities": {},
      }),
    );
  }
  Some((serde_json::to_vec(&m).ok()?, method, name))
}

/// Runs one case.
pub fn mcp(data: &[u8]) {
  let Some((&sel, body)) = data.split_first() else {
    return;
  };
  let e = env();
  let mut version = match sel & 3 {
    0 => None,
    1 => Some("2025-03-26"),
    2 => Some("2025-06-18"),
    _ => Some(MODERN),
  };
  let writer = sel & 4 != 0;
  let read_only = sel & 8 != 0;
  let mut body = body.to_vec();
  let mut method = None;
  let mut name = None;
  if sel & 16 != 0
    && let Some((b, m, n)) = modern(&body)
  {
    body = b;
    method = m;
    name = n;
    version = Some(MODERN);
  }
  let mut req = Request::builder()
    .method("POST")
    .uri("/mcp")
    .header("host", "127.0.0.1:7700")
    .header("content-type", "application/json")
    .header(
      "authorization",
      if writer {
        "Bearer writer-key"
      } else {
        "Bearer reader-key"
      },
    );
  if let Some(v) = version {
    req = req.header("mcp-protocol-version", v);
  }
  if read_only {
    req = req.header("muninn-mcp-read-only", "true");
  }
  // Values that cannot be headers are left out (the server then refuses
  // the request for the missing header).
  for (h, v) in [("mcp-method", method), ("mcp-name", name)] {
    if let Some(v) = v.and_then(|v| HeaderValue::from_str(&v).ok()) {
      req = req.header(h, v);
    }
  }
  let req = req.body(Body::from(body)).unwrap();
  let before = (!writer).then(|| last_writes(&e.db));
  let (status, bytes) = e.rt.block_on(async {
    let resp = e.app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
      .await
      .unwrap();
    (status, b)
  });
  check(status, &bytes);
  if let Some(before) = before {
    assert_eq!(before, last_writes(&e.db), "a reader's call wrote");
  }
}

fn check(status: StatusCode, body: &Bytes) {
  // An interrupted system call (libFuzzer's alarm signal) is the
  // environment, not the request.
  let eintr = String::from_utf8_lossy(body).contains("os error 4");
  assert!(
    status != StatusCode::INTERNAL_SERVER_ERROR || eintr,
    "500: {}",
    String::from_utf8_lossy(body)
  );
  if body.is_empty() {
    assert_eq!(status, StatusCode::ACCEPTED, "an empty answer that is not 202");
    return;
  }
  let v: Value = serde_json::from_slice(body)
    .unwrap_or_else(|e| panic!("response is not JSON: {e}"));
  let rpc = |m: &Value| m["jsonrpc"] == "2.0";
  match &v {
    Value::Array(a) => assert!(!a.is_empty() && a.iter().all(rpc), "{v}"),
    Value::Object(o) if o.contains_key("jsonrpc") => {
      assert!(o.contains_key("result") ^ o.contains_key("error"), "{v}");
    }
    // The API's own errors (body too large, wrong content type).
    Value::Object(o) => assert!(o.contains_key("error"), "{v}"),
    _ => panic!("unexpected answer {v}"),
  }
}

/// Starting inputs.
pub fn seeds() -> Vec<Vec<u8>> {
  let msg = |sel: u8, v: Value| {
    let mut b = vec![sel];
    b.extend_from_slice(v.to_string().as_bytes());
    b
  };
  let call = |name: &str, args: Value| {
    json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": name, "arguments": args}})
  };
  let modern = 16 | 4;
  vec![
    msg(
      0,
      json!({"jsonrpc": "2.0", "id": 0, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "f", "version": "1"}}}),
    ),
    msg(2, json!({"jsonrpc": "2.0", "method": "notifications/initialized"})),
    msg(2, json!({"jsonrpc": "2.0", "id": "a", "method": "ping"})),
    msg(16, json!({"jsonrpc": "2.0", "id": 2, "method": "server/discover"})),
    msg(16, json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})),
    msg(
      1,
      json!([
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
      ]),
    ),
    msg(modern, call("list_collections", json!({}))),
    msg(
      modern,
      call(
        "search_text",
        json!({"collection": "hv", "query": "alpha bravo", "k": 5,
               "filter": {"and": [{"eq": {"lang": "en"}},
                                  {"range": {"year": {"gte": 2005}}}]},
               "fields": ["title"], "boost": {"title": 2}}),
      ),
    ),
    msg(
      modern,
      call(
        "search_vector",
        json!({"collection": "fb", "vector": [1, 0, -1, 0.5, 2], "k": 3,
               "ef": 20, "with_payload": false}),
      ),
    ),
    msg(
      modern,
      call("find_similar", json!({"collection": "hv", "id": 3, "k": 4})),
    ),
    msg(
      modern,
      call(
        "get_documents",
        json!({"collection": "fb", "ids": ["doc-1", "doc-99", 7],
               "with_vector": true}),
      ),
    ),
    msg(
      modern,
      call(
        "scan_documents",
        json!({"collection": "tx", "limit": 3,
               "filter": {"exists": "lang"}}),
      ),
    ),
    msg(
      modern,
      call(
        "upsert_documents",
        json!({"collection": "tx", "documents": [
          {"id": 100, "text": {"body": "new words"}, "payload": {"lang": "de"}}
        ]}),
      ),
    ),
    msg(
      modern,
      call("delete_documents", json!({"collection": "tx", "ids": [100, 1]})),
    ),
    // The same write as a reader, and with the read-only header.
    msg(
      16,
      call("delete_documents", json!({"collection": "tx", "ids": [2]})),
    ),
    msg(
      modern | 8,
      call("delete_documents", json!({"collection": "tx", "ids": [2]})),
    ),
    msg(3, json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})),
    msg(0, json!({"jsonrpc": "2.0", "id": null, "method": "x"})),
  ]
}
