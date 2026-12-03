//! The MCP endpoint `/mcp` through the real router, in process: off by
//! default, version negotiation in both protocol eras (`initialize` for
//! 2025-11-25, 2025-06-18 and 2025-03-26; per-request `_meta` and headers
//! for 2026-07-28), batches, the tools a caller's role allows, every
//! tool's results and errors, JSON-RPC errors, the OAuth metadata and
//! 401 challenge, the Origin check and the request limits. HTTPS, the
//! stdio transport and the audit log are in `tests/mcp_stdio.rs`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use common::TestDir;
use muninn::{Database, Options};
use muninn_server::{Access, AppState, McpMode, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

const MODERN: &str = "2026-07-28";

/// Options of every database opened here (see `opts` in tests/tls.rs: a
/// child process started at the same moment may briefly hold the lock).
fn opts() -> Options {
  Options::default()
    .auto_compact(false)
    .lock_timeout(Duration::from_secs(10))
}

fn sha256_hex(s: &str) -> String {
  let d = ring::digest::digest(&ring::digest::SHA256, s.as_bytes());
  d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn key(name: &str, secret: &str, role: &str, collections: &str) -> String {
  format!(
    "[[key]]\nname = \"{name}\"\nrole = \"{role}\"\ncollections = \
     {collections}\nsha256 = \"{}\"\n\n",
    sha256_hex(secret)
  )
}

/// Keys: a reader and a writer of `docs`, an admin of everything.
fn keys() -> String {
  [
    key("reader", "k-reader", "read", r#"["docs"]"#),
    key("writer", "k-writer", "write", r#"["docs"]"#),
    key("admin", "k-admin", "admin", r#"["*"]"#),
  ]
  .concat()
}

const ISSUER: &str = "https://idp.example/app/";

/// An identity provider with a key given in the file (RFC 8037 A.1).
fn oidc() -> String {
  format!(
    "[[oidc]]\nissuer = \"{ISSUER}\"\naudience = \"muninn\"\njwks = \
     '{{\"keys\": [{{\"kty\": \"OKP\", \"crv\": \"Ed25519\", \"kid\": \"k\", \
     \"x\": \"11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo\"}}]}}'\n\
     [[oidc.rule]]\nclaim = \"groups\"\nvalue = \"admins\"\nrole = \
     \"admin\"\n\n"
  )
}

/// A database with `docs` (3-dimensional vectors, a text field `title`,
/// filterable `lang` and `year`, five documents) and `private` (text
/// only, one document).
fn database(dir: &TestDir) -> Arc<Database> {
  let db = Database::open(dir.path(), opts()).unwrap();
  let mut schema = muninn::Schema::vector(muninn::VectorField::flat(
    3,
    muninn::Metric::Cosine,
  ))
  .text_fields(["title", "body"]);
  schema.filterable = vec![
    muninn::FieldSpec::keyword("lang"),
    muninn::FieldSpec::new("year", muninn::FieldKind::Integer),
  ];
  let c = db.create_collection("docs", schema).unwrap();
  let docs = [
    (1, [1.0, 0.0, 0.0], "red fox", "the quick fox", "en", 2020),
    (
      2,
      [0.9, 0.1, 0.0],
      "roter fuchs",
      "der schnelle fuchs",
      "de",
      2021,
    ),
    (
      3,
      [0.0, 1.0, 0.0],
      "green frog",
      "a fox watches a frog",
      "en",
      2022,
    ),
    (4, [0.0, 0.0, 1.0], "blue whale", "big and blue", "en", 2023),
    (5, [0.5, 0.5, 0.0], "fox and frog", "friends", "en", 2024),
  ];
  let docs: Vec<muninn::Document> = docs
    .iter()
    .map(|(id, v, t, b, lang, year)| {
      muninn::Document::new(*id as u64)
        .vector(v.to_vec())
        .text("title", *t)
        .text("body", *b)
        .payload(json!({"lang": lang, "year": year}))
    })
    .collect();
  c.upsert(&docs).unwrap();
  let p = db
    .create_collection("private", muninn::Schema::text(["t"]))
    .unwrap();
  p.upsert(&[muninn::Document::new("s").text("t", "secret fox")])
    .unwrap();
  Arc::new(db)
}

fn app(db: &Arc<Database>, cfg: ServerConfig) -> Router {
  muninn_server::router(AppState::new(db.clone(), cfg))
}

/// A server with MCP (`mode`) and the access file `keys()` plus `extra`.
fn secured(db: &Arc<Database>, mode: McpMode, extra: &str) -> Router {
  let access = Access::from_toml(&(keys() + extra)).unwrap();
  app(db, ServerConfig::default().access(Some(access)).mcp(mode))
}

struct Resp {
  status: StatusCode,
  body: Value,
  headers: HeaderMap,
}

/// POSTs `body` to `uri` with Host 127.0.0.1, JSON content type and
/// `headers`.
async fn post_to(
  app: &Router,
  uri: &str,
  headers: &[(&str, &str)],
  body: impl Into<String>,
) -> Resp {
  send(app, "POST", uri, headers, body.into()).await
}

async fn send(
  app: &Router,
  method: &str,
  uri: &str,
  headers: &[(&str, &str)],
  body: String,
) -> Resp {
  let mut req = Request::builder().method(method).uri(uri);
  if !headers.iter().any(|(k, _)| *k == "host") {
    req = req.header("host", "127.0.0.1:7700");
  }
  if !headers.iter().any(|(k, _)| *k == "content-type") {
    req = req.header("content-type", "application/json");
  }
  for (k, v) in headers {
    req = req.header(*k, *v);
  }
  let resp = app
    .clone()
    .oneshot(req.body(Body::from(body)).unwrap())
    .await
    .unwrap();
  let status = resp.status();
  let headers = resp.headers().clone();
  let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  let body = if bytes.is_empty() {
    Value::Null
  } else {
    serde_json::from_slice(&bytes).unwrap_or_else(|_| {
      Value::String(String::from_utf8_lossy(&bytes).into_owned())
    })
  };
  Resp {
    status,
    body,
    headers,
  }
}

async fn post(app: &Router, headers: &[(&str, &str)], body: Value) -> Resp {
  post_to(app, "/mcp", headers, body.to_string()).await
}

/// A legacy (pre-2026) request.
fn legacy(id: u64, method: &str, params: Value) -> Value {
  json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// A 2026-07-28 request: `_meta` in the params.
fn modern(id: u64, method: &str, mut params: Value) -> Value {
  params["_meta"] = json!({
    "io.modelcontextprotocol/protocolVersion": MODERN,
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "1"},
  });
  json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// The headers of a 2026-07-28 request for `method` (and tool `name`).
fn modern_headers<'a>(
  method: &'a str,
  name: Option<&'a str>,
) -> Vec<(&'a str, &'a str)> {
  let mut h = vec![
    ("mcp-protocol-version", MODERN),
    ("mcp-method", method),
    ("accept", "application/json, text/event-stream"),
  ];
  if let Some(n) = name {
    h.push(("mcp-name", n));
  }
  h
}

/// Calls tool `name` the 2026-07-28 way as `auth` (an `Authorization`
/// value, or none); returns the response.
async fn call_tool(
  app: &Router,
  auth: Option<&str>,
  name: &str,
  args: Value,
) -> Resp {
  let mut h = modern_headers("tools/call", Some(name));
  if let Some(a) = auth {
    h.push(("authorization", a));
  }
  let body = modern(9, "tools/call", json!({"name": name, "arguments": args}));
  post(app, &h, body).await
}

/// A successful tool result's JSON (the text content, parsed).
fn tool_ok(r: &Resp) -> Value {
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
  let res = &r.body["result"];
  assert_eq!(res["isError"], false, "{}", r.body);
  assert_eq!(res["resultType"], "complete", "{}", r.body);
  serde_json::from_str(res["content"][0]["text"].as_str().unwrap()).unwrap()
}

/// A failed tool result's message (`isError: true`).
fn tool_err(r: &Resp) -> String {
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
  let res = &r.body["result"];
  assert_eq!(res["isError"], true, "{}", r.body);
  res["content"][0]["text"].as_str().unwrap().to_string()
}

/// A JSON-RPC error's code and message.
fn rpc_err(r: &Resp) -> (i64, String) {
  let e = &r.body["error"];
  assert!(e.is_object(), "not an error: {}", r.body);
  (
    e["code"].as_i64().unwrap(),
    e["message"].as_str().unwrap().to_string(),
  )
}

fn ids(hits: &Value) -> Vec<Value> {
  hits
    .as_array()
    .unwrap()
    .iter()
    .map(|h| h["id"].clone())
    .collect()
}

fn tool_names(r: &Resp) -> Vec<String> {
  r.body["result"]["tools"]
    .as_array()
    .unwrap_or_else(|| panic!("no tools: {}", r.body))
    .iter()
    .map(|t| t["name"].as_str().unwrap().to_string())
    .collect()
}

const READ_TOOLS: [&str; 6] = [
  "list_collections",
  "search_text",
  "search_vector",
  "find_similar",
  "get_documents",
  "scan_documents",
];
const WRITE_TOOLS: [&str; 2] = ["upsert_documents", "delete_documents"];

#[tokio::test]
async fn mcp_is_off_by_default() {
  let dir = TestDir::new("mcp-off");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default());
  let r = post(&a, &[], legacy(1, "ping", json!({}))).await;
  assert_eq!(r.status, StatusCode::NOT_FOUND, "{}", r.body);
  assert!(
    r.body["error"]["message"]
      .as_str()
      .unwrap()
      .contains("no such route")
  );
  let r = send(
    &a,
    "GET",
    "/.well-known/oauth-protected-resource",
    &[],
    String::new(),
  )
  .await;
  assert_eq!(r.status, StatusCode::NOT_FOUND);
  // Turned on, the same request is answered.
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let r = post(&a, &[], legacy(1, "ping", json!({}))).await;
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
  assert_eq!(r.body, json!({"jsonrpc": "2.0", "id": 1, "result": {}}));
}

#[tokio::test]
async fn legacy_clients_negotiate_with_initialize() {
  let dir = TestDir::new("mcp-init");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let init = |v: &str| {
    legacy(
      1,
      "initialize",
      json!({"protocolVersion": v, "capabilities": {},
             "clientInfo": {"name": "t", "version": "1"}}),
    )
  };
  // Supported versions are answered with themselves, others with the
  // newest legacy version.
  for (asked, got) in [
    ("2025-11-25", "2025-11-25"),
    ("2025-06-18", "2025-06-18"),
    ("2025-03-26", "2025-03-26"),
    ("2024-11-05", "2025-11-25"),
    ("2030-01-01", "2025-11-25"),
  ] {
    let r = post(&a, &[], init(asked)).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    let res = &r.body["result"];
    assert_eq!(res["protocolVersion"], got, "asked {asked}: {}", r.body);
    assert_eq!(res["serverInfo"]["name"], "muninn");
    assert_eq!(res["capabilities"]["tools"]["listChanged"], false);
    assert!(
      res["instructions"]
        .as_str()
        .unwrap()
        .contains("list_collections")
    );
    // Legacy results carry no 2026 fields, and no session is issued.
    assert!(res.get("resultType").is_none(), "{res}");
    assert!(r.headers.get("mcp-session-id").is_none());
  }
  let r = post(&a, &[], legacy(1, "initialize", json!({}))).await;
  assert_eq!(rpc_err(&r).0, -32602, "{}", r.body);
  // The initialized notification: 202, no body.
  let n = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
  let r = post(&a, &[], n).await;
  assert_eq!(r.status, StatusCode::ACCEPTED);
  assert_eq!(r.body, Value::Null);
  // Later requests name the negotiated version in the header.
  for v in ["2025-11-25", "2025-06-18", "2025-03-26"] {
    let h = [("mcp-protocol-version", v)];
    let r = post(&a, &h, legacy(2, "ping", json!({}))).await;
    assert_eq!(r.body["result"], json!({}), "{v}: {}", r.body);
    let r = post(&a, &h, legacy(3, "tools/list", json!({}))).await;
    assert_eq!(tool_names(&r).len(), 8, "{v}");
  }
}

#[tokio::test]
async fn modern_requests_carry_their_version() {
  let dir = TestDir::new("mcp-modern");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let r = post(
    &a,
    &modern_headers("server/discover", None),
    modern(1, "server/discover", json!({})),
  )
  .await;
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
  let res = &r.body["result"];
  assert_eq!(
    res["supportedVersions"],
    json!([MODERN, "2025-11-25", "2025-06-18", "2025-03-26"])
  );
  assert_eq!(res["resultType"], "complete");
  assert_eq!(res["capabilities"]["tools"]["listChanged"], false);
  assert_eq!(
    res["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
    "muninn"
  );
  assert_eq!(res["cacheScope"], "public");
  assert!(res["ttlMs"].as_u64().is_some());
  // tools/list: cacheable too.
  let r = post(
    &a,
    &modern_headers("tools/list", None),
    modern(2, "tools/list", json!({})),
  )
  .await;
  assert_eq!(r.body["result"]["resultType"], "complete");
  assert!(r.body["result"]["ttlMs"].as_u64().is_some());
  // The tools offered depend on the request (role, read-only header):
  // never for shared caches, also on a server without credentials.
  assert_eq!(r.body["result"]["cacheScope"], "private", "{}", r.body);
  // An unsupported version: 400 with the supported ones.
  let mut body = modern(3, "tools/list", json!({}));
  body["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] =
    json!("2099-01-01");
  let h = [
    ("mcp-protocol-version", "2099-01-01"),
    ("mcp-method", "tools/list"),
  ];
  let r = post(&a, &h, body).await;
  assert_eq!(r.status, StatusCode::BAD_REQUEST);
  assert_eq!(rpc_err(&r).0, -32022, "{}", r.body);
  assert_eq!(r.body["error"]["data"]["requested"], "2099-01-01");
  assert_eq!(r.body["error"]["data"]["supported"][0], MODERN);
  assert_eq!(r.body["id"], 3);
  // A version that is only legacy, in _meta: unsupported there.
  let mut body = modern(3, "tools/list", json!({}));
  body["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] =
    json!("2025-06-18");
  let h = [
    ("mcp-protocol-version", "2025-06-18"),
    ("mcp-method", "tools/list"),
  ];
  assert_eq!(rpc_err(&post(&a, &h, body).await).0, -32022);
  // Required _meta field missing: 400 invalid params.
  let mut body = modern(4, "tools/list", json!({}));
  body["params"]["_meta"]
    .as_object_mut()
    .unwrap()
    .remove("io.modelcontextprotocol/clientCapabilities");
  let r = post(&a, &modern_headers("tools/list", None), body).await;
  assert_eq!(r.status, StatusCode::BAD_REQUEST);
  assert_eq!(rpc_err(&r).0, -32602);
  // A 2026-07-28 header on a request without _meta.
  let r = post(
    &a,
    &modern_headers("tools/list", None),
    legacy(5, "tools/list", json!({})),
  )
  .await;
  assert_eq!(r.status, StatusCode::BAD_REQUEST);
  assert_eq!(rpc_err(&r).0, -32602);
  // Methods of the handshake era do not exist here: 404.
  for m in ["initialize", "ping", "resources/list"] {
    let r = post(&a, &modern_headers(m, None), modern(6, m, json!({}))).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND, "{m}");
    assert_eq!(rpc_err(&r).0, -32601, "{m}");
  }
}

#[tokio::test]
async fn http_headers_must_match_the_body() {
  let dir = TestDir::new("mcp-headers");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let list = || modern(1, "tools/list", json!({}));
  let check = |r: Resp, what: &str| {
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{what}: {}", r.body);
    let (code, message) = rpc_err(&r);
    assert_eq!(code, -32020, "{what}: {message}");
    message
  };
  let m = check(post(&a, &[("mcp-method", "tools/list")], list()).await, "v");
  assert!(m.contains("MCP-Protocol-Version"), "{m}");
  let h = [("mcp-protocol-version", MODERN)];
  let m = check(post(&a, &h, list()).await, "no method");
  assert!(m.contains("Mcp-Method"), "{m}");
  let h = [
    ("mcp-protocol-version", "2025-11-25"),
    ("mcp-method", "tools/list"),
  ];
  check(post(&a, &h, list()).await, "other version");
  let h = modern_headers("server/discover", None);
  check(post(&a, &h, list()).await, "other method");
  // tools/call needs Mcp-Name, equal to the tool's name.
  let call = || {
    modern(
      2,
      "tools/call",
      json!({"name": "list_collections", "arguments": {}}),
    )
  };
  let m = check(
    post(&a, &modern_headers("tools/call", None), call()).await,
    "no name",
  );
  assert!(m.contains("Mcp-Name"), "{m}");
  let h = modern_headers("tools/call", Some("search_text"));
  check(post(&a, &h, call()).await, "other name");
  // The name may come Base64-encoded.
  let h =
    modern_headers("tools/call", Some("=?base64?bGlzdF9jb2xsZWN0aW9ucw==?="));
  let r = post(&a, &h, call()).await;
  assert_eq!(r.body["result"]["isError"], false, "{}", r.body);
  let h = modern_headers("tools/call", Some("=?base64?!!!?="));
  check(post(&a, &h, call()).await, "bad base64");
  // Earlier versions do not need the mirrored headers, but when sent
  // they must match too: an intermediary may route or authorize by them.
  let delete = legacy(
    3,
    "tools/call",
    json!({"name": "delete_documents",
           "arguments": {"collection": "docs", "ids": [1]}}),
  );
  for h in [
    &[
      ("mcp-protocol-version", "2025-11-25"),
      ("mcp-method", "tools/list"),
    ][..],
    &[
      ("mcp-protocol-version", "2025-11-25"),
      ("mcp-method", "tools/call"),
      ("mcp-name", "search_text"),
    ][..],
    &[("mcp-name", "search_text")][..],
  ] {
    check(post(&a, h, delete.clone()).await, "legacy mismatch");
  }
  let docs = db.collection("docs").unwrap();
  assert!(docs.get(&1u64.into()).unwrap().is_some(), "deleted anyway");
  let h = [
    ("mcp-protocol-version", "2025-11-25"),
    ("mcp-method", "tools/call"),
    ("mcp-name", "list_collections"),
  ];
  let ok = legacy(4, "tools/call", json!({"name": "list_collections"}));
  let r = post(&a, &h, ok.clone()).await;
  assert_eq!(r.body["result"]["isError"], false, "{}", r.body);
  // A header sent twice is refused: the copies could be read apart.
  for dup in ["mcp-method", "mcp-name", "mcp-protocol-version"] {
    let mut h = h.to_vec();
    let v = h.iter().find(|(k, _)| *k == dup).unwrap().1;
    h.push((dup, v));
    let m = check(post(&a, &h, ok.clone()).await, dup);
    assert!(m.contains("more than once"), "{m}");
  }
  let h = [
    ("muninn-mcp-read-only", "true"),
    ("muninn-mcp-read-only", "false"),
  ];
  check(post(&a, &h, ok).await, "read-only twice");
}

#[tokio::test]
async fn the_version_header_of_legacy_requests_is_validated() {
  let dir = TestDir::new("mcp-version-header");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let h = [("mcp-protocol-version", "2024-01-01")];
  let r = post(&a, &h, legacy(1, "tools/list", json!({}))).await;
  assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.body);
  let (code, message) = rpc_err(&r);
  assert_eq!(code, -32022);
  assert!(message.contains("2025-06-18"), "{message}");
  let n = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
  assert_eq!(post(&a, &h, n).await.status, StatusCode::BAD_REQUEST);
  // Without the header: 2025-03-26, which lacked it.
  let r = post(&a, &[], legacy(2, "tools/list", json!({}))).await;
  assert_eq!(r.status, StatusCode::OK);
  assert_eq!(tool_names(&r).len(), 8);
}

#[tokio::test]
async fn batches_only_in_2025_03_26() {
  let dir = TestDir::new("mcp-batch");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let batch = json!([
    legacy(1, "ping", json!({})),
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    legacy(2, "tools/call", json!({"name": "list_collections"})),
  ]);
  for h in [&[][..], &[("mcp-protocol-version", "2025-03-26")][..]] {
    let r = post(&a, h, batch.clone()).await;
    assert_eq!(r.status, StatusCode::OK, "{}", r.body);
    let replies = r.body.as_array().unwrap();
    assert_eq!(replies.len(), 2, "{}", r.body);
    assert_eq!(replies[0]["id"], 1);
    assert_eq!(replies[1]["result"]["isError"], false);
  }
  for v in ["2025-06-18", "2025-11-25"] {
    let r = post(&a, &[("mcp-protocol-version", v)], batch.clone()).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{v}");
    let (code, message) = rpc_err(&r);
    assert_eq!(code, -32600);
    assert!(message.contains("2025-03-26"), "{message}");
  }
  let r = post(&a, &[], json!([])).await;
  assert_eq!((r.status, rpc_err(&r).0), (StatusCode::BAD_REQUEST, -32600));
  // initialize may not be batched; the rest still is answered.
  let r = post(
    &a,
    &[],
    json!([
      legacy(1, "initialize", json!({"protocolVersion": "2025-03-26"})),
      legacy(2, "ping", json!({})),
    ]),
  )
  .await;
  let replies = r.body.as_array().unwrap();
  assert_eq!(replies[0]["error"]["code"], -32600, "{}", r.body);
  assert_eq!(replies[1]["result"], json!({}));
  // Only notifications: 202.
  let r = post(
    &a,
    &[],
    json!([{"jsonrpc": "2.0", "method": "notifications/initialized"}]),
  )
  .await;
  assert_eq!(r.status, StatusCode::ACCEPTED);
  let too_many: Vec<Value> =
    (0..101).map(|i| legacy(i, "ping", json!({}))).collect();
  let r = post(&a, &[], Value::Array(too_many)).await;
  assert_eq!(rpc_err(&r).0, -32600);
}

#[tokio::test]
async fn tools_list_offers_what_the_role_allows() {
  let dir = TestDir::new("mcp-roles");
  let db = database(&dir);
  let a = secured(&db, McpMode::ReadWrite, "");
  let list = |auth: &'static str,
              extra: Option<(&'static str, &'static str)>| {
    let a = a.clone();
    async move {
      let mut h = modern_headers("tools/list", None);
      h.push(("authorization", auth));
      if let Some(e) = extra {
        h.push(e);
      }
      let r = post(&a, &h, modern(1, "tools/list", json!({}))).await;
      assert_eq!(r.body["result"]["cacheScope"], "private", "{}", r.body);
      tool_names(&r)
    }
  };
  let all: Vec<String> = READ_TOOLS
    .iter()
    .chain(&WRITE_TOOLS)
    .map(|s| s.to_string())
    .collect();
  let reads: Vec<String> = READ_TOOLS.iter().map(|s| s.to_string()).collect();
  assert_eq!(list("Bearer k-reader", None).await, reads);
  assert_eq!(list("Bearer k-writer", None).await, all);
  assert_eq!(list("Bearer k-admin", None).await, all);
  // A client may ask for the read tools only.
  let ro = Some(("muninn-mcp-read-only", "true"));
  assert_eq!(list("Bearer k-admin", ro).await, reads);
  let rw = Some(("muninn-mcp-read-only", "false"));
  assert_eq!(list("Bearer k-admin", rw).await, all);
  // A reader calling a write tool: as if it did not exist.
  let r = call_tool(
    &a,
    Some("Bearer k-reader"),
    "upsert_documents",
    json!({"collection": "docs", "documents": [{"id": 9}]}),
  )
  .await;
  let (code, message) = rpc_err(&r);
  assert_eq!(code, -32602);
  assert!(message.contains("not available"), "{message}");
  assert!(message.contains("no write role"), "{message}");
  assert_eq!(
    db.collection("docs").unwrap().get(&9u64.into()).unwrap(),
    None
  );
  // --mcp-read-only: nobody gets write tools.
  let a = secured(&db, McpMode::ReadOnly, "");
  let mut h = modern_headers("tools/list", None);
  h.push(("authorization", "Bearer k-admin"));
  let r = post(&a, &h, modern(1, "tools/list", json!({}))).await;
  assert_eq!(tool_names(&r), reads);
  let r = call_tool(
    &a,
    Some("Bearer k-admin"),
    "delete_documents",
    json!({"collection": "docs", "ids": [1]}),
  )
  .await;
  assert!(rpc_err(&r).1.contains("only the read tools"), "{}", r.body);
  // Without credentials: 401, before any tool.
  let r = post(
    &a,
    &modern_headers("tools/list", None),
    modern(1, "tools/list", json!({})),
  )
  .await;
  assert_eq!(r.status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn a_read_only_database_gets_no_write_tools() {
  let dir = TestDir::new("mcp-ro-db");
  drop(database(&dir));
  let db = Arc::new(Database::open_read_only(dir.path(), opts()).unwrap());
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let r = post(&a, &[], legacy(1, "tools/list", json!({}))).await;
  assert_eq!(tool_names(&r).len(), READ_TOOLS.len());
  let r = post(
    &a,
    &[],
    legacy(
      2,
      "tools/call",
      json!({"name": "upsert_documents",
             "arguments": {"collection": "docs", "documents": [{"id": 1}]}}),
    ),
  )
  .await;
  assert!(rpc_err(&r).1.contains("read-only"), "{}", r.body);
}

#[tokio::test]
async fn read_tools_work() {
  let dir = TestDir::new("mcp-read");
  let db = database(&dir);
  let a = secured(&db, McpMode::ReadWrite, "");
  let reader = Some("Bearer k-reader");
  // list_collections: only what the caller may read.
  let v = tool_ok(&call_tool(&a, reader, "list_collections", json!({})).await);
  let cols = v["collections"].as_array().unwrap();
  assert_eq!(cols.len(), 1, "{v}");
  assert_eq!(cols[0]["name"], "docs");
  assert_eq!(cols[0]["documents"], 5);
  assert_eq!(cols[0]["schema"]["vector"]["dim"], 3);
  assert_eq!(cols[0]["schema"]["text_fields"], json!(["title", "body"]));
  assert!(v["took_us"].is_u64());
  let v = tool_ok(
    &call_tool(&a, Some("Bearer k-admin"), "list_collections", json!({})).await,
  );
  assert_eq!(v["collections"].as_array().unwrap().len(), 2);
  // search_text, with a filter, fields and boosts.
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "search_text",
      json!({"collection": "docs", "query": "fox", "k": 10}),
    )
    .await,
  );
  let hits = v["hits"].as_array().unwrap();
  assert_eq!(ids(&v["hits"]).len(), 3, "{v}");
  assert!(hits.iter().all(|h| h["score"].as_f64().unwrap() > 0.0));
  assert_eq!(hits[0]["payload"]["lang"], "en");
  assert!(hits[0].get("vector_score").is_none(), "compact: {v}");
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "search_text",
      json!({"collection": "docs", "query": "fox", "fields": ["title"],
             "filter": {"range": {"year": {"gte": 2024}}}}),
    )
    .await,
  );
  assert_eq!(ids(&v["hits"]), [json!(5)], "{v}");
  // A title match boosted above a body match.
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "search_text",
      json!({"collection": "docs", "query": "frog", "boost": {"title": 50},
             "with_payload": false}),
    )
    .await,
  );
  let top = &v["hits"][0];
  assert!(top["id"] == 3 || top["id"] == 5, "{v}");
  assert!(top.get("payload").is_none(), "{v}");
  // search_vector.
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "search_vector",
      json!({"collection": "docs", "vector": [0.0, 0.0, 1.0], "k": 1}),
    )
    .await,
  );
  assert_eq!(ids(&v["hits"]), [json!(4)]);
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "search_vector",
      json!({"collection": "docs", "vector": [1.0, 0.0, 0.0], "k": 2,
             "filter": {"eq": {"lang": "de"}}}),
    )
    .await,
  );
  assert_eq!(ids(&v["hits"]), [json!(2)]);
  // find_similar: by the stored vector, without the document itself.
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "find_similar",
      json!({"collection": "docs", "id": 1, "k": 2}),
    )
    .await,
  );
  assert_eq!(ids(&v["hits"]), [json!(2), json!(5)], "{v}");
  // get_documents: text and payload, no vector unless asked.
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "get_documents",
      json!({"collection": "docs", "ids": [4, 77, "4"]}),
    )
    .await,
  );
  let docs = v["documents"].as_array().unwrap();
  assert_eq!(docs.len(), 1);
  assert_eq!(docs[0]["text"]["title"], "blue whale");
  assert_eq!(docs[0]["payload"]["year"], 2023);
  assert!(docs[0].get("vector").is_none());
  assert_eq!(v["missing"], json!([77, "4"]));
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "get_documents",
      json!({"collection": "docs", "ids": [2], "with_vector": true}),
    )
    .await,
  );
  // Cosine vectors are stored normalised; printed short.
  let x = v["documents"][0]["vector"].as_array().unwrap();
  assert_eq!(x.len(), 3);
  assert_eq!(x[0], json!(0.9938837), "{v}");
  // scan_documents: pages with a cursor, and a filter.
  let mut seen = Vec::new();
  let mut cursor = Value::Null;
  for _ in 0..5 {
    let mut args = json!({"collection": "docs", "limit": 2});
    if !cursor.is_null() {
      args["cursor"] = cursor.clone();
    }
    let v = tool_ok(&call_tool(&a, reader, "scan_documents", args).await);
    seen.extend(ids(&v["documents"]));
    cursor = v["next"].clone();
    if cursor.is_null() {
      break;
    }
  }
  assert_eq!(seen, [1, 2, 3, 4, 5].map(|i| json!(i)));
  let v = tool_ok(
    &call_tool(
      &a,
      reader,
      "scan_documents",
      json!({"collection": "docs", "filter": {"eq": {"lang": "de"}}}),
    )
    .await,
  );
  assert_eq!(ids(&v["documents"]), [json!(2)]);
  assert_eq!(v["next"], Value::Null);
}

#[tokio::test]
async fn write_tools_work() {
  let dir = TestDir::new("mcp-write");
  let db = database(&dir);
  let a = secured(&db, McpMode::ReadWrite, "");
  let writer = Some("Bearer k-writer");
  let v = tool_ok(
    &call_tool(
      &a,
      writer,
      "upsert_documents",
      json!({"collection": "docs", "documents": [
        {"id": 10, "vector": [0.0, 0.7, 0.7], "text": {"title": "otter"},
         "payload": {"lang": "en", "year": 2025}},
        {"id": "eleven", "vector": [0.1, 0.0, 0.9], "text": {"body": "otter"}}
      ]}),
    )
    .await,
  );
  assert_eq!(v["upserted"], 2);
  let v = tool_ok(
    &call_tool(
      &a,
      writer,
      "search_text",
      json!({"collection": "docs", "query": "otter"}),
    )
    .await,
  );
  assert_eq!(ids(&v["hits"]).len(), 2, "{v}");
  // All or nothing: one bad document stores none.
  let r = call_tool(
    &a,
    writer,
    "upsert_documents",
    json!({"collection": "docs", "documents": [
      {"id": 12, "vector": [1.0, 0.0, 0.0]},
      {"id": 13, "vector": [1.0, 0.0]}
    ]}),
  )
  .await;
  assert!(tool_err(&r).starts_with("invalid_argument"), "{}", r.body);
  let c = db.collection("docs").unwrap();
  assert_eq!(c.get(&12u64.into()).unwrap(), None);
  let v = tool_ok(
    &call_tool(
      &a,
      writer,
      "delete_documents",
      json!({"collection": "docs", "ids": [10, "eleven", 99]}),
    )
    .await,
  );
  assert_eq!(
    (v["requested"].clone(), v["deleted"].clone()),
    (json!(3), json!(2))
  );
  assert_eq!(c.get(&10u64.into()).unwrap(), None);
  // The writer of docs may not write private.
  let r = call_tool(
    &a,
    writer,
    "delete_documents",
    json!({"collection": "private", "ids": ["s"]}),
  )
  .await;
  let m = tool_err(&r);
  assert!(
    m.starts_with("forbidden") && m.contains("write role"),
    "{m}"
  );
  let p = db.collection("private").unwrap();
  assert!(p.get(&"s".into()).unwrap().is_some());
}

#[tokio::test]
async fn tool_failures_are_results_with_is_error() {
  let dir = TestDir::new("mcp-tool-errors");
  let db = database(&dir);
  let a = secured(&db, McpMode::ReadWrite, "");
  let reader = Some("Bearer k-reader");
  let admin = Some("Bearer k-admin");
  let cases = [
    (
      admin,
      "search_text",
      json!({"collection": "nope", "query": "x"}),
      "not_found",
    ),
    (
      reader,
      "search_text",
      json!({"collection": "docs", "query": "x", "filter": {"eq": 1}}),
      "filter at $",
    ),
    (
      reader,
      "search_text",
      json!({"collection": "docs", "query": "x",
             "filter": {"eq": {"color": "red"}}}),
      "color",
    ),
    (
      reader,
      "search_vector",
      json!({"collection": "docs", "vector": [1.0, 2.0]}),
      "invalid_argument",
    ),
    (
      reader,
      "search_text",
      json!({"collection": "docs"}),
      "missing field `query`",
    ),
    (
      reader,
      "search_text",
      json!({"collection": "docs", "query": "x", "limit": 3}),
      "unknown field `limit`",
    ),
    (
      reader,
      "search_text",
      json!({"collection": "docs", "query": "x", "k": 1000}),
      "k must be",
    ),
    (
      reader,
      "search_text",
      json!({"collection": "private", "query": "x"}),
      "forbidden",
    ),
    (
      reader,
      "find_similar",
      json!({"collection": "docs", "id": 99}),
      "not_found",
    ),
    (
      admin,
      "find_similar",
      json!({"collection": "private", "id": "s"}),
      "no vector field",
    ),
    (
      reader,
      "get_documents",
      json!({"collection": "docs", "ids": [-1]}),
      "non-negative",
    ),
    (
      reader,
      "scan_documents",
      json!({"collection": "docs", "cursor": "garbage"}),
      "invalid_argument",
    ),
  ];
  for (auth, tool, args, expect) in cases {
    let r = call_tool(&a, auth, tool, args.clone()).await;
    let m = tool_err(&r);
    assert!(m.contains(expect), "{tool} {args}: {m}");
  }
  // A collection one may not read is refused the same whether or not it
  // exists.
  let r = call_tool(
    &a,
    reader,
    "search_text",
    json!({"collection": "zz", "query": "x"}),
  )
  .await;
  assert!(tool_err(&r).starts_with("forbidden"));
}

#[tokio::test]
async fn protocol_errors_are_jsonrpc_errors() {
  let dir = TestDir::new("mcp-rpc-errors");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  // Not JSON: parse error, id null, 400.
  let r = post_to(&a, "/mcp", &[], "{\"jsonrpc\": ").await;
  assert_eq!(r.status, StatusCode::BAD_REQUEST);
  assert_eq!(rpc_err(&r).0, -32700);
  assert_eq!(r.body["id"], Value::Null);
  // Not a request.
  for (body, code) in [
    (json!("hello"), -32600),
    (json!({"jsonrpc": "2.0", "id": 1}), -32600),
    (json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}), -32600),
    (
      json!({"jsonrpc": "2.0", "id": null, "method": "ping"}),
      -32600,
    ),
    (
      json!({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}),
      -32602,
    ),
  ] {
    let r = post(&a, &[], body.clone()).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(rpc_err(&r).0, code, "{body}: {}", r.body);
  }
  // Unknown method (legacy: answered with 200).
  let r = post(&a, &[], legacy(1, "resources/list", json!({}))).await;
  assert_eq!((r.status, rpc_err(&r).0), (StatusCode::OK, -32601));
  // Bad tools/call parameters, and an unknown tool.
  for (params, expect) in [
    (json!({}), "params.name"),
    (
      json!({"name": "list_collections", "arguments": [1]}),
      "arguments",
    ),
    (json!({"name": "drop_everything"}), "unknown tool"),
  ] {
    let r = post(&a, &[], legacy(2, "tools/call", params.clone())).await;
    let (code, message) = rpc_err(&r);
    assert_eq!(code, -32602, "{params}");
    assert!(message.contains(expect), "{params}: {message}");
  }
  let r = post(&a, &[], legacy(3, "tools/list", json!({"cursor": "x"}))).await;
  assert_eq!(rpc_err(&r).0, -32602);
  // A response from the client is accepted and ignored.
  let r = post(&a, &[], json!({"jsonrpc": "2.0", "id": 5, "result": {}})).await;
  assert_eq!(r.status, StatusCode::ACCEPTED);
  // The body must be JSON, as for /v1.
  let r = post_to(&a, "/mcp", &[("content-type", "text/plain")], "{}").await;
  assert_eq!(r.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn get_and_delete_answer_405() {
  let dir = TestDir::new("mcp-405");
  let db = database(&dir);
  let a = secured(&db, McpMode::ReadWrite, "");
  for m in ["GET", "DELETE"] {
    let h = [
      ("authorization", "Bearer k-reader"),
      ("accept", "text/event-stream"),
    ];
    let r = send(&a, m, "/mcp", &h, String::new()).await;
    assert_eq!(r.status, StatusCode::METHOD_NOT_ALLOWED, "{m}");
    assert_eq!(r.headers["allow"], "POST");
  }
}

#[tokio::test]
async fn oauth_metadata_and_the_401_challenge() {
  let dir = TestDir::new("mcp-oauth");
  let db = database(&dir);
  let a = secured(&db, McpMode::ReadWrite, &oidc());
  let meta = "http://127.0.0.1:7700/.well-known/oauth-protected-resource/mcp";
  let r = post(&a, &[], legacy(1, "tools/list", json!({}))).await;
  assert_eq!(r.status, StatusCode::UNAUTHORIZED);
  assert_eq!(
    r.headers["www-authenticate"],
    format!("Bearer resource_metadata=\"{meta}\"").as_str()
  );
  // A token that is not valid: invalid_token, with the same pointer.
  let h = [("authorization", "Bearer aaa.bbb.ccc")];
  let r = post(&a, &h, legacy(1, "tools/list", json!({}))).await;
  assert_eq!(r.status, StatusCode::UNAUTHORIZED);
  assert_eq!(
    r.headers["www-authenticate"],
    format!("Bearer error=\"invalid_token\", resource_metadata=\"{meta}\"")
      .as_str()
  );
  // The metadata, at both paths, without credentials.
  for path in [
    "/.well-known/oauth-protected-resource/mcp",
    "/.well-known/oauth-protected-resource",
  ] {
    let r = send(&a, "GET", path, &[], String::new()).await;
    assert_eq!(r.status, StatusCode::OK, "{path}: {}", r.body);
    assert_eq!(r.body["resource"], "http://127.0.0.1:7700/mcp");
    assert_eq!(r.body["authorization_servers"], json!([ISSUER]));
    assert_eq!(r.body["bearer_methods_supported"], json!(["header"]));
  }
  // Behind a proxy: the public URL.
  let access = Access::from_toml(&(keys() + &oidc())).unwrap();
  let a = app(
    &db,
    ServerConfig::default()
      .access(Some(access))
      .mcp(McpMode::ReadOnly)
      .mcp_public_url(Some("https://search.example/db/mcp".into())),
  );
  let r = send(
    &a,
    "GET",
    "/.well-known/oauth-protected-resource",
    &[],
    String::new(),
  )
  .await;
  assert_eq!(r.body["resource"], "https://search.example/db/mcp");
  let r = post(&a, &[], legacy(1, "ping", json!({}))).await;
  assert_eq!(
    r.headers["www-authenticate"],
    "Bearer resource_metadata=\"https://search.example/.well-known/\
     oauth-protected-resource/db/mcp\""
  );
  // The challenge's URL is served (with the prefix of the public URL),
  // and so is /mcp's (a proxy that strips the prefix); nothing else.
  for (path, status) in [
    (
      "/.well-known/oauth-protected-resource/db/mcp",
      StatusCode::OK,
    ),
    ("/.well-known/oauth-protected-resource/mcp", StatusCode::OK),
    (
      "/.well-known/oauth-protected-resource/other",
      StatusCode::NOT_FOUND,
    ),
  ] {
    let r = send(&a, "GET", path, &[], String::new()).await;
    assert_eq!(r.status, status, "{path}: {}", r.body);
    if status == StatusCode::OK {
      assert_eq!(r.body["resource"], "https://search.example/db/mcp");
    }
  }
  // Scopes the provider should be asked for, so tokens carry the claims
  // the rules map: published, and named in the challenge.
  assert!(r.body.get("scopes_supported").is_none());
  let scoped = oidc().replace(
    "[[oidc.rule]]",
    "scopes = [\"openid\", \"groups\"]\n[[oidc.rule]]",
  );
  let a = secured(&db, McpMode::ReadWrite, &scoped);
  let r = send(
    &a,
    "GET",
    "/.well-known/oauth-protected-resource",
    &[],
    String::new(),
  )
  .await;
  assert_eq!(r.body["scopes_supported"], json!(["openid", "groups"]));
  let r = post(&a, &[], legacy(1, "ping", json!({}))).await;
  assert_eq!(
    r.headers["www-authenticate"],
    format!("Bearer resource_metadata=\"{meta}\", scope=\"openid groups\"")
      .as_str()
  );
  let bad =
    oidc().replace("[[oidc.rule]]", "scopes = [\"two words\"]\n[[oidc.rule]]");
  let e = Access::from_toml(&(keys() + &bad)).unwrap_err().to_string();
  assert!(e.contains("not a valid OAuth scope"), "{e}");
  // Only API keys: a plain challenge, and no metadata.
  let a = secured(&db, McpMode::ReadWrite, "");
  let r = post(&a, &[], legacy(1, "ping", json!({}))).await;
  assert_eq!(r.headers["www-authenticate"], "Bearer");
  let r = send(
    &a,
    "GET",
    "/.well-known/oauth-protected-resource",
    &[],
    String::new(),
  )
  .await;
  assert_eq!(r.status, StatusCode::NOT_FOUND);
  // The /v1 routes keep their plain challenge.
  let a = secured(&db, McpMode::ReadWrite, &oidc());
  let r = send(&a, "GET", "/v1/collections", &[], String::new()).await;
  assert_eq!(r.headers["www-authenticate"], "Bearer");
}

#[tokio::test]
async fn origin_and_host_are_checked() {
  let dir = TestDir::new("mcp-origin");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let ping = || legacy(1, "ping", json!({}));
  let r = post(&a, &[("origin", "http://evil.example")], ping()).await;
  assert_eq!(r.status, StatusCode::FORBIDDEN, "{}", r.body);
  let r = post(&a, &[("origin", "null")], ping()).await;
  assert_eq!(r.status, StatusCode::FORBIDDEN);
  let r = post(&a, &[("origin", "http://127.0.0.1:7700")], ping()).await;
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
  // A DNS-rebinding page's Host.
  let r = post(&a, &[("host", "evil.example")], ping()).await;
  assert_eq!(r.status, StatusCode::FORBIDDEN);
  // Users signed in through a proxy ride on a browser session: writes
  // through /mcp are refused unless they come from this site's own pages
  // or a program, like every other change.
  let proxy = "[proxy]\ntrusted = [\"10.0.0.0/8\"]\n[[proxy.rule]]\n\
               claim = \"groups\"\nvalue = \"staff\"\nrole = \"write\"\n";
  let access = Access::from_toml(proxy).unwrap();
  let a = app(
    &db,
    ServerConfig::default()
      .access(Some(access))
      .mcp(McpMode::ReadWrite),
  );
  let user = [
    ("x-authentik-username", "ann"),
    ("x-authentik-groups", "staff"),
  ];
  let delete = legacy(
    1,
    "tools/call",
    json!({"name": "delete_documents",
           "arguments": {"collection": "docs", "ids": [1]}}),
  );
  let from_proxy = |extra: &'static [(&'static str, &'static str)]| {
    let a = a.clone();
    let delete = delete.clone();
    async move {
      let mut h = user.to_vec();
      h.extend_from_slice(extra);
      send_from(&a, "10.1.2.3:4000", &h, delete.to_string()).await
    }
  };
  // Another allowed host's page: same-site check, not the host check.
  let r = from_proxy(&[("origin", "http://localhost:7700")]).await;
  assert_eq!(r.status, StatusCode::FORBIDDEN, "{}", r.body);
  let r = from_proxy(&[("sec-fetch-site", "cross-site")]).await;
  assert_eq!(r.status, StatusCode::FORBIDDEN, "{}", r.body);
  // A form post: no JSON content type.
  let r = from_proxy(&[("content-type", "text/plain")]).await;
  assert_eq!(r.status, StatusCode::FORBIDDEN, "{}", r.body);
  let docs = db.collection("docs").unwrap();
  assert!(docs.get(&1u64.into()).unwrap().is_some());
  // The same user's program, or this site's own page, may.
  let r = from_proxy(&[("origin", "http://127.0.0.1:7700")]).await;
  assert_eq!(r.body["result"]["isError"], false, "{}", r.body);
  assert!(docs.get(&1u64.into()).unwrap().is_none());
}

/// POSTs `body` to /mcp as if from `peer` (for proxy identities).
async fn send_from(
  app: &Router,
  peer: &str,
  headers: &[(&str, &str)],
  body: String,
) -> Resp {
  let mut req = Request::builder()
    .method("POST")
    .uri("/mcp")
    .header("host", "127.0.0.1:7700");
  if !headers.iter().any(|(k, _)| *k == "content-type") {
    req = req.header("content-type", "application/json");
  }
  for (k, v) in headers {
    req = req.header(*k, *v);
  }
  let mut req = req.body(Body::from(body)).unwrap();
  let addr: std::net::SocketAddr = peer.parse().unwrap();
  req
    .extensions_mut()
    .insert(axum::extract::ConnectInfo(addr));
  let resp = app.clone().oneshot(req).await.unwrap();
  let status = resp.status();
  let headers = resp.headers().clone();
  let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  Resp {
    status,
    body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    headers,
  }
}

#[tokio::test]
async fn request_limits_apply() {
  let dir = TestDir::new("mcp-limits");
  let db = database(&dir);
  // The body limit.
  let a = app(
    &db,
    ServerConfig::default()
      .mcp(McpMode::ReadWrite)
      .body_limit(1024),
  );
  let big = "x".repeat(2000);
  let r = post(&a, &[], legacy(1, "ping", json!({"pad": big}))).await;
  assert_eq!(r.status, StatusCode::PAYLOAD_TOO_LARGE);
  // The budget of request bodies in flight.
  let a = app(
    &db,
    ServerConfig::default()
      .mcp(McpMode::ReadWrite)
      .max_body_bytes_in_flight(100),
  );
  let r =
    post(&a, &[], legacy(1, "ping", json!({"pad": "x".repeat(200)}))).await;
  assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE);
  // Requests in flight: every tool call of a batch counts as a request
  // of its own (this request holds one of the two; a batch of two calls
  // fits, three do not).
  let a = app(
    &db,
    ServerConfig::default()
      .mcp(McpMode::ReadWrite)
      .max_requests(2),
  );
  let calls = |n: u64| {
    let v: Vec<Value> = (0..n)
      .map(|i| legacy(i, "tools/call", json!({"name": "list_collections"})))
      .chain([legacy(99, "ping", json!({}))])
      .collect();
    Value::Array(v)
  };
  let r = post(&a, &[], calls(2)).await;
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
  assert_eq!(r.body.as_array().unwrap().len(), 3);
  let r = post(&a, &[], calls(3)).await;
  assert_eq!(r.status, StatusCode::SERVICE_UNAVAILABLE, "{}", r.body);
  assert_eq!(r.headers["retry-after"], "1");
  assert_eq!(r.body["error"]["code"], "unavailable");
  // The permits are given back.
  let r = post(&a, &[], calls(2)).await;
  assert_eq!(r.status, StatusCode::OK, "{}", r.body);
}

/// Checks one schema and everything below it: a type on every node,
/// items on every array, a description on every named property, no
/// argument outside `properties` where they are listed, `required` among
/// them, sane bounds.
fn check_schema(at: &str, s: &Value) {
  let o = s
    .as_object()
    .unwrap_or_else(|| panic!("{at}: not an object"));
  if let Some(any) = o.get("anyOf") {
    for (i, x) in any.as_array().unwrap().iter().enumerate() {
      check_schema(&format!("{at}.anyOf[{i}]"), x);
    }
    return;
  }
  let ty = o
    .get("type")
    .and_then(Value::as_str)
    .unwrap_or_else(|| panic!("{at}: no type"));
  match ty {
    "object" => {
      if let Some(props) = o.get("properties") {
        assert_eq!(o["additionalProperties"], false, "{at}: open object");
        for (k, v) in props.as_object().unwrap() {
          assert!(v["description"].is_string(), "{at}.{k}: no description");
          check_schema(&format!("{at}.{k}"), v);
        }
        for r in o
          .get("required")
          .and_then(Value::as_array)
          .unwrap_or(&vec![])
        {
          assert!(props.get(r.as_str().unwrap()).is_some(), "{at}: {r}");
        }
      }
      if let Some(extra @ Value::Object(_)) = o.get("additionalProperties") {
        check_schema(&format!("{at}.*"), extra);
      }
    }
    "array" => check_schema(&format!("{at}[]"), &o["items"]),
    "integer" | "number" => {
      if let (Some(lo), Some(hi)) = (o.get("minimum"), o.get("maximum")) {
        assert!(lo.as_f64() <= hi.as_f64(), "{at}: bounds");
      }
    }
    "string" | "boolean" => {}
    t => panic!("{at}: unexpected type {t}"),
  }
}

#[tokio::test]
async fn tool_schemas_type_and_describe_every_argument() {
  let dir = TestDir::new("mcp-schemas");
  let db = database(&dir);
  let a = app(&db, ServerConfig::default().mcp(McpMode::ReadWrite));
  let r = post(&a, &[], legacy(1, "tools/list", json!({}))).await;
  for t in r.body["result"]["tools"].as_array().unwrap() {
    let name = t["name"].as_str().unwrap();
    let s = &t["inputSchema"];
    assert_eq!(s["type"], "object", "{name}");
    assert!(t["description"].as_str().unwrap().len() > 40, "{name}");
    check_schema(name, s);
    let write = WRITE_TOOLS.contains(&name);
    assert_eq!(t["annotations"]["readOnlyHint"], !write, "{name}");
    // The schema and the server agree on the arguments: each one listed
    // is known to the tool (null stands for "left out"), and one that is
    // not listed is refused.
    for p in s["properties"].as_object().unwrap().keys() {
      let r = call_tool(&a, None, name, json!({p: null})).await;
      let text = r.body["result"]["content"][0]["text"].to_string();
      assert!(!text.contains("unknown field"), "{name}.{p}: {text}");
    }
    let r = call_tool(&a, None, name, json!({"bogus": 1})).await;
    assert!(tool_err(&r).contains("unknown field `bogus`"), "{name}");
  }
  // The filter explains its language.
  let search = &r.body["result"]["tools"][1]["inputSchema"]["properties"];
  let d = search["filter"]["description"].as_str().unwrap();
  for op in [
    "eq",
    "in",
    "range",
    "exists",
    "and",
    "or",
    "not",
    "list_collections",
  ] {
    assert!(d.contains(op), "{op}");
  }
}
