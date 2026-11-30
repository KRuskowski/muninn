//! Users, roles and single sign-on through the public API: API keys from
//! an access file with roles and collection lists, `--api-key` beside it,
//! trusted proxy headers, identity-provider tokens with keys given in the
//! file, and per-principal metrics. The token checks themselves are
//! tested in the crate (`src/auth/`); the audit log and the command line
//! in `tests/auth_cli.rs`.

mod common;

use std::net::SocketAddr;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use common::TestDir;
use common::jose::{self, SigAlg, Signer};
use muninn_server::{Access, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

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

fn keys() -> String {
  [
    key("reader", "k-reader", "read", r#"["docs"]"#),
    key("writer", "k-writer", "write", r#"["docs"]"#),
    key("admin", "k-admin", "admin", r#"["*"]"#),
    key("docs-admin", "k-docs-admin", "admin", r#"["docs"]"#),
    key("all-reader", "k-all-reader", "read", r#"["*"]"#),
  ]
  .concat()
}

fn app(dir: &TestDir, cfg: ServerConfig) -> Router {
  common::app(dir.path(), cfg)
}

struct Call<'a> {
  method: &'a str,
  uri: &'a str,
  headers: Vec<(&'a str, String)>,
  peer: Option<&'a str>,
  body: String,
}

fn get(uri: &str) -> Call<'_> {
  Call {
    method: "GET",
    uri,
    headers: Vec::new(),
    peer: None,
    body: String::new(),
  }
}

impl<'a> Call<'a> {
  fn method(mut self, m: &'a str) -> Self {
    self.method = m;
    self
  }
  fn key(mut self, k: &str) -> Self {
    self.headers.push(("authorization", format!("Bearer {k}")));
    self
  }
  fn header(mut self, k: &'a str, v: &str) -> Self {
    self.headers.push((k, v.to_string()));
    self
  }
  fn from(mut self, peer: &'a str) -> Self {
    self.peer = Some(peer);
    self
  }
  fn body(mut self, b: Value) -> Self {
    self.body = b.to_string();
    self
  }

  async fn send(self, app: &Router) -> (StatusCode, Value) {
    let mut req = Request::builder()
      .method(self.method)
      .uri(self.uri)
      .header("host", "127.0.0.1:7700");
    if !self.headers.iter().any(|(k, _)| *k == "content-type") {
      req = req.header("content-type", "application/json");
    }
    for (k, v) in &self.headers {
      req = req.header(*k, v);
    }
    let mut req = req.body(Body::from(self.body)).unwrap();
    if let Some(p) = self.peer {
      let addr: SocketAddr = p.parse().unwrap();
      req.extensions_mut().insert(ConnectInfo(addr));
    }
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
      .await
      .unwrap();
    let v = serde_json::from_slice(&bytes).unwrap_or_else(|_| {
      Value::String(String::from_utf8_lossy(&bytes).into())
    });
    (status, v)
  }
}

const SCHEMA: &str = r#"{"text_fields": ["t"]}"#;

/// A server with the access rules `text` and collections `docs` and
/// `private`, one document each.
async fn setup(dir: &TestDir, text: &str) -> Router {
  let access = Access::from_toml(text).unwrap();
  let a = app(dir, ServerConfig::default().access(Some(access)));
  for c in ["docs", "private"] {
    let uri = format!("/v1/collections/{c}");
    let r = get(&uri)
      .method("PUT")
      .key("k-admin")
      .body(serde_json::from_str(SCHEMA).unwrap())
      .send(&a)
      .await;
    assert_eq!(r.0, StatusCode::CREATED, "{}", r.1);
    let uri = format!("/v1/collections/{c}/documents");
    let doc = json!({"documents": [{"id": 1, "text": {"t": "hello"}}]});
    let r = get(&uri)
      .method("POST")
      .key("k-admin")
      .body(doc)
      .send(&a)
      .await;
    assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  }
  a
}

fn search() -> Value {
  json!({"text": "hello"})
}

/// read < write < admin, each on its collections only.
#[tokio::test]
async fn roles_and_collections_are_enforced() {
  let dir = TestDir::new("auth-roles");
  let a = setup(&dir, &keys()).await;
  let s = "/v1/collections/docs/search";
  let up = "/v1/collections/docs/documents";
  let doc = json!({"documents": [{"id": 2, "text": {"t": "x"}}]});
  // read: search and get; no writes; nothing outside docs.
  let r = get(s)
    .method("POST")
    .key("k-reader")
    .body(search())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get("/v1/collections/docs/documents/1")
    .key("k-reader")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get(up)
    .method("POST")
    .key("k-reader")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert_eq!(r.1["error"]["code"], "forbidden");
  let m = r.1["error"]["message"].as_str().unwrap();
  assert!(m.contains("API key \"reader\""), "{m}");
  assert!(
    m.contains("needs the write role on collection \"docs\""),
    "{m}"
  );
  assert!(m.contains("has read on docs"), "{m}");
  let r = get("/v1/collections/private/search")
    .method("POST")
    .key("k-reader")
    .body(search())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  // A collection that does not exist and is not allowed: 403, so that
  // names outside one's collections cannot be probed.
  let r = get("/v1/collections/nope").key("k-reader").send(&a).await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  // write: writes and flush on docs; no create, drop or compact.
  let r = get(up)
    .method("POST")
    .key("k-writer")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get("/v1/collections/docs/flush")
    .method("POST")
    .key("k-writer")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  for (m, uri) in [
    ("POST", "/v1/collections/docs/compact"),
    ("DELETE", "/v1/collections/docs"),
    ("PUT", "/v1/collections/new"),
  ] {
    let r = get(uri)
      .method(m)
      .key("k-writer")
      .body(serde_json::from_str(SCHEMA).unwrap())
      .send(&a)
      .await;
    assert_eq!(r.0, StatusCode::FORBIDDEN, "{m} {uri}: {}", r.1);
  }
  let r = get("/v1/collections/private/documents")
    .method("POST")
    .key("k-writer")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  // An admin of docs creates nothing else, and is no server admin.
  let r = get("/v1/collections/docs/compact")
    .method("POST")
    .key("k-docs-admin")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get("/v1/collections/other")
    .method("PUT")
    .key("k-docs-admin")
    .body(serde_json::from_str(SCHEMA).unwrap())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  let r = get("/metrics").key("k-docs-admin").send(&a).await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  let r = get("/metrics").key("k-admin").send(&a).await;
  assert_eq!(r.0, StatusCode::OK);
  // The full admin creates and drops.
  let r = get("/v1/collections/other")
    .method("PUT")
    .key("k-admin")
    .body(serde_json::from_str(SCHEMA).unwrap())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::CREATED, "{}", r.1);
  let r = get("/v1/collections/other")
    .method("DELETE")
    .key("k-admin")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
}

/// Listings and statistics show only the collections one may read.
#[tokio::test]
async fn listings_show_only_allowed_collections() {
  let dir = TestDir::new("auth-list");
  let a = setup(&dir, &keys()).await;
  let r = get("/v1/collections").key("k-reader").send(&a).await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(r.1["collections"], json!(["docs"]));
  let r = get("/v1/collections").key("k-all-reader").send(&a).await;
  assert_eq!(r.1["collections"], json!(["docs", "private"]));
  let r = get("/v1/stats").key("k-reader").send(&a).await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let names: Vec<&String> =
    r.1["collections"].as_object().unwrap().keys().collect();
  assert_eq!(names, ["docs"]);
}

/// Missing and wrong credentials get 401 with `WWW-Authenticate`; health
/// stays public.
#[tokio::test]
async fn missing_and_wrong_credentials() {
  let dir = TestDir::new("auth-401");
  let a = setup(&dir, &keys()).await;
  let r = get("/v1/collections").send(&a).await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert_eq!(r.1["error"]["code"], "unauthenticated");
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("credentials are missing")
  );
  let r = get("/v1/collections").key("k-wrong").send(&a).await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("API key is not valid")
  );
  // Other schemes than Bearer are no credentials.
  let r = get("/v1/collections")
    .header("authorization", "Basic YWRtaW46aw==")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  // The scheme is case-insensitive.
  let r = get("/v1/collections")
    .header("authorization", "bearer k-reader")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(get("/v1/health").send(&a).await.0, StatusCode::OK);
  let dir2 = TestDir::new("auth-401-header");
  let access = Access::from_toml(&keys()).unwrap();
  let a2 = app(&dir2, ServerConfig::default().access(Some(access)));
  let (_, _, h) = common::call_with(
    &a2,
    "GET",
    "/v1/collections",
    &[("host", "127.0.0.1")],
    "",
  )
  .await;
  assert_eq!(h["www-authenticate"], "Bearer");
  let (_, _, h) = common::call_with(
    &a2,
    "GET",
    "/v1/collections",
    &[("host", "127.0.0.1"), ("authorization", "Bearer nope")],
    "",
  )
  .await;
  assert_eq!(h["www-authenticate"], "Bearer error=\"invalid_token\"");
}

/// `--api-key` keeps working beside the access file, as an admin key.
#[tokio::test]
async fn the_api_key_is_an_admin_key_beside_the_file() {
  let dir = TestDir::new("auth-legacy");
  let access = Access::from_toml(&keys()).unwrap();
  let cfg = ServerConfig::default()
    .api_key(Some("legacy-key".into()))
    .access(Some(access));
  let a = app(&dir, cfg);
  let r = get("/v1/collections/x")
    .method("PUT")
    .key("legacy-key")
    .body(serde_json::from_str(SCHEMA).unwrap())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::CREATED, "{}", r.1);
  assert_eq!(get("/metrics").key("legacy-key").send(&a).await.0, 200);
  let r = get("/v1/collections").key("k-reader").send(&a).await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(r.1["collections"], json!([]));
}

/// Without an access file, `--api-key` behaves exactly as before.
#[tokio::test]
async fn without_a_file_the_api_key_works_as_before() {
  let dir = TestDir::new("auth-legacy-only");
  let a = app(&dir, ServerConfig::default().api_key(Some("s3cret".into())));
  let r = get("/v1/collections").send(&a).await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED);
  assert_eq!(
    r.1["error"]["message"],
    "missing or wrong API key; send \"Authorization: Bearer <key>\""
  );
  let r = get("/v1/collections").key("s3cret").send(&a).await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get("/v1/collections").key("s3cret2").send(&a).await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED);
}

/// Backups: all collections need admin on all; named ones admin on each.
#[tokio::test]
async fn backups_check_every_collection() {
  let dir = TestDir::new("auth-backup");
  let out = TestDir::new("auth-backup-out");
  let backups = out.path().join("backups");
  std::fs::create_dir_all(&backups).unwrap();
  let access = Access::from_toml(&keys()).unwrap();
  let cfg = ServerConfig::default()
    .access(Some(access))
    .backup_dir(Some(backups));
  let a = app(&dir, cfg);
  for c in ["docs", "private"] {
    let uri = format!("/v1/collections/{c}");
    let r = get(&uri)
      .method("PUT")
      .key("k-admin")
      .body(serde_json::from_str(SCHEMA).unwrap())
      .send(&a)
      .await;
    assert_eq!(r.0, StatusCode::CREATED);
  }
  let backup = |body: Value, k: &'static str| {
    let a = a.clone();
    async move {
      get("/v1/backup")
        .method("POST")
        .key(k)
        .body(body)
        .send(&a)
        .await
    }
  };
  let r = backup(json!({"path": "b1"}), "k-docs-admin").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert!(r.1["error"]["message"].as_str().unwrap().contains("all"));
  let r = backup(
    json!({"path": "b2", "collections": ["docs", "private"]}),
    "k-docs-admin",
  )
  .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("private")
  );
  let r = backup(
    json!({"path": "b3", "collections": ["docs"]}),
    "k-docs-admin",
  )
  .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = backup(json!({"path": "b4"}), "k-writer").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  let r = backup(json!({"path": "b5"}), "k-admin").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
}

const PROXY: &str = r#"
[proxy]
trusted = ["10.0.0.5", "fd00::/64"]

[[proxy.rule]]
claim = "groups"
value = "muninn-writers"
role = "write"
collections = ["docs"]

[[proxy.rule]]
claim = "username"
value = "root"
role = "admin"
"#;

/// Identity headers count only from the trusted proxy's addresses.
#[tokio::test]
async fn proxy_headers_are_trusted_only_from_the_proxy() {
  let dir = TestDir::new("auth-proxy");
  let text = format!("{}{PROXY}", key("admin", "k-admin", "admin", "[\"*\"]"));
  let a = setup(&dir, &text).await;
  let user = "x-authentik-username";
  let groups = "x-authentik-groups";
  let up = "/v1/collections/docs/documents";
  let doc = json!({"documents": [{"id": 9, "text": {"t": "x"}}]});
  let send = |peer: &'static str, u: &'static str, g: &'static str| {
    let a = a.clone();
    let doc = doc.clone();
    async move {
      let mut c = get(up).method("POST").from(peer).body(doc);
      if !u.is_empty() {
        c = c.header(user, u);
      }
      if !g.is_empty() {
        c = c.header(groups, g);
      }
      c.send(&a).await
    }
  };
  let r = send("10.0.0.5:4000", "ann", "staff|muninn-writers").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  // The same headers from anyone else are ignored.
  let r = send("10.0.0.6:4000", "ann", "muninn-writers").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  let r = send("127.0.0.1:4000", "root", "").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  // IPv6, and IPv4 as a dual-stack listener reports it.
  let r = send("[fd00::17]:4000", "ann", "muninn-writers").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = send("[::ffff:10.0.0.5]:4000", "ann", "muninn-writers").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  // No group that maps: known, but may do nothing.
  let r = send("10.0.0.5:4000", "bob", "staff").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("proxy user \"bob\"")
  );
  // Group names are whole entries, not substrings.
  let r = send("10.0.0.5:4000", "eve", "muninn-writers-old").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  // A user rule.
  let r = get("/metrics")
    .from("10.0.0.5:1")
    .header(user, "root")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK);
  // Without the user header, the proxy itself is nobody.
  let r = send("10.0.0.5:4000", "", "muninn-writers").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  // A bearer credential wins over proxy headers.
  let r = get(up)
    .method("POST")
    .from("10.0.0.5:4000")
    .header(user, "root")
    .key("wrong")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  // Without a peer address (a router used without `serve`), never.
  let r = get("/metrics").header(user, "root").send(&a).await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED);
}

/// Other header names and separators.
#[tokio::test]
async fn proxy_header_names_can_be_changed() {
  let dir = TestDir::new("auth-proxy-names");
  let text = format!(
    "{}{}",
    key("admin", "k-admin", "admin", "[\"*\"]"),
    r#"
[proxy]
trusted = ["192.168.0.0/16"]
user_header = "X-Forwarded-User"
groups_header = "X-Forwarded-Groups"
groups_separator = ","
[[proxy.rule]]
claim = "groups"
value = "readers"
role = "read"
"#
  );
  let a = setup(&dir, &text).await;
  let r = get("/v1/collections")
    .from("192.168.3.4:1")
    .header("x-forwarded-user", "ann")
    .header("x-forwarded-groups", "a, readers")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get("/v1/collections")
    .from("192.168.3.4:1")
    .header("x-authentik-username", "ann")
    .header("x-authentik-groups", "readers")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
}

/// Tokens of a provider whose keys are in the access file.
#[tokio::test]
async fn tokens_with_keys_from_the_file() {
  let dir = TestDir::new("auth-jwt");
  let s = Signer::rsa(SigAlg::Ps256, "k");
  let text = format!(
    "{}\n[[oidc]]\nissuer = \"https://idp.example/\"\naudience = \
     \"muninn\"\njwks = '{}'\n[[oidc.rule]]\nclaim = \"scope\"\nvalue = \
     \"muninn:read\"\nrole = \"read\"\n",
    key("admin", "k-admin", "admin", "[\"*\"]"),
    jose::jwks(&[&s])
  );
  let a = setup(&dir, &text).await;
  let now = std::time::SystemTime::now()
    .duration_since(std::time::UNIX_EPOCH)
    .unwrap()
    .as_secs();
  let claims = |scope: &str, aud: &str| {
    json!({"iss": "https://idp.example/", "aud": aud, "sub": "svc",
           "exp": now + 300, "scope": scope})
  };
  let t = s.sign(&claims("openid muninn:read", "muninn"));
  let r = get("/v1/collections").key(&t).send(&a).await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = get("/v1/collections/docs/documents")
    .method("POST")
    .key(&t)
    .body(json!({"documents": []}))
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("token of \"svc\"")
  );
  let t = s.sign(&claims("muninn:read", "someone-else"));
  let r = get("/v1/collections").key(&t).send(&a).await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
}

/// `/metrics` counts requests per principal only when the file says so.
#[tokio::test]
async fn per_principal_metrics_are_opt_in() {
  for on in [false, true] {
    let dir = TestDir::new("auth-metrics");
    let mut text = keys();
    if on {
      text += "[metrics]\nper_principal = true\n";
    }
    let a = setup(&dir, &text).await;
    get("/v1/collections").key("k-reader").send(&a).await;
    get("/v1/collections/private")
      .key("k-reader")
      .send(&a)
      .await;
    let r = get("/metrics").key("k-admin").send(&a).await;
    let text = r.1.as_str().unwrap().to_string();
    let line = "muninn_principal_requests_total{kind=\"key\",\
                principal=\"reader\",class=\"2xx\"} 1";
    let denied = "muninn_principal_requests_total{kind=\"key\",\
                  principal=\"reader\",class=\"4xx\"} 1";
    assert_eq!(text.contains(line), on, "{text}");
    assert_eq!(text.contains(denied), on, "{text}");
    assert_eq!(
      text.contains("muninn_principal_request_duration_seconds_count"),
      on
    );
  }
}

/// Proxy identities come from a browser session at the proxy, which a
/// page of another site could make the browser use: changes signed in
/// that way must come from the same origin with a JSON content type. Any
/// Host is accepted here, so the Host and Origin check of every request
/// does not stand in for it. Keys and tokens are not sent by browsers on
/// their own, so they are not affected.
#[tokio::test]
async fn proxy_changes_must_not_come_from_other_sites() {
  let dir = TestDir::new("auth-csrf");
  let text = format!(
    "{}{}",
    key("admin", "k-admin", "admin", "[\"*\"]"),
    "[proxy]\ntrusted = [\"10.0.0.5\"]\n[[proxy.rule]]\nclaim = \
     \"groups\"\nvalue = \"w\"\nrole = \"admin\"\n"
  );
  let access = Access::from_toml(&text).unwrap();
  // Any Host; Origins only of the listed host (see
  // any_origin_only_without_ambient_credentials).
  let cfg = ServerConfig::default()
    .access(Some(access))
    .allowed_hosts(vec!["*".into(), "127.0.0.1".into()]);
  let a = app(&dir, cfg);
  let r = get("/v1/collections/docs")
    .method("PUT")
    .key("k-admin")
    .body(serde_json::from_str(SCHEMA).unwrap())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::CREATED, "{}", r.1);
  let doc = json!({"documents": [{"id": 1, "text": {"t": "x"}}]});
  let up = "/v1/collections/docs/documents";
  let proxy = |c: Call<'static>| {
    c.from("10.0.0.5:1")
      .header("x-authentik-username", "ann")
      .header("x-authentik-groups", "w")
  };
  // A form on another site: its Origin, or the browser's Sec-Fetch-Site.
  let r = proxy(get(up).method("POST"))
    .header("origin", "https://evil.example")
    .body(doc.clone())
    .send(&a)
    .await;
  // Refused by the Host and Origin check already: with a proxy's
  // (ambient) sign-ins, `*` does not admit other sites' pages.
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  let r = proxy(get(up).method("POST"))
    .header("sec-fetch-site", "cross-site")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  let r = proxy(get(up).method("POST"))
    .header("sec-fetch-site", "same-site")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  // A body-less change without a JSON content type (what a form sends).
  let r = proxy(get("/v1/collections/docs/compact").method("POST"))
    .header("content-type", "text/plain")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("Content-Type")
  );
  // The server's own pages and programs get through.
  let r = proxy(get(up).method("POST"))
    .header("origin", "http://127.0.0.1:7700")
    .header("sec-fetch-site", "same-origin")
    .body(doc.clone())
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = proxy(get("/v1/collections/docs/compact").method("POST"))
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  // Reads are not affected.
  let r = proxy(get("/v1/collections"))
    .header("sec-fetch-site", "cross-site")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  // Nor are keys: a browser does not send them by itself.
  let r = get(up)
    .method("POST")
    .key("k-admin")
    .header("sec-fetch-site", "cross-site")
    .body(doc)
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
}

/// `--allowed-host '*'` admits pages of any origin only when every
/// request needs a key or token; with a signing-in proxy (whose sessions
/// the browser adds by itself, like client certificates) only the listed
/// hosts' pages.
#[tokio::test]
async fn any_origin_only_without_ambient_credentials() {
  let keys_only = key("admin", "k-admin", "admin", "[\"*\"]");
  let with_proxy = format!("{keys_only}{PROXY}");
  for (text, want) in [
    (keys_only.clone(), StatusCode::OK),
    (with_proxy, StatusCode::FORBIDDEN),
  ] {
    let dir = TestDir::new("auth-any-origin");
    let access = Access::from_toml(&text).unwrap();
    let cfg = ServerConfig::default()
      .access(Some(access))
      .allowed_hosts(vec!["*".into()]);
    let a = app(&dir, cfg);
    let r = get("/v1/collections")
      .key("k-admin")
      .header("origin", "https://dashboard.example")
      .send(&a)
      .await;
    assert_eq!(r.0, want, "{}", r.1);
  }
}

/// A proxy that appends its identity header instead of replacing it
/// would leave the client's copy first: two copies are refused.
#[tokio::test]
async fn repeated_identity_headers_are_refused() {
  let dir = TestDir::new("auth-proxy-twice");
  let text = format!("{}{PROXY}", key("admin", "k-admin", "admin", "[\"*\"]"));
  let a = setup(&dir, &text).await;
  let r = get("/metrics")
    .from("10.0.0.5:1")
    .header("x-authentik-username", "root")
    .header("x-authentik-username", "ann")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("more than once")
  );
  let r = get("/v1/collections")
    .from("10.0.0.5:1")
    .header("x-authentik-username", "ann")
    .header("x-authentik-groups", "muninn-writers")
    .header("x-authentik-groups", "staff")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  // One copy each: fine.
  let r = get("/v1/collections")
    .from("10.0.0.5:1")
    .header("x-authentik-username", "ann")
    .header("x-authentik-groups", "muninn-writers")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
}

/// With a shared secret, identity headers count only from a trusted
/// address and with the secret header: an address alone (a container
/// gateway or a node address everyone's traffic comes from) is not
/// enough.
#[tokio::test]
async fn the_proxy_secret_is_required_when_configured() {
  let dir = TestDir::new("auth-proxy-secret");
  let text = format!(
    "{}[proxy]\ntrusted = [\"172.17.0.1\"]\nsecret_header = \
     \"X-Muninn-Proxy-Secret\"\nsecret_sha256 = \"{}\"\n[[proxy.rule]]\n\
     claim = \"username\"\nvalue = \"ann\"\nrole = \"read\"\n",
    key("admin", "k-admin", "admin", "[\"*\"]"),
    sha256_hex("proxy-secret-4c1d9e")
  );
  let a = setup(&dir, &text).await;
  let call = |secret: Option<&'static str>| {
    let a = a.clone();
    async move {
      let mut c = get("/v1/collections")
        .from("172.17.0.1:1")
        .header("x-authentik-username", "ann");
      if let Some(s) = secret {
        c = c.header("x-muninn-proxy-secret", s);
      }
      c.send(&a).await.0
    }
  };
  assert_eq!(call(Some("proxy-secret-4c1d9e")).await, StatusCode::OK);
  assert_eq!(call(None).await, StatusCode::UNAUTHORIZED);
  assert_eq!(call(Some("wrong")).await, StatusCode::UNAUTHORIZED);
  assert_eq!(
    call(Some("proxy-secret-4c1d9")).await,
    StatusCode::UNAUTHORIZED
  );
  // The secret from another address does not help either.
  let r = get("/v1/collections")
    .from("172.17.0.2:1")
    .header("x-authentik-username", "ann")
    .header("x-muninn-proxy-secret", "proxy-secret-4c1d9e")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED);
}

/// A proxy user's change whose Origin names another host the server
/// accepts (so the Host and Origin check lets it through) is still
/// refused: it must come from the request's own origin.
#[tokio::test]
async fn proxy_changes_need_the_requests_own_origin() {
  let dir = TestDir::new("auth-csrf-own-origin");
  let text = format!("{}{PROXY}", key("admin", "k-admin", "admin", "[\"*\"]"));
  let access = Access::from_toml(&text).unwrap();
  let cfg = ServerConfig::default()
    .access(Some(access))
    .allow_host("blog.example");
  let a = app(&dir, cfg);
  let r = get("/v1/collections/docs/compact")
    .method("POST")
    .from("10.0.0.5:1")
    .header("x-authentik-username", "root")
    .header("origin", "https://blog.example")
    .send(&a)
    .await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  assert!(
    r.1["error"]["message"]
      .as_str()
      .unwrap()
      .contains("another site"),
    "{}",
    r.1
  );
}
