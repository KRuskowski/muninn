//! The auth middleware end to end, through the real router: identity
//! provider tokens with keys from a fake fetcher, the token cache, access
//! file reloads, the audit log, and the route table.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::oidc::tests::FakeFetch;
use super::testkit::{self, SigAlg, Signer};
use super::*;
use crate::server::{AppState, ServerConfig};

const ISS: &str = "https://idp.example/application/o/muninn/";

struct Env {
  dir: std::path::PathBuf,
  db: Arc<muninn::Database>,
}

impl Env {
  fn new(name: &str) -> Env {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir()
      .join(format!("muninn-auth-{name}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let db = muninn::Database::open(&dir, muninn::Options::default()).unwrap();
    for c in ["docs", "private"] {
      db.create_collection(c, muninn::Schema::text(["t"]))
        .unwrap();
    }
    Env {
      dir,
      db: Arc::new(db),
    }
  }

  fn app(&self, cfg: ServerConfig) -> Router {
    crate::router(AppState::new(self.db.clone(), cfg))
  }
}

impl Drop for Env {
  fn drop(&mut self) {
    let _ = std::fs::remove_dir_all(&self.dir);
  }
}

async fn send(
  app: &Router,
  method: &str,
  uri: &str,
  headers: &[(&str, &str)],
  body: &str,
) -> (StatusCode, Value, axum::http::HeaderMap) {
  let mut req = Request::builder()
    .method(method)
    .uri(uri)
    .header("host", "127.0.0.1:7700")
    .header("content-type", "application/json");
  for (k, v) in headers {
    req = req.header(*k, *v);
  }
  let resp = app
    .clone()
    .oneshot(req.body(Body::from(body.to_string())).unwrap())
    .await
    .unwrap();
  let status = resp.status();
  let h = resp.headers().clone();
  let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  (
    status,
    serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    h,
  )
}

async fn with_token(
  app: &Router,
  token: &str,
  uri: &str,
) -> (StatusCode, Value) {
  let auth = format!("Bearer {token}");
  let r = send(app, "GET", uri, &[("authorization", &auth)], "").await;
  (r.0, r.1)
}

fn now() -> u64 {
  unix_now() as u64
}

fn claims(extra: Value) -> Value {
  let mut c = json!({
    "iss": ISS,
    "aud": "muninn-client",
    "sub": "8a5f",
    "preferred_username": "svc-ingest",
    "exp": now() + 600,
    "iat": now(),
    "groups": ["muninn-readers"],
    "scope": "openid profile",
  });
  c.as_object_mut()
    .unwrap()
    .extend(extra.as_object().unwrap().clone());
  c
}

const OIDC: &str = r#"
[[oidc]]
issuer = "https://idp.example/application/o/muninn/"
audience = "muninn-client"
principal_claim = "preferred_username"
[[oidc.rule]]
claim = "groups"
value = "muninn-readers"
role = "read"
collections = ["docs"]
[[oidc.rule]]
claim = "groups"
value = "muninn-admins"
role = "admin"
"#;

fn oidc_app(env: &Env, fake: &Arc<FakeFetch>) -> Router {
  let access = Access::with_fetch(OIDC, fake.clone());
  env.app(ServerConfig::default().access(Some(access)))
}

/// A token from the configured provider (keys found through discovery)
/// is accepted, and its groups give exactly the mapped grants.
#[tokio::test]
async fn oidc_tokens_are_verified_and_mapped() {
  let env = Env::new("oidc");
  let fake = Arc::new(FakeFetch::default());
  let s = Signer::rsa(SigAlg::Rs256, "k1");
  fake.provider(ISS, &[&s]);
  let app = oidc_app(&env, &fake);
  let reader = s.sign(&claims(json!({})));
  let r = with_token(&app, &reader, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(r.1["collections"], json!(["docs"]));
  let r = with_token(&app, &reader, "/v1/collections/docs").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  let r = with_token(&app, &reader, "/v1/collections/private").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
  let msg = r.1["error"]["message"].as_str().unwrap();
  assert!(msg.contains("token of \"svc-ingest\""), "{msg}");
  assert!(msg.contains("read on docs"), "{msg}");
  let admin = s.sign(&claims(json!({"groups": ["muninn-admins"]})));
  let r = with_token(&app, &admin, "/metrics").await;
  assert_eq!(r.0, StatusCode::OK);
  let r = with_token(&app, &reader, "/metrics").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN);
  // A valid token without a matching rule: known, but may do nothing.
  let none = s.sign(&claims(json!({"groups": ["staff"]})));
  let r = with_token(&app, &none, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
}

/// Each check, removed, lets one of these tokens in: wrong audience,
/// wrong issuer, expired, not yet valid, bad signature, unsigned, HMAC,
/// a key of the wrong type.
#[tokio::test]
async fn invalid_tokens_get_401_with_a_reason() {
  let env = Env::new("oidc-bad");
  let fake = Arc::new(FakeFetch::default());
  let s = Signer::es256("k1");
  let other = Signer::eddsa("k2");
  fake.provider(ISS, &[&s]);
  let app = oidc_app(&env, &fake);
  let n = now();
  let x = testkit::unb64(s.public_jwk()["x"].as_str().unwrap());
  let mut forged = s.sign(&claims(json!({})));
  forged.truncate(forged.len() - 4);
  forged.push_str("AAAA");
  let cases = [
    (
      s.sign(&claims(json!({"aud": "other-app"}))),
      "not meant for this",
    ),
    (
      s.sign(&claims(json!({"aud": ["a", "b"]}))),
      "not meant for this",
    ),
    (
      s.sign(&claims(json!({"iss": "https://evil.example/"}))),
      "not accepted here",
    ),
    (s.sign(&claims(json!({"exp": n - 120}))), "expired"),
    (s.sign(&claims(json!({"nbf": n + 600}))), "not valid yet"),
    (s.sign(&claims(json!({"iat": n + 600}))), "future"),
    (forged, "signature is not valid"),
    (
      other.sign_with_kid(&claims(json!({})), "k1"),
      "cannot verify",
    ),
    (testkit::unsigned("k1", &claims(json!({}))), "not signed"),
    (
      testkit::hs256("k1", &x, &claims(json!({}))),
      "shared secret",
    ),
  ];
  for (token, want) in cases {
    let auth = format!("Bearer {token}");
    let (status, v, h) = send(
      &app,
      "GET",
      "/v1/collections",
      &[("authorization", &auth)],
      "",
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{want}: {v}");
    assert_eq!(v["error"]["code"], "unauthenticated");
    let msg = v["error"]["message"].as_str().unwrap();
    assert!(msg.contains(want), "{msg} (wanted {want:?})");
    assert!(!msg.contains(&token[..20]), "the message echoes the token");
    assert_eq!(h["www-authenticate"], "Bearer error=\"invalid_token\"");
  }
}

/// The provider rotates its key: a token with the new key id makes the
/// server fetch the keys again, once; a flood of unknown key ids does not
/// make it fetch again within the minimum interval.
#[tokio::test]
async fn key_rotation_is_picked_up_and_refetches_are_rate_limited() {
  let env = Env::new("oidc-rotate");
  let fake = Arc::new(FakeFetch::default());
  let old = Signer::rsa(SigAlg::Rs256, "old");
  let new = Signer::rsa(SigAlg::Ps256, "new");
  fake.provider(ISS, &[&old]);
  let app = oidc_app(&env, &fake);
  let t = old.sign(&claims(json!({})));
  assert_eq!(
    with_token(&app, &t, "/v1/collections").await.0,
    StatusCode::OK
  );
  assert_eq!(fake.calls(), 2);
  // Rotation. The first fetch was just now, so the unknown key id is
  // refused without asking (rate limit)...
  fake.provider(ISS, &[&old, &new]);
  let t = new.sign(&claims(json!({})));
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert_eq!(fake.calls(), 2);
  // ... and once the interval has passed, it asks and accepts.
  fake.provider(ISS, &[&old]);
  let access = Access::with_fetch(OIDC, fake.clone());
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  let t_old = old.sign(&claims(json!({})));
  with_token(&app, &t_old, "/v1/collections").await;
  let calls = fake.calls();
  fake.provider(ISS, &[&old, &new]);
  set_min_refetch(&access, Duration::ZERO);
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(fake.calls(), calls + 2);
  // Unknown key ids again and again: one fetch per interval at most.
  set_min_refetch(&access, Duration::from_secs(3600));
  let calls = fake.calls();
  for i in 0..20 {
    let t = new.sign_with_kid(&claims(json!({})), &format!("random-{i}"));
    let r = with_token(&app, &t, "/v1/collections").await;
    assert_eq!(r.0, StatusCode::UNAUTHORIZED);
  }
  assert_eq!(fake.calls(), calls);
}

/// Replaces the minimum refetch interval of every issuer in force.
fn set_min_refetch(access: &Access, d: Duration) {
  let mut g = access.inner.current.write().unwrap();
  let p = Arc::get_mut(&mut g.1).expect("no other user of the policy");
  for iss in &mut p.issuers {
    Arc::get_mut(iss).unwrap().min_refetch = d;
  }
}

/// The provider is down at startup: tokens are refused with a clear
/// reason, and accepted once it is back.
#[tokio::test]
async fn provider_outage_refuses_then_recovers() {
  let env = Env::new("oidc-down");
  let fake = Arc::new(FakeFetch::default());
  let s = Signer::eddsa("k");
  let access = Access::with_fetch(OIDC, fake.clone());
  set_min_refetch(&access, Duration::ZERO);
  let app = env.app(ServerConfig::default().access(Some(access)));
  let t = s.sign(&claims(json!({})));
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED);
  let msg = r.1["error"]["message"].as_str().unwrap();
  assert!(msg.contains("keys are not available"), "{msg}");
  // The reason (URLs, network errors) is in the log, not the answer.
  for detail in ["404", "https://", "idp.example", "jwks", "well-known"] {
    assert!(!msg.contains(detail), "{msg} shows {detail}");
  }
  fake.provider(ISS, &[&s]);
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
}

/// A verified token is remembered, but never past its expiry.
#[tokio::test]
async fn the_token_cache_respects_expiry() {
  let env = Env::new("oidc-cache");
  let fake = Arc::new(FakeFetch::default());
  let s = Signer::eddsa("k");
  fake.provider(ISS, &[&s]);
  let text =
    OIDC.replace("principal_claim", "leeway_seconds = 0\nprincipal_claim");
  let access = Access::with_fetch(&text, fake.clone());
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  let t = s.sign(&claims(json!({"exp": unix_now() + 1.5})));
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(access.tokens().len(), 1);
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  tokio::time::sleep(Duration::from_millis(1700)).await;
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
}

const KEY_A: &str = "key-a";
const KEY_B: &str = "key-b";

fn key_file(entries: &[(&str, &str, &str)]) -> String {
  entries
    .iter()
    .map(|(name, key, role)| {
      format!(
        "[[key]]\nname = \"{name}\"\nrole = \"{role}\"\nsha256 = \"{}\"\n",
        hex(&sha256(key.as_bytes()))
      )
    })
    .collect()
}

/// The access file is read again when it changes; a broken version is
/// logged and the rules before it stay in force.
#[tokio::test]
async fn access_file_reloads_and_survives_broken_versions() {
  let env = Env::new("reload");
  let path = env.dir.join("access.toml");
  let write = |text: &str| std::fs::write(&path, text).unwrap();
  write(&key_file(&[("a", KEY_A, "read")]));
  let access = Access::load(&path).unwrap().reload_interval(Duration::ZERO);
  let app = env.app(ServerConfig::default().access(Some(access)));
  let status = |key: &'static str| {
    let app = app.clone();
    async move { with_token(&app, key, "/v1/collections").await.0 }
  };
  assert_eq!(status(KEY_A).await, StatusCode::OK);
  assert_eq!(status(KEY_B).await, StatusCode::UNAUTHORIZED);
  write(&key_file(&[("b", KEY_B, "read")]));
  assert_eq!(status(KEY_B).await, StatusCode::OK);
  assert_eq!(status(KEY_A).await, StatusCode::UNAUTHORIZED);
  // Broken: the previous rules stay.
  write("[[key]]\nname = \"a\"\n");
  assert_eq!(status(KEY_B).await, StatusCode::OK);
  std::fs::remove_file(&path).unwrap();
  assert_eq!(status(KEY_B).await, StatusCode::OK);
  write(&key_file(&[("a", KEY_A, "read")]));
  assert_eq!(status(KEY_A).await, StatusCode::OK);
  assert_eq!(status(KEY_B).await, StatusCode::UNAUTHORIZED);
}

/// A reload forgets cached tokens: rules taken away apply at once.
#[tokio::test]
async fn a_reload_drops_cached_tokens() {
  let env = Env::new("reload-token");
  let fake = Arc::new(FakeFetch::default());
  let s = Signer::eddsa("k");
  fake.provider(ISS, &[&s]);
  let access = Access::with_fetch(OIDC, fake.clone());
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  let t = s.sign(&claims(json!({})));
  assert_eq!(
    with_token(&app, &t, "/v1/collections").await.0,
    StatusCode::OK
  );
  let without_reader_rule = OIDC.replace("muninn-readers", "someone-else");
  access.apply(Ok(without_reader_rule.into_bytes()));
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::FORBIDDEN, "{}", r.1);
}

/// Every route of the router is in the table, is reached through it,
/// and is refused to a principal one role below what it needs; nothing
/// else is served on these paths.
#[tokio::test]
async fn every_route_is_classified_and_enforced() {
  use routes::{Need, ROUTES};
  let env = Env::new("routes");
  let keys = [
    ("reader", "k-read", "read"),
    ("writer", "k-write", "write"),
    ("admin", "k-admin", "admin"),
  ];
  let access = Access::from_toml(&key_file(&keys)).unwrap();
  std::fs::create_dir_all(env.dir.join("backups")).unwrap();
  let cfg = ServerConfig::default()
    .access(Some(access))
    .backup_dir(Some(env.dir.join("backups")))
    .mcp(crate::McpMode::ReadWrite);
  let app = env.app(cfg);
  let concrete = |p: &str| {
    p.replace("{name}", "docs")
      .replace("{id}", "1")
      .replace("{*path}", "mcp")
  };
  let below = |r: Role| match r {
    Role::Read => None,
    Role::Write => Some("k-read"),
    Role::Admin => Some("k-write"),
  };
  let key_of = |r: Role| match r {
    Role::Read => "k-read",
    Role::Write => "k-write",
    Role::Admin => "k-admin",
  };
  for r in ROUTES {
    let uri = concrete(r.path);
    let body = if r.path == "/v1/backup" {
      r#"{"path": "b"}"#
    } else {
      "{}"
    };
    match r.need {
      Need::Public => {
        let (s, v, _) = send(&app, r.method, &uri, &[], body).await;
        if r.path.starts_with("/.well-known/oauth-protected-resource") {
          // Reached, and empty without identity providers.
          assert_eq!(s, StatusCode::NOT_FOUND, "{} {}", r.method, r.path);
          let m = v["error"]["message"].as_str().unwrap();
          assert!(m.contains("no identity provider"), "{m}");
        } else {
          assert_eq!(s, StatusCode::OK, "{} {}", r.method, r.path);
        }
      }
      Need::Role(role) => {
        let s = send(&app, r.method, &uri, &[], body).await.0;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{} {}", r.method, r.path);
        if let Some(k) = below(role) {
          let auth = format!("Bearer {k}");
          let h = [("authorization", auth.as_str())];
          let (s, v, _) = send(&app, r.method, &uri, &h, body).await;
          assert_eq!(s, StatusCode::FORBIDDEN, "{} {}: {v}", r.method, r.path);
        }
        let auth = format!("Bearer {}", key_of(role));
        let h = [("authorization", auth.as_str())];
        let (s, v, _) = send(&app, r.method, &uri, &h, body).await;
        if r.path == "/mcp" && r.method != "POST" {
          // No event stream, no sessions: 405 to whoever may use /mcp.
          assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{} {v}", r.method);
          continue;
        }
        // Reached the handler: whatever it answers, it is not a refusal
        // of the guard nor "no such route".
        assert!(
          !matches!(s.as_u16(), 401 | 403 | 405)
            && (s != StatusCode::NOT_FOUND
              || !v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("no such route"))),
          "{} {} as {}: {s} {v}",
          r.method,
          r.path,
          role.name()
        );
      }
    }
  }
  // No other method is served on these paths.
  let admin = [("authorization", "Bearer k-admin")];
  for r in ROUTES {
    for m in ["GET", "PUT", "POST", "DELETE", "PATCH"] {
      if routes::find(m, r.path).is_some() {
        continue;
      }
      let s = send(&app, m, &concrete(r.path), &admin, "{}").await.0;
      assert_eq!(s, StatusCode::METHOD_NOT_ALLOWED, "{m} {}", r.path);
    }
  }
}

/// The router registers routes only through the table: the one `.route(`
/// call of server.rs is the one in `add`, and nothing is nested or merged
/// in. A route added another way would need `admin` on everything.
#[tokio::test]
async fn routes_cannot_bypass_the_table() {
  let src = include_str!("../server.rs");
  let code: String = src
    .lines()
    .filter(|l| !l.trim_start().starts_with("//"))
    .collect::<Vec<_>>()
    .join("\n");
  assert_eq!(code.matches(".route(").count(), 1, "routes outside add()");
  for other in [".nest(", ".merge(", ".route_service("] {
    assert!(!code.contains(other), "routes added with {other}");
  }
  // Fails closed: an unlisted route needs admin on every collection.
  let env = Env::new("unlisted");
  let keys = [("reader", "k-read", "read"), ("admin", "k-admin", "admin")];
  let access = Access::from_toml(&key_file(&keys)).unwrap();
  let st =
    AppState::new(env.db.clone(), ServerConfig::default().access(Some(access)));
  let routes = crate::server::routes(&ServerConfig::default())
    .route("/v1/unlisted", axum::routing::get(|| async { "made it" }));
  let app = crate::server::guarded(routes, st);
  let read = [("authorization", "Bearer k-read")];
  let admin = [("authorization", "Bearer k-admin")];
  let s = send(&app, "GET", "/v1/unlisted", &read, "").await.0;
  assert_eq!(s, StatusCode::FORBIDDEN);
  let s = send(&app, "GET", "/v1/unlisted", &admin, "").await.0;
  assert_eq!(s, StatusCode::OK);
}

#[test]
#[should_panic(expected = "has no entry in auth::routes::ROUTES")]
fn adding_an_unlisted_route_panics() {
  let r: Router<AppState> = Router::new();
  let _ = crate::server::add(r, "GET", "/v1/not-in-the-table", || async {});
}

#[test]
fn new_keys_are_random_and_hash_as_expected() {
  let a = new_key().unwrap();
  let b = new_key().unwrap();
  assert_ne!(a, b);
  assert!(a.starts_with("muninn_") && a.len() == 7 + 43, "{a}");
  assert!(!jwt::looks_like_jwt(&a));
  // SHA-256 of "test" (FIPS 180-2 style known answer).
  assert_eq!(
    hex(&sha256(b"test")),
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
  );
  assert!(constant_time_eq(b"secret", b"secret"));
  assert!(!constant_time_eq(b"secret", b"secreT"));
  assert!(!constant_time_eq(b"secret", b"secret2"));
  assert!(!constant_time_eq(b"", b"x"));
  assert!(constant_time_eq(b"", b""));
}

/// The server's settings and state stay `Send`, `Sync` and unwind-safe
/// (as in 1.1) now that they hold access rules.
#[test]
fn settings_keep_their_auto_traits() {
  use std::panic::{RefUnwindSafe, UnwindSafe};
  fn check<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
  check::<ServerConfig>();
  check::<AppState>();
  check::<Access>();
  check::<AccessError>();
}

fn reload_counts(access: &Access) -> (bool, u64) {
  let r = access.reload_state();
  (r.last_error.is_some(), r.errors_logged)
}

/// A file that cannot be read in (a pasted invisible character in a
/// hash) is refused cleanly, reported in /metrics and in the log again
/// on later polls (here every poll), and a fixed file is loaded.
#[tokio::test]
async fn broken_versions_are_reported_until_fixed() {
  let env = Env::new("reload-report");
  let path = env.dir.join("access.toml");
  let good = key_file(&[("a", KEY_A, "admin")]);
  std::fs::write(&path, &good).unwrap();
  let access = Access::load(&path).unwrap().reload_interval(Duration::ZERO);
  access.reload_state().repeat = Duration::ZERO;
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  assert_eq!(reload_counts(&access), (false, 0));
  // A zero-width space inside the hash (64 bytes long, but not hex).
  let digest = hex(&sha256(KEY_A.as_bytes()));
  let broken = good.replace(&digest, &format!("{}\u{200b}", &digest[..61]));
  assert_eq!(broken.len(), good.len());
  std::fs::write(&path, &broken).unwrap();
  assert_eq!(
    with_token(&app, KEY_A, "/v1/collections").await.0,
    StatusCode::OK
  );
  with_token(&app, KEY_A, "/v1/collections").await;
  with_token(&app, KEY_A, "/v1/collections").await;
  let (failed, logged) = reload_counts(&access);
  assert!(failed);
  assert!(logged >= 2, "logged {logged} times");
  let (failed, _) = access.reload_status().unwrap();
  assert!(failed);
  std::fs::write(&path, key_file(&[("b", KEY_B, "admin")])).unwrap();
  assert_eq!(
    with_token(&app, KEY_B, "/v1/collections").await.0,
    StatusCode::OK
  );
  assert!(!reload_counts(&access).0);
  assert!(!access.reload_status().unwrap().0);
}

/// The gauges in /metrics.
#[tokio::test]
async fn metrics_show_the_access_file_state() {
  let env = Env::new("reload-metrics");
  let path = env.dir.join("access.toml");
  std::fs::write(&path, key_file(&[("a", KEY_A, "admin")])).unwrap();
  let access = Access::load(&path).unwrap().reload_interval(Duration::ZERO);
  let app = env.app(ServerConfig::default().access(Some(access)));
  let scrape = || async {
    let req = Request::builder()
      .uri("/metrics")
      .header("host", "127.0.0.1")
      .header("authorization", format!("Bearer {KEY_A}"))
      .body(Body::empty())
      .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
      .await
      .unwrap();
    String::from_utf8(b.to_vec()).unwrap()
  };
  let text = scrape().await;
  assert!(text.contains("\nmuninn_access_reload_failed 0\n"), "{text}");
  assert!(text.contains("\nmuninn_access_last_load_timestamp_seconds "));
  std::fs::write(&path, "[[key]]\n").unwrap();
  let text = scrape().await;
  assert!(text.contains("\nmuninn_access_reload_failed 1\n"), "{text}");
}

/// A check of the file whose request goes away while it waits for the
/// read (a dropped future) does not stop later checks.
#[tokio::test]
async fn an_abandoned_reload_does_not_stop_reloads() {
  let env = Env::new("reload-cancel");
  let path = env.dir.join("access.toml");
  std::fs::write(&path, key_file(&[("a", KEY_A, "read")])).unwrap();
  let access = Access::load(&path).unwrap().reload_interval(Duration::ZERO);
  access.reload_state().pause = Duration::from_secs(5);
  // Polled once (it waits inside the check), then dropped.
  let r =
    tokio::time::timeout(Duration::from_millis(50), access.policy()).await;
  assert!(r.is_err(), "the check finished without waiting");
  access.reload_state().pause = Duration::ZERO;
  std::fs::write(&path, key_file(&[("b", KEY_B, "read")])).unwrap();
  let app = env.app(ServerConfig::default().access(Some(access)));
  assert_eq!(
    with_token(&app, KEY_B, "/v1/collections").await.0,
    StatusCode::OK
  );
}

/// Tokens without the name claim are named by `sub`, then the client.
#[test]
fn token_names_fall_back_to_the_subject() {
  let c = |v: Value| v.as_object().unwrap().clone();
  let full = c(json!({"preferred_username": "ann", "sub": "8a5f"}));
  assert_eq!(principal_name(&full, "preferred_username"), "ann");
  let no_name = c(json!({"sub": "8a5f", "azp": "app"}));
  assert_eq!(principal_name(&no_name, "preferred_username"), "8a5f");
  let client = c(json!({"azp": "app"}));
  assert_eq!(principal_name(&client, "preferred_username"), "app");
  assert_eq!(principal_name(&c(json!({})), "x"), "(no subject)");
  assert_eq!(claim_text(&full, "sub"), "8a5f");
  assert_eq!(claim_text(&client, "sub"), "-");
}

/// A key limited to one collection is refused on every collection route
/// for any other collection, and for the same name in other case (the
/// engine's names are case-sensitive on every platform).
#[tokio::test]
async fn a_key_for_one_collection_reaches_no_other() {
  use routes::{ROUTES, Target};
  let env = Env::new("routes-other");
  let text = format!(
    "{}[[key]]\nname = \"other\"\nrole = \"admin\"\ncollections = \
     [\"other\"]\nsha256 = \"{}\"\n",
    key_file(&[("admin", "k-admin", "admin")]),
    hex(&sha256(b"k-other"))
  );
  let access = Access::from_toml(&text).unwrap();
  let app = env.app(ServerConfig::default().access(Some(access)));
  let h = [("authorization", "Bearer k-other")];
  let mut n = 0;
  for r in ROUTES.iter().filter(|r| r.target == Target::Collection) {
    for name in ["docs", "Other", "OTHER"] {
      let uri = r.path.replace("{name}", name).replace("{id}", "1");
      let (s, v, _) = send(&app, r.method, &uri, &h, "{}").await;
      assert_eq!(s, StatusCode::FORBIDDEN, "{} {uri}: {v}", r.method);
      n += 1;
    }
  }
  // 13 collection routes, three names each.
  assert_eq!(n, 3 * 13);
  // The key does work on its own collection.
  let (s, v, _) = send(&app, "GET", "/v1/collections/other", &h, "").await;
  assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
}

/// A provider over HTTPS with a certificate of a test CA, and the access
/// rules of `OIDC` pointing at it (with that CA, unless `trust` is false).
async fn https_provider(env: &Env, trust: bool) -> (testkit::idp::Idp, Access) {
  let pki = crate::tls::test_pki::pki(&env.dir);
  let cert = std::fs::read_to_string(&pki.cert).unwrap();
  let key = std::fs::read_to_string(&pki.key).unwrap();
  let idp = testkit::idp::Idp::start(&cert, &key).await;
  let ca = if trust {
    format!("ca_file = '{}'\n", pki.ca.display())
  } else {
    String::new()
  };
  let text = OIDC
    .replace(ISS, &idp.issuer())
    .replace("principal_claim", &format!("{ca}principal_claim"));
  (idp, Access::from_toml(&text).unwrap())
}

fn https_claims(idp: &testkit::idp::Idp) -> Value {
  claims(json!({"iss": idp.issuer()}))
}

/// The real fetcher: discovery and keys over HTTPS from a provider with
/// an internal CA; a valid token is accepted, and a rotated key (new key
/// id) is fetched again and accepted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_fetch_accepts_tokens_and_rotated_keys() {
  let env = Env::new("https-idp");
  let (idp, access) = https_provider(&env, true).await;
  let old = Signer::rsa(SigAlg::Rs256, "old");
  let new = Signer::es256("new");
  let jwks = format!("{}jwks/", idp.issuer());
  idp.provider(&idp.issuer(), &jwks, testkit::jwks(&[&old]));
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  let t = old.sign(&https_claims(&idp));
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(
    idp.hits(),
    ["/app/.well-known/openid-configuration", "/app/jwks/"]
  );
  idp.provider(&idp.issuer(), &jwks, testkit::jwks(&[&old, &new]));
  set_min_refetch(&access, Duration::ZERO);
  let t = new.sign(&https_claims(&idp));
  let r = with_token(&app, &t, "/v1/collections").await;
  assert_eq!(r.0, StatusCode::OK, "{}", r.1);
  assert_eq!(idp.hits().len(), 4);
}

/// A discovery document that names another issuer is not used.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_fetch_refuses_a_discovery_document_of_another_issuer() {
  let env = Env::new("https-idp-iss");
  let (idp, access) = https_provider(&env, true).await;
  let s = Signer::eddsa("k");
  let jwks = format!("{}jwks/", idp.issuer());
  idp.provider("https://evil.example/", &jwks, testkit::jwks(&[&s]));
  let app = env.app(ServerConfig::default().access(Some(access)));
  let r =
    with_token(&app, &s.sign(&https_claims(&idp)), "/v1/collections").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert_eq!(idp.hits(), ["/app/.well-known/openid-configuration"]);
}

/// A discovery document whose key set is on plain http to another
/// machine: not fetched, tokens refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_fetch_refuses_plain_http_key_sets() {
  let env = Env::new("https-idp-http");
  let (idp, access) = https_provider(&env, true).await;
  let s = Signer::eddsa("k");
  idp.provider(
    &idp.issuer(),
    "http://idp.example/application/o/muninn/jwks/",
    testkit::jwks(&[&s]),
  );
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  let r =
    with_token(&app, &s.sign(&https_claims(&idp)), "/v1/collections").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert_eq!(idp.hits(), ["/app/.well-known/openid-configuration"]);
  let iss = access.current().issuers[0].clone();
  let e = access.issuer_keys(&iss).last_error().unwrap();
  assert!(e.contains("not an https"), "{e}");
}

/// Without the provider's CA its certificate is not trusted: tokens are
/// refused (fail closed) and the reason is kept for the log.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_fetch_fails_closed_on_an_untrusted_certificate() {
  let env = Env::new("https-idp-untrusted");
  let (idp, access) = https_provider(&env, false).await;
  let s = Signer::eddsa("k");
  let jwks = format!("{}jwks/", idp.issuer());
  idp.provider(&idp.issuer(), &jwks, testkit::jwks(&[&s]));
  let app = env.app(ServerConfig::default().access(Some(access.clone())));
  let r =
    with_token(&app, &s.sign(&https_claims(&idp)), "/v1/collections").await;
  assert_eq!(r.0, StatusCode::UNAUTHORIZED, "{}", r.1);
  assert!(idp.hits().is_empty());
  let iss = access.current().issuers[0].clone();
  let e = access.issuer_keys(&iss).last_error().unwrap();
  assert!(e.contains("not signed by a CA this machine trusts"), "{e}");
}

/// Over HTTPS (the server's own TLS), requests still carry the peer's
/// address: the proxy's identity headers count from a trusted address,
/// and not from others.
#[test]
fn proxy_headers_count_over_https_connections() {
  let env = Env::new("tls-proxy");
  let pki = crate::tls::test_pki::pki(&env.dir);
  let rt = tokio::runtime::Builder::new_multi_thread()
    .worker_threads(1)
    .enable_all()
    .build()
    .unwrap();
  let serve = |trusted: &str| {
    let text = format!(
      "[proxy]\ntrusted = [\"{trusted}\"]\n[[proxy.rule]]\nclaim = \
       \"username\"\nvalue = \"ann\"\nrole = \"read\"\n"
    );
    let cfg = ServerConfig::default()
      .access(Some(Access::from_toml(&text).unwrap()))
      .tls(Some(crate::TlsConfig::new(&pki.cert, &pki.key)));
    let listener = rt
      .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
      .unwrap();
    let port = listener.local_addr().unwrap().port();
    rt.spawn(crate::serve(
      listener,
      AppState::new(env.db.clone(), cfg),
      std::future::pending(),
      std::future::pending(),
    ));
    port
  };
  let client = crate::client::HttpClient::new(crate::client::TlsClientConfig {
    ca: Some(pki.ca.clone()),
    ..Default::default()
  });
  let status = |port: u16| {
    let url = format!("https://127.0.0.1:{port}/v1/collections");
    let h = [("X-authentik-username", "ann")];
    client.request("GET", &url, &h, None).unwrap().status
  };
  assert_eq!(status(serve("127.0.0.1")), 200);
  assert_eq!(status(serve("10.9.9.9")), 401);
  rt.shutdown_timeout(Duration::from_secs(2));
}
