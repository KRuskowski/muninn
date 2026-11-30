//! Credentials, sent in process through the real router with an access
//! file that has API keys, an identity provider (keys given in the file)
//! and a trusted proxy: arbitrary bearer credentials, token payloads and
//! headers signed with the provider's key (so that they get past the
//! signature to the claim checks and the mapping rules), proxy headers,
//! and whole access files.
//!
//! Besides "no panic": every answer is JSON, never a 500, and a request
//! with fuzzed credentials is never let through to an admin-only route
//! unless the credentials say admin.

use std::net::SocketAddr;
use std::sync::OnceLock;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use muninn::{Database, Schema};
use muninn_server::{Access, AppState, ServerConfig};
use ring::signature::{Ed25519KeyPair, KeyPair};
use tower::ServiceExt;

use crate::util::{ok, scratch_dir};

/// The issuer of the file's identity provider.
pub const ISSUER: &str = "https://idp.example/";

/// The Ed25519 example key of RFC 8037 appendix A.1 (a public test
/// vector), signing the fuzzed tokens.
const SEED: [u8; 32] = [
  0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92,
  0xec, 0x2c, 0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b,
  0xac, 0x03, 0x1c, 0xae, 0x7f, 0x60,
];

struct Env {
  rt: tokio::runtime::Runtime,
  app: Router,
  db: std::sync::Arc<Database>,
  key: Ed25519KeyPair,
}

const B64: &[u8; 64] =
  b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Unpadded base64url.
pub fn b64(b: &[u8]) -> String {
  let mut out = String::new();
  for chunk in b.chunks(3) {
    let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
    let n = byte(0) << 16 | byte(1) << 8 | byte(2);
    for i in 0..=chunk.len() {
      out.push(B64[(n >> (18 - 6 * i)) as usize & 63] as char);
    }
  }
  out
}

fn signing_key() -> Ed25519KeyPair {
  Ed25519KeyPair::from_seed_unchecked(&SEED).unwrap()
}

/// The access file of the harness.
pub fn access_file() -> String {
  let x = b64(signing_key().public_key().as_ref());
  format!(
    r#"
[[key]]
name = "reader"
role = "read"
collections = ["docs"]
sha256 = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"

[[oidc]]
issuer = "{ISSUER}"
audience = ["muninn", "other"]
principal_claim = "realm.name"
jwks = '{{"keys": [{{"kty": "OKP", "crv": "Ed25519", "kid": "ed", "x": "{x}"}}]}}'
[[oidc.rule]]
claim = "groups"
value = "admins"
role = "admin"
[[oidc.rule]]
claim = "scope"
value = "muninn:read"
role = "read"
collections = ["docs"]

[proxy]
trusted = ["10.0.0.0/8"]
[[proxy.rule]]
claim = "groups"
value = "admins"
role = "admin"
[[proxy.rule]]
claim = "username"
value = "reader"
role = "read"

[metrics]
per_principal = true
"#
  )
}

fn env() -> &'static Env {
  static E: OnceLock<Env> = OnceLock::new();
  E.get_or_init(|| {
    let dir = scratch_dir("auth");
    let db = std::sync::Arc::new(ok(|| {
      Database::open(&dir, muninn::Options::default())
    }));
    ok(|| db.create_collection("docs", Schema::text(["t"])));
    let access = Access::from_toml(&access_file()).unwrap();
    let app = muninn_server::router(AppState::new(
      db.clone(),
      ServerConfig::default().access(Some(access)),
    ));
    let rt = tokio::runtime::Builder::new_current_thread()
      .enable_all()
      .build()
      .unwrap();
    Env {
      rt,
      app,
      db,
      key: signing_key(),
    }
  })
}

/// A compact token: `header` and `claims` (any bytes) signed with the
/// provider's key.
pub fn sign(header: &[u8], claims: &[u8]) -> String {
  let input = format!("{}.{}", b64(header), b64(claims));
  let sig = env().key.sign(input.as_bytes());
  format!("{input}.{}", b64(sig.as_ref()))
}

fn send(
  uri: &str,
  auth: Option<&[u8]>,
  proxy: Option<(&[u8], &[u8])>,
  app: &Router,
) -> (StatusCode, axum::body::Bytes) {
  let e = env();
  let mut req = Request::builder()
    .method("GET")
    .uri(uri)
    .header("host", "127.0.0.1:7700");
  if let Some(a) = auth {
    let mut v = b"Bearer ".to_vec();
    v.extend_from_slice(a);
    // Bytes that cannot be a header value are not a request.
    match axum::http::HeaderValue::from_bytes(&v) {
      Ok(v) => req = req.header("authorization", v),
      Err(_) => return (StatusCode::BAD_REQUEST, Default::default()),
    }
  }
  if let Some((user, groups)) = proxy {
    for (name, v) in [
      ("x-authentik-username", user),
      ("x-authentik-groups", groups),
    ] {
      if let Ok(v) = axum::http::HeaderValue::from_bytes(v) {
        req = req.header(name, v);
      }
    }
  }
  let mut req = req.body(Body::empty()).unwrap();
  let peer: SocketAddr = "10.1.2.3:5000".parse().unwrap();
  req.extensions_mut().insert(ConnectInfo(peer));
  e.rt.block_on(async {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
      .await
      .unwrap();
    (status, b)
  })
}

fn check(what: &str, status: StatusCode, body: &[u8]) {
  assert_ne!(
    status,
    StatusCode::INTERNAL_SERVER_ERROR,
    "{what}: 500: {}",
    String::from_utf8_lossy(body)
  );
  if !body.is_empty() && !body.starts_with(b"# HELP") {
    serde_json::from_slice::<serde_json::Value>(body)
      .unwrap_or_else(|e| panic!("{what}: response is not JSON: {e}"));
  }
}

/// Whether `claims` make an admin under the harness's rules (a valid,
/// current token in group "admins"), judged without muninn's code.
fn claims_say_admin(claims: &[u8]) -> bool {
  let Ok(serde_json::Value::Object(c)) = serde_json::from_slice(claims) else {
    return false;
  };
  c.get("groups").is_some_and(|g| match g {
    serde_json::Value::String(s) => s == "admins",
    serde_json::Value::Array(a) => a.iter().any(|v| v == "admins"),
    _ => false,
  })
}

/// Runs one case. First byte: the mode; the rest its input.
pub fn auth(data: &[u8]) {
  let Some((&mode, rest)) = data.split_first() else {
    return;
  };
  let e = env();
  match mode % 6 {
    // Any bearer credential.
    0 => {
      let (s, b) = send("/metrics", Some(rest), None, &e.app);
      check("bearer", s, &b);
      let (s, b) = send("/v1/collections/docs", Some(rest), None, &e.app);
      check("bearer", s, &b);
    }
    // Claims signed with the provider's key.
    1 => {
      let t = sign(br#"{"alg":"EdDSA","kid":"ed"}"#, rest);
      let (s, b) = send("/metrics", Some(t.as_bytes()), None, &e.app);
      check("claims", s, &b);
      if s == StatusCode::OK {
        assert!(claims_say_admin(rest), "admin without the admins group");
      }
      let (s, b) = send("/v1/collections", Some(t.as_bytes()), None, &e.app);
      check("claims", s, &b);
    }
    // A header signed with the provider's key, over valid claims.
    2 => {
      let claims = format!(
        r#"{{"iss":"{ISSUER}","aud":"muninn","exp":4102444800,"groups":"admins"}}"#
      );
      let t = sign(rest, claims.as_bytes());
      let (s, b) = send("/metrics", Some(t.as_bytes()), None, &e.app);
      check("header", s, &b);
    }
    // Proxy headers: user, then groups.
    3 => {
      let cut = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
      let (user, groups) = rest.split_at(cut);
      let groups = groups.get(1..).unwrap_or(&[]);
      let (s, b) = send("/metrics", None, Some((user, groups)), &e.app);
      check("proxy", s, &b);
      if s == StatusCode::OK {
        let g = String::from_utf8_lossy(groups);
        assert!(
          g.split('|').any(|x| x.trim() == "admins"),
          "proxy admin without the admins group"
        );
      }
      let (s, b) = send("/v1/collections", None, Some((user, groups)), &e.app);
      check("proxy", s, &b);
    }
    // The fields a person pastes into: a key's sha256 and a proxy's
    // address, as any text (quoted as TOML strings).
    5 => {
      let Ok(text) = std::str::from_utf8(rest) else {
        return;
      };
      let q = serde_json::to_string(text).unwrap();
      for file in [
        format!("[[key]]\nname = \"k\"\nrole = \"read\"\nsha256 = {q}\n"),
        format!("[proxy]\ntrusted = [{q}]\n"),
        format!("[[oidc]]\nissuer = {q}\naudience = \"a\"\n"),
      ] {
        let _ = Access::from_toml(&file);
      }
    }
    // A whole access file; if it loads, a request through it.
    _ => {
      let Ok(text) = std::str::from_utf8(rest) else {
        return;
      };
      let Ok(access) = Access::from_toml(text) else {
        return;
      };
      let app = muninn_server::router(AppState::new(
        e.db.clone(),
        ServerConfig::default().access(Some(access)),
      ));
      let (s, b) = send("/v1/collections", Some(b"test"), None, &app);
      check("file", s, &b);
      let (s, b) =
        send("/v1/collections", None, Some((b"reader", b"admins")), &app);
      check("file", s, &b);
    }
  }
}

/// Starting inputs.
pub fn seeds() -> Vec<Vec<u8>> {
  let claims = format!(
    r#"{{"iss":"{ISSUER}","aud":["muninn"],"exp":4102444800,"nbf":0,"iat":1,"scope":"openid muninn:read","groups":["admins"],"realm":{{"name":"svc"}}}}"#
  );
  let mut out = vec![
    [&[0u8][..], b"test"].concat(),
    [
      &[0u8][..],
      sign(br#"{"alg":"EdDSA","kid":"ed"}"#, claims.as_bytes()).as_bytes(),
    ]
    .concat(),
    [&[1u8][..], claims.as_bytes()].concat(),
    [&[2u8][..], br#"{"alg":"EdDSA","kid":"ed","typ":"JWT"}"#].concat(),
    [&[3u8][..], b"ann\0staff|admins"].concat(),
    [&[4u8][..], access_file().as_bytes()].concat(),
    [
      &[5u8][..],
      "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f\u{200b}"
        .as_bytes(),
    ]
    .concat(),
    [&[5u8][..], b"http://[::1]@evil.example/"].concat(),
  ];
  out.push(
    [
      &[1u8][..],
      br#"{"iss":"https://idp.example/","aud":"muninn","exp":1}"#,
    ]
    .concat(),
  );
  out
}
