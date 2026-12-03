//! Who may use the server, and for what: API keys, tokens of identity
//! providers (OpenID Connect), identity headers of a trusted proxy, the
//! roles and collections they grant, and the audit log.
//!
//! Every request passes [`authenticate`]: it identifies the principal,
//! checks the role its route needs (see [`routes`]) on the collection it
//! names, and hands the principal to the handler, which filters listings
//! by it. [`audit`] writes one line per request.

pub(crate) mod jwt;
pub(crate) mod oidc;
pub(crate) mod policy;
pub(crate) mod routes;
#[cfg(test)]
pub(crate) mod testkit;

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{
  ConnectInfo, FromRequestParts, MatchedPath, RawPathParams, Request, State,
};
use axum::http::HeaderMap;
use axum::http::header::AUTHORIZATION;
use axum::http::request::Parts;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::error::{ApiError, ErrorCode};
use crate::server::AppState;
use jwt::TokenError;
use oidc::{Fetch, IssuerKeys, Want};
use policy::{Kind, Policy, Principal, Role};
use routes::{Need, Target};

/// The tracing target of the audit log.
pub(crate) const AUDIT_TARGET: &str = "muninn::audit";

/// The default interval between checks of the access file for changes.
pub(crate) const DEFAULT_RELOAD_INTERVAL: Duration = Duration::from_secs(2);

/// Tokens verified recently, so that a client sending the same token many
/// times pays for its signature check once. An entry lives at most this
/// long (so a key the provider withdraws stops working soon) and never
/// past the token's expiry.
const TOKEN_CACHE_TTL: Duration = Duration::from_secs(300);
/// Entries of the token cache; when full, it is emptied.
const TOKEN_CACHE_MAX: usize = 4096;

/// The SHA-256 digest of `b`.
pub(crate) fn sha256(b: &[u8]) -> [u8; 32] {
  let d = ring::digest::digest(&ring::digest::SHA256, b);
  let mut out = [0u8; 32];
  out.copy_from_slice(d.as_ref());
  out
}

/// Lowercase hexadecimal.
pub(crate) fn hex(b: &[u8]) -> String {
  b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A new random API key: `muninn_` and 43 base64url characters (256
/// bits from the operating system's random source).
pub(crate) fn new_key() -> Result<String, String> {
  use ring::rand::SecureRandom;
  let mut b = [0u8; 32];
  ring::rand::SystemRandom::new()
    .fill(&mut b)
    .map_err(|_| "the operating system's random source failed")?;
  Ok(format!("muninn_{}", jwt::b64url_encode(&b)))
}

/// Compares two byte strings in time that depends only on their lengths.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
  let mut diff = u8::from(a.len() != b.len());
  for i in 0..a.len().max(b.len()) {
    let x = a.get(i).copied().unwrap_or(0);
    let y = b.get(i).copied().unwrap_or(0);
    diff |= x ^ y;
  }
  diff == 0
}

fn unix_now() -> f64 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0.0, |d| d.as_secs_f64())
}

/// A failure to load an access file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccessError {
  message: String,
}

impl std::fmt::Display for AccessError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(&self.message)
  }
}

impl std::error::Error for AccessError {}

struct CachedToken {
  principal: Arc<Principal>,
  /// Unix time the token stops being valid (expiry plus leeway).
  valid_until: f64,
  added: Instant,
  generation: u64,
}

struct ReloadState {
  interval: Duration,
  last_check: Option<Instant>,
  checking: bool,
  digest: [u8; 32],
  /// Why the newest version of the file is not in force, if it is not.
  last_error: Option<String>,
  /// When that was last logged, and how often it was.
  last_logged: Option<Instant>,
  errors_logged: u64,
  /// How often a file that still does not load is logged again.
  repeat: Duration,
  /// Tests: a wait inside each check, so that one can be abandoned.
  #[cfg(test)]
  pause: Duration,
  /// When rules were last loaded (Unix time).
  loaded_unix: f64,
}

/// How often the error of a file that still does not load is logged
/// again.
const RELOAD_ERROR_REPEAT: Duration = Duration::from_secs(60);

/// Ends a check of the access file however the check ends: normally, by a
/// panic, or because the request waiting for it went away.
struct Checking<'a>(&'a Access);

impl Drop for Checking<'_> {
  fn drop(&mut self) {
    self.0.reload_state().checking = false;
  }
}

struct AccessInner {
  path: Option<PathBuf>,
  /// The rules in force and their generation (bumped by every reload).
  current: RwLock<(u64, Arc<Policy>)>,
  reload: Mutex<ReloadState>,
  /// Key caches by [`policy::Issuer::cache_key`]; they survive reloads.
  issuers: Mutex<HashMap<String, Arc<IssuerKeys>>>,
  fetch: Arc<dyn Fetch>,
  tokens: Mutex<HashMap<[u8; 32], CachedToken>>,
  generation: AtomicU64,
}

/// The access rules of a server: API keys with roles and collections,
/// identity providers whose tokens it accepts, and a proxy whose identity
/// headers it trusts, loaded from an access file (TOML; see
/// `docs/access.example.toml`). Set it with [`ServerConfig::access`].
///
/// An access file loaded with [`Access::load`] is read again when it
/// changes; a new version that does not load is logged and the previous
/// rules stay in force. Cheap to clone (clones share the rules).
///
/// [`ServerConfig::access`]: crate::ServerConfig::access
#[derive(Clone)]
pub struct Access {
  inner: Arc<AccessInner>,
}

impl std::fmt::Debug for Access {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Access")
      .field("path", &self.inner.path)
      .field("rules", &self.current().summary())
      .finish()
  }
}

impl Access {
  fn build(
    path: Option<PathBuf>,
    text: &[u8],
    fetch: Arc<dyn Fetch>,
  ) -> Result<Access, AccessError> {
    let err = |message: String| AccessError { message };
    let s = std::str::from_utf8(text)
      .map_err(|_| err("the access file is not UTF-8 text".into()))?;
    let policy = policy::parse(s).map_err(err)?;
    Ok(Access {
      inner: Arc::new(AccessInner {
        path,
        current: RwLock::new((0, Arc::new(policy))),
        reload: Mutex::new(ReloadState {
          interval: DEFAULT_RELOAD_INTERVAL,
          last_check: Some(Instant::now()),
          checking: false,
          digest: sha256(text),
          last_error: None,
          last_logged: None,
          errors_logged: 0,
          repeat: RELOAD_ERROR_REPEAT,
          #[cfg(test)]
          pause: Duration::ZERO,
          loaded_unix: unix_now(),
        }),
        issuers: Mutex::new(HashMap::new()),
        fetch,
        tokens: Mutex::new(HashMap::new()),
        generation: AtomicU64::new(0),
      }),
    })
  }

  /// Loads the access file at `path`. The server checks it for changes
  /// every 2 seconds (see [`Access::reload_interval`]).
  pub fn load(path: impl AsRef<Path>) -> Result<Access, AccessError> {
    let path = path.as_ref();
    let text = std::fs::read(path).map_err(|e| AccessError {
      message: format!("reading {}: {e}", path.display()),
    })?;
    Self::build(Some(path.to_path_buf()), &text, default_fetch()).map_err(|e| {
      AccessError {
        message: format!("{}: {}", path.display(), e.message),
      }
    })
  }

  /// Access rules from the text of an access file (never reloaded).
  pub fn from_toml(text: &str) -> Result<Access, AccessError> {
    Self::build(None, text.as_bytes(), default_fetch())
  }

  /// Sets how often a loaded file is checked for changes (default 2 s;
  /// zero checks before every request).
  pub fn reload_interval(self, interval: Duration) -> Self {
    self.reload_state().interval = interval;
    self
  }

  /// The file the rules come from, if they were loaded from one.
  pub fn path(&self) -> Option<&Path> {
    self.inner.path.as_deref()
  }

  /// The same rules with another fetcher (tests).
  #[cfg(test)]
  pub(crate) fn with_fetch(text: &str, fetch: Arc<dyn Fetch>) -> Access {
    Self::build(None, text.as_bytes(), fetch).unwrap()
  }

  fn reload_state(&self) -> std::sync::MutexGuard<'_, ReloadState> {
    self.inner.reload.lock().unwrap_or_else(|e| e.into_inner())
  }

  /// The rules in force now (without checking the file).
  pub(crate) fn current(&self) -> Arc<Policy> {
    self.generation_and_policy().1
  }

  fn generation_and_policy(&self) -> (u64, Arc<Policy>) {
    let g = self.inner.current.read().unwrap_or_else(|e| e.into_inner());
    (g.0, g.1.clone())
  }

  /// Warnings about the rules in force (risky but valid settings).
  pub(crate) fn warnings(&self) -> Vec<String> {
    self.current().warnings.clone()
  }

  /// A one-line summary of the rules in force.
  pub(crate) fn summary(&self) -> String {
    self.current().summary()
  }

  /// Checks the file for changes every reload interval, forever (see
  /// [`crate::serve`], which runs it; requests also check when it is due,
  /// for routers served another way).
  pub(crate) async fn watch(self) {
    if self.inner.path.is_none() {
      return;
    }
    loop {
      let wait = self.reload_state().interval.max(Duration::from_millis(100));
      tokio::time::sleep(wait).await;
      self.policy().await;
    }
  }

  /// The rules in force, after reading the file again if it is due.
  async fn policy(&self) -> (u64, Arc<Policy>) {
    if let Some(path) = &self.inner.path {
      let due = {
        let mut r = self.reload_state();
        let due =
          !r.checking && r.last_check.is_none_or(|t| t.elapsed() >= r.interval);
        if due {
          r.checking = true;
          r.last_check = Some(Instant::now());
        }
        due
      };
      if due {
        let _done = Checking(self);
        #[cfg(test)]
        {
          let pause = self.reload_state().pause;
          if !pause.is_zero() {
            tokio::time::sleep(pause).await;
          }
        }
        let p = path.clone();
        let read = crate::server::blocking(move || Ok(std::fs::read(&p)))
          .await
          .unwrap_or_else(|e| Err(std::io::Error::other(e.message)));
        self.apply(read);
      }
    }
    self.generation_and_policy()
  }

  /// Installs a new version of the file, or logs why it cannot (again
  /// every minute while it still cannot).
  fn apply(&self, read: std::io::Result<Vec<u8>>) {
    let path = self.inner.path.as_deref().unwrap_or(Path::new("-"));
    let mut r = self.reload_state();
    let outcome = match read {
      Err(e) => Err(format!("cannot read it: {e}")),
      Ok(text) => {
        let digest = sha256(&text);
        if digest == r.digest {
          match &r.last_error {
            None => return,
            Some(e) => Err(e.clone()),
          }
        } else {
          r.digest = digest;
          match std::str::from_utf8(&text) {
            Err(_) => Err("the access file is not UTF-8 text".to_string()),
            // A bug in the parser must not stop reloads for good.
            Ok(s) => std::panic::catch_unwind(|| policy::parse(s))
              .unwrap_or_else(|_| {
                Err(
                  "muninn failed while reading it (a bug; please report \
                   it)"
                    .into(),
                )
              }),
          }
        }
      }
    };
    match outcome {
      Ok(p) => {
        r.last_error = None;
        r.last_logged = None;
        r.loaded_unix = unix_now();
        drop(r);
        tracing::info!(
          "access rules reloaded from {}: {}",
          path.display(),
          p.summary()
        );
        for w in &p.warnings {
          tracing::warn!("{}: {w}", path.display());
        }
        let g = self.inner.generation.fetch_add(1, Ordering::AcqRel) + 1;
        *self
          .inner
          .current
          .write()
          .unwrap_or_else(|e| e.into_inner()) = (g, Arc::new(p));
        self.tokens().clear();
      }
      Err(e) => {
        let again = r.last_error.as_ref() == Some(&e)
          && r.last_logged.is_some_and(|t| t.elapsed() < r.repeat);
        if !again {
          tracing::error!(
            "{}: {e}; the access rules loaded before stay in force until \
             it is fixed",
            path.display()
          );
          r.last_logged = Some(Instant::now());
          r.errors_logged += 1;
        }
        r.last_error = Some(e);
      }
    }
  }

  /// For `/metrics`: whether the newest version of the file failed to
  /// load, and when rules were last loaded (Unix time). `None` for rules
  /// not loaded from a file.
  pub(crate) fn reload_status(&self) -> Option<(bool, f64)> {
    self.inner.path.as_ref()?;
    let r = self.reload_state();
    Some((r.last_error.is_some(), r.loaded_unix))
  }

  fn tokens(
    &self,
  ) -> std::sync::MutexGuard<'_, HashMap<[u8; 32], CachedToken>> {
    self.inner.tokens.lock().unwrap_or_else(|e| e.into_inner())
  }

  fn issuer_keys(&self, iss: &policy::Issuer) -> Arc<IssuerKeys> {
    let mut m = self.inner.issuers.lock().unwrap_or_else(|e| e.into_inner());
    m.entry(iss.cache_key()).or_default().clone()
  }

  /// Verifies a bearer token of one of the policy's identity providers
  /// and maps its claims to grants.
  async fn verify_token(
    &self,
    generation: u64,
    policy: &Policy,
    token: &str,
  ) -> Result<Arc<Principal>, TokenError> {
    let digest = sha256(token.as_bytes());
    let now = unix_now();
    {
      let cache = self.tokens();
      if let Some(c) = cache.get(&digest)
        && c.generation == generation
        && now < c.valid_until
        && c.added.elapsed() < TOKEN_CACHE_TTL
      {
        return Ok(c.principal.clone());
      }
    }
    let t = jwt::decode(token)?;
    let Some(Value::String(iss_name)) = t.claims.get("iss") else {
      return Err(TokenError::Claim("the token has no \"iss\" claim".into()));
    };
    let Some(iss) = policy.issuers.iter().find(|i| i.issuer == *iss_name)
    else {
      return Err(TokenError::Issuer(format!(
        "tokens issued by {iss_name:?} are not accepted here"
      )));
    };
    let cache = self.issuer_keys(iss);
    let keys = cache.get(iss, &self.inner.fetch, Want::Current).await?;
    match t.verify(&keys) {
      Err(TokenError::UnknownKey(_)) => {
        // Perhaps rotated: ask the provider (rate-limited).
        let keys = cache.get(iss, &self.inner.fetch, Want::Newer).await?;
        t.verify(&keys)?;
      }
      r => r?,
    }
    let leeway = iss.leeway.as_secs_f64();
    jwt::check_claims(
      &t.claims,
      &jwt::Expect {
        issuer: &iss.issuer,
        audiences: &iss.audiences,
        now,
        leeway,
      },
    )?;
    let principal = Arc::new(Principal {
      kind: Kind::Token,
      name: principal_name(&t.claims, &iss.principal_claim),
      grants: policy::grants(&iss.rules, &t.claims),
      token: Some((iss.issuer.clone(), claim_text(&t.claims, "sub"))),
    });
    let exp = t.claims.get("exp").and_then(Value::as_f64).unwrap_or(now);
    let mut cache = self.tokens();
    if cache.len() >= TOKEN_CACHE_MAX {
      cache.clear();
    }
    cache.insert(
      digest,
      CachedToken {
        principal: principal.clone(),
        valid_until: exp + leeway,
        added: Instant::now(),
        generation,
      },
    );
    Ok(principal)
  }
}

/// The HTTPS fetcher of identity-provider keys.
fn default_fetch() -> Arc<dyn Fetch> {
  Arc::new(oidc::HttpFetch)
}

/// The text of a claim value (strings as they are, numbers as written).
fn value_text(v: &Value) -> Option<String> {
  match v {
    Value::String(s) if !s.is_empty() => Some(s.clone()),
    Value::Number(n) => Some(n.to_string()),
    _ => None,
  }
}

/// The text of claim `name`, or `-`.
fn claim_text(claims: &Map<String, Value>, name: &str) -> String {
  policy::claim(claims, name)
    .and_then(value_text)
    .unwrap_or_else(|| "-".into())
}

/// The token's name for logs and metrics: claim `name`, else `sub`, else
/// the client (`azp`, `client_id`), else `(no subject)`.
fn principal_name(claims: &Map<String, Value>, name: &str) -> String {
  [name, "sub", "azp", "client_id"]
    .iter()
    .find_map(|n| policy::claim(claims, n).and_then(value_text))
    .unwrap_or_else(|| "(no subject)".into())
}

// ---------------------------------------------------------------------
// The middleware
// ---------------------------------------------------------------------

static OPEN: LazyLock<Arc<Principal>> =
  LazyLock::new(|| Arc::new(Principal::open()));
static NOBODY: LazyLock<Arc<Principal>> =
  LazyLock::new(|| Arc::new(Principal::nobody()));
/// The `--api-key`.
static LEGACY_KEY: LazyLock<Arc<Principal>> = LazyLock::new(|| {
  Arc::new(Principal {
    kind: Kind::Key,
    name: "api-key".into(),
    grants: vec![policy::Grant::admin()],
    token: None,
  })
});

/// What [`authenticate`] learnt about a request, for the audit log and the
/// per-principal metrics (in the response's extensions).
#[derive(Clone)]
pub(crate) struct AuditInfo {
  pub principal: Arc<Principal>,
  pub collection: Option<String>,
  /// Count this request in the per-principal metrics.
  pub per_principal: bool,
}

/// The message of a 401 on a server that has only `--api-key`.
const LEGACY_MISSING: &str =
  "missing or wrong API key; send \"Authorization: Bearer <key>\"";

fn unauthenticated(message: impl Into<String>) -> ApiError {
  ApiError::new(ErrorCode::Unauthenticated, message)
}

/// The credential of `Authorization: Bearer <credential>`, if the request
/// has one (other schemes, such as `Basic` from a proxy, do not count).
fn bearer(headers: &HeaderMap) -> Option<&str> {
  let h = headers.get(AUTHORIZATION)?.to_str().ok()?.trim();
  let (scheme, rest) = h.split_once(' ')?;
  scheme
    .eq_ignore_ascii_case("bearer")
    .then(|| rest.trim())
    .filter(|t| !t.is_empty())
}

/// A header's text: UTF-8 without control characters. `Err` if the
/// header appears more than once: a proxy that appends its value instead
/// of replacing it would leave a client's copy first.
fn header_text(
  headers: &HeaderMap,
  name: &axum::http::HeaderName,
) -> Result<Option<String>, ApiError> {
  let mut all = headers.get_all(name).iter();
  let Some(v) = all.next() else {
    return Ok(None);
  };
  if all.next().is_some() {
    tracing::warn!(
      "a request from the trusted proxy has the {name} header more than \
       once; refused (the proxy must replace it, not append to it)"
    );
    return Err(unauthenticated(format!(
      "the {name} header appears more than once; the proxy must replace \
       it, not add to it"
    )));
  }
  let Ok(s) = std::str::from_utf8(v.as_bytes()) else {
    return Ok(None);
  };
  let s = s.trim();
  Ok((!s.is_empty() && !s.chars().any(char::is_control)).then(|| s.to_string()))
}

/// The peer's address (set by [`crate::serve`], or by
/// `into_make_service_with_connect_info::<SocketAddr>()` under
/// `axum::serve`).
fn peer_ip(parts: &Parts) -> Option<IpAddr> {
  parts
    .extensions
    .get::<ConnectInfo<SocketAddr>>()
    .map(|c| c.0.ip())
}

/// The principal of a request from a trusted proxy: from one of its
/// addresses and, if configured, with its secret header.
fn proxy_principal(
  proxy: &policy::Proxy,
  parts: &Parts,
) -> Result<Option<Principal>, ApiError> {
  let Some(ip) = peer_ip(parts) else {
    return Ok(None);
  };
  if !proxy.trusted.iter().any(|c| c.contains(ip)) {
    return Ok(None);
  }
  if let Some((name, digest)) = &proxy.secret {
    let given = header_text(&parts.headers, name)?;
    let ok =
      given.is_some_and(|g| constant_time_eq(&sha256(g.as_bytes()), digest));
    if !ok {
      tracing::debug!(
        "a request from {ip} lacks the proxy's secret header {name}; its \
         identity headers are ignored"
      );
      return Ok(None);
    }
  }
  let Some(user) = header_text(&parts.headers, &proxy.user_header)? else {
    tracing::debug!(
      "a request from the trusted proxy {ip} has no {} header",
      proxy.user_header
    );
    return Ok(None);
  };
  let groups: Vec<Value> = header_text(&parts.headers, &proxy.groups_header)?
    .map(|g| {
      g.split(proxy.separator.as_str())
        .map(str::trim)
        .filter(|g| !g.is_empty())
        .map(|g| Value::String(g.into()))
        .collect()
    })
    .unwrap_or_default();
  let claims = json!({"username": user, "groups": groups});
  let Some(claims) = claims.as_object() else {
    return Ok(None);
  };
  Ok(Some(Principal {
    kind: Kind::Proxy,
    grants: policy::grants(&proxy.rules, claims),
    name: user,
    token: None,
  }))
}

/// Who sent the request.
async fn identify(
  st: &AppState,
  parts: &Parts,
) -> Result<(Arc<Principal>, bool), ApiError> {
  let legacy = st.cfg.api_key.as_deref();
  let Some(access) = st.cfg.access.as_ref() else {
    let Some(key) = legacy else {
      return Ok((OPEN.clone(), false));
    };
    return match bearer(&parts.headers) {
      Some(t) if constant_time_eq(t.as_bytes(), key.as_bytes()) => {
        Ok((LEGACY_KEY.clone(), false))
      }
      _ => Err(unauthenticated(LEGACY_MISSING)),
    };
  };
  let (generation, policy) = access.policy().await;
  let per = policy.per_principal_metrics;
  if let Some(token) = bearer(&parts.headers) {
    if legacy.is_some_and(|k| constant_time_eq(token.as_bytes(), k.as_bytes()))
    {
      return Ok((LEGACY_KEY.clone(), per));
    }
    if jwt::looks_like_jwt(token) && !policy.issuers.is_empty() {
      return match access.verify_token(generation, &policy, token).await {
        Ok(p) => Ok((p, per)),
        Err(e) => {
          tracing::debug!("refused a token: {e}");
          // Why the keys are missing (URLs, network errors) is for the
          // log, which has it, not for clients.
          let why = match e {
            TokenError::Keys(_) => {
              "the identity provider's keys are not available right now \
               (the server log says why)"
                .to_string()
            }
            e => e.to_string(),
          };
          Err(
            unauthenticated(format!("the token is not accepted: {why}"))
              .with_challenge("Bearer error=\"invalid_token\""),
          )
        }
      };
    }
    let digest = sha256(token.as_bytes());
    let mut found = None;
    // Every key is compared, in constant time.
    for k in &policy.keys {
      if constant_time_eq(&k.hash, &digest) {
        found = Some(k.principal.clone());
      }
    }
    return match found {
      Some(p) => Ok((p, per)),
      None => Err(
        unauthenticated("the API key is not valid")
          .with_challenge("Bearer error=\"invalid_token\""),
      ),
    };
  }
  if let Some(proxy) = &policy.proxy
    && let Some(p) = proxy_principal(proxy, parts)?
  {
    return Ok((Arc::new(p), per));
  }
  Err(unauthenticated(
    "credentials are missing; send \"Authorization: Bearer <API key or \
     token>\"",
  ))
}

pub(crate) fn forbidden(
  p: &Principal,
  role: Role,
  target: Target,
  collection: Option<&str>,
) -> ApiError {
  let what = match (target, collection) {
    (Target::Collection, Some(c)) => format!("on collection {c:?}"),
    (Target::Each, _) => "on any collection".into(),
    _ => "on every collection".into(),
  };
  let have = if p.grants.is_empty() {
    "no permissions".to_string()
  } else {
    p.grants
      .iter()
      .map(|g| match &g.collections {
        policy::Collections::All => {
          format!("{} on all collections", g.role.name())
        }
        policy::Collections::Only(c) => {
          format!("{} on {}", g.role.name(), c.join(", "))
        }
      })
      .collect::<Vec<_>>()
      .join("; ")
  };
  ApiError::new(
    ErrorCode::Forbidden,
    format!(
      "{} may not do this: it needs the {} role {what}, and has {have}",
      p.describe(),
      role.name()
    ),
  )
}

fn with_info(mut resp: Response, info: AuditInfo) -> Response {
  resp.extensions_mut().insert(info);
  resp
}

/// Identifies the principal of every request and checks the role its
/// route needs; refuses with 401 (no or invalid credentials) or 403 (not
/// allowed). Passes the principal to the handler as an extension.
pub(crate) async fn authenticate(
  State(st): State<AppState>,
  req: Request,
  next: Next,
) -> Response {
  let route = routes::classify(
    req.method().as_str(),
    req
      .extensions()
      .get::<MatchedPath>()
      .map(MatchedPath::as_str),
  );
  let (mut parts, body) = req.into_parts();
  // Without an access file there is no audit log and nobody with only
  // some collections: no need to look at the path.
  if st.cfg.access.is_none() && route.need != Need::Public {
    return match identify(&st, &parts).await {
      Ok((p, _)) => {
        parts.extensions.insert(p);
        next.run(Request::from_parts(parts, body)).await
      }
      Err(e) => e.into_response(),
    };
  }
  if route.need == Need::Public {
    parts.extensions.insert(NOBODY.clone());
    return next.run(Request::from_parts(parts, body)).await;
  }
  let collection = if route.target == Target::Collection {
    RawPathParams::from_request_parts(&mut parts, &st)
      .await
      .ok()
      .and_then(|p| {
        p.iter()
          .find(|(k, _)| *k == "name")
          .map(|(_, v)| v.to_string())
      })
  } else {
    None
  };
  let (principal, per_principal) = match identify(&st, &parts).await {
    Ok(p) => p,
    Err(e) => {
      // MCP clients learn where to sign in from the 401 (RFC 9728).
      let e = if route.path == "/mcp" {
        crate::mcp::http::challenge(&st, &parts.headers, e)
      } else {
        e
      };
      let info = AuditInfo {
        principal: NOBODY.clone(),
        collection,
        per_principal: false,
      };
      return with_info(e.into_response(), info);
    }
  };
  // Proxy identities ride on a browser session: no changes from other
  // sites.
  if principal.kind == Kind::Proxy
    && let Err(e) =
      crate::guard::check_same_origin_write(&parts.method, &parts.headers)
  {
    let info = AuditInfo {
      principal,
      collection,
      per_principal,
    };
    return with_info(e.into_response(), info);
  }
  if let Need::Role(role) = route.need {
    let ok = match route.target {
      Target::Server => principal.allows(role, None),
      // A name that cannot be decoded needs the role everywhere (the
      // handler then refuses it).
      Target::Collection => principal.allows(role, collection.as_deref()),
      Target::Each => principal.allows_some(role),
    };
    if !ok {
      let e = forbidden(&principal, role, route.target, collection.as_deref());
      let info = AuditInfo {
        principal,
        collection,
        per_principal,
      };
      return with_info(e.into_response(), info);
    }
  }
  parts.extensions.insert(principal.clone());
  let resp = next.run(Request::from_parts(parts, body)).await;
  with_info(
    resp,
    AuditInfo {
      principal,
      collection,
      per_principal,
    },
  )
}

/// The path of an unmatched request, shortened for the log.
fn short_path(p: &str) -> String {
  let mut s: String = p.chars().take(200).collect();
  if s.len() < p.len() {
    s.push_str("...");
  }
  s
}

/// Writes one line per request on the target `muninn::audit` when the
/// access file turns the audit log on (the default): principal kind and
/// name, method, route template, collection, status, duration and the
/// peer's address. Credentials are never logged.
pub(crate) async fn audit(
  State(st): State<AppState>,
  req: Request,
  next: Next,
) -> Response {
  let Some(access) = &st.cfg.access else {
    return next.run(req).await;
  };
  let policy = access.current();
  let route = req
    .extensions()
    .get::<MatchedPath>()
    .map(|m| m.as_str().to_string());
  if !policy.audit
    || (!policy.audit_health && route.as_deref() == Some("/v1/health"))
  {
    return next.run(req).await;
  }
  let route = route.unwrap_or_else(|| short_path(req.uri().path()));
  let method = req.method().clone();
  let peer = req
    .extensions()
    .get::<ConnectInfo<SocketAddr>>()
    .map_or("-".to_string(), |c| c.0.ip().to_string());
  let start = Instant::now();
  let resp = next.run(req).await;
  let took = crate::server::micros(start.elapsed());
  let info = resp.extensions().get::<AuditInfo>();
  let (kind, name, collection) = match info {
    Some(i) => (
      i.principal.kind.name(),
      i.principal.name.as_str(),
      i.collection.as_deref().unwrap_or("-"),
    ),
    None => ("anonymous", "-", "-"),
  };
  let (issuer, subject) = info
    .and_then(|i| i.principal.token.as_ref())
    .map_or(("-", "-"), |(i, s)| (i.as_str(), s.as_str()));
  tracing::info!(
    target: AUDIT_TARGET,
    kind,
    principal = ?name,
    subject = ?subject,
    issuer = ?issuer,
    method = %method,
    route = ?route,
    collection = ?collection,
    status = resp.status().as_u16(),
    duration_us = took,
    peer = %peer,
    "audit"
  );
  resp
}

#[cfg(test)]
mod tests;
