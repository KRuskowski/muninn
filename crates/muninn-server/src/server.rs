//! The router and its handlers.
//!
//! Every engine call (and the JSON parsing and encoding around it) runs
//! as blocking work (see `blocking`), so the async runtime keeps moving
//! bytes for other connections and is never held up by a search, an
//! fsync or a large body.

use std::collections::HashMap;
use std::path::{Component, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{
  Extension, FromRequestParts, Path, RawQuery, Request, State,
};
use axum::http::header::CONTENT_TYPE;
use axum::http::request::Parts;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodFilter, on};
use axum::{Router, handler::Handler};
use muninn::{BackupOptions, BackupReport, Collection, Database};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;

use crate::auth::policy::{Principal, Role};
use crate::auth::{self, Access, routes};
use crate::error::{ApiError, ErrorCode};
use crate::guard::{self, Limits};
use crate::mcp::{self, McpMode};
use crate::metrics::{self, Metrics};
use crate::model::{
  self, DocOut, ScanRequest, ScanResponse, SearchRequest, SearchResponse,
};
use crate::tls::TlsConfig;

/// Server settings. The defaults suit a server on 127.0.0.1.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ServerConfig {
  /// Largest accepted request body in bytes. Default 16 MiB.
  pub body_limit: usize,
  /// Longest line of an NDJSON bulk body. Default 1 MiB.
  pub bulk_line_limit: usize,
  /// Documents per write batch of the NDJSON bulk endpoint, unless the
  /// request sets `?batch=`. Default 1000.
  pub bulk_batch: usize,
  /// Request bodies held in memory at once, in bytes, over all requests
  /// (a parsed body takes several times its size). Requests beyond it get
  /// 503. Default 64 MiB.
  pub max_body_bytes_in_flight: usize,
  /// Open connections; further ones are closed at once. Default 512.
  pub max_connections: usize,
  /// Requests in flight; further ones get 503. Default 256.
  pub max_requests: usize,
  /// NDJSON bulk requests in flight; further ones get 503. Each reserves
  /// about 18 MiB of the in-flight body budget. Default 2.
  pub max_bulk: usize,
  /// Time for a client to send a request's headers, and the longest a
  /// keep-alive connection may sit idle. Default 10 s.
  pub header_timeout: Duration,
  /// Time for a client to send a whole (non-bulk) request body. Default
  /// 60 s.
  pub body_timeout: Duration,
  /// Longest pause between two parts of a bulk body. Default 30 s.
  pub bulk_idle_timeout: Duration,
  /// After a shutdown signal, how long open connections may take to
  /// finish before they are closed. Default 30 s.
  pub shutdown_timeout: Duration,
  /// Host names (lowercase, IPv6 without brackets) accepted in the `Host`
  /// and `Origin` headers; `"*"` accepts any `Host`, and any `Origin` only
  /// when an [`ServerConfig::api_key`] is set (from 1.2; without a key,
  /// `Origin` must name a listed host). Default `localhost`, `127.0.0.1`
  /// and `::1`.
  pub allowed_hosts: Vec<String>,
  /// When set, every request except `GET /v1/health` must carry
  /// `Authorization: Bearer <api_key>` (or other credentials that
  /// [`ServerConfig::access`] accepts). This key has the `admin` role on
  /// every collection.
  pub api_key: Option<String>,
  /// Users, roles and single sign-on: API keys with roles and collection
  /// lists, identity-provider tokens and trusted proxy headers (see
  /// [`Access`]). With neither this nor [`ServerConfig::api_key`], every
  /// request may do everything.
  pub access: Option<Access>,
  /// Directory `POST /v1/backup` writes backups into (paths in requests
  /// are resolved inside it). `None` turns the endpoint off.
  pub backup_dir: Option<PathBuf>,
  /// Serve HTTPS with these settings instead of plain HTTP. Default
  /// `None`. Added in 1.2.
  pub tls: Option<TlsConfig>,
  /// The Model Context Protocol endpoint `/mcp`, for AI agents: off
  /// (the default), with only the read tools, or with the write tools
  /// too. Added in 1.2.
  pub mcp: McpMode,
  /// The URL clients use to reach `/mcp`, when it differs from what the
  /// server sees (behind a reverse proxy that terminates TLS or adds a
  /// path prefix): named as the protected resource in the OAuth metadata
  /// of `/.well-known/oauth-protected-resource`. Default `None`: the
  /// scheme the server speaks and the request's `Host`. Added in 1.2.
  pub mcp_public_url: Option<String>,
}

impl Default for ServerConfig {
  fn default() -> Self {
    Self {
      body_limit: 16 << 20,
      bulk_line_limit: 1 << 20,
      bulk_batch: 1000,
      max_body_bytes_in_flight: 64 << 20,
      max_connections: 512,
      max_requests: 256,
      max_bulk: 2,
      header_timeout: Duration::from_secs(10),
      body_timeout: Duration::from_secs(60),
      bulk_idle_timeout: Duration::from_secs(30),
      shutdown_timeout: Duration::from_secs(30),
      allowed_hosts: ["localhost", "127.0.0.1", "::1"]
        .map(String::from)
        .to_vec(),
      api_key: None,
      access: None,
      backup_dir: None,
      tls: None,
      mcp: McpMode::Off,
      mcp_public_url: None,
    }
  }
}

impl ServerConfig {
  /// Sets [`ServerConfig::body_limit`].
  pub fn body_limit(mut self, bytes: usize) -> Self {
    self.body_limit = bytes;
    self
  }

  /// Sets [`ServerConfig::bulk_line_limit`].
  pub fn bulk_line_limit(mut self, bytes: usize) -> Self {
    self.bulk_line_limit = bytes;
    self
  }

  /// Sets [`ServerConfig::bulk_batch`].
  pub fn bulk_batch(mut self, docs: usize) -> Self {
    self.bulk_batch = docs;
    self
  }

  /// Sets [`ServerConfig::max_body_bytes_in_flight`].
  pub fn max_body_bytes_in_flight(mut self, bytes: usize) -> Self {
    self.max_body_bytes_in_flight = bytes;
    self
  }

  /// Sets [`ServerConfig::max_connections`].
  pub fn max_connections(mut self, n: usize) -> Self {
    self.max_connections = n;
    self
  }

  /// Sets [`ServerConfig::max_requests`].
  pub fn max_requests(mut self, n: usize) -> Self {
    self.max_requests = n;
    self
  }

  /// Sets [`ServerConfig::max_bulk`].
  pub fn max_bulk(mut self, n: usize) -> Self {
    self.max_bulk = n;
    self
  }

  /// Sets [`ServerConfig::header_timeout`].
  pub fn header_timeout(mut self, d: Duration) -> Self {
    self.header_timeout = d;
    self
  }

  /// Sets [`ServerConfig::body_timeout`].
  pub fn body_timeout(mut self, d: Duration) -> Self {
    self.body_timeout = d;
    self
  }

  /// Sets [`ServerConfig::bulk_idle_timeout`].
  pub fn bulk_idle_timeout(mut self, d: Duration) -> Self {
    self.bulk_idle_timeout = d;
    self
  }

  /// Sets [`ServerConfig::shutdown_timeout`].
  pub fn shutdown_timeout(mut self, d: Duration) -> Self {
    self.shutdown_timeout = d;
    self
  }

  /// Replaces [`ServerConfig::allowed_hosts`]; see also
  /// [`ServerConfig::allow_host`].
  pub fn allowed_hosts(mut self, hosts: Vec<String>) -> Self {
    self.allowed_hosts = hosts;
    self
  }

  /// Sets [`ServerConfig::api_key`].
  pub fn api_key(mut self, key: Option<String>) -> Self {
    self.api_key = key;
    self
  }

  /// Sets [`ServerConfig::access`].
  pub fn access(mut self, access: Option<Access>) -> Self {
    self.access = access;
    self
  }

  /// Sets [`ServerConfig::backup_dir`].
  pub fn backup_dir(mut self, dir: Option<PathBuf>) -> Self {
    self.backup_dir = dir;
    self
  }

  /// Sets [`ServerConfig::tls`].
  pub fn tls(mut self, tls: Option<TlsConfig>) -> Self {
    self.tls = tls;
    self
  }

  /// Sets [`ServerConfig::mcp`].
  pub fn mcp(mut self, mode: McpMode) -> Self {
    self.mcp = mode;
    self
  }

  /// Sets [`ServerConfig::mcp_public_url`].
  pub fn mcp_public_url(mut self, url: Option<String>) -> Self {
    self.mcp_public_url = url;
    self
  }

  /// Also accepts `host` (a name or address, optionally with a port) in
  /// `Host` and `Origin` headers; `"*"` accepts any.
  pub fn allow_host(mut self, host: &str) -> Self {
    let h = if host.trim() == "*" {
      "*".to_string()
    } else {
      guard::host_of(host)
    };
    if !h.is_empty() && !self.allowed_hosts.contains(&h) {
      self.allowed_hosts.push(h);
    }
    self
  }
}

/// Largest `?batch=` of the bulk endpoint.
pub const MAX_BULK_BATCH: usize = 100_000;

/// Collection handles by name, so that requests find their collection
/// without taking the database's lock (which creating a collection holds
/// during disk I/O).
#[derive(Default)]
struct Handles {
  map: RwLock<HashMap<String, Collection>>,
  /// Bumped by every drop, so a lookup racing a drop does not cache the
  /// dropped handle.
  generation: AtomicU64,
}

/// Shared state of all handlers: the database, the settings, collection
/// handles and limits. Cheap to clone.
#[derive(Clone)]
pub struct AppState {
  pub(crate) db: Arc<Database>,
  pub(crate) cfg: Arc<ServerConfig>,
  pub(crate) limits: Arc<Limits>,
  pub(crate) metrics: Arc<Metrics>,
  handles: Arc<Handles>,
}

impl AppState {
  /// State serving `db` with `cfg`. Takes a handle to every collection.
  pub fn new(db: Arc<Database>, cfg: ServerConfig) -> Self {
    let handles = Handles::default();
    if let Ok(names) = db.list_collections() {
      let mut map = handles.map.write().unwrap_or_else(|e| e.into_inner());
      for n in names {
        if let Ok(c) = db.collection(&n) {
          map.insert(n, c);
        }
      }
    }
    let limits = Limits {
      requests: Arc::new(Semaphore::new(cfg.max_requests.max(1))),
      body_bytes: Arc::new(Semaphore::new(
        cfg
          .max_body_bytes_in_flight
          .clamp(1, Semaphore::MAX_PERMITS),
      )),
      bulk: Arc::new(Semaphore::new(cfg.max_bulk.max(1))),
    };
    Self {
      db,
      cfg: Arc::new(cfg),
      limits: Arc::new(limits),
      metrics: Arc::new(Metrics::default()),
      handles: Arc::new(handles),
    }
  }

  /// The database.
  pub fn database(&self) -> &Arc<Database> {
    &self.db
  }

  /// The settings.
  pub fn config(&self) -> &ServerConfig {
    &self.cfg
  }

  /// The collection `name`: from the handle cache, or else looked up in
  /// the database as blocking work (which reports unknown and unavailable
  /// collections).
  pub(crate) async fn collection(
    &self,
    name: &str,
  ) -> Result<Collection, ApiError> {
    if let Some(c) = self.cached(name) {
      return Ok(c);
    }
    let st = self.clone();
    let n = name.to_string();
    blocking(move || st.collection_blocking(&n)).await
  }

  fn cached(&self, name: &str) -> Option<Collection> {
    self
      .handles
      .map
      .read()
      .unwrap_or_else(|e| e.into_inner())
      .get(name)
      .cloned()
  }

  /// [`AppState::collection`] for code that may block (it looks the
  /// collection up in the database in place).
  pub(crate) fn collection_blocking(
    &self,
    name: &str,
  ) -> Result<Collection, ApiError> {
    if let Some(c) = self.cached(name) {
      return Ok(c);
    }
    let generation = self.handles.generation.load(Ordering::Acquire);
    let c = self.db.collection(name)?;
    let mut map = self.handles.map.write().unwrap_or_else(|e| e.into_inner());
    if self.handles.generation.load(Ordering::Acquire) == generation {
      map.insert(name.to_string(), c.clone());
    }
    Ok(c)
  }

  /// Refuses a write when the database is served read-only, before the
  /// request body is read.
  pub(crate) fn check_writable(&self) -> Result<(), ApiError> {
    if self.db.is_read_only() {
      return Err(ApiError::new(
        ErrorCode::ReadOnly,
        format!(
          "this server serves {} read-only (muninn serve --read-only): \
           writes, flushes, compactions, backups and changes to collections \
           are refused",
          crate::paths::display(self.db.path()).display()
        ),
      ));
    }
    Ok(())
  }

  /// Picks up what a writer in another process wrote, for a database
  /// read beside it ([`muninn::Options::beside_writer`], the default of
  /// `muninn serve --read-only` and `muninn mcp --read-only`); does
  /// nothing for others. Called before each request: when nothing
  /// changed it costs a few `stat` calls per collection. A refresh that
  /// fails keeps serving the state before it (logged as a warning).
  pub(crate) fn refresh(&self) {
    if !self.db.is_read_only() {
      return;
    }
    match self.db.refresh() {
      Ok(false) => {}
      // Collections may have been dropped or replaced: take handles
      // anew.
      Ok(true) => self.forget_all(),
      Err(e) => {
        tracing::warn!(
          "reading the newest state of {} failed, serving the state \
           before: {e}",
          crate::paths::display(self.db.path()).display()
        );
        self.forget_all();
      }
    }
  }

  fn forget_all(&self) {
    self.handles.generation.fetch_add(1, Ordering::AcqRel);
    self
      .handles
      .map
      .write()
      .unwrap_or_else(|e| e.into_inner())
      .clear();
  }

  fn remember(&self, c: &Collection) {
    self
      .handles
      .map
      .write()
      .unwrap_or_else(|e| e.into_inner())
      .insert(c.name().to_string(), c.clone());
  }

  fn forget(&self, name: &str) {
    self.handles.generation.fetch_add(1, Ordering::AcqRel);
    self
      .handles
      .map
      .write()
      .unwrap_or_else(|e| e.into_inner())
      .remove(name);
  }
}

/// Adds `handler` for `method` on `path`, which must be in the access
/// table [`routes::ROUTES`]: a route without a role cannot be added.
pub(crate) fn add<H, T>(
  r: Router<AppState>,
  method: &'static str,
  path: &'static str,
  handler: H,
) -> Router<AppState>
where
  H: Handler<T, AppState>,
  T: 'static,
{
  assert!(
    routes::find(method, path).is_some(),
    "{method} {path} has no entry in auth::routes::ROUTES: say which role \
     it needs"
  );
  let filter = match method {
    "GET" => MethodFilter::GET,
    "PUT" => MethodFilter::PUT,
    "POST" => MethodFilter::POST,
    "DELETE" => MethodFilter::DELETE,
    m => panic!("unexpected method {m}"),
  };
  r.route(path, on(filter, handler))
}

/// The routes, each with its role in [`routes::ROUTES`]: the HTTP API,
/// and the MCP endpoint if `cfg` turns it on.
pub(crate) fn routes(cfg: &ServerConfig) -> Router<AppState> {
  let mut r = Router::new();
  if cfg.mcp != McpMode::Off {
    r = add(r, "POST", "/mcp", mcp::http::post);
    r = add(r, "GET", "/mcp", mcp::http::no_stream);
    r = add(r, "DELETE", "/mcp", mcp::http::no_stream);
    for path in mcp::http::METADATA_PATHS {
      r = add(r, "GET", path, mcp::http::protected_resource);
    }
  }
  r = add(r, "GET", "/metrics", prometheus);
  r = add(r, "GET", "/v1/health", health);
  r = add(r, "GET", "/v1/stats", stats);
  r = add(r, "POST", "/v1/backup", backup);
  r = add(r, "GET", "/v1/collections", list_collections);
  let c = "/v1/collections/{name}";
  r = add(r, "PUT", c, create_collection);
  r = add(r, "GET", c, describe_collection);
  r = add(r, "DELETE", c, drop_collection);
  let d = "/v1/collections/{name}/documents";
  r = add(r, "POST", d, upsert);
  r = add(r, "DELETE", d, delete_documents);
  r = add(r, "GET", d, scan_get);
  r = add(
    r,
    "POST",
    "/v1/collections/{name}/documents:bulk",
    crate::bulk::bulk,
  );
  r = add(
    r,
    "POST",
    "/v1/collections/{name}/documents:write",
    write_documents,
  );
  r = add(
    r,
    "POST",
    "/v1/collections/{name}/documents:scan",
    scan_post,
  );
  r = add(
    r,
    "GET",
    "/v1/collections/{name}/documents/{id}",
    get_document,
  );
  r = add(r, "POST", "/v1/collections/{name}/search", search);
  r = add(r, "POST", "/v1/collections/{name}/flush", flush);
  r = add(r, "POST", "/v1/collections/{name}/compact", compact);
  r
}

/// Wraps `routes` in the guards, outermost last: metrics, audit log,
/// request log, Host and Origin check, authentication and permissions,
/// the request cap, and (innermost, for admitted requests only) the
/// refresh of a database read beside a writer.
pub(crate) fn guarded(routes: Router<AppState>, state: AppState) -> Router {
  routes
    .fallback(unknown_route)
    .method_not_allowed_fallback(wrong_method)
    .layer(middleware::from_fn_with_state(state.clone(), refresh))
    .layer(middleware::from_fn_with_state(
      state.clone(),
      guard::limit_requests,
    ))
    .layer(middleware::from_fn_with_state(
      state.clone(),
      auth::authenticate,
    ))
    .layer(middleware::from_fn_with_state(
      state.clone(),
      guard::check_host,
    ))
    .layer(middleware::from_fn(log_request))
    .layer(middleware::from_fn_with_state(state.clone(), auth::audit))
    .layer(middleware::from_fn_with_state(
      state.clone(),
      metrics::track,
    ))
    .with_state(state)
}

/// The HTTP API under `/v1`, the Prometheus metrics at `/metrics` and,
/// if [`ServerConfig::mcp`] turns it on, the MCP endpoint `/mcp` (see
/// `docs/API.md`), with their guards: Host and Origin check,
/// authentication and permissions (API key, [`Access`] rules), and the
/// cap on requests in flight.
pub fn router(state: AppState) -> Router {
  let r = routes(&state.cfg);
  guarded(r, state)
}

// ---------------------------------------------------------------------
// Extractors and helpers
// ---------------------------------------------------------------------

/// Path parameters, with rejections in the API's error format.
pub(crate) struct Params<T>(pub T);

impl<S: Send + Sync, T: DeserializeOwned + Send> FromRequestParts<S>
  for Params<T>
{
  type Rejection = ApiError;

  async fn from_request_parts(
    parts: &mut Parts,
    state: &S,
  ) -> Result<Self, ApiError> {
    Path::<T>::from_request_parts(parts, state)
      .await
      .map(|Path(t)| Params(t))
      .map_err(|e| ApiError::invalid(e.body_text()))
  }
}

/// Runs blocking `f` without stalling other tasks. On a multi-threaded
/// runtime it runs in place: tokio hands this worker's other tasks to
/// another thread first ([`tokio::task::block_in_place`]), which saves a
/// cross-thread wake-up per request (about 25 us per search measured with
/// `examples/server_bench.rs`). Elsewhere it goes to the blocking pool.
pub(crate) async fn blocking<T: Send + 'static>(
  f: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
  use tokio::runtime::{Handle, RuntimeFlavor};
  if Handle::current().runtime_flavor() == RuntimeFlavor::MultiThread {
    return tokio::task::block_in_place(f);
  }
  tokio::task::spawn_blocking(f)
    .await
    .map_err(|e| ApiError::internal(format!("request worker failed: {e}")))?
}

/// A JSON response from already encoded bytes.
pub(crate) fn json_bytes(status: StatusCode, body: Vec<u8>) -> Response {
  (
    status,
    [(CONTENT_TYPE, HeaderValue::from_static("application/json"))],
    body,
  )
    .into_response()
}

/// A JSON response.
pub(crate) fn json_response(
  status: StatusCode,
  v: &impl Serialize,
) -> Result<Response, ApiError> {
  let body = serde_json::to_vec(v)
    .map_err(|e| ApiError::internal(format!("encoding response: {e}")))?;
  Ok(json_bytes(status, body))
}

pub(crate) fn micros(d: Duration) -> u64 {
  u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

/// The value of `key` in a raw query string (no percent-decoding needed
/// for the parameters the API uses).
pub(crate) fn query_param<'a>(
  query: &'a Option<String>,
  key: &str,
) -> Option<&'a str> {
  query.as_deref()?.split('&').find_map(|kv| {
    let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
    (k == key).then_some(v)
  })
}

/// Refreshes a database read beside a writer before the request (see
/// [`AppState::refresh`]).
async fn refresh(
  State(st): State<AppState>,
  req: Request,
  next: Next,
) -> Response {
  if st.db.is_read_only() {
    let s = st.clone();
    let _ = blocking(move || {
      s.refresh();
      Ok(())
    })
    .await;
  }
  next.run(req).await
}

async fn log_request(req: Request, next: Next) -> Response {
  if !tracing::enabled!(tracing::Level::DEBUG) {
    return next.run(req).await;
  }
  let start = Instant::now();
  let method = req.method().clone();
  let path = req.uri().path().to_owned();
  let resp = next.run(req).await;
  tracing::debug!(
    "{method} {path} -> {} in {} us",
    resp.status().as_u16(),
    micros(start.elapsed())
  );
  resp
}

async fn unknown_route() -> ApiError {
  ApiError::not_found("no such route; see docs/API.md for the /v1 endpoints")
}

async fn wrong_method() -> ApiError {
  ApiError::new(
    ErrorCode::MethodNotAllowed,
    "method not allowed on this route",
  )
}

// ---------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------

async fn health() -> Result<Response, ApiError> {
  json_response(
    StatusCode::OK,
    &json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")}),
  )
}

/// A collection's name, schema and statistics. Without measuring how
/// much of it is in RAM (`resident_bytes` is null; `GET /v1/stats` has
/// it): that asks the OS about every page of its files.
fn describe(c: &Collection) -> Result<Value, ApiError> {
  Ok(json!({
    "name": c.name(),
    "schema": model::schema_to_json(c.schema()),
    "stats": model::stats_to_json(&c.stats_without_residency()?),
  }))
}

/// Statistics of `entries`, skipping collections dropped meanwhile and
/// listing those that fail under `unavailable` instead of failing.
fn collect_stats(
  entries: impl IntoIterator<Item = (String, muninn::Result<Collection>)>,
  unavailable: &mut Map<String, Value>,
) -> Map<String, Value> {
  let mut out = Map::new();
  for (name, c) in entries {
    match c.and_then(|c| c.stats()) {
      Ok(s) => {
        out.insert(name, model::stats_to_json(&s));
      }
      Err(muninn::Error::NotFound(_)) => {} // dropped since the listing
      Err(e) => {
        unavailable.insert(name, Value::String(ApiError::from(e).message));
      }
    }
  }
  out
}

/// `{"collections": {name: stats}, "unavailable": {name: reason}}`.
pub(crate) fn stats_json(db: &Database) -> Result<Value, ApiError> {
  let mut unavailable = match model::unavailable_json(db) {
    Value::Object(m) => m,
    _ => Map::new(),
  };
  let names = db.list_collections()?;
  let entries = names.into_iter().map(|n| {
    let c = db.collection(&n);
    (n, c)
  });
  let collections = collect_stats(entries, &mut unavailable);
  Ok(json!({"collections": collections, "unavailable": unavailable}))
}

async fn stats(
  State(st): State<AppState>,
  Extension(p): Extension<Arc<Principal>>,
) -> Result<Response, ApiError> {
  blocking(move || {
    let mut v = stats_json(&st.db)?;
    for key in ["collections", "unavailable"] {
      if let Some(m) = v[key].as_object_mut() {
        m.retain(|name, _| p.can_read(name));
      }
    }
    json_response(StatusCode::OK, &v)
  })
  .await
}

async fn list_collections(
  State(st): State<AppState>,
  Extension(p): Extension<Arc<Principal>>,
) -> Result<Response, ApiError> {
  blocking(move || {
    let mut names = st.db.list_collections()?;
    names.retain(|n| p.can_read(n));
    let mut unavailable = model::unavailable_json(&st.db);
    if let Some(m) = unavailable.as_object_mut() {
      m.retain(|name, _| p.can_read(name));
    }
    json_response(
      StatusCode::OK,
      &json!({"collections": names, "unavailable": unavailable}),
    )
  })
  .await
}

async fn create_collection(
  State(st): State<AppState>,
  Params(name): Params<String>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let v: Value = serde_json::from_slice(&body.bytes)
      .map_err(|e| model::json_error("request body", e))?;
    let schema = model::schema_from_json(&v)?;
    let c = st.db.create_collection(&name, schema)?;
    st.remember(&c);
    json_response(StatusCode::CREATED, &describe(&c)?)
  })
  .await
}

async fn describe_collection(
  State(st): State<AppState>,
  Params(name): Params<String>,
) -> Result<Response, ApiError> {
  let c = st.collection(&name).await?;
  blocking(move || json_response(StatusCode::OK, &describe(&c)?)).await
}

async fn drop_collection(
  State(st): State<AppState>,
  Params(name): Params<String>,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  blocking(move || {
    st.forget(&name);
    let r = st.db.drop_collection(&name);
    // A lookup between the two may have cached the old handle.
    st.forget(&name);
    r?;
    json_response(StatusCode::OK, &json!({"name": name, "dropped": true}))
  })
  .await
}

async fn upsert(
  State(st): State<AppState>,
  Params(name): Params<String>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  guard::check_content_type(&headers, &["application/json"])?;
  let c = st.collection(&name).await?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let start = Instant::now();
    let docs = model::parse_upsert(&body.bytes)?;
    drop(body);
    c.upsert(&docs)?;
    json_response(
      StatusCode::OK,
      &json!({"count": docs.len(), "took_us": micros(start.elapsed())}),
    )
  })
  .await
}

async fn delete_documents(
  State(st): State<AppState>,
  Params(name): Params<String>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  guard::check_content_type(&headers, &["application/json"])?;
  let c = st.collection(&name).await?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let start = Instant::now();
    let ids = model::parse_delete(&body.bytes)?;
    let deleted = c.delete_counted(&ids)?;
    json_response(
      StatusCode::OK,
      &json!({
        "count": ids.len(),
        "deleted": deleted,
        "took_us": micros(start.elapsed()),
      }),
    )
  })
  .await
}

async fn write_documents(
  State(st): State<AppState>,
  Params(name): Params<String>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  guard::check_content_type(&headers, &["application/json"])?;
  let c = st.collection(&name).await?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let start = Instant::now();
    let (docs, ids) = model::parse_write(&body.bytes)?;
    drop(body);
    let deleted = c.write_counted(&docs, &ids)?;
    json_response(
      StatusCode::OK,
      &json!({
        "upserts": docs.len(),
        "deletes": ids.len(),
        "deleted": deleted,
        "took_us": micros(start.elapsed()),
      }),
    )
  })
  .await
}

/// One page of documents in write order (see `docs/API.md`).
fn scan_page(c: &Collection, req: ScanRequest) -> Result<Response, ApiError> {
  let start = Instant::now();
  let (filter, cursor, limit) = req.into_parts()?;
  let page = c.scan_page(filter.as_ref(), cursor.as_ref(), limit)?;
  json_response(
    StatusCode::OK,
    &ScanResponse {
      page: &page,
      took_us: micros(start.elapsed()),
    },
  )
}

async fn scan_get(
  State(st): State<AppState>,
  Params(name): Params<String>,
  RawQuery(query): RawQuery,
) -> Result<Response, ApiError> {
  if let Some(q) = &query
    && let Some(k) = q
      .split('&')
      .map(|kv| kv.split_once('=').map_or(kv, |(k, _)| k))
      .find(|k| !k.is_empty() && *k != "limit" && *k != "cursor")
  {
    return Err(ApiError::invalid(format!(
      "unknown query parameter {k:?}: GET .../documents takes limit and \
       cursor; for a filter use POST .../documents:scan"
    )));
  }
  let req = ScanRequest::from_query(
    query_param(&query, "limit"),
    query_param(&query, "cursor"),
  )?;
  let c = st.collection(&name).await?;
  blocking(move || scan_page(&c, req)).await
}

async fn scan_post(
  State(st): State<AppState>,
  Params(name): Params<String>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  guard::check_content_type(&headers, &["application/json"])?;
  let c = st.collection(&name).await?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let req = ScanRequest::parse(&body.bytes)?;
    drop(body);
    scan_page(&c, req)
  })
  .await
}

async fn get_document(
  State(st): State<AppState>,
  Params((name, id)): Params<(String, String)>,
  RawQuery(query): RawQuery,
) -> Result<Response, ApiError> {
  let id = model::parse_path_id(&id, query_param(&query, "id_type"))?;
  let c = st.collection(&name).await?;
  blocking(move || match c.get(&id)? {
    Some(d) => json_response(StatusCode::OK, &DocOut(&d)),
    None => Err(ApiError::not_found(format!(
      "document {} not found in collection {name:?}",
      match &id {
        muninn::Id::U64(n) => n.to_string(),
        muninn::Id::Str(s) => format!("{s:?}"),
      }
    ))),
  })
  .await
}

async fn search(
  State(st): State<AppState>,
  Params(name): Params<String>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  guard::check_content_type(&headers, &["application/json"])?;
  let c = st.collection(&name).await?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let start = Instant::now();
    let q = SearchRequest::parse(&body.bytes)?.into_query()?;
    drop(body);
    let hits = c.search(&q)?;
    let resp = SearchResponse {
      hits: &hits,
      took_us: micros(start.elapsed()),
    };
    let mut out = Vec::with_capacity(model::response_capacity(&hits));
    serde_json::to_writer(&mut out, &resp)
      .map_err(|e| ApiError::internal(format!("encoding response: {e}")))?;
    Ok(json_bytes(StatusCode::OK, out))
  })
  .await
}

async fn flush(
  State(st): State<AppState>,
  Params(name): Params<String>,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  let c = st.collection(&name).await?;
  blocking(move || {
    let start = Instant::now();
    c.flush()?;
    json_response(StatusCode::OK, &json!({"took_us": micros(start.elapsed())}))
  })
  .await
}

async fn prometheus(State(st): State<AppState>) -> Result<Response, ApiError> {
  let text = blocking(move || {
    Ok(metrics::render(&st.metrics, &st.db, st.cfg.access.as_ref()))
  })
  .await?;
  Ok(
    (
      StatusCode::OK,
      [(
        CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
      )],
      text,
    )
      .into_response(),
  )
}

/// The body of `POST /v1/backup`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BackupRequest {
  path: String,
  #[serde(default)]
  collections: Option<Vec<String>>,
  #[serde(default)]
  copy: bool,
  /// The data directory the caller means; refused if this server serves
  /// another one.
  #[serde(default)]
  data_dir: Option<String>,
}

/// Resolves a backup target inside `base`. A relative path is taken
/// relative to it; an absolute one must lie lexically within it, which
/// is checked before any file system access, so the server never touches
/// (or, on Windows, authenticates to) a path outside `base`. Only plain
/// names are allowed below `base` (no `..`, drive or root parts), and
/// symbolic links inside it may not lead out of it.
pub(crate) fn resolve_backup_path(
  base: &std::path::Path,
  path: &str,
) -> Result<PathBuf, ApiError> {
  if path.is_empty() || path.contains('\0') {
    return Err(ApiError::invalid(
      "path must name a directory (and contain no NUL character)",
    ));
  }
  let base_c = std::fs::canonicalize(base).map_err(|e| {
    ApiError::internal(format!("backup directory {}: {e}", base.display()))
  })?;
  // The form users write (on Windows without `\\?\`); used for the
  // target and in messages, `base_c` for comparisons with canonical paths.
  let base_n = crate::paths::display(&base_c);
  let outside = || {
    ApiError::new(
      ErrorCode::Forbidden,
      format!(
        "{path} is not inside the backup directory {}; name a new \
         directory in it",
        base.display()
      ),
    )
  };
  let p = std::path::Path::new(path);
  let rel = if p.is_absolute() {
    let abs_base = std::path::absolute(base).unwrap_or_else(|_| base.into());
    p.strip_prefix(&base_c)
      .or_else(|_| p.strip_prefix(&base_n))
      .or_else(|_| p.strip_prefix(&abs_base))
      .map_err(|_| outside())?
  } else {
    p
  };
  if rel
    .components()
    .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
  {
    return Err(ApiError::invalid(format!(
      "path {path:?} must name a directory by plain names, without \"..\""
    )));
  }
  if !rel.components().any(|c| matches!(c, Component::Normal(_))) {
    return Err(outside());
  }
  // Joined component by component, so that "a/b" becomes a\b on Windows
  // instead of keeping the request's separator.
  let full = rel.components().fold(base_n.clone(), |acc, c| match c {
    Component::Normal(n) => acc.join(n),
    _ => acc,
  });
  // Everything from here on is inside `base`.
  let mut existing = full.as_path();
  while std::fs::symlink_metadata(existing).is_err() {
    match existing.parent() {
      Some(parent) => existing = parent,
      None => break,
    }
  }
  let inside = std::fs::canonicalize(existing)
    .is_ok_and(|e| e.starts_with(&base_c) && (e != base_c || existing != full));
  if !inside {
    return Err(outside());
  }
  if std::fs::symlink_metadata(&full).is_ok_and(|m| !m.is_dir()) {
    return Err(ApiError::new(
      ErrorCode::AlreadyExists,
      format!("{} already exists and is not a directory", full.display()),
    ));
  }
  Ok(full)
}

pub(crate) fn backup_json(r: &BackupReport) -> Value {
  let collections: Map<String, Value> = r
    .collections
    .iter()
    .map(|c| {
      (
        c.name.clone(),
        json!({
          "last_lsn": c.last_lsn,
          "checkpoint_lsn": c.checkpoint_lsn,
          "segments": c.segments,
          "files": c.files,
          "linked": c.linked,
          "bytes": c.bytes,
        }),
      )
    })
    .collect();
  let skipped: Map<String, Value> = r
    .skipped
    .iter()
    .map(|(n, why)| (n.clone(), Value::String(why.clone())))
    .collect();
  json!({
    "path": crate::paths::display(&r.path),
    "collections": collections,
    "skipped": skipped,
    "took_us": micros(r.elapsed),
  })
}

/// Refuses a backup of collections `p` may not back up: all of them
/// (`None`) needs `admin` on every collection, a list needs `admin` on
/// each.
fn check_backup_allowed(
  p: &Principal,
  collections: Option<&[String]>,
) -> Result<(), ApiError> {
  let denied = match collections {
    None => (!p.allows(Role::Admin, None)).then(|| {
      "a backup of all collections needs the admin role on every \
       collection; name the collections to back up"
        .to_string()
    }),
    Some(list) => {
      list
        .iter()
        .find(|c| !p.allows(Role::Admin, Some(c)))
        .map(|c| {
          format!("a backup of collection {c:?} needs the admin role on it")
        })
    }
  };
  match denied {
    Some(why) => Err(ApiError::new(
      ErrorCode::Forbidden,
      format!("{} may not do this: {why}", p.describe()),
    )),
    None => Ok(()),
  }
}

async fn backup(
  State(st): State<AppState>,
  Extension(p): Extension<Arc<Principal>>,
  headers: HeaderMap,
  body: Body,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  let body = guard::read_json(&st, &headers, body).await?;
  blocking(move || {
    let req: BackupRequest = serde_json::from_slice(&body.bytes)
      .map_err(|e| model::json_error("request body", e))?;
    check_backup_allowed(&p, req.collections.as_deref())?;
    let Some(base) = &st.cfg.backup_dir else {
      return Err(ApiError::new(
        ErrorCode::Forbidden,
        "backups over HTTP are turned off; start the server with \
         --backup-dir DIR to allow them into DIR",
      ));
    };
    let served_c = std::fs::canonicalize(st.db.path())
      .unwrap_or_else(|_| st.db.path().to_path_buf());
    let served = crate::paths::display(&served_c);
    if let Some(want) = &req.data_dir {
      let same = std::fs::canonicalize(want)
        .is_ok_and(|w| crate::paths::same(&w, &served_c));
      if !same {
        return Err(ApiError::invalid(format!(
          "this server serves {}, not {want}",
          served.display()
        )));
      }
    }
    let target = resolve_backup_path(base, &req.path)?;
    let opts = BackupOptions::default()
      .copy(req.copy)
      .collections(req.collections);
    let start = Instant::now();
    let r = st.db.backup_with(&target, &opts);
    let millis = u64::try_from(start.elapsed().as_millis()).unwrap_or(0);
    st.metrics.backup_done(r.is_ok(), millis);
    let r = r?;
    tracing::info!(
      "backup of {} collection(s) written to {} in {millis} ms",
      r.collections.len(),
      r.path.display()
    );
    let mut v = backup_json(&r);
    v["data_dir"] = json!(served);
    json_response(StatusCode::OK, &v)
  })
  .await
}

async fn compact(
  State(st): State<AppState>,
  Params(name): Params<String>,
) -> Result<Response, ApiError> {
  st.check_writable()?;
  let c = st.collection(&name).await?;
  blocking(move || {
    let start = Instant::now();
    c.compact()?;
    json_response(StatusCode::OK, &json!({"took_us": micros(start.elapsed())}))
  })
  .await
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn stats_survive_dropped_and_failing_collections() {
    let dir = std::env::temp_dir()
      .join(format!("muninn-server-stats-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let db = Database::open(&dir, muninn::Options::default()).unwrap();
    let schema = muninn::Schema::text(["t"]);
    let a = db.create_collection("a", schema.clone()).unwrap();
    let b = db.create_collection("b", schema).unwrap();
    // `b` is dropped between the listing and its statistics.
    db.drop_collection("b").unwrap();
    let mut unavailable = Map::new();
    let out = collect_stats(
      [
        ("a".to_string(), Ok(a)),
        ("b".to_string(), Ok(b)),
        (
          "c".to_string(),
          Err(muninn::Error::Corrupt("bad manifest".into())),
        ),
      ],
      &mut unavailable,
    );
    assert_eq!(out.keys().collect::<Vec<_>>(), ["a"]);
    assert_eq!(unavailable.keys().collect::<Vec<_>>(), ["c"]);
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
  }
}
