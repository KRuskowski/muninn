//! Prometheus metrics: `GET /metrics` in the text exposition format.
//!
//! Request metrics are kept in preallocated atomics, one set per
//! endpoint (method and route template, so path parameters never create
//! new series), updated by the outermost middleware: one clock read, a
//! short table lookup and a few relaxed atomic adds per request.
//! Collection metrics are read from the engine when scraped.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{MatchedPath, Request, State};
use axum::middleware::Next;
use axum::response::Response;
use muninn::Database;

use crate::auth::AuditInfo;
use crate::auth::policy::Kind;
use crate::auth::routes::ROUTES;
use crate::server::AppState;

/// The endpoints: [`ROUTES`], as (method, route template). Requests
/// matching none (unknown routes, wrong methods) are counted as route
/// `other`.
fn endpoint_at(i: usize) -> Option<(&'static str, &'static str)> {
  ROUTES.get(i).map(|r| (r.method, r.path))
}

/// Principals counted separately in the per-principal metrics; further
/// ones are counted together as `other`.
const MAX_PRINCIPALS: usize = 1000;

/// Status codes the server answers with; anything else counts as
/// `other`.
const CODES: &[u16] = &[
  200, 201, 400, 401, 403, 404, 405, 408, 409, 413, 415, 500, 503,
];

/// Upper bounds of the latency histogram buckets, in seconds.
const BUCKETS: &[f64] = &[
  0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
  0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

#[derive(Default)]
struct Endpoint {
  /// Per entry of [`CODES`], then `other`.
  codes: [AtomicU64; CODES.len() + 1],
  /// Requests per bucket (not cumulative), then above the last bound.
  buckets: [AtomicU64; BUCKETS.len() + 1],
  count: AtomicU64,
  sum_nanos: AtomicU64,
}

/// Requests of one principal, by status class (1xx to 5xx), and their
/// total time.
#[derive(Default)]
struct PrincipalStats {
  classes: [u64; 5],
  count: u64,
  sum_nanos: u64,
}

/// Server-wide counters.
pub(crate) struct Metrics {
  /// Per entry of [`ROUTES`], then `other`.
  endpoints: Vec<Endpoint>,
  /// Per principal, when the access file turns that on.
  principals: Mutex<HashMap<(Kind, String), PrincipalStats>>,
  in_flight: AtomicI64,
  started_unix: f64,
  backups_ok: AtomicU64,
  backups_failed: AtomicU64,
  last_backup_unix: AtomicU64,
  last_backup_millis: AtomicU64,
}

impl Default for Metrics {
  fn default() -> Self {
    Self {
      endpoints: (0..=ROUTES.len()).map(|_| Endpoint::default()).collect(),
      principals: Mutex::new(HashMap::new()),
      in_flight: AtomicI64::new(0),
      started_unix: unix_now(),
      backups_ok: AtomicU64::new(0),
      backups_failed: AtomicU64::new(0),
      last_backup_unix: AtomicU64::new(0),
      last_backup_millis: AtomicU64::new(0),
    }
  }
}

fn unix_now() -> f64 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0.0, |d| d.as_secs_f64())
}

/// Counts one request in flight until dropped (also when the request is
/// cancelled because the client went away).
struct InFlight<'a>(&'a AtomicI64);

impl Drop for InFlight<'_> {
  fn drop(&mut self) {
    self.0.fetch_sub(1, Ordering::Relaxed);
  }
}

impl Metrics {
  fn endpoint(&self, method: &str, route: Option<&str>) -> &Endpoint {
    let i = route
      .and_then(|r| {
        ROUTES
          .iter()
          .position(|e| e.method == method && e.path == r)
      })
      .unwrap_or(ROUTES.len());
    &self.endpoints[i]
  }

  fn record(&self, ep: &Endpoint, status: u16, secs: f64, nanos: u64) {
    let c = CODES
      .iter()
      .position(|&c| c == status)
      .unwrap_or(CODES.len());
    ep.codes[c].fetch_add(1, Ordering::Relaxed);
    let b = BUCKETS
      .iter()
      .position(|&le| secs <= le)
      .unwrap_or(BUCKETS.len());
    ep.buckets[b].fetch_add(1, Ordering::Relaxed);
    ep.count.fetch_add(1, Ordering::Relaxed);
    ep.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
  }

  /// Counts a request of principal `kind` `name`.
  fn principal_done(&self, kind: Kind, name: &str, status: u16, nanos: u64) {
    let mut m = self.principals.lock().unwrap_or_else(|e| e.into_inner());
    let key = (kind, name.to_string());
    let key = if m.contains_key(&key) || m.len() < MAX_PRINCIPALS {
      key
    } else {
      (kind, "other".to_string())
    };
    let p = m.entry(key).or_default();
    let class = usize::from((status / 100).clamp(1, 5)) - 1;
    p.classes[class] += 1;
    p.count += 1;
    p.sum_nanos = p.sum_nanos.saturating_add(nanos);
  }

  /// Records the outcome of an HTTP backup.
  pub(crate) fn backup_done(&self, ok: bool, millis: u64) {
    if ok {
      self.backups_ok.fetch_add(1, Ordering::Relaxed);
      self
        .last_backup_unix
        .store(unix_now() as u64, Ordering::Relaxed);
      self.last_backup_millis.store(millis, Ordering::Relaxed);
    } else {
      self.backups_failed.fetch_add(1, Ordering::Relaxed);
    }
  }
}

/// Middleware recording every request: route, method, status, latency,
/// and the number in flight. Installed outermost, so requests refused by
/// the guards (host, authentication, request cap) are counted too.
pub(crate) async fn track(
  State(st): State<AppState>,
  req: Request,
  next: Next,
) -> Response {
  let m = &st.metrics;
  let route = req.extensions().get::<MatchedPath>().cloned();
  let ep =
    m.endpoint(req.method().as_str(), route.as_ref().map(|r| r.as_str()));
  m.in_flight.fetch_add(1, Ordering::Relaxed);
  let _guard = InFlight(&m.in_flight);
  let start = Instant::now();
  let resp = next.run(req).await;
  let took = start.elapsed();
  let nanos = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
  m.record(ep, resp.status().as_u16(), took.as_secs_f64(), nanos);
  if let Some(info) = resp.extensions().get::<AuditInfo>()
    && info.per_principal
  {
    let p = &info.principal;
    m.principal_done(p.kind, &p.name, resp.status().as_u16(), nanos);
  }
  resp
}

/// Escapes a label value.
fn esc(v: &str) -> String {
  v.replace('\\', "\\\\")
    .replace('"', "\\\"")
    .replace('\n', "\\n")
}

/// A float in the exposition format.
fn num(v: f64) -> String {
  if v.is_nan() {
    "NaN".into()
  } else if v.is_infinite() {
    if v > 0.0 { "+Inf" } else { "-Inf" }.into()
  } else {
    format!("{v}")
  }
}

struct Out(String);

impl Out {
  fn head(&mut self, name: &str, kind: &str, help: &str) {
    let _ = writeln!(self.0, "# HELP {name} {help}");
    let _ = writeln!(self.0, "# TYPE {name} {kind}");
  }

  fn line(&mut self, name: &str, labels: &str, v: impl std::fmt::Display) {
    if labels.is_empty() {
      let _ = writeln!(self.0, "{name} {v}");
    } else {
      let _ = writeln!(self.0, "{name}{{{labels}}} {v}");
    }
  }
}

/// The whole exposition: server counters, the access file's state, then
/// every collection's figures read from `db`.
pub(crate) fn render(
  m: &Metrics,
  db: &Database,
  access: Option<&crate::auth::Access>,
) -> String {
  let mut o = Out(String::with_capacity(16 << 10));
  o.head(
    "muninn_build_info",
    "gauge",
    "Version of the running muninn.",
  );
  o.line(
    "muninn_build_info",
    &format!("version=\"{}\"", env!("CARGO_PKG_VERSION")),
    1,
  );
  o.head(
    "process_start_time_seconds",
    "gauge",
    "Start time of the server, in seconds since the Unix epoch.",
  );
  o.line("process_start_time_seconds", "", num(m.started_unix));

  o.head(
    "muninn_http_requests_in_flight",
    "gauge",
    "HTTP requests being processed, this scrape included.",
  );
  o.line(
    "muninn_http_requests_in_flight",
    "",
    m.in_flight.load(Ordering::Relaxed),
  );
  let label = |i: usize| match endpoint_at(i) {
    Some((meth, route)) => {
      format!("method=\"{meth}\",route=\"{}\"", esc(route))
    }
    None => "method=\"other\",route=\"other\"".to_string(),
  };
  o.head(
    "muninn_http_requests_total",
    "counter",
    "HTTP requests answered, by method, route and status code.",
  );
  for (i, ep) in m.endpoints.iter().enumerate() {
    for (c, n) in ep.codes.iter().enumerate() {
      let n = n.load(Ordering::Relaxed);
      if n == 0 {
        continue;
      }
      let code = CODES.get(c).map_or("other".to_string(), u16::to_string);
      o.line(
        "muninn_http_requests_total",
        &format!("{},code=\"{code}\"", label(i)),
        n,
      );
    }
  }
  o.head(
    "muninn_http_request_duration_seconds",
    "histogram",
    "Time to answer HTTP requests, by method and route.",
  );
  for (i, ep) in m.endpoints.iter().enumerate() {
    let count = ep.count.load(Ordering::Relaxed);
    if count == 0 {
      continue;
    }
    let l = label(i);
    let mut cum = 0;
    for (b, le) in BUCKETS.iter().enumerate() {
      cum += ep.buckets[b].load(Ordering::Relaxed);
      o.line(
        "muninn_http_request_duration_seconds_bucket",
        &format!("{l},le=\"{}\"", num(*le)),
        cum,
      );
    }
    // Counters are read one by one while requests finish: keep the
    // histogram consistent (+Inf equals the count, buckets never exceed
    // it).
    let count =
      count.max(cum + ep.buckets[BUCKETS.len()].load(Ordering::Relaxed));
    o.line(
      "muninn_http_request_duration_seconds_bucket",
      &format!("{l},le=\"+Inf\""),
      count,
    );
    let sum = ep.sum_nanos.load(Ordering::Relaxed) as f64 / 1e9;
    o.line("muninn_http_request_duration_seconds_sum", &l, num(sum));
    o.line("muninn_http_request_duration_seconds_count", &l, count);
  }

  o.head(
    "muninn_backups_total",
    "counter",
    "Backups made through the HTTP API, by result.",
  );
  o.line(
    "muninn_backups_total",
    "result=\"ok\"",
    m.backups_ok.load(Ordering::Relaxed),
  );
  o.line(
    "muninn_backups_total",
    "result=\"error\"",
    m.backups_failed.load(Ordering::Relaxed),
  );
  let last = m.last_backup_unix.load(Ordering::Relaxed);
  if last > 0 {
    o.head(
      "muninn_backup_last_success_timestamp_seconds",
      "gauge",
      "When the last successful HTTP backup finished (Unix time).",
    );
    o.line("muninn_backup_last_success_timestamp_seconds", "", last);
    o.head(
      "muninn_backup_last_duration_seconds",
      "gauge",
      "How long the last successful HTTP backup took.",
    );
    o.line(
      "muninn_backup_last_duration_seconds",
      "",
      num(m.last_backup_millis.load(Ordering::Relaxed) as f64 / 1e3),
    );
  }

  if let Some((failed, loaded)) = access.and_then(|a| a.reload_status()) {
    o.head(
      "muninn_access_reload_failed",
      "gauge",
      "1 if the newest version of the access file could not be loaded (the \
       rules loaded before stay in force), else 0.",
    );
    o.line("muninn_access_reload_failed", "", u8::from(failed));
    o.head(
      "muninn_access_last_load_timestamp_seconds",
      "gauge",
      "When the access rules in force were loaded (Unix time).",
    );
    o.line("muninn_access_last_load_timestamp_seconds", "", num(loaded));
  }
  render_principals(&mut o, m);
  render_collections(&mut o, db);
  o.0
}

/// Requests per principal (only when the access file turns it on, so
/// only principals that sent requests since then appear).
fn render_principals(o: &mut Out, m: &Metrics) {
  let map = m.principals.lock().unwrap_or_else(|e| e.into_inner());
  if map.is_empty() {
    return;
  }
  let mut rows: Vec<_> = map.iter().collect();
  rows.sort_by(|a, b| (a.0.0.name(), &a.0.1).cmp(&(b.0.0.name(), &b.0.1)));
  let label = |(kind, name): &(Kind, String)| {
    format!("kind=\"{}\",principal=\"{}\"", kind.name(), esc(name))
  };
  o.head(
    "muninn_principal_requests_total",
    "counter",
    "HTTP requests by principal (key name, token subject or proxy user) \
     and status class.",
  );
  for (k, p) in &rows {
    for (c, n) in p.classes.iter().enumerate() {
      if *n > 0 {
        o.line(
          "muninn_principal_requests_total",
          &format!("{},class=\"{}xx\"", label(k), c + 1),
          n,
        );
      }
    }
  }
  o.head(
    "muninn_principal_request_duration_seconds",
    "summary",
    "Time to answer the HTTP requests of each principal.",
  );
  for (k, p) in &rows {
    let l = label(k);
    o.line(
      "muninn_principal_request_duration_seconds_sum",
      &l,
      num(p.sum_nanos as f64 / 1e9),
    );
    o.line(
      "muninn_principal_request_duration_seconds_count",
      &l,
      p.count,
    );
  }
}

/// Per-collection figures. A collection dropped between listing and
/// reading is left out.
fn render_collections(o: &mut Out, db: &Database) {
  let failures = db.open_failures();
  let mut rows = Vec::new();
  for name in db.list_collections().unwrap_or_default() {
    let Ok(c) = db.collection(&name) else {
      continue;
    };
    let (Ok(s), Ok(m)) = (c.stats(), c.metrics()) else {
      continue;
    };
    rows.push((format!("collection=\"{}\"", esc(&name)), s, m));
  }
  o.head("muninn_collections", "gauge", "Collections open.");
  o.line("muninn_collections", "", rows.len());
  o.head(
    "muninn_collections_unavailable",
    "gauge",
    "Collections whose files could not be opened at startup.",
  );
  o.line("muninn_collections_unavailable", "", failures.len());

  type Get = fn(&muninn::CollectionStats, &muninn::CollectionMetrics) -> f64;
  let gauges: &[(&str, &str, &str, Get)] = &[
    (
      "muninn_collection_documents",
      "gauge",
      "Documents that can be found.",
      |s, _| s.live_docs as f64,
    ),
    (
      "muninn_collection_deleted_documents",
      "gauge",
      "Deleted or replaced documents still taking space until compaction.",
      |s, _| s.deleted_docs as f64,
    ),
    (
      "muninn_collection_memtable_documents",
      "gauge",
      "Recent documents held in memory (already in the log), not yet in \
       a segment.",
      |s, _| s.memtable_docs as f64,
    ),
    (
      "muninn_collection_pending_flushes",
      "gauge",
      "Full memtables waiting to be written to segments.",
      |s, _| s.pending_flushes as f64,
    ),
    (
      "muninn_collection_segments",
      "gauge",
      "Immutable on-disk segments.",
      |s, _| s.segments.len() as f64,
    ),
    (
      "muninn_collection_segment_bytes",
      "gauge",
      "Bytes of segment files on disk.",
      |_, m| m.segment_bytes as f64,
    ),
    (
      "muninn_collection_wal_bytes",
      "gauge",
      "Bytes of the write-ahead log on disk.",
      |_, m| m.wal_bytes as f64,
    ),
    (
      "muninn_collection_mapped_bytes",
      "gauge",
      "Bytes of segment files memory-mapped.",
      |s, _| s.mapped_bytes as f64,
    ),
    (
      "muninn_collection_resident_bytes",
      "gauge",
      "Bytes of the mapped segment files in RAM right now; searches that \
       need the rest wait for the disk.",
      // Unknown (the OS did not say): no sample rather than 0.
      |s, _| s.resident_bytes.map_or(f64::NAN, |b| b as f64),
    ),
    (
      "muninn_collection_locked_bytes",
      "gauge",
      "Bytes of the mapped segment files locked in RAM (--lock-memory).",
      |s, _| s.locked_bytes as f64,
    ),
    (
      "muninn_collection_last_lsn",
      "gauge",
      "Log sequence number of the last applied write.",
      |s, _| s.last_lsn as f64,
    ),
    (
      "muninn_collection_durable_lsn",
      "gauge",
      "Every write up to this log sequence number is on stable storage.",
      |s, _| s.durable_lsn as f64,
    ),
    (
      "muninn_collection_checkpoint_lsn",
      "gauge",
      "Every write up to this log sequence number is in segments.",
      |s, _| s.checkpoint_lsn as f64,
    ),
    (
      "muninn_collection_writable",
      "gauge",
      "1 if the collection accepts writes, 0 after a disk failure until \
       the server restarts.",
      |_, m| if m.refusing_writes { 0.0 } else { 1.0 },
    ),
    (
      "muninn_wal_appended_bytes_total",
      "counter",
      "Bytes appended to the write-ahead log since startup.",
      |_, m| m.wal_appended_bytes as f64,
    ),
    (
      "muninn_wal_syncs_total",
      "counter",
      "Write-ahead log fsyncs since startup.",
      |_, m| m.wal_syncs as f64,
    ),
    (
      "muninn_flush_failures_total",
      "counter",
      "Failed attempts to write a memtable to a segment (each is retried).",
      |_, m| m.flush_failures as f64,
    ),
    (
      "muninn_compaction_failures_total",
      "counter",
      "Failed merges of segments.",
      |_, m| m.compaction_failures as f64,
    ),
  ];
  for (name, kind, help, get) in gauges {
    o.head(name, kind, help);
    for (l, s, m) in &rows {
      let v = get(s, m);
      if v.is_nan() {
        continue;
      }
      o.line(name, l, num(v));
    }
  }
  static WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
  if rows.iter().any(|(_, s, _)| s.resident_bytes.is_none())
    && !WARNED.swap(true, Ordering::Relaxed)
  {
    tracing::warn!(
      "the OS did not report how much of a collection is in RAM: \
       muninn_collection_resident_bytes is left out for it (logged once)"
    );
  }
  let summaries: &[(&str, &str, Get, Get)] = &[
    (
      "muninn_flush_duration_seconds",
      "Memtables written to segments, and the time it took.",
      |_, m| m.flushes as f64,
      |_, m| m.flush_seconds,
    ),
    (
      "muninn_compaction_duration_seconds",
      "Merges of segments (background and explicit), and the time they \
       took.",
      |_, m| m.compactions as f64,
      |_, m| m.compaction_seconds,
    ),
  ];
  for (name, help, count, sum) in summaries {
    o.head(name, "summary", help);
    for (l, s, m) in &rows {
      o.line(&format!("{name}_sum"), l, num(sum(s, m)));
      o.line(&format!("{name}_count"), l, num(count(s, m)));
    }
  }
}
