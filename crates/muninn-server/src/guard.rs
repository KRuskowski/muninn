//! Request guards: which hosts may call the API, the cap on requests in
//! flight, and reading request bodies within the size, memory and time
//! limits. Who may call it is decided in `crate::auth`.
//!
//! Browsers are the threat these checks address. Any web page can send a
//! "simple" cross-origin POST (`text/plain`, no preflight) to a server on
//! 127.0.0.1, and a DNS-rebinding page can even read the answers under its
//! own host name. Requiring `application/json` bodies makes every write a
//! non-simple request that the browser preflights (and this server never
//! approves); checking `Host` and `Origin` refuses rebinding pages and
//! cross-origin requests outright.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST};
use axum::http::{HeaderMap, Method};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use http_body_util::{BodyExt, LengthLimitError, Limited};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::error::{ApiError, ErrorCode};
use crate::server::AppState;

/// The host part of `authority` (`host`, `host:port`, `[v6]:port`),
/// lowercased, without brackets or a trailing dot.
pub(crate) fn host_of(authority: &str) -> String {
  let a = authority.trim();
  let host = if let Some(rest) = a.strip_prefix('[') {
    rest.split(']').next().unwrap_or("")
  } else {
    match a.rsplit_once(':') {
      Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h,
      _ => a,
    }
  };
  host.trim_end_matches('.').to_ascii_lowercase()
}

/// The host of an `Origin` header (`scheme://host[:port]`), if it has one.
fn origin_host(origin: &str) -> Option<String> {
  let (_, rest) = origin.split_once("://")?;
  Some(host_of(rest.split('/').next().unwrap_or("")))
}

fn host_allowed(st: &AppState, host: &str) -> bool {
  let hosts = &st.cfg.allowed_hosts;
  hosts.iter().any(|h| h == "*" || h == host)
}

/// Whether every request must carry a credential that browsers never add
/// by themselves: an API key or a token (`--api-key`, or an access file
/// without a `[proxy]`). False when some credentials are ambient: client
/// certificates and a signing-in proxy's session (its identity headers)
/// are added by the browser to any request, also one a page of another
/// site makes it send; and so is nothing at all.
pub(crate) fn only_explicit_credentials(cfg: &crate::ServerConfig) -> bool {
  let proxy = cfg
    .access
    .as_ref()
    .is_some_and(|a| a.current().proxy.is_some());
  (cfg.api_key.is_some() || cfg.access.is_some()) && !proxy
}

/// Refuses requests whose `Host` (or absolute URI) or `Origin` names a
/// host outside [`crate::ServerConfig::allowed_hosts`] (where `*` covers
/// `Origin` only when every request needs an explicit credential, see
/// [`only_explicit_credentials`]).
pub(crate) async fn check_host(
  State(st): State<AppState>,
  req: Request,
  next: Next,
) -> Response {
  let authority = req
    .uri()
    .authority()
    .map(|a| a.as_str().to_string())
    .or_else(|| {
      req
        .headers()
        .get(HOST)
        .and_then(|h| h.to_str().ok())
        .map(String::from)
    });
  let any = st.cfg.allowed_hosts.iter().any(|h| h == "*");
  if !any {
    let Some(authority) = authority else {
      return ApiError::new(ErrorCode::Forbidden, "the Host header is missing")
        .into_response();
    };
    let host = host_of(&authority);
    if !host_allowed(&st, &host) {
      return ApiError::new(
        ErrorCode::Forbidden,
        format!(
          "host {host:?} is not allowed; start the server with \
           --allowed-host {host} to accept it"
        ),
      )
      .into_response();
    }
  }
  if let Some(origin) = req.headers().get("origin") {
    let host = origin.to_str().ok().and_then(origin_host);
    // `*` lets pages of any origin through only when every request needs
    // a key or token: browsers never add those by themselves. With
    // ambient credentials (client certificates, a proxy's session) or
    // none, only the listed hosts count, so another site's page cannot
    // make a visitor's browser send a form POST (/flush, /compact).
    let any_origin = any && only_explicit_credentials(&st.cfg);
    let ok = match &host {
      Some(h) => {
        any_origin || st.cfg.allowed_hosts.iter().any(|a| a != "*" && a == h)
      }
      None => false, // "null" or garbage: sandboxed or file:// pages
    };
    if !ok {
      return ApiError::new(
        ErrorCode::Forbidden,
        "cross-origin requests from web pages are not allowed",
      )
      .into_response();
    }
  }
  next.run(req).await
}

/// Refuses a request that changes something (any method but `GET`,
/// `HEAD` and `OPTIONS`) unless it can only have come from the server's
/// own pages or from a program, never from another web site: used for
/// credentials a browser attaches by itself (a signing-in proxy's session
/// cookie), which a cross-site form would otherwise carry along.
///
/// Such a request must declare `Content-Type: application/json` (or
/// `application/x-ndjson`), which a page of another site can only send
/// after a CORS preflight this server never approves; its
/// `Sec-Fetch-Site`, if present, must be `same-origin` or `none`; and its
/// `Origin`, if present, must name the host of the request itself,
/// whatever `--allowed-host` accepts.
pub(crate) fn check_same_origin_write(
  method: &Method,
  headers: &HeaderMap,
) -> Result<(), ApiError> {
  if matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS) {
    return Ok(());
  }
  let refuse = |why: &str| {
    Err(ApiError::new(
      ErrorCode::Forbidden,
      format!(
        "refused a change signed in through the proxy: {why} (protection \
         against cross-site requests; programs should send \
         Content-Type: application/json, or use an API key or token)"
      ),
    ))
  };
  let text = |name| headers.get(name).and_then(|v| v.to_str().ok());
  let site = text("sec-fetch-site").map(str::to_ascii_lowercase);
  if site
    .as_deref()
    .is_some_and(|s| s != "same-origin" && s != "none")
  {
    return refuse("the browser says it comes from another site");
  }
  if let Some(origin) = headers.get("origin") {
    let host = headers.get(HOST).and_then(|h| h.to_str().ok()).map(host_of);
    let origin = origin.to_str().ok().and_then(origin_host);
    if origin.is_none() || origin != host {
      return refuse("its Origin is another site");
    }
  }
  if check_content_type(headers, &["application/json", "application/x-ndjson"])
    .is_err()
  {
    return refuse("it has no Content-Type: application/json");
  }
  Ok(())
}

/// Refuses requests beyond [`crate::ServerConfig::max_requests`] in
/// flight with 503, instead of queueing them without bound.
pub(crate) async fn limit_requests(
  State(st): State<AppState>,
  req: Request,
  next: Next,
) -> Response {
  let Ok(_permit) = st.limits.requests.clone().try_acquire_owned() else {
    return ApiError::new(
      ErrorCode::Unavailable,
      "too many requests in flight; retry shortly",
    )
    .into_response();
  };
  next.run(req).await
}

/// Shared limits of one server.
pub(crate) struct Limits {
  /// One permit per request in flight.
  pub requests: Arc<Semaphore>,
  /// One permit per byte of request bodies held in memory.
  pub body_bytes: Arc<Semaphore>,
  /// One permit per bulk request in flight.
  pub bulk: Arc<Semaphore>,
}

/// Fails unless the `Content-Type` is one of `allowed` (parameters such as
/// `charset` are ignored).
pub(crate) fn check_content_type(
  headers: &HeaderMap,
  allowed: &[&str],
) -> Result<(), ApiError> {
  let ct = headers
    .get(CONTENT_TYPE)
    .and_then(|v| v.to_str().ok())
    .map(|v| {
      v.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
    });
  match ct {
    Some(ct) if allowed.contains(&ct.as_str()) => Ok(()),
    Some(ct) => Err(ApiError::new(
      ErrorCode::UnsupportedMediaType,
      format!(
        "Content-Type {ct:?} is not accepted here; send {}",
        allowed.join(" or ")
      ),
    )),
    None => Err(ApiError::new(
      ErrorCode::UnsupportedMediaType,
      format!("the Content-Type header is missing; send {}", allowed[0]),
    )),
  }
}

/// Reserves `bytes` of the in-flight body budget, or fails with 503.
pub(crate) fn reserve_body_bytes(
  st: &AppState,
  bytes: usize,
) -> Result<OwnedSemaphorePermit, ApiError> {
  let n = u32::try_from(bytes.max(1)).unwrap_or(u32::MAX);
  st.limits
    .body_bytes
    .clone()
    .try_acquire_many_owned(n)
    .map_err(|_| {
      ApiError::new(
        ErrorCode::Unavailable,
        "too much request data in flight; retry shortly",
      )
    })
}

/// A request body read into memory, and its share of the in-flight body
/// budget (released when this is dropped).
pub(crate) struct JsonBody {
  pub bytes: Bytes,
  _permit: OwnedSemaphorePermit,
}

/// Reads a JSON request body: checks the content type, refuses bodies
/// over the limit by their `Content-Length` before reading, reserves the
/// body's bytes of the in-flight budget, and reads within the body
/// timeout.
pub(crate) async fn read_json(
  st: &AppState,
  headers: &HeaderMap,
  body: Body,
) -> Result<JsonBody, ApiError> {
  check_content_type(headers, &["application/json"])?;
  let limit = st.cfg.body_limit;
  let too_large = || {
    ApiError::new(
      ErrorCode::PayloadTooLarge,
      format!("request body exceeds the limit of {limit} bytes"),
    )
  };
  let declared = headers
    .get(CONTENT_LENGTH)
    .and_then(|v| v.to_str().ok())
    .and_then(|v| v.parse::<u64>().ok());
  if declared.is_some_and(|n| n > limit as u64) {
    return Err(too_large());
  }
  // Without a length (chunked), assume the worst.
  let permit = reserve_body_bytes(st, declared.map_or(limit, |n| n as usize))?;
  let read = Limited::new(body, limit).collect();
  let collected = tokio::time::timeout(st.cfg.body_timeout, read)
    .await
    .map_err(|_| {
      ApiError::new(
        ErrorCode::RequestTimeout,
        format!(
          "the request body did not arrive within {:?}",
          st.cfg.body_timeout
        ),
      )
    })?
    .map_err(|e| {
      if e.downcast_ref::<LengthLimitError>().is_some() {
        too_large()
      } else {
        ApiError::invalid(format!("reading request body: {e}"))
      }
    })?;
  Ok(JsonBody {
    bytes: collected.to_bytes(),
    _permit: permit,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn hosts_and_origins() {
    assert_eq!(host_of("127.0.0.1:7700"), "127.0.0.1");
    assert_eq!(host_of("LocalHost."), "localhost");
    assert_eq!(host_of("[::1]:7700"), "::1");
    assert_eq!(host_of("[::1]"), "::1");
    assert_eq!(host_of("evil.example:80"), "evil.example");
    assert_eq!(
      origin_host("http://evil.example:8080/x").as_deref(),
      Some("evil.example")
    );
    assert_eq!(origin_host("null"), None);
  }
}
