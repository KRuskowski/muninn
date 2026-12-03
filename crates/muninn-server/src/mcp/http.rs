//! MCP over Streamable HTTP: `POST /mcp` takes one JSON-RPC message (or a
//! 2025-03-26 batch) and answers with JSON; `GET` and `DELETE` answer 405
//! (no server-initiated event stream, no sessions). Requests reach these
//! handlers through the same guards as `/v1` (see `server::guarded`).
//!
//! With identity providers in the access file, `/mcp` is an OAuth 2.0
//! protected resource: `/.well-known/oauth-protected-resource` (RFC 9728)
//! names the providers as its authorization servers, and a 401 on `/mcp`
//! points to that document (`WWW-Authenticate: Bearer
//! resource_metadata="..."`), so MCP clients can sign their users in.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::header::{ALLOW, HOST};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::json;

use super::{Caller, HttpHeaders, Reply, Via};
use crate::auth::policy::Principal;
use crate::error::{ApiError, ErrorCode};
use crate::guard;
use crate::server::{AppState, blocking, json_bytes, json_response};

/// Where the protected resource metadata is served.
const METADATA_ROOT: &str = "/.well-known/oauth-protected-resource";

/// The routes of the protected resource metadata: at the root, and with
/// the path of the MCP endpoint appended (RFC 9728 section 3.1), whatever
/// that path is (`/mcp`, or the path of `--mcp-public-url`).
pub(crate) const METADATA_PATHS: [&str; 2] = [
  "/.well-known/oauth-protected-resource",
  "/.well-known/oauth-protected-resource/{*path}",
];

/// The MCP request headers, each of which may appear only once.
const SINGLE_HEADERS: [&str; 4] = [
  "mcp-protocol-version",
  "mcp-method",
  "mcp-name",
  READ_ONLY_HEADER,
];

/// The request header with which a client asks for the read tools only
/// (`muninn mcp --url --read-only` sends it).
pub(crate) const READ_ONLY_HEADER: &str = "muninn-mcp-read-only";

fn text(headers: &HeaderMap, name: &str) -> Option<String> {
  headers
    .get(name)
    .and_then(|v| v.to_str().ok())
    .map(|s| s.trim().to_string())
}

/// Whether the request asks for the read tools only: any value but `0`,
/// `false` and `no` does.
fn wants_read_only(headers: &HeaderMap) -> bool {
  text(headers, READ_ONLY_HEADER).is_some_and(|v| {
    !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no")
  })
}

/// `POST /mcp`.
pub(crate) async fn post(
  State(st): State<AppState>,
  req: Request,
) -> Result<Response, ApiError> {
  let (parts, body) = req.into_parts();
  let principal = parts
    .extensions
    .get::<Arc<Principal>>()
    .cloned()
    .ok_or_else(|| ApiError::internal("no principal on an MCP request"))?;
  let peer = parts
    .extensions
    .get::<ConnectInfo<SocketAddr>>()
    .map(|c| c.0.ip().to_string());
  let headers = parts.headers;
  // A second copy could make an intermediary and this server read
  // different values.
  if let Some(h) = SINGLE_HEADERS
    .iter()
    .find(|h| headers.get_all(**h).iter().count() > 1)
  {
    let e = super::rpc::RpcError::new(
      super::rpc::HEADER_MISMATCH,
      format!("the {h} header appears more than once"),
    );
    let body = super::rpc::failure(&serde_json::Value::Null, &e);
    return Ok(json_bytes(
      StatusCode::BAD_REQUEST,
      body.to_string().into_bytes(),
    ));
  }
  let body = guard::read_json(&st, &headers, body).await?;
  let mcp = HttpHeaders {
    version: text(&headers, "mcp-protocol-version"),
    method: text(&headers, "mcp-method"),
    name: text(&headers, "mcp-name"),
  };
  let caller = Caller {
    principal,
    read_only: wants_read_only(&headers),
    peer,
  };
  let reply = blocking(move || {
    Ok(super::handle(&st, &caller, Via::Http(&mcp), &body.bytes))
  })
  .await?;
  Ok(into_response(reply))
}

fn into_response(r: Reply) -> Response {
  if let Some(e) = r.refused {
    return e.into_response();
  }
  let status =
    StatusCode::from_u16(r.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
  match r.body {
    None => StatusCode::ACCEPTED.into_response(),
    Some(v) => json_bytes(status, v.to_string().into_bytes()),
  }
}

/// `GET` and `DELETE /mcp`: 405. Every answer comes with its POST; there
/// is no stream of server messages and no session to end.
pub(crate) async fn no_stream() -> Response {
  let mut r = ApiError::new(
    ErrorCode::MethodNotAllowed,
    "/mcp takes POST only: each request is answered with JSON, there is \
     no event stream and no session",
  )
  .into_response();
  r.headers_mut()
    .insert(ALLOW, HeaderValue::from_static("POST"));
  r
}

/// Whether `s` may go into a URL and a quoted header parameter as it is.
fn url_safe(s: &str) -> bool {
  !s.is_empty()
    && s.bytes().all(|b| {
      b.is_ascii_alphanumeric() || b"-._~:/[]%@!$&'()*+,;=".contains(&b)
    })
}

/// The URL of `/mcp` as its clients see it: `--mcp-public-url`, else the
/// scheme the server speaks and the request's `Host`.
pub(crate) fn resource_url(
  st: &AppState,
  headers: &HeaderMap,
) -> Option<String> {
  if let Some(u) = &st.cfg.mcp_public_url {
    return Some(u.trim_end_matches('/').to_string());
  }
  let scheme = if st.cfg.tls.is_some() {
    "https"
  } else {
    "http"
  };
  let host = headers.get(HOST)?.to_str().ok()?;
  url_safe(host).then(|| format!("{scheme}://{host}/mcp"))
}

/// The URL of the protected resource metadata of `resource`: the
/// well-known path inserted between its host and path (RFC 9728 section
/// 3.1).
fn metadata_url(resource: &str) -> Option<String> {
  let (scheme, rest) = resource.split_once("://")?;
  let (authority, path) = match rest.find('/') {
    Some(i) => rest.split_at(i),
    None => (rest, ""),
  };
  Some(format!(
    "{scheme}://{authority}/.well-known/oauth-protected-resource{path}"
  ))
}

/// Adds `resource_metadata` to the challenge of a 401 on `/mcp` when
/// identity providers sign tokens for this server.
pub(crate) fn challenge(
  st: &AppState,
  headers: &HeaderMap,
  e: ApiError,
) -> ApiError {
  if e.code != ErrorCode::Unauthenticated {
    return e;
  }
  let has_issuers = st
    .cfg
    .access
    .as_ref()
    .is_some_and(|a| !a.current().issuers.is_empty());
  let Some(meta) = has_issuers
    .then(|| resource_url(st, headers))
    .flatten()
    .and_then(|r| metadata_url(&r))
    .filter(|m| url_safe(m))
  else {
    return e;
  };
  let base = e.challenge().to_string();
  let sep = if base.contains('=') { ", " } else { " " };
  let mut c = format!("{base}{sep}resource_metadata=\"{meta}\"");
  let scopes = scopes(st);
  if !scopes.is_empty() {
    c += &format!(", scope=\"{}\"", scopes.join(" "));
  }
  e.with_challenge(c)
}

/// The scopes the access file's identity providers ask MCP clients to
/// request (`scopes` of `[[oidc]]`), each once.
fn scopes(st: &AppState) -> Vec<String> {
  let mut out: Vec<String> = Vec::new();
  if let Some(a) = &st.cfg.access {
    for i in &a.current().issuers {
      for s in &i.scopes {
        if !out.contains(s) {
          out.push(s.clone());
        }
      }
    }
  }
  out
}

/// The path of a URL (`/db/mcp` of `https://host/db/mcp`).
fn url_path(url: &str) -> &str {
  let rest = url.split_once("://").map_or(url, |(_, r)| r);
  rest.find('/').map_or("", |i| &rest[i..])
}

/// `GET /.well-known/oauth-protected-resource[/mcp]`: the OAuth 2.0
/// protected resource metadata of `/mcp` (RFC 9728), naming the identity
/// providers of the access file as authorization servers. 404 without
/// identity providers.
pub(crate) async fn protected_resource(
  State(st): State<AppState>,
  uri: axum::http::Uri,
  headers: HeaderMap,
) -> Result<Response, ApiError> {
  let issuers: Vec<String> = st
    .cfg
    .access
    .as_ref()
    .map(|a| {
      a.current()
        .issuers
        .iter()
        .map(|i| i.issuer.clone())
        .collect()
    })
    .unwrap_or_default();
  if issuers.is_empty() {
    return Err(ApiError::not_found(
      "no identity provider signs tokens for this server ([[oidc]] in the \
       access file); MCP clients authenticate with an API key",
    ));
  }
  let Some(resource) = resource_url(&st, &headers) else {
    return Err(ApiError::invalid(
      "the Host header cannot name a URL; set --mcp-public-url",
    ));
  };
  // At the root, or with the resource's own path appended; `/mcp` is
  // also accepted (a proxy that strips a path prefix forwards it so).
  let suffix = uri.path().strip_prefix(METADATA_ROOT).unwrap_or("");
  if !(suffix.is_empty() || suffix == url_path(&resource) || suffix == "/mcp") {
    return Err(ApiError::not_found(format!(
      "no protected resource at {suffix:?}; the metadata of /mcp is at \
       {METADATA_ROOT}{}",
      url_path(&resource)
    )));
  }
  let mut doc = json!({
    "resource": resource,
    "authorization_servers": issuers,
    "bearer_methods_supported": ["header"],
    "resource_name": "muninn",
  });
  let scopes = scopes(&st);
  if !scopes.is_empty() {
    doc["scopes_supported"] = json!(scopes);
  }
  json_response(StatusCode::OK, &doc)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn metadata_urls_insert_the_well_known_path() {
    assert_eq!(
      metadata_url("https://db.example:8443/mcp").as_deref(),
      Some("https://db.example:8443/.well-known/oauth-protected-resource/mcp")
    );
    assert_eq!(
      metadata_url("https://db.example").as_deref(),
      Some("https://db.example/.well-known/oauth-protected-resource")
    );
    assert!(metadata_url("db.example/mcp").is_none());
    assert_eq!(url_path("https://db.example/a/mcp"), "/a/mcp");
    assert_eq!(url_path("https://db.example"), "");
    assert!(url_safe("127.0.0.1:7700"));
    assert!(url_safe("[::1]:7700"));
    assert!(!url_safe("evil\" x=\"y"));
  }

  #[test]
  fn the_read_only_header_fails_safe() {
    let mut h = HeaderMap::new();
    assert!(!wants_read_only(&h));
    for (v, ro) in [("1", true), ("true", true), ("x", true), ("0", false)] {
      h.insert(READ_ONLY_HEADER, HeaderValue::from_static(v));
      assert_eq!(wants_read_only(&h), ro, "{v}");
    }
    h.insert(READ_ONLY_HEADER, HeaderValue::from_static("False"));
    assert!(!wants_read_only(&h));
  }
}
