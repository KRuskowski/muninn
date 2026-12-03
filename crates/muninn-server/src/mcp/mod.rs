//! The Model Context Protocol (MCP) server: AI agents (Claude Code,
//! Claude Desktop and other MCP clients) search and edit the database
//! through tools.
//!
//! Two transports share this engine: Streamable HTTP at `/mcp` of
//! `muninn serve` ([`http`], behind the same guards as `/v1`: Host and
//! Origin checks, credentials and roles, limits, the audit log), and
//! standard input and output of `muninn mcp` ([`stdio`]).
//!
//! The engine speaks both eras of the protocol (it is "dual-era"):
//!
//! - **Modern** ([`MODERN`], 2026-07-28): stateless. Every request names
//!   its protocol version and the client's capabilities in
//!   `params._meta`; `server/discover` describes the server; there is no
//!   handshake and no `ping`. Over HTTP the `MCP-Protocol-Version`,
//!   `Mcp-Method` and `Mcp-Name` headers must repeat the body.
//! - **Legacy** ([`LEGACY`], 2025-11-25, 2025-06-18 and 2025-03-26): a
//!   session starts with `initialize`, which negotiates the version; then
//!   `notifications/initialized`, `ping`, `tools/list`, `tools/call`.
//!   Over HTTP no session id is issued: each request is served by the
//!   version its `MCP-Protocol-Version` header names (none: 2025-03-26).
//!   Only 2025-03-26 allows batches (JSON arrays of messages).
//!
//! Tool failures the caller can act on (an unknown collection, a bad
//! filter, a missing permission) are tool results with `isError: true`;
//! protocol failures (malformed JSON-RPC, unknown methods or tools, bad
//! parameters) are JSON-RPC errors. The tools live in [`tools`].

pub(crate) mod http;
pub(crate) mod rpc;
pub(crate) mod stdio;
pub(crate) mod tools;

use std::sync::{Arc, Mutex};

use serde_json::{Map, Value, json};

use crate::auth::policy::Principal;
use crate::server::AppState;
use rpc::{Incoming, RpcError};

/// Which tools the MCP endpoint `/mcp` of the server offers
/// ([`ServerConfig::mcp`](crate::ServerConfig::mcp)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum McpMode {
  /// No `/mcp` endpoint (the default).
  #[default]
  Off,
  /// Only the tools that read: list collections, search, fetch and page
  /// through documents.
  ReadOnly,
  /// The read tools, and for callers with the `write` role (on a server
  /// that is not read-only) the tools that add, replace and delete
  /// documents.
  ReadWrite,
}

/// The protocol versions served statelessly, newest first.
pub(crate) const MODERN: &[&str] = &["2026-07-28"];
/// The protocol versions that start with `initialize`, newest first.
pub(crate) const LEGACY: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26"];
/// The only version that allows batches; also the version of an HTTP
/// request without `MCP-Protocol-Version` (which 2025-03-26 lacked).
pub(crate) const BATCH_VERSION: &str = "2025-03-26";
/// Most messages in one batch.
pub(crate) const MAX_BATCH: usize = 100;

/// The `_meta` key of a modern request's protocol version.
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
/// The `_meta` key of a modern request's client capabilities.
const META_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
/// The `_meta` key of a modern result's server identity.
const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";

/// Every supported version, newest first.
pub(crate) fn supported_versions() -> Vec<&'static str> {
  MODERN.iter().chain(LEGACY).copied().collect()
}

/// The server's name and version, as MCP reports it.
fn server_info() -> Value {
  json!({
    "name": "muninn",
    "title": "muninn",
    "version": env!("CARGO_PKG_VERSION"),
  })
}

/// What the server tells a language model about using it.
const INSTRUCTIONS: &str = "muninn is a vector database and full-text search \
  engine. Call list_collections first: it shows each collection's text \
  fields, vector dimension and the payload fields that filters may use. \
  Then search with search_text (keywords), search_vector (an embedding you \
  have) or find_similar (documents like a stored one), fetch documents with \
  get_documents, and page through them with scan_documents.";

/// Who sent a message, and what they may be offered.
pub(crate) struct Caller {
  /// The authenticated principal (everything, for `muninn mcp --data`).
  pub principal: Arc<Principal>,
  /// Offer only the read tools to this caller.
  pub read_only: bool,
  /// The peer address, for the audit log.
  pub peer: Option<String>,
}

/// The MCP headers of an HTTP request.
#[derive(Clone, Debug, Default)]
pub(crate) struct HttpHeaders {
  /// `MCP-Protocol-Version`.
  pub version: Option<String>,
  /// `Mcp-Method`.
  pub method: Option<String>,
  /// `Mcp-Name`, as sent (possibly Base64-encoded).
  pub name: Option<String>,
}

/// The state of one stdio connection: the version the last `initialize`
/// negotiated (legacy clients only).
#[derive(Default)]
pub(crate) struct StdioSession {
  negotiated: Mutex<Option<&'static str>>,
}

impl StdioSession {
  fn get(&self) -> Option<&'static str> {
    *self.negotiated.lock().unwrap_or_else(|e| e.into_inner())
  }

  fn set(&self, v: &'static str) {
    *self.negotiated.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
  }
}

/// How a message arrived.
#[derive(Clone, Copy)]
pub(crate) enum Via<'a> {
  /// A POST to `/mcp`.
  Http(&'a HttpHeaders),
  /// A line on standard input.
  Stdio(&'a StdioSession),
}

/// The answer to one HTTP body or stdio line: the JSON to send back
/// (none for notifications), and the HTTP status.
#[derive(Debug)]
pub(crate) struct Reply {
  pub body: Option<Value>,
  pub status: u16,
}

/// The protocol a request is served by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Era {
  Modern(&'static str),
  Legacy(&'static str),
}

/// A known version's static name.
fn known(list: &[&'static str], v: &str) -> Option<&'static str> {
  list.iter().copied().find(|k| *k == v)
}

fn unsupported(requested: &str) -> RpcError {
  RpcError::new(
    rpc::UNSUPPORTED_VERSION,
    format!(
      "unsupported protocol version {requested:?}; this server supports {}",
      supported_versions().join(", ")
    ),
  )
  .data(json!({"supported": supported_versions(), "requested": requested}))
}

fn mismatch(message: impl Into<String>) -> RpcError {
  RpcError::new(rpc::HEADER_MISMATCH, message)
}

/// Decodes an `Mcp-Name` header: as sent, or `=?base64?...?=`.
fn decode_header_value(v: &str) -> Option<String> {
  match v
    .strip_prefix("=?base64?")
    .and_then(|r| r.strip_suffix("?="))
  {
    Some(b64) => String::from_utf8(b64_decode(b64.as_bytes())?).ok(),
    None => Some(v.to_string()),
  }
}

/// Decodes standard base64 (RFC 4648 section 4), padding optional.
pub(crate) fn b64_decode(s: &[u8]) -> Option<Vec<u8>> {
  let s = s.strip_suffix(b"==").or(s.strip_suffix(b"=")).unwrap_or(s);
  if s.len() % 4 == 1 {
    return None;
  }
  let mut out = Vec::with_capacity(s.len() / 4 * 3 + 2);
  let (mut acc, mut bits) = (0u32, 0u32);
  for &c in s {
    let v = match c {
      b'A'..=b'Z' => c - b'A',
      b'a'..=b'z' => c - b'a' + 26,
      b'0'..=b'9' => c - b'0' + 52,
      b'+' => 62,
      b'/' => 63,
      _ => return None,
    };
    acc = (acc << 6) | u32::from(v);
    bits += 6;
    if bits >= 8 {
      bits -= 8;
      out.push((acc >> bits) as u8);
      acc &= (1 << bits) - 1;
    }
  }
  Some(out)
}

/// Encodes standard base64 with padding.
pub(crate) fn b64_encode(b: &[u8]) -> String {
  const A: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let mut out = String::with_capacity(b.len().div_ceil(3) * 4);
  for chunk in b.chunks(3) {
    let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
    let n = byte(0) << 16 | byte(1) << 8 | byte(2);
    for i in 0..4 {
      if i <= chunk.len() {
        out.push(A[(n >> (18 - 6 * i)) as usize & 63] as char);
      } else {
        out.push('=');
      }
    }
  }
  out
}

/// `value` as an HTTP header value: as it is when it is plain visible
/// ASCII (spaces inside allowed), else `=?base64?...?=`.
pub(crate) fn encode_header_value(value: &str) -> String {
  let sentinel = value.starts_with("=?base64?") && value.ends_with("?=");
  let plain = !value.is_empty()
    && value.bytes().all(|b| (0x20..0x7f).contains(&b))
    && !value.starts_with(' ')
    && !value.ends_with(' ')
    && !sentinel;
  if plain {
    value.to_string()
  } else {
    format!("=?base64?{}?=", b64_encode(value.as_bytes()))
  }
}

/// The `_meta` object of `params`, if any.
fn meta(params: Option<&Map<String, Value>>) -> Option<&Map<String, Value>> {
  params?.get("_meta")?.as_object()
}

/// Checks a modern request's `_meta` (its version is `requested`).
fn modern_era(
  requested: &Value,
  params: Option<&Map<String, Value>>,
) -> Result<&'static str, RpcError> {
  let Some(requested) = requested.as_str() else {
    return Err(RpcError::params(format!(
      "_meta.{META_VERSION} must be a string"
    )));
  };
  let Some(v) = known(MODERN, requested) else {
    return Err(unsupported(requested));
  };
  if !meta(params)
    .and_then(|m| m.get(META_CAPABILITIES))
    .is_some_and(Value::is_object)
  {
    return Err(RpcError::params(format!(
      "_meta.{META_CAPABILITIES} is missing or not an object; every \
       {v} request must carry it"
    )));
  }
  Ok(v)
}

/// The era a request is served by, after the transport's checks.
fn resolve(
  via: Via<'_>,
  method: &str,
  params: Option<&Map<String, Value>>,
) -> Result<Era, RpcError> {
  let requested = meta(params).and_then(|m| m.get(META_VERSION));
  match via {
    Via::Http(h) => {
      if let Some(requested) = requested {
        let v = modern_era(requested, params)?;
        match h.version.as_deref() {
          None => {
            return Err(mismatch("the MCP-Protocol-Version header is missing"));
          }
          Some(hv) if hv != v => {
            return Err(mismatch(format!(
              "the MCP-Protocol-Version header {hv:?} does not match \
               _meta.{META_VERSION} {v:?}"
            )));
          }
          Some(_) => {}
        }
        match h.method.as_deref() {
          None => return Err(mismatch("the Mcp-Method header is missing")),
          Some(m) if m != method => {
            return Err(mismatch(format!(
              "the Mcp-Method header {m:?} does not match the method \
               {method:?}"
            )));
          }
          Some(_) => {}
        }
        if method == "tools/call" {
          let body = params.and_then(|p| p.get("name")).and_then(Value::as_str);
          match (h.name.as_deref(), body) {
            (None, _) => {
              return Err(mismatch(
                "the Mcp-Name header is missing (tools/call needs it)",
              ));
            }
            (Some(raw), body) => {
              let Some(name) = decode_header_value(raw) else {
                return Err(mismatch(
                  "the Mcp-Name header is not valid base64 UTF-8",
                ));
              };
              if Some(name.as_str()) != body {
                return Err(mismatch(format!(
                  "the Mcp-Name header {name:?} does not match params.name"
                )));
              }
            }
          }
        }
        return Ok(Era::Modern(v));
      }
      match h.version.as_deref() {
        None => Ok(Era::Legacy(BATCH_VERSION)),
        Some(hv) => {
          if let Some(v) = known(LEGACY, hv) {
            Ok(Era::Legacy(v))
          } else if known(MODERN, hv).is_some() {
            Err(RpcError::params(format!(
              "a {hv} request must carry _meta.{META_VERSION} and \
               _meta.{META_CAPABILITIES} in its params"
            )))
          } else {
            Err(unsupported(hv))
          }
        }
      }
    }
    Via::Stdio(s) => match requested {
      Some(requested) => Ok(Era::Modern(modern_era(requested, params)?)),
      None => Ok(Era::Legacy(s.get().unwrap_or(LEGACY[0]))),
    },
  }
}

/// The HTTP status of an error response in `era` (`None`: before the
/// era is known).
fn error_status(era: Option<Era>, code: i64) -> u16 {
  match code {
    rpc::PARSE_ERROR
    | rpc::INVALID_REQUEST
    | rpc::HEADER_MISMATCH
    | rpc::UNSUPPORTED_VERSION => 400,
    rpc::INTERNAL_ERROR => 500,
    // 2026-07-28 gives these their own statuses; earlier versions answer
    // JSON-RPC errors with 200.
    rpc::METHOD_NOT_FOUND if matches!(era, Some(Era::Modern(_)) | None) => 404,
    rpc::INVALID_PARAMS if matches!(era, Some(Era::Modern(_)) | None) => 400,
    _ => 200,
  }
}

/// Handles one HTTP body or stdio line.
pub(crate) fn handle(
  st: &AppState,
  caller: &Caller,
  via: Via<'_>,
  bytes: &[u8],
) -> Reply {
  let v: Value = match serde_json::from_slice(bytes) {
    Ok(v) => v,
    Err(e) => {
      let e = RpcError::new(rpc::PARSE_ERROR, format!("not JSON: {e}"));
      return Reply {
        body: Some(rpc::failure(&Value::Null, &e)),
        status: 400,
      };
    }
  };
  match v {
    Value::Array(items) => handle_batch(st, caller, via, items),
    v => {
      let (body, status) = handle_one(st, caller, via, v);
      Reply { body, status }
    }
  }
}

fn handle_batch(
  st: &AppState,
  caller: &Caller,
  via: Via<'_>,
  items: Vec<Value>,
) -> Reply {
  let refuse = |message: String| Reply {
    body: Some(rpc::failure(&Value::Null, &RpcError::request(message))),
    status: 400,
  };
  let version = match via {
    Via::Http(h) => h.version.as_deref().unwrap_or(BATCH_VERSION).to_string(),
    Via::Stdio(s) => s.get().unwrap_or(LEGACY[0]).to_string(),
  };
  if version != BATCH_VERSION {
    return refuse(format!(
      "batches (JSON arrays) are allowed only in protocol version \
       {BATCH_VERSION}, not in {version}; send one message at a time"
    ));
  }
  if items.is_empty() {
    return refuse("the batch is empty".into());
  }
  if items.len() > MAX_BATCH {
    return refuse(format!(
      "the batch holds {} messages; at most {MAX_BATCH} are allowed",
      items.len()
    ));
  }
  let mut out = Vec::new();
  for item in items {
    let refused = match &item {
      Value::Object(m) if m.get("method") == Some(&json!("initialize")) => {
        Some("initialize must not be part of a batch")
      }
      Value::Object(m)
        if m
          .get("params")
          .and_then(|p| p.get("_meta"))
          .and_then(|x| x.get(META_VERSION))
          .is_some() =>
      {
        Some("a batch may only hold 2025-03-26 messages")
      }
      _ => None,
    };
    if let Some(why) = refused {
      let id = item.get("id").cloned().unwrap_or(Value::Null);
      out.push(rpc::failure(&id, &RpcError::request(why)));
      continue;
    }
    if let (Some(body), _) = handle_one(st, caller, via, item) {
      out.push(body);
    }
  }
  if out.is_empty() {
    return Reply {
      body: None,
      status: 202,
    };
  }
  Reply {
    body: Some(Value::Array(out)),
    status: 200,
  }
}

/// Handles one message; returns the response (none for notifications and
/// client responses) and its HTTP status.
fn handle_one(
  st: &AppState,
  caller: &Caller,
  via: Via<'_>,
  v: Value,
) -> (Option<Value>, u16) {
  let msg = match rpc::classify(v) {
    Ok(m) => m,
    Err((id, e)) => {
      let status = error_status(None, e.code);
      return (Some(rpc::failure(&id, &e)), status);
    }
  };
  let (id, method, params) = match msg {
    Incoming::Response => return (None, 202),
    Incoming::Notification { method, params } => {
      // notifications/initialized and notifications/cancelled need
      // nothing here (stdio handles cancellation); others are ignored,
      // as JSON-RPC asks. A version header this server cannot serve is
      // still refused.
      if let (Via::Http(h), None) = (via, meta(params.as_ref()))
        && let Some(v) = h.version.as_deref()
        && known(&supported_versions(), v).is_none()
      {
        return (Some(rpc::failure(&Value::Null, &unsupported(v))), 400);
      }
      tracing::debug!("MCP notification {method}");
      return (None, 202);
    }
    Incoming::Request { id, method, params } => (id, method, params),
  };
  let era = match resolve(via, &method, params.as_ref()) {
    Ok(e) => e,
    Err(e) => {
      let status = error_status(None, e.code);
      return (Some(rpc::failure(&id, &e)), status);
    }
  };
  match dispatch(st, caller, via, era, &method, params.unwrap_or_default()) {
    Ok(mut result) => {
      if let Era::Modern(_) = era {
        result["resultType"] = json!("complete");
        let meta = result
          .as_object_mut()
          .map(|o| o.entry("_meta").or_insert_with(|| json!({})));
        if let Some(Value::Object(m)) = meta {
          m.insert(META_SERVER.into(), server_info());
        }
      }
      (Some(rpc::success(&id, result)), 200)
    }
    Err(e) => {
      let status = error_status(Some(era), e.code);
      (Some(rpc::failure(&id, &e)), status)
    }
  }
}

/// Caching hints of a cacheable modern result: lists differ by caller
/// when the server authenticates.
fn cache_hints(st: &AppState, result: &mut Value, era: Era) {
  if let Era::Modern(_) = era {
    let private = st.cfg.api_key.is_some() || st.cfg.access.is_some();
    result["ttlMs"] = json!(300_000);
    result["cacheScope"] = json!(if private { "private" } else { "public" });
  }
}

fn capabilities() -> Value {
  json!({"tools": {"listChanged": false}})
}

fn dispatch(
  st: &AppState,
  caller: &Caller,
  via: Via<'_>,
  era: Era,
  method: &str,
  params: Map<String, Value>,
) -> Result<Value, RpcError> {
  let modern = matches!(era, Era::Modern(_));
  match method {
    "server/discover" if modern => {
      let mut r = json!({
        "supportedVersions": supported_versions(),
        "capabilities": capabilities(),
        "instructions": INSTRUCTIONS,
      });
      cache_hints(st, &mut r, era);
      Ok(r)
    }
    "initialize" if !modern => {
      let Some(requested) =
        params.get("protocolVersion").and_then(Value::as_str)
      else {
        return Err(RpcError::params(
          "initialize needs params.protocolVersion (a string)",
        ));
      };
      // The requested version if it is a legacy one; else the newest
      // legacy version (a client that wants a modern version does not
      // send initialize).
      let version = known(LEGACY, requested).unwrap_or(LEGACY[0]);
      if let Via::Stdio(s) = via {
        s.set(version);
      }
      Ok(json!({
        "protocolVersion": version,
        "capabilities": capabilities(),
        "serverInfo": server_info(),
        "instructions": INSTRUCTIONS,
      }))
    }
    "ping" if !modern => Ok(json!({})),
    "tools/list" => {
      if params.get("cursor").is_some_and(|c| !c.is_null()) {
        return Err(RpcError::params(
          "unknown cursor: this server lists every tool on one page",
        ));
      }
      let mut r = json!({"tools": tools::list(st, caller)});
      cache_hints(st, &mut r, era);
      Ok(r)
    }
    "tools/call" => {
      let Some(name) = params.get("name").and_then(Value::as_str) else {
        return Err(RpcError::params(
          "tools/call needs params.name (a string)",
        ));
      };
      let empty = Map::new();
      let args = match params.get("arguments") {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(a)) => a,
        Some(_) => {
          return Err(RpcError::params("params.arguments must be an object"));
        }
      };
      let out = tools::call(st, caller, name, args)?;
      Ok(json!({
        "content": [{"type": "text", "text": out.text}],
        "isError": !out.ok,
      }))
    }
    "initialize" => Err(RpcError::new(
      rpc::METHOD_NOT_FOUND,
      format!(
        "initialize is not part of protocol version {}: requests carry \
         their version in _meta (call server/discover)",
        MODERN[0]
      ),
    )),
    "server/discover" => Err(RpcError::new(
      rpc::METHOD_NOT_FOUND,
      format!(
        "server/discover needs _meta.{META_VERSION} ({}) in its params",
        MODERN[0]
      ),
    )),
    m => Err(RpcError::new(
      rpc::METHOD_NOT_FOUND,
      format!(
        "method {m:?} not found; this server offers {}",
        if modern {
          "server/discover, tools/list and tools/call"
        } else {
          "initialize, ping, tools/list and tools/call"
        }
      ),
    )),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn base64_round_trips_and_refuses_garbage() {
    for s in ["", "a", "ab", "abc", "abcd", "Hello, 世界", " padded "] {
      let e = b64_encode(s.as_bytes());
      assert_eq!(b64_decode(e.as_bytes()).unwrap(), s.as_bytes(), "{s}");
    }
    assert_eq!(
      b64_encode(b"Hello, \xe4\xb8\x96\xe7\x95\x8c"),
      "SGVsbG8sIOS4lueVjA=="
    );
    assert!(b64_decode(b"a").is_none());
    assert!(b64_decode(b"ab$d").is_none());
  }

  #[test]
  fn header_values_are_encoded_when_needed() {
    assert_eq!(encode_header_value("search_text"), "search_text");
    assert_eq!(encode_header_value(" padded "), "=?base64?IHBhZGRlZCA=?=");
    assert_eq!(
      encode_header_value("=?base64?literal?="),
      "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="
    );
    for v in ["plain", "Hello, 世界", "line1\nline2", " x", "=?base64?x?="] {
      assert_eq!(decode_header_value(&encode_header_value(v)).unwrap(), v);
    }
  }

  #[test]
  fn statuses_follow_the_era() {
    let modern = Some(Era::Modern(MODERN[0]));
    let legacy = Some(Era::Legacy(LEGACY[0]));
    assert_eq!(error_status(modern, rpc::METHOD_NOT_FOUND), 404);
    assert_eq!(error_status(legacy, rpc::METHOD_NOT_FOUND), 200);
    assert_eq!(error_status(modern, rpc::INVALID_PARAMS), 400);
    assert_eq!(error_status(legacy, rpc::INVALID_PARAMS), 200);
    assert_eq!(error_status(None, rpc::UNSUPPORTED_VERSION), 400);
    assert_eq!(error_status(legacy, rpc::PARSE_ERROR), 400);
  }
}
