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

use serde_json::value::RawValue;
use serde_json::{Value, json};

use crate::auth::policy::Principal;
use crate::error::{ApiError, ErrorCode};
use crate::server::AppState;
use rpc::{Incoming, Members, RpcError};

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
pub(crate) const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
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
/// (none for notifications), and the HTTP status; or, over HTTP, a
/// refusal in the API's error format (a batch beyond the request limit).
#[derive(Debug)]
pub(crate) struct Reply {
  pub body: Option<Value>,
  pub status: u16,
  pub refused: Option<ApiError>,
}

impl Reply {
  fn new(body: Option<Value>, status: u16) -> Self {
    Self {
      body,
      status,
      refused: None,
    }
  }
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

/// The `_meta` members of `params`, if any.
fn meta<'a>(params: Option<&Members<'a>>) -> Option<Members<'a>> {
  rpc::members(params?.get("_meta")?)
}

/// Checks a modern request's `_meta` (its version is `requested`).
fn modern_era(
  requested: &RawValue,
  meta: &Members<'_>,
) -> Result<&'static str, RpcError> {
  let Some(requested) = rpc::string(requested) else {
    return Err(RpcError::params(format!(
      "_meta.{META_VERSION} must be a string"
    )));
  };
  let Some(v) = known(MODERN, &requested) else {
    return Err(unsupported(&requested));
  };
  if meta.get(META_CAPABILITIES).map(|r| rpc::kind(r)) != Some("an object") {
    return Err(RpcError::params(format!(
      "_meta.{META_CAPABILITIES} is missing or not an object; every \
       {v} request must carry it"
    )));
  }
  Ok(v)
}

/// Checks the headers that mirror the body, `Mcp-Method` and `Mcp-Name`,
/// in every protocol version: present, they must equal the body (an
/// intermediary may route or authorize by them); 2026-07-28 requires
/// them.
fn check_mirrors(
  h: &HttpHeaders,
  method: &str,
  params: Option<&Members<'_>>,
  required: bool,
) -> Result<(), RpcError> {
  match h.method.as_deref() {
    None if required => {
      return Err(mismatch("the Mcp-Method header is missing"));
    }
    Some(m) if m != method => {
      return Err(mismatch(format!(
        "the Mcp-Method header {m:?} does not match the method {method:?}"
      )));
    }
    _ => {}
  }
  let body = params.and_then(|p| {
    rpc::member_str(p, "name").or_else(|| rpc::member_str(p, "uri"))
  });
  match h.name.as_deref() {
    None if required && method == "tools/call" => Err(mismatch(
      "the Mcp-Name header is missing (tools/call needs it)",
    )),
    None => Ok(()),
    Some(raw) => {
      let Some(name) = decode_header_value(raw) else {
        return Err(mismatch("the Mcp-Name header is not valid base64 UTF-8"));
      };
      if Some(&name) != body.as_ref() {
        return Err(mismatch(format!(
          "the Mcp-Name header {name:?} does not match params.name"
        )));
      }
      Ok(())
    }
  }
}

/// The era a request is served by, after the transport's checks.
fn resolve(
  via: Via<'_>,
  method: &str,
  params: Option<&Members<'_>>,
) -> Result<Era, RpcError> {
  let meta = meta(params).unwrap_or_default();
  let requested = meta.get(META_VERSION);
  match via {
    Via::Http(h) => {
      if let Some(requested) = requested {
        let v = modern_era(requested, &meta)?;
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
        check_mirrors(h, method, params, true)?;
        return Ok(Era::Modern(v));
      }
      let era = match h.version.as_deref() {
        None => Era::Legacy(BATCH_VERSION),
        Some(hv) => {
          if let Some(v) = known(LEGACY, hv) {
            Era::Legacy(v)
          } else if known(MODERN, hv).is_some() {
            return Err(RpcError::params(format!(
              "a {hv} request must carry _meta.{META_VERSION} and \
               _meta.{META_CAPABILITIES} in its params"
            )));
          } else {
            return Err(unsupported(hv));
          }
        }
      };
      check_mirrors(h, method, params, false)?;
      Ok(era)
    }
    Via::Stdio(s) => match requested {
      Some(requested) => Ok(Era::Modern(modern_era(requested, &meta)?)),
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
  // Checks the syntax without building a tree.
  let raw: &RawValue = match serde_json::from_slice(bytes) {
    Ok(v) => v,
    Err(e) => {
      let e = RpcError::new(rpc::PARSE_ERROR, format!("not JSON: {e}"));
      return Reply::new(Some(rpc::failure(&Value::Null, &e)), 400);
    }
  };
  if rpc::kind(raw) == "an array" {
    return handle_batch(st, caller, via, raw);
  }
  let (body, status) = handle_one(st, caller, via, raw);
  Reply::new(body, status)
}

fn handle_batch(
  st: &AppState,
  caller: &Caller,
  via: Via<'_>,
  raw: &RawValue,
) -> Reply {
  let refuse = |message: String| {
    let e = RpcError::request(message);
    Reply::new(Some(rpc::failure(&Value::Null, &e)), 400)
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
  if let Via::Http(h) = via
    && (h.method.is_some() || h.name.is_some())
  {
    let e = mismatch("a batch cannot carry Mcp-Method or Mcp-Name headers");
    return Reply::new(Some(rpc::failure(&Value::Null, &e)), 400);
  }
  let items: Vec<&RawValue> = match serde_json::from_str(raw.get()) {
    Ok(v) => v,
    Err(e) => return refuse(format!("not a batch: {e}")),
  };
  if items.is_empty() {
    return refuse("the batch is empty".into());
  }
  if items.len() > MAX_BATCH {
    return refuse(format!(
      "the batch holds {} messages; at most {MAX_BATCH} are allowed",
      items.len()
    ));
  }
  let peeks: Vec<Option<rpc::Peek>> =
    items.iter().map(|i| rpc::peek(i)).collect();
  // Every tool call counts against the requests in flight, like a request
  // of its own (the HTTP request already holds one permit).
  let calls = peeks
    .iter()
    .filter(|p| {
      p.as_ref()
        .is_some_and(|p| p.method.as_deref() == Some("tools/call"))
    })
    .count();
  let _permits = match via {
    Via::Http(_) if calls > 1 => {
      let n = u32::try_from(calls - 1).unwrap_or(u32::MAX);
      match st.limits.requests.clone().try_acquire_many_owned(n) {
        Ok(p) => Some(p),
        Err(_) => {
          return Reply {
            body: None,
            status: 503,
            refused: Some(ApiError::new(
              ErrorCode::Unavailable,
              format!(
                "too many requests in flight for a batch of {calls} tool \
                 calls (each counts as a request); retry shortly"
              ),
            )),
          };
        }
      }
    }
    _ => None,
  };
  let mut out = Vec::new();
  for (item, peek) in items.into_iter().zip(peeks) {
    let refused = match &peek {
      Some(p) if p.method.as_deref() == Some("initialize") => {
        Some("initialize must not be part of a batch")
      }
      Some(p) if p.version.is_some() => {
        Some("a batch may only hold 2025-03-26 messages")
      }
      _ => None,
    };
    if let Some(why) = refused {
      let id = peek.and_then(|p| p.id).unwrap_or(Value::Null);
      out.push(rpc::failure(&id, &RpcError::request(why)));
      continue;
    }
    if let (Some(body), _) = handle_one(st, caller, via, item) {
      out.push(body);
    }
  }
  if out.is_empty() {
    return Reply::new(None, 202);
  }
  Reply::new(Some(Value::Array(out)), 200)
}

/// Handles one message; returns the response (none for notifications and
/// client responses) and its HTTP status.
fn handle_one(
  st: &AppState,
  caller: &Caller,
  via: Via<'_>,
  raw: &RawValue,
) -> (Option<Value>, u16) {
  let msg = match rpc::classify(raw) {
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
      // as JSON-RPC asks. A version header this server cannot serve, or
      // a mirrored header that disagrees, is still refused.
      if let Via::Http(h) = via {
        if meta(params.as_ref()).is_none()
          && let Some(v) = h.version.as_deref()
          && known(&supported_versions(), v).is_none()
        {
          return (Some(rpc::failure(&Value::Null, &unsupported(v))), 400);
        }
        if let Err(e) = check_mirrors(h, &method, params.as_ref(), false) {
          return (Some(rpc::failure(&Value::Null, &e)), 400);
        }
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

/// Caching hints of a cacheable modern result. `private` for answers
/// that depend on the request (the tools offered depend on the caller's
/// role and on the read-only request header).
fn cache_hints(result: &mut Value, era: Era, private: bool) {
  if let Era::Modern(_) = era {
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
  params: Members<'_>,
) -> Result<Value, RpcError> {
  let modern = matches!(era, Era::Modern(_));
  match method {
    "server/discover" if modern => {
      let mut r = json!({
        "supportedVersions": supported_versions(),
        "capabilities": capabilities(),
        "instructions": INSTRUCTIONS,
      });
      // The same for every caller.
      cache_hints(&mut r, era, false);
      Ok(r)
    }
    "initialize" if !modern => {
      let Some(requested) = rpc::member_str(&params, "protocolVersion") else {
        return Err(RpcError::params(
          "initialize needs params.protocolVersion (a string)",
        ));
      };
      // The requested version if it is a legacy one; else the newest
      // legacy version (a client that wants a modern version does not
      // send initialize).
      let version = known(LEGACY, &requested).unwrap_or(LEGACY[0]);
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
      if rpc::has(&params, "cursor") {
        return Err(RpcError::params(
          "unknown cursor: this server lists every tool on one page",
        ));
      }
      let mut r = json!({"tools": tools::list(st, caller)});
      cache_hints(&mut r, era, true);
      Ok(r)
    }
    "tools/call" => {
      let Some(name) = rpc::member_str(&params, "name") else {
        return Err(RpcError::params(
          "tools/call needs params.name (a string)",
        ));
      };
      let empty = RawValue::from_string("{}".into())
        .map_err(|e| RpcError::new(rpc::INTERNAL_ERROR, e.to_string()))?;
      let args: &RawValue = match params.get("arguments") {
        None => &empty,
        Some(a) if rpc::kind(a) == "null" => &empty,
        Some(a) if rpc::kind(a) == "an object" => a,
        Some(_) => {
          return Err(RpcError::params("params.arguments must be an object"));
        }
      };
      let out = tools::call(st, caller, &name, args)?;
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
