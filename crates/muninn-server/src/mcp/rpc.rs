//! JSON-RPC 2.0 messages as MCP uses them: requests (with an id that is a
//! string or a number, never null), notifications (no id) and the
//! responses the server sends. Parsing never panics and says what is
//! wrong, so a client sees why its message was refused.
//!
//! Messages are read without building a JSON tree: the envelope's members
//! are borrowed slices of the body ([`RawValue`]), and `params` is a map of
//! raw members, each parsed into a typed value only when it is used. So a
//! large argument (a vector, documents) costs about what the HTTP API
//! costs for it, not the several times its size a `serde_json::Value`
//! tree takes.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use serde_json::{Value, json};

/// The message is not JSON.
pub(crate) const PARSE_ERROR: i64 = -32700;
/// The JSON is not a valid request.
pub(crate) const INVALID_REQUEST: i64 = -32600;
/// No such method (on this protocol version).
pub(crate) const METHOD_NOT_FOUND: i64 = -32601;
/// Missing or wrong parameters, an unknown tool.
pub(crate) const INVALID_PARAMS: i64 = -32602;
/// A failure of the server itself.
pub(crate) const INTERNAL_ERROR: i64 = -32603;
/// MCP 2026-07-28: an HTTP header disagrees with the body, or is missing.
pub(crate) const HEADER_MISMATCH: i64 = -32020;
/// MCP 2026-07-28: the protocol version is not supported.
pub(crate) const UNSUPPORTED_VERSION: i64 = -32022;

/// A JSON-RPC error object.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RpcError {
  pub code: i64,
  pub message: String,
  pub data: Option<Value>,
}

impl RpcError {
  /// An error with `code` and `message`.
  pub(crate) fn new(code: i64, message: impl Into<String>) -> Self {
    Self {
      code,
      message: message.into(),
      data: None,
    }
  }

  /// Adds `data`.
  pub(crate) fn data(mut self, data: Value) -> Self {
    self.data = Some(data);
    self
  }

  /// [`INVALID_PARAMS`].
  pub(crate) fn params(message: impl Into<String>) -> Self {
    Self::new(INVALID_PARAMS, message)
  }

  /// [`INVALID_REQUEST`].
  pub(crate) fn request(message: impl Into<String>) -> Self {
    Self::new(INVALID_REQUEST, message)
  }

  fn to_json(&self) -> Value {
    let mut e = json!({"code": self.code, "message": self.message});
    if let Some(d) = &self.data {
      e["data"] = d.clone();
    }
    e
  }
}

/// An object's members, as raw JSON borrowed from the message.
pub(crate) type Members<'a> = BTreeMap<String, &'a RawValue>;

/// One message from a client.
#[derive(Debug)]
pub(crate) enum Incoming<'a> {
  /// A request, to be answered.
  Request {
    id: Value,
    method: String,
    params: Option<Members<'a>>,
  },
  /// A notification: never answered.
  Notification {
    method: String,
    params: Option<Members<'a>>,
  },
  /// A response to a request of the server. This server sends none, so
  /// it is ignored.
  Response,
}

/// The kind of JSON a raw value holds, by its first character.
pub(crate) fn kind(raw: &RawValue) -> &'static str {
  match raw.get().trim_start().as_bytes().first() {
    Some(b'{') => "an object",
    Some(b'[') => "an array",
    Some(b'"') => "a string",
    Some(b't' | b'f') => "a boolean",
    Some(b'n') => "null",
    _ => "a number",
  }
}

/// Deserializes a member as raw JSON, `null` included (a plain
/// `Option<&RawValue>` would turn `null` into "absent").
fn raw_member<'de, D: Deserializer<'de>>(
  d: D,
) -> Result<Option<&'de RawValue>, D::Error> {
  <&RawValue>::deserialize(d).map(Some)
}

/// The members of a message that matter, borrowed.
#[derive(Deserialize)]
struct Envelope<'a> {
  #[serde(default, borrow, deserialize_with = "raw_member")]
  jsonrpc: Option<&'a RawValue>,
  #[serde(default, borrow, deserialize_with = "raw_member")]
  id: Option<&'a RawValue>,
  #[serde(default, borrow, deserialize_with = "raw_member")]
  method: Option<&'a RawValue>,
  #[serde(default, borrow, deserialize_with = "raw_member")]
  params: Option<&'a RawValue>,
  #[serde(default, borrow, deserialize_with = "raw_member")]
  result: Option<&'a RawValue>,
  #[serde(default, borrow, deserialize_with = "raw_member")]
  error: Option<&'a RawValue>,
}

/// The members of a raw JSON object (`None` if it is not an object).
pub(crate) fn members(raw: &RawValue) -> Option<Members<'_>> {
  if kind(raw) != "an object" {
    return None;
  }
  serde_json::from_str(raw.get()).ok()
}

/// A raw member as a string, if it is one.
pub(crate) fn string(raw: &RawValue) -> Option<String> {
  if kind(raw) != "a string" {
    return None;
  }
  serde_json::from_str(raw.get()).ok()
}

/// A member of `m` as a string, if it is one.
pub(crate) fn member_str(m: &Members<'_>, key: &str) -> Option<String> {
  m.get(key).and_then(|r| string(r))
}

/// Whether member `key` of `m` is present and not `null`.
pub(crate) fn has(m: &Members<'_>, key: &str) -> bool {
  m.get(key).is_some_and(|r| kind(r) != "null")
}

/// Reads one message. A message that is no valid request comes back with
/// the id to answer it with (`null` if that cannot be told) and the
/// error.
pub(crate) fn classify(
  raw: &RawValue,
) -> Result<Incoming<'_>, (Value, RpcError)> {
  if kind(raw) != "an object" {
    return Err((
      Value::Null,
      RpcError::request(format!(
        "a message must be a JSON object, got {}",
        kind(raw)
      )),
    ));
  }
  let env: Envelope<'_> = serde_json::from_str(raw.get()).map_err(|e| {
    (
      Value::Null,
      RpcError::request(format!("not a JSON-RPC message: {e}")),
    )
  })?;
  // The id, if it can be answered with.
  let id = match env.id {
    None => None,
    Some(r) if matches!(kind(r), "a string" | "a number") => {
      Some(serde_json::from_str::<Value>(r.get()).map_err(|e| {
        (Value::Null, RpcError::request(format!("bad id: {e}")))
      })?)
    }
    Some(r) => {
      return Err((
        Value::Null,
        RpcError::request(format!(
          "\"id\" must be a string or a number, got {}",
          kind(r)
        )),
      ));
    }
  };
  let answer_with = id.clone().unwrap_or(Value::Null);
  if env.jsonrpc.and_then(string).as_deref() != Some("2.0") {
    return Err((
      answer_with,
      RpcError::request("\"jsonrpc\" must be \"2.0\""),
    ));
  }
  let method = match env.method {
    Some(r) => match string(r) {
      Some(s) => s,
      None => {
        return Err((
          answer_with,
          RpcError::request(format!(
            "\"method\" must be a string, got {}",
            kind(r)
          )),
        ));
      }
    },
    None if id.is_some() && (env.result.is_some() || env.error.is_some()) => {
      return Ok(Incoming::Response);
    }
    None => {
      return Err((answer_with, RpcError::request("\"method\" is missing")));
    }
  };
  let params = match env.params {
    None => None,
    Some(r) => match members(r) {
      Some(m) => Some(m),
      None => {
        return Err((
          answer_with,
          RpcError::params(format!(
            "\"params\" must be an object, got {}",
            kind(r)
          )),
        ));
      }
    },
  };
  Ok(match id {
    Some(id) => Incoming::Request { id, method, params },
    None => Incoming::Notification { method, params },
  })
}

/// What a client message says about itself, for the stdio transport: its
/// id, method, protocol version (2026-07-28 messages) and tool name.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Peek {
  pub id: Option<Value>,
  pub method: Option<String>,
  pub version: Option<String>,
  pub name: Option<String>,
  /// For `notifications/cancelled`: the id it cancels.
  pub cancels: Option<Value>,
}

/// Reads the members of a message [`Peek`] holds; `None` for what is not
/// a JSON object.
pub(crate) fn peek(raw: &RawValue) -> Option<Peek> {
  if kind(raw) != "an object" {
    return None;
  }
  let env: Envelope<'_> = serde_json::from_str(raw.get()).ok()?;
  let id = env
    .id
    .filter(|r| matches!(kind(r), "a string" | "a number"))
    .and_then(|r| serde_json::from_str(r.get()).ok());
  let method = env.method.and_then(string);
  let params = env.params.and_then(members);
  let version = params
    .as_ref()
    .and_then(|p| p.get("_meta"))
    .and_then(|m| members(m))
    .and_then(|m| member_str(&m, super::META_VERSION));
  let name = params.as_ref().and_then(|p| member_str(p, "name"));
  let cancels = match (&method, &id, &params) {
    (Some(m), None, Some(p)) if m == "notifications/cancelled" => p
      .get("requestId")
      .filter(|r| matches!(kind(r), "a string" | "a number"))
      .and_then(|r| serde_json::from_str(r.get()).ok()),
    _ => None,
  };
  Some(Peek {
    id,
    method,
    version,
    name,
    cancels,
  })
}

/// A successful response.
pub(crate) fn success(id: &Value, result: Value) -> Value {
  json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// An error response; `id` is `null` when the request's id is unknown.
pub(crate) fn failure(id: &Value, e: &RpcError) -> Value {
  json!({"jsonrpc": "2.0", "id": id, "error": e.to_json()})
}

#[cfg(test)]
mod tests {
  use super::*;

  fn raw(s: &str) -> Box<RawValue> {
    RawValue::from_string(s.to_string()).unwrap()
  }

  fn err(s: &str) -> (Value, i64) {
    let r = raw(s);
    let (id, e) = classify(&r).unwrap_err();
    (id, e.code)
  }

  #[test]
  fn messages_are_classified() {
    let r = raw(r#"{"jsonrpc": "2.0", "id": 1, "method": "ping"}"#);
    match classify(&r).unwrap() {
      Incoming::Request { id, method, params } => {
        assert_eq!((id, method.as_str()), (json!(1), "ping"));
        assert!(params.is_none());
      }
      other => panic!("{other:?}"),
    }
    let r = raw(r#"{"jsonrpc": "2.0", "method": "x", "params": {"a": [1]}}"#);
    match classify(&r).unwrap() {
      Incoming::Notification { params, .. } => {
        assert_eq!(params.unwrap()["a"].get(), "[1]");
      }
      other => panic!("{other:?}"),
    }
    let r = raw(r#"{"jsonrpc": "2.0", "id": "a", "result": {}}"#);
    assert!(matches!(classify(&r).unwrap(), Incoming::Response));
    assert_eq!(err("[1]"), (Value::Null, INVALID_REQUEST));
    assert_eq!(
      err(r#"{"jsonrpc": "2.0", "id": null, "method": "x"}"#).1,
      -32600
    );
    assert_eq!(
      err(r#"{"jsonrpc": "2.0", "id": [1], "method": "x"}"#).1,
      -32600
    );
    assert_eq!(
      err(r#"{"jsonrpc": "1.0", "id": 7, "method": "x"}"#),
      (json!(7), INVALID_REQUEST)
    );
    assert_eq!(
      err(r#"{"jsonrpc": "2.0", "id": 7, "method": 1}"#),
      (json!(7), INVALID_REQUEST)
    );
    assert_eq!(
      err(r#"{"jsonrpc": "2.0", "id": 7, "method": "x", "params": [1]}"#),
      (json!(7), INVALID_PARAMS)
    );
    assert_eq!(err(r#"{"jsonrpc": "2.0", "id": 7}"#).1, INVALID_REQUEST);
    // A repeated member is refused, not resolved silently.
    assert_eq!(
      err(r#"{"jsonrpc": "2.0", "id": 7, "method": "a", "method": "b"}"#).1,
      INVALID_REQUEST
    );
  }

  #[test]
  fn peek_reads_ids_versions_and_cancels() {
    let r = raw(
      r#"{"jsonrpc": "2.0", "id": "x", "method": "tools/call",
          "params": {"name": "search_text", "arguments": {"big": [0, 0]},
                     "_meta": {"io.modelcontextprotocol/protocolVersion":
                               "2026-07-28"}}}"#,
    );
    let p = peek(&r).unwrap();
    assert_eq!(p.id, Some(json!("x")));
    assert_eq!(p.method.as_deref(), Some("tools/call"));
    assert_eq!(p.version.as_deref(), Some("2026-07-28"));
    assert_eq!(p.name.as_deref(), Some("search_text"));
    let r = raw(
      r#"{"jsonrpc": "2.0", "method": "notifications/cancelled",
          "params": {"requestId": 4}}"#,
    );
    assert_eq!(peek(&r).unwrap().cancels, Some(json!(4)));
    assert!(peek(&raw("[]")).is_none());
  }

  #[test]
  fn responses_have_the_jsonrpc_shape() {
    let e = RpcError::params("bad").data(json!({"x": 1}));
    assert_eq!(
      failure(&json!(3), &e),
      json!({"jsonrpc": "2.0", "id": 3,
             "error": {"code": -32602, "message": "bad", "data": {"x": 1}}})
    );
    let s = success(&json!("a"), json!({}));
    assert_eq!(s["id"], "a");
  }
}
