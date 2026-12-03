//! JSON-RPC 2.0 messages as MCP uses them: requests (with an id that is a
//! string or a number, never null), notifications (no id) and the
//! responses the server sends. Parsing never panics and says what is
//! wrong, so a client sees why its message was refused.

use serde_json::{Map, Value, json};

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

/// One message from a client.
#[derive(Debug, PartialEq)]
pub(crate) enum Incoming {
  /// A request, to be answered.
  Request {
    id: Value,
    method: String,
    params: Option<Map<String, Value>>,
  },
  /// A notification: never answered.
  Notification {
    method: String,
    params: Option<Map<String, Value>>,
  },
  /// A response to a request of the server. This server sends none, so
  /// it is ignored.
  Response,
}

fn kind(v: &Value) -> &'static str {
  match v {
    Value::Null => "null",
    Value::Bool(_) => "a boolean",
    Value::Number(_) => "a number",
    Value::String(_) => "a string",
    Value::Array(_) => "an array",
    Value::Object(_) => "an object",
  }
}

/// Reads one message. A message that is no valid request comes back with
/// the id to answer it with (`null` if that cannot be told) and the
/// error.
pub(crate) fn classify(v: Value) -> Result<Incoming, (Value, RpcError)> {
  let Value::Object(mut m) = v else {
    return Err((
      Value::Null,
      RpcError::request(format!(
        "a message must be a JSON object, got {}",
        kind(&v)
      )),
    ));
  };
  // The id, if it can be answered with.
  let id = match m.remove("id") {
    None => None,
    Some(id @ (Value::String(_) | Value::Number(_))) => Some(id),
    Some(other) => {
      return Err((
        Value::Null,
        RpcError::request(format!(
          "\"id\" must be a string or a number, got {}",
          kind(&other)
        )),
      ));
    }
  };
  let answer_with = id.clone().unwrap_or(Value::Null);
  if m.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
    return Err((
      answer_with,
      RpcError::request("\"jsonrpc\" must be \"2.0\""),
    ));
  }
  let method = match m.remove("method") {
    Some(Value::String(s)) => s,
    Some(other) => {
      return Err((
        answer_with,
        RpcError::request(format!(
          "\"method\" must be a string, got {}",
          kind(&other)
        )),
      ));
    }
    None
      if id.is_some()
        && (m.contains_key("result") || m.contains_key("error")) =>
    {
      return Ok(Incoming::Response);
    }
    None => {
      return Err((answer_with, RpcError::request("\"method\" is missing")));
    }
  };
  let params = match m.remove("params") {
    None => None,
    Some(Value::Object(p)) => Some(p),
    Some(other) => {
      return Err((
        answer_with,
        RpcError::params(format!(
          "\"params\" must be an object, got {}",
          kind(&other)
        )),
      ));
    }
  };
  Ok(match id {
    Some(id) => Incoming::Request { id, method, params },
    None => Incoming::Notification { method, params },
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

/// The `id` of a response this module made (`null` if it has none).
pub(crate) fn response_id(v: &Value) -> &Value {
  v.get("id").unwrap_or(&Value::Null)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn err(v: Value) -> (Value, i64) {
    let (id, e) = classify(v).unwrap_err();
    (id, e.code)
  }

  #[test]
  fn messages_are_classified() {
    let r = classify(json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}));
    assert_eq!(
      r.unwrap(),
      Incoming::Request {
        id: json!(1),
        method: "ping".into(),
        params: None
      }
    );
    let n = classify(json!({"jsonrpc": "2.0", "method": "x", "params": {}}));
    assert!(matches!(n.unwrap(), Incoming::Notification { .. }));
    let r = classify(json!({"jsonrpc": "2.0", "id": "a", "result": {}}));
    assert_eq!(r.unwrap(), Incoming::Response);
    assert_eq!(err(json!([1])), (Value::Null, INVALID_REQUEST));
    assert_eq!(
      err(json!({"jsonrpc": "2.0", "id": null, "method": "x"})).1,
      -32600
    );
    assert_eq!(
      err(json!({"jsonrpc": "1.0", "id": 7, "method": "x"})),
      (json!(7), INVALID_REQUEST)
    );
    assert_eq!(
      err(json!({"jsonrpc": "2.0", "id": 7, "method": 1})),
      (json!(7), INVALID_REQUEST)
    );
    assert_eq!(
      err(json!({"jsonrpc": "2.0", "id": 7, "method": "x", "params": [1]})),
      (json!(7), INVALID_PARAMS)
    );
    assert_eq!(err(json!({"jsonrpc": "2.0", "id": 7})).1, INVALID_REQUEST);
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
    assert_eq!(response_id(&s), &json!("a"));
  }
}
