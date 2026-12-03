//! MCP over standard input and output (`muninn mcp`): one JSON-RPC
//! message per line in, one per line out. Standard output carries
//! nothing else; logs go to standard error.
//!
//! Two modes: [`Local`] serves a database opened in this process (the
//! engine in `super`, as `/mcp` runs it, with every right of the user who
//! started it), [`Remote`] forwards every message to the `/mcp` endpoint
//! of a running server (with that server's credentials, roles, limits and
//! audit log), adding the HTTP headers the protocol wants.
//!
//! Requests are handled concurrently (up to [`MAX_IN_FLIGHT`]), so a slow
//! search does not hold up the others; responses may come in any order,
//! matched by id. A `notifications/cancelled` for a request still running
//! drops its response. End of input ends the process once the requests in
//! flight are answered.

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde_json::Value;

use super::rpc::{self, RpcError};
use super::{Caller, StdioSession, Via};
use crate::auth::policy::Principal;
use crate::client::{ClientErrorKind, HttpClient, TlsClientConfig};
use crate::server::AppState;

/// Requests handled at once.
pub(crate) const MAX_IN_FLIGHT: usize = 8;

/// Longest accepted line (one message), like the server's default body
/// limit.
pub(crate) const MAX_LINE: usize = 16 << 20;

/// What answers the messages.
pub(crate) trait Answer: Send + Sync {
  /// The response line(s) to one input line (none for notifications).
  fn answer(&self, line: &[u8]) -> Option<Value>;
}

/// A database opened by this process.
pub(crate) struct Local {
  state: AppState,
  caller: Caller,
  session: StdioSession,
}

impl Local {
  /// Serves `state` with every right (the user who started the process
  /// owns the data directory); write tools unless `state`'s MCP mode or
  /// database is read-only.
  pub(crate) fn new(state: AppState) -> Self {
    Self {
      state,
      caller: Caller {
        principal: Arc::new(Principal::open()),
        read_only: false,
        peer: None,
      },
      session: StdioSession::default(),
    }
  }

  /// The state served, to close the database after [`run`].
  pub(crate) fn into_state(self) -> AppState {
    self.state
  }
}

impl Answer for Local {
  fn answer(&self, line: &[u8]) -> Option<Value> {
    let via = Via::Stdio(&self.session);
    super::handle(&self.state, &self.caller, via, line).body
  }
}

/// The `/mcp` endpoint of a running server.
pub(crate) struct Remote {
  url: String,
  authorization: Option<String>,
  read_only: bool,
  client: HttpClient,
  /// The version the last `initialize` negotiated, sent as
  /// `MCP-Protocol-Version` with later legacy messages.
  negotiated: Mutex<Option<String>>,
}

impl Remote {
  /// Forwards to the server at `url` (its base address, or the `/mcp`
  /// URL itself), with `api_key` as the bearer credential; with
  /// `read_only`, the server offers the read tools only.
  pub(crate) fn new(
    url: &str,
    api_key: Option<String>,
    tls: TlsClientConfig,
    read_only: bool,
  ) -> Result<Self, String> {
    let base = url.trim_end_matches('/');
    let url = if base.ends_with("/mcp") {
      base.to_string()
    } else {
      format!("{base}/mcp")
    };
    crate::client::url_host(&url).map_err(|e| e.to_string())?;
    crate::client::check_tls(&tls).map_err(|e| e.to_string())?;
    Ok(Self {
      url,
      authorization: api_key
        .filter(|k| !k.is_empty())
        .map(|k| format!("Bearer {k}")),
      read_only,
      client: HttpClient::new(tls)
        .timeout(Some(Duration::from_secs(600)))
        .max_response_bytes(256 << 20),
      negotiated: Mutex::new(None),
    })
  }

  fn negotiated(&self) -> Option<String> {
    self
      .negotiated
      .lock()
      .unwrap_or_else(|e| e.into_inner())
      .clone()
  }

  /// The MCP headers for `msg`.
  fn headers(&self, msg: &Value) -> Vec<(&'static str, String)> {
    let mut h = Vec::new();
    let method = msg.get("method").and_then(Value::as_str);
    let modern = msg
      .get("params")
      .and_then(|p| p.get("_meta"))
      .and_then(|m| m.get(super::META_VERSION))
      .and_then(Value::as_str);
    match (modern, method) {
      (Some(v), _) => {
        h.push(("MCP-Protocol-Version", v.to_string()));
        if let Some(m) = method {
          h.push(("Mcp-Method", m.to_string()));
        }
        if method == Some("tools/call")
          && let Some(name) = msg
            .get("params")
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
        {
          h.push(("Mcp-Name", super::encode_header_value(name)));
        }
      }
      (None, Some("initialize")) => {}
      (None, _) => {
        if let Some(v) = self.negotiated() {
          h.push(("MCP-Protocol-Version", v));
        }
      }
    }
    if let Some(a) = &self.authorization {
      h.push(("Authorization", a.clone()));
    }
    if self.read_only {
      h.push(("Muninn-Mcp-Read-Only", "true".into()));
    }
    h
  }

  /// A JSON-RPC error for the request `msg` (none for a notification),
  /// for a failure of the server or of the connection to it.
  fn local_error(&self, msg: &Value, message: String) -> Option<Value> {
    tracing::warn!("{message}");
    let id = msg.get("id").filter(|i| !i.is_null())?;
    msg.get("method")?;
    let e = RpcError::new(rpc::INTERNAL_ERROR, message);
    Some(rpc::failure(id, &e))
  }
}

impl Answer for Remote {
  fn answer(&self, line: &[u8]) -> Option<Value> {
    let msg: Value = match serde_json::from_slice(line) {
      Ok(v) => v,
      Err(e) => {
        let e = RpcError::new(rpc::PARSE_ERROR, format!("not JSON: {e}"));
        return Some(rpc::failure(&Value::Null, &e));
      }
    };
    let headers = self.headers(&msg);
    let h: Vec<(&str, &str)> =
      headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let url = &self.url;
    let r = match self.client.request(
      "POST",
      url,
      &h,
      Some(("application/json", line)),
    ) {
      Ok(r) => r,
      Err(e) => {
        let hint = match e.kind {
          ClientErrorKind::Untrusted => {
            "; pass the CA that signed it with --tls-ca (or MUNINN_TLS_CA)"
          }
          ClientErrorKind::ClientCertRequired => {
            "; pass a client certificate with --tls-client-cert and \
             --tls-client-key"
          }
          _ => "",
        };
        return self.local_error(&msg, format!("{e}{hint}"));
      }
    };
    if r.status == 202 {
      return None;
    }
    let body = r
      .json()
      .ok()
      .filter(|v| v.is_array() || v.get("jsonrpc").is_some_and(|j| j == "2.0"));
    let Some(body) = body else {
      // An error of the HTTP layer (credentials, limits, MCP off).
      let detail = r
        .json()
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(String::from))
        .unwrap_or_else(|| String::from_utf8_lossy(&r.body).into_owned());
      let hint = match r.status {
        401 => " (pass an API key with --api-key or MUNINN_API_KEY)",
        404 => " (start the server with --mcp to serve MCP)",
        _ => "",
      };
      return self.local_error(
        &msg,
        format!("{url} answered {}: {detail}{hint}", r.status),
      );
    };
    if msg.get("method").and_then(Value::as_str) == Some("initialize")
      && let Some(v) = body["result"]["protocolVersion"].as_str()
    {
      *self.negotiated.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(v.to_string());
    }
    Some(body)
  }
}

/// Requests in flight, and the ids of those cancelled.
#[derive(Default)]
struct Flight {
  running: usize,
  cancelled: HashSet<String>,
}

/// The id of a `notifications/cancelled` line, if it is one.
fn cancelled_id(line: &[u8]) -> Option<String> {
  // Cheap test first: most lines are not.
  if !line.windows(23).any(|w| w == b"notifications/cancelled") {
    return None;
  }
  let v: Value = serde_json::from_slice(line).ok()?;
  if v.get("method")? != "notifications/cancelled" || v.get("id").is_some() {
    return None;
  }
  Some(v["params"]["requestId"].to_string())
}

/// Writes `v` as one line.
fn write_line(out: &Mutex<Box<dyn Write + Send>>, v: &Value) {
  let mut o = out.lock().unwrap_or_else(|e| e.into_inner());
  let mut line = v.to_string();
  line.push('\n');
  if let Err(e) = o.write_all(line.as_bytes()).and_then(|()| o.flush()) {
    tracing::debug!("writing a response: {e}");
  }
}

/// Reads messages from `input` until it ends and answers each on
/// `output`, then returns once every answer is written.
pub(crate) fn run(
  answer: &dyn Answer,
  input: &mut dyn BufRead,
  output: Box<dyn Write + Send>,
) -> std::io::Result<()> {
  let out = Mutex::new(output);
  let flight = (Mutex::new(Flight::default()), Condvar::new());
  std::thread::scope(|s| -> std::io::Result<()> {
    loop {
      let mut line = Vec::new();
      let n = std::io::Read::take(&mut *input, MAX_LINE as u64 + 1)
        .read_until(b'\n', &mut line)?;
      if n == 0 {
        break;
      }
      if line.len() > MAX_LINE && !line.ends_with(b"\n") {
        // Too long: skip to its end, refuse it.
        let mut rest = Vec::new();
        while !rest.ends_with(b"\n") {
          rest.clear();
          let mut part = std::io::Read::take(&mut *input, 1 << 20);
          if part.read_until(b'\n', &mut rest)? == 0 {
            break;
          }
        }
        let e = RpcError::request(format!(
          "message longer than {MAX_LINE} bytes refused"
        ));
        write_line(&out, &rpc::failure(&Value::Null, &e));
        continue;
      }
      if line.iter().all(u8::is_ascii_whitespace) {
        continue;
      }
      if let Some(id) = cancelled_id(&line) {
        let mut f = flight.0.lock().unwrap_or_else(|e| e.into_inner());
        if f.running > 0 {
          f.cancelled.insert(id);
        }
        continue;
      }
      {
        let mut f = flight.0.lock().unwrap_or_else(|e| e.into_inner());
        while f.running >= MAX_IN_FLIGHT {
          f = flight.1.wait(f).unwrap_or_else(|e| e.into_inner());
        }
        f.running += 1;
      }
      let (out, flight) = (&out, &flight);
      s.spawn(move || {
        let reply = answer.answer(&line);
        let mut f = flight.0.lock().unwrap_or_else(|e| e.into_inner());
        f.running -= 1;
        let dropped = reply.as_ref().is_some_and(|r| {
          f.cancelled.remove(&rpc::response_id(r).to_string())
        });
        if f.running == 0 {
          f.cancelled.clear();
        }
        drop(f);
        flight.1.notify_all();
        match reply {
          Some(r) if !dropped => write_line(out, &r),
          _ => {}
        }
      });
    }
    Ok(())
  })
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  struct Echo;

  impl Answer for Echo {
    fn answer(&self, line: &[u8]) -> Option<Value> {
      let v: Value = serde_json::from_slice(line).ok()?;
      if v["method"] == "slow" {
        std::thread::sleep(Duration::from_millis(300));
      }
      v.get("id").map(|id| rpc::success(id, json!({})))
    }
  }

  #[derive(Clone, Default)]
  struct Sink(Arc<Mutex<Vec<u8>>>);

  impl Write for Sink {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
      self.0.lock().unwrap().extend_from_slice(b);
      Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
      Ok(())
    }
  }

  fn lines(sink: &Sink) -> Vec<Value> {
    let b = sink.0.lock().unwrap().clone();
    String::from_utf8(b)
      .unwrap()
      .lines()
      .map(|l| serde_json::from_str(l).unwrap())
      .collect()
  }

  #[test]
  fn answers_every_request_and_drops_cancelled_ones() {
    let input = concat!(
      "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"slow\"}\n",
      "\n",
      "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"fast\"}\n",
      "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",",
      "\"params\":{\"requestId\":1}}\n",
      "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
    );
    let sink = Sink::default();
    let mut r = std::io::BufReader::new(input.as_bytes());
    run(&Echo, &mut r, Box::new(sink.clone())).unwrap();
    let got = lines(&sink);
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0]["id"], 2);
  }

  #[test]
  fn overlong_lines_are_refused_and_skipped() {
    let mut input = vec![b'x'; MAX_LINE + 10];
    input.extend_from_slice(
      b"\n{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"a\"}\n",
    );
    let sink = Sink::default();
    let mut r = std::io::BufReader::new(&input[..]);
    run(&Echo, &mut r, Box::new(sink.clone())).unwrap();
    let got = lines(&sink);
    assert_eq!(got.len(), 2, "{got:?}");
    assert_eq!(got[0]["error"]["code"], rpc::INVALID_REQUEST);
    assert_eq!(got[1]["id"], 3);
  }
}
