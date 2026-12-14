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

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, Write};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use serde_json::Value;
use serde_json::value::RawValue;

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
    // A database read beside a writer shows what it wrote up to now.
    self.state.refresh();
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

  /// The MCP headers for a message (`None`: a batch).
  fn headers(&self, msg: Option<&rpc::Peek>) -> Vec<(&'static str, String)> {
    let mut h = Vec::new();
    let method = msg.and_then(|m| m.method.as_deref());
    match (msg.and_then(|m| m.version.as_deref()), method) {
      (Some(v), _) => {
        h.push(("MCP-Protocol-Version", v.to_string()));
        if let Some(m) = method {
          h.push(("Mcp-Method", m.to_string()));
        }
        if method == Some("tools/call")
          && let Some(name) = msg.and_then(|m| m.name.as_deref())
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
}

/// JSON-RPC errors for the requests of `raw` (one message or a batch),
/// for a failure of the server or of the connection to it; `None` when
/// it holds no request (only notifications).
fn local_errors(raw: &RawValue, message: String) -> Option<Value> {
  tracing::warn!("{message}");
  let e = RpcError::new(rpc::INTERNAL_ERROR, message);
  let answer = |r: &RawValue| {
    let p = rpc::peek(r)?;
    p.method.as_ref()?;
    Some(rpc::failure(p.id.as_ref()?, &e))
  };
  if rpc::kind(raw) == "an array" {
    let items: Vec<&RawValue> = serde_json::from_str(raw.get()).ok()?;
    let out: Vec<Value> = items.into_iter().filter_map(answer).collect();
    return (!out.is_empty()).then_some(Value::Array(out));
  }
  answer(raw)
}

impl Answer for Remote {
  fn answer(&self, line: &[u8]) -> Option<Value> {
    let raw: &RawValue = match serde_json::from_slice(line) {
      Ok(v) => v,
      Err(e) => {
        let e = RpcError::new(rpc::PARSE_ERROR, format!("not JSON: {e}"));
        return Some(rpc::failure(&Value::Null, &e));
      }
    };
    let msg = rpc::peek(raw);
    let headers = self.headers(msg.as_ref());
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
        return local_errors(raw, format!("{e}{hint}"));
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
      return local_errors(
        raw,
        format!("{url} answered {}: {detail}{hint}", r.status),
      );
    };
    if msg.as_ref().and_then(|m| m.method.as_deref()) == Some("initialize")
      && let Some(v) = body["result"]["protocolVersion"].as_str()
    {
      *self.negotiated.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(v.to_string());
    }
    Some(body)
  }
}

/// Bytes of messages waiting for a worker; beyond it, reading waits.
const MAX_QUEUED_BYTES: usize = 64 << 20;

/// Messages read and not yet answered.
#[derive(Default)]
struct Flight {
  /// Messages waiting for a worker, with their ids.
  queue: VecDeque<(Option<String>, Vec<u8>)>,
  queued_bytes: usize,
  /// Ids of requests queued or running, with how many of each (a client
  /// may reuse an id once it has its answer).
  open: HashMap<String, usize>,
  /// Ids cancelled while open: their answers are not sent.
  cancelled: HashSet<String>,
  /// The input has ended.
  closed: bool,
}

impl Flight {
  /// Forgets one open request with `id`; whether it was cancelled (a
  /// cancel of an id open twice holds for the first to finish).
  fn finish(&mut self, id: &str) -> bool {
    if let Some(n) = self.open.get_mut(id) {
      *n -= 1;
      if *n == 0 {
        self.open.remove(id);
      }
    }
    self.cancelled.remove(id)
  }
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

/// Answers queued messages until the input has ended and the queue is
/// empty.
fn work(
  answer: &dyn Answer,
  flight: &(Mutex<Flight>, Condvar),
  out: &Mutex<Box<dyn Write + Send>>,
) {
  let lock = || flight.0.lock().unwrap_or_else(|e| e.into_inner());
  loop {
    let (id, line) = {
      let mut f = lock();
      loop {
        if let Some(job) = f.queue.pop_front() {
          f.queued_bytes -= job.1.len();
          break job;
        }
        if f.closed {
          return;
        }
        f = flight.1.wait(f).unwrap_or_else(|e| e.into_inner());
      }
    };
    // Room in the queue again.
    flight.1.notify_all();
    // Cancelled before it started: not run at all.
    let skip = id.as_ref().is_some_and(|i| lock().cancelled.contains(i));
    let reply = if skip { None } else { answer.answer(&line) };
    let dropped = match &id {
      Some(i) => lock().finish(i),
      None => false,
    };
    if let Some(r) = reply
      && !dropped
    {
      write_line(out, &r);
    }
  }
}

/// Reads messages from `input` until it ends and answers each on
/// `output`, then returns once every answer is written. Up to
/// [`MAX_IN_FLIGHT`] messages are answered at once; reading goes on
/// meanwhile (until [`MAX_QUEUED_BYTES`] wait), so a cancel reaches a
/// request that is still queued or running.
pub(crate) fn run(
  answer: &dyn Answer,
  input: &mut dyn BufRead,
  output: Box<dyn Write + Send>,
) -> std::io::Result<()> {
  let out = Mutex::new(output);
  let flight = (Mutex::new(Flight::default()), Condvar::new());
  let lock = || flight.0.lock().unwrap_or_else(|e| e.into_inner());
  std::thread::scope(|s| -> std::io::Result<()> {
    for _ in 0..MAX_IN_FLIGHT {
      s.spawn(|| work(answer, &flight, &out));
    }
    let r = (|| -> std::io::Result<()> {
      loop {
        let mut line = Vec::new();
        let n = std::io::Read::take(&mut *input, MAX_LINE as u64 + 1)
          .read_until(b'\n', &mut line)?;
        if n == 0 {
          return Ok(());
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
        let peek = serde_json::from_slice::<&RawValue>(&line)
          .ok()
          .and_then(rpc::peek);
        if let Some(c) = peek.as_ref().and_then(|p| p.cancels.as_ref()) {
          // Only a request still open can be cancelled; a late cancel
          // must not swallow a later request that reuses the id.
          let c = c.to_string();
          let mut f = lock();
          if f.open.contains_key(&c) {
            f.cancelled.insert(c);
          }
          continue;
        }
        let id = peek.and_then(|p| p.id).map(|i| i.to_string());
        let mut f = lock();
        while f.queued_bytes > MAX_QUEUED_BYTES {
          f = flight.1.wait(f).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(i) = &id {
          *f.open.entry(i.clone()).or_default() += 1;
        }
        f.queued_bytes += line.len();
        f.queue.push_back((id, line));
        drop(f);
        flight.1.notify_all();
      }
    })();
    lock().closed = true;
    flight.1.notify_all();
    r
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

  /// Input that arrives in parts, with a pause before each.
  struct Paced(VecDeque<(u64, Vec<u8>)>);

  impl std::io::Read for Paced {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
      let Some((pause, mut part)) = self.0.pop_front() else {
        return Ok(0);
      };
      std::thread::sleep(Duration::from_millis(pause));
      let n = part.len().min(buf.len());
      buf[..n].copy_from_slice(&part[..n]);
      if n < part.len() {
        part.drain(..n);
        self.0.push_front((0, part));
      }
      Ok(n)
    }
  }

  fn request(id: u64, method: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"{method}\"}}\n")
  }

  fn cancel(id: u64) -> String {
    format!(
      "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\
       \"params\":{{\"requestId\":{id}}}}}\n"
    )
  }

  fn run_paced(parts: Vec<(u64, String)>) -> Vec<Value> {
    let parts = parts
      .into_iter()
      .map(|(p, s)| (p, s.into_bytes()))
      .collect();
    let sink = Sink::default();
    let mut r = std::io::BufReader::new(Paced(parts));
    run(&Echo, &mut r, Box::new(sink.clone())).unwrap();
    lines(&sink)
  }

  /// A cancel that arrives after its request was answered is ignored: a
  /// later request reusing the id is answered.
  #[test]
  fn a_late_cancel_does_not_drop_a_reused_id() {
    let got = run_paced(vec![
      (0, request(1, "fast")),
      (200, cancel(1)),
      (100, request(1, "fast")),
    ]);
    let ones = got.iter().filter(|v| v["id"] == 1).count();
    assert_eq!(ones, 2, "{got:?}");
  }

  /// With every worker busy, input is still read: a cancel reaches a
  /// running request before it finishes.
  #[test]
  fn cancels_are_read_while_every_worker_is_busy() {
    let mut parts: Vec<(u64, String)> = (1..=MAX_IN_FLIGHT as u64 + 1)
      .map(|i| (0, request(i, "slow")))
      .collect();
    parts.push((50, cancel(1)));
    let got = run_paced(parts);
    let mut ids: Vec<u64> =
      got.iter().filter_map(|v| v["id"].as_u64()).collect();
    ids.sort_unstable();
    let want: Vec<u64> = (2..=MAX_IN_FLIGHT as u64 + 1).collect();
    assert_eq!(ids, want, "{got:?}");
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
