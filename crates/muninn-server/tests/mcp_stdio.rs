//! MCP through the `muninn` binary: `muninn mcp --data` over a data
//! directory (read-write and read-only), `muninn mcp --url` forwarding to
//! a `muninn serve --mcp` over HTTPS, `/mcp` over HTTPS directly, and the
//! audit lines of tool calls.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use common::TestDir;
use common::certs::Ca;
use muninn::{Database, Options};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName};
use serde_json::{Value, json};

const MODERN: &str = "2026-07-28";

/// See `opts` in tests/tls.rs: a child another test starts at the same
/// moment may briefly hold the directory lock.
fn opts() -> Options {
  Options::default()
    .auto_compact(false)
    .lock_timeout(Duration::from_secs(10))
}

/// A data directory with collection `docs` (text field `title`,
/// 2-dimensional vectors, filterable `lang`) holding three documents.
fn make_data(dir: &Path) {
  let db = Database::open(dir, opts()).unwrap();
  let mut schema = muninn::Schema::vector(muninn::VectorField::flat(
    2,
    muninn::Metric::Cosine,
  ))
  .text_fields(["title"]);
  schema.filterable = vec![muninn::FieldSpec::keyword("lang")];
  let c = db.create_collection("docs", schema).unwrap();
  let docs: Vec<muninn::Document> = [
    (1u64, [1.0, 0.0], "red fox", "en"),
    (2, [0.9, 0.1], "roter fuchs", "de"),
    (3, [0.0, 1.0], "blue whale", "en"),
  ]
  .iter()
  .map(|(id, v, t, lang)| {
    muninn::Document::new(*id)
      .vector(v.to_vec())
      .text("title", *t)
      .payload(json!({"lang": lang}))
  })
  .collect();
  c.upsert(&docs).unwrap();
  db.create_collection("private", muninn::Schema::text(["t"]))
    .unwrap();
}

fn initialize(id: u64, version: &str) -> Value {
  json!({"jsonrpc": "2.0", "id": id, "method": "initialize",
         "params": {"protocolVersion": version, "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"}}})
}

fn legacy(id: u64, method: &str, params: Value) -> Value {
  json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

fn modern(id: u64, method: &str, mut params: Value) -> Value {
  params["_meta"] = json!({
    "io.modelcontextprotocol/protocolVersion": MODERN,
    "io.modelcontextprotocol/clientCapabilities": {},
  });
  json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

fn tool(id: u64, name: &str, args: Value) -> Value {
  modern(id, "tools/call", json!({"name": name, "arguments": args}))
}

const INITIALIZED: &str =
  r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;

/// `muninn mcp ARGS`, with stdin, stdout and stderr piped.
fn spawn_mcp(args: &[&str], env: &[(&str, &str)]) -> Child {
  let mut cmd = Command::new(env!("CARGO_BIN_EXE_muninn"));
  cmd
    .arg("mcp")
    .args(args)
    .env_remove("MUNINN_API_KEY")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
  for (k, v) in env {
    cmd.env(k, v);
  }
  cmd.spawn().unwrap()
}

/// What a `muninn mcp` process answered, by id.
struct Answers {
  by_id: Vec<Value>,
  stderr: String,
  ok: bool,
}

impl Answers {
  fn get(&self, id: u64) -> &Value {
    self
      .by_id
      .iter()
      .find(|v| v["id"] == id)
      .unwrap_or_else(|| {
        panic!("no answer {id}: {:?}\n{}", self.by_id, self.stderr)
      })
  }

  fn tool_names(&self, id: u64) -> Vec<String> {
    self.get(id)["result"]["tools"]
      .as_array()
      .unwrap_or_else(|| panic!("{}", self.get(id)))
      .iter()
      .map(|t| t["name"].as_str().unwrap().to_string())
      .collect()
  }

  /// A tool result's JSON (it must not be an error).
  fn tool_ok(&self, id: u64) -> Value {
    let r = &self.get(id)["result"];
    assert_eq!(r["isError"], false, "{r}");
    serde_json::from_str(r["content"][0]["text"].as_str().unwrap()).unwrap()
  }
}

/// Writes `lines` to `child`, closes its input, and collects the answers.
/// Every line of standard output must be a JSON-RPC message.
fn finish(mut child: Child, lines: &[String]) -> Answers {
  {
    let mut stdin = child.stdin.take().unwrap();
    for l in lines {
      writeln!(stdin, "{l}").unwrap();
    }
  }
  let out: Output = child.wait_with_output().unwrap();
  let stdout = String::from_utf8(out.stdout).unwrap();
  let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
  let by_id = stdout
    .lines()
    .map(|l| {
      let v: Value = serde_json::from_str(l)
        .unwrap_or_else(|e| panic!("stdout line is not JSON ({e}): {l}"));
      let msgs = match &v {
        Value::Array(a) => a.clone(),
        v => vec![v.clone()],
      };
      assert!(msgs.iter().all(|m| m["jsonrpc"] == "2.0"), "{l}");
      v
    })
    .collect();
  Answers {
    by_id,
    stderr,
    ok: out.status.success(),
  }
}

fn lines(values: &[Value]) -> Vec<String> {
  values.iter().map(Value::to_string).collect()
}

#[test]
fn stdio_serves_a_data_directory() {
  let dir = TestDir::new("mcp-stdio");
  let data = dir.path().join("data");
  make_data(&data);
  let d = data.to_str().unwrap();
  let mut input = lines(&[
    initialize(1, "2025-11-25"),
    legacy(2, "tools/list", json!({})),
    tool(
      3,
      "search_text",
      json!({"collection": "docs", "query": "fox"}),
    ),
    tool(
      4,
      "upsert_documents",
      json!({"collection": "docs", "documents": [
        {"id": 7, "vector": [0.5, 0.5], "text": {"title": "grey fox"},
         "payload": {"lang": "en"}}]}),
    ),
    modern(5, "server/discover", json!({})),
    tool(
      6,
      "search_text",
      json!({"collection": "nope", "query": "x"}),
    ),
    legacy(7, "ping", json!({})),
  ]);
  input.insert(1, INITIALIZED.to_string());
  input.push("this is not json".into());
  input.push(String::new());
  let a = finish(spawn_mcp(&["--data", d], &[]), &input);
  assert!(a.ok, "{}", a.stderr);
  assert_eq!(a.by_id.len(), 8, "{:?}", a.by_id);
  assert_eq!(a.get(1)["result"]["protocolVersion"], "2025-11-25");
  assert_eq!(a.tool_names(2).len(), 8);
  let hits = &a.tool_ok(3)["hits"];
  assert_eq!(hits[0]["id"], 1, "{hits}");
  assert_eq!(a.tool_ok(4)["upserted"], 1);
  assert_eq!(a.get(5)["result"]["supportedVersions"][0], MODERN);
  assert_eq!(a.get(6)["result"]["isError"], true);
  assert_eq!(a.get(7)["result"], json!({}));
  let parse_error = a.by_id.iter().find(|v| v["id"].is_null()).unwrap();
  assert_eq!(parse_error["error"]["code"], -32700);
  // The write is in the database (flushed and closed at end of input).
  let db = Database::open(&data, opts()).unwrap();
  let doc = db.collection("docs").unwrap().get(&7u64.into()).unwrap();
  assert_eq!(doc.unwrap().text["title"], "grey fox");
}

#[test]
fn stdio_read_only_offers_read_tools_beside_other_readers() {
  let dir = TestDir::new("mcp-stdio-ro");
  let data = dir.path().join("data");
  make_data(&data);
  let d = data.to_str().unwrap();
  // Two read-only processes share the database and, with
  // --block-writers, keep writers out.
  let ro = [
    "--data",
    d,
    "--read-only",
    "--block-writers",
    "--lock-timeout",
    "10",
  ];
  let a = spawn_mcp(&ro, &[]);
  let b = spawn_mcp(&ro, &[]);
  let input = lines(&[
    initialize(1, "2025-06-18"),
    legacy(2, "tools/list", json!({})),
    tool(
      3,
      "upsert_documents",
      json!({"collection": "docs",
                                       "documents": [{"id": 9}]}),
    ),
    tool(
      4,
      "get_documents",
      json!({"collection": "docs", "ids": [3]}),
    ),
  ]);
  // Wait until the readers hold the database: a writer is then refused.
  // (A probe that gets in drops it at once; the readers wait for it.)
  let deadline = Instant::now() + Duration::from_secs(20);
  loop {
    match Database::open(&data, Options::default()) {
      Ok(db) => drop(db),
      Err(e) => {
        assert!(e.to_string().contains("read-only"), "{e}");
        break;
      }
    }
    assert!(Instant::now() < deadline, "the readers did not open");
    std::thread::sleep(Duration::from_millis(20));
  }
  // So is a writing `muninn mcp`, with a hint at --url.
  let w = finish(spawn_mcp(&["--data", d], &[]), &[]);
  assert!(!w.ok);
  assert!(w.stderr.contains("--url"), "{}", w.stderr);
  for child in [a, b] {
    let a = finish(child, &input);
    assert!(a.ok, "{}", a.stderr);
    assert_eq!(
      a.tool_names(2),
      [
        "list_collections",
        "search_text",
        "search_vector",
        "find_similar",
        "get_documents",
        "scan_documents"
      ]
    );
    let e = &a.get(3)["error"];
    assert_eq!(e["code"], -32602, "{e}");
    assert!(e["message"].as_str().unwrap().contains("read tools"), "{e}");
    assert_eq!(a.tool_ok(4)["documents"][0]["text"]["title"], "blue whale");
  }
  let db = Database::open(&data, opts()).unwrap();
  assert!(
    db.collection("docs")
      .unwrap()
      .get(&9u64.into())
      .unwrap()
      .is_none()
  );
}

/// `muninn mcp --data --read-only` keeps no writer out: a writer opens
/// the database while it runs, and every request sees what the writer
/// wrote up to then (also after a flush, a compaction and a collection
/// dropped).
#[test]
fn stdio_read_only_follows_a_writer() {
  let dir = TestDir::new("mcp-stdio-follow");
  let data = dir.path().join("data");
  make_data(&data);
  let d = data.to_str().unwrap();
  let mut child = spawn_mcp(&["--data", d, "--read-only"], &[]);
  let mut stdin = child.stdin.take().unwrap();
  let mut stdout = BufReader::new(child.stdout.take().unwrap());
  let mut ask = |v: Value| -> Value {
    writeln!(stdin, "{v}").unwrap();
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap_or_else(|e| panic!("{e}: {line}"))
  };
  let text = |r: &Value| -> Value {
    assert_eq!(r["result"]["isError"], false, "{r}");
    serde_json::from_str(r["result"]["content"][0]["text"].as_str().unwrap())
      .unwrap()
  };
  assert!(ask(initialize(1, "2025-06-18"))["result"].is_object());
  let get9 = |id| {
    tool(
      id,
      "get_documents",
      json!({"collection": "docs", "ids": [9]}),
    )
  };
  let before = text(&ask(get9(2)));
  assert!(!before.to_string().contains("green frog"), "{before}");
  // The writer gets in while the reader runs.
  let w = Database::open(&data, opts()).unwrap();
  let c = w.collection("docs").unwrap();
  c.upsert(&[muninn::Document::new(9u64)
    .vector(vec![0.5, 0.5])
    .text("title", "green frog")
    .payload(json!({"lang": "en"}))])
    .unwrap();
  let after = text(&ask(get9(3)));
  assert_eq!(
    after["documents"][0]["text"]["title"], "green frog",
    "{after}"
  );
  c.compact().unwrap();
  c.delete(&[1u64.into()]).unwrap();
  let r = text(&ask(tool(
    4,
    "get_documents",
    json!({"collection": "docs", "ids": [1, 9]}),
  )));
  assert_eq!(r["documents"].as_array().unwrap().len(), 1, "{r}");
  w.drop_collection("private").unwrap();
  let r = text(&ask(tool(5, "list_collections", json!({}))));
  assert!(!r.to_string().contains("private"), "{r}");
  assert!(r.to_string().contains("docs"), "{r}");
  drop(stdin);
  assert!(child.wait().unwrap().success());
}

/// A `muninn serve` child on a free port of 127.0.0.1.
struct Server {
  child: Child,
  addr: SocketAddr,
  lines: Receiver<String>,
  log: Vec<String>,
}

impl Server {
  /// Starts the server with `extra` and waits until the plain-HTTP
  /// health check answers `ready` (200; 400 for HTTPS).
  fn start(data: &Path, extra: &[&str], ready: u16) -> Server {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
      .unwrap()
      .local_addr()
      .unwrap()
      .port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_muninn"))
      .args(["serve", "--data", data.to_str().unwrap()])
      .args(["--durability", "none", "--lock-timeout", "10"])
      .args(["--addr", &format!("127.0.0.1:{port}")])
      .args(extra)
      .env_remove("MUNINN_API_KEY")
      .env_remove("MUNINN_AUTH_CONFIG")
      .env_remove("MUNINN_MCP")
      .stderr(Stdio::piped())
      .spawn()
      .unwrap();
    let (tx, rx) = channel();
    let err = child.stderr.take().unwrap();
    std::thread::spawn(move || {
      for l in BufReader::new(err).lines() {
        let Ok(l) = l else { break };
        if tx.send(l).is_err() {
          break;
        }
      }
    });
    let mut s = Server {
      child,
      addr: SocketAddr::from(([127, 0, 0, 1], port)),
      lines: rx,
      log: Vec::new(),
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
      if TcpStream::connect(s.addr).is_ok()
        && http(s.addr, "GET", "/v1/health", &[], "").0 == ready
      {
        return s;
      }
      if let Ok(Some(st)) = s.child.try_wait() {
        while let Ok(l) = s.lines.recv_timeout(Duration::from_millis(300)) {
          s.log.push(l);
        }
        panic!("server exited ({st}):\n{}", s.log.join("\n"));
      }
      assert!(Instant::now() < deadline, "the server did not start");
      std::thread::sleep(Duration::from_millis(50));
    }
  }

  /// Waits for a log line containing every one of `parts`.
  fn wait_for(&mut self, parts: &[&str]) -> String {
    let matches = |l: &str| parts.iter().all(|p| l.contains(p));
    if let Some(l) = self.log.iter().find(|l| matches(l)) {
      return l.clone();
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
      match self.lines.recv_timeout(left) {
        Ok(l) => {
          self.log.push(l.clone());
          if matches(&l) {
            return l;
          }
        }
        Err(_) => break,
      }
    }
    panic!("no log line with {parts:?}:\n{}", self.log.join("\n"));
  }
}

impl Drop for Server {
  fn drop(&mut self) {
    let _ = self.child.kill();
    let _ = self.child.wait();
  }
}

/// One plain HTTP request: status and JSON body.
fn http(
  addr: SocketAddr,
  method: &str,
  path: &str,
  headers: &[(&str, &str)],
  body: &str,
) -> (u16, Value) {
  let mut s = TcpStream::connect(addr).unwrap();
  let mut head = format!(
    "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
     Content-Type: application/json\r\nContent-Length: {}\r\n",
    body.len()
  );
  for (k, v) in headers {
    head += &format!("{k}: {v}\r\n");
  }
  head += "\r\n";
  s.write_all(head.as_bytes()).unwrap();
  s.write_all(body.as_bytes()).unwrap();
  let mut resp = Vec::new();
  let _ = s.read_to_end(&mut resp);
  parse_response(&resp)
}

fn parse_response(resp: &[u8]) -> (u16, Value) {
  let text = String::from_utf8_lossy(resp);
  let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
  let status = head.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap();
  (status, serde_json::from_str(body).unwrap_or(Value::Null))
}

/// One HTTPS request to 127.0.0.1 trusting `ca_pem`.
fn https(
  addr: SocketAddr,
  ca_pem: &str,
  headers: &[(&str, &str)],
  body: &str,
) -> (u16, Value) {
  let provider = Arc::new(rustls::crypto::ring::default_provider());
  let mut roots = rustls::RootCertStore::empty();
  for c in CertificateDer::pem_slice_iter(ca_pem.as_bytes()) {
    roots.add(c.unwrap()).unwrap();
  }
  let config = rustls::ClientConfig::builder_with_provider(provider)
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
  let name = ServerName::try_from("127.0.0.1").unwrap();
  let conn = rustls::ClientConnection::new(Arc::new(config), name).unwrap();
  let tcp = TcpStream::connect(addr).unwrap();
  tcp.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
  let mut s = rustls::StreamOwned::new(conn, tcp);
  let mut head = format!(
    "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
     Content-Type: application/json\r\nContent-Length: {}\r\n",
    body.len()
  );
  for (k, v) in headers {
    head += &format!("{k}: {v}\r\n");
  }
  head += "\r\n";
  s.write_all(head.as_bytes()).unwrap();
  s.write_all(body.as_bytes()).unwrap();
  s.flush().unwrap();
  let mut resp = Vec::new();
  let _ = s.read_to_end(&mut resp);
  parse_response(&resp)
}

const KEY: &str = "mcp-test-key-0123456789";

#[test]
fn stdio_forwards_to_a_server_over_https() {
  let dir = TestDir::new("mcp-stdio-url");
  let data = dir.path().join("data");
  make_data(&data);
  let ca = Ca::new("muninn mcp test CA");
  let ca_file = ca.write(dir.path(), "ca.pem");
  let (cert, key) = ca.server(1).write(dir.path(), "server");
  let s = Server::start(
    &data,
    &[
      "--mcp",
      "--api-key",
      KEY,
      "--tls-cert",
      cert.to_str().unwrap(),
      "--tls-key",
      key.to_str().unwrap(),
    ],
    400,
  );
  // /mcp over HTTPS, directly.
  let auth = format!("Bearer {KEY}");
  let (status, v) = https(
    s.addr,
    &ca.pem,
    &[("Authorization", &auth)],
    &initialize(1, "2025-06-18").to_string(),
  );
  assert_eq!(status, 200, "{v}");
  assert_eq!(v["result"]["protocolVersion"], "2025-06-18");
  let (status, v) = https(
    s.addr,
    &ca.pem,
    &[
      ("Authorization", &auth),
      ("MCP-Protocol-Version", MODERN),
      ("Mcp-Method", "tools/call"),
      ("Mcp-Name", "search_text"),
    ],
    &tool(
      2,
      "search_text",
      json!({"collection": "docs", "query": "whale"}),
    )
    .to_string(),
  );
  assert_eq!(status, 200, "{v}");
  assert!(
    v["result"]["content"][0]["text"]
      .as_str()
      .unwrap()
      .contains("\"id\":3")
  );
  let (status, _) =
    https(s.addr, &ca.pem, &[], &initialize(1, MODERN).to_string());
  assert_eq!(status, 401);

  // muninn mcp --url, with the CA and the key from the environment.
  let url = format!("https://127.0.0.1:{}", s.addr.port());
  let ca_arg = ca_file.to_str().unwrap();
  let input = {
    let mut l = lines(&[
      initialize(1, "2025-06-18"),
      legacy(2, "tools/list", json!({})),
      tool(
        3,
        "search_vector",
        json!({"collection": "docs",
                                      "vector": [0.0, 1.0], "k": 1}),
      ),
      tool(
        4,
        "upsert_documents",
        json!({"collection": "docs",
               "documents": [{"id": 8, "vector": [1.0, 1.0]}]}),
      ),
      legacy(6, "ping", json!({})),
    ]);
    l.insert(1, INITIALIZED.into());
    l
  };
  let a = finish(
    spawn_mcp(
      &["--url", &url, "--tls-ca", ca_arg],
      &[("MUNINN_API_KEY", KEY)],
    ),
    &input,
  );
  assert!(a.ok, "{}", a.stderr);
  assert_eq!(a.by_id.len(), 5, "{:?}", a.by_id);
  assert_eq!(a.get(1)["result"]["protocolVersion"], "2025-06-18");
  assert_eq!(a.tool_names(2).len(), 8);
  assert_eq!(a.tool_ok(3)["hits"][0]["id"], 3);
  assert_eq!(a.tool_ok(4)["upserted"], 1);
  assert_eq!(a.get(6)["result"], json!({}));

  // --read-only: the server offers the read tools only.
  let a = finish(
    spawn_mcp(
      &["--url", &url, "--tls-ca", ca_arg, "--read-only"],
      &[("MUNINN_API_KEY", KEY)],
    ),
    &lines(&[
      modern(1, "tools/list", json!({})),
      tool(
        2,
        "delete_documents",
        json!({"collection": "docs", "ids": [8]}),
      ),
      // Requests run concurrently: this one sees the write of the run
      // before.
      tool(
        3,
        "get_documents",
        json!({"collection": "docs", "ids": [8]}),
      ),
    ]),
  );
  assert_eq!(a.tool_names(1).len(), 6, "{:?}", a.by_id);
  assert_eq!(a.tool_ok(3)["documents"][0]["id"], 8);
  assert_eq!(a.get(2)["error"]["code"], -32602);

  // A wrong key, an untrusted certificate: errors that say what to do.
  let a = finish(
    spawn_mcp(
      &["--url", &url, "--tls-ca", ca_arg, "--api-key", "wrong"],
      &[],
    ),
    &lines(&[legacy(1, "tools/list", json!({}))]),
  );
  let m = a.get(1)["error"]["message"].as_str().unwrap().to_string();
  assert!(m.contains("401") && m.contains("--api-key"), "{m}");
  let a = finish(
    spawn_mcp(&["--url", &url], &[("MUNINN_API_KEY", KEY)]),
    &lines(&[legacy(1, "tools/list", json!({}))]),
  );
  let m = a.get(1)["error"]["message"].as_str().unwrap().to_string();
  assert!(m.contains("--tls-ca"), "{m}");
  drop(s);
  // The write went through the server.
  let db = Database::open(&data, opts()).unwrap();
  assert!(
    db.collection("docs")
      .unwrap()
      .get(&8u64.into())
      .unwrap()
      .is_some()
  );
}

#[test]
fn stdio_names_a_server_without_mcp() {
  let dir = TestDir::new("mcp-stdio-off");
  let data = dir.path().join("data");
  make_data(&data);
  let s = Server::start(&data, &[], 200);
  let url = format!("http://127.0.0.1:{}/", s.addr.port());
  let a = finish(
    spawn_mcp(&["--url", &url], &[]),
    &lines(&[legacy(1, "tools/list", json!({}))]),
  );
  let m = a.get(1)["error"]["message"].as_str().unwrap().to_string();
  assert!(m.contains("404") && m.contains("--mcp"), "{m}");
}

fn sha256_hex(s: &str) -> String {
  let d = ring::digest::digest(&ring::digest::SHA256, s.as_bytes());
  d.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn tool_calls_are_audited() {
  let dir = TestDir::new("mcp-audit");
  let data = dir.path().join("data");
  make_data(&data);
  let access = dir.path().join("access.toml");
  std::fs::write(
    &access,
    format!(
      "[[key]]\nname = \"agent\"\nrole = \"write\"\ncollections = \
       [\"docs\"]\nsha256 = \"{}\"\n\n[[key]]\nname = \"viewer\"\n\
       role = \"read\"\nsha256 = \"{}\"\n",
      sha256_hex(KEY),
      sha256_hex(VIEWER)
    ),
  )
  .unwrap();
  let mut s = Server::start(
    &data,
    &[
      "--mcp",
      "--auth-config",
      access.to_str().unwrap(),
      "--log-level",
      "warn",
    ],
    200,
  );
  let addr = s.addr;
  let call_as = move |key: &str, name: &str, args: Value| {
    let auth = format!("Bearer {key}");
    let body = tool(1, name, args).to_string();
    let h = [
      ("Authorization", auth.as_str()),
      ("MCP-Protocol-Version", MODERN),
      ("Mcp-Method", "tools/call"),
      ("Mcp-Name", name),
    ];
    http(addr, "POST", "/mcp", &h, &body)
  };
  let call = |name: &str, args: Value| call_as(KEY, name, args);
  let (status, v) = call(
    "upsert_documents",
    json!({"collection": "docs", "documents": [{"id": 5, "vector": [1, 0]}]}),
  );
  assert_eq!(status, 200, "{v}");
  assert_eq!(v["result"]["isError"], false, "{v}");
  let (_, v) = call(
    "delete_documents",
    json!({"collection": "private", "ids": [1]}),
  );
  assert_eq!(v["result"]["isError"], true, "{v}");
  let line = s.wait_for(&["tool=\"upsert_documents\""]);
  for part in [
    "principal=\"agent\"",
    "collection=\"docs\"",
    "status=200",
    "method=MCP",
    "kind=\"key\"",
  ] {
    assert!(line.contains(part), "{part}: {line}");
  }
  let line = s.wait_for(&["tool=\"delete_documents\""]);
  assert!(line.contains("collection=\"private\""), "{line}");
  assert!(line.contains("status=403"), "{line}");
  // Calls refused before they run are audited too: a write tool for a
  // reader (403), and a tool that does not exist (404).
  let (_, v) = call_as(
    VIEWER,
    "delete_documents",
    json!({"collection": "docs", "ids": [5]}),
  );
  assert_eq!(v["error"]["code"], -32602, "{v}");
  let line = s.wait_for(&["principal=\"viewer\"", "tool=\"delete_documents\""]);
  assert!(line.contains("status=403"), "{line}");
  assert!(line.contains("collection=\"docs\""), "{line}");
  let (_, v) = call_as(VIEWER, "drop_everything", json!({}));
  assert_eq!(v["error"]["code"], -32602, "{v}");
  let line = s.wait_for(&["tool=\"drop_everything\""]);
  assert!(line.contains("status=404"), "{line}");
  // The HTTP request itself is audited too; the keys never are.
  s.wait_for(&["route=\"/mcp\"", "status=200"]);
  assert!(
    s.log
      .iter()
      .all(|l| !l.contains(KEY) && !l.contains(VIEWER))
  );
}

const VIEWER: &str = "mcp-viewer-key-0123456789";

#[test]
fn stdio_refuses_a_missing_data_directory() {
  let dir = TestDir::new("mcp-stdio-missing");
  // Relative, as a client started in another directory would pass it.
  let a = finish(
    Command::new(env!("CARGO_BIN_EXE_muninn"))
      .current_dir(dir.path())
      .args(["mcp", "--data", "no-such-data"])
      .stdin(Stdio::piped())
      .stdout(Stdio::piped())
      .stderr(Stdio::piped())
      .spawn()
      .unwrap(),
    &[],
  );
  assert!(!a.ok);
  let abs = dir.path().join("no-such-data");
  assert!(a.stderr.contains(abs.to_str().unwrap()), "{}", a.stderr);
  assert!(a.stderr.contains("does not exist"), "{}", a.stderr);
  assert!(!abs.exists(), "the directory was created");
}

#[test]
fn stdio_url_answers_every_request_when_the_server_is_down() {
  // A port nothing listens on.
  let port = std::net::TcpListener::bind("127.0.0.1:0")
    .unwrap()
    .local_addr()
    .unwrap()
    .port();
  let url = format!("http://127.0.0.1:{port}");
  let batch = json!([
    legacy(1, "ping", json!({})),
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    legacy(2, "tools/list", json!({})),
  ]);
  let a = finish(
    spawn_mcp(&["--url", &url], &[]),
    &[legacy(3, "ping", json!({})).to_string(), batch.to_string()],
  );
  assert!(a.ok, "{}", a.stderr);
  let mut answered: Vec<Value> = Vec::new();
  for v in &a.by_id {
    match v {
      Value::Array(items) => answered.extend(items.iter().cloned()),
      v => answered.push(v.clone()),
    }
  }
  let mut ids: Vec<u64> =
    answered.iter().filter_map(|v| v["id"].as_u64()).collect();
  ids.sort_unstable();
  assert_eq!(ids, [1, 2, 3], "{answered:?}");
  assert!(answered.iter().all(|v| v["error"]["code"] == -32603));
}
