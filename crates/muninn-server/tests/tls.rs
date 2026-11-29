//! HTTPS against a real server on 127.0.0.1: requests and the usual
//! guards over TLS, plain HTTP on the HTTPS port, client certificates,
//! certificate reloads, handshake timeouts, lingering close, and the
//! `muninn backup` command over https.

mod common;

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::TestDir;
use common::certs::{Ca, Leaf};
use muninn::{Database, Options};
use muninn_server::{AppState, ServerConfig, TlsConfig};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use serde_json::Value;

/// Options for every database a test opens. A child process that another
/// test starts at the same moment inherits a copy of the directory lock
/// of a database open here until it has exec'd its program, which may be
/// just after the database was closed; reopening the directory then would
/// find it "already locked". Waiting a few seconds for the lock rides that
/// out (as in ops.rs).
fn opts() -> Options {
  Options::default()
    .auto_compact(false)
    .lock_timeout(Duration::from_secs(10))
}

struct Server {
  addr: SocketAddr,
  db: Option<Arc<Database>>,
  rt: Option<tokio::runtime::Runtime>,
  stop: Option<tokio::sync::oneshot::Sender<()>>,
  task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl Server {
  fn start(dir: &Path, cfg: ServerConfig) -> Server {
    let db = Arc::new(Database::open(dir, opts()).unwrap());
    let rt = tokio::runtime::Builder::new_multi_thread()
      .worker_threads(2)
      .enable_all()
      .build()
      .unwrap();
    let listener = rt
      .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
      .unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let state = AppState::new(db.clone(), cfg);
    let task = rt.spawn(muninn_server::serve(
      listener,
      state,
      async {
        let _ = stop_rx.await;
      },
      std::future::pending(),
    ));
    Server {
      addr,
      db: Some(db),
      rt: Some(rt),
      stop: Some(stop),
      task: Some(task),
    }
  }
}

impl Drop for Server {
  fn drop(&mut self) {
    if let Some(s) = self.stop.take() {
      let _ = s.send(());
    }
    if let (Some(rt), Some(task)) = (&self.rt, self.task.take())
      && !std::thread::panicking()
    {
      rt.block_on(async {
        tokio::time::timeout(Duration::from_secs(20), task)
          .await
          .expect("serve did not return within 20 s")
          .unwrap()
          .unwrap();
      });
    }
    if let Some(rt) = self.rt.take() {
      rt.shutdown_timeout(Duration::from_secs(1));
    }
    drop(self.db.take());
  }
}

/// Test files: a server CA with a server certificate, in `dir`.
struct Pki {
  ca: Ca,
  ca_file: PathBuf,
  leaf: Leaf,
  cert: PathBuf,
  key: PathBuf,
}

fn pki(dir: &Path) -> Pki {
  let ca = Ca::new("muninn test CA");
  let ca_file = ca.write(dir, "ca.pem");
  let leaf = ca.server(1);
  let (cert, key) = leaf.write(dir, "server");
  Pki {
    ca,
    ca_file,
    leaf,
    cert,
    key,
  }
}

/// A TLS client trusting `ca`, presenting `client` if given.
fn client_config(ca: &str, client: Option<&Leaf>) -> Arc<rustls::ClientConfig> {
  let provider = Arc::new(rustls::crypto::ring::default_provider());
  let mut roots = rustls::RootCertStore::empty();
  for c in CertificateDer::pem_slice_iter(ca.as_bytes()) {
    roots.add(c.unwrap()).unwrap();
  }
  let b = rustls::ClientConfig::builder_with_provider(provider)
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots);
  Arc::new(match client {
    Some(l) => b
      .with_client_auth_cert(
        vec![CertificateDer::from(l.der.clone())],
        PrivateKeyDer::from_pem_slice(l.key_pem.as_bytes()).unwrap(),
      )
      .unwrap(),
    None => b.with_no_client_auth(),
  })
}

/// An HTTPS response: status, JSON body, the server's certificate (DER),
/// and whether the server ended the connection with close_notify.
#[derive(Debug)]
struct Reply {
  status: u16,
  body: Value,
  peer: Vec<u8>,
  clean_close: bool,
}

/// One HTTPS request over a new connection; `headers` replace the
/// defaults (Host 127.0.0.1). Errors (handshake, verification, reset)
/// come back as text.
fn https(
  addr: SocketAddr,
  config: &Arc<rustls::ClientConfig>,
  method: &str,
  path: &str,
  headers: &[(&str, &str)],
  body: Option<&str>,
) -> Result<Reply, String> {
  let tcp = TcpStream::connect(addr).map_err(|e| e.to_string())?;
  tcp
    .set_read_timeout(Some(Duration::from_secs(5)))
    .map_err(|e| e.to_string())?;
  let name = ServerName::try_from("localhost").unwrap();
  let conn = rustls::ClientConnection::new(config.clone(), name)
    .map_err(|e| e.to_string())?;
  let mut s = rustls::StreamOwned::new(conn, tcp);
  let body = body.unwrap_or("");
  let mut head = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
  if !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("host")) {
    head += &format!("Host: {addr}\r\n");
  }
  for (k, v) in headers {
    head += &format!("{k}: {v}\r\n");
  }
  head += &format!(
    "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
    body.len()
  );
  s.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
  s.flush().map_err(|e| e.to_string())?;
  let mut resp = Vec::new();
  let clean_close = match s.read_to_end(&mut resp) {
    Ok(_) => true,
    Err(e) if e.kind() == ErrorKind::UnexpectedEof && !resp.is_empty() => false,
    Err(e) => return Err(format!("{e} (after {} bytes)", resp.len())),
  };
  let peer = s
    .conn
    .peer_certificates()
    .and_then(|c| c.first())
    .map(|c| c.to_vec())
    .unwrap_or_default();
  let text = String::from_utf8_lossy(&resp);
  let (head, body) = text
    .split_once("\r\n\r\n")
    .ok_or_else(|| format!("no complete response: {text:?}"))?;
  let status = head
    .split(' ')
    .nth(1)
    .and_then(|s| s.parse().ok())
    .ok_or_else(|| format!("bad status line: {head}"))?;
  Ok(Reply {
    status,
    body: serde_json::from_str(body).unwrap_or(Value::Null),
    peer,
    clean_close,
  })
}

/// The certificate the server at `addr` presents now.
fn served_cert(
  addr: SocketAddr,
  config: &Arc<rustls::ClientConfig>,
) -> Vec<u8> {
  let r = https(addr, config, "GET", "/v1/health", &[], None).unwrap();
  assert_eq!(r.status, 200, "{}", r.body);
  r.peer
}

/// Retries `f` for up to `secs` seconds until it returns true.
fn eventually(secs: u64, mut f: impl FnMut() -> bool) -> bool {
  let end = Instant::now() + Duration::from_secs(secs);
  while Instant::now() < end {
    if f() {
      return true;
    }
    std::thread::sleep(Duration::from_millis(25));
  }
  false
}

/// Reads until the server closes the connection or 5 s pass; returns what
/// arrived and whether the server closed it.
fn read_until_closed(s: &mut TcpStream) -> (Vec<u8>, bool) {
  s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
  let mut out = Vec::new();
  let mut buf = [0u8; 4096];
  loop {
    match s.read(&mut buf) {
      Ok(0) => return (out, true),
      Ok(n) => out.extend_from_slice(&buf[..n]),
      Err(e)
        if matches!(
          e.kind(),
          ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
        ) =>
      {
        return (out, true);
      }
      Err(_) => return (out, false),
    }
  }
}

/// Requests work over HTTPS with the configured certificate, and the
/// Host/Origin checks and the API key apply exactly as over HTTP.
#[test]
fn https_serves_the_api_and_keeps_its_guards() {
  let dir = TestDir::new("tls-api");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default()
      .api_key(Some("k3y".into()))
      .tls(Some(TlsConfig::new(&p.cert, &p.key))),
  );
  let cfg = client_config(&p.ca.pem, None);
  let key = ("Authorization", "Bearer k3y");
  let r = https(s.addr, &cfg, "GET", "/v1/health", &[], None).unwrap();
  assert_eq!(r.status, 200, "{}", r.body);
  assert_eq!(r.body["status"], "ok");
  assert_eq!(r.peer, p.leaf.der, "not the configured certificate");
  assert!(r.clean_close, "the server did not send close_notify");
  // The API key.
  let r = https(s.addr, &cfg, "GET", "/v1/collections", &[], None).unwrap();
  assert_eq!(r.status, 401, "{}", r.body);
  let wrong = ("Authorization", "Bearer nope");
  let r = https(s.addr, &cfg, "GET", "/v1/collections", &[wrong], None);
  assert_eq!(r.unwrap().status, 401);
  let r = https(
    s.addr,
    &cfg,
    "PUT",
    "/v1/collections/docs",
    &[key],
    Some(r#"{"text_fields": ["t"]}"#),
  )
  .unwrap();
  assert_eq!(r.status, 201, "{}", r.body);
  let r = https(
    s.addr,
    &cfg,
    "POST",
    "/v1/collections/docs/documents",
    &[key],
    Some(r#"{"documents": [{"id": 1, "text": {"t": "hello tls"}}]}"#),
  )
  .unwrap();
  assert_eq!(r.status, 200, "{}", r.body);
  let r = https(
    s.addr,
    &cfg,
    "POST",
    "/v1/collections/docs/search",
    &[key],
    Some(r#"{"text": "hello", "k": 3}"#),
  )
  .unwrap();
  assert_eq!(r.status, 200, "{}", r.body);
  assert_eq!(r.body["hits"][0]["id"], 1, "{}", r.body);
  // Host and Origin.
  let evil = ("Host", "evil.example");
  let r = https(s.addr, &cfg, "GET", "/v1/collections", &[key, evil], None);
  let r = r.unwrap();
  assert_eq!(r.status, 403, "{}", r.body);
  assert_eq!(r.body["error"]["code"], "forbidden");
  let origin = ("Origin", "https://evil.example");
  let r = https(s.addr, &cfg, "GET", "/v1/collections", &[key, origin], None);
  let r = r.unwrap();
  assert_eq!(r.status, 403, "{}", r.body);
  let origin = ("Origin", "https://localhost:7700");
  let r = https(s.addr, &cfg, "GET", "/v1/collections", &[key, origin], None);
  assert_eq!(r.unwrap().status, 200);
}

/// A client that trusts another CA refuses the server, and the server
/// refuses to start with a key that does not belong to its certificate.
#[test]
fn certificates_are_verified_and_checked_at_start() {
  let dir = TestDir::new("tls-verify");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(TlsConfig::new(&p.cert, &p.key))),
  );
  let other = client_config(&Ca::new("another CA").pem, None);
  let e = https(s.addr, &other, "GET", "/v1/health", &[], None)
    .expect_err("a client trusting another CA accepted the server");
  assert!(e.contains("UnknownIssuer"), "{e}");
  drop(s);
  // A key of another certificate, and a missing file.
  let (_, wrong_key) = p.ca.server(2).write(dir.path(), "other");
  let rt = tokio::runtime::Runtime::new().unwrap();
  for (cert, key, want) in [
    (&p.cert, &wrong_key, "other.key"),
    (&p.cert, &dir.path().join("missing.key"), "missing.key"),
    (&wrong_key, &p.key, "no certificate"),
  ] {
    let db =
      Arc::new(Database::open(dir.path().join("data2"), opts()).unwrap());
    let cfg = ServerConfig::default().tls(Some(TlsConfig::new(cert, key)));
    // Fails at once; serving would end only after the 2 s.
    let e = rt
      .block_on(async {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        muninn_server::serve(
          l,
          AppState::new(db.clone(), cfg),
          tokio::time::sleep(Duration::from_secs(2)),
          std::future::pending(),
        )
        .await
      })
      .expect_err("served with a broken certificate or key");
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    assert!(e.to_string().contains(want), "{e}");
    drop(db);
  }
}

/// Plain HTTP sent to the HTTPS port gets a 400 saying to use https, and
/// the server goes on serving HTTPS; other bytes are just closed.
#[test]
fn plain_http_on_the_https_port_is_told_to_use_https() {
  let dir = TestDir::new("tls-plain");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(TlsConfig::new(&p.cert, &p.key))),
  );
  let (status, body) = common::http(s.addr, "GET", "/v1/health", None);
  assert_eq!(status, 400, "{body}");
  assert_eq!(body["error"]["code"], "invalid_argument");
  let msg = body["error"]["message"].as_str().unwrap();
  assert!(msg.contains("https://"), "{msg}");
  let mut t = TcpStream::connect(s.addr).unwrap();
  t.write_all(b"\x00\x01garbage").unwrap();
  let (got, closed) = read_until_closed(&mut t);
  assert!(closed, "the server kept a connection that sent garbage");
  assert!(
    !got.starts_with(b"HTTP/"),
    "{:?}",
    String::from_utf8_lossy(&got)
  );
  let cfg = client_config(&p.ca.pem, None);
  assert_eq!(served_cert(s.addr, &cfg), p.leaf.der);
}

/// With a client CA, connections without a client certificate, or with
/// one from another CA, are refused; one signed by the CA is served.
#[test]
fn client_certificates_are_required_with_a_client_ca() {
  let dir = TestDir::new("tls-mtls");
  let p = pki(dir.path());
  let clients = Ca::new("client CA");
  let clients_file = clients.write(dir.path(), "clients.pem");
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(
      TlsConfig::new(&p.cert, &p.key).client_ca(Some(clients_file)),
    )),
  );
  let none = client_config(&p.ca.pem, None);
  let e = https(s.addr, &none, "GET", "/v1/health", &[], None)
    .expect_err("served a client without a certificate");
  assert!(e.contains("CertificateRequired"), "{e}");
  // The client learns why also when it already sent a large request (TLS
  // 1.3 clients send it before the server checked their certificate):
  // the server reads it instead of resetting the connection.
  let big = format!(r#"{{"text": "{}"}}"#, "x".repeat(512 << 10));
  for _ in 0..5 {
    let e = https(s.addr, &none, "POST", "/v1/stats", &[], Some(&big))
      .expect_err("served a client without a certificate");
    assert!(e.contains("CertificateRequired"), "{e}");
  }
  let stranger = Ca::new("stranger CA").client("intruder");
  let wrong = client_config(&p.ca.pem, Some(&stranger));
  let e = https(s.addr, &wrong, "GET", "/v1/health", &[], None)
    .expect_err("served a client certificate from another CA");
  assert!(e.contains("UnknownCA"), "{e}");
  // The server's own CA did not sign client certificates.
  let mixed = client_config(&p.ca.pem, Some(&p.ca.client("server-ca")));
  let e = https(s.addr, &mixed, "GET", "/v1/health", &[], None)
    .expect_err("served a client certificate from the server's CA");
  assert!(e.contains("UnknownCA"), "{e}");
  let good = client_config(&p.ca.pem, Some(&clients.client("backup-job")));
  let r = https(s.addr, &good, "GET", "/v1/stats", &[], None).unwrap();
  assert_eq!(r.status, 200, "{}", r.body);
}

/// An HTTPS connection kept open for several requests.
struct KeepAlive(rustls::StreamOwned<rustls::ClientConnection, TcpStream>);

impl KeepAlive {
  fn open(addr: SocketAddr, config: &Arc<rustls::ClientConfig>) -> KeepAlive {
    let tcp = TcpStream::connect(addr).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let name = ServerName::try_from("localhost").unwrap();
    let conn = rustls::ClientConnection::new(config.clone(), name).unwrap();
    KeepAlive(rustls::StreamOwned::new(conn, tcp))
  }

  /// `GET path` on this connection; the status, or why it failed.
  fn get(&mut self, path: &str) -> Result<u16, String> {
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    self
      .0
      .write_all(req.as_bytes())
      .map_err(|e| e.to_string())?;
    self.0.flush().map_err(|e| e.to_string())?;
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
      match self.0.read(&mut b) {
        Ok(0) => return Err("closed".into()),
        Ok(_) => head.push(b[0]),
        Err(e) => return Err(e.to_string()),
      }
    }
    let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
    let len: usize = head
      .split("content-length:")
      .nth(1)
      .and_then(|r| r.split("\r\n").next())
      .and_then(|v| v.trim().parse().ok())
      .unwrap_or(0);
    let mut body = vec![0u8; len];
    self.0.read_exact(&mut body).map_err(|e| e.to_string())?;
    head
      .split(' ')
      .nth(1)
      .and_then(|c| c.parse().ok())
      .ok_or_else(|| format!("bad response: {head}"))
  }

  /// Whether the server closes this idle connection within `secs`.
  fn closed_within(&mut self, secs: u64) -> bool {
    let tcp = self.0.get_ref();
    tcp
      .set_read_timeout(Some(Duration::from_secs(secs)))
      .unwrap();
    let mut b = [0u8; 1];
    match self.0.read(&mut b) {
      Ok(0) => true,
      Ok(_) => false,
      Err(e) => {
        !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
      }
    }
  }
}

/// Replacing the client CA locks out the clients it no longer signs: new
/// connections are refused and open ones are closed. A broken
/// replacement keeps the previous requirement (never none).
#[test]
fn replacing_the_client_ca_locks_out_its_clients() {
  let dir = TestDir::new("tls-rotate");
  let p = pki(dir.path());
  let old_ca = Ca::new("old client CA");
  let ca_file = old_ca.write(dir.path(), "clients.pem");
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(
      TlsConfig::new(&p.cert, &p.key)
        .client_ca(Some(ca_file.clone()))
        .reload_interval(Duration::from_millis(100)),
    )),
  );
  let old = client_config(&p.ca.pem, Some(&old_ca.client("old-job")));
  let mut kept = KeepAlive::open(s.addr, &old);
  assert_eq!(kept.get("/v1/health"), Ok(200));
  assert_eq!(kept.get("/v1/health"), Ok(200), "not kept alive");
  let new_ca = Ca::new("new client CA");
  new_ca.write(dir.path(), "clients.pem");
  assert!(
    eventually(5, || https(s.addr, &old, "GET", "/v1/health", &[], None)
      .is_err_and(|e| e.contains("UnknownCA"))),
    "the old client CA is still accepted on new connections"
  );
  assert!(
    kept.closed_within(5),
    "the connection of a locked-out client stayed open"
  );
  let new = client_config(&p.ca.pem, Some(&new_ca.client("new-job")));
  let r = https(s.addr, &new, "GET", "/v1/health", &[], None).unwrap();
  assert_eq!(r.status, 200);
  // A half-written replacement: the new CA stays required.
  std::fs::write(&ca_file, "-----BEGIN CERT").unwrap();
  std::thread::sleep(Duration::from_millis(400));
  let none = client_config(&p.ca.pem, None);
  let e = https(s.addr, &none, "GET", "/v1/health", &[], None)
    .expect_err("a broken client CA file let clients without certificates in");
  assert!(e.contains("CertificateRequired"), "{e}");
  let e = https(s.addr, &old, "GET", "/v1/health", &[], None).unwrap_err();
  assert!(e.contains("UnknownCA"), "{e}");
  let r = https(s.addr, &new, "GET", "/v1/health", &[], None).unwrap();
  assert_eq!(r.status, 200);
}

/// Browsers send client certificates by themselves, so without an API
/// key a page of another site must not reach the server through a
/// visitor's browser, even with `--allowed-host '*'`; clients that send
/// no Origin (curl, programs) are not affected.
#[test]
fn without_an_api_key_other_sites_are_refused_even_with_any_host() {
  let dir = TestDir::new("tls-csrf");
  let p = pki(dir.path());
  let clients = Ca::new("client CA");
  let ca_file = clients.write(dir.path(), "clients.pem");
  let tls = TlsConfig::new(&p.cert, &p.key).client_ca(Some(ca_file));
  let good = client_config(&p.ca.pem, Some(&clients.client("browser")));
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default()
      .allow_host("*")
      .tls(Some(tls.clone())),
  );
  let body = Some(r#"{"text_fields": ["t"]}"#);
  let put = https(s.addr, &good, "PUT", "/v1/collections/c", &[], body);
  assert_eq!(put.unwrap().status, 201);
  let flush = |headers: &[(&str, &str)]| {
    https(
      s.addr,
      &good,
      "POST",
      "/v1/collections/c/flush",
      headers,
      None,
    )
    .unwrap()
  };
  let r = flush(&[("Origin", "https://evil.example")]);
  assert_eq!(r.status, 403, "{}", r.body);
  assert_eq!(r.body["error"]["code"], "forbidden");
  assert_eq!(flush(&[("Origin", "null")]).status, 403);
  // No Origin, or a listed one: served; any Host is still accepted.
  assert_eq!(flush(&[]).status, 200);
  assert_eq!(flush(&[("Host", "any.example")]).status, 200);
  assert_eq!(flush(&[("Origin", "https://localhost:7700")]).status, 200);
  drop(s);
  // With an API key, `*` also covers Origin, as before.
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default()
      .allow_host("*")
      .api_key(Some("k3y".into()))
      .tls(Some(tls)),
  );
  let key = ("Authorization", "Bearer k3y");
  let origin = ("Origin", "https://app.example");
  let r = https(
    s.addr,
    &good,
    "POST",
    "/v1/collections/c/flush",
    &[key, origin],
    None,
  );
  assert_eq!(r.unwrap().status, 200);
}

/// A reload interval too long to represent turns the checks off instead
/// of failing; the command line takes at most a day.
#[test]
fn a_huge_reload_interval_turns_the_checks_off() {
  let dir = TestDir::new("tls-interval");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(
      TlsConfig::new(&p.cert, &p.key).reload_interval(Duration::MAX),
    )),
  );
  let cfg = client_config(&p.ca.pem, None);
  assert_eq!(served_cert(s.addr, &cfg), p.leaf.der);
  drop(s);
  let data = dir.path().join("data2");
  // A server that starts anyway is killed when `s` is dropped.
  let mut s = ServeProcess::start(
    &[
      "--data",
      data.to_str().unwrap(),
      "--addr",
      "127.0.0.1:0",
      "--tls-cert",
      p.cert.to_str().unwrap(),
      "--tls-key",
      p.key.to_str().unwrap(),
      "--tls-reload-interval",
      "18446744073709551615",
    ],
    &[],
  );
  let log = s
    .wait_for("listening on")
    .expect_err("started with a reload interval over a day");
  assert!(log.contains("0..=86400"), "{log}");
  assert_eq!(s.child.wait().unwrap().code(), Some(2), "{log}");
}

/// Changed certificate files are picked up by new connections; a broken
/// replacement is refused and the previous certificate stays in use
/// until a working one arrives.
#[test]
fn changed_certificates_are_reloaded_and_broken_ones_ignored() {
  let dir = TestDir::new("tls-reload");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(
      TlsConfig::new(&p.cert, &p.key)
        .reload_interval(Duration::from_millis(100)),
    )),
  );
  let cfg = client_config(&p.ca.pem, None);
  assert_eq!(served_cert(s.addr, &cfg), p.leaf.der);
  // A renewal: key first, then certificate (between the two the files do
  // not match, which must not matter).
  let second = p.ca.server(2);
  std::fs::write(&p.key, &second.key_pem).unwrap();
  std::thread::sleep(Duration::from_millis(300));
  assert_eq!(served_cert(s.addr, &cfg), p.leaf.der);
  std::fs::write(&p.cert, &second.pem).unwrap();
  assert!(
    eventually(5, || served_cert(s.addr, &cfg) == second.der),
    "the renewed certificate was not picked up"
  );
  // Broken replacements: garbage, an empty file, a missing file, and a
  // certificate whose key did not come with it.
  let third = p.ca.server(3);
  for broken in [
    Some("not a certificate"),
    Some(""),
    None,
    Some(third.pem.as_str()),
  ] {
    match broken {
      Some(text) => std::fs::write(&p.cert, text).unwrap(),
      None => std::fs::remove_file(&p.cert).unwrap(),
    }
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(served_cert(s.addr, &cfg), second.der, "after {broken:?}");
  }
  // The matching key arrives: the third certificate is served.
  std::fs::write(&p.key, &third.key_pem).unwrap();
  assert!(
    eventually(5, || served_cert(s.addr, &cfg) == third.der),
    "the server stopped reloading after a broken certificate"
  );
}

/// On Unix, SIGHUP reloads at once, also with the periodic check off.
#[cfg(unix)]
#[test]
fn sighup_reloads_the_certificate() {
  let dir = TestDir::new("tls-hup");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().tls(Some(
      TlsConfig::new(&p.cert, &p.key).reload_interval(Duration::ZERO),
    )),
  );
  let cfg = client_config(&p.ca.pem, None);
  // Served, so the signal handler is installed.
  assert_eq!(served_cert(s.addr, &cfg), p.leaf.der);
  let second = p.ca.server(2);
  second.write(dir.path(), "server");
  std::thread::sleep(Duration::from_millis(300));
  assert_eq!(served_cert(s.addr, &cfg), p.leaf.der, "reloaded unasked");
  let status = Command::new("kill")
    .args(["-HUP", &std::process::id().to_string()])
    .status()
    .unwrap();
  assert!(status.success());
  assert!(
    eventually(5, || served_cert(s.addr, &cfg) == second.der),
    "SIGHUP did not reload the certificate"
  );
}

/// A client that connects and never completes the handshake (silent, or
/// stopping halfway) is disconnected after the handshake timeout, and
/// its connection slot is free again.
#[test]
fn stalled_handshakes_time_out_and_free_their_slot() {
  let dir = TestDir::new("tls-handshake");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default().max_connections(2).tls(Some(
      TlsConfig::new(&p.cert, &p.key)
        .handshake_timeout(Duration::from_millis(300)),
    )),
  );
  let silent = TcpStream::connect(s.addr).unwrap();
  let mut halfway = TcpStream::connect(s.addr).unwrap();
  // A TLS record header announcing a ClientHello that never comes.
  halfway
    .write_all(&[0x16, 0x03, 0x01, 0x02, 0x00, 0x01])
    .unwrap();
  std::thread::sleep(Duration::from_millis(100));
  let cfg = client_config(&p.ca.pem, None);
  // Both slots are taken: a third connection is closed at once.
  assert!(https(s.addr, &cfg, "GET", "/v1/health", &[], None).is_err());
  let t = Instant::now();
  for mut c in [silent, halfway] {
    let (_, closed) = read_until_closed(&mut c);
    assert!(closed, "a stalled handshake kept its connection");
  }
  assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
  assert!(
    eventually(3, || https(s.addr, &cfg, "GET", "/v1/health", &[], None)
      .is_ok_and(|r| r.status == 200)),
    "the slots of timed-out handshakes were not freed"
  );
}

/// A request refused before its body is read still gets its response
/// over TLS: the server sends close_notify and lingers, reading what the
/// client still sends, instead of resetting the connection.
#[test]
fn early_refusals_reach_tls_clients_that_sent_the_body() {
  let dir = TestDir::new("tls-linger");
  let p = pki(dir.path());
  let s = Server::start(
    &dir.path().join("data"),
    ServerConfig::default()
      .body_limit(1000)
      .tls(Some(TlsConfig::new(&p.cert, &p.key))),
  );
  let cfg = client_config(&p.ca.pem, None);
  let r = https(
    s.addr,
    &cfg,
    "PUT",
    "/v1/collections/c",
    &[],
    Some(r#"{"text_fields": ["t"]}"#),
  );
  assert_eq!(r.unwrap().status, 201);
  let body = format!(r#"{{"text": "{}"}}"#, "x".repeat(256 << 10));
  for _ in 0..10 {
    let tcp = TcpStream::connect(s.addr).unwrap();
    tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let name = ServerName::try_from("localhost").unwrap();
    let conn = rustls::ClientConnection::new(cfg.clone(), name).unwrap();
    let mut t = rustls::StreamOwned::new(conn, tcp);
    write!(
      t,
      "POST /v1/collections/c/search HTTP/1.1\r\nHost: {}\r\n\
       Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
      s.addr,
      body.len()
    )
    .unwrap();
    t.flush().unwrap();
    // The server answers from the headers alone; the body arrives after.
    std::thread::sleep(Duration::from_millis(50));
    let _ = t.write_all(body.as_bytes());
    let _ = t.flush();
    std::thread::sleep(Duration::from_millis(100));
    let mut resp = Vec::new();
    if let Err(e) = t.read_to_end(&mut resp) {
      panic!("reading the response: {e} (got {} bytes)", resp.len());
    }
    let resp = String::from_utf8_lossy(&resp);
    assert!(resp.starts_with("HTTP/1.1 413 "), "{resp}");
    assert!(resp.contains("payload_too_large"), "{resp}");
  }
}

fn muninn(args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
  let mut c = Command::new(env!("CARGO_BIN_EXE_muninn"));
  c.args(args);
  for v in [
    "MUNINN_TLS_CA",
    "MUNINN_TLS_CLIENT_CERT",
    "MUNINN_TLS_CLIENT_KEY",
  ] {
    c.env_remove(v);
  }
  for (k, v) in env {
    c.env(k, v);
  }
  c.output().unwrap()
}

fn text(o: &std::process::Output) -> String {
  format!(
    "{}{}",
    String::from_utf8_lossy(&o.stdout),
    String::from_utf8_lossy(&o.stderr)
  )
}

/// `muninn backup --server https://...` trusts the server through
/// `--tls-ca` or the system's CA list (here `SSL_CERT_FILE`), refuses an
/// unknown CA with a hint, and says so when given http:// for an HTTPS
/// port.
#[test]
fn backup_command_talks_https() {
  let dir = TestDir::new("tls-cli");
  let p = pki(dir.path());
  let data = dir.path().join("data");
  let backups = dir.path().join("backups");
  std::fs::create_dir_all(&backups).unwrap();
  {
    let db = Database::open(&data, opts()).unwrap();
    let c = db
      .create_collection("docs", muninn::Schema::text(["t"]))
      .unwrap();
    c.upsert(&[muninn::Document::new(1u64).text("t", "hello")])
      .unwrap();
  }
  let s = Server::start(
    &data,
    ServerConfig::default()
      .api_key(Some("k3y".into()))
      .backup_dir(Some(backups.clone()))
      .tls(Some(TlsConfig::new(&p.cert, &p.key))),
  );
  let url = format!("https://127.0.0.1:{}", s.addr.port());
  let key = [("MUNINN_API_KEY", "k3y")];
  let to = |n: &str| backups.join(n).to_str().unwrap().to_string();
  let ca = p.ca_file.to_str().unwrap();
  let o = muninn(
    &[
      "backup",
      "--server",
      &url,
      "--tls-ca",
      ca,
      "--to",
      &to("b1"),
    ],
    &key,
  );
  assert!(o.status.success(), "{}", text(&o));
  assert!(
    text(&o).contains("backed up 1 collection(s)"),
    "{}",
    text(&o)
  );
  assert!(muninn::check(backups.join("b1")).unwrap().is_ok());
  // The CA from the environment variable, and from the system's list.
  let o = muninn(
    &["backup", "--server", &url, "--to", &to("b2")],
    &[key[0], ("MUNINN_TLS_CA", ca)],
  );
  assert!(o.status.success(), "{}", text(&o));
  let o = muninn(
    &["backup", "--server", &url, "--to", &to("b3")],
    &[key[0], ("SSL_CERT_FILE", ca)],
  );
  assert!(o.status.success(), "{}", text(&o));
  // Not trusted: the system's list without the test CA.
  let other = Ca::new("another CA").write(dir.path(), "other-ca.pem");
  let o = muninn(
    &["backup", "--server", &url, "--to", &to("b4")],
    &[key[0], ("SSL_CERT_FILE", other.to_str().unwrap())],
  );
  assert!(!o.status.success());
  let err = text(&o);
  assert!(
    err.contains("not signed by a CA this machine trusts"),
    "{err}"
  );
  assert!(err.contains("intermediate certificates"), "{err}");
  assert!(err.contains("--tls-ca"), "{err}");
  // http:// to the HTTPS port.
  let plain = format!("http://127.0.0.1:{}", s.addr.port());
  let o = muninn(&["backup", "--server", &plain, "--to", &to("b5")], &key);
  assert!(!o.status.success());
  let err = text(&o);
  assert!(err.contains("(400)") && err.contains("https://"), "{err}");
  assert!(!backups.join("b4").exists() && !backups.join("b5").exists());
  // https:// to a plain HTTP server.
  let plain = Server::start(&dir.path().join("plain"), ServerConfig::default());
  let url = format!("https://127.0.0.1:{}", plain.addr.port());
  let o = muninn(&["backup", "--server", &url, "--to", &to("b6")], &key);
  assert!(!o.status.success());
  assert!(text(&o).contains("plain http://"), "{}", text(&o));
}

/// `muninn backup` presents a client certificate to a server that
/// requires one.
#[test]
fn backup_command_presents_a_client_certificate() {
  let dir = TestDir::new("tls-cli-mtls");
  let p = pki(dir.path());
  let clients = Ca::new("client CA");
  let clients_file = clients.write(dir.path(), "clients.pem");
  let (cert, key) = clients.client("backup-job").write(dir.path(), "client");
  let data = dir.path().join("data");
  let backups = dir.path().join("backups");
  std::fs::create_dir_all(&backups).unwrap();
  let s = Server::start(
    &data,
    ServerConfig::default()
      .backup_dir(Some(backups.clone()))
      .tls(Some(
        TlsConfig::new(&p.cert, &p.key).client_ca(Some(clients_file)),
      )),
  );
  let url = format!("https://127.0.0.1:{}", s.addr.port());
  let ca = p.ca_file.to_str().unwrap();
  let to = |n: &str| backups.join(n).to_str().unwrap().to_string();
  let o = muninn(
    &[
      "backup",
      "--server",
      &url,
      "--tls-ca",
      ca,
      "--to",
      &to("b1"),
    ],
    &[],
  );
  assert!(
    !o.status.success(),
    "backed up without a client certificate"
  );
  let err = text(&o);
  assert!(err.contains("requires a client certificate"), "{err}");
  assert!(err.contains("--tls-client-cert"), "{err}");
  let (sc, sk) = Ca::new("stranger CA").client("x").write(dir.path(), "x");
  let o = muninn(
    &[
      "backup",
      "--server",
      &url,
      "--tls-ca",
      ca,
      "--tls-client-cert",
      sc.to_str().unwrap(),
      "--tls-client-key",
      sk.to_str().unwrap(),
      "--to",
      &to("b0"),
    ],
    &[],
  );
  assert!(
    !o.status.success(),
    "backed up with a stranger's certificate"
  );
  assert!(
    text(&o).contains("refused the client certificate"),
    "{}",
    text(&o)
  );
  let o = muninn(
    &[
      "backup",
      "--server",
      &url,
      "--tls-ca",
      ca,
      "--tls-client-cert",
      cert.to_str().unwrap(),
      "--tls-client-key",
      key.to_str().unwrap(),
      "--to",
      &to("b2"),
    ],
    &[],
  );
  assert!(o.status.success(), "{}", text(&o));
  // The key alone is refused by the command line.
  let o = muninn(
    &[
      "backup",
      "--server",
      &url,
      "--tls-client-key",
      key.to_str().unwrap(),
      "--to",
      &to("b3"),
    ],
    &[],
  );
  assert!(!o.status.success());
  assert!(text(&o).contains("--tls-client-cert"), "{}", text(&o));
}

/// A `muninn serve` process, killed when dropped, whose log lines are
/// collected by a thread so that waiting for one can time out.
struct ServeProcess {
  child: std::process::Child,
  lines: std::sync::mpsc::Receiver<String>,
  log: String,
}

impl ServeProcess {
  fn start(args: &[&str], env: &[(&str, &str)]) -> ServeProcess {
    use std::io::{BufRead, BufReader};
    let mut c = Command::new(env!("CARGO_BIN_EXE_muninn"));
    c.arg("serve")
      .args(args)
      .stderr(std::process::Stdio::piped());
    for v in [
      "MUNINN_API_KEY",
      "MUNINN_INSECURE_NO_AUTH",
      "MUNINN_TLS_CERT",
      "MUNINN_TLS_KEY",
      "MUNINN_TLS_CLIENT_CA",
    ] {
      c.env_remove(v);
    }
    for (k, v) in env {
      c.env(k, v);
    }
    let mut child = c.spawn().unwrap();
    let (tx, lines) = std::sync::mpsc::channel();
    let err = BufReader::new(child.stderr.take().unwrap());
    std::thread::spawn(move || {
      for l in err.lines().map_while(Result::ok) {
        if tx.send(l).is_err() {
          break;
        }
      }
    });
    ServeProcess {
      child,
      lines,
      log: String::new(),
    }
  }

  /// The first log line containing `pat`, or the whole log if none
  /// arrives within 20 s or the server exits first.
  fn wait_for(&mut self, pat: &str) -> Result<String, String> {
    let end = Instant::now() + Duration::from_secs(20);
    loop {
      let left = end.saturating_duration_since(Instant::now());
      match self.lines.recv_timeout(left) {
        Ok(l) => {
          self.log += &l;
          self.log += "\n";
          if l.contains(pat) {
            return Ok(l);
          }
        }
        Err(_) => return Err(std::mem::take(&mut self.log)),
      }
    }
  }
}

impl Drop for ServeProcess {
  fn drop(&mut self) {
    let _ = self.child.kill();
    let _ = self.child.wait();
  }
}

/// `muninn serve --tls-cert/--tls-key` serves HTTPS and says so; a broken
/// key stops it before it opens the database.
#[test]
fn serve_command_serves_https() {
  let dir = TestDir::new("tls-serve");
  let p = pki(dir.path());
  let data = dir.path().join("data");
  let mut server = ServeProcess::start(
    &["--data", data.to_str().unwrap(), "--addr", "127.0.0.1:0"],
    &[
      ("MUNINN_TLS_CERT", p.cert.to_str().unwrap()),
      ("MUNINN_TLS_KEY", p.key.to_str().unwrap()),
    ],
  );
  let line = server.wait_for("listening on ").unwrap();
  let (_, a) = line
    .split_once("listening on https://")
    .unwrap_or_else(|| panic!("not listening on https: {line}"));
  let addr: SocketAddr = a.trim().parse().unwrap();
  // Then the certificate in use.
  let line = server.wait_for("TLS certificate").unwrap();
  assert!(line.contains("SHA-256"), "{line}");
  let cfg = client_config(&p.ca.pem, None);
  assert_eq!(served_cert(addr, &cfg), p.leaf.der);
  drop(server);
  // A key that does not fit: refused before the database is opened.
  let (_, wrong) = p.ca.server(9).write(dir.path(), "wrong");
  let fresh = dir.path().join("fresh");
  let o = muninn(
    &[
      "serve",
      "--data",
      fresh.to_str().unwrap(),
      "--tls-cert",
      p.cert.to_str().unwrap(),
      "--tls-key",
      wrong.to_str().unwrap(),
    ],
    &[],
  );
  assert!(!o.status.success());
  assert!(text(&o).contains("wrong.key"), "{}", text(&o));
  assert!(!fresh.exists(), "the database was created");
  // A certificate without its key is refused by the command line.
  let o = muninn(
    &["serve", "--data", fresh.to_str().unwrap()],
    &[("MUNINN_TLS_CERT", p.cert.to_str().unwrap())],
  );
  assert!(!o.status.success());
  assert!(text(&o).contains("--tls-key"), "{}", text(&o));
}

/// A non-loopback address needs an API key, unless client certificates
/// authenticate every connection.
#[test]
fn client_certificates_count_as_authentication_on_public_addresses() {
  let dir = TestDir::new("tls-public");
  let p = pki(dir.path());
  let clients = Ca::new("client CA");
  let clients_file = clients.write(dir.path(), "clients.pem");
  let data = dir.path().join("data");
  let args = |extra: &[&'static str]| {
    let mut a: Vec<String> = ["--data", data.to_str().unwrap()]
      .iter()
      .map(|s| s.to_string())
      .collect();
    for x in ["--addr", "0.0.0.0:0", "--durability", "none"] {
      a.push(x.into());
    }
    a.extend(["--tls-cert".into(), p.cert.to_str().unwrap().into()]);
    a.extend(["--tls-key".into(), p.key.to_str().unwrap().into()]);
    a.extend(extra.iter().map(|s| s.to_string()));
    a
  };
  let a = args(&[]);
  let a: Vec<&str> = a.iter().map(String::as_str).collect();
  let mut s = ServeProcess::start(&a, &[]);
  let log = s
    .wait_for("listening on")
    .expect_err("listened without auth");
  assert!(log.contains("refusing to listen on 0.0.0.0:0"), "{log}");
  assert!(log.contains("--tls-client-ca"), "{log}");
  drop(s);
  let mut a = args(&[]);
  a.extend([
    "--tls-client-ca".into(),
    clients_file.to_str().unwrap().into(),
  ]);
  let a: Vec<&str> = a.iter().map(String::as_str).collect();
  let mut s = ServeProcess::start(&a, &[]);
  let line = s.wait_for("listening on https://").unwrap();
  let port: u16 = line.rsplit(':').next().unwrap().trim().parse().unwrap();
  let line = s.wait_for("SHA-256").unwrap();
  assert!(line.contains("client certificates signed by"), "{line}");
  assert!(!s.log.contains("without an API key"), "{}", s.log);
  // It really requires the certificate.
  let addr = SocketAddr::from(([127, 0, 0, 1], port));
  let none = client_config(&p.ca.pem, None);
  let e = https(addr, &none, "GET", "/v1/stats", &[], None)
    .expect_err("served a client without a certificate");
  assert!(e.contains("CertificateRequired"), "{e}");
  let good = client_config(&p.ca.pem, Some(&clients.client("job")));
  let r = https(addr, &good, "GET", "/v1/stats", &[], None).unwrap();
  assert_eq!(r.status, 200, "{}", r.body);
}
