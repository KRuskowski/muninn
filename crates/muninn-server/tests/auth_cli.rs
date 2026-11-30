//! `muninn auth` and `muninn serve --auth-config` as processes: making
//! and hashing keys, checking access files, the audit log at every log
//! level, reloading the file while the server runs, and the warning about
//! credentials over plain HTTP.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use common::TestDir;

fn muninn(args: &[&str], stdin: Option<&str>) -> Output {
  let mut child = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(args)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
  if let Some(s) = stdin {
    child.stdin.take().unwrap().write_all(s.as_bytes()).unwrap();
  }
  drop(child.stdin.take());
  child.wait_with_output().unwrap()
}

fn text(b: &[u8]) -> String {
  String::from_utf8_lossy(b).into_owned()
}

/// `new-key` prints the key on standard error and the entry (with the
/// key's hash, never the key) on standard output; `hash-key` makes the
/// same entry from the key; `check` accepts the file.
#[test]
fn new_key_hash_key_and_check() {
  let dir = TestDir::new("auth-cli-keys");
  let out = muninn(
    &[
      "auth",
      "new-key",
      "--name",
      "ingest",
      "--role",
      "write",
      "--collection",
      "docs",
      "--collection",
      "images",
    ],
    None,
  );
  assert!(out.status.success(), "{}", text(&out.stderr));
  let err = text(&out.stderr);
  let entry = text(&out.stdout);
  let key = err
    .split_whitespace()
    .find(|w| w.starts_with("muninn_"))
    .unwrap_or_else(|| panic!("no key in {err}"))
    .to_string();
  assert_eq!(key.len(), 7 + 43, "{key}");
  assert!(!key.contains('.') && !key.chars().any(char::is_whitespace));
  assert!(!entry.contains(&key), "{entry}");
  assert!(entry.starts_with("[[key]]\nname = \"ingest\"\n"), "{entry}");
  assert!(entry.contains("role = \"write\""), "{entry}");
  assert!(
    entry.contains("collections = [\"docs\", \"images\"]"),
    "{entry}"
  );
  let d = ring::digest::digest(&ring::digest::SHA256, key.as_bytes());
  let hex: String = d.as_ref().iter().map(|b| format!("{b:02x}")).collect();
  assert!(entry.contains(&format!("sha256 = \"{hex}\"")), "{entry}");
  // Another call, another key.
  let again =
    muninn(&["auth", "new-key", "--name", "x", "--role", "read"], None);
  assert!(!text(&again.stderr).contains(&key));
  assert!(text(&again.stdout).contains("collections = [\"*\"]"));
  // hash-key: the same entry from the key (a trailing newline is not
  // part of the key).
  let out = muninn(
    &[
      "auth",
      "hash-key",
      "--name",
      "ingest",
      "--role",
      "write",
      "--collection",
      "docs",
      "--collection",
      "images",
    ],
    Some(&format!("{key}\n")),
  );
  assert!(out.status.success(), "{}", text(&out.stderr));
  assert_eq!(text(&out.stdout), entry);
  let out = muninn(
    &["auth", "hash-key", "--name", "short", "--role", "read"],
    Some("abc"),
  );
  assert!(out.status.success());
  assert!(text(&out.stderr).contains("can be guessed"));
  let out =
    muninn(&["auth", "hash-key", "--name", "e", "--role", "read"], None);
  assert!(!out.status.success());
  // Bad settings are refused before a key is shown.
  let out = muninn(
    &[
      "auth",
      "new-key",
      "--name",
      "x",
      "--role",
      "read",
      "--collection",
      "a b",
    ],
    None,
  );
  assert!(!out.status.success());
  assert!(!text(&out.stderr).contains("muninn_"));
  // Keys that could never be used are refused.
  for bad in ["two words", "a.b.c", "tab\there"] {
    let out = muninn(
      &["auth", "hash-key", "--name", "x", "--role", "read"],
      Some(bad),
    );
    assert!(!out.status.success(), "{bad}");
    assert!(out.stdout.is_empty(), "{bad}");
  }
  let out = muninn(
    &["auth", "hash-key", "--name", "x", "--role", "read"],
    Some("a.b.c"),
  );
  assert!(
    text(&out.stderr).contains("two dots"),
    "{}",
    text(&out.stderr)
  );
  // check
  let file = dir.path().join("access.toml");
  std::fs::write(&file, &entry).unwrap();
  let out = muninn(&["auth", "check", file.to_str().unwrap()], None);
  assert!(out.status.success(), "{}", text(&out.stderr));
  assert!(
    text(&out.stdout).contains("1 API key(s)"),
    "{}",
    text(&out.stdout)
  );
  std::fs::write(&file, "[[key]]\nname = 1\n").unwrap();
  let out = muninn(&["auth", "check", file.to_str().unwrap()], None);
  assert!(!out.status.success());
  assert!(
    text(&out.stderr).contains("access.toml"),
    "{}",
    text(&out.stderr)
  );
}

struct Server {
  child: Child,
  addr: SocketAddr,
  lines: Receiver<String>,
  log: Vec<String>,
}

impl Server {
  /// Starts a server on a free port of `host` (reached via 127.0.0.1)
  /// and waits until it answers.
  fn start(data: &Path, host: &str, extra: &[&str]) -> Server {
    Self::start_with(data, host, extra, 200)
  }

  /// Like [`Server::start`] for a server that serves HTTPS: ready when it
  /// answers plain HTTP with 400 (use https).
  fn start_https(data: &Path, host: &str, extra: &[&str]) -> Server {
    Self::start_with(data, host, extra, 400)
  }

  fn start_with(data: &Path, host: &str, extra: &[&str], ready: u16) -> Server {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
      .unwrap()
      .local_addr()
      .unwrap()
      .port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_muninn"))
      .args(["serve", "--data", data.to_str().unwrap()])
      .args(["--durability", "none", "--addr", &format!("{host}:{port}")])
      .args(extra)
      .env_remove("MUNINN_API_KEY")
      .env_remove("MUNINN_AUTH_CONFIG")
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
        && s.get("/v1/health", None) == ready
      {
        return s;
      }
      if let Ok(Some(st)) = s.child.try_wait() {
        s.settle();
        panic!("server exited ({st}):\n{}", s.log.join("\n"));
      }
      assert!(Instant::now() < deadline, "the server did not start");
      std::thread::sleep(Duration::from_millis(50));
    }
  }

  /// Waits for a log line containing `what`.
  fn wait_for(&mut self, what: &str) -> String {
    if let Some(l) = self.log.iter().find(|l| l.contains(what)) {
      return l.clone();
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
      match self.lines.recv_timeout(left) {
        Ok(l) => {
          self.log.push(l.clone());
          if l.contains(what) {
            return l;
          }
        }
        Err(_) => break,
      }
    }
    panic!("no log line with {what:?}:\n{}", self.log.join("\n"));
  }

  /// Collects the log lines that arrive within a moment.
  fn settle(&mut self) {
    while let Ok(l) = self.lines.recv_timeout(Duration::from_millis(300)) {
      self.log.push(l);
    }
  }

  fn get(&self, path: &str, key: Option<&str>) -> u16 {
    let mut s = TcpStream::connect(self.addr).unwrap();
    let auth =
      key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    write!(
      s,
      "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
       {auth}\r\n"
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    resp.split(' ').nth(1).unwrap().parse().unwrap()
  }
}

impl Drop for Server {
  fn drop(&mut self) {
    let _ = self.child.kill();
    let _ = self.child.wait();
  }
}

fn entry(name: &str, key: &str, role: &str) -> String {
  let out = muninn(
    &["auth", "hash-key", "--name", name, "--role", role],
    Some(key),
  );
  assert!(out.status.success(), "{}", text(&out.stderr));
  text(&out.stdout)
}

/// The audit log appears even at `--log-level warn`, one line per
/// request, without the key; the server reads the file again when it
/// changes, and keeps the old rules when the new file is broken.
#[test]
fn serve_with_an_access_file_audits_and_reloads() {
  let dir = TestDir::new("auth-cli-serve");
  let file = dir.path().join("access.toml");
  let key_a = "key-a-0123456789abcdef";
  let key_b = "key-b-0123456789abcdef";
  std::fs::write(&file, entry("alice", key_a, "read")).unwrap();
  let mut s = Server::start(
    &dir.path().join("data"),
    "127.0.0.1",
    &[
      "--auth-config",
      file.to_str().unwrap(),
      "--log-level",
      "warn",
    ],
  );
  assert_eq!(s.get("/v1/collections", Some(key_a)), 200);
  assert_eq!(s.get("/v1/collections", None), 401);
  assert_eq!(s.get("/v1/collections", Some(key_b)), 401);
  let line = s.wait_for("principal=\"alice\"");
  for want in [
    "audit",
    "kind=\"key\"",
    "method=GET",
    "route=\"/v1/collections\"",
    "status=200",
    "peer=127.0.0.1",
  ] {
    assert!(line.contains(want), "{line}: no {want}");
  }
  s.wait_for("status=401");
  // Replace alice by bob; the server polls every 2 seconds.
  std::fs::write(&file, entry("bob", key_b, "read")).unwrap();
  let deadline = Instant::now() + Duration::from_secs(20);
  while s.get("/v1/collections", Some(key_b)) != 200 {
    assert!(Instant::now() < deadline, "the new file was not picked up");
    std::thread::sleep(Duration::from_millis(200));
  }
  assert_eq!(s.get("/v1/collections", Some(key_a)), 401);
  // A broken file is logged (as an error, so at warn level too) and bob
  // stays.
  std::fs::write(&file, "[[key]]\nname = \"broken\"\n").unwrap();
  s.wait_for("stay in force");
  assert_eq!(s.get("/v1/collections", Some(key_b)), 200);
  s.settle();
  let log = s.log.join("\n");
  assert!(!log.contains(key_a) && !log.contains(key_b), "{log}");
  // The reload itself is logged at info: not shown at warn.
  assert!(!log.contains("access rules reloaded"), "{log}");
}

/// On a non-loopback address an access file counts as authentication
/// (no refusal), with a warning that credentials travel unencrypted.
#[test]
fn credentials_over_plain_http_are_warned_about() {
  let dir = TestDir::new("auth-cli-plain");
  let file = dir.path().join("access.toml");
  std::fs::write(&file, entry("k", "some-key-0123456789", "read")).unwrap();
  let mut s = Server::start(
    &dir.path().join("data"),
    "0.0.0.0",
    &["--auth-config", file.to_str().unwrap()],
  );
  s.wait_for("travel unencrypted");
  s.wait_for("1 API key(s)");
  // A loopback address gets no such warning.
  let dir2 = TestDir::new("auth-cli-loopback");
  let mut s2 = Server::start(
    &dir2.path().join("data"),
    "127.0.0.1",
    &["--auth-config", file.to_str().unwrap()],
  );
  s2.settle();
  assert!(!s2.log.join("\n").contains("unencrypted"));
  // Nor does a server that serves HTTPS itself.
  let dir3 = TestDir::new("auth-cli-https");
  let ca = common::certs::Ca::new("auth-cli-https");
  let (cert, key) = ca.server(1).write(dir3.path(), "server");
  let mut s3 = Server::start_https(
    &dir3.path().join("data"),
    "0.0.0.0",
    &[
      "--auth-config",
      file.to_str().unwrap(),
      "--tls-cert",
      cert.to_str().unwrap(),
      "--tls-key",
      key.to_str().unwrap(),
    ],
  );
  s3.wait_for("1 API key(s)");
  s3.settle();
  assert!(!s3.log.join("\n").contains("unencrypted"), "{:?}", s3.log);
}

/// A file that does not load stops the server from starting.
#[test]
fn a_broken_file_at_startup_is_an_error() {
  let dir = TestDir::new("auth-cli-broken");
  let file = dir.path().join("access.toml");
  std::fs::write(&file, "[proxy]\ntrusted = [\"10.0.0.1/8\"]\n").unwrap();
  let mut child = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(["serve", "--data", dir.path().join("data").to_str().unwrap()])
    .args(["--addr", "127.0.0.1:0", "--auth-config"])
    .arg(&file)
    .env_remove("MUNINN_AUTH_CONFIG")
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
  // A server that starts anyway is the failure; do not wait for it.
  let deadline = Instant::now() + Duration::from_secs(30);
  while child.try_wait().unwrap().is_none() {
    if Instant::now() > deadline {
      let _ = child.kill();
      let _ = child.wait();
      panic!("the server started with a broken access file");
    }
    std::thread::sleep(Duration::from_millis(50));
  }
  let out = child.wait_with_output().unwrap();
  assert!(!out.status.success());
  let err = text(&out.stderr);
  assert!(err.contains("bits set after the prefix"), "{err}");
}

/// A hash with a pasted invisible character is an error with a message,
/// not a crash, at startup and in `muninn auth check`.
#[test]
fn a_non_ascii_hash_is_a_clean_error() {
  let dir = TestDir::new("auth-cli-nonascii");
  let file = dir.path().join("access.toml");
  let good = entry("k", "some-key-0123456789", "read");
  let line = good.lines().find(|l| l.starts_with("sha256")).unwrap();
  let digest = &line[10..74];
  let bad = good.replace(digest, &format!("{}\u{200b}", &digest[..61]));
  std::fs::write(&file, bad).unwrap();
  let out = muninn(&["auth", "check", file.to_str().unwrap()], None);
  assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
  let err = text(&out.stderr);
  assert!(err.contains("64 hexadecimal"), "{err}");
  assert!(!err.contains("panicked"), "{err}");
  let out = muninn(
    &[
      "serve",
      "--data",
      dir.path().join("data").to_str().unwrap(),
      "--auth-config",
      file.to_str().unwrap(),
    ],
    None,
  );
  assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
  assert!(!text(&out.stderr).contains("panicked"));
}

/// `--api-key` beside an access file is warned about (that key bypasses
/// every role); the startup log says how reloads behave.
#[test]
fn an_api_key_beside_the_file_is_warned_about() {
  let dir = TestDir::new("auth-cli-both");
  let file = dir.path().join("access.toml");
  std::fs::write(&file, entry("k", "some-key-0123456789", "read")).unwrap();
  let mut s = Server::start(
    &dir.path().join("data"),
    "127.0.0.1",
    &[
      "--auth-config",
      file.to_str().unwrap(),
      "--api-key",
      "legacy-0123456789",
    ],
  );
  s.wait_for("beside the access file");
  s.wait_for("is checked for changes");
  let dir2 = TestDir::new("auth-cli-file-only");
  let mut s2 = Server::start(
    &dir2.path().join("data"),
    "127.0.0.1",
    &["--auth-config", file.to_str().unwrap()],
  );
  s2.wait_for("is checked for changes");
  s2.settle();
  assert!(!s2.log.join("\n").contains("beside the access file"));
}

/// Token requests are audited with the token's issuer and subject besides
/// its (perhaps user-editable) name.
#[test]
fn audit_lines_name_the_token_subject_and_issuer() {
  use common::jose::{self, Signer};
  let dir = TestDir::new("auth-cli-token");
  let file = dir.path().join("access.toml");
  let s = Signer::eddsa("k");
  std::fs::write(
    &file,
    format!(
      "[[oidc]]\nissuer = \"https://idp.example/\"\naudience = \"muninn\"\n\
       principal_claim = \"preferred_username\"\njwks = '{}'\n[[oidc.rule]]\n\
       claim = \"groups\"\nvalue = \"r\"\nrole = \"read\"\n",
      jose::jwks(&[&s])
    ),
  )
  .unwrap();
  let now = std::time::SystemTime::now()
    .duration_since(std::time::UNIX_EPOCH)
    .unwrap()
    .as_secs();
  let token = s.sign(&serde_json::json!({
    "iss": "https://idp.example/", "aud": "muninn", "exp": now + 300,
    "sub": "8a5f02", "preferred_username": "ann", "groups": ["r"],
  }));
  let mut srv = Server::start(
    &dir.path().join("data"),
    "127.0.0.1",
    &["--auth-config", file.to_str().unwrap()],
  );
  assert_eq!(srv.get("/v1/collections", Some(&token)), 200);
  let line = srv.wait_for("principal=\"ann\"");
  for want in [
    "kind=\"token\"",
    "subject=\"8a5f02\"",
    "issuer=\"https://idp.example/\"",
  ] {
    assert!(line.contains(want), "{line}: no {want}");
  }
  srv.settle();
  assert!(!srv.log.join("\n").contains(&token[..30]));
}

/// The keys of a provider whose certificate this machine does not trust
/// are not fetched: its tokens are refused (fail closed) and the log
/// says why. With its CA in `ca_file`, the same token is accepted.
#[test]
fn an_untrusted_provider_certificate_fails_closed_with_a_log_line() {
  use common::idp::Idp;
  use common::jose::{self, Signer};
  let dir = TestDir::new("auth-cli-untrusted");
  let ca = common::certs::Ca::new("auth-cli-untrusted");
  let leaf = ca.server(1);
  let rt = tokio::runtime::Builder::new_multi_thread()
    .worker_threads(1)
    .enable_all()
    .build()
    .unwrap();
  let idp = rt.block_on(Idp::start(&leaf.pem, &leaf.key_pem));
  let s = Signer::eddsa("k");
  let jwks_uri = format!("{}jwks/", idp.issuer());
  idp.provider(&idp.issuer(), &jwks_uri, jose::jwks(&[&s]));
  let now = std::time::SystemTime::now()
    .duration_since(std::time::UNIX_EPOCH)
    .unwrap()
    .as_secs();
  let token = s.sign(&serde_json::json!({
    "iss": idp.issuer(), "aud": "muninn", "exp": now + 300, "sub": "svc",
    "groups": ["r"],
  }));
  let ca_file = ca.write(dir.path(), "idp-ca.pem");
  for trust in [false, true] {
    let file = dir.path().join(format!("access-{trust}.toml"));
    let ca_line = if trust {
      format!("ca_file = '{}'\n", ca_file.display())
    } else {
      String::new()
    };
    std::fs::write(
      &file,
      format!(
        "[[oidc]]\nissuer = \"{}\"\naudience = \"muninn\"\n{ca_line}\
         [[oidc.rule]]\nclaim = \"groups\"\nvalue = \"r\"\nrole = \"read\"\n",
        idp.issuer()
      ),
    )
    .unwrap();
    let mut srv = Server::start(
      &dir.path().join(format!("data-{trust}")),
      "127.0.0.1",
      &["--auth-config", file.to_str().unwrap()],
    );
    let status = srv.get("/v1/collections", Some(&token));
    if trust {
      assert_eq!(status, 200);
    } else {
      assert_eq!(status, 401);
      let line = srv.wait_for("fetching the keys of");
      assert!(line.contains(&idp.issuer()), "{line}");
      assert!(
        line.contains("not signed by a CA this machine trusts"),
        "{line}"
      );
    }
  }
  drop(rt);
}
