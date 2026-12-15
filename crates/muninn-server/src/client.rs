//! A small blocking HTTP/1.1 client, over `http://` or `https://`. The
//! command-line tool uses it to ask a running server for a backup; the
//! server can use it to fetch documents from other services (an identity
//! provider's discovery document and keys, for example).
//!
//! Every request is bounded: [`HttpClient::connect_timeout`] for
//! connecting and the TLS handshake, [`HttpClient::timeout`] for the
//! whole exchange, and [`HttpClient::max_response_bytes`] for the body.
//! Each request uses a new connection (`Connection: close`). Blocking:
//! from async code, call it in `tokio::task::spawn_blocking`.
//!
//! HTTPS trusts the operating system's CA certificates (on Linux the
//! usual CA files, or `SSL_CERT_FILE` / `SSL_CERT_DIR` when set; the
//! system stores on Windows and macOS) plus the CAs of
//! [`TlsClientConfig::ca`], and sends a client certificate when one is
//! configured (mutual TLS).
//!
//! ```ignore
//! let tls = TlsClientConfig::default();
//! let doc = client::get_json(
//!   "https://idp.example/.well-known/openid-configuration",
//!   &tls,
//! )?;
//! // Several requests with the same settings: build the client once.
//! let c = HttpClient::new(tls).timeout(Some(Duration::from_secs(5)));
//! let (status, keys) = c.get_json(doc["jwks_uri"].as_str().unwrap(), &[])?;
//! ```

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use serde_json::Value;

/// TLS settings of a client.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TlsClientConfig {
  /// PEM file of CA certificates trusted in addition to the system's.
  pub(crate) ca: Option<PathBuf>,
  /// PEM file of the client certificate (chain) for mutual TLS; needs
  /// `client_key`.
  pub(crate) client_cert: Option<PathBuf>,
  /// PEM file of the client certificate's private key.
  pub(crate) client_key: Option<PathBuf>,
}

/// What went wrong with a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClientErrorKind {
  /// The URL or the client's settings (unreadable PEM files and such).
  Setup,
  /// Resolving or connecting.
  Connect,
  /// The TLS handshake, other than an untrusted certificate.
  Tls,
  /// The server's certificate is not signed by a trusted CA.
  Untrusted,
  /// The server requires a client certificate and none was sent.
  ClientCertRequired,
  /// The server refused the client certificate sent.
  ClientCertRejected,
  /// A timeout ran out.
  Timeout,
  /// Sending or receiving failed, or the response is malformed or too
  /// large.
  Protocol,
  /// The response is not JSON (or the status not 2xx, for
  /// [`get_json`]).
  Response,
}

/// A failed request: its kind and a message naming the server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ClientError {
  pub(crate) kind: ClientErrorKind,
  pub(crate) message: String,
}

impl ClientError {
  fn new(kind: ClientErrorKind, message: impl Into<String>) -> Self {
    Self {
      kind,
      message: message.into(),
    }
  }
}

impl std::fmt::Display for ClientError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(&self.message)
  }
}

impl std::error::Error for ClientError {}

/// A response: status, headers (names lowercased) and the decoded body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Response {
  pub(crate) status: u16,
  pub(crate) headers: Vec<(String, String)>,
  pub(crate) body: Vec<u8>,
}

impl Response {
  /// The first header called `name` (lowercase).
  #[allow(dead_code)]
  pub(crate) fn header(&self, name: &str) -> Option<&str> {
    self
      .headers
      .iter()
      .find(|(k, _)| k == name)
      .map(|(_, v)| v.as_str())
  }

  /// The body as JSON; an empty body is `null`.
  pub(crate) fn json(&self) -> Result<Value, String> {
    if self.body.iter().all(u8::is_ascii_whitespace) {
      return Ok(Value::Null);
    }
    serde_json::from_slice(&self.body)
      .map_err(|e| format!("response is not JSON: {e}"))
  }
}

/// Fetches `url` with `GET` and returns its JSON body, failing unless the
/// status is 2xx. Uses the defaults of [`HttpClient`] (10 s to connect,
/// 30 s in all, at most 16 MiB).
#[allow(dead_code)]
pub(crate) fn get_json(
  url: &str,
  tls: &TlsClientConfig,
) -> Result<Value, ClientError> {
  let (status, v) = HttpClient::new(tls.clone()).get_json(url, &[])?;
  if !(200..300).contains(&status) {
    return Err(ClientError::new(
      ClientErrorKind::Response,
      format!("{url}: the server answered {status}"),
    ));
  }
  Ok(v)
}

/// A blocking HTTP/1.1 client; see the module documentation. Cheap to
/// keep: its TLS configuration (with the system's CA certificates) is
/// built at the first https request and reused.
pub(crate) struct HttpClient {
  tls: TlsClientConfig,
  rustls: OnceLock<Result<Arc<rustls::ClientConfig>, ClientError>>,
  connect_timeout: Duration,
  timeout: Option<Duration>,
  max_response_bytes: usize,
}

/// Longest status line and headers of a response.
const MAX_HEAD: usize = 64 << 10;

impl HttpClient {
  /// A client with `tls` for https URLs.
  pub(crate) fn new(tls: TlsClientConfig) -> Self {
    Self {
      tls,
      rustls: OnceLock::new(),
      connect_timeout: Duration::from_secs(10),
      timeout: Some(Duration::from_secs(30)),
      max_response_bytes: 16 << 20,
    }
  }

  /// Time to connect and complete the TLS handshake. Default 10 s.
  #[allow(dead_code)]
  pub(crate) fn connect_timeout(mut self, d: Duration) -> Self {
    self.connect_timeout = d;
    self
  }

  /// Time for the whole request, from connecting to the end of the
  /// response; `None` waits as long as the server takes (a backup, say).
  /// Default 30 s.
  pub(crate) fn timeout(mut self, d: Option<Duration>) -> Self {
    self.timeout = d;
    self
  }

  /// Largest response body accepted. Default 16 MiB.
  #[allow(dead_code)]
  pub(crate) fn max_response_bytes(mut self, n: usize) -> Self {
    self.max_response_bytes = n;
    self
  }

  /// `GET url` with `headers`; returns the status and the JSON body.
  #[allow(dead_code)]
  pub(crate) fn get_json(
    &self,
    url: &str,
    headers: &[(&str, &str)],
  ) -> Result<(u16, Value), ClientError> {
    let r = self.request("GET", url, headers, None)?;
    let v = r.json().map_err(|e| {
      ClientError::new(ClientErrorKind::Response, format!("{url}: {e}"))
    })?;
    Ok((r.status, v))
  }

  /// `POST url` with `body` as JSON and `headers`; returns the status and
  /// the JSON body.
  pub(crate) fn post_json(
    &self,
    url: &str,
    body: &Value,
    headers: &[(&str, &str)],
  ) -> Result<(u16, Value), ClientError> {
    let payload = body.to_string();
    let r = self.request(
      "POST",
      url,
      headers,
      Some(("application/json", payload.as_bytes())),
    )?;
    let v = r.json().map_err(|e| {
      ClientError::new(ClientErrorKind::Response, format!("{url}: {e}"))
    })?;
    Ok((r.status, v))
  }

  /// Sends `method url` with `headers` and an optional body (content type
  /// and bytes) and reads the whole response.
  pub(crate) fn request(
    &self,
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<(&str, &[u8])>,
  ) -> Result<Response, ClientError> {
    self.request_to(method, url, headers, body, None)
  }

  /// Like [`HttpClient::request`], but the body of a 2xx response is
  /// written to `sink` as it arrives (the returned body is empty), so a
  /// large download never sits in memory. Other responses are read as
  /// usual.
  pub(crate) fn request_to(
    &self,
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<(&str, &[u8])>,
    sink: Option<&mut dyn Write>,
  ) -> Result<Response, ClientError> {
    let u = Url::parse(url)?;
    let start = Instant::now();
    let deadline = self.timeout.map(|t| start + t);
    let connect_by = start + self.connect_timeout;
    let connect_by = deadline.map_or(connect_by, |d| d.min(connect_by));
    let tcp = connect(&u, connect_by, system_resolver)?;
    let mut io = Timed {
      tcp,
      deadline: Some(connect_by),
    };
    let mut head = format!(
      "{method} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: muninn/{}\r\n\
       Accept: application/json\r\nConnection: close\r\n",
      u.target,
      u.authority,
      env!("CARGO_PKG_VERSION")
    );
    for (k, v) in headers {
      if k.contains(['\r', '\n', ':']) || v.contains(['\r', '\n']) {
        return Err(ClientError::new(
          ClientErrorKind::Setup,
          format!("header {k:?} is not valid in a request"),
        ));
      }
      head += &format!("{k}: {v}\r\n");
    }
    if let Some((ct, b)) = body {
      head += &format!("Content-Type: {ct}\r\nContent-Length: {}\r\n", b.len());
    }
    head += "\r\n";
    let fail = |e: std::io::Error| io_error(&u, e, self.timeout);
    let body = body.map_or(&[][..], |(_, b)| b);
    if u.https {
      let config = self.rustls_config()?;
      let name = rustls::pki_types::ServerName::try_from(u.host.clone())
        .map_err(|e| {
          ClientError::new(
            ClientErrorKind::Setup,
            format!("{url}: {:?} is not a valid server name: {e}", u.host),
          )
        })?;
      let conn = rustls::ClientConnection::new(config, name).map_err(|e| {
        ClientError::new(ClientErrorKind::Tls, format!("{url}: TLS setup: {e}"))
      })?;
      let mut s = rustls::StreamOwned::new(conn, io);
      while s.conn.is_handshaking() {
        if let Err(e) = s.conn.complete_io(&mut s.sock) {
          return Err(tls_error(&u, e, self.connect_timeout));
        }
      }
      s.sock.deadline = deadline;
      s.write_all(head.as_bytes()).map_err(fail)?;
      s.write_all(body).map_err(fail)?;
      s.flush().map_err(fail)?;
      let r = read_response_to(&mut s, self.max_response_bytes, sink)
        .map_err(|e| e.with_url(&u, self.timeout))?;
      // Only written: waiting for the server's answer to it could block.
      s.conn.send_close_notify();
      while s.conn.wants_write() && s.conn.write_tls(&mut s.sock).is_ok() {}
      Ok(r)
    } else {
      io.deadline = deadline;
      io.write_all(head.as_bytes()).map_err(fail)?;
      io.write_all(body).map_err(fail)?;
      read_response_to(&mut io, self.max_response_bytes, sink)
        .map_err(|e| e.with_url(&u, self.timeout))
    }
  }

  fn rustls_config(&self) -> Result<Arc<rustls::ClientConfig>, ClientError> {
    self.rustls.get_or_init(|| client_config(&self.tls)).clone()
  }
}

/// Checks that `tls` can be used (its files are readable PEM, a client
/// certificate has its key): the error a first request would give, now.
pub(crate) fn check_tls(tls: &TlsClientConfig) -> Result<(), ClientError> {
  client_config(tls).map(|_| ())
}

/// Whether `url` is `https://` and its host (without brackets), as
/// requests read it; an error for what requests refuse (user names in
/// the address, spaces and control characters, bad ports).
pub(crate) fn url_host(url: &str) -> Result<(bool, String), ClientError> {
  Url::parse(url).map(|u| (u.https, u.host))
}

/// The client TLS configuration: system CAs plus `tls.ca`, and the
/// client certificate if any.
fn client_config(
  tls: &TlsClientConfig,
) -> Result<Arc<rustls::ClientConfig>, ClientError> {
  let setup = |m: String| ClientError::new(ClientErrorKind::Setup, m);
  let mut roots = rustls::RootCertStore::empty();
  let native = rustls_native_certs::load_native_certs();
  roots.add_parsable_certificates(native.certs);
  if let Some(ca) = &tls.ca {
    roots
      .roots
      .extend(crate::tls::read_roots(ca).map_err(setup)?.roots);
  }
  if roots.is_empty() {
    let why = native
      .errors
      .first()
      .map(|e| format!(" ({e})"))
      .unwrap_or_default();
    return Err(setup(format!(
      "no trusted CA certificates: none found in the system's store{why}; \
       name a CA file (--tls-ca, or SSL_CERT_FILE)"
    )));
  }
  let builder =
    rustls::ClientConfig::builder_with_provider(crate::tls::provider())
      .with_safe_default_protocol_versions()
      .map_err(|e| setup(format!("TLS setup: {e}")))?
      .with_root_certificates(roots);
  let mut config = match (&tls.client_cert, &tls.client_key) {
    (Some(c), Some(k)) => {
      let chain = crate::tls::read_certs(c).map_err(setup)?;
      let key = crate::tls::read_key(k).map_err(setup)?;
      builder.with_client_auth_cert(chain, key).map_err(|e| {
        setup(format!(
          "client certificate {} with key {}: {e}",
          c.display(),
          k.display()
        ))
      })?
    }
    (None, None) => builder.with_no_client_auth(),
    _ => {
      return Err(setup(
        "a client certificate needs both its certificate and its key file"
          .into(),
      ));
    }
  };
  config.alpn_protocols = vec![b"http/1.1".to_vec()];
  Ok(Arc::new(config))
}

/// The parts of an `http://` or `https://` URL a request needs.
#[derive(Debug, PartialEq, Eq)]
struct Url {
  https: bool,
  /// As written in the URL, for the Host header.
  authority: String,
  /// Without brackets, for the TLS server name.
  host: String,
  port: u16,
  /// Path and query, at least "/".
  target: String,
}

impl Url {
  fn parse(url: &str) -> Result<Url, ClientError> {
    let bad = |m: &str| {
      ClientError::new(ClientErrorKind::Setup, format!("{url:?}: {m}"))
    };
    // Nothing that could end the request line or a header, or that a
    // server could read differently.
    if url.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
      return Err(bad(
        "the address contains a space, a control character or a non-ASCII \
         character (percent-encode them)",
      ));
    }
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
      (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
      (false, r)
    } else {
      return Err(bad("the address must start with http:// or https://"));
    };
    let rest = rest.split('#').next().unwrap_or("");
    let (authority, target) = match rest.find(['/', '?']) {
      Some(i) if rest[i..].starts_with('?') => {
        (&rest[..i], format!("/{}", &rest[i..]))
      }
      Some(i) => (&rest[..i], rest[i..].to_string()),
      None => (rest, "/".to_string()),
    };
    if authority.is_empty() {
      return Err(bad("no host in the address"));
    }
    if authority.contains('@') {
      return Err(bad(
        "user names and passwords in the address are not supported",
      ));
    }
    let (host, port) = if let Some(r) = authority.strip_prefix('[') {
      let (h, after) = r.split_once(']').ok_or_else(|| bad("unclosed '['"))?;
      let port = match after {
        "" => None,
        a => Some(a.strip_prefix(':').ok_or_else(|| {
          bad("only a port (\":7700\") may follow an IPv6 address")
        })?),
      };
      (h, port)
    } else {
      match authority.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
      }
    };
    if host.is_empty() {
      return Err(bad("no host in the address"));
    }
    if !authority.starts_with('[') && host.contains([':', '[', ']']) {
      return Err(bad("IPv6 addresses go in brackets, e.g. [::1]:7700"));
    }
    let port = match port {
      Some(p) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => {
        p.parse().map_err(|_| bad("not a valid port"))?
      }
      Some(_) => return Err(bad("not a valid port")),
      None if https => 443,
      None => 80,
    };
    Ok(Url {
      https,
      authority: authority.to_string(),
      host: host.to_string(),
      port,
      target,
    })
  }
}

/// Resolves a host name with the operating system's resolver.
fn system_resolver(
  host: String,
  port: u16,
) -> std::io::Result<Vec<SocketAddr>> {
  Ok((host.as_str(), port).to_socket_addrs()?.collect())
}

/// The addresses of `u`, resolved by `resolve` before `by`. The system
/// resolver has no timeout of its own, so a name is resolved on a helper
/// thread, which is abandoned (and finishes by itself) if `by` passes.
fn resolve(
  u: &Url,
  by: Instant,
  resolve: impl FnOnce(String, u16) -> std::io::Result<Vec<SocketAddr>>
  + Send
  + 'static,
) -> Result<Vec<SocketAddr>, ClientError> {
  if let Ok(ip) = u.host.parse::<std::net::IpAddr>() {
    return Ok(vec![SocketAddr::new(ip, u.port)]);
  }
  let (tx, rx) = std::sync::mpsc::channel();
  let (host, port) = (u.host.clone(), u.port);
  std::thread::Builder::new()
    .name("muninn-resolve".into())
    .spawn(move || {
      let _ = tx.send(resolve(host, port));
    })
    .map_err(|e| {
      ClientError::new(
        ClientErrorKind::Connect,
        format!("resolving {}: {e}", u.host),
      )
    })?;
  let left = by.saturating_duration_since(Instant::now());
  match rx.recv_timeout(left) {
    Ok(Ok(addrs)) => Ok(addrs),
    Ok(Err(e)) => Err(ClientError::new(
      ClientErrorKind::Connect,
      format!("resolving {}: {e}", u.host),
    )),
    Err(_) => Err(ClientError::new(
      ClientErrorKind::Timeout,
      format!("resolving {}: no answer in time", u.host),
    )),
  }
}

/// Connects to the first address of `u` that answers before `by`.
fn connect(
  u: &Url,
  by: Instant,
  resolver: impl FnOnce(String, u16) -> std::io::Result<Vec<SocketAddr>>
  + Send
  + 'static,
) -> Result<TcpStream, ClientError> {
  let fail = |m: String| {
    ClientError::new(
      ClientErrorKind::Connect,
      format!("connecting to {}: {m}", u.authority),
    )
  };
  let addrs = resolve(u, by, resolver)?;
  let mut last = None;
  for a in addrs {
    let left = by.saturating_duration_since(Instant::now());
    if left.is_zero() {
      return Err(ClientError::new(
        ClientErrorKind::Timeout,
        format!("connecting to {}: timed out", u.authority),
      ));
    }
    match TcpStream::connect_timeout(&a, left) {
      Ok(s) => {
        let _ = s.set_nodelay(true);
        return Ok(s);
      }
      Err(e) => last = Some(e),
    }
  }
  Err(match last {
    Some(e) if e.kind() == ErrorKind::TimedOut => ClientError::new(
      ClientErrorKind::Timeout,
      format!("connecting to {}: timed out", u.authority),
    ),
    Some(e) => fail(e.to_string()),
    None => fail("the name resolves to no address".into()),
  })
}

fn is_timeout(e: &std::io::Error) -> bool {
  matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock)
}

/// A TLS failure worth explaining: its kind and what it likely means.
fn tls_hint(e: &std::io::Error) -> Option<(ClientErrorKind, &'static str)> {
  use rustls::{AlertDescription as A, CertificateError as C, Error as R};
  let r = e.get_ref()?.downcast_ref::<R>()?;
  Some(match r {
    R::InvalidCertificate(C::UnknownIssuer | C::BadSignature) => (
      ClientErrorKind::Untrusted,
      "the server's certificate is not signed by a CA this machine trusts \
       (or the server does not send the intermediate certificates between \
       its certificate and that CA)",
    ),
    R::AlertReceived(A::CertificateRequired) => (
      ClientErrorKind::ClientCertRequired,
      "the server requires a client certificate",
    ),
    R::AlertReceived(
      A::BadCertificate
      | A::UnknownCA
      | A::CertificateUnknown
      | A::UnsupportedCertificate
      | A::CertificateExpired
      | A::CertificateRevoked
      | A::AccessDenied,
    ) => (
      ClientErrorKind::ClientCertRejected,
      "the server refused the client certificate (not signed by the CA it \
       requires, expired, or not usable for clients)",
    ),
    R::InvalidMessage(rustls::InvalidMessage::InvalidContentType) => (
      ClientErrorKind::Tls,
      "the server did not answer in TLS: is it serving plain http://? Try \
       an http:// address",
    ),
    _ => return None,
  })
}

fn io_error(
  u: &Url,
  e: std::io::Error,
  timeout: Option<Duration>,
) -> ClientError {
  if let Some((kind, hint)) = tls_hint(&e) {
    return ClientError::new(
      kind,
      format!("talking to {}: {e}: {hint}", u.authority),
    );
  }
  if is_timeout(&e) {
    return ClientError::new(
      ClientErrorKind::Timeout,
      format!(
        "{}: no complete answer within {:?}",
        u.authority,
        timeout.unwrap_or_default()
      ),
    );
  }
  ClientError::new(
    ClientErrorKind::Protocol,
    format!("talking to {}: {e}", u.authority),
  )
}

/// An error of the TLS handshake.
fn tls_error(u: &Url, e: std::io::Error, timeout: Duration) -> ClientError {
  if is_timeout(&e) {
    return ClientError::new(
      ClientErrorKind::Timeout,
      format!(
        "TLS handshake with {}: not done within {timeout:?}",
        u.authority
      ),
    );
  }
  if let Some((kind, hint)) = tls_hint(&e) {
    return ClientError::new(
      kind,
      format!("TLS handshake with {}: {e}: {hint}", u.authority),
    );
  }
  ClientError::new(
    ClientErrorKind::Tls,
    format!("TLS handshake with {}: {e}", u.authority),
  )
}

/// A TCP stream whose reads and writes give up at a deadline.
struct Timed {
  tcp: TcpStream,
  deadline: Option<Instant>,
}

impl Timed {
  /// The time left, as a socket timeout (`None`: no deadline).
  fn left(&self) -> std::io::Result<Option<Duration>> {
    let Some(d) = self.deadline else {
      return Ok(None);
    };
    let left = d.saturating_duration_since(Instant::now());
    if left.is_zero() {
      return Err(ErrorKind::TimedOut.into());
    }
    Ok(Some(left))
  }
}

impl Read for Timed {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    self.tcp.set_read_timeout(self.left()?)?;
    self.tcp.read(buf)
  }
}

impl Write for Timed {
  fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
    self.tcp.set_write_timeout(self.left()?)?;
    self.tcp.write(buf)
  }

  fn flush(&mut self) -> std::io::Result<()> {
    self.tcp.flush()
  }
}

/// A failure while reading a response.
#[derive(Debug)]
enum ReadError {
  Io(std::io::Error),
  Malformed(String),
  TooLarge(usize),
}

impl ReadError {
  fn with_url(self, u: &Url, timeout: Option<Duration>) -> ClientError {
    match self {
      ReadError::Io(e) => io_error(u, e, timeout),
      ReadError::Malformed(m) => ClientError::new(
        ClientErrorKind::Protocol,
        format!("{}: {m}", u.authority),
      ),
      ReadError::TooLarge(n) => ClientError::new(
        ClientErrorKind::Protocol,
        format!("{}: the response is larger than {n} bytes", u.authority),
      ),
    }
  }
}

/// How the body of a response ends.
enum Framing {
  Length(usize),
  Chunked,
  Close,
}

/// Reads one response from `r`: the head, then the body by its
/// `Content-Length`, chunked, or up to the end of the stream. At most
/// `max_body` body bytes.
#[cfg(test)]
fn read_response(
  r: &mut impl Read,
  max_body: usize,
) -> Result<Response, ReadError> {
  read_response_to(r, max_body, None)
}

/// [`read_response`], writing the body of a 2xx response to `sink` (if
/// given) as it arrives instead of returning it.
fn read_response_to(
  r: &mut impl Read,
  max_body: usize,
  mut sink: Option<&mut dyn Write>,
) -> Result<Response, ReadError> {
  let mut buf: Vec<u8> = Vec::new();
  let mut chunk = vec![0u8; 64 << 10];
  // A clean end of the stream (not a TLS stream cut without close_notify).
  let mut eof = false;
  let mut fill = |buf: &mut Vec<u8>, eof: &mut bool| -> Result<(), ReadError> {
    loop {
      match r.read(&mut chunk) {
        Ok(0) => {
          *eof = true;
          return Ok(());
        }
        Ok(n) => {
          buf.extend_from_slice(&chunk[..n]);
          return Ok(());
        }
        Err(e) if e.kind() == ErrorKind::Interrupted => {}
        Err(e) => return Err(ReadError::Io(e)),
      }
    }
  };
  // The head, skipping interim (1xx) responses.
  let (status, headers, mut body) = loop {
    let end = loop {
      let found = buf.windows(4).position(|w| w == b"\r\n\r\n");
      if found.unwrap_or(buf.len()) > MAX_HEAD {
        return Err(ReadError::Malformed(
          "the response headers are too long".into(),
        ));
      }
      if let Some(i) = found {
        break i;
      }
      if eof {
        return Err(ReadError::Malformed(
          "the connection closed before a complete response".into(),
        ));
      }
      fill(&mut buf, &mut eof)?;
    };
    let head = String::from_utf8_lossy(&buf[..end]).into_owned();
    let rest = buf[end + 4..].to_vec();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
      .next()
      .filter(|l| l.starts_with("HTTP/1."))
      .and_then(|l| l.split(' ').nth(1))
      .and_then(|c| c.parse().ok())
      .ok_or_else(|| {
        ReadError::Malformed("malformed HTTP status line".into())
      })?;
    let headers: Vec<(String, String)> = lines
      .filter_map(|l| l.split_once(':'))
      .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
      .collect();
    buf = rest;
    if (100..200).contains(&status) && status != 101 {
      continue;
    }
    break (status, headers, buf);
  };
  let get = |name: &str| {
    headers
      .iter()
      .find(|(k, _)| k == name)
      .map(|(_, v)| v.as_str())
  };
  let framing = if status == 204 || status == 304 {
    Framing::Length(0)
  } else if get("transfer-encoding")
    .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
  {
    Framing::Chunked
  } else if let Some(v) = get("content-length") {
    let n = v
      .parse::<usize>()
      .map_err(|_| ReadError::Malformed(format!("bad Content-Length {v:?}")))?;
    if n > max_body {
      return Err(ReadError::TooLarge(max_body));
    }
    Framing::Length(n)
  } else {
    Framing::Close
  };
  if !(200..300).contains(&status) {
    sink = None;
  }
  let put = |sink: &mut dyn Write, b: &[u8]| -> Result<(), ReadError> {
    sink.write_all(b).map_err(ReadError::Io)
  };
  let body = match (framing, sink) {
    (Framing::Length(n), Some(w)) => {
      body.truncate(n);
      let mut done = body.len();
      put(w, &body)?;
      body.clear();
      while done < n {
        if eof {
          return Err(ReadError::Malformed(format!(
            "the connection closed after {done} of {n} body bytes"
          )));
        }
        fill(&mut body, &mut eof)?;
        let take = body.len().min(n - done);
        put(w, &body[..take])?;
        done += take;
        body.clear();
      }
      Vec::new()
    }
    (Framing::Close, Some(w)) => {
      let mut done = body.len();
      put(w, &body)?;
      body.clear();
      while !eof {
        fill(&mut body, &mut eof)?;
        done += body.len();
        if done > max_body {
          return Err(ReadError::TooLarge(max_body));
        }
        put(w, &body)?;
        body.clear();
      }
      Vec::new()
    }
    (Framing::Length(n), None) => {
      while body.len() < n {
        if eof {
          return Err(ReadError::Malformed(format!(
            "the connection closed after {} of {n} body bytes",
            body.len()
          )));
        }
        fill(&mut body, &mut eof)?;
      }
      body.truncate(n);
      body
    }
    (Framing::Close, None) => {
      while !eof {
        if body.len() > max_body {
          return Err(ReadError::TooLarge(max_body));
        }
        fill(&mut body, &mut eof)?;
      }
      if body.len() > max_body {
        return Err(ReadError::TooLarge(max_body));
      }
      body
    }
    (Framing::Chunked, w) => {
      // The framing may add a little to the body: an eighth and 64 KiB.
      let max_wire = max_body
        .saturating_add(max_body / 8)
        .saturating_add(64 << 10);
      let mut wire = body.len();
      let mut d = Dechunk::default();
      loop {
        if wire > max_wire {
          return Err(ReadError::TooLarge(max_body));
        }
        if let Some(out) = d.feed(&mut body, max_body)? {
          // Chunked bodies are decoded whole (bounded by max_body), then
          // written.
          break match w {
            Some(w) => {
              put(w, &out)?;
              Vec::new()
            }
            None => out,
          };
        }
        if eof {
          return Err(ReadError::Malformed("truncated chunked body".into()));
        }
        let before = body.len();
        fill(&mut body, &mut eof)?;
        wire += body.len() - before;
      }
    }
  };
  Ok(Response {
    status,
    headers,
    body,
  })
}

/// Longest chunk-size line, extensions included.
const MAX_CHUNK_LINE: usize = 64;

/// Incremental decoder of a `Transfer-Encoding: chunked` body. It
/// consumes (drains) what it decodes, so the undecoded rest stays small.
#[derive(Default)]
struct Dechunk {
  /// Bytes of chunk data still to come in the current chunk.
  data_left: usize,
  /// Whether the CRLF after a chunk's data is next.
  crlf_next: bool,
  out: Vec<u8>,
}

impl Dechunk {
  /// Decodes and removes what the front of `raw` completes; returns the
  /// body once the last chunk has arrived.
  fn feed(
    &mut self,
    raw: &mut Vec<u8>,
    max_body: usize,
  ) -> Result<Option<Vec<u8>>, ReadError> {
    let bad = |m: &str| ReadError::Malformed(format!("chunked body: {m}"));
    let mut pos = 0;
    let r = loop {
      let b = &raw[pos..];
      if self.data_left > 0 {
        let n = self.data_left.min(b.len());
        if n == 0 {
          break Ok(None);
        }
        self.out.extend_from_slice(&b[..n]);
        self.data_left -= n;
        pos += n;
        continue;
      }
      if self.crlf_next {
        if b.len() < 2 {
          break Ok(None);
        }
        if &b[..2] != b"\r\n" {
          break Err(bad("chunk data not followed by CRLF"));
        }
        self.crlf_next = false;
        pos += 2;
        continue;
      }
      let window = &b[..b.len().min(MAX_CHUNK_LINE + 2)];
      let Some(eol) = window.windows(2).position(|w| w == b"\r\n") else {
        if b.len() >= MAX_CHUNK_LINE + 2 {
          break Err(bad("chunk-size line too long"));
        }
        break Ok(None);
      };
      let line = &b[..eol];
      let digits = line.split(|&c| c == b';').next().unwrap_or(&[]);
      let digits = digits.trim_ascii();
      if digits.is_empty()
        || digits.len() > 15
        || !digits.iter().all(u8::is_ascii_hexdigit)
      {
        break Err(bad("malformed chunk size"));
      }
      let size = digits.iter().fold(0usize, |n, &c| {
        (n << 4) | (c as char).to_digit(16).unwrap_or(0) as usize
      });
      pos += eol + 2;
      if size == 0 {
        // Trailers are not used; the body is complete.
        break Ok(Some(std::mem::take(&mut self.out)));
      }
      if self.out.len().saturating_add(size) > max_body {
        break Err(ReadError::TooLarge(max_body));
      }
      self.data_left = size;
      self.crlf_next = true;
    };
    raw.drain(..pos);
    r
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn parse(resp: &[u8], max: usize) -> Result<Response, ReadError> {
    read_response(&mut &resp[..], max)
  }

  /// A 2xx body goes to the sink as it arrives, in every framing; other
  /// responses keep theirs.
  #[test]
  fn bodies_stream_to_a_sink() {
    let cases: [&[u8]; 3] = [
      b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello",
      b"HTTP/1.1 200 OK\r\n\r\nhello",
      b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
        3\r\nhel\r\n2\r\nlo\r\n0\r\n\r\n",
    ];
    for c in cases {
      let mut sink = Vec::new();
      let r = read_response_to(&mut &c[..], 100, Some(&mut sink)).unwrap();
      assert_eq!((r.status, r.body.len()), (200, 0));
      assert_eq!(sink, b"hello");
    }
    let mut sink = Vec::new();
    let resp = b"HTTP/1.1 302 Found\r\nContent-Length: 3\r\n\r\nabc";
    let r = read_response_to(&mut &resp[..], 100, Some(&mut sink)).unwrap();
    assert_eq!(
      (r.status, r.body.as_slice(), sink.len()),
      (302, &b"abc"[..], 0)
    );
    let short = b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nhello";
    assert!(read_response_to(&mut &short[..], 100, Some(&mut sink)).is_err());
    let big = b"HTTP/1.1 200 OK\r\n\r\nhello";
    assert!(read_response_to(&mut &big[..], 3, Some(&mut Vec::new())).is_err());
  }

  #[test]
  fn parses_plain_and_chunked_responses() {
    let plain = b"HTTP/1.1 200 OK\r\ncontent-length: 8\r\n\r\n{\"a\": 1}";
    let r = parse(plain, 100).unwrap();
    assert_eq!(r.status, 200);
    assert_eq!(r.json().unwrap(), serde_json::json!({"a": 1}));
    assert_eq!(r.header("content-length"), Some("8"));
    let chunked =
      b"HTTP/1.1 403 Forbidden\r\nTransfer-Encoding: chunked\r\n\r\n\
      4\r\n{\"a\"\r\n4\r\n: 2}\r\n0\r\n\r\n";
    let r = parse(chunked, 100).unwrap();
    assert_eq!(r.status, 403);
    assert_eq!(r.json().unwrap(), serde_json::json!({"a": 2}));
    // Interim responses are skipped; a body may end with the stream.
    let r = parse(
      b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n\r\n[1]",
      100,
    )
    .unwrap();
    assert_eq!((r.status, r.body.as_slice()), (200, &b"[1]"[..]));
    assert!(parse(b"HTTP/1.1 200 OK\r\n", 100).is_err());
    assert!(
      parse(b"HTTP/1.1 200 OK\r\ncontent-length: 9\r\n\r\nab", 100).is_err()
    );
    assert!(parse(b"HTTP/1.1 200 OK\r\n\r\n5\r\nab", 100).is_ok());
    let chunked = |body: &str| {
      let r =
        format!("HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n{body}");
      parse(r.as_bytes(), 1000).map(|r| r.body)
    };
    assert_eq!(chunked("2;a=b\r\nok\r\n0\r\n\r\n").unwrap(), b"ok");
    for bad in [
      "+2\r\nok\r\n0\r\n\r\n",
      "2\r\nokXX0\r\n\r\n",
      "-1\r\n",
      "\r\nok",
      "ffffffffffffffffff\r\n",
    ] {
      assert!(
        matches!(chunked(bad), Err(ReadError::Malformed(_))),
        "{bad:?}"
      );
    }
    let long = format!("2;{}\r\nok\r\n0\r\n\r\n", "e".repeat(70));
    assert!(matches!(chunked(&long), Err(ReadError::Malformed(_))));
    assert!(
      parse(
        b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n5\r\nab",
        100
      )
      .is_err()
    );
  }

  #[test]
  fn bounds_the_response_size() {
    let big = b"HTTP/1.1 200 OK\r\ncontent-length: 11\r\n\r\n01234567890";
    assert!(matches!(parse(big, 10), Err(ReadError::TooLarge(10))));
    assert!(parse(big, 11).is_ok());
    let close = b"HTTP/1.1 200 OK\r\n\r\n01234567890";
    assert!(matches!(parse(close, 10), Err(ReadError::TooLarge(10))));
    let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
      6\r\n012345\r\n6\r\n678901\r\n0\r\n\r\n";
    assert!(matches!(parse(chunked, 10), Err(ReadError::TooLarge(10))));
    assert_eq!(parse(chunked, 12).unwrap().body, b"012345678901");
    // Framing counts too: a body of many tiny chunks.
    let mut tiny =
      b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    for _ in 0..40_000 {
      tiny.extend_from_slice(b"1;ext=padding-padding-padding\r\nx\r\n");
    }
    tiny.extend_from_slice(b"0\r\n\r\n");
    assert!(matches!(
      parse(&tiny, 100_000),
      Err(ReadError::TooLarge(100_000))
    ));
    assert_eq!(parse(&tiny, 4 << 20).unwrap().body.len(), 40_000);
    let head =
      format!("HTTP/1.1 200 OK\r\nx: {}\r\n\r\n", "a".repeat(MAX_HEAD));
    assert!(matches!(
      parse(head.as_bytes(), 10),
      Err(ReadError::Malformed(_))
    ));
  }

  #[test]
  fn parses_urls() {
    let u = Url::parse("https://[::1]:8443/base?x=1#frag").unwrap();
    assert_eq!(
      u,
      Url {
        https: true,
        authority: "[::1]:8443".into(),
        host: "::1".into(),
        port: 8443,
        target: "/base?x=1".into(),
      }
    );
    let u = Url::parse("http://example.com?q").unwrap();
    assert_eq!((u.port, u.target.as_str()), (80, "/?q"));
    assert_eq!(Url::parse("https://example.com").unwrap().port, 443);
    assert_eq!(Url::parse("http://[::1]/").unwrap().port, 80);
    for bad in [
      "ftp://x",
      "http://",
      "https://u:p@x/",
      "https://user@example.com/",
      "http://a b/",
      "http://x/a b",
      "http://x/\r\nHost: y",
      "http://x/\u{e9}",
      "http://x/\u{7f}",
      "http://[::1]x/",
      "http://[::1]:/",
      "http://[::1]:+80/",
      "http://x:+80/",
      "http://::1/",
      "http://x:port/",
      "x",
    ] {
      let e = Url::parse(bad).unwrap_err();
      assert_eq!(e.kind, ClientErrorKind::Setup, "{bad}");
    }
  }

  use crate::tls::test_pki::{Pki, pki};

  /// A muninn server on 127.0.0.1 with `tls`, running until dropped.
  struct Server {
    addr: std::net::SocketAddr,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    rt: Option<tokio::runtime::Runtime>,
    dir: PathBuf,
  }

  impl Drop for Server {
    /// Stops the server and closes its database before removing it.
    fn drop(&mut self) {
      drop(self.stop.take());
      if let Some(rt) = self.rt.take() {
        rt.shutdown_timeout(Duration::from_secs(5));
      }
      let _ = std::fs::remove_dir_all(&self.dir);
    }
  }

  fn server(
    name: &str,
    tls: impl FnOnce(&Pki) -> crate::TlsConfig,
  ) -> (Server, Pki) {
    let dir = std::env::temp_dir()
      .join(format!("muninn-client-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pki = pki(&dir);
    let db = Arc::new(
      muninn::Database::open(dir.join("data"), muninn::Options::default())
        .unwrap(),
    );
    let cfg = crate::ServerConfig::default().tls(Some(tls(&pki)));
    let rt = tokio::runtime::Builder::new_multi_thread()
      .worker_threads(1)
      .enable_all()
      .build()
      .unwrap();
    let listener = rt
      .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
      .unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, rx) = tokio::sync::oneshot::channel::<()>();
    rt.spawn(crate::serve(
      listener,
      crate::AppState::new(db, cfg),
      async {
        let _ = rx.await;
      },
      std::future::pending(),
    ));
    let s = Server {
      addr,
      stop: Some(stop),
      rt: Some(rt),
      dir,
    };
    (s, pki)
  }

  #[test]
  fn fetches_json_over_https() {
    let (s, pki) = server("https", |p| crate::TlsConfig::new(&p.cert, &p.key));
    let tls = TlsClientConfig {
      ca: Some(pki.ca.clone()),
      ..Default::default()
    };
    for host in ["127.0.0.1", "localhost"] {
      let url = format!("https://{host}:{}/v1/health", s.addr.port());
      let v = get_json(&url, &tls).unwrap();
      assert_eq!(v["status"], "ok", "{v}");
    }
    let base = format!("https://127.0.0.1:{}", s.addr.port());
    // Not 2xx.
    let e = get_json(&format!("{base}/v1/nope"), &tls).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Response, "{e}");
    assert!(e.message.contains("404"), "{e}");
    // One client, several requests; a size limit.
    let c = HttpClient::new(tls.clone());
    for _ in 0..3 {
      let (status, _) = c.get_json(&format!("{base}/v1/health"), &[]).unwrap();
      assert_eq!(status, 200);
    }
    let c = HttpClient::new(tls).max_response_bytes(10);
    let e = c.get_json(&format!("{base}/v1/health"), &[]).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Protocol, "{e}");
    assert!(e.message.contains("larger than 10 bytes"), "{e}");
    // Without the CA the certificate is not trusted.
    let e = get_json(&format!("{base}/v1/health"), &TlsClientConfig::default())
      .unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Untrusted, "{e}");
    // A CA file that is not one.
    let bad = TlsClientConfig {
      ca: Some(pki.key.clone()),
      ..Default::default()
    };
    let e = get_json(&format!("{base}/v1/health"), &bad).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Setup, "{e}");
  }

  #[test]
  fn presents_a_client_certificate() {
    let (s, pki) = server("mtls", |p| {
      crate::TlsConfig::new(&p.cert, &p.key).client_ca(Some(p.ca.clone()))
    });
    let url = format!("https://127.0.0.1:{}/v1/health", s.addr.port());
    let mut tls = TlsClientConfig {
      ca: Some(pki.ca.clone()),
      ..Default::default()
    };
    let e = get_json(&url, &tls).expect_err("served without a certificate");
    assert_eq!(e.kind, ClientErrorKind::ClientCertRequired, "{e}");
    assert!(e.message.contains("requires a client certificate"), "{e}");
    tls.client_cert = Some(pki.client_cert.clone());
    let e = get_json(&url, &tls).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Setup, "a certificate without key");
    tls.client_key = Some(pki.client_key.clone());
    assert_eq!(get_json(&url, &tls).unwrap()["status"], "ok");
    // A certificate from another CA.
    let other = s.dir.join("other");
    std::fs::create_dir_all(&other).unwrap();
    let stranger = crate::tls::test_pki::pki(&other);
    tls.client_cert = Some(stranger.client_cert);
    tls.client_key = Some(stranger.client_key);
    let e = get_json(&url, &tls).expect_err("served a stranger");
    assert_eq!(e.kind, ClientErrorKind::ClientCertRejected, "{e}");
  }

  /// An https request to a plain HTTP server says what is likely wrong.
  #[test]
  fn https_to_a_plain_server_suggests_http() {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let answer = std::thread::spawn(move || {
      let (mut c, _) = l.accept().unwrap();
      let mut buf = [0u8; 1024];
      let _ = c.read(&mut buf);
      let _ = c.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n");
    });
    let e = HttpClient::new(TlsClientConfig::default())
      .get_json(&format!("https://{addr}/"), &[])
      .unwrap_err();
    assert!(e.message.contains("plain http://"), "{e}");
    answer.join().unwrap();
  }

  /// A name that takes too long to resolve gives up at the deadline.
  #[test]
  fn name_resolution_is_bounded() {
    let u = Url::parse("http://slow.example:7700/").unwrap();
    let t = Instant::now();
    let slow = |_: String, _: u16| {
      std::thread::sleep(Duration::from_secs(3));
      Ok(Vec::new())
    };
    let e = connect(&u, t + Duration::from_millis(200), slow).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Timeout, "{e}");
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
    // Addresses skip the resolver.
    let u = Url::parse("http://127.0.0.1:9/").unwrap();
    let never = |_: String, _: u16| -> std::io::Result<Vec<SocketAddr>> {
      panic!("resolved an address")
    };
    let _ = connect(&u, Instant::now() + Duration::from_secs(1), never);
  }

  /// A server that accepts and never answers: the request gives up at
  /// its timeout, over http and in the TLS handshake.
  #[test]
  fn gives_up_at_the_timeouts() {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    // Holds every connection for 5 s, then closes them all.
    l.set_nonblocking(true).unwrap();
    let held = std::thread::spawn(move || {
      let end = Instant::now() + Duration::from_secs(5);
      let mut conns = Vec::new();
      while Instant::now() < end {
        if let Ok(c) = l.accept() {
          conns.push(c);
        }
        std::thread::sleep(Duration::from_millis(10));
      }
    });
    let c = HttpClient::new(TlsClientConfig::default())
      .timeout(Some(Duration::from_millis(300)));
    let t = Instant::now();
    let e = c.get_json(&format!("http://{addr}/"), &[]).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Timeout, "{e}");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    let c = HttpClient::new(TlsClientConfig::default())
      .connect_timeout(Duration::from_millis(300))
      .timeout(None);
    let t = Instant::now();
    let e = c.get_json(&format!("https://{addr}/"), &[]).unwrap_err();
    assert_eq!(e.kind, ClientErrorKind::Timeout, "{e}");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    held.join().unwrap();
  }
}
