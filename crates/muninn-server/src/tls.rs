//! HTTPS for the server: loading the certificate and key, reloading them
//! while the server runs, client certificates (mutual TLS), the handshake
//! of each connection, and a readable answer to plain HTTP sent to an
//! HTTPS port. Also the PEM reading the command-line client shares.
//!
//! The certificate, key and client CA files are read again every
//! [`TlsConfig::reload_interval`] and, on Unix, on SIGHUP. A change is
//! installed only if the new files make a working configuration (a key
//! that matches the certificate, parseable PEM); otherwise the error is
//! logged and the previous certificate stays in use, so a renewal that
//! went wrong, or a file caught half written, never takes the server
//! down. New connections get the new certificate; open ones keep theirs,
//! except when the client CA changed: connections accepted under the
//! previous client CA are then closed after their current request, so
//! replacing the client CA locks out the clients it no longer signs.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use tokio::io::AsyncWriteExt;
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

use crate::linger::LingerStream;

/// HTTPS settings of the server ([`crate::ServerConfig::tls`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TlsConfig {
  /// PEM file with the server's certificate, followed by the intermediate
  /// certificates clients need to verify it (a "full chain" file).
  pub cert: PathBuf,
  /// PEM file with the certificate's private key (PKCS#8, or PKCS#1 for
  /// RSA, or SEC1 for EC keys).
  pub key: PathBuf,
  /// PEM file with one or more CA certificates. When set, every client
  /// must present a certificate signed by one of them (mutual TLS);
  /// connections without one fail in the handshake.
  pub client_ca: Option<PathBuf>,
  /// How often the three files are checked for changes. Zero turns the
  /// checks off (on Unix, SIGHUP still reloads). Default 5 s.
  pub reload_interval: Duration,
  /// Time a client has to start and complete the TLS handshake after it
  /// connects; then it is disconnected. Default 10 s.
  pub handshake_timeout: Duration,
}

impl TlsConfig {
  /// Serves the certificate (chain) in the PEM file `cert` with the
  /// private key in the PEM file `key`, without client certificates.
  pub fn new(cert: impl Into<PathBuf>, key: impl Into<PathBuf>) -> Self {
    Self {
      cert: cert.into(),
      key: key.into(),
      client_ca: None,
      reload_interval: Duration::from_secs(5),
      handshake_timeout: Duration::from_secs(10),
    }
  }

  /// Sets [`TlsConfig::client_ca`].
  pub fn client_ca(mut self, path: Option<PathBuf>) -> Self {
    self.client_ca = path;
    self
  }

  /// Sets [`TlsConfig::reload_interval`].
  pub fn reload_interval(mut self, d: Duration) -> Self {
    self.reload_interval = d;
    self
  }

  /// Sets [`TlsConfig::handshake_timeout`].
  pub fn handshake_timeout(mut self, d: Duration) -> Self {
    self.handshake_timeout = d;
    self
  }
}

/// The crypto provider of every TLS configuration made here, passed
/// explicitly so that a process-wide default (or another provider some
/// other crate enables) does not matter.
pub(crate) fn provider() -> Arc<rustls::crypto::CryptoProvider> {
  Arc::new(rustls::crypto::ring::default_provider())
}

/// The certificates in PEM `bytes` read from `path` (for messages).
pub(crate) fn parse_certs(
  bytes: &[u8],
  path: &Path,
) -> Result<Vec<CertificateDer<'static>>, String> {
  let certs = CertificateDer::pem_slice_iter(bytes)
    .collect::<Result<Vec<_>, _>>()
    .map_err(|e| format!("{}: not a valid PEM file: {e}", path.display()))?;
  if certs.is_empty() {
    return Err(format!(
      "{}: no certificate in it (expected \"-----BEGIN CERTIFICATE-----\")",
      path.display()
    ));
  }
  Ok(certs)
}

/// The private key in PEM `bytes` read from `path` (for messages).
pub(crate) fn parse_key(
  bytes: &[u8],
  path: &Path,
) -> Result<PrivateKeyDer<'static>, String> {
  PrivateKeyDer::from_pem_slice(bytes).map_err(|e| match e {
    rustls::pki_types::pem::Error::NoItemsFound => format!(
      "{}: no private key in it (expected a PEM block labelled PRIVATE \
       KEY, RSA PRIVATE KEY or EC PRIVATE KEY)",
      path.display()
    ),
    e => format!("{}: not a valid PEM key file: {e}", path.display()),
  })
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
  std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))
}

/// Reads the certificates of the PEM file `path`.
pub(crate) fn read_certs(
  path: &Path,
) -> Result<Vec<CertificateDer<'static>>, String> {
  parse_certs(&read(path)?, path)
}

/// Reads the private key of the PEM file `path`.
pub(crate) fn read_key(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
  parse_key(&read(path)?, path)
}

/// A root store holding every certificate of the PEM file `path`.
pub(crate) fn read_roots(path: &Path) -> Result<rustls::RootCertStore, String> {
  let mut roots = rustls::RootCertStore::empty();
  for c in read_certs(path)? {
    roots.add(c).map_err(|e| {
      format!("{}: unusable CA certificate: {e}", path.display())
    })?;
  }
  Ok(roots)
}

/// SHA-256 of `der` as colon-separated hex, the form browsers and
/// `openssl x509 -fingerprint -sha256` show.
pub(crate) fn fingerprint(der: &[u8]) -> String {
  let d = ring::digest::digest(&ring::digest::SHA256, der);
  let hex: Vec<String> =
    d.as_ref().iter().map(|b| format!("{b:02X}")).collect();
  hex.join(":")
}

/// The contents of the configured files.
struct Files {
  cert: Vec<u8>,
  key: Vec<u8>,
  client_ca: Option<Vec<u8>>,
}

impl Files {
  fn read(cfg: &TlsConfig) -> Result<Files, String> {
    Ok(Files {
      cert: read(&cfg.cert)?,
      key: read(&cfg.key)?,
      client_ca: cfg.client_ca.as_deref().map(read).transpose()?,
    })
  }

  /// A digest of the client CA file, if one is configured.
  fn ca_digest(&self) -> Option<[u8; 32]> {
    self.client_ca.as_ref().map(|b| {
      let mut out = [0u8; 32];
      out.copy_from_slice(
        ring::digest::digest(&ring::digest::SHA256, b).as_ref(),
      );
      out
    })
  }

  /// A digest of all three, to notice changes without keeping a copy of
  /// the private key.
  fn digest(&self) -> [u8; 32] {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let empty = Vec::new();
    for part in [
      &self.cert,
      &self.key,
      self.client_ca.as_ref().unwrap_or(&empty),
    ] {
      ctx.update(&(part.len() as u64).to_le_bytes());
      ctx.update(part);
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(ctx.finish().as_ref());
    out
  }

  /// The server configuration these files make, the fingerprint of the
  /// certificate, and those of the client CA certificates (if any).
  fn build(&self, cfg: &TlsConfig) -> Result<Built, String> {
    let chain = parse_certs(&self.cert, &cfg.cert)?;
    let key = parse_key(&self.key, &cfg.key)?;
    let fp = fingerprint(&chain[0]);
    let provider = provider();
    let builder = rustls::ServerConfig::builder_with_provider(provider.clone())
      .with_safe_default_protocol_versions()
      .map_err(|e| format!("TLS setup: {e}"))?;
    let mut ca_fps = Vec::new();
    let builder = match (&self.client_ca, &cfg.client_ca) {
      (Some(bytes), Some(path)) => {
        let mut roots = rustls::RootCertStore::empty();
        for c in parse_certs(bytes, path)? {
          ca_fps.push(fingerprint(&c));
          roots.add(c).map_err(|e| {
            format!("{}: unusable CA certificate: {e}", path.display())
          })?;
        }
        let verifier = WebPkiClientVerifier::builder_with_provider(
          Arc::new(roots),
          provider,
        )
        .build()
        .map_err(|e| format!("{}: {e}", path.display()))?;
        builder.with_client_cert_verifier(verifier)
      }
      (None, None) => builder.with_no_client_auth(),
      // Never without client certificates when a client CA is configured.
      _ => {
        return Err(
          "internal error: the client CA file and its contents disagree".into(),
        );
      }
    };
    let mut config = builder.with_single_cert(chain, key).map_err(|e| {
      format!("{} with key {}: {e}", cfg.cert.display(), cfg.key.display())
    })?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Built { config, fp, ca_fps })
  }
}

/// What [`Files::build`] makes.
struct Built {
  config: rustls::ServerConfig,
  /// SHA-256 of the server certificate.
  fp: String,
  /// SHA-256 of each client CA certificate (empty without client CA).
  ca_fps: Vec<String>,
}

/// The configuration new connections get, and the client CA generation
/// it belongs to.
struct Current {
  config: Arc<rustls::ServerConfig>,
  generation: u64,
}

/// What the last (re)load attempt saw.
struct Last {
  /// Digest of the files, or the error reading them.
  files: Result<[u8; 32], String>,
  /// Digest of the client CA in use.
  ca: Option<[u8; 32]>,
  /// Why the files seen last are not in use, if they are not.
  error: Option<String>,
}

/// The outcome of [`Tls::reload`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reload {
  /// The files are as at the last attempt; nothing was done.
  Unchanged,
  /// A new configuration is in use.
  Reloaded,
  /// The files do not work (changed or not since the last attempt); the
  /// previous configuration stays.
  Failed,
}

/// The server's TLS state: the configuration new connections use, the
/// client CA generation, and what the files held at the last (re)load.
///
/// The generation goes up whenever a reload installs a different client
/// CA. Each connection remembers the generation it was accepted under
/// and is closed (after its current request) once the generation moves
/// on, so replacing the client CA locks out clients whose certificates
/// it no longer signs, also on connections they keep open.
pub(crate) struct Tls {
  cfg: TlsConfig,
  current: RwLock<Current>,
  generation: tokio::sync::watch::Sender<u64>,
  last: Mutex<Last>,
}

impl Tls {
  /// Fails, with a message naming the file at fault, unless the files of
  /// `cfg` make a working configuration.
  pub(crate) fn check(cfg: &TlsConfig) -> Result<(), String> {
    Files::read(cfg)?.build(cfg).map(|_| ())
  }

  /// Reads the files and builds the configuration; fails with a message
  /// naming the file at fault.
  pub(crate) fn load(cfg: TlsConfig) -> Result<Tls, String> {
    let files = Files::read(&cfg)?;
    let built = files.build(&cfg)?;
    tracing::info!(
      "TLS certificate {} (SHA-256 {}){}",
      cfg.cert.display(),
      built.fp,
      match &cfg.client_ca {
        Some(ca) => format!(
          "; client certificates signed by {} (SHA-256 {}) required",
          ca.display(),
          built.ca_fps.join(", ")
        ),
        None => String::new(),
      }
    );
    Ok(Tls {
      current: RwLock::new(Current {
        config: Arc::new(built.config),
        generation: 0,
      }),
      generation: tokio::sync::watch::Sender::new(0),
      last: Mutex::new(Last {
        files: Ok(files.digest()),
        ca: files.ca_digest(),
        error: None,
      }),
      cfg,
    })
  }

  /// An acceptor with the current configuration, and the client CA
  /// generation it belongs to.
  pub(crate) fn acceptor(&self) -> (TlsAcceptor, u64) {
    let cur = self.current.read().unwrap_or_else(|e| e.into_inner());
    (TlsAcceptor::from(cur.config.clone()), cur.generation)
  }

  /// Completes once the client CA generation is no longer `generation`
  /// (never, if the server stops first).
  pub(crate) fn superseded(
    &self,
    generation: u64,
  ) -> impl std::future::Future<Output = ()> + Send + 'static {
    let mut rx = self.generation.subscribe();
    async move {
      if rx.wait_for(|g| *g != generation).await.is_err() {
        std::future::pending::<()>().await;
      }
    }
  }

  pub(crate) fn handshake_timeout(&self) -> Duration {
    self.cfg.handshake_timeout
  }

  /// Reads the files again and installs what they hold if they changed
  /// since the last attempt (or `force`) and make a working
  /// configuration. Logs the outcome; files that do not work are logged
  /// as an error at every call until they are fixed. Blocking (file I/O).
  pub(crate) fn reload(&self, force: bool) -> Reload {
    let files = Files::read(&self.cfg);
    let seen = files.as_ref().map(Files::digest).map_err(Clone::clone);
    let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
    if !force && last.files == seen {
      return match &last.error {
        None => Reload::Unchanged,
        Some(e) => {
          tracing::error!(
            "TLS files still not usable, the previous certificate and \
             client CA stay in use: {e}"
          );
          Reload::Failed
        }
      };
    }
    last.files = seen;
    let built = files.and_then(|f| {
      let b = f.build(&self.cfg)?;
      Ok((b, f.ca_digest()))
    });
    match built {
      Ok((b, ca)) => {
        let ca_changed = ca != last.ca;
        let generation = {
          let mut cur = self.current.write().unwrap_or_else(|e| e.into_inner());
          cur.config = Arc::new(b.config);
          if ca_changed {
            cur.generation += 1;
          }
          cur.generation
        };
        last.ca = ca;
        last.error = None;
        tracing::info!(
          "TLS certificate reloaded from {} (SHA-256 {}); new connections \
           use it",
          self.cfg.cert.display(),
          b.fp
        );
        if ca_changed {
          self.generation.send_replace(generation);
          tracing::info!(
            "TLS client CA reloaded from {} (SHA-256 {}); only client \
             certificates it signs are accepted now, and connections opened \
             under the previous client CA are closed after their current \
             request",
            self
              .cfg
              .client_ca
              .as_deref()
              .unwrap_or(Path::new(""))
              .display(),
            b.ca_fps.join(", ")
          );
        }
        Reload::Reloaded
      }
      Err(e) => {
        tracing::error!(
          "TLS files not reloaded, the previous certificate and client CA \
           stay in use: {e}"
        );
        last.error = Some(e);
        Reload::Failed
      }
    }
  }

  /// Checks the files every [`TlsConfig::reload_interval`] and, on Unix,
  /// on SIGHUP. The signal handler is installed before this returns, so
  /// a SIGHUP after it is never fatal; the future runs until dropped.
  pub(crate) fn watch(
    self: Arc<Self>,
  ) -> impl std::future::Future<Output = ()> + Send + 'static {
    #[cfg(unix)]
    let mut hup = {
      use tokio::signal::unix::{SignalKind, signal};
      match signal(SignalKind::hangup()) {
        Ok(s) => Some(s),
        Err(e) => {
          tracing::warn!("cannot reload the certificate on SIGHUP: {e}");
          None
        }
      }
    };
    let every = self.cfg.reload_interval;
    // An interval too long to represent means no checks.
    let first = tokio::time::Instant::now().checked_add(every);
    let mut tick = first.filter(|_| !every.is_zero()).map(|first| {
      let mut t = tokio::time::interval_at(first, every);
      t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
      t
    });
    async move {
      loop {
        let ticked = async {
          match &mut tick {
            Some(t) => {
              t.tick().await;
            }
            None => std::future::pending().await,
          }
        };
        #[cfg(unix)]
        let hangup = async {
          if let Some(s) = &mut hup
            && s.recv().await.is_some()
          {
            return;
          }
          std::future::pending().await
        };
        #[cfg(not(unix))]
        let hangup = std::future::pending::<()>();
        let force = tokio::select! {
          () = ticked => false,
          () = hangup => {
            tracing::info!("SIGHUP: reloading the TLS certificate");
            true
          }
        };
        let me = self.clone();
        let _ = tokio::task::spawn_blocking(move || me.reload(force)).await;
      }
    }
  }
}

/// The first byte of a TLS connection: a handshake record.
const TLS_HANDSHAKE: u8 = 0x16;

/// What a new connection turned out to be.
pub(crate) enum Accepted {
  /// A completed TLS handshake.
  Tls(Box<TlsStream<LingerStream>>),
  /// A client speaking plain HTTP; answer it with [`refuse_plain`].
  Plain(LingerStream),
  /// Neither: closed without an answer.
  Other,
  /// The handshake failed; close it with [`close_failed`], so the client
  /// receives the alert that says why.
  Failed(std::io::Error, LingerStream),
}

/// Waits for the client's first byte, then completes the TLS handshake,
/// unless the client speaks plain HTTP. Callers bound it with the
/// handshake timeout. Fails only if peeking fails.
pub(crate) async fn accept(
  acceptor: TlsAcceptor,
  io: LingerStream,
) -> std::io::Result<Accepted> {
  let mut first = [0u8; 1];
  let n = io.tcp().peek(&mut first).await?;
  if n == 0 {
    return Ok(Accepted::Other);
  }
  if first[0] != TLS_HANDSHAKE {
    // An HTTP request starts with a method in capitals.
    return Ok(if first[0].is_ascii_uppercase() {
      Accepted::Plain(io)
    } else {
      Accepted::Other
    });
  }
  // The alert describing a failure is already written when this returns.
  Ok(match acceptor.accept(io).into_fallible().await {
    Ok(stream) => Accepted::Tls(Box::new(stream)),
    Err((e, io)) => Accepted::Failed(e, io),
  })
}

/// Closes a connection whose handshake failed: shuts down the sending
/// side after the alert and reads what the client still sends for a
/// moment (see `linger.rs`). Closing at once with unread client data
/// (a TLS 1.3 client sends its request before it learns that its
/// certificate was refused) would reset the connection, and the client
/// would see "connection reset" instead of the server's reason.
pub(crate) async fn close_failed(mut io: LingerStream) {
  let _ = tokio::time::timeout(Duration::from_secs(5), io.shutdown()).await;
}

/// Answers a plain HTTP request on the HTTPS port with 400 and a message
/// saying to use https, then closes (lingering, so the answer is not
/// destroyed by a reset). Bounded in time.
pub(crate) async fn refuse_plain(mut io: LingerStream) {
  let body = serde_json::json!({"error": {
    "code": crate::ErrorCode::InvalidArgument.as_str(),
    "message": "this server speaks HTTPS on this port: use an https:// \
                address",
  }})
  .to_string();
  let resp = format!(
    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\
     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
    body.len()
  );
  let _ = tokio::time::timeout(Duration::from_secs(5), async {
    io.write_all(resp.as_bytes()).await?;
    io.shutdown().await
  })
  .await;
}

/// Test certificates for the unit tests.
#[cfg(test)]
pub(crate) mod test_pki {
  use std::path::PathBuf;

  /// Test certificates: a CA, a server certificate for 127.0.0.1 and
  /// localhost, and a client certificate, written to `dir`.
  pub(crate) struct Pki {
    pub(crate) ca: PathBuf,
    pub(crate) cert: PathBuf,
    pub(crate) key: PathBuf,
    pub(crate) client_cert: PathBuf,
    pub(crate) client_key: PathBuf,
  }

  pub(crate) fn pki(dir: &std::path::Path) -> Pki {
    use rcgen::{
      BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair,
      KeyUsagePurpose,
    };
    let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    // Distinct names: a verifier finds a CA by its name.
    params.distinguished_name.push(
      rcgen::DnType::CommonName,
      format!("muninn unit test CA {}", dir.display()),
    );
    params.key_usages = vec![
      KeyUsagePurpose::KeyCertSign,
      KeyUsagePurpose::DigitalSignature,
    ];
    let ca_key = KeyPair::generate().unwrap();
    let ca_cert = params.self_signed(&ca_key).unwrap();
    let issuer = Issuer::new(params, ca_key);
    let write = |name: &str, text: String| {
      let p = dir.join(name);
      std::fs::write(&p, text).unwrap();
      p
    };
    let leaf = |names: &[&str]| {
      let names: Vec<String> = names.iter().map(|s| s.to_string()).collect();
      let key = KeyPair::generate().unwrap();
      let cert = CertificateParams::new(names)
        .unwrap()
        .signed_by(&key, &issuer)
        .unwrap();
      (cert.pem(), key.serialize_pem())
    };
    let (cert, key) = leaf(&["127.0.0.1", "localhost"]);
    let (client_cert, client_key) = leaf(&["client"]);
    Pki {
      ca: write("ca.pem", ca_cert.pem()),
      cert: write("server.pem", cert),
      key: write("server.key", key),
      client_cert: write("client.pem", client_cert),
      client_key: write("client.key", client_key),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir()
      .join(format!("muninn-tls-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
  }

  /// Files that do not work are reported at every check, not only the
  /// first time, until they are fixed.
  #[test]
  fn broken_files_are_reported_at_every_check() {
    let d = dir("broken");
    let p = test_pki::pki(&d);
    let cfg = TlsConfig::new(&p.cert, &p.key).client_ca(Some(p.ca.clone()));
    let t = Tls::load(cfg).unwrap();
    assert_eq!(t.reload(false), Reload::Unchanged);
    let good = std::fs::read(&p.ca).unwrap();
    std::fs::write(&p.ca, "-- half written --").unwrap();
    assert_eq!(t.reload(false), Reload::Failed);
    assert_eq!(t.reload(false), Reload::Failed, "reported only once");
    std::fs::write(&p.ca, &good).unwrap();
    assert_eq!(t.reload(false), Reload::Reloaded);
    assert_eq!(t.reload(false), Reload::Unchanged);
    let _ = std::fs::remove_dir_all(&d);
  }

  /// A new server certificate keeps the client CA generation; a new
  /// client CA starts the next one, which ends the previous one's.
  #[test]
  fn only_a_new_client_ca_starts_a_new_generation() {
    let (d, d2) = (dir("gen"), dir("gen2"));
    let (p, other) = (test_pki::pki(&d), test_pki::pki(&d2));
    let cfg = TlsConfig::new(&p.cert, &p.key).client_ca(Some(p.ca.clone()));
    let t = Tls::load(cfg).unwrap();
    assert_eq!(t.acceptor().1, 0);
    std::fs::copy(&other.cert, &p.cert).unwrap();
    std::fs::copy(&other.key, &p.key).unwrap();
    assert_eq!(t.reload(false), Reload::Reloaded);
    assert_eq!(t.acceptor().1, 0, "a new certificate is no new client CA");
    let rt = tokio::runtime::Builder::new_current_thread()
      .enable_time()
      .build()
      .unwrap();
    let ended = |g: u64| {
      let f = t.superseded(g);
      rt.block_on(async {
        tokio::time::timeout(Duration::from_millis(100), f)
          .await
          .is_ok()
      })
    };
    assert!(!ended(0));
    std::fs::copy(&other.ca, &p.ca).unwrap();
    assert_eq!(t.reload(false), Reload::Reloaded);
    assert_eq!(t.acceptor().1, 1);
    assert!(ended(0), "connections of the old client CA were not ended");
    assert!(!ended(1));
    // Forcing a reload of the same files changes nothing.
    assert_eq!(t.reload(true), Reload::Reloaded);
    assert_eq!(t.acceptor().1, 1);
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(&d2);
  }
}
