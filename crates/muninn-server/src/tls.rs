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
//! down. New connections get the new certificate; open ones keep theirs.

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

  /// The server configuration these files make, and the fingerprint of
  /// the certificate.
  fn build(
    &self,
    cfg: &TlsConfig,
  ) -> Result<(rustls::ServerConfig, String), String> {
    let chain = parse_certs(&self.cert, &cfg.cert)?;
    let key = parse_key(&self.key, &cfg.key)?;
    let fp = fingerprint(&chain[0]);
    let provider = provider();
    let builder = rustls::ServerConfig::builder_with_provider(provider.clone())
      .with_safe_default_protocol_versions()
      .map_err(|e| format!("TLS setup: {e}"))?;
    let builder = match (&self.client_ca, &cfg.client_ca) {
      (Some(bytes), Some(path)) => {
        let mut roots = rustls::RootCertStore::empty();
        for c in parse_certs(bytes, path)? {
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
      _ => builder.with_no_client_auth(),
    };
    let mut config = builder.with_single_cert(chain, key).map_err(|e| {
      format!("{} with key {}: {e}", cfg.cert.display(), cfg.key.display())
    })?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok((config, fp))
  }
}

/// The outcome of [`Tls::reload`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reload {
  /// The files are as at the last attempt; nothing was done.
  Unchanged,
  /// A new configuration is in use.
  Reloaded,
  /// The files changed but do not work; the previous configuration stays.
  Failed,
}

/// The server's TLS state: the configuration new connections use, and
/// what the files held at the last (re)load.
pub(crate) struct Tls {
  cfg: TlsConfig,
  current: RwLock<Arc<rustls::ServerConfig>>,
  /// Digest of the files at the last attempt, or the error reading them.
  last: Mutex<Result<[u8; 32], String>>,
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
    let (config, fp) = files.build(&cfg)?;
    tracing::info!(
      "TLS certificate {} (SHA-256 {fp}){}",
      cfg.cert.display(),
      match &cfg.client_ca {
        Some(ca) =>
          format!("; client certificates signed by {} required", ca.display()),
        None => String::new(),
      }
    );
    Ok(Tls {
      current: RwLock::new(Arc::new(config)),
      last: Mutex::new(Ok(files.digest())),
      cfg,
    })
  }

  /// An acceptor with the current configuration.
  pub(crate) fn acceptor(&self) -> TlsAcceptor {
    TlsAcceptor::from(
      self
        .current
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone(),
    )
  }

  pub(crate) fn handshake_timeout(&self) -> Duration {
    self.cfg.handshake_timeout
  }

  /// Reads the files again and installs what they hold if they changed
  /// since the last attempt (or `force`) and make a working
  /// configuration. Logs the outcome. Blocking (file I/O).
  pub(crate) fn reload(&self, force: bool) -> Reload {
    let files = Files::read(&self.cfg);
    let seen = files.as_ref().map(Files::digest).map_err(Clone::clone);
    {
      let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
      if !force && *last == seen {
        return Reload::Unchanged;
      }
      *last = seen;
    }
    match files.and_then(|f| f.build(&self.cfg)) {
      Ok((config, fp)) => {
        *self.current.write().unwrap_or_else(|e| e.into_inner()) =
          Arc::new(config);
        tracing::info!(
          "TLS certificate reloaded from {} (SHA-256 {fp}); new connections \
           use it",
          self.cfg.cert.display()
        );
        Reload::Reloaded
      }
      Err(e) => {
        tracing::error!(
          "TLS certificate not reloaded, the previous one stays in use: {e}"
        );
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
    let mut tick = (!every.is_zero()).then(|| {
      let mut t =
        tokio::time::interval_at(tokio::time::Instant::now() + every, every);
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
}

/// Waits for the client's first byte, then completes the TLS handshake,
/// unless the client speaks plain HTTP. Callers bound it with the
/// handshake timeout.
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
  Ok(Accepted::Tls(Box::new(acceptor.accept(io).await?)))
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
