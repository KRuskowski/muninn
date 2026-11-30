//! A small identity provider over HTTPS on 127.0.0.1 for tests: serves
//! documents by path (a discovery document, a key set) and records the
//! paths asked for. Shared by the integration tests and the crate's unit
//! tests (`src/auth/testkit.rs`).
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use http_body_util::Full;
use hyper_util::rt::TokioIo;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

type Docs = Arc<Mutex<HashMap<String, (u16, String)>>>;

/// The running provider; it stops with the tokio runtime it runs in.
pub struct Idp {
  pub port: u16,
  docs: Docs,
  hits: Arc<Mutex<Vec<String>>>,
}

impl Idp {
  /// Serves HTTPS with this certificate (PEM chain) and key (PEM) in the
  /// current tokio runtime.
  pub async fn start(cert_pem: &str, key_pem: &str) -> Idp {
    let certs: Vec<CertificateDer<'static>> =
      CertificateDer::pem_slice_iter(cert_pem.as_bytes())
        .collect::<Result<_, _>>()
        .unwrap();
    let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).unwrap();
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = rustls::ServerConfig::builder_with_provider(provider)
      .with_safe_default_protocol_versions()
      .unwrap()
      .with_no_client_auth()
      .with_single_cert(certs, key)
      .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(cfg));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let docs: Docs = Arc::default();
    let hits: Arc<Mutex<Vec<String>>> = Arc::default();
    let (d, h) = (docs.clone(), hits.clone());
    tokio::spawn(async move {
      loop {
        let Ok((tcp, _)) = listener.accept().await else {
          continue;
        };
        let (acceptor, d, h) = (acceptor.clone(), d.clone(), h.clone());
        tokio::spawn(async move {
          // Handshakes with clients that do not trust us fail: fine.
          let Ok(tls) = acceptor.accept(tcp).await else {
            return;
          };
          let svc = hyper::service::service_fn(move |req| {
            let path = hyper::Request::uri(&req).path().to_string();
            h.lock().unwrap().push(path.clone());
            let (status, body) = d
              .lock()
              .unwrap()
              .get(&path)
              .cloned()
              .unwrap_or((404, "{}".into()));
            async move {
              let resp = hyper::Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(body)))
                .unwrap();
              Ok::<_, std::convert::Infallible>(resp)
            }
          });
          let _ = hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(tls), svc)
            .await;
        });
      }
    });
    Idp { port, docs, hits }
  }

  /// `https://127.0.0.1:<port>`.
  pub fn base(&self) -> String {
    format!("https://127.0.0.1:{}", self.port)
  }

  /// The issuer this provider plays: `<base>/app/`.
  pub fn issuer(&self) -> String {
    format!("{}/app/", self.base())
  }

  /// Serves `body` with 200 at `path`.
  pub fn set(&self, path: &str, body: String) {
    self.docs.lock().unwrap().insert(path.into(), (200, body));
  }

  /// A discovery document at `/app/.well-known/openid-configuration`
  /// naming `issuer` and `jwks_uri`, and `jwks` at `/app/jwks/`.
  pub fn provider(&self, issuer: &str, jwks_uri: &str, jwks: String) {
    self.set(
      "/app/.well-known/openid-configuration",
      serde_json::json!({"issuer": issuer, "jwks_uri": jwks_uri}).to_string(),
    );
    self.set("/app/jwks/", jwks);
  }

  /// The paths asked for so far.
  pub fn hits(&self) -> Vec<String> {
    self.hits.lock().unwrap().clone()
  }
}
