//! HTTP/JSON server and command-line tool for the muninn database.
//!
//! The server is an [`axum`] router over one [`muninn::Database`]; build
//! it with [`router`] and run it with [`serve`], or use the `muninn`
//! binary (`muninn serve --data DIR`). `docs/API.md` describes every
//! endpoint and the security model; the
//! [user guide](https://kruskowski.github.io/muninn/) covers running and
//! operating the server. Set [`ServerConfig::tls`] to a [`TlsConfig`]
//! to serve HTTPS (rustls, with certificate reload and optional client
//! certificates), and [`ServerConfig::mcp`] to a [`McpMode`] to let AI
//! agents use the database through the Model Context Protocol at `/mcp`
//! (`muninn mcp` serves the same over standard input and output).
//!
//! ```no_run
//! use std::sync::Arc;
//! use muninn::{Database, Options};
//! use muninn_server::{AppState, ServerConfig};
//!
//! # async fn run() -> std::io::Result<()> {
//! let db = Arc::new(Database::open("data", Options::default()).unwrap());
//! let state = AppState::new(db.clone(), ServerConfig::default());
//! let listener = tokio::net::TcpListener::bind("127.0.0.1:7700").await?;
//! let signals = muninn_server::Signals::listen()?;
//! muninn_server::serve(listener, state, signals.nth(1), signals.nth(2))
//!   .await?;
//! muninn_server::close(db, std::time::Duration::from_secs(30)).unwrap();
//! # Ok(())
//! # }
//! ```

// Every public item is documented. A warning locally; CI and
// scripts/check.sh run clippy with `-D warnings`, which makes it an error.
#![warn(missing_docs)]

mod auth;
mod bulk;
mod cli;
mod client;
mod error;
mod guard;
mod linger;
mod mcp;
mod metrics;
mod model;
mod models;
mod paths;
mod server;
mod tls;

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::ConnectInfo;
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::service::TowerToHyperService;
use muninn::Database;
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinSet;

pub use auth::{Access, AccessError};
pub use error::{ApiError, ErrorCode};
pub use mcp::McpMode;
pub use server::{AppState, MAX_BULK_BATCH, ServerConfig, router};
pub use tls::TlsConfig;

/// Runs the `muninn` command-line tool (`muninn --help`) with the
/// process's arguments and returns its exit code. This is the whole
/// `muninn` binary, for programs that want to ship it under their own
/// name.
pub fn run_cli() -> std::process::ExitCode {
  cli::main()
}

/// Serves the API on `listener` until `shutdown` completes. Then it stops
/// accepting connections and lets open ones finish their requests for at
/// most [`ServerConfig::shutdown_timeout`], or until `force` completes,
/// and closes whatever is still open.
///
/// Each connection gets `TCP_NODELAY`, must send each request's headers
/// within [`ServerConfig::header_timeout`] (which also ends idle
/// keep-alive connections), and beyond [`ServerConfig::max_connections`]
/// new connections are closed at once. A closing connection first reads
/// and discards what the client still sends (for up to 2 s and 1 MiB), so
/// a response sent before the request body was read is not destroyed by a
/// connection reset. Requests carry the peer's address as
/// `ConnectInfo<SocketAddr>`, by which trusted-proxy headers are judged
/// (see [`Access`]), and an access file loaded with [`Access::load`] is
/// checked for changes in the background.
///
/// With [`ServerConfig::tls`] set it serves HTTPS: each connection must
/// complete its TLS handshake within [`TlsConfig::handshake_timeout`]
/// (while it counts towards the connection limit), a plain HTTP request
/// is answered with 400 and a message saying to use https, and the
/// certificate files are reloaded when they change and, on Unix, on
/// SIGHUP (see [`TlsConfig`]). Fails at once if the certificate or key
/// cannot be loaded.
pub async fn serve(
  listener: tokio::net::TcpListener,
  state: AppState,
  shutdown: impl Future<Output = ()>,
  force: impl Future<Output = ()>,
) -> std::io::Result<()> {
  let cfg = state.config().clone();
  let https = match &cfg.tls {
    Some(t) => Some(Arc::new(tls::Tls::load(t.clone()).map_err(|e| {
      std::io::Error::new(std::io::ErrorKind::InvalidInput, e)
    })?)),
    None => None,
  };
  // Stopped when serve returns, however it returns.
  let _reloader = https
    .as_ref()
    .map(|t| AbortOnDrop(tokio::spawn(t.clone().watch())));
  // Reloads the access file when it changes; stopped like the reloader.
  let _watcher = cfg
    .access
    .clone()
    .map(|a| AbortOnDrop(tokio::spawn(a.watch())));
  let service = TowerToHyperService::new(router(state));
  let slots = Arc::new(Semaphore::new(cfg.max_connections.max(1)));
  let mut http = http1::Builder::new();
  http
    .timer(TokioTimer::new())
    .header_read_timeout(cfg.header_timeout)
    .keep_alive(true);
  // Every connection holds a receiver; the shutdown sends `true` and
  // waits until all of them are gone (like hyper-util's GracefulShutdown,
  // which cannot also close a connection for another reason).
  let (stop, _) = watch::channel(false);
  let mut conns = JoinSet::new();
  tokio::pin!(shutdown);
  loop {
    while conns.try_join_next().is_some() {}
    let (tcp, peer) = tokio::select! {
      r = listener.accept() => match r {
        Ok(x) => x,
        Err(e) => {
          // Out of file descriptors and the like: back off, retry.
          tracing::warn!("accepting a connection: {e}");
          tokio::time::sleep(Duration::from_millis(50)).await;
          continue;
        }
      },
      () = &mut shutdown => break,
    };
    let Ok(slot) = slots.clone().try_acquire_owned() else {
      tracing::warn!(
        "{} connections open; closing the one from {peer}",
        cfg.max_connections
      );
      drop(tcp);
      continue;
    };
    if let Err(e) = tcp.set_nodelay(true) {
      tracing::debug!("cannot set TCP_NODELAY: {e}");
    }
    let io = linger::LingerStream::new(tcp);
    let stopping = stop.subscribe();
    let Some(https) = &https else {
      let svc = WithPeer {
        inner: service.clone(),
        peer,
      };
      let conn = http.serve_connection(TokioIo::new(io), svc);
      conns.spawn(async move {
        let r = drive(conn, stopping, std::future::pending(), |c| {
          c.graceful_shutdown()
        });
        if let Err(e) = r.await {
          tracing::debug!("connection from {peer}: {e}");
        }
        drop(slot);
      });
      continue;
    };
    // The handshake runs in the connection's task, holding its slot; a
    // shutdown waits for it like for a request (both are bounded).
    let (acceptor, generation) = https.acceptor();
    let superseded = https.superseded(generation);
    let timeout = https.handshake_timeout();
    let http = http.clone();
    let service = service.clone();
    conns.spawn(async move {
      match tokio::time::timeout(timeout, tls::accept(acceptor, io)).await {
        Ok(Ok(tls::Accepted::Tls(stream))) => {
          let svc = WithPeer {
            inner: service,
            peer,
          };
          let conn = http.serve_connection(TokioIo::new(*stream), svc);
          // A new client CA closes the connections accepted under the
          // previous one, after their current request.
          let superseded = async move {
            superseded.await;
            tracing::debug!(
              "closing the connection from {peer}: the client CA changed"
            );
          };
          let r = drive(conn, stopping, superseded, |c| c.graceful_shutdown());
          if let Err(e) = r.await {
            tracing::debug!("connection from {peer}: {e}");
          }
        }
        Ok(Ok(tls::Accepted::Plain(io))) => {
          drop(stopping);
          tracing::debug!("plain HTTP from {peer} on the HTTPS port");
          tls::refuse_plain(io).await;
        }
        Ok(Ok(tls::Accepted::Other)) => {}
        Ok(Ok(tls::Accepted::Failed(e, io))) => {
          drop(stopping);
          tracing::debug!("TLS handshake with {peer}: {e}");
          tls::close_failed(io).await;
        }
        Ok(Err(e)) => tracing::debug!("connection from {peer}: {e}"),
        Err(_) => tracing::debug!(
          "TLS handshake with {peer} not done after {timeout:?}; closed"
        ),
      }
      drop(slot);
    });
  }
  drop(listener);
  let open = conns.len();
  if open > 0 {
    tracing::info!(
      "waiting up to {:?} for {open} open connection(s)",
      cfg.shutdown_timeout
    );
  }
  let _ = stop.send(true);
  tokio::select! {
    () = stop.closed() => {}
    () = tokio::time::sleep(cfg.shutdown_timeout) => {
      tracing::warn!(
        "closing {} connection(s) still open after {:?}",
        conns.len(),
        cfg.shutdown_timeout
      );
    }
    () = force => {
      tracing::warn!("second signal: closing open connections now");
    }
  }
  // Not awaited: a request running in place (a long compaction, say)
  // cannot be interrupted, and close() waits for its handle anyway.
  conns.abort_all();
  drop(conns);
  Ok(())
}

/// Serves `conn` to its end. Once `stopping` turns true (the server shuts
/// down) or `close_early` completes, it calls `graceful` on the
/// connection, which then finishes its current request and closes.
async fn drive<C, E>(
  conn: C,
  mut stopping: watch::Receiver<bool>,
  close_early: impl Future<Output = ()>,
  mut graceful: impl FnMut(std::pin::Pin<&mut C>),
) -> Result<(), E>
where
  C: Future<Output = Result<(), E>>,
{
  tokio::pin!(conn);
  tokio::pin!(close_early);
  let mut closing = false;
  loop {
    tokio::select! {
      r = conn.as_mut() => return r,
      // An error means the server is gone: close as well.
      _ = stopping.wait_for(|s| *s), if !closing => {
        closing = true;
        graceful(conn.as_mut());
      }
      () = &mut close_early, if !closing => {
        closing = true;
        graceful(conn.as_mut());
      }
    }
  }
}

/// Aborts a task when dropped.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

/// A connection's service: the router, with the peer's address added to
/// every request (plain and TLS connections alike).
#[derive(Clone)]
struct WithPeer<S> {
  inner: S,
  peer: std::net::SocketAddr,
}

impl<S, B> hyper::service::Service<hyper::Request<B>> for WithPeer<S>
where
  S: hyper::service::Service<hyper::Request<B>>,
{
  type Response = S::Response;
  type Error = S::Error;
  type Future = S::Future;

  fn call(&self, mut req: hyper::Request<B>) -> Self::Future {
    req.extensions_mut().insert(ConnectInfo(self.peer));
    self.inner.call(req)
  }
}

impl<T> Drop for AbortOnDrop<T> {
  fn drop(&mut self) {
    self.0.abort();
  }
}

/// Counts SIGINT (Ctrl-C) and, on Unix, SIGTERM signals for the life of
/// the runtime it was created in.
#[derive(Clone)]
pub struct Signals {
  count: watch::Receiver<u32>,
}

impl Signals {
  /// Starts listening. Must be called inside a tokio runtime.
  pub fn listen() -> std::io::Result<Signals> {
    let (tx, rx) = watch::channel(0u32);
    #[cfg(unix)]
    {
      use tokio::signal::unix::{SignalKind, signal};
      let mut int = signal(SignalKind::interrupt())?;
      let mut term = signal(SignalKind::terminate())?;
      tokio::spawn(async move {
        loop {
          tokio::select! {
            Some(()) = int.recv() => {}
            Some(()) = term.recv() => {}
            else => return,
          }
          tx.send_modify(|n| *n += 1);
          tracing::info!("shutdown signal {}", *tx.borrow());
        }
      });
    }
    #[cfg(not(unix))]
    tokio::spawn(async move {
      while tokio::signal::ctrl_c().await.is_ok() {
        tx.send_modify(|n| *n += 1);
        tracing::info!("shutdown signal {}", *tx.borrow());
      }
    });
    Ok(Signals { count: rx })
  }

  /// Signals received so far.
  pub fn count(&self) -> u32 {
    *self.count.borrow()
  }

  /// Completes once `n` signals have arrived.
  pub fn nth(&self, n: u32) -> impl Future<Output = ()> + Send + 'static {
    let mut rx = self.count.clone();
    async move {
      if rx.wait_for(|c| *c >= n).await.is_err() {
        std::future::pending::<()>().await;
      }
    }
  }
}

/// Flushes every collection to segments (unless the database is open
/// read-only), then closes the database once no other handle to it is
/// left, waiting up to `wait` for requests still
/// finishing. Returns the first flush error; the flushes of the other
/// collections are still attempted. Blocking: call it from a thread that
/// may block (not an async worker).
pub fn close(db: Arc<Database>, wait: Duration) -> muninn::Result<()> {
  let mut first_err = None;
  // A read-only database has nothing to flush.
  let names = if db.is_read_only() {
    Vec::new()
  } else {
    db.list_collections()?
  };
  for name in names {
    let r = db.collection(&name).and_then(|c| c.flush());
    match r {
      Ok(()) => tracing::info!("flushed collection {name:?}"),
      Err(e) => {
        tracing::error!("flushing collection {name:?}: {e}");
        first_err.get_or_insert(e);
      }
    }
  }
  let deadline = Instant::now() + wait;
  let mut db = db;
  loop {
    match Arc::try_unwrap(db) {
      Ok(d) => {
        drop(d);
        tracing::info!("database closed");
        break;
      }
      Err(still_shared) => {
        if Instant::now() >= deadline {
          tracing::warn!(
            "database still in use after {wait:?}; it closes when the last \
             request finishes"
          );
          break;
        }
        db = still_shared;
        std::thread::sleep(Duration::from_millis(10));
      }
    }
  }
  match first_err {
    Some(e) => Err(e),
    None => Ok(()),
  }
}
