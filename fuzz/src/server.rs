//! HTTP request bodies, sent in process through the real router: search,
//! upsert, delete, NDJSON bulk import (in chunks of a chosen size),
//! collection creation and document lookup by path.
//!
//! Besides "no panic", a server error (500) for a client's bytes counts
//! as a failure: bad requests must get a 4xx. Documents a write accepted
//! must then be searchable, flushable and compactable.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::{Request, StatusCode};
use muninn::{Database, Id};
use muninn_server::{AppState, ServerConfig};
use tower::ServiceExt;

use crate::engine::{collections, doc, options};
use crate::util::{interrupted, ok, scratch_dir};

struct Env {
  rt: tokio::runtime::Runtime,
  app: Router,
  db: Arc<Database>,
}

fn env() -> &'static Env {
  static E: OnceLock<Env> = OnceLock::new();
  E.get_or_init(|| {
    let dir = scratch_dir("server");
    let db = Arc::new(ok(|| Database::open(&dir, options())));
    for (name, schema, string_ids) in collections() {
      let c = ok(|| db.create_collection(name, schema.clone()));
      let docs: Vec<_> = (0..30u64)
        .map(|i| {
          let id = if string_ids {
            Id::from(format!("doc-{i}"))
          } else {
            Id::from(i)
          };
          doc(&schema, id, i)
        })
        .collect();
      ok(|| c.upsert(&docs[..20]));
      ok(|| c.flush());
      ok(|| c.upsert(&docs[20..]));
    }
    let app = muninn_server::router(AppState::new(
      db.clone(),
      ServerConfig::default().body_limit(1 << 20),
    ));
    let rt = tokio::runtime::Builder::new_current_thread()
      .enable_all()
      .build()
      .unwrap();
    Env { rt, app, db }
  })
}

/// A body delivered in fixed-size frames, so that lines and JSON values
/// straddle frame boundaries.
struct Chunks(VecDeque<Bytes>);

impl http_body::Body for Chunks {
  type Data = Bytes;
  type Error = Infallible;

  fn poll_frame(
    mut self: Pin<&mut Self>,
    _: &mut Context<'_>,
  ) -> Poll<Option<Result<http_body::Frame<Bytes>, Infallible>>> {
    Poll::Ready(self.0.pop_front().map(|b| Ok(http_body::Frame::data(b))))
  }
}

fn chunked(body: &[u8], size: usize) -> Body {
  Body::new(Chunks(
    body
      .chunks(size.max(1))
      .map(Bytes::copy_from_slice)
      .collect(),
  ))
}

fn call(method: &str, uri: &str, ct: &str, body: Body) -> (StatusCode, Bytes) {
  let e = env();
  let req = Request::builder()
    .method(method)
    .uri(uri)
    .header("host", "127.0.0.1:7700")
    .header("content-type", ct)
    .body(body)
    .unwrap();
  e.rt.block_on(async {
    let resp = e.app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
      .await
      .unwrap();
    (status, bytes)
  })
}

fn check(what: &str, status: StatusCode, body: &Bytes) {
  // An interrupted system call (libFuzzer's alarm signal) is a server-side
  // I/O error, the environment rather than the request.
  let eintr = String::from_utf8_lossy(body).contains("os error 4");
  assert!(
    status != StatusCode::INTERNAL_SERVER_ERROR || eintr,
    "{what}: 500 for a client request: {}",
    String::from_utf8_lossy(body)
  );
  if !body.is_empty() {
    serde_json::from_slice::<serde_json::Value>(body)
      .unwrap_or_else(|e| panic!("{what}: response is not JSON: {e}"));
  }
}

fn percent_encode(b: &[u8]) -> String {
  b.iter().map(|x| format!("%{x:02X}")).collect()
}

const SCRATCH: &str = "fuzz-scratch";

/// Uses the scratch collection after a write was accepted, then drops it.
fn use_and_drop_scratch() {
  let e = env();
  if let Ok(c) = e.db.collection(SCRATCH) {
    crate::engine::exercise(&c, true);
  }
  let uri = format!("/v1/collections/{SCRATCH}");
  let (s, b) = call("DELETE", &uri, "application/json", Body::empty());
  check("drop scratch", s, &b);
}

/// Runs one request. Input: route selector (low three bits) and schema
/// selector for writes (next two bits), frame size, then the body.
pub fn server(data: &[u8]) {
  let Some((&sel, rest)) = data.split_first() else {
    return;
  };
  let Some((&frame, body)) = rest.split_first() else {
    return;
  };
  let frame = 1 + frame as usize * 4;
  let colls = collections();
  let (sname, schema, _) = &colls[(sel as usize >> 3) % colls.len()];
  let json = "application/json";
  let write = |method: &str, path: &str, ct: &str| {
    let e = env();
    let _ = e.db.drop_collection(SCRATCH);
    if let Err(e) = e.db.create_collection(SCRATCH, schema.clone()) {
      assert!(interrupted(&e), "creating the scratch collection: {e}");
      return;
    }
    let uri = format!("/v1/collections/{SCRATCH}/{path}");
    let (s, b) = call(method, &uri, ct, chunked(body, frame));
    check(path, s, &b);
    use_and_drop_scratch();
  };
  match sel & 7 {
    0..=2 => {
      let name = ["hv", "fb", "tx"][(sel & 7) as usize];
      let uri = format!("/v1/collections/{name}/search");
      let (s, b) = call("POST", &uri, json, chunked(body, frame));
      check("search", s, &b);
    }
    3 => write("POST", "documents", json),
    4 => write("DELETE", "documents", json),
    5 => write("POST", "documents:bulk", "application/x-ndjson"),
    6 => {
      let uri = "/v1/collections/fuzz-new";
      let (s, b) = call("PUT", uri, json, chunked(body, frame));
      check("create", s, &b);
      if s.is_success() {
        if let Ok(c) = env().db.collection("fuzz-new") {
          crate::engine::exercise(&c, true);
        }
      }
      let (s, b) = call("DELETE", uri, json, Body::empty());
      check("drop", s, &b);
    }
    _ => {
      let (id, kind) = body.split_at(body.len().saturating_sub(1));
      let q = match kind.first().map(|k| k % 3) {
        Some(0) => "?id_type=string",
        Some(1) => "?id_type=u64",
        _ => "",
      };
      let uri = format!(
        "/v1/collections/{sname}/documents/{}{q}",
        percent_encode(id)
      );
      let (s, b) = call("GET", &uri, json, Body::empty());
      check("get", s, &b);
    }
  }
}
