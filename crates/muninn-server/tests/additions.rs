//! The 1.1 additions to the HTTP API: combined writes, field boosts,
//! paged scans and serving a database read-only.

mod common;

use std::sync::Arc;

use common::{TestDir, app, assert_error, call};
use muninn::{Database, Options};
use muninn_server::{AppState, ServerConfig};
use serde_json::{Value, json};

const SCHEMA: &str = r#"{
  "text_fields": ["title", "body"],
  "filterable": {"t": "keyword"}
}"#;

fn note(id: u64, t: &str, title: &str, body: &str) -> Value {
  json!({"id": id, "text": {"title": title, "body": body},
         "payload": {"t": t}})
}

async fn setup(dir: &TestDir) -> axum::Router {
  let a = app(dir.path(), ServerConfig::default());
  let r = call(&a, "PUT", "/v1/collections/n", SCHEMA).await;
  assert_eq!(r.0, 200 + 1, "{}", r.1);
  let docs: Vec<Value> = (1..=10)
    .map(|i| {
      let t = if i % 2 == 0 { "even" } else { "odd" };
      note(i, t, &format!("note {i}"), "plain body")
    })
    .collect();
  let r = call(
    &a,
    "POST",
    "/v1/collections/n/documents",
    json!({ "documents": docs }).to_string(),
  )
  .await;
  assert_eq!(r.0, 200, "{}", r.1);
  a
}

fn doc_ids(v: &Value) -> Vec<u64> {
  v["documents"]
    .as_array()
    .unwrap()
    .iter()
    .map(|d| d["id"].as_u64().unwrap())
    .collect()
}

#[tokio::test]
async fn combined_writes_are_atomic_and_counted() {
  let dir = TestDir::new("write");
  let a = setup(&dir).await;
  let body = json!({
    "upserts": [note(2, "even", "two again", "new"), note(11, "odd", "eleven", "x")],
    "deletes": [2, 3, 99, 3],
  });
  let r = call(
    &a,
    "POST",
    "/v1/collections/n/documents:write",
    body.to_string(),
  )
  .await;
  assert_eq!(r.0, 200, "{}", r.1);
  assert_eq!(r.1["upserts"], 2);
  assert_eq!(r.1["deletes"], 4);
  // 2 and 3 existed; 99 did not, 3 counts once.
  assert_eq!(r.1["deleted"], 2);
  assert!(r.1["took_us"].is_u64());
  let r = call(&a, "GET", "/v1/collections/n/documents/2", "").await;
  assert_eq!(r.1["text"]["title"], "two again");
  let r = call(&a, "GET", "/v1/collections/n/documents/3", "").await;
  assert_error(&r, 404, "not_found");
  // A bad document refuses the whole batch, deletes included.
  let bad = json!({
    "upserts": [{"id": 12, "text": {"nope": "x"}}],
    "deletes": [4],
  });
  let r = call(
    &a,
    "POST",
    "/v1/collections/n/documents:write",
    bad.to_string(),
  )
  .await;
  assert_error(&r, 400, "invalid_argument");
  let r = call(&a, "GET", "/v1/collections/n/documents/4", "").await;
  assert_eq!(r.0, 200, "{}", r.1);
  // Either part may be left out; unknown keys are refused.
  for (body, deleted) in [
    (json!({"deletes": [4]}), 1),
    (json!({"upserts": [note(4, "even", "four", "x")]}), 0),
    (json!({}), 0),
  ] {
    let r = call(
      &a,
      "POST",
      "/v1/collections/n/documents:write",
      body.to_string(),
    )
    .await;
    assert_eq!(r.0, 200, "{}", r.1);
    assert_eq!(r.1["deleted"], deleted);
  }
  let r = call(
    &a,
    "POST",
    "/v1/collections/n/documents:write",
    json!({"documents": []}).to_string(),
  )
  .await;
  assert_error(&r, 400, "invalid_argument");
}

#[tokio::test]
async fn boosts_weigh_text_fields() {
  let dir = TestDir::new("boost");
  let a = app(dir.path(), ServerConfig::default());
  call(&a, "PUT", "/v1/collections/n", SCHEMA).await;
  let docs = json!({"documents": [
    note(1, "x", "kernel notes", "landlock"),
    note(2, "x", "landlock rules for the kernel sandbox", "kernel"),
  ]});
  call(&a, "POST", "/v1/collections/n/documents", docs.to_string()).await;
  let top = |r: &(axum::http::StatusCode, Value)| r.1["hits"][0]["id"].clone();
  let s = "/v1/collections/n/search";
  let r = call(&a, "POST", s, json!({"text": "landlock"}).to_string()).await;
  assert_eq!(top(&r), 1);
  let r = call(
    &a,
    "POST",
    s,
    json!({"text": "landlock", "boost": {"title": 4}}).to_string(),
  )
  .await;
  assert_eq!(r.0, 200, "{}", r.1);
  assert_eq!(top(&r), 2);
  for boost in [
    json!({"nope": 2}),
    json!({"title": 0}),
    json!({"title": -1}),
    json!({"title": 1e39}),
    json!({"title": "x"}),
  ] {
    let r = call(
      &a,
      "POST",
      s,
      json!({"text": "landlock", "boost": boost}).to_string(),
    )
    .await;
    assert_error(&r, 400, "invalid_argument");
  }
  // A field the query does not search.
  let r = call(
    &a,
    "POST",
    s,
    json!({"text": "x", "fields": ["body"], "boost": {"title": 2}}).to_string(),
  )
  .await;
  assert!(
    assert_error(&r, 400, "invalid_argument").contains("does not search")
  );
}

#[tokio::test]
async fn scans_page_through_documents_in_write_order() {
  let dir = TestDir::new("scan");
  let a = setup(&dir).await;
  // Replace 3: it moves to the end.
  call(
    &a,
    "POST",
    "/v1/collections/n/documents",
    json!({"documents": [note(3, "odd", "three", "again")]}).to_string(),
  )
  .await;
  let mut got = Vec::new();
  let mut uri = "/v1/collections/n/documents?limit=4".to_string();
  let mut pages = 0;
  loop {
    let r = call(&a, "GET", &uri, "").await;
    assert_eq!(r.0, 200, "{}", r.1);
    assert!(r.1["documents"].as_array().unwrap().len() <= 4);
    got.extend(doc_ids(&r.1));
    pages += 1;
    match r.1["next"].as_str() {
      Some(c) => {
        uri = format!("/v1/collections/n/documents?limit=4&cursor={c}")
      }
      None => {
        assert!(r.1["next"].is_null());
        break;
      }
    }
  }
  assert_eq!(got, [1, 2, 4, 5, 6, 7, 8, 9, 10, 3]);
  assert_eq!(pages, 3);
  // Documents come whole, as GET .../documents/{id} returns them.
  let r = call(&a, "GET", "/v1/collections/n/documents?limit=1", "").await;
  let one = call(&a, "GET", "/v1/collections/n/documents/1", "").await;
  assert_eq!(r.1["documents"][0], one.1);
  // Default page size: everything here.
  let r = call(&a, "GET", "/v1/collections/n/documents", "").await;
  assert_eq!(doc_ids(&r.1).len(), 10);
  assert!(r.1["next"].is_null());
  // A filter with POST .../documents:scan, paged the same way.
  let scan = "/v1/collections/n/documents:scan";
  let body = json!({"filter": {"eq": {"t": "even"}}, "limit": 3});
  let r = call(&a, "POST", scan, body.to_string()).await;
  assert_eq!(r.0, 200, "{}", r.1);
  assert_eq!(doc_ids(&r.1), [2, 4, 6]);
  let next = r.1["next"].as_str().unwrap().to_string();
  let body =
    json!({"filter": {"eq": {"t": "even"}}, "limit": 3, "cursor": next});
  let r = call(&a, "POST", scan, body.to_string()).await;
  assert_eq!(doc_ids(&r.1), [8, 10]);
  assert!(r.1["next"].is_null());
  let r = call(&a, "POST", scan, "{}").await;
  assert_eq!(doc_ids(&r.1).len(), 10);
  // Bad requests.
  for uri in [
    "/v1/collections/n/documents?limit=0",
    "/v1/collections/n/documents?limit=1001",
    "/v1/collections/n/documents?limit=x",
    "/v1/collections/n/documents?cursor=nonsense",
    "/v1/collections/n/documents?filter=%7B%7D",
  ] {
    let r = call(&a, "GET", uri, "").await;
    assert_error(&r, 400, "invalid_argument");
  }
  for body in [
    json!({"filter": {"eq": {"undeclared": "x"}}}),
    json!({"limit": 0}),
    json!({"cursor": "1.s.x.0.0"}),
    json!({"nope": 1}),
  ] {
    let r = call(&a, "POST", scan, body.to_string()).await;
    assert_error(&r, 400, "invalid_argument");
  }
  let r = call(&a, "GET", "/v1/collections/missing/documents", "").await;
  assert_error(&r, 404, "not_found");
}

/// Paging while the collection changes between pages: new and replaced
/// documents come later, deleted ones do not, nothing is skipped.
#[tokio::test]
async fn scan_cursors_survive_writes_and_flushes() {
  let dir = TestDir::new("scan-changes");
  let a = setup(&dir).await;
  let r = call(&a, "GET", "/v1/collections/n/documents?limit=4", "").await;
  let mut got = doc_ids(&r.1);
  let mut cursor = r.1["next"].as_str().unwrap().to_string();
  call(&a, "POST", "/v1/collections/n/flush", "").await;
  call(
    &a,
    "POST",
    "/v1/collections/n/documents:write",
    json!({"upserts": [note(2, "even", "two", "again"), note(20, "even", "t", "b")],
           "deletes": [7]})
    .to_string(),
  )
  .await;
  loop {
    let uri = format!("/v1/collections/n/documents?limit=4&cursor={cursor}");
    let r = call(&a, "GET", &uri, "").await;
    assert_eq!(r.0, 200, "{}", r.1);
    got.extend(doc_ids(&r.1));
    match r.1["next"].as_str() {
      Some(c) => cursor = c.to_string(),
      None => break,
    }
  }
  assert_eq!(got, [1, 2, 3, 4, 5, 6, 8, 9, 10, 2, 20]);
}

/// A database served read-only answers reads and refuses every write
/// with 403 `read_only`, before reading the request body.
#[tokio::test]
async fn a_read_only_server_refuses_writes() {
  let dir = TestDir::new("read-only");
  drop(setup(&dir).await);
  let db = Database::open_read_only(dir.path(), Options::default()).unwrap();
  let cfg = ServerConfig::default().backup_dir(Some(dir.path().join("bk")));
  let a = muninn_server::router(AppState::new(Arc::new(db), cfg));
  // Reads.
  for (method, uri, body) in [
    ("GET", "/v1/collections", ""),
    ("GET", "/v1/collections/n", ""),
    ("GET", "/v1/stats", ""),
    ("GET", "/v1/collections/n/documents/1", ""),
    ("GET", "/v1/collections/n/documents", ""),
    ("POST", "/v1/collections/n/documents:scan", "{}"),
    ("POST", "/v1/collections/n/search", r#"{"text": "note"}"#),
  ] {
    let r = call(&a, method, uri, body).await;
    assert_eq!(r.0, 200, "{method} {uri}: {}", r.1);
  }
  // Writes, also with bodies that would be invalid anyway.
  for (method, uri, body) in [
    ("PUT", "/v1/collections/m", SCHEMA),
    ("DELETE", "/v1/collections/n", ""),
    (
      "POST",
      "/v1/collections/n/documents",
      r#"{"documents": []}"#,
    ),
    ("DELETE", "/v1/collections/n/documents", r#"{"ids": [1]}"#),
    ("POST", "/v1/collections/n/documents:bulk", "{}"),
    ("POST", "/v1/collections/n/documents:write", "not json"),
    ("POST", "/v1/collections/n/flush", ""),
    ("POST", "/v1/collections/n/compact", ""),
    ("POST", "/v1/backup", r#"{"path": "b"}"#),
  ] {
    let r = call(&a, method, uri, body).await;
    let msg = assert_error(&r, 403, "read_only");
    assert!(msg.contains("read-only"), "{method} {uri}: {msg}");
  }
  let r = call(&a, "GET", "/v1/collections/n", "").await;
  assert_eq!(r.1["stats"]["live_docs"], 10);
}
