//! Collections with an embedding model through the server: the HTTP API
//! (schemas, writes without vectors, `mode` of a search), the MCP tools
//! (`search_text` by meaning by default) and the command line (`muninn
//! embed`, `muninn search --mode`, `muninn model list`). Uses a tiny
//! random model written by the test, so nothing is downloaded.

mod common;

use std::path::Path;
use std::process::Command;

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use common::{TestDir, app_with, assert_error, call};
use muninn::embed::testing::write_tiny_model;
use muninn::{Database, Options};
use muninn_server::{AppState, McpMode, ServerConfig};
use serde_json::{Value, json};
use tower::ServiceExt;

fn models(dir: &TestDir) -> std::path::PathBuf {
  let m = dir.path().join("models");
  write_tiny_model(&m.join("tiny")).unwrap();
  m
}

fn opts(models: &Path) -> Options {
  Options::default().auto_compact(false).models_dir(models)
}

const SCHEMA: &str = r#"{
  "vector": {"dim": 32, "metric": "cosine", "index": "flat"},
  "text_fields": ["title", "body"],
  "embedding": {"model": "tiny", "pooling": "mean", "fields": ["body"],
                "max_tokens": 64, "query_prefix": "q: "}
}"#;

async fn filled(dir: &TestDir) -> Router {
  let m = models(dir);
  let app = app_with(&dir.path().join("db"), ServerConfig::default(), opts(&m));
  let r = call(&app, "PUT", "/v1/collections/notes", SCHEMA).await;
  assert_eq!(r.0.as_u16(), 201, "{}", r.1);
  let docs = json!({"documents": [
    {"id": 1, "text": {"title": "a", "body": "the cat"}},
    {"id": 2, "text": {"body": "a fast vector database"}},
    {"id": 3, "text": {"body": "rust python"}, "vector": vec![0.1; 32]},
  ]});
  let r = call(
    &app,
    "POST",
    "/v1/collections/notes/documents",
    docs.to_string(),
  )
  .await;
  assert_eq!(r.0.as_u16(), 200, "{}", r.1);
  app
}

#[tokio::test]
async fn http_api_embeds_documents_and_queries() {
  let dir = TestDir::new("srv-embed-http");
  let app = filled(&dir).await;
  // The schema spells out the model's settings and hash.
  let (_, c) = call(&app, "GET", "/v1/collections/notes", Body::empty()).await;
  let e = &c["schema"]["embedding"];
  assert_eq!(e["model"], "tiny");
  assert_eq!(e["pooling"], "mean");
  assert_eq!(e["fields"], json!(["body"]));
  for f in ["model", "tokenizer", "config"] {
    assert_eq!(e["sha256"][f].as_str().unwrap().len(), 64, "{e}");
  }
  // Documents got vectors.
  let (_, d) = call(
    &app,
    "GET",
    "/v1/collections/notes/documents/1?with_vector=true",
    Body::empty(),
  )
  .await;
  assert_eq!(d["vector"].as_array().map(Vec::len), Some(32), "{d}");
  let search = |body: Value| {
    let app = app.clone();
    async move {
      call(
        &app,
        "POST",
        "/v1/collections/notes/search",
        body.to_string(),
      )
      .await
    }
  };
  let r =
    search(json!({"text": "fast database", "mode": "semantic", "k": 3})).await;
  assert_eq!(r.0.as_u16(), 200, "{}", r.1);
  assert_eq!(r.1["hits"].as_array().unwrap().len(), 3);
  assert!(r.1["hits"][0]["vector_score"].is_number());
  assert!(r.1["hits"][0]["text_score"].is_null());
  let r = search(json!({"text": "database", "mode": "hybrid"})).await;
  assert_eq!(r.1["hits"][0]["id"], 2, "{}", r.1);
  assert!(r.1["hits"][0]["text_score"].is_number());
  // Without a mode, text is searched by keywords, as before.
  let r = search(json!({"text": "database"})).await;
  assert_eq!(r.1["hits"].as_array().unwrap().len(), 1);
  assert!(r.1["hits"][0]["vector_score"].is_null());
  // Bad modes.
  assert_error(
    &search(json!({"text": "x", "mode": "fuzzy"})).await,
    400,
    "invalid_argument",
  );
  assert_error(
    &search(json!({"mode": "semantic"})).await,
    400,
    "invalid_argument",
  );
  assert_error(
    &search(json!({"text": "x", "mode": "semantic", "vector": vec![0.1; 32]}))
      .await,
    400,
    "invalid_argument",
  );
  // A document without a vector and without the embedded field.
  let r = call(
    &app,
    "POST",
    "/v1/collections/notes/documents",
    json!({"documents": [{"id": 9, "text": {"title": "only a title"}}]})
      .to_string(),
  )
  .await;
  assert_error(&r, 400, "invalid_argument");
}

#[tokio::test]
async fn known_models_set_the_vector_field() {
  let dir = TestDir::new("srv-embed-known");
  let m = models(&dir);
  let app = app_with(&dir.path().join("db"), ServerConfig::default(), opts(&m));
  let body = json!({
    "text_fields": ["body"],
    "embedding": {"model": "bge-small-en-v1.5"},
  });
  let r = call(&app, "PUT", "/v1/collections/k", body.to_string()).await;
  assert_eq!(r.0.as_u16(), 201, "{}", r.1);
  let v = &r.1["schema"];
  assert_eq!(v["vector"]["dim"], 384, "{v}");
  assert_eq!(v["vector"]["metric"], "cosine");
  assert_eq!(v["embedding"]["pooling"], "cls");
  // The model is not in the models directory: writes without vectors
  // and searches by meaning are unavailable, saying how to fetch it.
  let r = call(
    &app,
    "POST",
    "/v1/collections/k/documents",
    json!({"documents": [{"id": 1, "text": {"body": "x"}}]}).to_string(),
  )
  .await;
  let msg = assert_error(&r, 503, "unavailable");
  assert!(
    msg.contains("muninn model fetch bge-small-en-v1.5"),
    "{msg}"
  );
  // An unknown model needs its pooling.
  let body = json!({
    "vector": {"dim": 32}, "text_fields": ["body"],
    "embedding": {"model": "tiny"},
  });
  let r = call(&app, "PUT", "/v1/collections/u", body.to_string()).await;
  let msg = assert_error(&r, 400, "invalid_argument");
  assert!(msg.contains("pooling"), "{msg}");
}

/// A 2026-07-28 MCP tool call.
async fn tool(app: &Router, name: &str, args: Value) -> Value {
  let body = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
  "params": {"name": name, "arguments": args, "_meta": {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
  }}});
  let req = Request::builder()
    .method("POST")
    .uri("/mcp")
    .header("host", "127.0.0.1:7700")
    .header("content-type", "application/json")
    .header("accept", "application/json, text/event-stream")
    .header("mcp-protocol-version", "2026-07-28")
    .header("mcp-method", "tools/call")
    .header("mcp-name", name)
    .body(Body::from(body.to_string()))
    .unwrap();
  let resp = app.clone().oneshot(req).await.unwrap();
  let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
    .await
    .unwrap();
  let v: Value = serde_json::from_slice(&bytes).unwrap();
  let res = &v["result"];
  let text = res["content"][0]["text"].as_str().unwrap_or_default();
  if res["isError"] == true {
    json!({"error": text})
  } else {
    serde_json::from_str(text).unwrap()
  }
}

#[tokio::test]
async fn mcp_agents_search_by_meaning() {
  let dir = TestDir::new("srv-embed-mcp");
  let m = models(&dir);
  let db = Database::open(dir.path().join("db"), opts(&m)).unwrap();
  let app = muninn_server::router(AppState::new(
    std::sync::Arc::new(db),
    ServerConfig::default().mcp(McpMode::ReadWrite),
  ));
  let r = call(&app, "PUT", "/v1/collections/notes", SCHEMA).await;
  assert_eq!(r.0.as_u16(), 201, "{}", r.1);
  let r = call(
    &app,
    "PUT",
    "/v1/collections/plain",
    r#"{"text_fields": ["body"]}"#,
  )
  .await;
  assert_eq!(r.0.as_u16(), 201, "{}", r.1);
  // Agents write text only.
  let up = tool(
    &app,
    "upsert_documents",
    json!({"collection": "notes",
    "documents": [{"id": 1, "text": {"body": "the cat"}},
                  {"id": 2, "text": {"body": "a fast vector database"}}]}),
  )
  .await;
  assert_eq!(up["upserted"], 2, "{up}");
  tool(
    &app,
    "upsert_documents",
    json!({"collection": "plain",
    "documents": [{"id": 1, "text": {"body": "fast database"}}]}),
  )
  .await;
  let list = tool(&app, "list_collections", json!({})).await;
  let semantic: Vec<(String, bool)> = list["collections"]
    .as_array()
    .unwrap()
    .iter()
    .map(|c| {
      (
        c["name"].as_str().unwrap().to_string(),
        c["semantic_search"].as_bool().unwrap(),
      )
    })
    .collect();
  assert_eq!(
    semantic,
    [("notes".to_string(), true), ("plain".to_string(), false)]
  );
  // Hybrid by default where there is a model: a query with no word in
  // common with any document still finds them.
  let r = tool(
    &app,
    "search_text",
    json!({"collection": "notes",
    "query": "zzz", "k": 2}),
  )
  .await;
  assert_eq!(r["hits"].as_array().map(Vec::len), Some(2), "{r}");
  let r = tool(
    &app,
    "search_text",
    json!({"collection": "notes",
    "query": "zzz", "mode": "keyword"}),
  )
  .await;
  assert_eq!(r["hits"].as_array().map(Vec::len), Some(0), "{r}");
  let r = tool(
    &app,
    "search_text",
    json!({"collection": "notes",
    "query": "cat", "mode": "semantic", "k": 1}),
  )
  .await;
  assert_eq!(r["hits"].as_array().map(Vec::len), Some(1), "{r}");
  // Keywords only elsewhere; asking for meaning says why not.
  let r = tool(
    &app,
    "search_text",
    json!({"collection": "plain",
    "query": "database"}),
  )
  .await;
  assert_eq!(r["hits"][0]["id"], 1, "{r}");
  let r = tool(
    &app,
    "search_text",
    json!({"collection": "plain",
    "query": "database", "mode": "semantic"}),
  )
  .await;
  assert!(
    r["error"].as_str().unwrap().contains("no embedding model"),
    "{r}"
  );
}

fn muninn(args: &[&str]) -> std::process::Output {
  Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(args)
    .env_remove("MUNINN_MODELS")
    .output()
    .unwrap()
}

#[test]
fn command_line_embeds_and_searches() {
  let dir = TestDir::new("srv-embed-cli");
  let m = models(&dir);
  let ms = m.to_str().unwrap();
  // muninn embed: a model of one's own needs its pooling.
  let o = muninn(&["embed", "--models", ms, "--model", "tiny", "cat"]);
  assert!(!o.status.success());
  assert!(String::from_utf8_lossy(&o.stderr).contains("--pooling"));
  let o = muninn(&[
    "embed",
    "--models",
    ms,
    "--model",
    "tiny",
    "--pooling",
    "mean",
    "--max-tokens",
    "64",
    "cat",
    "the dog",
  ]);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  let v: Value = serde_json::from_slice(&o.stdout).unwrap();
  assert_eq!(v["dim"], 32);
  assert_eq!(v["vectors"].as_array().unwrap().len(), 2);
  // muninn import + search --mode.
  let data = dir.path().join("data");
  let schema = dir.path().join("schema.json");
  std::fs::write(&schema, SCHEMA).unwrap();
  let docs = dir.path().join("docs.jsonl");
  std::fs::write(
    &docs,
    "{\"id\": 1, \"text\": {\"body\": \"the cat\"}}\n\
     {\"id\": 2, \"text\": {\"body\": \"a fast vector database\"}}\n",
  )
  .unwrap();
  let d = data.to_str().unwrap();
  let o = muninn(&[
    "import",
    "--data",
    d,
    "--models",
    ms,
    "--collection",
    "notes",
    "--create-schema",
    schema.to_str().unwrap(),
    "-q",
    docs.to_str().unwrap(),
  ]);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  let o = muninn(&[
    "search",
    "--data",
    d,
    "--models",
    ms,
    "--collection",
    "notes",
    "--text",
    "zzz",
    "--mode",
    "semantic",
    "-k",
    "2",
  ]);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  let v: Value = serde_json::from_slice(&o.stdout).unwrap();
  assert_eq!(v["hits"].as_array().unwrap().len(), 2, "{v}");
  // muninn model list shows the known models.
  let o = muninn(&["model", "list", "--models", ms, "--json"]);
  assert!(o.status.success());
  let v: Value = serde_json::from_slice(&o.stdout).unwrap();
  let names: Vec<&str> = v["models"]
    .as_array()
    .unwrap()
    .iter()
    .map(|m| m["name"].as_str().unwrap())
    .collect();
  assert!(names.contains(&"bge-small-en-v1.5"), "{names:?}");
  // muninn model fetch refuses names it does not know.
  let o = muninn(&["model", "fetch", "--models", ms, "no-such-model"]);
  assert!(!o.status.success());
}

/// Without ONNX Runtime, embedding fails with an error that says what is
/// missing and how to provide it; everything else works.
#[test]
fn a_missing_onnxruntime_is_explained() {
  let dir = TestDir::new("srv-embed-no-ort");
  let m = models(&dir);
  let o = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(["embed", "--models", m.to_str().unwrap(), "--model", "tiny"])
    .args(["--pooling", "cls", "--max-tokens", "64", "cat"])
    .env(
      "ORT_DYLIB_PATH",
      dir.path().join("no-such-libonnxruntime.so"),
    )
    .output()
    .unwrap();
  assert!(!o.status.success());
  let err = String::from_utf8_lossy(&o.stderr);
  assert!(
    err.contains("ONNX Runtime") && err.contains("ORT_DYLIB_PATH"),
    "{err}"
  );
  // Without ORT_DYLIB_PATH several places are tried in turn; a failed
  // one must not break the next (it would panic in ort). The system may
  // have ONNX Runtime installed, so either outcome is fine, a crash not.
  let o = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(["embed", "--models", m.to_str().unwrap(), "--model", "tiny"])
    .args(["--pooling", "cls", "--max-tokens", "64", "cat"])
    .env_remove("ORT_DYLIB_PATH")
    .output()
    .unwrap();
  let err = String::from_utf8_lossy(&o.stderr);
  assert!(
    matches!(o.status.code(), Some(0 | 1)),
    "{:?}: {err}",
    o.status
  );
  assert!(!err.contains("panicked"), "{err}");
  let o = Command::new(env!("CARGO_BIN_EXE_muninn"))
    .args(["model", "list", "--models", m.to_str().unwrap()])
    .env(
      "ORT_DYLIB_PATH",
      dir.path().join("no-such-libonnxruntime.so"),
    )
    .output()
    .unwrap();
  assert!(o.status.success());
}
