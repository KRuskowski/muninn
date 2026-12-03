//! The MCP tools: what an agent can do with the database.
//!
//! Read tools (role `read` on the collection): `list_collections`,
//! `search_text`, `search_vector`, `find_similar`, `get_documents`,
//! `scan_documents`. Write tools (role `write`): `upsert_documents`,
//! `delete_documents`; offered only to callers that hold `write` on some
//! collection, on a server whose MCP mode and database allow writes.
//!
//! The tools parse and validate through the same code as the HTTP API
//! (`model::SearchRequest`, `model::ScanRequest`, `model::parse_upsert`,
//! `model::parse_delete`) and use the same collection handles and
//! permission checks, so a tool call does exactly what the matching
//! `/v1` request would. Results are compact JSON: search hits carry id,
//! score and payload; every result has the time taken (`took_us`).

use std::collections::BTreeMap;
use std::sync::LazyLock;
use std::time::Instant;

use muninn::{Document, Id, IdFilter};
use serde_json::{Map, Value, json};

use super::rpc::RpcError;
use super::{Caller, McpMode};
use crate::auth::policy::{Principal, Role};
use crate::auth::routes::Target;
use crate::error::{ApiError, ErrorCode};
use crate::model::{self, CompactHits, DocOut, ScanRequest, SearchRequest};
use crate::server::{AppState, micros};

/// Most hits a search tool returns, and documents a scan page or a fetch
/// returns: results go into a language model's context.
pub(crate) const MAX_RESULTS: u64 = 100;
/// Documents per scan page unless the call sets `limit`.
const DEFAULT_SCAN_LIMIT: u64 = 20;

/// One tool.
pub(crate) struct Tool {
  pub name: &'static str,
  /// Changes data (needs the write role).
  pub write: bool,
  /// Its definition, as `tools/list` shows it.
  pub definition: Value,
  run: fn(&AppState, &Principal, &Args<'_>) -> Result<Value, ApiError>,
}

/// The outcome of a call: the text for the model, and whether it is an
/// error the model may correct.
pub(crate) struct Outcome {
  pub ok: bool,
  pub text: String,
}

const COLLECTION: &str = "collection";

fn collection_schema() -> Value {
  json!({
    "type": "string",
    "minLength": 1,
    "description": "Name of the collection, as list_collections shows it.",
  })
}

/// The filter argument: the JSON filter language, briefly.
fn filter_schema(what: &str) -> Value {
  json!({
    "type": "object",
    "description": format!(
      "Optional payload filter: only {what} whose payload matches. One \
       operator per object: {{\"eq\": {{\"FIELD\": VALUE}}}}, \
       {{\"in\": {{\"FIELD\": [VALUE, ...]}}}}, {{\"range\": {{\"FIELD\": \
       {{\"gte\": 1, \"lt\": 9}}}}}} (gt, gte, lt, lte), \
       {{\"exists\": \"FIELD\"}}, {{\"and\": [FILTER, ...]}}, \
       {{\"or\": [FILTER, ...]}}, {{\"not\": FILTER}}. VALUE is a string, \
       number or boolean; a list-valued field matches if any element does. \
       FIELD must be one of the collection's filterable fields (see \
       list_collections). Example: {{\"and\": [{{\"eq\": {{\"lang\": \
       \"en\"}}}}, {{\"range\": {{\"year\": {{\"gte\": 2020}}}}}}]}}."
    ),
    "minProperties": 1,
    "maxProperties": 1,
    "properties": {
      "eq": {"type": "object", "minProperties": 1, "maxProperties": 1},
      "in": {"type": "object", "minProperties": 1, "maxProperties": 1},
      "range": {"type": "object", "minProperties": 1, "maxProperties": 1},
      "exists": {"type": "string"},
      "and": {"type": "array", "items": {"type": "object"}},
      "or": {"type": "array", "items": {"type": "object"}},
      "not": {"type": "object"},
    },
    "additionalProperties": false,
  })
}

fn k_schema() -> Value {
  json!({
    "type": "integer",
    "minimum": 1,
    "maximum": MAX_RESULTS,
    "default": 10,
    "description": "Number of hits to return, best first.",
  })
}

fn with_payload_schema() -> Value {
  json!({
    "type": "boolean",
    "default": true,
    "description": "Return each hit's payload (stored JSON). Set false to \
      get only ids and scores.",
  })
}

fn ef_schema() -> Value {
  json!({
    "type": "integer",
    "minimum": 1,
    "description": "Optional search effort of the vector index: larger \
      finds more of the true nearest neighbours, more slowly. Leave it out \
      unless results look incomplete.",
  })
}

fn id_schema() -> Value {
  json!({
    "anyOf": [
      {"type": "string"},
      {"type": "integer", "minimum": 0},
    ],
    "description": "A document id: a string, or a non-negative integer \
      (\"7\" and 7 are different ids).",
  })
}

fn ids_schema(what: &str) -> Value {
  json!({
    "type": "array",
    "items": id_schema(),
    "minItems": 1,
    "maxItems": MAX_RESULTS,
    "description": what,
  })
}

fn with_vector_schema() -> Value {
  json!({
    "type": "boolean",
    "default": false,
    "description": "Also return each document's vector (long; usually not \
      needed).",
  })
}

fn object(properties: Value, required: &[&str]) -> Value {
  json!({
    "type": "object",
    "properties": properties,
    "required": required,
    "additionalProperties": false,
  })
}

fn annotations(title: &str, write: bool, destructive: bool) -> Value {
  json!({
    "title": title,
    "readOnlyHint": !write,
    "destructiveHint": destructive,
    "idempotentHint": true,
    "openWorldHint": false,
  })
}

fn define(
  name: &'static str,
  title: &str,
  description: &str,
  input: Value,
  write: bool,
  destructive: bool,
  run: fn(&AppState, &Principal, &Args<'_>) -> Result<Value, ApiError>,
) -> Tool {
  Tool {
    name,
    write,
    definition: json!({
      "name": name,
      "title": title,
      "description": description,
      "inputSchema": input,
      "annotations": annotations(title, write, destructive),
    }),
    run,
  }
}

/// Every tool, in the order `tools/list` shows them.
pub(crate) static TOOLS: LazyLock<Vec<Tool>> = LazyLock::new(|| {
  vec![
    define(
      "list_collections",
      "List collections",
      "Lists the collections you may read, with their settings and sizes: \
       the text fields (searchable with search_text), the vector dimension \
       and metric (for search_vector), the filterable payload fields and \
       their kinds (for filters), and the number of documents. Call this \
       first.",
      object(json!({}), &[]),
      false,
      false,
      list_collections,
    ),
    define(
      "search_text",
      "Full-text search",
      "Searches a collection's text fields for keywords (BM25 ranking, \
       words are matched after lowercasing; no phrase or boolean syntax). \
       Returns the best hits with id, score and payload. Use get_documents \
       to read a hit's text.",
      object(
        json!({
          "collection": collection_schema(),
          "query": {
            "type": "string",
            "minLength": 1,
            "description": "The words to search for.",
          },
          "k": k_schema(),
          "filter": filter_schema("documents"),
          "fields": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "Optional: search only these text fields \
              (default: all of the collection's text fields).",
          },
          "boost": {
            "type": "object",
            "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
            "description": "Optional per-field weights of the score, e.g. \
              {\"title\": 4} makes a match in the title count four times as \
              much. Fields must be searched by the query.",
          },
          "with_payload": with_payload_schema(),
        }),
        &[COLLECTION, "query"],
      ),
      false,
      false,
      search_text,
    ),
    define(
      "search_vector",
      "Vector search",
      "Finds the documents whose vectors are nearest to a query vector \
       (an embedding with exactly the collection's dimension, made by the \
       same model as the stored vectors). Returns the best hits with id, \
       score (higher is closer) and payload.",
      object(
        json!({
          "collection": collection_schema(),
          "vector": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "description": "The query vector; its length must equal the \
              collection's vector dimension.",
          },
          "k": k_schema(),
          "filter": filter_schema("documents"),
          "ef": ef_schema(),
          "with_payload": with_payload_schema(),
        }),
        &[COLLECTION, "vector"],
      ),
      false,
      false,
      search_vector,
    ),
    define(
      "find_similar",
      "Find similar documents",
      "Finds the documents most similar to a stored document, by its \
       vector (the document itself is left out). The collection must have \
       a vector field and the document a vector.",
      object(
        json!({
          "collection": collection_schema(),
          "id": id_schema(),
          "k": k_schema(),
          "filter": filter_schema("documents"),
          "ef": ef_schema(),
          "with_payload": with_payload_schema(),
        }),
        &[COLLECTION, "id"],
      ),
      false,
      false,
      find_similar,
    ),
    define(
      "get_documents",
      "Get documents",
      "Fetches documents by id: their text fields and payload (and vector \
       if asked). Ids that do not exist are listed under \"missing\".",
      object(
        json!({
          "collection": collection_schema(),
          "ids": ids_schema("The ids of the documents to fetch."),
          "with_vector": with_vector_schema(),
        }),
        &[COLLECTION, "ids"],
      ),
      false,
      false,
      get_documents,
    ),
    define(
      "scan_documents",
      "Page through documents",
      "Lists a collection's documents in the order they were written, \
       optionally only those matching a filter, one page at a time. Pass \
       the returned \"next\" as cursor to get the following page; \"next\" \
       is null after the last page. After a compaction a cursor may repeat \
       documents (never skips any).",
      object(
        json!({
          "collection": collection_schema(),
          "filter": filter_schema("documents"),
          "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_RESULTS,
            "default": DEFAULT_SCAN_LIMIT,
            "description": "Documents per page.",
          },
          "cursor": {
            "type": "string",
            "description": "The \"next\" of the previous page; leave it \
              out for the first page.",
          },
          "with_vector": with_vector_schema(),
        }),
        &[COLLECTION],
      ),
      false,
      false,
      scan_documents,
    ),
    define(
      "upsert_documents",
      "Add or replace documents",
      "Adds documents to a collection; a document whose id exists is \
       replaced entirely. All documents of one call are stored together or \
       not at all.",
      object(
        json!({
          "collection": collection_schema(),
          "documents": {
            "type": "array",
            "minItems": 1,
            "items": {
              "type": "object",
              "properties": {
                "id": id_schema(),
                "vector": {
                  "type": "array",
                  "items": {"type": "number"},
                  "description": "The document's embedding, exactly the \
                    collection's dimension. Required if the collection has \
                    a vector field.",
                },
                "text": {
                  "type": "object",
                  "additionalProperties": {"type": "string"},
                  "description": "Text per text field, e.g. {\"title\": \
                    \"...\", \"body\": \"...\"}; only the collection's text \
                    fields.",
                },
                "payload": {
                  "type": "object",
                  "description": "JSON stored with the document and \
                    returned by searches; filters match its filterable \
                    fields.",
                },
              },
              "required": ["id"],
              "additionalProperties": false,
            },
            "description": "The documents to store.",
          },
        }),
        &[COLLECTION, "documents"],
      ),
      true,
      true,
      upsert_documents,
    ),
    define(
      "delete_documents",
      "Delete documents",
      "Deletes documents by id. Ids that do not exist are ignored; the \
       result says how many documents were deleted.",
      object(
        json!({
          "collection": collection_schema(),
          "ids": {
            "type": "array",
            "items": id_schema(),
            "minItems": 1,
            "description": "The ids of the documents to delete.",
          },
        }),
        &[COLLECTION, "ids"],
      ),
      true,
      true,
      delete_documents,
    ),
  ]
});

/// Why `caller` gets no write tools, if it gets none.
fn writes_refused(st: &AppState, caller: &Caller) -> Option<String> {
  if st.cfg.mcp != McpMode::ReadWrite {
    return Some("this server offers only the read tools over MCP".into());
  }
  if st.db.is_read_only() {
    return Some("this server serves its database read-only".into());
  }
  if caller.read_only {
    return Some("this connection asked for the read tools only".into());
  }
  if !caller.principal.allows_some(Role::Write) {
    return Some(format!(
      "{} has no write role on any collection",
      caller.principal.describe()
    ));
  }
  None
}

/// The definitions of the tools `caller` may use.
pub(crate) fn list(st: &AppState, caller: &Caller) -> Vec<Value> {
  let writes = writes_refused(st, caller).is_none();
  TOOLS
    .iter()
    .filter(|t| writes || !t.write)
    .map(|t| t.definition.clone())
    .collect()
}

/// Calls tool `name`. Tools `caller` is not offered are a protocol error
/// (as unknown tools are); everything else is an [`Outcome`].
pub(crate) fn call(
  st: &AppState,
  caller: &Caller,
  name: &str,
  args: &Map<String, Value>,
) -> Result<Outcome, RpcError> {
  let Some(tool) = TOOLS.iter().find(|t| t.name == name) else {
    return Err(RpcError::params(format!(
      "unknown tool {name:?}; tools/list shows the tools of this server"
    )));
  };
  if tool.write
    && let Some(why) = writes_refused(st, caller)
  {
    return Err(RpcError::params(format!(
      "tool {name:?} is not available: {why}"
    )));
  }
  let start = Instant::now();
  let a = Args(args);
  let r = (tool.run)(st, &caller.principal, &a);
  audit(st, caller, name, a.collection_name(), &r, start);
  Ok(match r {
    Ok(mut v) => {
      v["took_us"] = json!(micros(start.elapsed()));
      Outcome {
        ok: true,
        text: v.to_string(),
      }
    }
    Err(e) => Outcome {
      ok: false,
      text: format!("{}: {}", e.code.as_str(), e.message),
    },
  })
}

/// One audit line per tool call, like the HTTP API's per request, when
/// the access file turns the audit log on.
fn audit(
  st: &AppState,
  caller: &Caller,
  tool: &str,
  collection: Option<&str>,
  r: &Result<Value, ApiError>,
  start: Instant,
) {
  let Some(access) = &st.cfg.access else {
    return;
  };
  if !access.current().audit {
    return;
  }
  let p = &caller.principal;
  let (issuer, subject) = p
    .token
    .as_ref()
    .map_or(("-", "-"), |(i, s)| (i.as_str(), s.as_str()));
  let status = match r {
    Ok(_) => 200,
    Err(e) => e.code.status().as_u16(),
  };
  tracing::info!(
    target: crate::auth::AUDIT_TARGET,
    kind = p.kind.name(),
    principal = ?p.name,
    subject = ?subject,
    issuer = ?issuer,
    method = %"MCP",
    route = ?"/mcp",
    tool = ?tool,
    collection = ?collection.unwrap_or("-"),
    status,
    duration_us = micros(start.elapsed()),
    peer = %caller.peer.as_deref().unwrap_or("-"),
    "audit"
  );
}

// ---------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------

/// A call's arguments, read with messages naming the argument.
struct Args<'a>(&'a Map<String, Value>);

fn invalid(message: impl Into<String>) -> ApiError {
  ApiError::invalid(message)
}

impl Args<'_> {
  /// Refuses arguments other than `allowed`.
  fn only(&self, allowed: &[&str]) -> Result<(), ApiError> {
    match self.0.keys().find(|k| !allowed.contains(&k.as_str())) {
      Some(k) => Err(invalid(format!(
        "unknown argument {k:?}; this tool takes {}",
        allowed.join(", ")
      ))),
      None => Ok(()),
    }
  }

  fn get(&self, name: &str) -> Option<&Value> {
    self.0.get(name).filter(|v| !v.is_null())
  }

  fn collection_name(&self) -> Option<&str> {
    self.0.get(COLLECTION).and_then(Value::as_str)
  }

  fn string(&self, name: &str) -> Result<Option<String>, ApiError> {
    match self.get(name) {
      None => Ok(None),
      Some(Value::String(s)) => Ok(Some(s.clone())),
      Some(_) => Err(invalid(format!("{name} must be a string"))),
    }
  }

  fn required_string(&self, name: &str) -> Result<String, ApiError> {
    match self.string(name)? {
      Some(s) if !s.is_empty() => Ok(s),
      _ => Err(invalid(format!("{name} is required (a non-empty string)"))),
    }
  }

  fn bool(&self, name: &str, default: bool) -> Result<bool, ApiError> {
    match self.get(name) {
      None => Ok(default),
      Some(Value::Bool(b)) => Ok(*b),
      Some(_) => Err(invalid(format!("{name} must be true or false"))),
    }
  }

  fn count(
    &self,
    name: &str,
    default: u64,
    max: u64,
  ) -> Result<usize, ApiError> {
    let n = match self.get(name) {
      None => default,
      Some(v) => {
        v.as_u64()
          .filter(|n| (1..=max).contains(n))
          .ok_or_else(|| {
            invalid(format!("{name} must be a whole number from 1 to {max}"))
          })?
      }
    };
    Ok(usize::try_from(n).unwrap_or(usize::MAX))
  }

  fn optional_count(&self, name: &str) -> Result<Option<usize>, ApiError> {
    match self.get(name) {
      None => Ok(None),
      Some(v) => v
        .as_u64()
        .filter(|n| *n >= 1)
        .and_then(|n| usize::try_from(n).ok())
        .map(Some)
        .ok_or_else(|| invalid(format!("{name} must be a positive integer"))),
    }
  }

  fn filter(&self) -> Option<Value> {
    self.get("filter").cloned()
  }

  fn ids(&self, name: &str, max: Option<u64>) -> Result<Vec<Id>, ApiError> {
    let Some(Value::Array(a)) = self.get(name) else {
      return Err(invalid(format!("{name} is required (an array of ids)")));
    };
    if a.is_empty() {
      return Err(invalid(format!("{name} must name at least one id")));
    }
    if let Some(max) = max
      && a.len() as u64 > max
    {
      return Err(invalid(format!(
        "{name} names {} ids; at most {max} per call",
        a.len()
      )));
    }
    a.iter()
      .enumerate()
      .map(|(i, v)| Ok(model::parse_id_value(&format!("{name}[{i}]"), v)?))
      .collect()
  }
}

// ---------------------------------------------------------------------
// The tools
// ---------------------------------------------------------------------

/// The collection named by the call, after checking that `p` holds
/// `role` on it (before looking it up, like the HTTP API: no hint
/// whether a collection one may not use exists).
fn collection(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
  role: Role,
) -> Result<muninn::Collection, ApiError> {
  let name = a.required_string(COLLECTION)?;
  if !p.allows(role, Some(&name)) {
    return Err(crate::auth::forbidden(
      p,
      role,
      Target::Collection,
      Some(&name),
    ));
  }
  st.collection_blocking(&name)
}

fn list_collections(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[])?;
  let mut out = Vec::new();
  let mut unavailable = Map::new();
  let mut names = st.db.list_collections()?;
  names.retain(|n| p.can_read(n));
  for name in names {
    let r = st
      .collection_blocking(&name)
      .and_then(|c| Ok((c.stats_without_residency()?, c)));
    match r {
      Ok((s, c)) => out.push(json!({
        "name": name,
        "documents": s.live_docs,
        "deleted_documents": s.deleted_docs,
        "segments": s.segments.len(),
        "schema": model::schema_to_json(c.schema()),
      })),
      // Dropped since the listing.
      Err(e) if e.code == ErrorCode::NotFound => {}
      Err(e) => {
        unavailable.insert(name, Value::String(e.message));
      }
    }
  }
  if let Value::Object(m) = model::unavailable_json(&st.db) {
    for (name, why) in m {
      if p.can_read(&name) {
        unavailable.insert(name, why);
      }
    }
  }
  Ok(json!({"collections": out, "unavailable": unavailable}))
}

/// Runs `req` on the collection; the hits as JSON.
fn run_search(
  c: &muninn::Collection,
  req: SearchRequest,
  exclude: Option<Id>,
) -> Result<Value, ApiError> {
  let mut q = req.into_query()?;
  if let Some(id) = exclude {
    q = q.id_filter(IdFilter::ids([id]).not());
  }
  let hits = c.search(&q)?;
  let hits = serde_json::to_value(CompactHits(&hits))
    .map_err(|e| ApiError::internal(format!("encoding hits: {e}")))?;
  Ok(json!({"hits": hits}))
}

fn search_text(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[
    COLLECTION,
    "query",
    "k",
    "filter",
    "fields",
    "boost",
    "with_payload",
  ])?;
  let fields = match a.get("fields") {
    None => None,
    Some(v) => Some(
      serde_json::from_value::<Vec<String>>(v.clone())
        .map_err(|_| invalid("fields must be an array of strings"))?,
    ),
  };
  let boost = match a.get("boost") {
    None => None,
    Some(v) => Some(
      serde_json::from_value::<BTreeMap<String, f64>>(v.clone()).map_err(
        |_| invalid("boost must be an object of field names to numbers"),
      )?,
    ),
  };
  let req = SearchRequest {
    text: Some(a.required_string("query")?),
    k: Some(a.count("k", 10, MAX_RESULTS)?),
    filter: a.filter(),
    fields,
    boost,
    with_payload: a.bool("with_payload", true)?,
    ..SearchRequest::default()
  };
  let c = collection(st, p, a, Role::Read)?;
  run_search(&c, req, None)
}

/// A vector argument: finite numbers.
fn vector(v: Option<&Value>) -> Result<Vec<f32>, ApiError> {
  let Some(Value::Array(a)) = v else {
    return Err(invalid("vector is required (an array of numbers)"));
  };
  a.iter()
    .enumerate()
    .map(|(i, x)| {
      x.as_f64()
        .map(|f| f as f32)
        .filter(|f| f.is_finite())
        .ok_or_else(|| invalid(format!("vector[{i}] must be a finite number")))
    })
    .collect()
}

fn search_vector(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[COLLECTION, "vector", "k", "filter", "ef", "with_payload"])?;
  let req = SearchRequest {
    vector: Some(vector(a.get("vector"))?),
    k: Some(a.count("k", 10, MAX_RESULTS)?),
    ef: a.optional_count("ef")?,
    filter: a.filter(),
    with_payload: a.bool("with_payload", true)?,
    ..SearchRequest::default()
  };
  let c = collection(st, p, a, Role::Read)?;
  run_search(&c, req, None)
}

fn id_text(id: &Id) -> String {
  match id {
    Id::U64(n) => n.to_string(),
    Id::Str(s) => format!("{s:?}"),
  }
}

fn find_similar(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[COLLECTION, "id", "k", "filter", "ef", "with_payload"])?;
  let Some(id) = a.get("id") else {
    return Err(invalid(
      "id is required (a string or a non-negative integer)",
    ));
  };
  let id = model::parse_id_value("id", id)?;
  let k = a.count("k", 10, MAX_RESULTS)?;
  let ef = a.optional_count("ef")?;
  let with_payload = a.bool("with_payload", true)?;
  let c = collection(st, p, a, Role::Read)?;
  if c.schema().vector.is_none() {
    return Err(invalid(format!(
      "collection {:?} has no vector field; use search_text",
      c.name()
    )));
  }
  let Some(doc) = c.get(&id)? else {
    return Err(ApiError::not_found(format!(
      "document {} not found in collection {:?}",
      id_text(&id),
      c.name()
    )));
  };
  let Some(v) = doc.vector else {
    return Err(invalid(format!("document {} has no vector", id_text(&id))));
  };
  let req = SearchRequest {
    vector: Some(v),
    k: Some(k),
    ef,
    filter: a.filter(),
    with_payload,
    ..SearchRequest::default()
  };
  run_search(&c, req, Some(id))
}

/// Documents as JSON, without their vectors unless `with_vector`.
fn docs_json(docs: &[Document], with_vector: bool) -> Vec<Value> {
  docs
    .iter()
    .map(|d| {
      let mut v = serde_json::to_value(DocOut(d)).unwrap_or(Value::Null);
      if let Value::Object(m) = &mut v {
        match (&d.vector, with_vector) {
          (Some(x), true) => {
            let short: Vec<f64> =
              x.iter().map(|f| model::short_f64(*f)).collect();
            m.insert("vector".into(), json!(short));
          }
          _ => {
            m.remove("vector");
          }
        }
      }
      v
    })
    .collect()
}

fn get_documents(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[COLLECTION, "ids", "with_vector"])?;
  let ids = a.ids("ids", Some(MAX_RESULTS))?;
  let with_vector = a.bool("with_vector", false)?;
  let c = collection(st, p, a, Role::Read)?;
  let mut found = Vec::new();
  let mut missing = Vec::new();
  for id in &ids {
    match c.get(id)? {
      Some(d) => found.push(d),
      None => missing.push(model::id_to_json(id)),
    }
  }
  Ok(json!({
    "documents": docs_json(&found, with_vector),
    "missing": missing,
  }))
}

fn scan_documents(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[COLLECTION, "filter", "limit", "cursor", "with_vector"])?;
  let req = ScanRequest {
    filter: a.filter(),
    limit: Some(a.count("limit", DEFAULT_SCAN_LIMIT, MAX_RESULTS)?),
    cursor: a.string("cursor")?,
  };
  let with_vector = a.bool("with_vector", false)?;
  let (filter, cursor, limit) = req.into_parts()?;
  let c = collection(st, p, a, Role::Read)?;
  let page = c.scan_page(filter.as_ref(), cursor.as_ref(), limit)?;
  Ok(json!({
    "documents": docs_json(&page.documents, with_vector),
    "next": page.next.as_ref().map(|c| c.to_string()),
  }))
}

/// The collection a write tool writes, after the read-only and role
/// checks.
fn writable(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<muninn::Collection, ApiError> {
  st.check_writable()?;
  collection(st, p, a, Role::Write)
}

fn upsert_documents(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[COLLECTION, "documents"])?;
  let Some(Value::Array(docs)) = a.get("documents") else {
    return Err(invalid("documents is required (an array of documents)"));
  };
  if docs.is_empty() {
    return Err(invalid("documents must hold at least one document"));
  }
  let c = writable(st, p, a)?;
  // The HTTP API's parser, so documents are read exactly like a POST to
  // /v1/collections/{name}/documents.
  let body = json!({"documents": docs}).to_string();
  let docs = model::parse_upsert(body.as_bytes())?;
  c.upsert(&docs)?;
  Ok(json!({"upserted": docs.len()}))
}

fn delete_documents(
  st: &AppState,
  p: &Principal,
  a: &Args<'_>,
) -> Result<Value, ApiError> {
  a.only(&[COLLECTION, "ids"])?;
  let ids = a.ids("ids", None)?;
  let c = writable(st, p, a)?;
  let deleted = c.delete_counted(&ids)?;
  Ok(json!({"requested": ids.len(), "deleted": deleted}))
}
