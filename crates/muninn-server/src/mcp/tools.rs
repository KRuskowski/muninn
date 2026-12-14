//! The MCP tools: what an agent can do with the database.
//!
//! Read tools (role `read` on the collection): `list_collections`,
//! `search_text` (by meaning and keywords in collections with an
//! embedding model, by keywords elsewhere), `search_vector`,
//! `find_similar`, `get_documents`, `scan_documents`. Write tools (role `write`): `upsert_documents`,
//! `delete_documents`; offered only to callers that hold `write` on some
//! collection, on a server whose MCP mode and database allow writes.
//!
//! Arguments are read straight from the request's text into typed
//! structs (vectors with the HTTP API's fast parser, documents with its
//! document parser), so a tool call takes about the memory of the
//! matching `/v1` request. The tools validate through the same code as
//! the HTTP API (`model::SearchRequest`, `model::ScanRequest`,
//! `model::parse_documents`) and use the same collection handles and
//! permission checks, so a tool call does exactly what the matching
//! `/v1` request would. Results are compact JSON: search hits carry id,
//! score and payload; every result has the time taken (`took_us`).

use std::collections::BTreeMap;
use std::sync::LazyLock;
use std::time::Instant;

use muninn::{Document, Id, IdFilter};
use serde::Deserialize;
use serde::de::{Deserializer, SeqAccess, Visitor};
use serde_json::value::RawValue;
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
  run: fn(&AppState, &Principal, &str) -> Result<Value, ApiError>,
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
      "eq": {
        "type": "object", "minProperties": 1, "maxProperties": 1,
        "description": "{\"FIELD\": VALUE}: the field equals VALUE.",
      },
      "in": {
        "type": "object", "minProperties": 1, "maxProperties": 1,
        "description": "{\"FIELD\": [VALUE, ...]}: the field equals one \
          of the values.",
      },
      "range": {
        "type": "object", "minProperties": 1, "maxProperties": 1,
        "description": "{\"FIELD\": {\"gte\": N, \"lt\": N}}: bounds \
          (gt, gte, lt, lte) on a number field.",
      },
      "exists": {
        "type": "string",
        "description": "FIELD: the payload has the field.",
      },
      "and": {
        "type": "array", "items": {"type": "object"},
        "description": "[FILTER, ...]: every filter matches.",
      },
      "or": {
        "type": "array", "items": {"type": "object"},
        "description": "[FILTER, ...]: some filter matches.",
      },
      "not": {
        "type": "object",
        "description": "FILTER: the filter does not match.",
      },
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
  run: fn(&AppState, &Principal, &str) -> Result<Value, ApiError>,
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
       and metric (for search_vector), the embedding model if any \
       (\"semantic_search\": true means search_text finds documents by \
       meaning, not only by their words), the filterable payload fields \
       and their kinds (for filters), and the number of documents. Call \
       this first.",
      object(json!({}), &[]),
      false,
      false,
      list_collections,
    ),
    define(
      "search_text",
      "Text search",
      "Searches a collection with a text query. In a collection with an \
       embedding model (list_collections shows \"semantic_search\": true) \
       it finds documents by meaning as well as by their words (mode \
       \"hybrid\", the default there): write the query as a question or \
       a description of what you look for. Elsewhere it matches keywords \
       (BM25 ranking, words matched after lowercasing; no phrase or \
       boolean syntax). Returns the best hits with id, score and payload. \
       Use get_documents to read a hit's text.",
      object(
        json!({
          "collection": collection_schema(),
          "query": {
            "type": "string",
            "minLength": 1,
            "description": "What to search for: words, or (with an \
              embedding model) a question or description.",
          },
          "mode": {
            "type": "string",
            "enum": ["hybrid", "semantic", "keyword"],
            "description": "Optional: \"hybrid\" (meaning and words, \
              fused; the default in collections with an embedding model), \
              \"semantic\" (meaning only), \"keyword\" (words only, BM25; \
              the default elsewhere and the only mode there).",
          },
          "k": k_schema(),
          "filter": filter_schema("documents"),
          "fields": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "Optional: match words only in these text \
              fields (default: all of the collection's text fields).",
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
                    collection's dimension. Leave it out in a collection \
                    with an embedding model: muninn computes it from the \
                    text. Required in other collections with a vector \
                    field.",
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

/// The longest tool name an audit line repeats.
const AUDIT_NAME_MAX: usize = 128;

/// Calls tool `name`. Tools `caller` is not offered are a protocol error
/// (as unknown tools are); everything else is an [`Outcome`]. Every call
/// is audited, refused and unknown ones included.
pub(crate) fn call(
  st: &AppState,
  caller: &Caller,
  name: &str,
  args: &RawValue,
) -> Result<Outcome, RpcError> {
  let start = Instant::now();
  let collection = collection_of(args);
  let Some(tool) = TOOLS.iter().find(|t| t.name == name) else {
    let e = ApiError::not_found(format!("unknown tool {name:?}"));
    audit(st, caller, name, collection.as_deref(), &Err(e), start);
    return Err(RpcError::params(format!(
      "unknown tool {name:?}; tools/list shows the tools of this server"
    )));
  };
  if tool.write
    && let Some(why) = writes_refused(st, caller)
  {
    let e = ApiError::new(ErrorCode::Forbidden, why.clone());
    audit(st, caller, name, collection.as_deref(), &Err(e), start);
    return Err(RpcError::params(format!(
      "tool {name:?} is not available: {why}"
    )));
  }
  let r = (tool.run)(st, &caller.principal, args.get());
  audit(st, caller, name, collection.as_deref(), &r, start);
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

/// The `collection` argument, for the audit log, if the arguments name
/// one (other members are skipped without being parsed).
fn collection_of(args: &RawValue) -> Option<String> {
  #[derive(Deserialize)]
  struct C {
    #[serde(default)]
    collection: Option<Value>,
  }
  let c: C = serde_json::from_str(args.get()).ok()?;
  match c.collection {
    Some(Value::String(s)) => Some(s),
    _ => None,
  }
}

/// One audit line per tool call, like the HTTP API's per request, when
/// the access file turns the audit log on. Refused calls are logged with
/// the status the HTTP API gives such a refusal (403, 404 for an unknown
/// tool).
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
  let mut short: String = tool.chars().take(AUDIT_NAME_MAX).collect();
  if short.len() < tool.len() {
    short.push_str("...");
  }
  let tool = short;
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

fn invalid(message: impl Into<String>) -> ApiError {
  ApiError::invalid(message)
}

/// Reads a tool's arguments into `T`, with the argument at fault named.
fn args<'a, T: Deserialize<'a>>(text: &'a str) -> Result<T, ApiError> {
  serde_json::from_str(text).map_err(|e| invalid(format!("arguments: {e}")))
}

/// `n` (default `default`) within 1 to `max`.
fn count(
  name: &str,
  n: Option<u64>,
  default: u64,
  max: u64,
) -> Result<usize, ApiError> {
  let n = n.unwrap_or(default);
  if !(1..=max).contains(&n) {
    return Err(invalid(format!(
      "{name} must be a whole number from 1 to {max}"
    )));
  }
  Ok(usize::try_from(n).unwrap_or(usize::MAX))
}

/// An optional positive count.
fn positive(name: &str, n: Option<u64>) -> Result<Option<usize>, ApiError> {
  match n {
    None => Ok(None),
    Some(0) => Err(invalid(format!("{name} must be a positive integer"))),
    Some(n) => Ok(Some(usize::try_from(n).unwrap_or(usize::MAX))),
  }
}

/// A list of ids that stops reading after [`MAX_RESULTS`] of them.
struct FewIds(Vec<Id>);

impl<'de> Deserialize<'de> for FewIds {
  fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
    struct V;
    impl<'de> Visitor<'de> for V {
      type Value = FewIds;
      fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "an array of at most {MAX_RESULTS} document ids")
      }
      fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut a: A,
      ) -> Result<FewIds, A::Error> {
        let mut out = Vec::new();
        while let Some(id) = a.next_element::<model::IdIn>()? {
          if out.len() as u64 == MAX_RESULTS {
            return Err(serde::de::Error::custom(format!(
              "ids names more than {MAX_RESULTS} ids; at most \
               {MAX_RESULTS} per call"
            )));
          }
          out.push(id.0);
        }
        Ok(FewIds(out))
      }
    }
    d.deserialize_seq(V)
  }
}

fn required_collection(name: &str) -> Result<&str, ApiError> {
  if name.is_empty() {
    return Err(invalid("collection must name a collection"));
  }
  Ok(name)
}

// ---------------------------------------------------------------------
// The tools
// ---------------------------------------------------------------------

/// The collection `name`, after checking that `p` holds `role` on it
/// (before looking it up, like the HTTP API: no hint whether a collection
/// one may not use exists).
fn collection(
  st: &AppState,
  p: &Principal,
  name: &str,
  role: Role,
) -> Result<muninn::Collection, ApiError> {
  let name = required_collection(name)?;
  if !p.allows(role, Some(name)) {
    return Err(crate::auth::forbidden(
      p,
      role,
      Target::Collection,
      Some(name),
    ));
  }
  st.collection_blocking(name)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoArgs {}

fn list_collections(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let NoArgs {} = args(a)?;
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
        "semantic_search": c.schema().embedding.is_some(),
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchTextArgs {
  collection: String,
  query: String,
  mode: Option<String>,
  k: Option<u64>,
  filter: Option<Value>,
  fields: Option<Vec<String>>,
  boost: Option<BTreeMap<String, f64>>,
  with_payload: Option<bool>,
}

fn search_text(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: SearchTextArgs = args(a)?;
  if a.query.is_empty() {
    return Err(invalid("query must not be empty"));
  }
  let k = count("k", a.k, 10, MAX_RESULTS)?;
  let c = collection(st, p, &a.collection, Role::Read)?;
  let semantic = c.schema().embedding.is_some();
  let mode = match a.mode.as_deref() {
    None if semantic => "hybrid",
    None | Some("keyword") => "keyword",
    Some(m @ ("semantic" | "hybrid")) if semantic => m,
    Some("semantic" | "hybrid") => {
      return Err(invalid(format!(
        "collection {:?} has no embedding model, so it can be searched by \
         keywords only (mode \"keyword\")",
        c.name()
      )));
    }
    Some(m) => {
      return Err(invalid(format!(
        "mode must be \"hybrid\", \"semantic\" or \"keyword\", got {m:?}"
      )));
    }
  };
  let req = SearchRequest {
    text: Some(a.query),
    mode: Some(mode.to_string()),
    k: Some(k),
    filter: a.filter,
    fields: a.fields,
    boost: a.boost,
    with_payload: a.with_payload.unwrap_or(true),
    ..SearchRequest::default()
  };
  run_search(&c, req, None)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchVectorArgs {
  collection: String,
  /// Parsed from its text like `/v1` vectors: no intermediate tree.
  #[serde(default, deserialize_with = "model::de_fast_vector")]
  vector: Option<Vec<f32>>,
  k: Option<u64>,
  filter: Option<Value>,
  ef: Option<u64>,
  with_payload: Option<bool>,
}

fn search_vector(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: SearchVectorArgs = args(a)?;
  let Some(vector) = a.vector else {
    return Err(invalid("vector is required (an array of numbers)"));
  };
  let req = SearchRequest {
    vector: Some(vector),
    k: Some(count("k", a.k, 10, MAX_RESULTS)?),
    ef: positive("ef", a.ef)?,
    filter: a.filter,
    with_payload: a.with_payload.unwrap_or(true),
    ..SearchRequest::default()
  };
  let c = collection(st, p, &a.collection, Role::Read)?;
  run_search(&c, req, None)
}

fn id_text(id: &Id) -> String {
  match id {
    Id::U64(n) => n.to_string(),
    Id::Str(s) => format!("{s:?}"),
  }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FindSimilarArgs {
  collection: String,
  id: model::IdIn,
  k: Option<u64>,
  filter: Option<Value>,
  ef: Option<u64>,
  with_payload: Option<bool>,
}

fn find_similar(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: FindSimilarArgs = args(a)?;
  let id = a.id.0;
  let k = count("k", a.k, 10, MAX_RESULTS)?;
  let ef = positive("ef", a.ef)?;
  let c = collection(st, p, &a.collection, Role::Read)?;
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
    filter: a.filter,
    with_payload: a.with_payload.unwrap_or(true),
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetArgs {
  collection: String,
  ids: FewIds,
  with_vector: Option<bool>,
}

fn get_documents(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: GetArgs = args(a)?;
  if a.ids.0.is_empty() {
    return Err(invalid("ids must name at least one id"));
  }
  let c = collection(st, p, &a.collection, Role::Read)?;
  let mut found = Vec::new();
  let mut missing = Vec::new();
  for id in &a.ids.0 {
    match c.get(id)? {
      Some(d) => found.push(d),
      None => missing.push(model::id_to_json(id)),
    }
  }
  Ok(json!({
    "documents": docs_json(&found, a.with_vector.unwrap_or(false)),
    "missing": missing,
  }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScanArgs {
  collection: String,
  filter: Option<Value>,
  limit: Option<u64>,
  cursor: Option<String>,
  with_vector: Option<bool>,
}

fn scan_documents(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: ScanArgs = args(a)?;
  let req = ScanRequest {
    filter: a.filter,
    limit: Some(count("limit", a.limit, DEFAULT_SCAN_LIMIT, MAX_RESULTS)?),
    cursor: a.cursor,
  };
  let (filter, cursor, limit) = req.into_parts()?;
  let c = collection(st, p, &a.collection, Role::Read)?;
  let page = c.scan_page(filter.as_ref(), cursor.as_ref(), limit)?;
  Ok(json!({
    "documents": docs_json(&page.documents, a.with_vector.unwrap_or(false)),
    "next": page.next.as_ref().map(|c| c.to_string()),
  }))
}

/// The collection a write tool writes, after the read-only and role
/// checks.
fn writable(
  st: &AppState,
  p: &Principal,
  name: &str,
) -> Result<muninn::Collection, ApiError> {
  st.check_writable()?;
  collection(st, p, name, Role::Write)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpsertArgs<'a> {
  collection: String,
  /// Kept as text and parsed by the HTTP API's document parser.
  #[serde(borrow)]
  documents: &'a RawValue,
}

fn upsert_documents(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: UpsertArgs<'_> = args(a)?;
  let c = writable(st, p, &a.collection)?;
  // Exactly as the documents of a POST to /v1/collections/{name}/documents.
  let docs = model::parse_documents(a.documents.get())?;
  if docs.is_empty() {
    return Err(invalid("documents must hold at least one document"));
  }
  c.upsert(&docs)?;
  Ok(json!({"upserted": docs.len()}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteArgs {
  collection: String,
  #[serde(deserialize_with = "model::de_ids")]
  ids: Vec<Id>,
}

fn delete_documents(
  st: &AppState,
  p: &Principal,
  a: &str,
) -> Result<Value, ApiError> {
  let a: DeleteArgs = args(a)?;
  if a.ids.is_empty() {
    return Err(invalid("ids must name at least one id"));
  }
  let c = writable(st, p, &a.collection)?;
  let deleted = c.delete_counted(&a.ids)?;
  Ok(json!({"requested": a.ids.len(), "deleted": deleted}))
}
