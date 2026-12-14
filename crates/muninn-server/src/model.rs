//! JSON forms of schemas, documents, search requests and results, shared
//! by the HTTP API and the command-line tool. `docs/API.md` describes
//! them for users.
//!
//! Hot paths avoid intermediate trees: documents deserialize straight
//! into [`muninn::Document`]s and search hits serialize straight from
//! [`muninn::SearchHit`]s.

use std::collections::BTreeMap;
use std::fmt;

use muninn::{
  AnalyzerConfig, CollectionStats, Document, Embedding, Error, FieldKind,
  FieldSpec, Filter, Fusion, Id, IdFilter, IndexKind, Metric, Quantization,
  Query, Result, Schema, SearchHit, StemmerChoice, VectorField,
};
use rayon::prelude::*;
use serde::de::{self, Deserializer, Visitor};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

/// Largest `k` a search may ask for.
pub const MAX_K: usize = 10_000;

/// What a partly failed import kept: "nothing was stored", "the 1
/// document before it was stored", "the N documents before it were
/// stored".
pub fn stored_before(n: u64) -> String {
  match n {
    0 => "nothing was stored".to_string(),
    1 => "the 1 document before it was stored".to_string(),
    n => format!("the {n} documents before it were stored"),
  }
}

/// Turns a serde_json error about `what` into `InvalidArgument`.
pub fn json_error(what: &str, e: serde_json::Error) -> Error {
  Error::invalid(format!("{what}: {e}"))
}

fn kind_of(v: &Value) -> &'static str {
  match v {
    Value::Null => "null",
    Value::Bool(_) => "a boolean",
    Value::Number(_) => "a number",
    Value::String(_) => "a string",
    Value::Array(_) => "an array",
    Value::Object(_) => "an object",
  }
}

fn invalid(msg: impl Into<String>) -> Error {
  Error::invalid(msg)
}

/// Rejects keys of `obj` not in `allowed`.
fn check_keys(
  at: &str,
  obj: &Map<String, Value>,
  allowed: &[&str],
) -> Result<()> {
  for k in obj.keys() {
    if !allowed.contains(&k.as_str()) {
      return Err(invalid(format!(
        "{at}: unknown key {k:?}; expected one of {}",
        allowed.join(", ")
      )));
    }
  }
  Ok(())
}

fn as_object<'a>(at: &str, v: &'a Value) -> Result<&'a Map<String, Value>> {
  v.as_object().ok_or_else(|| {
    invalid(format!("{at} must be an object, got {}", kind_of(v)))
  })
}

fn as_usize(at: &str, v: &Value) -> Result<usize> {
  v.as_u64()
    .and_then(|n| usize::try_from(n).ok())
    .ok_or_else(|| {
      invalid(format!("{at} must be a non-negative integer, got {v}"))
    })
}

fn as_str<'a>(at: &str, v: &'a Value) -> Result<&'a str> {
  v.as_str().ok_or_else(|| {
    invalid(format!("{at} must be a string, got {}", kind_of(v)))
  })
}

fn as_bool(at: &str, v: &Value) -> Result<bool> {
  v.as_bool().ok_or_else(|| {
    invalid(format!("{at} must be true or false, got {}", kind_of(v)))
  })
}

// ---------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------

fn metric_name(m: Metric) -> &'static str {
  match m {
    Metric::L2 => "l2",
    Metric::Dot => "dot",
    Metric::Cosine => "cosine",
  }
}

fn quant_name(q: Quantization) -> &'static str {
  match q {
    Quantization::None => "none",
    Quantization::Sq8 => "sq8",
    Quantization::Binary => "binary",
    // Schema validation refuses kinds this version cannot store.
    _ => "unsupported",
  }
}

fn kind_name(k: FieldKind) -> &'static str {
  match k {
    FieldKind::Keyword => "keyword",
    FieldKind::Integer => "integer",
    FieldKind::Float => "float",
    FieldKind::Bool => "bool",
    _ => "unsupported",
  }
}

fn parse_kind(at: &str, v: &Value) -> Result<FieldKind> {
  match as_str(at, v)? {
    "keyword" => Ok(FieldKind::Keyword),
    "integer" => Ok(FieldKind::Integer),
    "float" => Ok(FieldKind::Float),
    "bool" => Ok(FieldKind::Bool),
    s => Err(invalid(format!(
      "{at}: unknown field kind {s:?}; expected keyword, integer, float or \
       bool"
    ))),
  }
}

fn parse_vector_field(v: &Value) -> Result<VectorField> {
  let at = "schema.vector";
  let o = as_object(at, v)?;
  check_keys(at, o, &["dim", "metric", "index", "quantization"])?;
  let dim = as_usize(
    "schema.vector.dim",
    o.get("dim")
      .ok_or_else(|| invalid("schema.vector.dim is required"))?,
  )?;
  let metric = match o.get("metric") {
    None => Metric::Cosine,
    Some(m) => {
      let s = as_str("schema.vector.metric", m)?;
      Metric::parse(s).ok_or_else(|| {
        invalid(format!(
          "schema.vector.metric: unknown metric {s:?}; expected cosine, dot \
           or l2"
        ))
      })?
    }
  };
  let mut field = VectorField::hnsw(dim, metric);
  match o.get("index") {
    None => {}
    Some(Value::String(s)) => match s.as_str() {
      "hnsw" => {}
      "flat" => field.index = IndexKind::Flat,
      s => {
        return Err(invalid(format!(
          "schema.vector.index: unknown index {s:?}; expected hnsw or flat"
        )));
      }
    },
    Some(ix) => {
      let at = "schema.vector.index";
      let o = as_object(at, ix)?;
      check_keys(at, o, &["kind", "m", "ef_construction"])?;
      let kind = as_str(
        "schema.vector.index.kind",
        o.get("kind")
          .ok_or_else(|| invalid("schema.vector.index.kind is required"))?,
      )?;
      match kind {
        "flat" => {
          if o.len() > 1 {
            return Err(invalid(
              "schema.vector.index: a flat index takes no parameters",
            ));
          }
          field.index = IndexKind::Flat;
        }
        "hnsw" => {
          let IndexKind::Hnsw {
            mut m,
            mut ef_construction,
            ..
          } = field.index
          else {
            unreachable!("VectorField::hnsw builds an HNSW field")
          };
          if let Some(x) = o.get("m") {
            m = as_usize("schema.vector.index.m", x)?;
          }
          if let Some(x) = o.get("ef_construction") {
            ef_construction =
              as_usize("schema.vector.index.ef_construction", x)?;
          }
          field.index = IndexKind::hnsw(m, ef_construction);
        }
        s => {
          return Err(invalid(format!(
            "schema.vector.index.kind: unknown index {s:?}; expected hnsw \
             or flat"
          )));
        }
      }
    }
  }
  if let Some(q) = o.get("quantization") {
    field.quantization = match as_str("schema.vector.quantization", q)? {
      "none" => Quantization::None,
      "sq8" => Quantization::Sq8,
      "binary" => Quantization::Binary,
      s => {
        return Err(invalid(format!(
          "schema.vector.quantization: unknown quantization {s:?}; \
           expected none, sq8 or binary"
        )));
      }
    };
  }
  Ok(field)
}

fn parse_analyzer(v: &Value) -> Result<AnalyzerConfig> {
  let at = "schema.analyzer";
  if let Value::String(s) = v {
    return match s.as_str() {
      "default" => Ok(AnalyzerConfig::default()),
      "english" => Ok(AnalyzerConfig::english()),
      s => Err(invalid(format!(
        "{at}: unknown analyzer {s:?}; expected default, english or an \
         object"
      ))),
    };
  }
  let o = as_object(at, v)?;
  check_keys(
    at,
    o,
    &[
      "fold_diacritics",
      "english_stop_words",
      "stemmer",
      "max_token_bytes",
    ],
  )?;
  let mut a = AnalyzerConfig::default();
  if let Some(x) = o.get("fold_diacritics") {
    a.fold_diacritics = as_bool("schema.analyzer.fold_diacritics", x)?;
  }
  if let Some(x) = o.get("english_stop_words") {
    a.english_stop_words = as_bool("schema.analyzer.english_stop_words", x)?;
  }
  if let Some(x) = o.get("stemmer") {
    a.stemmer = match as_str("schema.analyzer.stemmer", x)? {
      "none" => StemmerChoice::None,
      "porter_english" => StemmerChoice::PorterEnglish,
      s => {
        return Err(invalid(format!(
          "schema.analyzer.stemmer: unknown stemmer {s:?}; expected none or \
           porter_english"
        )));
      }
    };
  }
  if let Some(x) = o.get("max_token_bytes") {
    let n = as_usize("schema.analyzer.max_token_bytes", x)?;
    a.max_token_bytes = u16::try_from(n).map_err(|_| {
      invalid(format!(
        "schema.analyzer.max_token_bytes must be at most 65535, got {n}"
      ))
    })?;
  }
  Ok(a)
}

fn parse_filterable(v: &Value) -> Result<Vec<FieldSpec>> {
  match v {
    // Shorthand: {"lang": "keyword", "year": "integer"}.
    Value::Object(o) => o
      .iter()
      .map(|(name, kind)| {
        Ok(FieldSpec::new(
          name.clone(),
          parse_kind(&format!("schema.filterable.{name}"), kind)?,
        ))
      })
      .collect(),
    Value::Array(a) => a
      .iter()
      .enumerate()
      .map(|(i, f)| {
        let at = format!("schema.filterable[{i}]");
        let o = as_object(&at, f)?;
        check_keys(&at, o, &["name", "kind"])?;
        let name = o
          .get("name")
          .ok_or_else(|| invalid(format!("{at}.name is required")))?;
        let kind = o
          .get("kind")
          .ok_or_else(|| invalid(format!("{at}.kind is required")))?;
        Ok(FieldSpec::new(
          as_str(&format!("{at}.name"), name)?,
          parse_kind(&format!("{at}.kind"), kind)?,
        ))
      })
      .collect(),
    v => Err(invalid(format!(
      "schema.filterable must be an array or an object, got {}",
      kind_of(v)
    ))),
  }
}

/// Parses a schema from its JSON form (see `docs/API.md`) and validates
/// it.
pub fn schema_from_json(v: &Value) -> Result<Schema> {
  let o = as_object("schema", v)?;
  check_keys(
    "schema",
    o,
    &[
      "vector",
      "text_fields",
      "analyzer",
      "filterable",
      "embedding",
    ],
  )?;
  // A known embedding model fixes the vector field's dimension: it may
  // be left out, and so may the whole field (cosine, HNSW).
  let known = o
    .get("embedding")
    .and_then(|e| e.get("model"))
    .and_then(Value::as_str)
    .and_then(muninn::embed::known_model);
  let vector = match o.get("vector") {
    None | Some(Value::Null) => {
      known.map(|m| VectorField::hnsw(m.dim, Metric::Cosine))
    }
    Some(Value::Object(f)) if !f.contains_key("dim") && known.is_some() => {
      let mut f = f.clone();
      f.insert("dim".into(), known.map(|m| m.dim).into());
      Some(parse_vector_field(&Value::Object(f))?)
    }
    Some(f) => Some(parse_vector_field(f)?),
  };
  let text_fields: Vec<String> = match o.get("text_fields") {
    None | Some(Value::Null) => Vec::new(),
    Some(Value::Array(a)) => a
      .iter()
      .enumerate()
      .map(|(i, f)| Ok(as_str(&format!("schema.text_fields[{i}]"), f)?.into()))
      .collect::<Result<_>>()?,
    Some(v) => {
      return Err(invalid(format!(
        "schema.text_fields must be an array of strings, got {}",
        kind_of(v)
      )));
    }
  };
  let analyzer = match o.get("analyzer") {
    None | Some(Value::Null) => AnalyzerConfig::default(),
    Some(a) => parse_analyzer(a)?,
  };
  let filterable = match o.get("filterable") {
    None | Some(Value::Null) => Vec::new(),
    Some(f) => parse_filterable(f)?,
  };
  let mut s = match vector {
    Some(v) => Schema::vector(v),
    None => Schema::text(Vec::<String>::new()),
  }
  .text_fields(text_fields.clone())
  .analyzer(analyzer);
  s.filterable = filterable;
  if let Some(e) = o.get("embedding").filter(|e| !e.is_null()) {
    s.embedding = Some(Embedding::from_json(e, &text_fields)?);
  }
  s.validate()?;
  Ok(s)
}

/// The JSON form of a schema, with every setting spelled out. Parsing it
/// with [`schema_from_json`] gives the same schema back.
pub fn schema_to_json(s: &Schema) -> Value {
  let vector = s.vector.as_ref().map(|v| {
    let index = match v.index {
      IndexKind::Flat => json!({"kind": "flat"}),
      IndexKind::Hnsw {
        m, ef_construction, ..
      } => {
        json!({"kind": "hnsw", "m": m, "ef_construction": ef_construction})
      }
      // Every kind this version can create is listed above.
      _ => unreachable!("unknown index kind"),
    };
    json!({
      "dim": v.dim,
      "metric": metric_name(v.metric),
      "index": index,
      "quantization": quant_name(v.quantization),
    })
  });
  let a = &s.analyzer;
  let stemmer = match &a.stemmer {
    StemmerChoice::None => "none".to_string(),
    StemmerChoice::PorterEnglish => "porter_english".to_string(),
    StemmerChoice::Custom(name) => name.clone(),
    _ => "unsupported".to_string(),
  };
  let mut out = json!({
    "vector": vector,
    "text_fields": s.text_fields,
    "analyzer": {
      "fold_diacritics": a.fold_diacritics,
      "english_stop_words": a.english_stop_words,
      "stemmer": stemmer,
      "max_token_bytes": a.max_token_bytes,
    },
    "filterable": s.filterable.iter().map(|f| json!({
      "name": f.name, "kind": kind_name(f.kind)
    })).collect::<Vec<_>>(),
  });
  // Only collections with a model show the key.
  if let Some(e) = &s.embedding {
    let mut e = e.clone();
    if e.fields.is_empty() {
      e.fields = s.text_fields.clone();
    }
    out["embedding"] = e.to_json();
  }
  out
}

/// The JSON form of collection statistics.
pub fn stats_to_json(s: &CollectionStats) -> Value {
  json!({
    "live_docs": s.live_docs,
    "deleted_docs": s.deleted_docs,
    "memtable_docs": s.memtable_docs,
    "pending_flushes": s.pending_flushes,
    "segments": s.segments.iter().map(|g| json!({
      "id": g.id,
      "docs": g.docs,
      "deleted": g.deleted,
      "vector_index": g.vector_index,
    })).collect::<Vec<_>>(),
    "last_lsn": s.last_lsn,
    "durable_lsn": s.durable_lsn,
    "checkpoint_lsn": s.checkpoint_lsn,
    "mapped_bytes": s.mapped_bytes,
    "resident_bytes": s.resident_bytes,
    "locked_bytes": s.locked_bytes,
  })
}

/// Collections that could not be opened, as `{"name": "reason"}`. Their
/// endpoints answer with that reason (500 `internal`) until they are
/// repaired or dropped.
pub fn unavailable_json(db: &muninn::Database) -> Value {
  Value::Object(
    db.open_failures()
      .into_iter()
      .map(|(name, reason)| (name, Value::String(reason)))
      .collect(),
  )
}

// ---------------------------------------------------------------------
// Ids and documents
// ---------------------------------------------------------------------

/// A document id as JSON: a string or a non-negative integer.
pub(crate) struct IdIn(pub(crate) Id);

struct IdVisitor;

impl<'de> Visitor<'de> for IdVisitor {
  type Value = IdIn;

  fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("a document id (a string or a non-negative integer)")
  }

  fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<IdIn, E> {
    Ok(IdIn(Id::U64(v)))
  }

  fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<IdIn, E> {
    u64::try_from(v).map(|v| IdIn(Id::U64(v))).map_err(|_| {
      E::custom(format!(
        "document id {v} is negative; ids are strings or non-negative \
         integers"
      ))
    })
  }

  fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<IdIn, E> {
    Ok(IdIn(Id::Str(v.to_owned())))
  }

  fn visit_string<E: de::Error>(
    self,
    v: String,
  ) -> std::result::Result<IdIn, E> {
    Ok(IdIn(Id::Str(v)))
  }
}

impl<'de> Deserialize<'de> for IdIn {
  fn deserialize<D: Deserializer<'de>>(
    d: D,
  ) -> std::result::Result<Self, D::Error> {
    d.deserialize_any(IdVisitor)
  }
}

pub(crate) fn de_ids<'de, D: Deserializer<'de>>(
  d: D,
) -> std::result::Result<Vec<Id>, D::Error> {
  let v = Vec::<IdIn>::deserialize(d)?;
  Ok(v.into_iter().map(|i| i.0).collect())
}

fn de_opt_ids<'de, D: Deserializer<'de>>(
  d: D,
) -> std::result::Result<Option<Vec<Id>>, D::Error> {
  let v = Option::<Vec<IdIn>>::deserialize(d)?;
  Ok(v.map(|v| v.into_iter().map(|i| i.0).collect()))
}

/// Serializes an id as a JSON number or string.
struct IdOut<'a>(&'a Id);

impl Serialize for IdOut<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    match self.0 {
      Id::U64(v) => s.serialize_u64(*v),
      Id::Str(v) => s.serialize_str(v),
    }
  }
}

/// Parses a JSON array of numbers into `f32`s from its text.
///
/// serde_json in this build parses every number with correct rounding to
/// `f64` first (the `float_roundtrip` feature, needed by payload filters),
/// which dominates the cost of decoding a vector. The standard library's
/// parser rounds correctly straight to `f32` (no double rounding) and is
/// several times faster.
///
/// Precondition, not trusted: `raw` comes from a [`RawValue`], so it is
/// valid JSON. Splitting at commas is only correct for that reason (a
/// comma inside a string or a nested array yields a token that is not a
/// number, which is refused). Every token is still checked against the
/// JSON number grammar before Rust parses it, so text that is not JSON
/// (`+1`, `.5`, `inf`, `NaN`) is refused even if the precondition fails.
fn parse_f32_array(raw: &str) -> std::result::Result<Vec<f32>, String> {
  let short = |s: &str| {
    let s = s.trim();
    match s.char_indices().nth(24) {
      Some((i, _)) => format!("{}...", &s[..i]),
      None => s.to_string(),
    }
  };
  let t = raw.trim();
  let inner = t
    .strip_prefix('[')
    .and_then(|s| s.strip_suffix(']'))
    .ok_or_else(|| format!("expected an array of numbers, got {}", short(t)))?;
  if inner.trim().is_empty() {
    return Ok(Vec::new());
  }
  let mut out = Vec::with_capacity(inner.len() / 8 + 1);
  for tok in inner.split(',') {
    let tok = tok.trim();
    match tok.parse::<f32>() {
      Ok(x) if is_json_number(tok.as_bytes()) => out.push(x),
      _ => return Err(format!("expected a number, got {}", short(tok))),
    }
  }
  Ok(out)
}

/// Whether `t` is a JSON number:
/// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
fn is_json_number(t: &[u8]) -> bool {
  let mut i = usize::from(t.first() == Some(&b'-'));
  let digits = |i: &mut usize| {
    let s = *i;
    while t.get(*i).is_some_and(u8::is_ascii_digit) {
      *i += 1;
    }
    *i > s
  };
  match t.get(i) {
    Some(b'0') => i += 1,
    Some(b'1'..=b'9') => {
      digits(&mut i);
    }
    _ => return false,
  }
  if t.get(i) == Some(&b'.') {
    i += 1;
    if !digits(&mut i) {
      return false;
    }
  }
  if matches!(t.get(i), Some(b'e' | b'E')) {
    i += 1;
    if matches!(t.get(i), Some(b'+' | b'-')) {
      i += 1;
    }
    if !digits(&mut i) {
      return false;
    }
  }
  i == t.len()
}

fn fast_vector<E: de::Error>(
  raw: Option<&RawValue>,
) -> std::result::Result<Option<Vec<f32>>, E> {
  raw
    .map(|r| parse_f32_array(r.get()))
    .transpose()
    .map_err(|e| E::custom(format!("vector: {e}")))
}

pub(crate) fn de_fast_vector<'de, D: Deserializer<'de>>(
  d: D,
) -> std::result::Result<Option<Vec<f32>>, D::Error> {
  let raw = Option::<Box<RawValue>>::deserialize(d)?;
  fast_vector(raw.as_deref())
}

/// The fields of a document as JSON, the vector still as text.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDoc<'a> {
  id: IdIn,
  #[serde(default, borrow)]
  vector: Option<&'a RawValue>,
  #[serde(default)]
  text: BTreeMap<String, String>,
  #[serde(default)]
  payload: Value,
}

/// A [`Document`] deserialized from JSON (from a byte slice, which the
/// vector borrows from while it is parsed). Same layout as `Document`, so
/// a `Vec<DocIn>` turns into a `Vec<Document>` in place.
#[repr(transparent)]
struct DocIn(Document);

impl<'de> Deserialize<'de> for DocIn {
  fn deserialize<D: Deserializer<'de>>(
    d: D,
  ) -> std::result::Result<Self, D::Error> {
    let r = RawDoc::deserialize(d)?;
    let mut doc = Document::new(r.id.0);
    doc.vector = fast_vector(r.vector)?;
    doc.text = r.text;
    doc.payload = r.payload;
    Ok(DocIn(doc))
  }
}

fn into_docs(v: Vec<DocIn>) -> Vec<Document> {
  v.into_iter().map(|d| d.0).collect()
}

/// Parses one document: `{"id": .., "vector": [..], "text": {..},
/// "payload": ..}`. Only the tests parse single documents.
#[cfg(test)]
pub fn parse_document(bytes: &[u8]) -> Result<Document> {
  serde_json::from_slice::<DocIn>(bytes)
    .map(|d| d.0)
    .map_err(|e| json_error("document", e))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpsertBody {
  documents: Vec<DocIn>,
}

/// Parses an upsert body: `{"documents": [document, ...]}`.
pub fn parse_upsert(bytes: &[u8]) -> Result<Vec<Document>> {
  serde_json::from_slice::<UpsertBody>(bytes)
    .map(|b| into_docs(b.documents))
    .map_err(|e| json_error("request body", e))
}

/// Parses a JSON array of documents (the `documents` of an upsert body)
/// from its text.
pub fn parse_documents(text: &str) -> Result<Vec<Document>> {
  serde_json::from_str::<Vec<DocIn>>(text)
    .map(into_docs)
    .map_err(|e| json_error("documents", e))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteBody {
  #[serde(default)]
  upserts: Vec<DocIn>,
  #[serde(default, deserialize_with = "de_ids")]
  deletes: Vec<Id>,
}

/// Parses a combined write body: `{"upserts": [document, ...],
/// "deletes": [id, ...]}`, either part optional.
pub fn parse_write(bytes: &[u8]) -> Result<(Vec<Document>, Vec<Id>)> {
  serde_json::from_slice::<WriteBody>(bytes)
    .map(|b| (into_docs(b.upserts), b.deletes))
    .map_err(|e| json_error("request body", e))
}

/// Most documents one scan page returns.
pub const MAX_SCAN_LIMIT: usize = 1000;
/// Documents per scan page unless the request sets `limit`.
pub const DEFAULT_SCAN_LIMIT: usize = 100;

/// A scan page request: `{"filter": .., "limit": N, "cursor": ".."}`,
/// every part optional, or the same as query parameters (without a
/// filter) of `GET .../documents`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanRequest {
  /// Payload filter, in the JSON filter language.
  pub filter: Option<Value>,
  /// Documents per page, 1 to [`MAX_SCAN_LIMIT`].
  pub limit: Option<usize>,
  /// Where to continue: the `next` of the previous page.
  pub cursor: Option<String>,
}

impl ScanRequest {
  /// Parses a request body (an empty body is an empty request).
  pub fn parse(bytes: &[u8]) -> Result<ScanRequest> {
    if bytes.iter().all(u8::is_ascii_whitespace) {
      return Ok(ScanRequest::default());
    }
    serde_json::from_slice(bytes).map_err(|e| json_error("request body", e))
  }

  /// From the query string of `GET .../documents`: `limit` and `cursor`.
  pub fn from_query(
    limit: Option<&str>,
    cursor: Option<&str>,
  ) -> Result<ScanRequest> {
    let limit = match limit {
      None => None,
      Some(l) => Some(l.parse::<usize>().map_err(|_| {
        invalid(format!("limit must be a whole number, got {l:?}"))
      })?),
    };
    Ok(ScanRequest {
      filter: None,
      limit,
      cursor: cursor.map(String::from),
    })
  }

  /// The validated filter, cursor and limit.
  pub fn into_parts(
    self,
  ) -> Result<(Option<Filter>, Option<muninn::ScanCursor>, usize)> {
    let limit = self.limit.unwrap_or(DEFAULT_SCAN_LIMIT);
    if !(1..=MAX_SCAN_LIMIT).contains(&limit) {
      return Err(invalid(format!(
        "limit must be between 1 and {MAX_SCAN_LIMIT}, got {limit}"
      )));
    }
    let filter = self.filter.as_ref().map(Filter::from_json).transpose()?;
    let cursor = match self.cursor.as_deref() {
      None | Some("") => None,
      Some(c) => Some(c.parse::<muninn::ScanCursor>()?),
    };
    Ok((filter, cursor, limit))
  }
}

/// A scan page as JSON: `{"documents": [..], "next": cursor | null,
/// "took_us": N}`.
pub struct ScanResponse<'a> {
  /// The page.
  pub page: &'a muninn::ScanPage,
  /// Time spent, in microseconds.
  pub took_us: u64,
}

impl Serialize for ScanResponse<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    let mut m = s.serialize_map(Some(3))?;
    let docs: Vec<DocOut<'_>> =
      self.page.documents.iter().map(DocOut).collect();
    m.serialize_entry("documents", &docs)?;
    m.serialize_entry("next", &self.page.next.as_ref().map(|c| c.to_string()))?;
    m.serialize_entry("took_us", &self.took_us)?;
    m.end()
  }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteBody {
  #[serde(deserialize_with = "de_ids")]
  ids: Vec<Id>,
}

/// Parses a delete body: `{"ids": [id, ...]}`.
pub fn parse_delete(bytes: &[u8]) -> Result<Vec<Id>> {
  serde_json::from_slice::<DeleteBody>(bytes)
    .map(|b| b.ids)
    .map_err(|e| json_error("request body", e))
}

/// Lines of NDJSON parsed in one task when parsing in parallel.
const PAR_LINES: usize = 64;

/// Parses newline-delimited documents (one JSON document per line; blank
/// lines are skipped). `first_line` is the 1-based number of the first
/// line in `chunk`, for error messages. Large chunks are parsed on all
/// cores; the order of the documents is kept.
pub fn parse_ndjson(chunk: &[u8], first_line: u64) -> Result<Vec<Document>> {
  let lines: Vec<(u64, &[u8])> = chunk
    .split(|&b| b == b'\n')
    .enumerate()
    .map(|(i, l)| (first_line + i as u64, l))
    .filter(|(_, l)| !l.iter().all(u8::is_ascii_whitespace))
    .collect();
  let parse = |&(n, l): &(u64, &[u8])| {
    serde_json::from_slice::<DocIn>(l)
      .map(|d| d.0)
      .map_err(|e| Error::invalid(format!("line {n}: {e}")))
  };
  if lines.len() >= 2 * PAR_LINES {
    lines
      .par_iter()
      .with_min_len(PAR_LINES)
      .map(parse)
      .collect()
  } else {
    lines.iter().map(parse).collect()
  }
}

/// Parses a document id from a URL path segment. With `id_type` `None`, a
/// segment of decimal digits that fits a `u64` is a numeric id and
/// anything else a string id; `"string"` or `"u64"` force the type.
pub fn parse_path_id(segment: &str, id_type: Option<&str>) -> Result<Id> {
  let num = || {
    segment.parse::<u64>().map(Id::U64).map_err(|_| {
      invalid(format!("id {segment:?} is not a non-negative integer"))
    })
  };
  match id_type {
    None => Ok(match segment.parse::<u64>() {
      Ok(n) if segment.bytes().all(|b| b.is_ascii_digit()) => Id::U64(n),
      _ => Id::Str(segment.to_string()),
    }),
    Some("string") => Ok(Id::Str(segment.to_string())),
    Some("u64") => num(),
    Some(t) => Err(invalid(format!(
      "id_type must be \"string\" or \"u64\", got {t:?}"
    ))),
  }
}

/// The JSON form of a document id.
pub fn id_to_json(id: &Id) -> Value {
  match id {
    Id::U64(n) => Value::from(*n),
    Id::Str(s) => Value::String(s.clone()),
  }
}

/// Serializes a stored document: `{"id", "vector"?, "text", "payload"?}`.
pub struct DocOut<'a>(pub &'a Document);

impl Serialize for DocOut<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    let d = self.0;
    let mut m = s.serialize_map(None)?;
    m.serialize_entry("id", &IdOut(&d.id))?;
    if let Some(v) = &d.vector {
      m.serialize_entry("vector", v)?;
    }
    m.serialize_entry("text", &d.text)?;
    if !d.payload.is_null() {
      m.serialize_entry("payload", &d.payload)?;
    }
    m.end()
  }
}

// ---------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------

/// A search request (see `docs/API.md`). Vector-only, text-only or hybrid
/// depending on which of `vector` and `text` are present.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchRequest {
  /// Query vector.
  #[serde(default, deserialize_with = "de_fast_vector")]
  pub vector: Option<Vec<f32>>,
  /// Query text.
  pub text: Option<String>,
  /// How `text` is searched without a vector: `"keyword"` (BM25, the
  /// default), `"semantic"` (by meaning: the text's embedding) or
  /// `"hybrid"` (both, fused); the last two need a collection with an
  /// embedding model.
  pub mode: Option<String>,
  /// Number of results, 1 to [`MAX_K`]; default 10.
  pub k: Option<usize>,
  /// HNSW candidate-list size.
  pub ef: Option<usize>,
  /// Quantised candidates re-scored exactly.
  pub rerank: Option<usize>,
  /// Candidates per side for hybrid queries.
  pub candidates: Option<usize>,
  /// Payload filter, in the JSON filter language.
  pub filter: Option<Value>,
  /// Only these document ids.
  #[serde(default, deserialize_with = "de_opt_ids")]
  pub ids: Option<Vec<Id>>,
  /// Fusion for hybrid queries: `"rrf"`, `{"rrf": {"k": 60}}` or
  /// `{"weighted": {"vector": 0.7, "text": 0.3}}`.
  pub fusion: Option<Value>,
  /// Return each hit's payload. Default false.
  #[serde(default)]
  pub with_payload: bool,
  /// Text fields to search (default: all).
  pub fields: Option<Vec<String>>,
  /// Per-field multipliers of the BM25 score: `{"title": 4.0}`.
  pub boost: Option<BTreeMap<String, f64>>,
}

/// Parses the `fusion` value of a search request.
pub fn parse_fusion(v: &Value) -> Result<Fusion> {
  let bad = || {
    invalid(
      "fusion must be \"rrf\", {\"rrf\": {\"k\": N}} or {\"weighted\": \
       {\"vector\": W, \"text\": W}}",
    )
  };
  if v.as_str() == Some("rrf") {
    return Ok(Fusion::default());
  }
  let o = v.as_object().ok_or_else(bad)?;
  if o.len() != 1 {
    return Err(bad());
  }
  let (name, p) = o.iter().next().ok_or_else(bad)?;
  match name.as_str() {
    "rrf" => {
      let p = as_object("fusion.rrf", p)?;
      check_keys("fusion.rrf", p, &["k"])?;
      let k = match p.get("k") {
        None => 60,
        Some(k) => u32::try_from(as_usize("fusion.rrf.k", k)?)
          .map_err(|_| invalid("fusion.rrf.k is too large"))?,
      };
      Ok(Fusion::Rrf { k })
    }
    "weighted" => {
      let p = as_object("fusion.weighted", p)?;
      check_keys("fusion.weighted", p, &["vector", "text"])?;
      let w = |key: &str| -> Result<f32> {
        let at = format!("fusion.weighted.{key}");
        let x = p
          .get(key)
          .ok_or_else(|| invalid(format!("{at} is required")))?
          .as_f64()
          .ok_or_else(|| invalid(format!("{at} must be a number")))?
          as f32;
        if !x.is_finite() || x < 0.0 {
          return Err(invalid(format!(
            "{at} must be a finite non-negative number"
          )));
        }
        Ok(x)
      };
      Ok(Fusion::Weighted {
        vector: w("vector")?,
        text: w("text")?,
      })
    }
    _ => Err(bad()),
  }
}

impl SearchRequest {
  /// Parses a request body.
  pub fn parse(bytes: &[u8]) -> Result<SearchRequest> {
    serde_json::from_slice(bytes).map_err(|e| json_error("request body", e))
  }

  /// Validates the request and builds the engine query.
  pub fn into_query(self) -> Result<Query> {
    let k = self.k.unwrap_or(10);
    if !(1..=MAX_K).contains(&k) {
      return Err(invalid(format!("k must be between 1 and {MAX_K}, got {k}")));
    }
    let mode = match self.mode.as_deref() {
      None => None,
      Some(m @ ("keyword" | "semantic" | "hybrid")) => Some(m),
      Some(m) => {
        return Err(invalid(format!(
          "mode must be \"keyword\", \"semantic\" or \"hybrid\", got {m:?}"
        )));
      }
    };
    let mut q = match (self.vector, self.text, mode) {
      (Some(v), Some(t), None | Some("hybrid")) => Query::hybrid(v, t),
      (Some(v), None, None) => Query::vector(v),
      (None, Some(t), None | Some("keyword")) => Query::text(t),
      (None, Some(t), Some("semantic")) => Query::semantic(t),
      (None, Some(t), Some("hybrid")) => Query::hybrid_text(t),
      (None, None, _) => {
        return Err(invalid("a search needs \"vector\", \"text\" or both"));
      }
      (_, None, Some(_)) => {
        return Err(invalid("mode needs \"text\""));
      }
      (Some(_), Some(_), Some(m)) => {
        return Err(invalid(format!(
          "mode {m:?} searches the text alone: leave out \"vector\" (a \
           search with both is hybrid)"
        )));
      }
      (None, Some(_), Some(m)) => {
        unreachable!("mode {m:?} was checked above")
      }
    };
    q = q.k(k).with_payload(self.with_payload);
    if let Some(ef) = self.ef {
      q = q.ef(ef);
    }
    if let Some(n) = self.rerank {
      q = q.rerank(n);
    }
    if let Some(n) = self.candidates {
      q = q.candidates(n);
    }
    if let Some(f) = &self.filter {
      q = q.filter(Filter::from_json(f)?);
    }
    if let Some(ids) = self.ids {
      q = q.id_filter(IdFilter::ids(ids));
    }
    if let Some(f) = &self.fusion {
      q = q.fusion(parse_fusion(f)?);
    }
    if let Some(fields) = self.fields {
      if fields.is_empty() {
        return Err(invalid(
          "fields must name at least one text field (leave it out to \
           search all)",
        ));
      }
      q = q.fields(fields);
    }
    for (field, w) in self.boost.unwrap_or_default() {
      // Out of f32 range becomes infinite, which the engine refuses.
      q = q.boost(field, w as f32);
    }
    Ok(q)
  }
}

/// One hit as JSON.
struct HitOut<'a>(&'a SearchHit);

impl Serialize for HitOut<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    let h = self.0;
    let mut m = s.serialize_map(None)?;
    m.serialize_entry("id", &IdOut(&h.id))?;
    m.serialize_entry("score", &h.score)?;
    m.serialize_entry("vector_score", &h.vector_score)?;
    m.serialize_entry("text_score", &h.text_score)?;
    if let Some(p) = &h.payload {
      m.serialize_entry("payload", p)?;
    }
    m.end()
  }
}

struct HitsOut<'a>(&'a [SearchHit]);

impl Serialize for HitsOut<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    s.collect_seq(self.0.iter().map(HitOut))
  }
}

/// A search response: `{"hits": [...], "took_us": N}`, serialized
/// directly from the engine's hits.
pub struct SearchResponse<'a> {
  /// The hits, best first.
  pub hits: &'a [SearchHit],
  /// Server-side time to parse the request and search, in microseconds.
  pub took_us: u64,
}

impl Serialize for SearchResponse<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    let mut m = s.serialize_map(Some(2))?;
    m.serialize_entry("hits", &HitsOut(self.hits))?;
    m.serialize_entry("took_us", &self.took_us)?;
    m.end()
  }
}

/// `x` as the `f64` with `x`'s shortest decimal form, so that JSON
/// built through [`Value`] (which holds `f64`s) prints `0.8781842`, not
/// `0.8781841993331909`.
pub fn short_f64(x: f32) -> f64 {
  x.to_string().parse().unwrap_or(f64::from(x))
}

/// Hits in their compact form, `[{"id", "score", "payload"?}]`: without
/// the per-side scores of a hybrid search (for MCP tools, whose results
/// go into a language model's context).
pub struct CompactHits<'a>(pub &'a [SearchHit]);

impl Serialize for CompactHits<'_> {
  fn serialize<S: Serializer>(
    &self,
    s: S,
  ) -> std::result::Result<S::Ok, S::Error> {
    struct One<'a>(&'a SearchHit);
    impl Serialize for One<'_> {
      fn serialize<S: Serializer>(
        &self,
        s: S,
      ) -> std::result::Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(None)?;
        m.serialize_entry("id", &IdOut(&self.0.id))?;
        m.serialize_entry("score", &short_f64(self.0.score))?;
        if let Some(p) = &self.0.payload {
          m.serialize_entry("payload", p)?;
        }
        m.end()
      }
    }
    s.collect_seq(self.0.iter().map(One))
  }
}

/// Serialized size estimate of a search response, to size its buffer.
pub fn response_capacity(hits: &[SearchHit]) -> usize {
  let payload = hits
    .first()
    .map_or(0, |h| h.payload.as_ref().map_or(0, |_| 128));
  32 + hits.len() * (96 + payload)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn schema_shorthand() {
    let s = schema_from_json(&json!({
      "vector": {"dim": 3, "metric": "cosine"},
      "text_fields": ["title"],
      "filterable": {"lang": "keyword"}
    }))
    .unwrap();
    assert_eq!(s.vector.unwrap().dim, 3);
    assert_eq!(s.filterable, vec![FieldSpec::keyword("lang")]);
  }

  #[test]
  fn schema_round_trip() {
    let s = schema_from_json(&json!({
      "vector": {"dim": 4, "metric": "dot",
                 "index": {"kind": "hnsw", "m": 8, "ef_construction": 100},
                 "quantization": "sq8"},
      "text_fields": ["title", "body"],
      "analyzer": "english",
      "filterable": [{"name": "lang", "kind": "keyword"},
                     {"name": "year", "kind": "integer"}]
    }))
    .unwrap();
    assert_eq!(schema_from_json(&schema_to_json(&s)).unwrap(), s);
    let t = schema_from_json(&json!({
      "text_fields": ["a"],
      "filterable": {"x": "bool", "y": "float"}
    }))
    .unwrap();
    assert_eq!(t.filterable.len(), 2);
    assert_eq!(schema_from_json(&schema_to_json(&t)).unwrap(), t);
  }

  #[test]
  fn schema_errors_name_the_place() {
    let e = |v: Value| schema_from_json(&v).unwrap_err().to_string();
    assert!(e(json!({"vector": {"dim": 3, "metrc": "l2"}})).contains("metrc"));
    assert!(e(json!({"vector": {"dim": "3"}})).contains("schema.vector.dim"));
    assert!(e(json!({"text_fields": [1]})).contains("text_fields[0]"));
    assert!(e(json!({"vector": {"dim": 0}})).contains("dimension"));
    assert!(e(json!({})).contains("vector field or at least one text"));
    assert!(e(json!([])).contains("must be an object"));
  }

  #[test]
  fn documents_and_ids() {
    let d = parse_document(
      br#"{"id": 7, "vector": [1, 2.5], "text": {"t": "x"},
           "payload": {"a": 1}}"#,
    )
    .unwrap();
    assert_eq!(d.id, Id::U64(7));
    assert_eq!(d.vector, Some(vec![1.0, 2.5]));
    assert_eq!(d.payload, json!({"a": 1}));
    assert_eq!(parse_document(br#"{"id": "x"}"#).unwrap().id, "x".into());
    assert!(parse_document(br#"{"id": -1}"#).is_err());
    assert!(parse_document(br#"{"id": 1.5}"#).is_err());
    assert!(parse_document(br#"{"id": 1, "extra": 0}"#).is_err());
    assert_eq!(parse_path_id("12", None).unwrap(), Id::U64(12));
    assert_eq!(parse_path_id("+12", None).unwrap(), Id::Str("+12".into()));
    assert_eq!(parse_path_id("12", Some("string")).unwrap(), "12".into());
    assert!(parse_path_id("ab", Some("u64")).is_err());
    let docs = parse_ndjson(b"{\"id\":1}\n\n{\"id\":2}\r\n", 1).unwrap();
    assert_eq!(docs.len(), 2);
    let e = parse_ndjson(b"{\"id\":1}\n\n{\"id\":}\n", 10).unwrap_err();
    assert!(e.to_string().contains("line 12"), "{e}");
    let many: String = (0..1000).map(|i| format!("{{\"id\":{i}}}\n")).collect();
    let docs = parse_ndjson(many.as_bytes(), 1).unwrap();
    assert!(
      docs
        .iter()
        .enumerate()
        .all(|(i, d)| d.id == Id::U64(i as u64))
    );
  }

  #[test]
  fn f32_arrays_parse_like_serde_but_round_once() {
    assert_eq!(parse_f32_array("[]"), Ok(vec![]));
    assert_eq!(parse_f32_array(" [ ] "), Ok(vec![]));
    assert_eq!(
      parse_f32_array("[1, -2.5e3,0.125 ,\n3E-2]"),
      Ok(vec![1.0, -2500.0, 0.125, 0.03])
    );
    for bad in ["{}", "1", "[1, \"2\"]", "[[1]]", "[null]", "[true]"] {
      assert!(parse_f32_array(bad).is_err(), "{bad}");
    }
    // Not JSON, though Rust's float syntax accepts them.
    for bad in [
      "[+1]",
      "[.5]",
      "[1.]",
      "[inf]",
      "[NaN]",
      "[-]",
      "[01]",
      "[1e]",
      "[1e+]",
      "[ ]x",
      "[1,]",
      "[,1]",
      "[infinity]",
      "[-.5]",
    ] {
      assert!(parse_f32_array(bad).is_err(), "{bad}");
    }
    for good in ["[0]", "[-0]", "[0.5]", "[1e5]", "[1E-5]", "[-12.5e+3]"] {
      assert!(parse_f32_array(good).is_ok(), "{good}");
    }
    // Every f32, printed shortest, parses back to the same bits; and
    // decimal text agrees with serde_json up to its double rounding.
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut vals = Vec::new();
    let mut text = String::from("[");
    for i in 0..20_000 {
      rng ^= rng << 13;
      rng ^= rng >> 7;
      rng ^= rng << 17;
      let x = f32::from_bits(rng as u32);
      if !x.is_finite() {
        continue;
      }
      if i > 0 {
        text.push(',');
      }
      text += &serde_json::to_string(&x).unwrap();
      vals.push(x);
    }
    text.push(']');
    let got = parse_f32_array(&text).unwrap();
    assert_eq!(got.len(), vals.len());
    assert!(
      got
        .iter()
        .zip(&vals)
        .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let serde: Vec<f32> = serde_json::from_str(&text).unwrap();
    assert!(got.iter().zip(&serde).all(|(a, b)| {
      a.to_bits() == b.to_bits() || (a - b).abs() <= a.abs() * 1e-7
    }));
    let e = parse_document(br#"{"id": 1, "vector": [1, "x"]}"#).unwrap_err();
    assert!(e.to_string().contains("vector: expected a number"), "{e}");
    let q = SearchRequest::parse(br#"{"vector": [0.5, 2], "k": 1}"#).unwrap();
    assert_eq!(q.vector, Some(vec![0.5, 2.0]));
    let q = SearchRequest::parse(br#"{"vector": null, "text": "a"}"#).unwrap();
    assert_eq!(q.vector, None);
  }

  #[test]
  fn doc_out_round_trips() {
    let d = Document::new("a")
      .vector(vec![0.5])
      .text("t", "hello")
      .payload(json!({"x": [1, 2]}));
    let s = serde_json::to_vec(&DocOut(&d)).unwrap();
    assert_eq!(parse_document(&s).unwrap(), d);
  }

  #[test]
  fn fusion_forms() {
    assert_eq!(parse_fusion(&json!("rrf")).unwrap(), Fusion::Rrf { k: 60 });
    assert_eq!(
      parse_fusion(&json!({"rrf": {"k": 10}})).unwrap(),
      Fusion::Rrf { k: 10 }
    );
    assert_eq!(
      parse_fusion(&json!({"weighted": {"vector": 0.7, "text": 0.3}})).unwrap(),
      Fusion::Weighted {
        vector: 0.7,
        text: 0.3
      }
    );
    assert!(
      parse_fusion(&json!({"weighted": {"vector": -1, "text": 0}})).is_err()
    );
    assert!(parse_fusion(&json!({"rrf": {}, "weighted": {}})).is_err());
    assert!(parse_fusion(&json!("nope")).is_err());
  }

  #[test]
  fn search_request_validation() {
    let q = |s: &str| SearchRequest::parse(s.as_bytes())?.into_query();
    assert!(q(r#"{"text": "a"}"#).is_ok());
    assert!(q(r#"{"vector": [1.0], "text": "a", "k": 3}"#).is_ok());
    assert!(q(r#"{}"#).unwrap_err().to_string().contains("needs"));
    assert!(q(r#"{"text": "a", "k": 0}"#).is_err());
    assert!(q(r#"{"text": "a", "k": 10001}"#).is_err());
    assert!(q(r#"{"text": "a", "kk": 1}"#).is_err());
    let e = q(r#"{"text": "a", "filter": {"eq": 1}}"#).unwrap_err();
    assert!(e.to_string().contains("filter at $"), "{e}");
    assert!(q(r#"{"text": "a", "ids": [1, "b"]}"#).is_ok());
    let e = q(r#"{"text": "a", "fields": []}"#).unwrap_err();
    assert!(e.to_string().contains("at least one text field"), "{e}");
  }
}
