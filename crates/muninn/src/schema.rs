//! Collection schemas and their stored (JSON) form.

use muninn_core::{Error, Metric, Result};
use muninn_embed::{ModelHashes, Pooling};
use muninn_text::{AnalyzerConfig, StemmerChoice};
use muninn_vector::Quantization;
use serde_json::{Value, json};

/// Version of the schema JSON stored in every manifest: 1 for schemas
/// without an embedding model (readable by every 1.x release), 2 for
/// those with one ([`Schema::embedding`], from 1.3).
const SCHEMA_FORMAT: u64 = 2;
/// The format of schemas without an embedding model.
const SCHEMA_FORMAT_V1: u64 = 1;

/// What a collection stores and how it is indexed. Fixed at creation.
///
/// Build one with [`Schema::vector`] or [`Schema::text`] and the `with_*`
/// methods, or parse it with [`Schema::from_json`]. New settings may be
/// added in minor versions (with defaults that keep today's behaviour),
/// so the struct cannot be built with a struct literal outside this
/// crate; its fields can still be read and assigned.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Schema {
  /// The vector field, if documents carry vectors.
  pub vector: Option<VectorField>,
  /// Names of the full-text fields, each with its own inverted index.
  pub text_fields: Vec<String>,
  /// How text is split into terms (for every text field). Custom
  /// stemmers cannot be stored in a schema; use the built-in choices.
  pub analyzer: AnalyzerConfig,
  /// Payload fields that filters can use (see [`crate::Filter`]). Each
  /// gets a payload index in every segment. A name is a dot-separated
  /// path into the payload (`"meta.lang"`); arrays along the path are
  /// flattened, so fields can hold several values.
  pub filterable: Vec<FieldSpec>,
  /// The model that turns the documents' text into their vectors, if the
  /// collection embeds text itself (see [`Embedding`]).
  pub embedding: Option<Embedding>,
}

impl Schema {
  /// A schema with a vector field and nothing else.
  pub fn vector(field: VectorField) -> Self {
    Self {
      vector: Some(field),
      text_fields: Vec::new(),
      analyzer: AnalyzerConfig::default(),
      filterable: Vec::new(),
      embedding: None,
    }
  }

  /// A schema with only text fields.
  pub fn text<S: Into<String>>(fields: impl IntoIterator<Item = S>) -> Self {
    Self {
      vector: None,
      text_fields: fields.into_iter().map(Into::into).collect(),
      analyzer: AnalyzerConfig::default(),
      filterable: Vec::new(),
      embedding: None,
    }
  }

  /// Adds text fields.
  pub fn text_fields<S: Into<String>>(
    mut self,
    fields: impl IntoIterator<Item = S>,
  ) -> Self {
    self.text_fields.extend(fields.into_iter().map(Into::into));
    self
  }

  /// Sets the analyzer.
  pub fn analyzer(mut self, analyzer: AnalyzerConfig) -> Self {
    self.analyzer = analyzer;
    self
  }

  /// Declares a filterable payload field.
  pub fn filterable(mut self, field: FieldSpec) -> Self {
    self.filterable.push(field);
    self
  }

  /// Sets the embedding model: documents written without a vector get
  /// one from their text, and searches can take text alone (see
  /// [`Embedding`]).
  pub fn embedding(mut self, e: Embedding) -> Self {
    self.embedding = Some(e);
    self
  }

  /// The payload-index schema of the filterable fields.
  pub(crate) fn filter_schema(&self) -> Result<muninn_filter::Schema> {
    let mut fs = muninn_filter::Schema::new();
    for f in &self.filterable {
      fs.add(&f.name, f.kind.filter_type())?;
    }
    Ok(fs)
  }

  /// Index of text field `name`.
  pub(crate) fn text_field(&self, name: &str) -> Option<usize> {
    self.text_fields.iter().position(|f| f == name)
  }

  /// Checks the schema is usable.
  pub fn validate(&self) -> Result<()> {
    if let Some(v) = &self.vector {
      if v.dim == 0 || v.dim > 65_536 {
        return Err(Error::invalid(format!(
          "vector dimension must be in 1..=65536, got {}",
          v.dim
        )));
      }
      if let IndexKind::Hnsw { m, ef_construction } = v.index {
        if !(2..=muninn_vector::MAX_M).contains(&m) {
          return Err(Error::invalid(format!(
            "HNSW m must be in 2..={}, got {m}",
            muninn_vector::MAX_M
          )));
        }
        if ef_construction == 0 {
          return Err(Error::invalid("HNSW ef_construction must be positive"));
        }
      }
    }
    if self.vector.is_none() && self.text_fields.is_empty() {
      return Err(Error::invalid(
        "a schema needs a vector field or at least one text field",
      ));
    }
    for (i, f) in self.text_fields.iter().enumerate() {
      check_name(f, "text field")?;
      if self.text_fields[..i].contains(f) {
        return Err(Error::invalid(format!("text field {f:?} declared twice")));
      }
    }
    for (i, f) in self.filterable.iter().enumerate() {
      check_name(&f.name, "filterable field")?;
      if self.filterable[..i].iter().any(|g| g.name == f.name) {
        return Err(Error::invalid(format!(
          "filterable field {:?} declared twice",
          f.name
        )));
      }
    }
    self.filter_schema()?;
    match &self.analyzer.stemmer {
      StemmerChoice::None | StemmerChoice::PorterEnglish => {}
      StemmerChoice::Custom(name) => {
        return Err(Error::invalid(format!(
          "custom stemmer {name:?} cannot be stored in a schema"
        )));
      }
      other => {
        return Err(Error::invalid(format!(
          "stemmer {other:?} cannot be stored in a schema"
        )));
      }
    }
    if let Some(v) = &self.vector
      && quant_name(v.quantization).is_none()
    {
      return Err(Error::invalid(format!(
        "quantization {:?} cannot be stored in a schema",
        v.quantization
      )));
    }
    muninn_text::Analyzer::new(self.analyzer.clone())?;
    if let Some(e) = &self.embedding {
      self.validate_embedding(e)?;
    }
    Ok(())
  }

  fn validate_embedding(&self, e: &Embedding) -> Result<()> {
    let bad = |m: String| Err(Error::invalid(format!("embedding: {m}")));
    let Some(v) = &self.vector else {
      return bad("an embedding model needs a vector field".into());
    };
    check_model_name(&e.model)?;
    if self.text_fields.is_empty() {
      return bad(
        "needs at least one text field to embed (the schema has none)".into(),
      );
    }
    for (i, f) in e.fields.iter().enumerate() {
      if self.text_field(f).is_none() {
        return bad(format!("{f:?} is not a text field of the schema"));
      }
      if e.fields[..i].contains(f) {
        return bad(format!("field {f:?} is listed twice"));
      }
    }
    if !(2..=MAX_TOKENS).contains(&e.max_tokens) {
      return bad(format!(
        "max_tokens must be in 2..={MAX_TOKENS}, got {}",
        e.max_tokens
      ));
    }
    let given = e
      .sha256
      .files()
      .iter()
      .filter(|(_, h)| !h.is_empty())
      .count();
    if given != 0 && given != 3 {
      return bad(
        "sha256 needs the hashes of all three files (model, tokenizer, \
         config) or none"
          .into(),
      );
    }
    for (file, h) in e.sha256.files() {
      if !(h.is_empty() || is_sha256(h)) {
        return bad(format!(
          "sha256 of {file} must be 64 lowercase hexadecimal digits"
        ));
      }
    }
    if let Some(m) = muninn_embed::known_model(&e.model) {
      if m.dim != v.dim {
        return bad(format!(
          "model {} makes vectors of {} dimensions, the vector field has {}",
          m.name, m.dim, v.dim
        ));
      }
      if given != 0 && e.sha256 != m.hashes() {
        return bad(format!(
          "sha256 {:?} are not the hashes of {}'s files ({:?})",
          e.sha256,
          m.name,
          m.hashes()
        ));
      }
      if e.max_tokens > m.max_tokens.max(512) {
        return bad(format!(
          "max_tokens {} is more than {} can read ({})",
          e.max_tokens, m.name, m.max_tokens
        ));
      }
    }
    for (what, p) in [
      ("query_prefix", &e.query_prefix),
      ("document_prefix", &e.document_prefix),
    ] {
      if p.len() > 4096 {
        return bad(format!("{what} is longer than 4096 bytes"));
      }
    }
    Ok(())
  }

  /// The canonical JSON form, as stored in every manifest, with every
  /// setting spelled out:
  ///
  /// ```json
  /// {
  ///   "format": 1,
  ///   "vector": {"dim": 3, "metric": "cosine",
  ///              "index": {"kind": "hnsw", "m": 16, "ef_construction": 200},
  ///              "quantization": "none"},
  ///   "text_fields": ["title"],
  ///   "analyzer": {"fold_diacritics": false, "english_stop_words": false,
  ///                "stemmer": "none", "max_token_bytes": 255},
  ///   "filterable": [{"name": "lang", "kind": "keyword"}]
  /// }
  /// ```
  ///
  /// `metric` is `l2`, `dot` or `cosine`; `index.kind` is `hnsw` or
  /// `flat`; `quantization` is `none`, `sq8` or `binary`; `stemmer` is
  /// `none` or `porter_english`; a filterable `kind` is `keyword`,
  /// `integer`, `float` or `bool`. A schema with an embedding model has
  /// format 2 and an `embedding` object (see [`Embedding::to_json`]).
  /// [`Schema::from_json`] reads it back.
  pub fn to_json(&self) -> Value {
    let vector = self.vector.as_ref().map(|v| {
      let index = match v.index {
        IndexKind::Flat => json!({"kind": "flat"}),
        IndexKind::Hnsw { m, ef_construction } => json!({
          "kind": "hnsw", "m": m, "ef_construction": ef_construction
        }),
      };
      json!({
        "dim": v.dim,
        "metric": metric_name(v.metric),
        "index": index,
        // Unknown kinds are rejected by validate().
        "quantization": quant_name(v.quantization).unwrap_or("unsupported"),
      })
    });
    let a = &self.analyzer;
    let stemmer = match &a.stemmer {
      StemmerChoice::None => "none",
      StemmerChoice::PorterEnglish => "porter_english",
      // Rejected by validate().
      _ => "unsupported",
    };
    let mut out = json!({
      "format": if self.embedding.is_some() {
        SCHEMA_FORMAT
      } else {
        SCHEMA_FORMAT_V1
      },
      "vector": vector,
      "text_fields": self.text_fields,
      "analyzer": {
        "fold_diacritics": a.fold_diacritics,
        "english_stop_words": a.english_stop_words,
        "stemmer": stemmer,
        "max_token_bytes": a.max_token_bytes,
      },
      "filterable": self.filterable.iter().map(|f| json!({
        "name": f.name, "kind": f.kind.name()
      })).collect::<Vec<_>>(),
    });
    // Only schemas with a model have the key (and format 2), so other
    // collections stay readable by releases before 1.3.
    if let Some(e) = &self.embedding {
      let mut e = e.clone();
      if e.fields.is_empty() {
        e.fields = self.text_fields.clone();
      }
      out["embedding"] = e.to_json();
    }
    out
  }

  /// Parses the JSON form written by [`Schema::to_json`] and validates
  /// the schema. Keys may be left out: `format` (the current one),
  /// `vector` (none), `text_fields` and `filterable` (empty), `analyzer`
  /// and each of its settings ([`AnalyzerConfig::default`]),
  /// `vector.index` (HNSW with `m = 16`, `ef_construction = 200`) and
  /// `vector.quantization` (`none`), `embedding` (none; see
  /// [`Embedding::from_json`]). Unknown keys are refused, so a typo
  /// does not silently fall back to a default. Errors are
  /// [`Error::InvalidArgument`] naming the offending key.
  pub fn from_json(v: &Value) -> Result<Self> {
    let o = object(v, "schema")?;
    known(
      o,
      "schema",
      &[
        "format",
        "vector",
        "text_fields",
        "analyzer",
        "filterable",
        "embedding",
      ],
    )?;
    let has_embedding = !matches!(o.get("embedding"), None | Some(Value::Null));
    match o.get("format").map(Value::as_u64) {
      None => {}
      Some(Some(SCHEMA_FORMAT_V1)) if !has_embedding => {}
      Some(Some(SCHEMA_FORMAT)) if has_embedding => {}
      Some(_) => {
        let want = if has_embedding {
          SCHEMA_FORMAT
        } else {
          SCHEMA_FORMAT_V1
        };
        return Err(Error::invalid(format!(
          "schema.format {} is not supported (expected {want})",
          o["format"]
        )));
      }
    }
    let vector = match o.get("vector") {
      None | Some(Value::Null) => None,
      Some(f) => Some(parse_vector(f)?),
    };
    let text_fields = match o.get("text_fields") {
      None | Some(Value::Null) => Vec::new(),
      Some(Value::Array(a)) => a
        .iter()
        .enumerate()
        .map(|(i, f)| {
          f.as_str().map(String::from).ok_or_else(|| {
            Error::invalid(format!("schema.text_fields[{i}] must be a string"))
          })
        })
        .collect::<Result<Vec<_>>>()?,
      Some(_) => {
        return Err(Error::invalid(
          "schema.text_fields must be an array of strings",
        ));
      }
    };
    let analyzer = match o.get("analyzer") {
      None | Some(Value::Null) => AnalyzerConfig::default(),
      Some(a) => parse_analyzer(a)?,
    };
    let filterable = match o.get("filterable") {
      None | Some(Value::Null) => Vec::new(),
      Some(Value::Array(a)) => a
        .iter()
        .enumerate()
        .map(|(i, f)| parse_field(f, &format!("schema.filterable[{i}]")))
        .collect::<Result<Vec<_>>>()?,
      Some(_) => {
        return Err(Error::invalid("schema.filterable must be an array"));
      }
    };
    let embedding = match o.get("embedding") {
      None | Some(Value::Null) => None,
      Some(e) => Some(Embedding::parse(e, &text_fields)?),
    };
    let s = Schema {
      vector,
      text_fields,
      analyzer,
      filterable,
      embedding,
    };
    s.validate()?;
    Ok(s)
  }

  /// Parses the schema stored in a manifest; any problem means the file
  /// is damaged.
  pub(crate) fn from_stored(v: &Value) -> Result<Self> {
    let format = v.get("format").and_then(Value::as_u64);
    if let Some(f) = format.filter(|&f| f > SCHEMA_FORMAT) {
      return Err(Error::newer_format(
        "schema",
        u32::try_from(f).unwrap_or(u32::MAX),
        SCHEMA_FORMAT as u32,
      ));
    }
    if format != Some(SCHEMA_FORMAT) && format != Some(SCHEMA_FORMAT_V1) {
      return Err(Error::corrupt("schema: bad format version"));
    }
    let s = Self::from_json(v).map_err(|e| match e {
      Error::InvalidArgument(m) => Error::corrupt(format!("stored {m}")),
      e => e,
    })?;
    if s
      .embedding
      .as_ref()
      .is_some_and(|e| e.sha256.model.is_empty())
    {
      return Err(Error::corrupt("stored schema: embedding without sha256"));
    }
    Ok(s)
  }
}

fn object<'a>(
  v: &'a Value,
  at: &str,
) -> Result<&'a serde_json::Map<String, Value>> {
  v.as_object()
    .ok_or_else(|| Error::invalid(format!("{at} must be an object")))
}

/// Refuses keys of `o` (at path `at`) not in `allowed`.
fn known(
  o: &serde_json::Map<String, Value>,
  at: &str,
  allowed: &[&str],
) -> Result<()> {
  match o.keys().find(|k| !allowed.contains(&k.as_str())) {
    Some(k) => Err(Error::invalid(format!(
      "{at} has unknown key {k:?} (known: {})",
      allowed.join(", ")
    ))),
    None => Ok(()),
  }
}

fn string<'a>(v: Option<&'a Value>, at: &str) -> Result<&'a str> {
  v.and_then(Value::as_str)
    .ok_or_else(|| Error::invalid(format!("{at} must be a string")))
}

fn uint(v: Option<&Value>, at: &str) -> Result<u64> {
  v.and_then(Value::as_u64).ok_or_else(|| {
    Error::invalid(format!("{at} must be a non-negative integer"))
  })
}

fn usize_of(v: Option<&Value>, at: &str) -> Result<usize> {
  usize::try_from(uint(v, at)?)
    .map_err(|_| Error::invalid(format!("{at} is too large")))
}

fn parse_vector(v: &Value) -> Result<VectorField> {
  let o = object(v, "schema.vector")?;
  known(
    o,
    "schema.vector",
    &["dim", "metric", "index", "quantization"],
  )?;
  let dim = usize_of(o.get("dim"), "schema.vector.dim")?;
  let m = string(o.get("metric"), "schema.vector.metric")?;
  let metric = Metric::parse(m).ok_or_else(|| {
    Error::invalid(format!(
      "schema.vector.metric {m:?} is not one of l2, dot, cosine"
    ))
  })?;
  let quantization = match o.get("quantization") {
    None | Some(Value::Null) => Quantization::None,
    q => {
      let q = string(q, "schema.vector.quantization")?;
      parse_quant(q).ok_or_else(|| {
        Error::invalid(format!(
          "schema.vector.quantization {q:?} is not one of none, sq8, binary"
        ))
      })?
    }
  };
  let index = match o.get("index") {
    None | Some(Value::Null) => VectorField::hnsw(dim, metric).index,
    Some(ix) => {
      let at = "schema.vector.index";
      let io = object(ix, at)?;
      known(io, at, &["kind", "m", "ef_construction"])?;
      match string(io.get("kind"), "schema.vector.index.kind")? {
        "flat" => {
          known(io, at, &["kind"])?;
          IndexKind::Flat
        }
        "hnsw" => IndexKind::Hnsw {
          m: match io.get("m") {
            None => 16,
            m => usize_of(m, "schema.vector.index.m")?,
          },
          ef_construction: match io.get("ef_construction") {
            None => 200,
            e => usize_of(e, "schema.vector.index.ef_construction")?,
          },
        },
        k => {
          return Err(Error::invalid(format!(
            "schema.vector.index.kind {k:?} is not one of hnsw, flat"
          )));
        }
      }
    }
  };
  Ok(VectorField {
    dim,
    metric,
    index,
    quantization,
  })
}

fn parse_analyzer(v: &Value) -> Result<AnalyzerConfig> {
  let at = "schema.analyzer";
  let o = object(v, at)?;
  known(
    o,
    at,
    &[
      "fold_diacritics",
      "english_stop_words",
      "stemmer",
      "max_token_bytes",
    ],
  )?;
  let mut a = AnalyzerConfig::default();
  let flag = |name: &str| -> Result<Option<bool>> {
    match o.get(name) {
      None => Ok(None),
      Some(b) => b.as_bool().map(Some).ok_or_else(|| {
        Error::invalid(format!("{at}.{name} must be true or false"))
      }),
    }
  };
  if let Some(b) = flag("fold_diacritics")? {
    a.fold_diacritics = b;
  }
  if let Some(b) = flag("english_stop_words")? {
    a.english_stop_words = b;
  }
  if let Some(st) = o.get("stemmer") {
    a.stemmer = match string(Some(st), "schema.analyzer.stemmer")? {
      "none" => StemmerChoice::None,
      "porter_english" => StemmerChoice::PorterEnglish,
      x => {
        return Err(Error::invalid(format!(
          "schema.analyzer.stemmer {x:?} is not one of none, porter_english"
        )));
      }
    };
  }
  if let Some(n) = o.get("max_token_bytes") {
    let at = "schema.analyzer.max_token_bytes";
    a.max_token_bytes = u16::try_from(uint(Some(n), at)?)
      .map_err(|_| Error::invalid(format!("{at} must be at most 65535")))?;
  }
  Ok(a)
}

fn parse_field(v: &Value, at: &str) -> Result<FieldSpec> {
  let o = object(v, at)?;
  known(o, at, &["name", "kind"])?;
  let name = string(o.get("name"), &format!("{at}.name"))?;
  let k = string(o.get("kind"), &format!("{at}.kind"))?;
  let kind = FieldKind::parse(k).ok_or_else(|| {
    Error::invalid(format!(
      "{at}.kind {k:?} is not one of keyword, integer, float, bool"
    ))
  })?;
  Ok(FieldSpec {
    name: name.into(),
    kind,
  })
}

fn check_name(name: &str, what: &str) -> Result<()> {
  if name.is_empty() || name.len() > 255 {
    return Err(Error::invalid(format!(
      "{what} name must be 1 to 255 bytes long"
    )));
  }
  Ok(())
}

fn metric_name(m: Metric) -> &'static str {
  match m {
    Metric::L2 => "l2",
    Metric::Dot => "dot",
    Metric::Cosine => "cosine",
  }
}

fn quant_name(q: Quantization) -> Option<&'static str> {
  match q {
    Quantization::None => Some("none"),
    Quantization::Sq8 => Some("sq8"),
    Quantization::Binary => Some("binary"),
    _ => None,
  }
}

fn parse_quant(s: &str) -> Option<Quantization> {
  match s {
    "none" => Some(Quantization::None),
    "sq8" => Some(Quantization::Sq8),
    "binary" => Some(Quantization::Binary),
    _ => None,
  }
}

/// The longest `max_tokens` an embedding may set.
const MAX_TOKENS: usize = 8192;

fn is_sha256(s: &str) -> bool {
  s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Model names are directory names under the models directory.
fn check_model_name(name: &str) -> Result<()> {
  let ok = !name.is_empty()
    && name.len() <= 255
    && name != "."
    && name != ".."
    && !name.contains(['/', '\\', ':', '\0']);
  if !ok {
    return Err(Error::invalid(format!(
      "embedding: model name {name:?} must be 1 to 255 bytes, a directory \
       name under the models directory (no '/', '\\', ':')"
    )));
  }
  Ok(())
}

/// The embedding model of a collection: documents written without a
/// vector get one computed from their text, and searches can take text
/// alone ([`crate::Query::semantic`], [`crate::Query::hybrid_text`]).
///
/// The model is a directory named [`Embedding::model`] under the models
/// directory ([`crate::Options::models_dir`]) holding the model exported
/// to ONNX (`model.onnx`), its `tokenizer.json` and `config.json`. A
/// collection records the SHA-256 of the three files it was created with
/// and refuses to embed with any other files, so its vectors always come
/// from one model. The model runs on ONNX Runtime (see
/// [`crate::embed`]).
/// Vectors given with a document are stored as they are.
///
/// Embedding needs the `embed` feature of this crate (the `muninn`
/// server, its Docker image and the Python package have it). Without it
/// such a collection still opens and serves searches by vector and
/// keywords; writes must then carry their vectors.
///
/// ```
/// use muninn::{Embedding, Metric, Schema, VectorField};
/// let schema = Schema::vector(VectorField::hnsw(384, Metric::Cosine))
///   .text_fields(["title", "body"])
///   .embedding(Embedding::known("bge-small-en-v1.5")?.fields(["body"]));
/// # schema.validate()?;
/// # Ok::<(), muninn::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Embedding {
  /// The model's name: a known model ([`crate::embed::known_models`]) or
  /// the name of a directory under the models directory.
  pub model: String,
  /// SHA-256 of the model's three files (`model.onnx`,
  /// `tokenizer.json`, `config.json`), lowercase hex. Known models bring
  /// theirs; for other models they are empty until the collection is
  /// created, which reads them from the files.
  pub sha256: ModelHashes,
  /// The text fields whose text is embedded, joined by a line break in
  /// this order (fields a document leaves out are skipped). Empty means
  /// all text fields of the schema (the stored schema lists them).
  pub fields: Vec<String>,
  /// How the model's token vectors become one vector.
  pub pooling: Pooling,
  /// Scale vectors to length 1.
  pub normalize: bool,
  /// Tokens per text; longer texts are cut at the end.
  pub max_tokens: usize,
  /// Put in front of search queries before they are embedded.
  pub query_prefix: String,
  /// Put in front of each document's text before it is embedded.
  pub document_prefix: String,
}

impl Embedding {
  /// A known model (see [`crate::embed::known_models`]) with the settings
  /// its authors prescribe, embedding every text field. Fails with
  /// `InvalidArgument` for a name muninn does not know; use
  /// [`Embedding::custom`] for other models.
  pub fn known(name: &str) -> Result<Embedding> {
    let m = muninn_embed::known_model(name).ok_or_else(|| {
      Error::invalid(format!(
        "embedding: no known model is called {name:?} (known: {}); give \
         the pooling of another model to use it",
        known_names()
      ))
    })?;
    Ok(Embedding {
      model: m.name.to_string(),
      sha256: m.hashes(),
      fields: Vec::new(),
      pooling: m.pooling,
      normalize: m.normalize,
      max_tokens: m.max_tokens,
      query_prefix: m.query_prefix.to_string(),
      document_prefix: m.document_prefix.to_string(),
    })
  }

  /// Any other BERT-family model, in directory `name` under the models
  /// directory, pooled with `pooling`: vectors normalised, 512 tokens, no
  /// prefixes, unless set. The files' hashes are read from the model when
  /// the collection is created.
  pub fn custom(name: impl Into<String>, pooling: Pooling) -> Embedding {
    Embedding {
      model: name.into(),
      sha256: ModelHashes::default(),
      fields: Vec::new(),
      pooling,
      normalize: true,
      max_tokens: 512,
      query_prefix: String::new(),
      document_prefix: String::new(),
    }
  }

  /// Sets the text fields to embed.
  pub fn fields<S: Into<String>>(
    mut self,
    fields: impl IntoIterator<Item = S>,
  ) -> Self {
    self.fields = fields.into_iter().map(Into::into).collect();
    self
  }

  /// Sets the expected SHA-256 of the model's three files.
  pub fn sha256(mut self, hashes: ModelHashes) -> Self {
    self.sha256 = hashes;
    self
  }

  /// Sets whether vectors are normalised.
  pub fn normalize(mut self, on: bool) -> Self {
    self.normalize = on;
    self
  }

  /// Sets the tokens per text.
  pub fn max_tokens(mut self, n: usize) -> Self {
    self.max_tokens = n;
    self
  }

  /// Sets the prefix of search queries.
  pub fn query_prefix(mut self, p: impl Into<String>) -> Self {
    self.query_prefix = p.into();
    self
  }

  /// Sets the prefix of documents.
  pub fn document_prefix(mut self, p: impl Into<String>) -> Self {
    self.document_prefix = p.into();
    self
  }

  /// How to run the model.
  pub fn settings(&self) -> muninn_embed::ModelSettings {
    muninn_embed::ModelSettings::new(self.pooling)
      .normalize(self.normalize)
      .max_tokens(self.max_tokens)
      .query_prefix(self.query_prefix.clone())
      .document_prefix(self.document_prefix.clone())
  }

  /// The text of `doc` this model embeds: its [`Embedding::fields`]
  /// (empty: `text_fields`) joined by line breaks, with the document
  /// prefix in front. `None` if the document has none of the fields.
  pub(crate) fn document_text(
    &self,
    doc: &crate::Document,
    text_fields: &[String],
  ) -> Option<String> {
    let fields = if self.fields.is_empty() {
      text_fields
    } else {
      &self.fields
    };
    let mut out = self.document_prefix.clone();
    let mut any = false;
    for f in fields {
      if let Some(t) = doc.text.get(f) {
        if any {
          out.push('\n');
        }
        out.push_str(t);
        any = true;
      }
    }
    any.then_some(out)
  }

  /// The JSON form, every setting spelled out:
  ///
  /// ```json
  /// {"model": "bge-small-en-v1.5",
  ///  "sha256": {"model": "828e...", "tokenizer": "d241...",
  ///             "config": "094f..."},
  ///  "fields": ["body"], "pooling": "cls", "normalize": true,
  ///  "max_tokens": 512,
  ///  "query_prefix": "Represent this sentence for searching relevant passages: ",
  ///  "document_prefix": ""}
  /// ```
  pub fn to_json(&self) -> Value {
    json!({
      "model": self.model,
      "sha256": {
        "model": self.sha256.model,
        "tokenizer": self.sha256.tokenizer,
        "config": self.sha256.config,
      },
      "fields": self.fields,
      "pooling": self.pooling.name(),
      "normalize": self.normalize,
      "max_tokens": self.max_tokens,
      "query_prefix": self.query_prefix,
      "document_prefix": self.document_prefix,
    })
  }

  /// Parses the JSON form of [`Embedding::to_json`]. Only `model` is
  /// needed for a known model: every other key takes the model's value
  /// (`fields`: all text fields). Another model needs `pooling` (`cls`
  /// or `mean`); `normalize` defaults to true, `max_tokens` to 512, the
  /// prefixes to none, `sha256` (an object with the hashes of `model`,
  /// `tokenizer` and `config`) to those of the files when the collection
  /// is created. `text_fields` are the schema's, the default
  /// of `fields`. Unknown keys are refused.
  pub fn from_json(v: &Value, text_fields: &[String]) -> Result<Embedding> {
    Embedding::parse(v, text_fields)
  }

  fn parse(v: &Value, text_fields: &[String]) -> Result<Embedding> {
    let at = "schema.embedding";
    let o = object(v, at)?;
    known(
      o,
      at,
      &[
        "model",
        "sha256",
        "fields",
        "pooling",
        "normalize",
        "max_tokens",
        "query_prefix",
        "document_prefix",
      ],
    )?;
    let model = string(o.get("model"), "schema.embedding.model")?;
    let pooling = match o.get("pooling") {
      None | Some(Value::Null) => None,
      p => {
        let p = string(p, "schema.embedding.pooling")?;
        Some(Pooling::parse(p).ok_or_else(|| {
          Error::invalid(format!(
            "schema.embedding.pooling {p:?} is not one of cls, mean"
          ))
        })?)
      }
    };
    let mut e = match (muninn_embed::known_model(model), pooling) {
      (Some(_), _) => {
        let mut e = Embedding::known(model)?;
        if let Some(p) = pooling {
          e.pooling = p;
        }
        e
      }
      (None, Some(p)) => Embedding::custom(model, p),
      (None, None) => {
        check_model_name(model)?;
        return Err(Error::invalid(format!(
          "schema.embedding: {model:?} is not a known model ({}); for \
           another model, give its pooling (\"cls\" or \"mean\", see its \
           model card)",
          known_names()
        )));
      }
    };
    let text = |k: &str| -> Result<Option<String>> {
      match o.get(k) {
        None | Some(Value::Null) => Ok(None),
        v => Ok(Some(string(v, &format!("{at}.{k}"))?.to_string())),
      }
    };
    match o.get("sha256") {
      None | Some(Value::Null) => {}
      Some(h) => {
        let at = "schema.embedding.sha256";
        let ho = object(h, at)?;
        known(ho, at, &["model", "tokenizer", "config"])?;
        let get = |k: &str| -> Result<String> {
          Ok(string(ho.get(k), &format!("{at}.{k}"))?.to_string())
        };
        e.sha256 =
          ModelHashes::new(get("model")?, get("tokenizer")?, get("config")?);
      }
    }
    if let Some(p) = text("query_prefix")? {
      e.query_prefix = p;
    }
    if let Some(p) = text("document_prefix")? {
      e.document_prefix = p;
    }
    match o.get("normalize") {
      None | Some(Value::Null) => {}
      Some(b) => {
        e.normalize = b.as_bool().ok_or_else(|| {
          Error::invalid(format!("{at}.normalize must be true or false"))
        })?;
      }
    }
    match o.get("max_tokens") {
      None | Some(Value::Null) => {}
      n => e.max_tokens = usize_of(n, "schema.embedding.max_tokens")?,
    }
    e.fields = match o.get("fields") {
      None | Some(Value::Null) => text_fields.to_vec(),
      Some(Value::Array(a)) => a
        .iter()
        .enumerate()
        .map(|(i, f)| {
          f.as_str().map(String::from).ok_or_else(|| {
            Error::invalid(format!("{at}.fields[{i}] must be a string"))
          })
        })
        .collect::<Result<Vec<_>>>()?,
      Some(_) => {
        return Err(Error::invalid(format!(
          "{at}.fields must be an array of strings"
        )));
      }
    };
    Ok(e)
  }
}

fn known_names() -> String {
  muninn_embed::known_models()
    .iter()
    .map(|m| m.name)
    .collect::<Vec<_>>()
    .join(", ")
}

/// The vector field of a schema.
///
/// ```
/// use muninn::{IndexKind, Metric, Quantization, VectorField};
/// let f = VectorField::hnsw(384, Metric::Cosine)
///   .index(IndexKind::hnsw(32, 400))
///   .quantization(Quantization::Sq8);
/// # let _ = f;
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct VectorField {
  /// Dimensions of every vector.
  pub dim: usize,
  /// How vectors are compared.
  pub metric: Metric,
  /// Index built for segments. The in-memory part of a collection is
  /// always searched exactly.
  pub index: IndexKind,
  /// Compression of segment vectors for the first search pass; the best
  /// candidates are re-scored with the full vectors.
  pub quantization: Quantization,
}

impl VectorField {
  /// An exact (flat) vector field.
  pub fn flat(dim: usize, metric: Metric) -> Self {
    Self {
      dim,
      metric,
      index: IndexKind::Flat,
      quantization: Quantization::None,
    }
  }

  /// An HNSW vector field with `m = 16`, `ef_construction = 200`.
  pub fn hnsw(dim: usize, metric: Metric) -> Self {
    Self {
      dim,
      metric,
      index: IndexKind::Hnsw {
        m: 16,
        ef_construction: 200,
      },
      quantization: Quantization::None,
    }
  }

  /// Sets the quantisation.
  pub fn quantization(mut self, q: Quantization) -> Self {
    self.quantization = q;
    self
  }

  /// Sets the index kind, for example HNSW with other parameters.
  pub fn index(mut self, index: IndexKind) -> Self {
    self.index = index;
    self
  }
}

/// How segment vectors are indexed. More kinds may be added in minor
/// versions, so a `match` needs a catch-all arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IndexKind {
  /// Exact scan. Best below roughly 50 000 vectors per collection.
  Flat,
  /// HNSW graph: approximate, fast at any size. Segments smaller than
  /// [`crate::Options::hnsw_min_docs`] are still scanned exactly. Build
  /// it with [`IndexKind::hnsw`]; more parameters may be added, so
  /// patterns need `..`.
  #[non_exhaustive]
  Hnsw {
    /// Neighbours per node (level 0 keeps `2 * m`).
    m: usize,
    /// Candidate-list size during construction.
    ef_construction: usize,
  },
}

impl IndexKind {
  /// HNSW with `m` neighbours per node and candidate-list size
  /// `ef_construction` during construction (the defaults are 16 and
  /// 200, see [`VectorField::hnsw`]).
  pub fn hnsw(m: usize, ef_construction: usize) -> Self {
    Self::Hnsw { m, ef_construction }
  }
}

/// A payload field declared for filtering.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FieldSpec {
  /// Dot-separated path into the payload, e.g. `"meta.lang"`.
  pub name: String,
  /// Value type.
  pub kind: FieldKind,
}

impl FieldSpec {
  /// A field of `kind` at path `name`.
  pub fn new(name: impl Into<String>, kind: FieldKind) -> Self {
    Self {
      name: name.into(),
      kind,
    }
  }

  /// A keyword (exact string match) field.
  pub fn keyword(name: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      kind: FieldKind::Keyword,
    }
  }

  /// An integer field.
  pub fn integer(name: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      kind: FieldKind::Integer,
    }
  }

  /// A floating-point field.
  pub fn float(name: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      kind: FieldKind::Float,
    }
  }

  /// A boolean field.
  pub fn boolean(name: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      kind: FieldKind::Bool,
    }
  }
}

/// Value type of a [`FieldSpec`]. More types may be added in minor
/// versions, so a `match` needs a catch-all arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldKind {
  /// Strings matched exactly.
  Keyword,
  /// 64-bit integers, for equality and ranges.
  Integer,
  /// 64-bit floats, for equality and ranges.
  Float,
  /// `true` / `false`.
  Bool,
}

impl FieldKind {
  fn name(self) -> &'static str {
    match self {
      Self::Keyword => "keyword",
      Self::Integer => "integer",
      Self::Float => "float",
      Self::Bool => "bool",
    }
  }

  fn filter_type(self) -> muninn_filter::FieldType {
    match self {
      Self::Keyword => muninn_filter::FieldType::Keyword,
      Self::Integer => muninn_filter::FieldType::Integer,
      Self::Float => muninn_filter::FieldType::Float,
      Self::Bool => muninn_filter::FieldType::Bool,
    }
  }

  fn parse(s: &str) -> Option<Self> {
    match s {
      "keyword" => Some(Self::Keyword),
      "integer" => Some(Self::Integer),
      "float" => Some(Self::Float),
      "bool" => Some(Self::Bool),
      _ => None,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn json_round_trip() {
    let s = Schema::vector(
      VectorField::hnsw(64, Metric::Cosine).quantization(Quantization::Sq8),
    )
    .text_fields(["title", "body"])
    .analyzer(AnalyzerConfig::english())
    .filterable(FieldSpec::keyword("lang"))
    .filterable(FieldSpec::integer("year"))
    .filterable(FieldSpec::float("price"))
    .filterable(FieldSpec::boolean("meta.ok"));
    s.validate().unwrap();
    assert_eq!(Schema::from_json(&s.to_json()).unwrap(), s);
    let t = Schema::text(["a"]);
    assert_eq!(Schema::from_json(&t.to_json()).unwrap(), t);
  }

  #[test]
  fn validation() {
    assert!(Schema::text(Vec::<String>::new()).validate().is_err());
    assert!(Schema::text(["a", "a"]).validate().is_err());
    assert!(
      Schema::vector(VectorField::flat(0, Metric::L2))
        .validate()
        .is_err()
    );
    let mut s = Schema::text(["a"]);
    s.analyzer.stemmer = StemmerChoice::Custom("x".into());
    assert!(s.validate().is_err());
    let mut bad = Schema::text(["a"]).to_json();
    bad["format"] = json!(99);
    assert!(Schema::from_json(&bad).is_err());
    assert!(Schema::from_stored(&bad).is_err());
  }

  #[test]
  fn json_defaults_and_errors() {
    let s = Schema::from_json(&json!({
      "vector": {"dim": 3, "metric": "cosine"},
      "text_fields": ["title"],
    }))
    .unwrap();
    assert_eq!(
      s,
      Schema::vector(VectorField::hnsw(3, Metric::Cosine))
        .text_fields(["title"])
    );
    // The stored form needs its format version.
    assert!(matches!(
      Schema::from_stored(&json!({"text_fields": ["a"]})),
      Err(Error::Corrupt(_))
    ));
    let err = |v: Value| match Schema::from_json(&v) {
      Err(Error::InvalidArgument(m)) => m,
      other => panic!("{other:?}"),
    };
    assert!(err(json!({"text_fields": ["a"], "vectr": {}})).contains("vectr"));
    assert!(
      err(json!({"vector": {"dim": 3, "metric": "manhattan"}}))
        .contains("schema.vector.metric")
    );
    assert!(
      err(json!({"vector": {"dim": 3, "metric": "l2",
                 "index": {"kind": "flat", "m": 4}}}))
      .contains("\"m\"")
    );
    assert!(
      err(json!({"text_fields": ["a"],
                 "filterable": [{"name": "x", "kind": "date"}]}))
      .contains("schema.filterable[0].kind")
    );
    assert!(err(json!({})).contains("vector field"));
  }
}
