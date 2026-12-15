//! Embedding text with a collection's model ([`crate::Embedding`]).
//!
//! A collection loads its model on first use, not at open: opening stays
//! fast, and a collection whose model is missing still opens and serves
//! everything that needs no embedding. Loading checks the SHA-256 of the
//! three files against the schema and refuses any other files. Loaded models
//! are shared by every collection (of any database in the process) that
//! uses the same files with the same settings and thread count, and
//! freed when the last of them is closed. A failed load is not
//! remembered: the next write or search tries again, so fetching the
//! model fixes a running collection.
//!
//! Vectors are computed before a write is logged, so the log holds them
//! and replaying it never needs the model.

use std::sync::{Arc, Mutex};

use muninn_core::{Error, Result};

use crate::options::Options;
use crate::schema::Schema;
use crate::types::Document;

/// A collection's model, once loaded.
#[derive(Default)]
pub(crate) struct ModelSlot {
  #[cfg(feature = "embed")]
  loaded: Mutex<Option<Arc<muninn_embed::Embedder>>>,
  #[cfg(not(feature = "embed"))]
  _none: Mutex<Option<Arc<()>>>,
}

/// Fills in the vector of every document in `docs` that has none, from
/// its text, when the schema has an embedding model. Returns `None` when
/// nothing needs a vector (the documents are used as they are).
pub(crate) fn fill_vectors(
  name: &str,
  schema: &Schema,
  opts: &Options,
  slot: &ModelSlot,
  docs: &[Document],
) -> Result<Option<Vec<Document>>> {
  let Some(e) = &schema.embedding else {
    return Ok(None);
  };
  let missing: Vec<usize> = docs
    .iter()
    .enumerate()
    .filter(|(_, d)| d.vector.is_none())
    .map(|(i, _)| i)
    .collect();
  if missing.is_empty() {
    return Ok(None);
  }
  let mut texts = Vec::with_capacity(missing.len());
  for &i in &missing {
    match e.document_text(&docs[i], &schema.text_fields) {
      Some(t) => texts.push(t),
      None => {
        return Err(Error::invalid(format!(
          "document {:?} has no vector and none of the text fields its \
           vector is made from ({})",
          docs[i].id,
          if e.fields.is_empty() {
            schema.text_fields.join(", ")
          } else {
            e.fields.join(", ")
          }
        )));
      }
    }
  }
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let vectors = embed(name, schema, opts, slot, &refs)?;
  let mut out = docs.to_vec();
  for (i, v) in missing.into_iter().zip(vectors) {
    out[i].vector = Some(v);
  }
  Ok(Some(out))
}

/// The vector of search query `text` (the query prefix put in front).
pub(crate) fn query_vector(
  name: &str,
  schema: &Schema,
  opts: &Options,
  slot: &ModelSlot,
  text: &str,
) -> Result<Vec<f32>> {
  let Some(e) = &schema.embedding else {
    return Err(Error::invalid(format!(
      "collection {name:?} has no embedding model, so it cannot search by \
       the meaning of text; search with a vector or by keywords"
    )));
  };
  let q = format!("{}{text}", e.query_prefix);
  let mut v = embed(name, schema, opts, slot, &[&q])?;
  Ok(v.pop().unwrap_or_default())
}

#[cfg(not(feature = "embed"))]
fn embed(
  name: &str,
  _schema: &Schema,
  _opts: &Options,
  _slot: &ModelSlot,
  _texts: &[&str],
) -> Result<Vec<Vec<f32>>> {
  Err(Error::invalid(format!(
    "collection {name:?} embeds text with a model, but this build of \
     muninn cannot run models (the `embed` feature of muninn-db is off); \
     give documents their vectors and search with vectors or keywords"
  )))
}

#[cfg(feature = "embed")]
fn embed(
  name: &str,
  schema: &Schema,
  opts: &Options,
  slot: &ModelSlot,
  texts: &[&str],
) -> Result<Vec<Vec<f32>>> {
  let model = {
    let mut g = slot.loaded.lock().unwrap_or_else(|e| e.into_inner());
    match &*g {
      Some(m) => m.clone(),
      None => {
        let m = load(name, schema, opts)?;
        *g = Some(m.clone());
        m
      }
    }
  };
  model.embed(texts)
}

/// Loaded models by what makes them interchangeable.
#[cfg(feature = "embed")]
type Registry = std::collections::HashMap<
  (std::path::PathBuf, muninn_embed::ModelHashes, String, usize),
  std::sync::Weak<muninn_embed::Embedder>,
>;

#[cfg(feature = "embed")]
fn load(
  name: &str,
  schema: &Schema,
  opts: &Options,
) -> Result<Arc<muninn_embed::Embedder>> {
  use std::sync::OnceLock;
  static LOADED: OnceLock<Mutex<Registry>> = OnceLock::new();
  let e = schema.embedding.as_ref().expect("checked by the caller");
  let dim = schema.vector.as_ref().map_or(0, |v| v.dim);
  let dir = opts.resolved_models_dir()?.join(&e.model);
  let settings = e.settings();
  let threads = match opts.embed_threads {
    0 => muninn_embed::default_threads(),
    n => n,
  };
  let key = (
    dir.clone(),
    e.sha256.clone(),
    format!(
      "{:?}/{}/{}",
      settings.pooling, settings.normalize, settings.max_tokens
    ),
    threads,
  );
  let reg = LOADED.get_or_init(Default::default);
  // Held while loading, so two collections never load one model twice.
  let mut reg = reg.lock().unwrap_or_else(|e| e.into_inner());
  reg.retain(|_, w| w.strong_count() > 0);
  if let Some(m) = reg.get(&key).and_then(std::sync::Weak::upgrade) {
    return Ok(m);
  }
  if !dir.join(muninn_embed::MODEL_FILE).exists() {
    let fetch = if muninn_embed::known_model(&e.model).is_some() {
      format!("download it with `muninn model fetch {}`", e.model)
    } else {
      format!(
        "put the model's {} there",
        muninn_embed::MODEL_FILES.join(", ")
      )
    };
    return Err(Error::Unavailable(format!(
      "collection {name:?} embeds text with model {}, which is not in {}: \
       {fetch} (or point MUNINN_MODELS or Options::models_dir at the \
       directory holding it)",
      e.model,
      dir.display()
    )));
  }
  let m =
    muninn_embed::Embedder::open_verified(&dir, &settings, threads, &e.sha256)
      .map_err(|err| match err {
        Error::Unavailable(m) => Error::Unavailable(format!(
          "collection {name:?} was created with other files of model {}: {m} \
       (restore the original files, or re-create the collection for the \
       new ones)",
          e.model
        )),
        err => err,
      })?;
  if m.dim() != dim {
    return Err(Error::Unavailable(format!(
      "model {} in {} makes vectors of {} dimensions, collection {name:?} \
       holds {dim}",
      e.model,
      dir.display(),
      m.dim()
    )));
  }
  let m = Arc::new(m);
  reg.insert(key, Arc::downgrade(&m));
  Ok(m)
}

/// The SHA-256 of the files of an embedding model that does not have
/// them yet (a custom model), read from the models directory.
pub(crate) fn resolve_hashes(
  schema: &mut Schema,
  opts: &Options,
) -> Result<()> {
  let Some(e) = schema.embedding.as_mut() else {
    return Ok(());
  };
  if !e.sha256.model.is_empty() {
    return Ok(());
  }
  #[cfg(feature = "embed")]
  {
    let dir = opts.resolved_models_dir()?.join(&e.model);
    let mut hashes = Vec::with_capacity(3);
    for file in [
      muninn_embed::MODEL_FILE,
      muninn_embed::TOKENIZER_FILE,
      muninn_embed::CONFIG_FILE,
    ] {
      let path = dir.join(file);
      if !path.exists() {
        return Err(Error::invalid(format!(
          "embedding: model {} must be in the models directory when the \
           collection is created ({} is missing), so that the collection \
           can record which files it uses; or give their sha256",
          e.model,
          path.display()
        )));
      }
      hashes.push(muninn_embed::sha256_file(&path)?);
    }
    let [model, tokenizer, config] = <[String; 3]>::try_from(hashes)
      .map_err(|_| Error::invalid("three hashes"))?;
    e.sha256 = muninn_embed::ModelHashes::new(model, tokenizer, config);
    Ok(())
  }
  #[cfg(not(feature = "embed"))]
  {
    let _ = opts;
    Err(Error::invalid(format!(
      "embedding: give the sha256 of model {}'s files (this build of muninn \
       cannot read models: the `embed` feature is off)",
      e.model
    )))
  }
}
