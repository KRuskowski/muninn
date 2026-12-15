//! Text embeddings for the muninn database: turns text into vectors with
//! a BERT-family encoder exported to ONNX, run by ONNX Runtime inside
//! your process.
//!
//! A model is a directory with three files: `model.onnx`,
//! `tokenizer.json` and `config.json` (the Hugging Face layout, with the
//! ONNX export as `model.onnx`). [`known_models`] lists the models muninn
//! knows by name, with their download addresses and the SHA-256 of every
//! file; `muninn model fetch <name>` downloads one into the models
//! directory ([`models_dir`]). muninn never downloads anything on its
//! own.
//!
//! ```no_run
//! use muninn_embed::{Embedder, known_model};
//!
//! # fn main() -> muninn_core::Result<()> {
//! let models = muninn_embed::models_dir().unwrap();
//! let e = Embedder::open_known(&models, "bge-small-en-v1.5", 0)?;
//! let docs = e.embed_documents(&["muninn is a vector database"])?;
//! let query = e.embed_query("which database stores vectors?")?;
//! assert_eq!(docs[0].len(), 384);
//! # let _ = (query, known_model("bge-small-en-v1.5"));
//! # Ok(())
//! # }
//! ```
//!
//! # ONNX Runtime
//!
//! The `runtime` feature (on by default) runs models on [ONNX
//! Runtime](https://onnxruntime.ai) through the `ort` crate, loading
//! the library when the first model is opened: nothing is linked or
//! downloaded at build time. muninn's own packages (the `muninn`
//! program, its Docker image, the Python package) ship Microsoft's
//! release library beside them. Other programs need ONNX Runtime 1.17 or
//! newer: it is found at `ORT_DYLIB_PATH`, at a path given to
//! [`set_onnxruntime_path`], next to the program, or by the system's
//! library search; without it opening a model fails with
//! `Error::Unavailable` saying where it looked.
//!
//! Texts are tokenised by the `tokenizers` crate (built without C
//! dependencies), grouped into batches padded to their longest text,
//! and run with the model's attention mask, so padding does not change
//! a text's vector. Vectors are normalised the way numpy does it, so a
//! model gives the same vectors as fastembed with the same ONNX Runtime.

#![warn(missing_docs)]

mod models;
#[cfg(feature = "runtime")]
mod runtime;

use std::path::PathBuf;

pub use models::{KnownModel, ModelFile, known_model, known_models};
#[cfg(feature = "runtime")]
pub use runtime::{
  Embedder, ORT_DYLIB_PATH, default_threads, onnxruntime_version,
  set_onnxruntime_path, sha256_file, sha256_hex,
};
/// The tiny test model and its reference. Not part of the stable API.
#[doc(hidden)]
pub mod testing;

/// The model's configuration (Hugging Face `config.json`) in a model
/// directory.
pub const CONFIG_FILE: &str = "config.json";
/// The tokenizer file in a model directory.
pub const TOKENIZER_FILE: &str = "tokenizer.json";
/// The ONNX model in a model directory.
pub const MODEL_FILE: &str = "model.onnx";
/// The files a model directory must hold, sorted.
pub const MODEL_FILES: [&str; 3] = [CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE];

/// The SHA-256 of a model's three files, lowercase hex. A collection
/// stores them and refuses to embed with files that differ.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ModelHashes {
  /// Of `model.onnx`.
  pub model: String,
  /// Of `tokenizer.json`.
  pub tokenizer: String,
  /// Of `config.json`.
  pub config: String,
}

impl ModelHashes {
  /// The three hashes.
  pub fn new(
    model: impl Into<String>,
    tokenizer: impl Into<String>,
    config: impl Into<String>,
  ) -> Self {
    Self {
      model: model.into(),
      tokenizer: tokenizer.into(),
      config: config.into(),
    }
  }

  /// `(file name, hash)` of each file.
  pub fn files(&self) -> [(&'static str, &str); 3] {
    [
      (MODEL_FILE, &self.model),
      (TOKENIZER_FILE, &self.tokenizer),
      (CONFIG_FILE, &self.config),
    ]
  }
}

/// The environment variable naming the models directory.
pub const MODELS_ENV: &str = "MUNINN_MODELS";

/// How a model turns the vectors of a text's tokens into one vector.
/// More methods may be added in minor versions, so a `match` needs a
/// catch-all arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Pooling {
  /// The vector of the first token (`[CLS]`), as BGE models use.
  Cls,
  /// The average of all tokens' vectors, as most sentence-transformers
  /// models use.
  Mean,
}

impl Pooling {
  /// The name used in schemas: `cls` or `mean`.
  pub fn name(self) -> &'static str {
    match self {
      Pooling::Cls => "cls",
      Pooling::Mean => "mean",
    }
  }

  /// The pooling called `name` (`cls`, `mean`).
  pub fn parse(name: &str) -> Option<Pooling> {
    match name {
      "cls" => Some(Pooling::Cls),
      "mean" => Some(Pooling::Mean),
      _ => None,
    }
  }
}

/// How to use a model: what its model card prescribes. A known model
/// brings its own ([`KnownModel::settings`]); for any other model, set
/// them from its documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelSettings {
  /// How token vectors become one vector.
  pub pooling: Pooling,
  /// Scale every vector to length 1.
  pub normalize: bool,
  /// Tokens per text, special tokens included; longer texts are cut at
  /// the end. At most the model's `max_position_embeddings`.
  pub max_tokens: usize,
  /// Put in front of every search query before embedding it.
  pub query_prefix: String,
  /// Put in front of every document before embedding it.
  pub document_prefix: String,
}

impl ModelSettings {
  /// Settings with `pooling`, normalisation on, 512 tokens and no
  /// prefixes.
  pub fn new(pooling: Pooling) -> Self {
    Self {
      pooling,
      normalize: true,
      max_tokens: 512,
      query_prefix: String::new(),
      document_prefix: String::new(),
    }
  }

  /// Sets [`ModelSettings::normalize`].
  pub fn normalize(mut self, on: bool) -> Self {
    self.normalize = on;
    self
  }

  /// Sets [`ModelSettings::max_tokens`].
  pub fn max_tokens(mut self, n: usize) -> Self {
    self.max_tokens = n;
    self
  }

  /// Sets [`ModelSettings::query_prefix`].
  pub fn query_prefix(mut self, p: impl Into<String>) -> Self {
    self.query_prefix = p.into();
    self
  }

  /// Sets [`ModelSettings::document_prefix`].
  pub fn document_prefix(mut self, p: impl Into<String>) -> Self {
    self.document_prefix = p.into();
    self
  }
}

/// Where models live unless a program says otherwise: the directory in
/// `MUNINN_MODELS` if set, else `muninn/models` in the user's data
/// directory (`$XDG_DATA_HOME` or `~/.local/share` on Linux,
/// `%LOCALAPPDATA%` on Windows, `~/Library/Application Support` on
/// macOS). Each model is a subdirectory named like the model. `None`
/// when neither the variable nor a home directory is known.
pub fn models_dir() -> Option<PathBuf> {
  if let Some(d) = std::env::var_os(MODELS_ENV).filter(|d| !d.is_empty()) {
    return Some(PathBuf::from(d));
  }
  let env = |k: &str| std::env::var_os(k).filter(|d| !d.is_empty());
  let base = if cfg!(windows) {
    env("LOCALAPPDATA").map(PathBuf::from)
  } else if cfg!(target_os = "macos") {
    env("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
  } else {
    env("XDG_DATA_HOME")
      .map(PathBuf::from)
      .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".local/share")))
  };
  base.map(|b| b.join("muninn").join("models"))
}
