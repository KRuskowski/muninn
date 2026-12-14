//! Text embeddings for the muninn database: turns text into vectors with
//! a BERT-family encoder, in pure Rust, inside your process.
//!
//! A model is a directory in the Hugging Face layout: `config.json`,
//! `tokenizer.json` and `model.safetensors`. [`known_models`] lists the
//! models muninn knows by name, with their download addresses and
//! SHA-256 hashes; `muninn model fetch <name>` downloads one into the
//! models directory ([`models_dir`]). muninn never downloads anything on
//! its own.
//!
//! ```no_run
//! use muninn_embed::{Embedder, known_model};
//!
//! # fn main() -> muninn_core::Result<()> {
//! let model = known_model("bge-small-en-v1.5").unwrap();
//! let dir = muninn_embed::models_dir().unwrap().join(model.name);
//! let e = Embedder::open(&dir, &model.settings(), 0)?;
//! let docs = e.embed_documents(&["muninn is a vector database"])?;
//! let query = e.embed_query("which database stores vectors?")?;
//! assert_eq!(docs[0].len(), 384);
//! # let _ = query;
//! # Ok(())
//! # }
//! ```
//!
//! # How it runs
//!
//! Texts are tokenised by the `tokenizers` crate (built without C
//! dependencies) and encoded in groups without padding: a group's tokens
//! are stacked for the linear layers, and attention runs per text. Matrix
//! products come from the `gemm` crate, element-wise steps from SIMD
//! kernels. One call runs in parallel on the embedder's own thread pool. The
//! work is split the same way whatever the number of threads, so a call
//! returns the same vectors, bit for bit, with any thread count. A text
//! embedded alone or together with others may differ in the last bits,
//! and so may processors with different SIMD units.

#![warn(missing_docs)]

#[cfg(feature = "runtime")]
mod bert;
#[cfg(feature = "runtime")]
mod kernels;
mod models;
#[cfg(feature = "runtime")]
mod runtime;
#[cfg(feature = "runtime")]
mod safetensors;

use std::path::PathBuf;

pub use models::{KnownModel, ModelFile, known_model, known_models};
#[cfg(feature = "runtime")]
pub use runtime::{Embedder, default_threads, sha256_file, sha256_hex};
/// Tiny random models for tests. Not part of the stable API.
#[cfg(feature = "runtime")]
#[doc(hidden)]
pub mod testing;

/// The encoder's configuration file in a model directory.
pub const CONFIG_FILE: &str = "config.json";
/// The tokenizer file in a model directory.
pub const TOKENIZER_FILE: &str = "tokenizer.json";
/// The weights file in a model directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// The files a model directory must hold, sorted.
pub const MODEL_FILES: [&str; 3] = [CONFIG_FILE, WEIGHTS_FILE, TOKENIZER_FILE];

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
