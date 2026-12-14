//! Running a model: [`Embedder`].

use std::path::{Path, PathBuf};

use muninn_core::{Error, Result};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::{
  CONFIG_FILE, ModelSettings, Pooling, TOKENIZER_FILE, WEIGHTS_FILE, bert,
  known_model, known_models, safetensors,
};

/// SHA-256 of `bytes`, lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
  hex(&Sha256::digest(bytes))
}

/// SHA-256 of the file at `path`, lowercase hex, read in pieces.
pub fn sha256_file(path: &Path) -> Result<String> {
  use std::io::Read;
  let mut f = std::fs::File::open(path)?;
  let mut h = Sha256::new();
  let mut buf = vec![0u8; 1 << 20];
  loop {
    let n = f.read(&mut buf)?;
    if n == 0 {
      break;
    }
    h.update(&buf[..n]);
  }
  Ok(hex(&h.finalize()))
}

fn hex(b: &[u8]) -> String {
  b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The number of threads an [`Embedder`] uses when asked for 0: half the
/// logical processors, at least 1 and at most 8, so that embedding does
/// not take a shared machine for itself.
pub fn default_threads() -> usize {
  std::thread::available_parallelism()
    .map_or(1, |n| n.get() / 2)
    .clamp(1, 8)
}

/// A loaded model, ready to embed text. Cheap to share between threads
/// (`&Embedder` is all a call needs); calls from several threads share
/// its thread pool.
pub struct Embedder {
  bert: bert::Bert,
  tokenizer: tokenizers::Tokenizer,
  settings: ModelSettings,
  pool: rayon::ThreadPool,
  threads: usize,
  weights_sha256: String,
  dir: PathBuf,
}

impl std::fmt::Debug for Embedder {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Embedder")
      .field("dir", &self.dir)
      .field("dim", &self.dim())
      .field("settings", &self.settings)
      .field("threads", &self.threads)
      .finish()
  }
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>> {
  std::fs::read(dir.join(name)).map_err(|e| {
    let what = format!("model file {}: {e}", dir.join(name).display());
    if e.kind() == std::io::ErrorKind::NotFound {
      Error::NotFound(what)
    } else {
      Error::Io(std::io::Error::new(e.kind(), what))
    }
  })
}

impl Embedder {
  /// Loads the model in `dir` (`config.json`, `tokenizer.json`,
  /// `model.safetensors`), to be run with `settings` on `threads`
  /// threads (0: [`default_threads`]). Reads the whole weights file,
  /// computing its SHA-256 on the way ([`Embedder::weights_sha256`]).
  ///
  /// Fails with `NotFound` if a file is missing, and `InvalidArgument`
  /// for a model muninn cannot run (not a BERT encoder, unsupported
  /// activation or weight type) or settings that do not fit it.
  pub fn open(
    dir: &Path,
    settings: &ModelSettings,
    threads: usize,
  ) -> Result<Embedder> {
    let cfg = bert::Config::parse(
      std::str::from_utf8(&read(dir, CONFIG_FILE)?)
        .map_err(|_| Error::invalid("config.json is not UTF-8"))?,
    )?;
    if settings.max_tokens < 2 || settings.max_tokens > cfg.max_positions {
      return Err(Error::invalid(format!(
        "max_tokens {} must be between 2 and the model's \
         max_position_embeddings ({})",
        settings.max_tokens, cfg.max_positions
      )));
    }
    let mut tokenizer =
      tokenizers::Tokenizer::from_bytes(read(dir, TOKENIZER_FILE)?)
        .map_err(|e| Error::invalid(format!("tokenizer.json: {e}")))?;
    tokenizer.with_padding(None);
    tokenizer
      .with_truncation(Some(tokenizers::TruncationParams {
        max_length: settings.max_tokens,
        ..Default::default()
      }))
      .map_err(|e| Error::invalid(format!("tokenizer.json: {e}")))?;
    let bytes = read(dir, WEIGHTS_FILE)?;
    let weights_sha256 = sha256_hex(&bytes);
    let st = safetensors::SafeTensors::parse(bytes)?;
    let bert = bert::Bert::load(cfg, &st)?;
    drop(st);
    let threads = if threads == 0 {
      default_threads()
    } else {
      threads
    };
    let pool = rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .thread_name(|i| format!("muninn-embed-{i}"))
      .build()
      .map_err(|e| Error::Io(std::io::Error::other(e)))?;
    Ok(Embedder {
      bert,
      tokenizer,
      settings: settings.clone(),
      pool,
      threads,
      weights_sha256,
      dir: dir.to_path_buf(),
    })
  }

  /// Loads the known model `name` from its directory under `models`
  /// (see [`crate::models_dir`]), with its own settings, and checks every file
  /// against the published hashes. `NotFound` names the command that
  /// downloads it.
  pub fn open_known(
    models: &Path,
    name: &str,
    threads: usize,
  ) -> Result<Embedder> {
    let m = known_model(name).ok_or_else(|| {
      Error::NotFound(format!(
        "no known model is called {name:?} (known: {})",
        known_models()
          .iter()
          .map(|m| m.name)
          .collect::<Vec<_>>()
          .join(", ")
      ))
    })?;
    let dir = models.join(m.name);
    if !dir.join(WEIGHTS_FILE).exists() {
      return Err(Error::NotFound(format!(
        "model {name} is not in {}; download it with `muninn model fetch \
         {name}`",
        models.display()
      )));
    }
    for f in m.files.iter().filter(|f| f.name != WEIGHTS_FILE) {
      let got = sha256_file(&dir.join(f.name))?;
      if got != f.sha256 {
        return Err(Error::invalid(format!(
          "{} has SHA-256 {got}, but {name}'s is {}; fetch the model again",
          dir.join(f.name).display(),
          f.sha256
        )));
      }
    }
    let e = Embedder::open(&dir, &m.settings(), threads)?;
    if e.weights_sha256 != m.weights().sha256 {
      return Err(Error::invalid(format!(
        "{} has SHA-256 {}, but {name}'s is {}; fetch the model again",
        dir.join(WEIGHTS_FILE).display(),
        e.weights_sha256,
        m.weights().sha256
      )));
    }
    Ok(e)
  }

  /// Dimensions of the vectors.
  pub fn dim(&self) -> usize {
    self.bert.cfg.hidden
  }

  /// The settings it runs with.
  pub fn settings(&self) -> &ModelSettings {
    &self.settings
  }

  /// SHA-256 of the weights file it loaded, lowercase hex.
  pub fn weights_sha256(&self) -> &str {
    &self.weights_sha256
  }

  /// The model directory it was loaded from.
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// Threads of its pool.
  pub fn threads(&self) -> usize {
    self.threads
  }

  /// The token ids the model sees for `text`, special tokens included,
  /// cut to [`ModelSettings::max_tokens`].
  pub fn token_ids(&self, text: &str) -> Result<Vec<u32>> {
    let enc = self
      .tokenizer
      .encode(text, true)
      .map_err(|e| Error::invalid(format!("tokenizing: {e}")))?;
    let ids = enc.get_ids().to_vec();
    if ids.is_empty() {
      return Err(Error::invalid(
        "the tokenizer made no tokens (it adds no [CLS] and [SEP]?)",
      ));
    }
    if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.bert.cfg.vocab)
    {
      return Err(Error::invalid(format!(
        "the tokenizer made token id {bad}, beyond the model's vocabulary \
         of {}; tokenizer.json does not belong to this model",
        self.bert.cfg.vocab
      )));
    }
    Ok(ids)
  }

  /// The vectors of `texts`, exactly as given (no prefix), in order.
  pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
    self.pool.install(|| {
      let ids = texts
        .par_iter()
        .map(|t| self.token_ids(t))
        .collect::<Result<Vec<_>>>()?;
      let groups = groups(&ids);
      let done: Vec<Vec<Vec<f32>>> = groups
        .par_iter()
        .map(|g| {
          let seqs: Vec<&[u32]> =
            g.iter().map(|&i| ids[i].as_slice()).collect();
          self.bert.forward(&seqs, self.pool_kind())
        })
        .collect();
      let mut out = vec![Vec::new(); ids.len()];
      for (g, vs) in groups.iter().zip(done) {
        for (&i, mut v) in g.iter().zip(vs) {
          if self.settings.normalize {
            normalize(&mut v);
          }
          out[i] = v;
        }
      }
      Ok(out)
    })
  }

  /// The vectors of documents: each text with
  /// [`ModelSettings::document_prefix`] in front.
  pub fn embed_documents(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
    self.embed_prefixed(&self.settings.document_prefix, texts)
  }

  /// The vector of a search query, with [`ModelSettings::query_prefix`]
  /// in front.
  pub fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
    let mut v = self.embed_prefixed(&self.settings.query_prefix, &[text])?;
    Ok(v.pop().unwrap_or_default())
  }

  fn embed_prefixed(
    &self,
    prefix: &str,
    texts: &[&str],
  ) -> Result<Vec<Vec<f32>>> {
    if prefix.is_empty() {
      return self.embed(texts);
    }
    let owned: Vec<String> =
      texts.iter().map(|t| format!("{prefix}{t}")).collect();
    let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
    self.embed(&refs)
  }

  fn pool_kind(&self) -> bert::Pool {
    match self.settings.pooling {
      Pooling::Cls => bert::Pool::Cls,
      Pooling::Mean => bert::Pool::Mean,
    }
  }
}

/// Tokens a group of texts may hold: the texts of a group share the
/// matrix products of the linear layers.
const GROUP_TOKENS: usize = 2048;

/// Splits texts (by their token ids) into groups: longest first, each
/// group filled up to [`GROUP_TOKENS`]. Depends only on the texts, never
/// on the thread count.
fn groups(ids: &[Vec<u32>]) -> Vec<Vec<usize>> {
  let mut order: Vec<usize> = (0..ids.len()).collect();
  order.sort_by_key(|&i| std::cmp::Reverse(ids[i].len()));
  let mut out: Vec<Vec<usize>> = Vec::new();
  let mut tokens = 0;
  for i in order {
    let n = ids[i].len();
    match out.last_mut() {
      Some(g) if tokens + n <= GROUP_TOKENS => {
        g.push(i);
        tokens += n;
      }
      _ => {
        out.push(vec![i]);
        tokens = n;
      }
    }
  }
  out
}

/// Scales `v` to length 1 (a zero vector stays zero).
fn normalize(v: &mut [f32]) {
  let n = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>();
  if n > 0.0 {
    let inv = (1.0 / n.sqrt()) as f32;
    v.iter_mut().for_each(|x| *x *= inv);
  }
}
