//! Running a model on ONNX Runtime: [`Embedder`].

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use muninn_core::{Error, Result};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

use crate::{
  CONFIG_FILE, MODEL_FILE, ModelHashes, ModelSettings, Pooling, TOKENIZER_FILE,
  known_model, known_models,
};

/// The environment variable naming the ONNX Runtime library file (the
/// variable the `ort` crate reads). When set, no other place is tried.
pub const ORT_DYLIB_PATH: &str = "ORT_DYLIB_PATH";

/// Texts per run of the model.
const BATCH: usize = 32;
/// Tokens per run of the model, padding included, at most.
const BATCH_TOKENS: usize = 16_384;

/// A library path given by the program (see [`set_onnxruntime_path`]).
static GIVEN: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Whether ONNX Runtime is loaded (it is loaded once per process).
enum State {
  NotLoaded,
  Loaded,
  /// ort was given a library and failed: it must not be used again in
  /// this process (its loader cannot be retried).
  Broken(String),
}

static STATE: Mutex<State> = Mutex::new(State::NotLoaded);

/// The oldest ONNX Runtime whose C API ort's minimum (API version 17)
/// matches.
const MIN_MINOR: u32 = 17;

/// Tells muninn where the ONNX Runtime library is, for programs that
/// ship it in a place of their own (muninn's Python package does). It
/// is tried after `ORT_DYLIB_PATH` and before the other places; it has
/// no effect once a model was opened (the library is loaded once per
/// process).
pub fn set_onnxruntime_path(path: impl Into<PathBuf>) {
  *GIVEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.into());
}

/// The file names of the library on this platform.
fn library_names() -> &'static [&'static str] {
  if cfg!(windows) {
    &["onnxruntime.dll"]
  } else if cfg!(target_os = "macos") {
    &["libonnxruntime.dylib"]
  } else {
    &["libonnxruntime.so", "libonnxruntime.so.1"]
  }
}

/// Where the library is looked for, in order: `ORT_DYLIB_PATH` alone if
/// set; else the path given to [`set_onnxruntime_path`], the program's
/// directory and `../lib` beside it, then the system's library search.
fn candidates() -> Vec<PathBuf> {
  if let Some(p) = std::env::var_os(ORT_DYLIB_PATH).filter(|p| !p.is_empty()) {
    return vec![PathBuf::from(p)];
  }
  let mut out = Vec::new();
  if let Some(p) = GIVEN.lock().unwrap_or_else(|e| e.into_inner()).clone() {
    out.push(p);
  }
  if let Some(dir) = std::env::current_exe()
    .ok()
    .and_then(|e| e.parent().map(Path::to_path_buf))
  {
    for d in [dir.clone(), dir.join("..").join("lib")] {
      for n in library_names() {
        let p = d.join(n);
        if p.is_file() {
          out.push(p);
        }
      }
    }
  }
  out.extend(library_names().iter().map(PathBuf::from));
  out
}

/// Checks that `path` is an ONNX Runtime library muninn can use: it
/// loads, exports `OrtGetApiBase`, and is version 1.17 or newer. The
/// library stays loaded (ort loads the same file next). Returns its
/// version.
fn probe(path: &Path) -> std::result::Result<String, String> {
  // SAFETY: loading a library runs its initialisers. This is the library
  // ort is about to load from the same path; nothing else is assumed.
  let lib = unsafe { libloading::Library::new(path) }.map_err(|e| {
    std::error::Error::source(&e).map_or(e.to_string(), |s| s.to_string())
  })?;
  // SAFETY: `OrtGetApiBase` is ONNX Runtime's C entry point and has
  // this signature in every version; the symbol is looked up by name.
  let get: libloading::Symbol<
    '_,
    unsafe extern "C" fn() -> *const ort::sys::OrtApiBase,
  > = unsafe { lib.get(b"OrtGetApiBase") }.map_err(|_| {
    "not an ONNX Runtime library (no OrtGetApiBase)".to_string()
  })?;
  // SAFETY: the function takes no arguments and returns a pointer to a
  // static struct of the library, or null.
  let base = unsafe { get() };
  if base.is_null() {
    return Err("OrtGetApiBase returned nothing".into());
  }
  // SAFETY: `base` points to the library's static OrtApiBase, whose
  // GetVersionString returns a static NUL-terminated string.
  let version = unsafe {
    std::ffi::CStr::from_ptr(((*base).GetVersionString)())
      .to_string_lossy()
      .into_owned()
  };
  let minor = version
    .split('.')
    .nth(1)
    .and_then(|m| m.parse::<u32>().ok())
    .unwrap_or(0);
  if !version.starts_with("1.") || minor < MIN_MINOR {
    return Err(format!(
      "version {version}, but muninn needs 1.{MIN_MINOR} or newer"
    ));
  }
  // Kept loaded for the process: unloading ONNX Runtime is not safe
  // while it may be loaded again.
  std::mem::forget(lib);
  Ok(version)
}

/// Loads ONNX Runtime unless it is loaded. A library that is missing or
/// unusable is not remembered: a later call looks again (after it was
/// installed, say).
fn ensure_runtime() -> Result<()> {
  let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
  match &*state {
    State::Loaded => return Ok(()),
    State::Broken(why) => return Err(Error::Unavailable(why.clone())),
    State::NotLoaded => {}
  }
  let mut tried = Vec::new();
  for c in candidates() {
    if let Err(e) = probe(&c) {
      tried.push(format!("{}: {e}", c.display()));
      continue;
    }
    // Only a library that passed the probe is given to ort, once: ort's
    // loader cannot be retried after a failure.
    return match ort::init_from(&c) {
      Ok(env) => {
        env.with_name("muninn").commit();
        *state = State::Loaded;
        Ok(())
      }
      Err(e) => {
        let why = format!(
          "ONNX Runtime at {} could not be set up ({e}); restart the \
           program with another library",
          c.display()
        );
        *state = State::Broken(why.clone());
        Err(Error::Unavailable(why))
      }
    };
  }
  Err(Error::Unavailable(format!(
    "ONNX Runtime (version 1.{MIN_MINOR} or newer) could not be loaded, so \
     embedding models cannot run ({}). muninn's packages (the muninn \
     program, its Docker image, the Python package) ship it beside \
     themselves; elsewhere install Microsoft's release \
     (https://github.com/microsoft/onnxruntime/releases) and set \
     {ORT_DYLIB_PATH} to the library file",
    tried.join("; ")
  )))
}

/// The version and build of the ONNX Runtime library muninn uses,
/// loading it if needed.
pub fn onnxruntime_version() -> Result<String> {
  ensure_runtime()?;
  Ok(ort::info().to_string())
}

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

fn ort_err(what: &str, e: impl std::fmt::Display) -> Error {
  Error::invalid(format!("{what}: {e}"))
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

/// What `config.json` says that the embedder needs.
struct Config {
  hidden: usize,
  max_positions: usize,
  pad_id: u32,
  vocab: usize,
}

fn parse_config(bytes: &[u8]) -> Result<Config> {
  let v: serde_json::Value = serde_json::from_slice(bytes)
    .map_err(|e| Error::invalid(format!("config.json: {e}")))?;
  let num = |k: &str| v.get(k).and_then(serde_json::Value::as_u64);
  let need = |k: &str| {
    num(k).and_then(|x| usize::try_from(x).ok()).ok_or_else(|| {
      Error::invalid(format!("config.json: {k} is missing or not a number"))
    })
  };
  Ok(Config {
    hidden: need("hidden_size")?,
    max_positions: need("max_position_embeddings")?,
    pad_id: num("pad_token_id")
      .and_then(|x| u32::try_from(x).ok())
      .unwrap_or(0),
    vocab: need("vocab_size")?,
  })
}

/// A loaded model, ready to embed text. Calls from several threads are
/// safe; they take turns at the model, each run using all of the
/// embedder's threads.
pub struct Embedder {
  session: Mutex<Session>,
  /// The model has a `token_type_ids` input.
  token_types: bool,
  /// Name of the output holding the token (or pooled) vectors.
  output: String,
  tokenizer: tokenizers::Tokenizer,
  settings: ModelSettings,
  threads: usize,
  dim: usize,
  pad_id: u32,
  vocab: usize,
  hashes: ModelHashes,
  dir: PathBuf,
}

impl std::fmt::Debug for Embedder {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Embedder")
      .field("dir", &self.dir)
      .field("dim", &self.dim)
      .field("settings", &self.settings)
      .field("threads", &self.threads)
      .finish()
  }
}

impl Embedder {
  /// Loads the model in `dir` (`model.onnx`, `tokenizer.json`,
  /// `config.json`), to be run with `settings` on `threads` threads (0:
  /// [`default_threads`]). Computes the SHA-256 of the three files
  /// ([`Embedder::hashes`]).
  ///
  /// Fails with `NotFound` if a file is missing, `Unavailable` if ONNX
  /// Runtime cannot be loaded, and `InvalidArgument` for files muninn
  /// cannot use or settings that do not fit the model.
  pub fn open(
    dir: &Path,
    settings: &ModelSettings,
    threads: usize,
  ) -> Result<Embedder> {
    Embedder::load(dir, settings, threads, None)
  }

  /// Like [`Embedder::open`], but first checks the three files against
  /// `expected` and refuses (`Unavailable`, naming the file and both
  /// hashes) any that differs, before anything is read from them.
  pub fn open_verified(
    dir: &Path,
    settings: &ModelSettings,
    threads: usize,
    expected: &ModelHashes,
  ) -> Result<Embedder> {
    Embedder::load(dir, settings, threads, Some(expected))
  }

  /// Loads the known model `name` from its directory under `models`
  /// (see [`crate::models_dir`]), with its own settings, checking every
  /// file against the published hashes. `NotFound` names the command
  /// that downloads it.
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
    if !dir.join(MODEL_FILE).exists() {
      return Err(Error::NotFound(format!(
        "model {name} is not in {}; download it with `muninn model fetch \
         {name}`",
        models.display()
      )));
    }
    Embedder::open_verified(&dir, &m.settings(), threads, &m.hashes())
  }

  fn load(
    dir: &Path,
    settings: &ModelSettings,
    threads: usize,
    expected: Option<&ModelHashes>,
  ) -> Result<Embedder> {
    let model = read(dir, MODEL_FILE)?;
    let tokenizer = read(dir, TOKENIZER_FILE)?;
    let config = read(dir, CONFIG_FILE)?;
    let hashes = ModelHashes {
      model: sha256_hex(&model),
      tokenizer: sha256_hex(&tokenizer),
      config: sha256_hex(&config),
    };
    if let Some(want) = expected {
      for ((file, got), (_, want)) in hashes.files().iter().zip(want.files()) {
        if got != &want {
          return Err(Error::Unavailable(format!(
            "{} has SHA-256 {got}, but {want} was expected: these are not \
             the model's files; refusing to use them",
            dir.join(file).display()
          )));
        }
      }
    }
    let cfg = parse_config(&config)?;
    if settings.max_tokens < 2 || settings.max_tokens > cfg.max_positions {
      return Err(Error::invalid(format!(
        "max_tokens {} must be between 2 and the model's \
         max_position_embeddings ({})",
        settings.max_tokens, cfg.max_positions
      )));
    }
    let mut tok = tokenizers::Tokenizer::from_bytes(&tokenizer)
      .map_err(|e| ort_err("tokenizer.json", e))?;
    tok.with_padding(None);
    tok
      .with_truncation(Some(tokenizers::TruncationParams {
        max_length: settings.max_tokens,
        ..Default::default()
      }))
      .map_err(|e| ort_err("tokenizer.json", e))?;
    ensure_runtime()?;
    let threads = if threads == 0 {
      default_threads()
    } else {
      threads
    };
    let builder = || -> std::result::Result<_, ort::Error> {
      Ok(
        Session::builder()?
          .with_optimization_level(GraphOptimizationLevel::All)?
          .with_intra_threads(threads)?
          .with_inter_threads(1)?,
      )
    };
    let session = builder()
      .map_err(|e| ort_err("ONNX Runtime session", e))?
      .commit_from_memory(&model)
      .map_err(|e| ort_err("model.onnx", e))?;
    let names: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
    for need in ["input_ids", "attention_mask"] {
      if !names.contains(&need) {
        return Err(Error::invalid(format!(
          "model.onnx has no input {need:?} (inputs: {names:?}); muninn runs \
           BERT-family encoders exported with input_ids and attention_mask"
        )));
      }
    }
    if let Some(n) = names.iter().find(|n| {
      !matches!(**n, "input_ids" | "attention_mask" | "token_type_ids")
    }) {
      return Err(Error::invalid(format!(
        "model.onnx has an input {n:?} muninn does not know how to fill"
      )));
    }
    let token_types = names.contains(&"token_type_ids");
    let output = session
      .outputs()
      .iter()
      .map(|o| o.name())
      .find(|n| *n == "last_hidden_state")
      .or_else(|| session.outputs().first().map(|o| o.name()))
      .ok_or_else(|| Error::invalid("model.onnx has no output"))?
      .to_string();
    Ok(Embedder {
      session: Mutex::new(session),
      token_types,
      output,
      tokenizer: tok,
      settings: settings.clone(),
      threads,
      dim: cfg.hidden,
      pad_id: cfg.pad_id,
      vocab: cfg.vocab,
      hashes,
      dir: dir.to_path_buf(),
    })
  }

  /// Dimensions of the vectors (the model's `hidden_size`).
  pub fn dim(&self) -> usize {
    self.dim
  }

  /// The settings it runs with.
  pub fn settings(&self) -> &ModelSettings {
    &self.settings
  }

  /// The SHA-256 of the three files it loaded.
  pub fn hashes(&self) -> &ModelHashes {
    &self.hashes
  }

  /// The model directory it was loaded from.
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// Threads ONNX Runtime uses for one run of the model.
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
    if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.vocab) {
      return Err(Error::invalid(format!(
        "the tokenizer made token id {bad}, beyond the model's vocabulary \
         of {}; tokenizer.json does not belong to this model",
        self.vocab
      )));
    }
    Ok(ids)
  }

  /// The vectors of `texts`, exactly as given (no prefix), in order.
  pub fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
    let ids = texts
      .iter()
      .map(|t| self.token_ids(t))
      .collect::<Result<Vec<_>>>()?;
    let mut out = vec![Vec::new(); ids.len()];
    for batch in batches(&ids) {
      let seqs: Vec<&[u32]> =
        batch.iter().map(|&i| ids[i].as_slice()).collect();
      for (&i, v) in batch.iter().zip(self.run(&seqs)?) {
        out[i] = v;
      }
    }
    Ok(out)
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

  /// One run of the model over `seqs`, padded to the longest; the
  /// pooled (and normalised) vector of each.
  fn run(&self, seqs: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
    let b = seqs.len();
    let len = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut ids = vec![i64::from(self.pad_id); b * len];
    let mut mask = vec![0i64; b * len];
    for (r, s) in seqs.iter().enumerate() {
      for (c, &t) in s.iter().enumerate() {
        ids[r * len + c] = i64::from(t);
        mask[r * len + c] = 1;
      }
    }
    let shape = [b, len];
    let tensor = |v: Vec<i64>| {
      Tensor::from_array((shape, v)).map_err(|e| ort_err("input tensor", e))
    };
    let mut inputs = vec![
      ("input_ids", tensor(ids)?),
      ("attention_mask", tensor(mask.clone())?),
    ];
    if self.token_types {
      inputs.push(("token_type_ids", tensor(vec![0i64; b * len])?));
    }
    let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
    let outputs = session
      .run(inputs)
      .map_err(|e| ort_err("running model.onnx", e))?;
    let (dims, data) = outputs[self.output.as_str()]
      .try_extract_tensor::<f32>()
      .map_err(|e| ort_err("model.onnx output", e))?;
    let h = self.dim;
    let pooled_rows = match **dims {
      [db, dl, dh]
        if db as usize == b && dl as usize == len && dh as usize == h =>
      {
        false
      }
      [db, dh] if db as usize == b && dh as usize == h => true,
      _ => {
        return Err(Error::invalid(format!(
          "model.onnx output {:?} has shape {:?}, expected [{b}, {len}, {h}]",
          self.output, &**dims
        )));
      }
    };
    let mut out = Vec::with_capacity(b);
    for (r, s) in seqs.iter().enumerate() {
      let mut v = if pooled_rows {
        data[r * h..(r + 1) * h].to_vec()
      } else {
        let rows = &data[r * len * h..(r + 1) * len * h];
        match self.settings.pooling {
          Pooling::Mean => {
            let mut v = vec![0f32; h];
            for row in rows.chunks_exact(h).take(s.len()) {
              for (o, x) in v.iter_mut().zip(row) {
                *o += x;
              }
            }
            let n = s.len() as f32;
            v.iter_mut().for_each(|x| *x /= n);
            v
          }
          // The first token's ([CLS]).
          _ => rows[..h].to_vec(),
        }
      };
      if self.settings.normalize {
        normalize(&mut v);
      }
      out.push(v);
    }
    Ok(out)
  }
}

/// Splits texts (by their token ids) into runs of the model: longest
/// first, at most [`BATCH`] texts and [`BATCH_TOKENS`] padded tokens
/// each. Depends only on the texts.
fn batches(ids: &[Vec<u32>]) -> Vec<Vec<usize>> {
  let mut order: Vec<usize> = (0..ids.len()).collect();
  order.sort_by_key(|&i| std::cmp::Reverse(ids[i].len()));
  let mut out: Vec<Vec<usize>> = Vec::new();
  for i in order {
    match out.last_mut() {
      // Sorted longest first: the batch's first text sets its length.
      Some(g)
        if g.len() < BATCH
          && ids[g[0]].len() * (g.len() + 1) <= BATCH_TOKENS =>
      {
        g.push(i)
      }
      _ => out.push(vec![i]),
    }
  }
  out
}

/// Sum of `a` in numpy's order (pairwise summation, eight partial sums
/// in blocks of up to 128), so that [`normalize`] gives the same `f32`
/// results as numpy, and muninn the vectors fastembed makes.
fn pairwise_sum(a: &[f32]) -> f32 {
  let n = a.len();
  if n < 8 {
    let mut res = 0f32;
    for x in a {
      res += x;
    }
    res
  } else if n <= 128 {
    let mut r = [0f32; 8];
    r.copy_from_slice(&a[..8]);
    let mut i = 8;
    while i < n - n % 8 {
      for j in 0..8 {
        r[j] += a[i + j];
      }
      i += 8;
    }
    let mut res =
      ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while i < n {
      res += a[i];
      i += 1;
    }
    res
  } else {
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
  }
}

/// Scales `v` to length 1 as numpy's `v / max(linalg.norm(v), 1e-12)`
/// does in `float32`.
fn normalize(v: &mut [f32]) {
  let sq: Vec<f32> = v.iter().map(|x| x * x).collect();
  let norm = pairwise_sum(&sq).sqrt().max(1e-12);
  v.iter_mut().for_each(|x| *x /= norm);
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn pairwise_sum_matches_numpys_order() {
    // Exact sums of small integers in every branch.
    for n in [0usize, 1, 7, 8, 9, 15, 16, 128, 129, 384, 768, 1000] {
      let a: Vec<f32> = (0..n).map(|i| (i % 13) as f32).collect();
      let want: f32 = (0..n).map(|i| (i % 13) as f32).sum();
      assert_eq!(pairwise_sum(&a), want, "n={n}");
    }
    // The order shows in rounding: 1 + 2^-24 * 8 is not 1 in a running
    // sum, but is in a block's partial sums.
    let mut a = vec![2f32.powi(-24); 16];
    a[0] = 1.0;
    let running: f32 = a.iter().sum();
    assert_eq!(running, 1.0);
    // r[0] = 1 + 2^-24 (rounds to 1), r[1..8] = 2^-23 each; their sum
    // lifts the total above 1.
    assert!(pairwise_sum(&a) > 1.0);
  }

  #[test]
  fn batches_are_longest_first_and_bounded() {
    let ids: Vec<Vec<u32>> = (0..100).map(|i| vec![0; 1 + i % 40]).collect();
    let b = batches(&ids);
    let mut all: Vec<usize> = b.iter().flatten().copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..100).collect::<Vec<_>>());
    for g in &b {
      assert!(g.len() <= BATCH);
      assert!(ids[g[0]].len() * g.len() <= BATCH_TOKENS);
      assert!(g.windows(2).all(|w| ids[w[0]].len() >= ids[w[1]].len()));
    }
    let long: Vec<Vec<u32>> = (0..40).map(|_| vec![0; 512]).collect();
    assert!(batches(&long).iter().all(|g| g.len() * 512 <= BATCH_TOKENS));
  }
}
