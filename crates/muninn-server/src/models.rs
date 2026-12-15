//! `muninn model list`, `muninn model fetch` and `muninn embed`.
//!
//! Models are downloaded only when asked (`model fetch`), from the
//! Hugging Face revision pinned in muninn's table of known models
//! (`muninn_embed::known_models`), over HTTPS with the system's CA
//! certificates. Each file is streamed to disk under a temporary name
//! while its SHA-256 is computed, checked against the published size and
//! hash, and only then renamed into place, so a model directory never
//! holds a file that does not match.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Duration;

use muninn::embed::{
  Embedder, KnownModel, ModelFile, ModelSettings, Pooling, known_model,
  known_models, sha256_file,
};
use serde_json::{Value, json};

use crate::cli::{EmbedArgs, ModelFetchArgs, ModelListArgs};
use crate::client::{HttpClient, TlsClientConfig};

type CliResult = std::result::Result<(), Box<dyn std::error::Error>>;

/// How many redirects a download follows (Hugging Face sends one to its
/// content delivery network).
const MAX_REDIRECTS: usize = 10;

fn mib(bytes: u64) -> String {
  format!("{:.0} MiB", bytes as f64 / f64::from(1u32 << 20))
}

/// Whether every file of `m` is in `dir` with the right size (hashes are
/// checked by `fetch` and when a collection loads the model).
fn present(m: &KnownModel, dir: &Path) -> bool {
  m.files.iter().all(|f| {
    std::fs::metadata(dir.join(f.name)).is_ok_and(|md| md.len() == f.size)
  })
}

fn unknown(name: &str) -> String {
  format!(
    "no known model is called {name:?}; `muninn model list` shows them ({})",
    known_models()
      .iter()
      .map(|m| m.name)
      .collect::<Vec<_>>()
      .join(", ")
  )
}

/// `muninn model list`.
pub(crate) fn list(a: &ModelListArgs) -> CliResult {
  let dir = a.models.resolve()?;
  let mut out = std::io::stdout().lock();
  if a.json {
    let models: Vec<Value> = known_models()
      .iter()
      .map(|m| {
        json!({
          "name": m.name,
          "description": m.description,
          "dim": m.dim,
          "pooling": m.pooling.name(),
          "max_tokens": m.max_tokens,
          "query_prefix": m.query_prefix,
          "document_prefix": m.document_prefix,
          "size_bytes": m.size(),
          "license": m.license,
          "source": format!("https://huggingface.co/{}", m.repo),
          "revision": m.revision,
          "sha256": {
            "model": m.hashes().model,
            "tokenizer": m.hashes().tokenizer,
            "config": m.hashes().config,
          },
          "present": present(m, &dir.join(m.name)),
        })
      })
      .collect();
    let v = json!({"models_dir": dir, "models": models});
    serde_json::to_writer_pretty(&mut out, &v)?;
    writeln!(out)?;
    return Ok(());
  }
  writeln!(out, "models directory: {}", dir.display())?;
  writeln!(
    out,
    "{:<20} {:>4} {:>8}  {:<10} description",
    "name", "dim", "size", "status"
  )?;
  for m in known_models() {
    let status = if present(m, &dir.join(m.name)) {
      "fetched"
    } else {
      "-"
    };
    writeln!(
      out,
      "{:<20} {:>4} {:>8}  {:<10} {}",
      m.name,
      m.dim,
      mib(m.size()),
      status,
      m.description
    )?;
  }
  Ok(())
}

/// `GET url`, following redirects, streaming the final 200 answer's
/// body into `sink`.
fn download(
  client: &HttpClient,
  url: &str,
  sink: &mut dyn Write,
) -> std::result::Result<(), String> {
  let mut url = url.to_string();
  for _ in 0..=MAX_REDIRECTS {
    let r = client
      .request_to("GET", &url, &[("Accept", "*/*")], None, Some(&mut *sink))
      .map_err(|e| e.to_string())?;
    match r.status {
      200 => return Ok(()),
      301 | 302 | 303 | 307 | 308 => {
        let loc = r
          .header("location")
          .ok_or_else(|| format!("{url}: redirect without a Location"))?;
        url = if loc.starts_with("https://") {
          loc.to_string()
        } else if let Some(path) = loc.strip_prefix('/') {
          // Relative to the server: keep scheme and host.
          let host_end = url[8..].find('/').map_or(url.len(), |i| i + 8);
          format!("{}/{path}", &url[..host_end])
        } else {
          return Err(format!(
            "{url}: redirect to {loc:?}, which is not https"
          ));
        };
      }
      s => return Err(format!("{url}: the server answered {s}")),
    }
  }
  Err(format!("{url}: more than {MAX_REDIRECTS} redirects"))
}

/// Downloads `f` of `m` into `dir` unless it is there already.
fn fetch_file(
  client: &HttpClient,
  m: &KnownModel,
  f: &ModelFile,
  dir: &Path,
  quiet: bool,
) -> CliResult {
  let path = dir.join(f.name);
  if std::fs::metadata(&path).is_ok_and(|md| md.len() == f.size)
    && sha256_file(&path)? == f.sha256
  {
    if !quiet {
      eprintln!("{}: {} is there and matches", m.name, f.name);
    }
    return Ok(());
  }
  if !quiet {
    eprintln!("{}: downloading {} ({})", m.name, f.name, mib(f.size));
  }
  let url = m.url(f);
  let tmp = dir.join(format!(".{}.part", f.name));
  let result = (|| -> CliResult {
    let mut out = Hashing::new(std::fs::File::create(&tmp)?);
    download(client, &url, &mut out)?;
    let (file, size, got) = out.finish()?;
    file.sync_all()?;
    drop(file);
    if size != f.size {
      return Err(
        format!(
          "{url}: got {size} bytes, expected {}; nothing was kept",
          f.size
        )
        .into(),
      );
    }
    if got != f.sha256 {
      return Err(
        format!(
          "{url}: SHA-256 is {got}, expected {}; nothing was kept",
          f.sha256
        )
        .into(),
      );
    }
    std::fs::rename(&tmp, &path)?;
    Ok(())
  })();
  if result.is_err() {
    let _ = std::fs::remove_file(&tmp);
  }
  result
}

/// A writer that computes the SHA-256 and size of what it writes.
struct Hashing<W: Write> {
  inner: W,
  hasher: ring::digest::Context,
  size: u64,
}

impl<W: Write> Hashing<W> {
  fn new(inner: W) -> Self {
    Hashing {
      inner,
      hasher: ring::digest::Context::new(&ring::digest::SHA256),
      size: 0,
    }
  }

  /// The writer, the bytes written and their SHA-256 (lowercase hex).
  fn finish(mut self) -> std::io::Result<(W, u64, String)> {
    self.inner.flush()?;
    let hex = self
      .hasher
      .finish()
      .as_ref()
      .iter()
      .map(|b| format!("{b:02x}"))
      .collect();
    Ok((self.inner, self.size, hex))
  }
}

impl<W: Write> Write for Hashing<W> {
  fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
    let n = self.inner.write(buf)?;
    self.hasher.update(&buf[..n]);
    self.size += n as u64;
    Ok(n)
  }

  fn flush(&mut self) -> std::io::Result<()> {
    self.inner.flush()
  }
}

/// `muninn model fetch`.
pub(crate) fn fetch(a: &ModelFetchArgs) -> CliResult {
  let m = known_model(&a.name).ok_or_else(|| unknown(&a.name))?;
  let dir = a.models.resolve()?.join(m.name);
  std::fs::create_dir_all(&dir)?;
  let largest = m.files.iter().map(|f| f.size).max().unwrap_or(0);
  let client = HttpClient::new(TlsClientConfig::default())
    .connect_timeout(Duration::from_secs(30))
    .timeout(Some(Duration::from_secs(3600)))
    .max_response_bytes(
      usize::try_from(largest).unwrap_or(usize::MAX) + (1 << 20),
    );
  for f in m.files {
    fetch_file(&client, m, f, &dir, a.quiet)?;
  }
  if !a.quiet {
    eprintln!(
      "{}: ready in {} ({}, model SHA-256 {})",
      m.name,
      dir.display(),
      mib(m.size()),
      m.hashes().model
    );
  }
  Ok(())
}

/// `muninn embed`.
pub(crate) fn embed(a: &EmbedArgs) -> CliResult {
  let models = a.models.resolve()?;
  let e = match (known_model(&a.model), &a.pooling) {
    (Some(_), None) => {
      Embedder::open_known(&models, &a.model, a.models.embed_threads)?
    }
    (_, Some(p)) => {
      let pooling = Pooling::parse(p)
        .ok_or_else(|| format!("--pooling must be cls or mean, got {p:?}"))?;
      let settings = match known_model(&a.model) {
        Some(m) => {
          let mut s = m.settings();
          s.pooling = pooling;
          s
        }
        None => ModelSettings::new(pooling),
      };
      let settings = match a.max_tokens {
        Some(n) => settings.max_tokens(n),
        None => settings,
      };
      Embedder::open(&models.join(&a.model), &settings, a.models.embed_threads)?
    }
    (None, None) => {
      return Err(
        format!(
          "{}; for a model of your own in {}, give its --pooling",
          unknown(&a.model),
          models.join(&a.model).display()
        )
        .into(),
      );
    }
  };
  let texts: Vec<String> = if a.texts.is_empty() {
    std::io::stdin()
      .lock()
      .lines()
      .collect::<std::io::Result<Vec<_>>>()?
  } else {
    a.texts.clone()
  };
  let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
  let vectors = if a.query {
    refs
      .iter()
      .map(|t| e.embed_query(t))
      .collect::<muninn::Result<Vec<_>>>()?
  } else {
    e.embed_documents(&refs)?
  };
  let vectors: Vec<Vec<f64>> = vectors
    .iter()
    .map(|v| v.iter().map(|x| crate::model::short_f64(*x)).collect())
    .collect();
  let out = json!({
    "model": a.model,
    "dim": e.dim(),
    "sha256": {
      "model": e.hashes().model,
      "tokenizer": e.hashes().tokenizer,
      "config": e.hashes().config,
    },
    "vectors": vectors,
  });
  let mut stdout = std::io::stdout().lock();
  serde_json::to_writer(&mut stdout, &out)?;
  writeln!(stdout)?;
  Ok(())
}
