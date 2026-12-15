//! `muninn_db.Embedder` and the table of known models: turning text into
//! vectors without a collection.

use std::path::PathBuf;
use std::sync::Arc;

use muninn::embed::{ModelSettings, Pooling, known_model, known_models};
use numpy::{PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use crate::errors::{Failure, invalid, to_py, type_error};

/// A loaded embedding model.
#[pyclass(module = "muninn_db", name = "Embedder", frozen)]
pub struct Embedder {
  inner: Arc<muninn::embed::Embedder>,
  model: String,
}

/// Texts from a str or a sequence of str.
fn texts(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
  if let Ok(s) = obj.cast::<PyString>() {
    return Ok(vec![s.to_string()]);
  }
  let mut out = Vec::new();
  for t in obj
    .try_iter()
    .map_err(|_| type_error("texts must be a str or a list of str"))?
  {
    out.push(
      t?.extract::<String>()
        .map_err(|_| type_error("texts must be a str or a list of str"))?,
    );
  }
  Ok(out)
}

/// Vectors as a `(n, dim)` float32 array.
fn matrix<'py>(
  py: Python<'py>,
  vs: Vec<Vec<f32>>,
  dim: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
  let n = vs.len();
  let flat: Vec<f32> = vs.into_iter().flatten().collect();
  numpy::PyArray1::from_vec(py, flat).reshape([n, dim])
}

impl Embedder {
  fn run(
    &self,
    py: Python<'_>,
    f: impl FnOnce(&muninn::embed::Embedder) -> muninn::Result<Vec<Vec<f32>>> + Send,
  ) -> PyResult<Vec<Vec<f32>>> {
    let e = self.inner.clone();
    py.detach(move || f(&e))
      .map_err(|e| to_py(py, Failure::Engine(e)))
  }
}

#[pymethods]
impl Embedder {
  /// Loads `model`: a known model's name (see `known_models()`), checked
  /// against its published hashes, or a directory name under the models
  /// directory together with `pooling` ("cls" or "mean") and optional
  /// `normalize`, `max_tokens`, `query_prefix` and `document_prefix`.
  /// `models_dir` defaults to `models_dir()`; `threads` 0 is half the
  /// processors, at most 8.
  #[new]
  #[pyo3(signature = (
    model, *, models_dir=None, threads=0, pooling=None, normalize=None,
    max_tokens=None, query_prefix=None, document_prefix=None
  ))]
  #[allow(clippy::too_many_arguments)]
  fn new(
    py: Python<'_>,
    model: String,
    models_dir: Option<PathBuf>,
    threads: usize,
    pooling: Option<String>,
    normalize: Option<bool>,
    max_tokens: Option<usize>,
    query_prefix: Option<String>,
    document_prefix: Option<String>,
  ) -> PyResult<Self> {
    let dir = match models_dir.or_else(muninn::embed::models_dir) {
      Some(d) => d,
      None => {
        return Err(invalid(
          py,
          "no models directory: pass models_dir or set MUNINN_MODELS",
        ));
      }
    };
    let custom = pooling.is_some()
      || normalize.is_some()
      || max_tokens.is_some()
      || query_prefix.is_some()
      || document_prefix.is_some();
    let known = known_model(&model);
    let e = if known.is_some() && !custom {
      py.detach(|| muninn::embed::Embedder::open_known(&dir, &model, threads))
    } else {
      let mut s = match (known, pooling.as_deref()) {
        (Some(m), _) => m.settings(),
        (None, None) => {
          return Err(invalid(
            py,
            format!(
              "{model:?} is not a known model; for a model of your own in \
               {}, give its pooling (\"cls\" or \"mean\")",
              dir.join(&model).display()
            ),
          ));
        }
        (None, Some(_)) => ModelSettings::new(Pooling::Mean),
      };
      if let Some(p) = pooling {
        s.pooling = Pooling::parse(&p).ok_or_else(|| {
          invalid(
            py,
            format!("pooling must be \"cls\" or \"mean\", got {p:?}"),
          )
        })?;
      }
      if let Some(n) = normalize {
        s.normalize = n;
      }
      if let Some(n) = max_tokens {
        s.max_tokens = n;
      }
      if let Some(p) = query_prefix {
        s.query_prefix = p;
      }
      if let Some(p) = document_prefix {
        s.document_prefix = p;
      }
      let path = dir.join(&model);
      py.detach(|| muninn::embed::Embedder::open(&path, &s, threads))
    }
    .map_err(|e| to_py(py, Failure::Engine(e)))?;
    Ok(Embedder {
      inner: Arc::new(e),
      model,
    })
  }

  /// The model's name.
  #[getter]
  fn model(&self) -> &str {
    &self.model
  }

  /// Dimensions of the vectors.
  #[getter]
  fn dim(&self) -> usize {
    self.inner.dim()
  }

  /// SHA-256 of the three files it loaded, as a dict with the keys
  /// `model`, `tokenizer` and `config`.
  #[getter]
  fn sha256<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let h = self.inner.hashes();
    d.set_item("model", &h.model)?;
    d.set_item("tokenizer", &h.tokenizer)?;
    d.set_item("config", &h.config)?;
    Ok(d)
  }

  /// The prefix put in front of queries by `embed_query`.
  #[getter]
  fn query_prefix(&self) -> &str {
    &self.inner.settings().query_prefix
  }

  /// The prefix put in front of documents by `embed_documents`.
  #[getter]
  fn document_prefix(&self) -> &str {
    &self.inner.settings().document_prefix
  }

  /// Vectors of `texts` (a str or a list of str) exactly as given, as a
  /// `(len(texts), dim)` float32 array.
  fn embed<'py>(
    &self,
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let t = self::texts(texts)?;
    let vs = self.run(py, move |e| {
      let refs: Vec<&str> = t.iter().map(String::as_str).collect();
      e.embed(&refs)
    })?;
    matrix(py, vs, self.inner.dim())
  }

  /// Vectors of documents: each text with the model's document prefix.
  fn embed_documents<'py>(
    &self,
    py: Python<'py>,
    texts: &Bound<'py, PyAny>,
  ) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let t = self::texts(texts)?;
    let vs = self.run(py, move |e| {
      let refs: Vec<&str> = t.iter().map(String::as_str).collect();
      e.embed_documents(&refs)
    })?;
    matrix(py, vs, self.inner.dim())
  }

  /// The vector of a search query (with the model's query prefix), as a
  /// float32 array of `dim`.
  fn embed_query<'py>(
    &self,
    py: Python<'py>,
    text: String,
  ) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
    let mut vs = self.run(py, move |e| Ok(vec![e.embed_query(&text)?]))?;
    Ok(numpy::PyArray1::from_vec(py, vs.pop().unwrap_or_default()))
  }

  fn __repr__(&self) -> String {
    format!("Embedder({:?}, dim={})", self.model, self.inner.dim())
  }
}

/// The models muninn knows by name, with their settings and files.
#[pyfunction]
pub fn known_models_list(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
  let out = PyList::empty(py);
  for m in known_models() {
    let d = PyDict::new(py);
    d.set_item("name", m.name)?;
    d.set_item("description", m.description)?;
    d.set_item("dim", m.dim)?;
    d.set_item("pooling", m.pooling.name())?;
    d.set_item("normalize", m.normalize)?;
    d.set_item("max_tokens", m.max_tokens)?;
    d.set_item("query_prefix", m.query_prefix)?;
    d.set_item("document_prefix", m.document_prefix)?;
    d.set_item("license", m.license)?;
    d.set_item("repo", m.repo)?;
    d.set_item("revision", m.revision)?;
    let files = PyList::empty(py);
    for f in m.files {
      let fd = PyDict::new(py);
      fd.set_item("name", f.name)?;
      fd.set_item("sha256", f.sha256)?;
      fd.set_item("size", f.size)?;
      fd.set_item("url", m.url(f))?;
      files.append(fd)?;
    }
    d.set_item("files", files)?;
    out.append(d)?;
  }
  Ok(out)
}

/// The default models directory (`MUNINN_MODELS`, else the user's data
/// directory), or None.
#[pyfunction]
pub fn default_models_dir() -> Option<PathBuf> {
  muninn::embed::models_dir()
}

/// Tells muninn where the ONNX Runtime library is (the package calls it
/// with the library it ships); see `muninn_embed::set_onnxruntime_path`.
#[pyfunction]
#[pyo3(name = "_set_onnxruntime_path")]
pub fn set_onnxruntime_path(path: PathBuf) {
  muninn::embed::set_onnxruntime_path(path);
}

/// The ONNX Runtime library's version and build, loading it if needed.
#[pyfunction]
pub fn onnxruntime_version(py: Python<'_>) -> PyResult<String> {
  muninn::embed::onnxruntime_version()
    .map_err(|e| to_py(py, Failure::Engine(e)))
}
