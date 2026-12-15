//! Python bindings for muninn, published on PyPI as `muninn-vectordb` and
//! imported as `muninn_db`.
//!
//! This crate builds the extension module `muninn_db._muninn`; the
//! Python package around it (schema classes, exceptions, type stubs)
//! is in `python/`. Build it with maturin from `python/`:
//!
//! ```text
//! cd python && maturin build --release
//! ```
//!
//! Inputs are converted to engine values while the interpreter is
//! attached; every engine call then runs detached (without the GIL), so
//! other Python threads keep running and searches from several threads
//! run in parallel.

mod collection;
mod convert;
mod database;
mod embed;
mod errors;

use pyo3::prelude::*;

/// The extension module `muninn_db._muninn`.
#[pymodule(name = "_muninn")]
fn muninn_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
  m.add_class::<database::Database>()?;
  m.add_class::<collection::Collection>()?;
  m.add_class::<collection::Hit>()?;
  m.add_class::<collection::Scan>()?;
  m.add_function(wrap_pyfunction!(collection::fuse, m)?)?;
  m.add_function(wrap_pyfunction!(collection::hybrid_candidates, m)?)?;
  m.add_class::<embed::Embedder>()?;
  m.add_function(wrap_pyfunction!(embed::known_models_list, m)?)?;
  m.add_function(wrap_pyfunction!(embed::default_models_dir, m)?)?;
  m.add_function(wrap_pyfunction!(embed::set_onnxruntime_path, m)?)?;
  m.add_function(wrap_pyfunction!(embed::onnxruntime_version, m)?)?;
  m.add("__version__", env!("CARGO_PKG_VERSION"))?;
  Ok(())
}
