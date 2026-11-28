//! `muninn_db.Database`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Duration;

use muninn::{Durability, Options};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PyTuple, PyType};

use crate::collection::{CollState, Collection, stats_dict};
use crate::convert::{from_json, to_json};
use crate::errors::{Failure, invalid, to_py, type_error};

/// What a `Database` and its collections share: the open engine
/// database, and the collection handles to release on `close()`.
pub struct DbState {
  db: RwLock<Option<muninn::Database>>,
  colls: Mutex<Vec<Weak<CollState>>>,
  path: PathBuf,
}

impl DbState {
  /// Runs `f` on the open database, without the interpreter attached.
  fn with<R: Send>(
    &self,
    py: Python<'_>,
    f: impl FnOnce(&muninn::Database) -> Result<R, Failure> + Send,
  ) -> PyResult<R> {
    py.detach(|| {
      let g = self.db.read().unwrap_or_else(|e| e.into_inner());
      match g.as_ref() {
        Some(db) => f(db),
        None => Err(Failure::Closed),
      }
    })
    .map_err(|e| to_py(py, e))
  }

  /// Takes a collection handle with `f` and wraps it so `close()` can
  /// release it. Registering while the database lock is held means a
  /// concurrent `close()` either sees the handle or runs before `f`.
  fn collection(
    &self,
    py: Python<'_>,
    f: impl FnOnce(&muninn::Database) -> muninn::Result<muninn::Collection> + Send,
  ) -> PyResult<Collection> {
    let st = self.with(py, |db| {
      let st = Arc::new(CollState::new(f(db)?));
      let mut colls = self.colls.lock().unwrap_or_else(|e| e.into_inner());
      colls.retain(|w| w.strong_count() > 0);
      colls.push(Arc::downgrade(&st));
      Ok(st)
    })?;
    Ok(Collection::new(st))
  }

  /// Releases the database and every collection handle taken from it,
  /// after the operations in progress finish. Idempotent.
  fn close(&self) {
    // No new handle can be registered once the write lock is held.
    let mut g = self.db.write().unwrap_or_else(|e| e.into_inner());
    let db = g.take();
    let colls: Vec<_> = std::mem::take(
      &mut *self.colls.lock().unwrap_or_else(|e| e.into_inner()),
    );
    for c in colls.iter().filter_map(Weak::upgrade) {
      c.release();
    }
    // Stops background work and unlocks the directory.
    drop(db);
    drop(g);
  }
}

/// An open muninn database: a directory of collections.
///
/// Open it with `Database.open(path, options)` or `Database(path,
/// options)`. Use it as a context manager, or call `close()`, to
/// release the directory deterministically.
#[pyclass(module = "muninn_db", frozen)]
pub struct Database {
  st: Arc<DbState>,
}

/// Every option name accepted by `Database.open`.
const OPTION_NAMES: &[&str] = &[
  "durability",
  "sync_interval_ms",
  "memtable_max_docs",
  "memtable_max_bytes",
  "max_pending_flushes",
  "hnsw_min_docs",
  "merge_idle_delay_ms",
  "auto_compact",
  "merge_factor",
  "compact_deleted_ratio",
  "max_merge_docs",
  "wal_segment_size",
];

/// Builds engine options from an `Options` object (anything with a
/// `to_dict()` method), a mapping, or `None`, overridden by keyword
/// arguments.
fn parse_options(
  py: Python<'_>,
  options: Option<&Bound<'_, PyAny>>,
  kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Options> {
  let merged = PyDict::new(py);
  if let Some(o) = options.filter(|o| !o.is_none()) {
    let d = if o.hasattr("to_dict")? {
      o.call_method0("to_dict")?
    } else {
      o.clone()
    };
    let m = d.cast::<PyMapping>().map_err(|_| {
      type_error("options must be a muninn_db.Options, a dict or None")
    })?;
    for item in m.items()?.iter() {
      let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract()?;
      merged.set_item(k, v)?;
    }
  }
  if let Some(kw) = kwargs {
    merged.update(kw.as_mapping())?;
  }
  let mut o = Options::default();
  let mut sync_interval_ms: u64 = 10;
  let mut durability = String::from("each");
  for (k, v) in merged.iter() {
    let k: String = k.extract()?;
    if v.is_none() {
      // None means "the default", so Options fields can be optional.
      continue;
    }
    let bad = |e: PyErr| type_error(format!("option {k}: {e}"));
    match k.as_str() {
      "durability" => durability = v.extract().map_err(bad)?,
      "sync_interval_ms" => sync_interval_ms = v.extract().map_err(bad)?,
      "memtable_max_docs" => o.memtable_max_docs = v.extract().map_err(bad)?,
      "memtable_max_bytes" => {
        o.memtable_max_bytes = v.extract().map_err(bad)?
      }
      "max_pending_flushes" => {
        o.max_pending_flushes = v.extract().map_err(bad)?
      }
      "hnsw_min_docs" => o.hnsw_min_docs = v.extract().map_err(bad)?,
      "merge_idle_delay_ms" => {
        o.merge_idle_delay = Duration::from_millis(v.extract().map_err(bad)?)
      }
      "auto_compact" => o.auto_compact = v.extract().map_err(bad)?,
      "merge_factor" => o.merge_factor = v.extract().map_err(bad)?,
      "compact_deleted_ratio" => {
        o.compact_deleted_ratio = v.extract().map_err(bad)?
      }
      "max_merge_docs" => o.max_merge_docs = v.extract().map_err(bad)?,
      "wal_segment_size" => o.wal_segment_size = v.extract().map_err(bad)?,
      _ => {
        return Err(type_error(format!(
          "unknown option {k:?} (known: {})",
          OPTION_NAMES.join(", ")
        )));
      }
    }
  }
  o.durability = match durability.as_str() {
    "each" => Durability::SyncEachWrite,
    "batch" => Durability::SyncBatch {
      max_delay: Duration::from_millis(sync_interval_ms.max(1)),
    },
    "none" => Durability::NoSync,
    d => {
      return Err(invalid(
        py,
        format!(
          "durability must be \"each\", \"batch\" or \"none\", got {d:?}"
        ),
      ));
    }
  };
  Ok(o)
}

/// Converts a schema (a `muninn_db.Schema` or a dict in the HTTP API's
/// form) to the engine's.
fn parse_schema(schema: &Bound<'_, PyAny>) -> PyResult<muninn::Schema> {
  let py = schema.py();
  let canonical = py
    .import("muninn_db.schema")?
    .getattr("_schema_json")?
    .call1((schema,))?;
  let v = to_json(&canonical, "schema")?;
  muninn::Schema::from_json(&v).map_err(|e| to_py(py, e.into()))
}

/// The engine schema as a `muninn_db.Schema`.
pub fn schema_obj<'py>(
  py: Python<'py>,
  s: &muninn::Schema,
) -> PyResult<Bound<'py, PyAny>> {
  let d = from_json(py, &s.to_json())?;
  py.import("muninn_db.schema")?
    .getattr("Schema")?
    .call_method1("from_dict", (d,))
}

impl Database {
  fn open_impl(
    py: Python<'_>,
    path: PathBuf,
    options: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
  ) -> PyResult<Self> {
    let opts = parse_options(py, options, kwargs)?;
    let p = path.clone();
    let db = py
      .detach(move || muninn::Database::open(&p, opts))
      .map_err(|e| to_py(py, e.into()))?;
    Ok(Self {
      st: Arc::new(DbState {
        db: RwLock::new(Some(db)),
        colls: Mutex::new(Vec::new()),
        path,
      }),
    })
  }
}

#[pymethods]
impl Database {
  /// Opens (creating if needed) the database in `path`.
  #[new]
  #[pyo3(signature = (path, options=None, **kwargs))]
  fn new(
    py: Python<'_>,
    path: PathBuf,
    options: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
  ) -> PyResult<Self> {
    Self::open_impl(py, path, options, kwargs)
  }

  /// Opens (creating if needed) the database in `path`.
  #[classmethod]
  #[pyo3(signature = (path, options=None, **kwargs))]
  fn open(
    _cls: &Bound<'_, PyType>,
    py: Python<'_>,
    path: PathBuf,
    options: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
  ) -> PyResult<Self> {
    Self::open_impl(py, path, options, kwargs)
  }

  /// The database directory.
  #[getter]
  fn path<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    py.import("pathlib")?
      .getattr("Path")?
      .call1((self.st.path.clone(),))
  }

  /// Whether `close()` was called.
  #[getter]
  fn closed(&self) -> bool {
    self
      .st
      .db
      .read()
      .unwrap_or_else(|e| e.into_inner())
      .is_none()
  }

  /// Creates a collection with `schema` (a `Schema` or a dict).
  fn create_collection(
    &self,
    py: Python<'_>,
    name: String,
    schema: &Bound<'_, PyAny>,
  ) -> PyResult<Collection> {
    let schema = parse_schema(schema)?;
    self
      .st
      .collection(py, |db| db.create_collection(&name, schema))
  }

  /// The existing collection `name`.
  fn collection(&self, py: Python<'_>, name: String) -> PyResult<Collection> {
    self.st.collection(py, |db| db.collection(&name))
  }

  /// The existing collection `name`, created with `schema` if it does
  /// not exist. An existing collection keeps its own schema.
  fn get_or_create_collection(
    &self,
    py: Python<'_>,
    name: String,
    schema: &Bound<'_, PyAny>,
  ) -> PyResult<Collection> {
    let schema = parse_schema(schema)?;
    self.st.collection(py, |db| match db.collection(&name) {
      Err(muninn::Error::NotFound(_)) => {
        match db.create_collection(&name, schema) {
          // Created by another thread meanwhile.
          Err(muninn::Error::AlreadyExists(_)) => db.collection(&name),
          r => r,
        }
      }
      r => r,
    })
  }

  /// Names of all collections, sorted.
  fn list_collections(&self, py: Python<'_>) -> PyResult<Vec<String>> {
    self.st.with(py, |db| Ok(db.list_collections()?))
  }

  /// Deletes collection `name` and its files.
  fn drop_collection(&self, py: Python<'_>, name: String) -> PyResult<()> {
    self.st.with(py, |db| Ok(db.drop_collection(&name)?))
  }

  /// Collections that could not be opened, as `{name: reason}`.
  fn open_failures<'py>(
    &self,
    py: Python<'py>,
  ) -> PyResult<Bound<'py, PyDict>> {
    let f = self.st.with(py, |db| Ok(db.open_failures()))?;
    let d = PyDict::new(py);
    for (name, reason) in f {
      d.set_item(name, reason)?;
    }
    Ok(d)
  }

  /// Statistics of every collection, as `{name: stats}`.
  fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let all = self.st.with(py, |db| {
      let mut out = Vec::new();
      for name in db.list_collections()? {
        // Dropped meanwhile: leave it out.
        match db.collection(&name).and_then(|c| c.stats()) {
          Ok(s) => out.push((name, s)),
          Err(muninn::Error::NotFound(_)) => {}
          Err(e) => return Err(e.into()),
        }
      }
      Ok(out)
    })?;
    let d = PyDict::new(py);
    for (name, s) in &all {
      d.set_item(name, stats_dict(py, s)?)?;
    }
    Ok(d)
  }

  /// Releases the database: stops background work and unlocks the
  /// directory. Waits for running operations; afterwards every method of
  /// this database and its collections raises `DatabaseClosedError`.
  /// Writes already returned are durable (per the durability option);
  /// nothing is lost by closing. Calling it again does nothing.
  fn close(&self, py: Python<'_>) {
    let st = self.st.clone();
    py.detach(move || st.close());
  }

  fn __contains__(&self, py: Python<'_>, name: String) -> PyResult<bool> {
    self
      .st
      .with(py, |db| Ok(db.list_collections()?.contains(&name)))
  }

  fn __enter__(slf: Py<Self>) -> Py<Self> {
    slf
  }

  #[pyo3(signature = (*_args))]
  fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) {
    self.close(py);
  }

  fn __repr__(&self) -> String {
    let state = if self.closed() { " closed" } else { "" };
    format!("<muninn_db.Database {:?}{state}>", self.st.path)
  }
}
