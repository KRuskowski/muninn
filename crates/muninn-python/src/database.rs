//! `muninn_db.Database`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Duration;

use muninn::{Durability, Options};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PyTuple, PyType};

use crate::collection::{CollState, Collection, stats_dict};
use crate::convert::{count, from_json, to_json, uint};
use crate::errors::{Failure, invalid, to_py, type_error};

/// What a `Database` and its collections share: the open engine
/// database, and the collection handles to release on `close()`.
pub struct DbState {
  db: RwLock<Option<muninn::Database>>,
  colls: Mutex<Vec<Weak<CollState>>>,
  path: PathBuf,
  /// Opened with `read_only=True`.
  read_only: bool,
  /// The process that opened the database. A child created with fork
  /// has a copy of this state but not the engine's background threads,
  /// so it must not use (or even drop) the engine objects.
  pid: u32,
  /// Set when `close()` starts, so callers need not wait for it.
  closed: AtomicBool,
}

impl DbState {
  /// Fails in a forked child and after `close()`, without blocking.
  pub fn check(&self) -> Result<(), Failure> {
    if std::process::id() != self.pid {
      return Err(Failure::Forked { pid: self.pid });
    }
    if self.closed.load(Ordering::Acquire) {
      return Err(Failure::Closed);
    }
    Ok(())
  }

  /// Fails with `ReadOnlyError` for a database opened read-only.
  pub fn check_writable(&self) -> Result<(), Failure> {
    if self.read_only {
      return Err(Failure::ReadOnly(self.path.clone()));
    }
    Ok(())
  }

  /// Whether `close()` was called.
  pub fn closed(&self) -> bool {
    self.closed.load(Ordering::Acquire)
  }

  /// Whether this is a forked child of the opening process.
  pub fn forked(&self) -> bool {
    std::process::id() != self.pid
  }

  /// Runs `f` on the open database, without the interpreter attached.
  fn with<R: Send>(
    &self,
    py: Python<'_>,
    f: impl FnOnce(&muninn::Database) -> Result<R, Failure> + Send,
  ) -> PyResult<R> {
    py.detach(|| {
      self.check()?;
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
    self: &Arc<Self>,
    py: Python<'_>,
    f: impl FnOnce(&muninn::Database) -> muninn::Result<muninn::Collection> + Send,
  ) -> PyResult<Collection> {
    let st = self.with(py, |db| {
      let st = Arc::new(CollState::new(f(db)?, self.clone()));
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
    self.closed.store(true, Ordering::Release);
    if self.forked() {
      // The parent's threads do not exist here, and a lock held by one
      // of them at the fork stays held forever: never wait, never join.
      if let Ok(mut g) = self.db.try_write() {
        std::mem::forget(g.take());
      }
      return;
    }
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

impl Drop for DbState {
  fn drop(&mut self) {
    if self.forked() {
      // Dropping would join the parent's (absent) worker threads.
      let db = self.db.get_mut().unwrap_or_else(|e| e.into_inner()).take();
      std::mem::forget(db);
    }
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
  "lock_timeout",
  "beside_writer",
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
  "preload",
  "lock_memory",
  "models_dir",
  "embed_threads",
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
    let n = |min: u64| count(&v, &format!("option {k}"), min, u64::MAX);
    let ms = || uint(&v, &format!("option {k}"), 0, u64::MAX);
    match k.as_str() {
      "durability" => durability = v.extract().map_err(bad)?,
      "lock_timeout" => {
        let secs: f64 = v.extract().map_err(bad)?;
        if !(secs.is_finite() && secs >= 0.0) {
          return Err(invalid(
            py,
            format!("option lock_timeout must be seconds >= 0, got {secs}"),
          ));
        }
        o.lock_timeout = Duration::from_secs_f64(secs.min(1e9));
      }
      "beside_writer" => o.beside_writer = v.extract().map_err(bad)?,
      "sync_interval_ms" => sync_interval_ms = ms()?,
      "memtable_max_docs" => o.memtable_max_docs = n(1)?,
      "memtable_max_bytes" => o.memtable_max_bytes = n(1)?,
      "max_pending_flushes" => o.max_pending_flushes = n(1)?,
      "hnsw_min_docs" => o.hnsw_min_docs = n(0)?,
      "merge_idle_delay_ms" => {
        o.merge_idle_delay = Duration::from_millis(ms()?)
      }
      "auto_compact" => o.auto_compact = v.extract().map_err(bad)?,
      "preload" => o.preload = v.extract().map_err(bad)?,
      "lock_memory" => o.lock_memory = v.extract().map_err(bad)?,
      "models_dir" => {
        o.models_dir = Some(v.extract::<std::path::PathBuf>().map_err(bad)?)
      }
      "embed_threads" => {
        o.embed_threads =
          usize::try_from(uint(&v, "option embed_threads", 0, 4096)?)
            .unwrap_or(0)
      }
      "merge_factor" => o.merge_factor = n(2)?,
      "compact_deleted_ratio" => {
        o.compact_deleted_ratio = v.extract().map_err(bad)?
      }
      "max_merge_docs" => o.max_merge_docs = n(1)?,
      // The engine accepts any size, but one log file per write is
      // never what anyone wants.
      "wal_segment_size" => {
        o.wal_segment_size =
          uint(&v, "option wal_segment_size", 1 << 16, u64::MAX)?
      }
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
  /// Another Python object for an open database's state.
  pub fn from_state(st: Arc<DbState>) -> Self {
    Self { st }
  }

  fn open_impl(
    py: Python<'_>,
    path: PathBuf,
    options: Option<&Bound<'_, PyAny>>,
    read_only: bool,
    kwargs: Option<&Bound<'_, PyDict>>,
  ) -> PyResult<Self> {
    let opts = parse_options(py, options, kwargs)?;
    let p = path.clone();
    let db = py
      .detach(move || {
        if read_only {
          muninn::Database::open_read_only(&p, opts)
        } else {
          muninn::Database::open(&p, opts)
        }
      })
      .map_err(|e| to_py(py, e.into()))?;
    Ok(Self {
      st: Arc::new(DbState {
        db: RwLock::new(Some(db)),
        colls: Mutex::new(Vec::new()),
        path,
        read_only,
        pid: std::process::id(),
        closed: AtomicBool::new(false),
      }),
    })
  }
}

#[pymethods]
impl Database {
  /// Opens (creating if needed) the database in `path`; with
  /// `read_only=True` opens an existing one for reading only.
  #[new]
  #[pyo3(signature = (path, options=None, *, read_only=false, **kwargs))]
  fn new(
    py: Python<'_>,
    path: PathBuf,
    options: Option<&Bound<'_, PyAny>>,
    read_only: bool,
    kwargs: Option<&Bound<'_, PyDict>>,
  ) -> PyResult<Self> {
    Self::open_impl(py, path, options, read_only, kwargs)
  }

  /// Opens (creating if needed) the database in `path`; with
  /// `read_only=True` opens an existing one for reading only.
  #[classmethod]
  #[pyo3(signature = (path, options=None, *, read_only=false, **kwargs))]
  fn open(
    _cls: &Bound<'_, PyType>,
    py: Python<'_>,
    path: PathBuf,
    options: Option<&Bound<'_, PyAny>>,
    read_only: bool,
    kwargs: Option<&Bound<'_, PyDict>>,
  ) -> PyResult<Self> {
    Self::open_impl(py, path, options, read_only, kwargs)
  }

  /// Whether the database was opened with `read_only=True`.
  #[getter]
  fn read_only(&self) -> bool {
    self.st.read_only
  }

  /// Picks up what a writer in another process wrote since the database
  /// was opened or last refreshed (opened with `read_only=True,
  /// beside_writer=True`); returns whether anything may have changed.
  /// Does nothing (returns False) for other databases.
  fn refresh(&self, py: Python<'_>) -> PyResult<bool> {
    self.st.with(py, |db| Ok(db.refresh()?))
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
    self.st.closed.load(Ordering::Acquire)
  }

  /// Creates a collection with `schema` (a `Schema` or a dict).
  fn create_collection(
    &self,
    py: Python<'_>,
    name: String,
    schema: &Bound<'_, PyAny>,
  ) -> PyResult<Collection> {
    let schema = parse_schema(schema)?;
    self.st.check_writable().map_err(|e| to_py(py, e))?;
    self
      .st
      .collection(py, |db| db.create_collection(&name, schema))
  }

  /// The existing collection `name`.
  fn collection(&self, py: Python<'_>, name: String) -> PyResult<Collection> {
    self.st.collection(py, |db| db.collection(&name))
  }

  /// The existing collection `name`, created with `schema` if it does
  /// not exist. An existing collection keeps its own schema. On a
  /// read-only database a missing collection raises `NotFoundError`.
  fn get_or_create_collection(
    &self,
    py: Python<'_>,
    name: String,
    schema: &Bound<'_, PyAny>,
  ) -> PyResult<Collection> {
    let schema = parse_schema(schema)?;
    if self.st.read_only {
      // Nothing can be created: an existing collection or NotFoundError.
      return self.collection(py, name);
    }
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
    self.st.with(py, |db| {
      self.st.check_writable()?;
      Ok(db.drop_collection(&name)?)
    })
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
  ///
  /// In a child process created with fork, `close()` only marks this
  /// copy closed; the parent's database is unaffected.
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
