//! Engine errors as Python exceptions.
//!
//! The exception classes live in `muninn_db/errors.py`, so they can
//! inherit from both `MuninnError` and a built-in class (`ValueError`,
//! `LookupError`, `OSError`). They are looked up once and cached.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;

/// Why an operation failed, carried out of code that runs without the
/// interpreter attached and turned into an exception afterwards.
#[derive(Debug)]
pub enum Failure {
  /// The engine refused or failed.
  Engine(muninn::Error),
  /// The database (or the collection's database) was closed.
  Closed,
  /// Used in a process forked from the one (`pid`) that opened it.
  Forked {
    /// The process that opened the database.
    pid: u32,
  },
  /// A write to the database at this path, opened read-only.
  ReadOnly(std::path::PathBuf),
}

impl From<muninn::Error> for Failure {
  fn from(e: muninn::Error) -> Self {
    Self::Engine(e)
  }
}

static ERRORS: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

/// The exception class `name` from `muninn_db.errors`.
fn class<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyType>> {
  let m = ERRORS.get_or_try_init(py, || {
    Ok::<_, PyErr>(py.import("muninn_db.errors")?.unbind())
  })?;
  Ok(m.bind(py).getattr(name)?.cast_into::<PyType>()?)
}

/// An exception of class `name` with a message.
fn raise(py: Python<'_>, name: &str, msg: String) -> PyErr {
  match class(py, name) {
    Ok(cls) => PyErr::from_type(cls, msg),
    Err(e) => e,
  }
}

/// `InvalidArgumentError(msg)`: a value Python accepted but muninn
/// cannot use (a negative id, a payload value that is not JSON).
pub fn invalid(py: Python<'_>, msg: impl Into<String>) -> PyErr {
  raise(py, "InvalidArgumentError", msg.into())
}

/// `TypeError(msg)`.
pub fn type_error(msg: impl Into<String>) -> PyErr {
  PyTypeError::new_err(msg.into())
}

/// The Python exception for `f`.
pub fn to_py(py: Python<'_>, f: Failure) -> PyErr {
  use muninn::Error as E;
  let e = match f {
    Failure::Engine(e) => e,
    Failure::Closed => {
      return raise(py, "DatabaseClosedError", "the database is closed".into());
    }
    Failure::ReadOnly(path) => {
      return raise(
        py,
        "ReadOnlyError",
        format!(
          "{} is open read-only (Database.open(..., read_only=True)): \
           writes, flushes, compactions and changes to collections are \
           refused",
          path.display()
        ),
      );
    }
    Failure::Forked { pid } => {
      return raise(
        py,
        "ForkedProcessError",
        format!(
          "this database was opened by process {pid}, and this process \
           ({}) is a fork of it, which cannot use it: open the database \
           in this process instead (one process at a time), or start \
           child processes with the \"spawn\" or \"forkserver\" method",
          std::process::id()
        ),
      );
    }
  };
  match e {
    E::InvalidArgument(m) => raise(py, "InvalidArgumentError", m),
    e @ E::DimensionMismatch { .. } => {
      raise(py, "InvalidArgumentError", e.to_string())
    }
    E::NotFound(m) => raise(py, "NotFoundError", format!("{m} not found")),
    E::AlreadyExists(m) => {
      raise(py, "AlreadyExistsError", format!("{m} already exists"))
    }
    E::Corrupt(m) => raise(py, "CorruptionError", m),
    E::Unavailable(m) => raise(py, "UnavailableError", m),
    E::Unsupported(m) => raise(py, "UnsupportedError", m),
    E::ResourceLimit(m) => raise(py, "ResourceLimitError", m),
    E::Io(io) if io.kind() == std::io::ErrorKind::WouldBlock => {
      raise(py, "DatabaseLockedError", io.to_string())
    }
    E::Io(io) => match class(py, "StorageError") {
      Ok(cls) => match io.raw_os_error() {
        Some(code) => os_error(cls, code, io.to_string()),
        None => PyErr::from_type(cls, io.to_string()),
      },
      Err(e) => e,
    },
    e => raise(py, "MuninnError", e.to_string()),
  }
}

/// A `StorageError` with `.errno` and `.strerror` set. On Unix the OS
/// code is the errno: `OSError(errno, strerror)`. On Windows it is a
/// Windows error code: `OSError(0, strerror, None, winerror)` sets
/// `.winerror` and derives `.errno` from it.
fn os_error(cls: Bound<'_, PyType>, code: i32, msg: String) -> PyErr {
  if cfg!(windows) {
    PyErr::from_type(cls, (0, msg, Option::<String>::None, code))
  } else {
    PyErr::from_type(cls, (code, msg))
  }
}
