//! Conversions between Python objects and engine values: JSON payloads
//! and filters, document ids, vectors.

use muninn::Id;
use numpy::{
  PyArray1, PyArray2, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
  PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PyMapping,
  PyMemoryView, PySequence, PyString, PyTuple,
};
use serde_json::{Map, Number, Value};

use crate::errors::{invalid, type_error};

/// Deepest nesting of lists and dicts converted: the engine's limit for
/// payloads (`MAX_PAYLOAD_DEPTH` in the engine's record codec). Also
/// stops self-referencing lists from recursing forever.
pub const MAX_DEPTH: usize = 100;

static NUMPY: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

/// The `numpy` module.
pub fn numpy(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
  Ok(
    NUMPY
      .get_or_try_init(py, || Ok::<_, PyErr>(py.import("numpy")?.unbind()))?
      .bind(py),
  )
}

/// Converts a Python value to JSON. `what` names the value in errors
/// (`"payload"`, `"filter"`).
pub fn to_json(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Value> {
  to_json_at(obj, what, 0)
}

fn to_json_at(
  obj: &Bound<'_, PyAny>,
  what: &str,
  depth: usize,
) -> PyResult<Value> {
  let py = obj.py();
  if depth > MAX_DEPTH {
    return Err(invalid(
      py,
      format!("{what} is nested more than {MAX_DEPTH} levels deep"),
    ));
  }
  if obj.is_none() {
    return Ok(Value::Null);
  }
  // bool before int: True is an int in Python.
  if let Ok(b) = obj.cast::<PyBool>() {
    return Ok(Value::Bool(b.is_true()));
  }
  if let Ok(s) = obj.cast::<PyString>() {
    return Ok(Value::String(s.to_cow()?.into_owned()));
  }
  if obj.is_instance_of::<PyInt>() {
    return int_to_json(obj, what);
  }
  if let Ok(f) = obj.cast::<PyFloat>() {
    return float_to_json(py, f.value(), what);
  }
  if let Ok(d) = obj.cast::<PyDict>() {
    let mut m = Map::with_capacity(d.len());
    for (k, v) in d.iter() {
      m.insert(key(&k, what)?, to_json_at(&v, what, depth + 1)?);
    }
    return Ok(Value::Object(m));
  }
  if let Ok(l) = obj.cast::<PyList>() {
    let mut a = Vec::with_capacity(l.len());
    for v in l.iter() {
      a.push(to_json_at(&v, what, depth + 1)?);
    }
    return Ok(Value::Array(a));
  }
  if let Ok(t) = obj.cast::<PyTuple>() {
    let mut a = Vec::with_capacity(t.len());
    for v in t.iter() {
      a.push(to_json_at(&v, what, depth + 1)?);
    }
    return Ok(Value::Array(a));
  }
  if obj.is_instance_of::<PyBytes>()
    || obj.is_instance_of::<PyByteArray>()
    || obj.is_instance_of::<PyMemoryView>()
  {
    return Err(type_error(format!(
      "{what}: bytes cannot be stored as JSON; decode them to a str"
    )));
  }
  // numpy arrays and scalars (np.int64, np.float32, np.bool_) turn
  // themselves into plain Python values.
  if obj.hasattr("tolist")? {
    let plain = obj.call_method0("tolist")?;
    if !plain.is(obj) {
      return to_json_at(&plain, what, depth + 1);
    }
  }
  if let Ok(m) = obj.cast::<PyMapping>() {
    let mut out = Map::new();
    for item in m.items()?.iter() {
      let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract()?;
      out.insert(key(&k, what)?, to_json_at(&v, what, depth + 1)?);
    }
    return Ok(Value::Object(out));
  }
  if let Ok(s) = obj.cast::<PySequence>() {
    let mut a = Vec::new();
    for v in s.try_iter()? {
      a.push(to_json_at(&v?, what, depth + 1)?);
    }
    return Ok(Value::Array(a));
  }
  Err(type_error(format!(
    "{what}: values of type {} cannot be stored as JSON",
    obj.get_type().name()?
  )))
}

fn key(k: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
  match k.cast::<PyString>() {
    Ok(s) => Ok(s.to_cow()?.into_owned()),
    Err(_) => Err(type_error(format!(
      "{what}: dict keys must be strings, got {}",
      k.get_type().name()?
    ))),
  }
}

fn int_to_json(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Value> {
  if let Ok(i) = obj.extract::<i64>() {
    return Ok(Value::Number(i.into()));
  }
  if let Ok(u) = obj.extract::<u64>() {
    return Ok(Value::Number(u.into()));
  }
  Err(invalid(
    obj.py(),
    format!(
      "{what}: integer {obj} is outside the range JSON numbers can hold \
       here (-2**63 to 2**64-1)"
    ),
  ))
}

fn float_to_json(py: Python<'_>, x: f64, what: &str) -> PyResult<Value> {
  Number::from_f64(x)
    .map(Value::Number)
    .ok_or_else(|| invalid(py, format!("{what}: {x} is not a finite number")))
}

/// Converts JSON to a Python value.
pub fn from_json<'py>(
  py: Python<'py>,
  v: &Value,
) -> PyResult<Bound<'py, PyAny>> {
  Ok(match v {
    Value::Null => py.None().into_bound(py),
    Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
    Value::Number(n) => {
      if let Some(i) = n.as_i64() {
        i.into_pyobject(py)?.into_any()
      } else if let Some(u) = n.as_u64() {
        u.into_pyobject(py)?.into_any()
      } else {
        n.as_f64().unwrap_or(f64::NAN).into_pyobject(py)?.into_any()
      }
    }
    Value::String(s) => PyString::new(py, s).into_any(),
    Value::Array(a) => {
      let l = PyList::empty(py);
      for x in a {
        l.append(from_json(py, x)?)?;
      }
      l.into_any()
    }
    Value::Object(o) => {
      let d = PyDict::new(py);
      for (k, x) in o {
        d.set_item(k, from_json(py, x)?)?;
      }
      d.into_any()
    }
  })
}

/// A document id: a non-negative integer (below 2**64) or a string.
pub fn to_id(obj: &Bound<'_, PyAny>) -> PyResult<Id> {
  if let Ok(s) = obj.cast::<PyString>() {
    return Ok(Id::Str(s.to_cow()?.into_owned()));
  }
  if obj.is_instance_of::<PyBool>() {
    return Err(type_error(
      "document ids must be integers or strings, got a bool",
    ));
  }
  // Python ints, and anything usable as one (numpy integers).
  if obj.is_instance_of::<PyInt>() || obj.hasattr("__index__")? {
    return match obj.extract::<u64>() {
      Ok(u) => Ok(Id::U64(u)),
      Err(_) => Err(invalid(
        obj.py(),
        format!(
          "document ids must be integers from 0 to 2**64-1 or strings, \
           got {obj}"
        ),
      )),
    };
  }
  Err(type_error(format!(
    "document ids must be integers or strings, got {}",
    obj.get_type().name()?
  )))
}

/// The id as a Python `int` or `str`.
pub fn from_id<'py>(py: Python<'py>, id: &Id) -> PyResult<Bound<'py, PyAny>> {
  Ok(match id {
    Id::U64(u) => u.into_pyobject(py)?.into_any(),
    Id::Str(s) => PyString::new(py, s).into_any(),
  })
}

/// Refuses `bytes`, `bytearray` and `memoryview`, which Python would
/// otherwise treat as sequences of small integers.
fn refuse_bytes(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<()> {
  if obj.is_instance_of::<PyBytes>()
    || obj.is_instance_of::<PyByteArray>()
    || obj.is_instance_of::<PyMemoryView>()
  {
    return Err(type_error(format!(
      "{what} cannot be bytes, bytearray or memoryview; use a list or a \
       numpy array"
    )));
  }
  Ok(())
}

/// Copies a 1-D numpy array of `T` out of its memory. Only a contiguous,
/// aligned array is read in place; any other (a strided view, a field
/// of a structured array, an unaligned buffer) is first copied by numpy
/// into a contiguous, aligned array of the same type.
fn copy_1d<T: numpy::Element + Copy>(
  a: &Bound<'_, PyArray1<T>>,
) -> PyResult<Vec<T>> {
  if let Ok(s) = a.try_readonly()?.as_slice() {
    return Ok(s.to_vec());
  }
  let c = require(a.as_any(), a.dtype().as_any())?;
  let c = c.cast::<PyArray1<T>>()?;
  Ok(c.try_readonly()?.as_slice()?.to_vec())
}

/// `numpy.require(obj, dtype, "CA")`: a C-contiguous, aligned array,
/// the same object when it already is one.
fn require<'py>(
  obj: &Bound<'py, PyAny>,
  dtype: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
  numpy(obj.py())?.call_method1("require", (obj, dtype, "CA"))
}

/// A list of ids: any iterable of ids, or a 1-D numpy integer array. A
/// single `int` or `str` is one id.
pub fn to_ids(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Id>> {
  let py = obj.py();
  if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyInt>() {
    return Ok(vec![to_id(obj)?]);
  }
  refuse_bytes(obj, "ids")?;
  if let Ok(a) = obj.cast::<PyArray1<u64>>() {
    return Ok(copy_1d(a)?.into_iter().map(Id::U64).collect());
  }
  if let Ok(a) = obj.cast::<PyArray1<i64>>() {
    return copy_1d(a)?
      .into_iter()
      .map(|i| {
        u64::try_from(i).map(Id::U64).map_err(|_| {
          invalid(
            py,
            format!(
              "document ids must be integers from 0 to 2**64-1 or strings, \
               got {i}"
            ),
          )
        })
      })
      .collect();
  }
  let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
  for x in obj.try_iter().map_err(|_| {
    type_error("ids must be an id or an iterable of ids (int or str)")
  })? {
    out.push(to_id(&x?)?);
  }
  Ok(out)
}

/// A vector: a 1-D numpy array of numbers or a list of numbers.
pub fn to_vector(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
  if let Ok(a) = obj.cast::<PyArray1<f32>>() {
    return copy_1d(a);
  }
  if let Ok(l) = obj.cast::<PyList>() {
    // The common case for plain Python input, without numpy. Strings
    // fail to convert and go on to the checks below; bools would
    // convert, so they are refused here.
    let mut v = Vec::with_capacity(l.len());
    for x in l.iter() {
      if x.is_instance_of::<PyBool>() {
        return Err(type_error("a vector must hold numbers, not bools"));
      }
      match x.extract::<f32>() {
        Ok(f) => v.push(f),
        Err(_) => break,
      }
    }
    if v.len() == l.len() {
      return Ok(v);
    }
  }
  let a = as_f32_array(obj, 1, "a vector must be a 1-D sequence of numbers")?;
  let a = a.cast::<PyArray1<f32>>()?;
  Ok(a.try_readonly()?.as_slice()?.to_vec())
}

/// `obj` as a C-contiguous, aligned float32 numpy array with `ndim`
/// dimensions (the same object when it already is one). Refuses bytes,
/// and arrays of anything but integers and floats (bools, strings,
/// complex numbers, objects).
pub fn as_f32_array<'py>(
  obj: &Bound<'py, PyAny>,
  ndim: usize,
  msg: &str,
) -> PyResult<Bound<'py, PyAny>> {
  let py = obj.py();
  refuse_bytes(obj, "a vector")?;
  // numpy reads bytes inside a list as rows of small integers.
  if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
    for row in obj.try_iter()? {
      refuse_bytes(&row?, "a vector")?;
    }
  }
  let np = numpy(py)?;
  let a = np
    .call_method1("asarray", (obj,))
    .map_err(|e| type_error(format!("{msg} ({e})")))?;
  let kind: String = a.getattr("dtype")?.getattr("kind")?.extract()?;
  if !matches!(kind.as_str(), "f" | "i" | "u") {
    return Err(type_error(format!(
      "{msg}; got an array of dtype {}",
      a.getattr("dtype")?.str()?
    )));
  }
  let shape_ok = a
    .cast::<PyUntypedArray>()
    .map(|u| u.ndim() == ndim)
    .unwrap_or(false);
  if !shape_ok {
    return Err(invalid(py, msg.to_string()));
  }
  require(&a, &np.getattr("float32")?)
}

/// A float32 matrix: `(rows, dim, data)`. A C-contiguous, aligned
/// float32 numpy array is read in place; anything else goes through
/// [`as_f32_array`] first.
pub fn with_matrix<R>(
  obj: &Bound<'_, PyAny>,
  what: &str,
  f: impl FnOnce(usize, usize, &[f32]) -> PyResult<R>,
) -> PyResult<R> {
  if let Ok(a) = obj.cast::<PyArray2<f32>>() {
    // as_slice() also accepts Fortran order, which is not row by row.
    if a.is_c_contiguous() {
      let r = a.try_readonly()?;
      if let Ok(s) = r.as_slice() {
        return f(r.shape()[0], r.shape()[1], s);
      }
    }
  }
  let msg = format!("{what} must be a 2-D array of shape (n, dim)");
  let converted = as_f32_array(obj, 2, &msg)?;
  let r = converted.cast::<PyArray2<f32>>()?.try_readonly()?;
  f(r.shape()[0], r.shape()[1], r.as_slice()?)
}

/// An integer argument (a Python `int` or a numpy integer, not a bool)
/// from `min` to `max`: `TypeError` for another type,
/// `InvalidArgumentError` when out of range.
pub fn uint(
  obj: &Bound<'_, PyAny>,
  name: &str,
  min: u64,
  max: u64,
) -> PyResult<u64> {
  let is_int = !obj.is_instance_of::<PyBool>()
    && (obj.is_instance_of::<PyInt>()
      || (!obj.is_instance_of::<PyFloat>() && obj.hasattr("__index__")?));
  if !is_int {
    return Err(type_error(format!(
      "{name} must be an integer, got {}",
      obj.get_type().name()?
    )));
  }
  match obj.extract::<u64>() {
    Ok(u) if (min..=max).contains(&u) => Ok(u),
    _ => Err(invalid(
      obj.py(),
      format!("{name} must be an integer from {min} to {max}, got {obj}"),
    )),
  }
}

/// [`uint`] as a `usize`.
pub fn count(
  obj: &Bound<'_, PyAny>,
  name: &str,
  min: u64,
  max: u64,
) -> PyResult<usize> {
  let max = max.min(usize::MAX as u64);
  // In range for usize by the line above.
  Ok(uint(obj, name, min, max)? as usize)
}
