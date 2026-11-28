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

/// A list of ids: any iterable of ids, or a 1-D numpy integer array
/// (read in place). A single `int` or `str` is one id.
pub fn to_ids(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Id>> {
  let py = obj.py();
  if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyInt>() {
    return Ok(vec![to_id(obj)?]);
  }
  if let Ok(a) = obj.cast::<PyArray1<u64>>() {
    return Ok(
      a.try_readonly()?
        .as_array()
        .iter()
        .map(|&u| Id::U64(u))
        .collect(),
    );
  }
  if let Ok(a) = obj.cast::<PyArray1<i64>>() {
    let r = a.try_readonly()?;
    let mut out = Vec::with_capacity(r.len());
    for &i in r.as_array().iter() {
      let u = u64::try_from(i).map_err(|_| {
        invalid(
          py,
          format!(
            "document ids must be integers from 0 to 2**64-1 or strings, \
             got {i}"
          ),
        )
      })?;
      out.push(Id::U64(u));
    }
    return Ok(out);
  }
  let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
  for x in obj.try_iter().map_err(|_| {
    type_error("ids must be an id or an iterable of ids (int or str)")
  })? {
    out.push(to_id(&x?)?);
  }
  Ok(out)
}

/// A vector: a 1-D float32 numpy array (copied straight from its
/// memory), or anything numpy can turn into a 1-D array of numbers.
pub fn to_vector(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
  if let Ok(a) = obj.cast::<PyArray1<f32>>() {
    let r = a.try_readonly()?;
    if let Ok(s) = r.as_slice() {
      return Ok(s.to_vec());
    }
    return Ok(r.as_array().iter().copied().collect());
  }
  if let Ok(l) = obj.cast::<PyList>() {
    // The common case for plain Python input, without numpy.
    if let Ok(v) = l.extract::<Vec<f32>>() {
      return Ok(v);
    }
  }
  let a = as_f32_array(obj, 1, "a vector must be a 1-D sequence of numbers")?;
  let a = a.cast::<PyArray1<f32>>()?;
  Ok(a.try_readonly()?.as_slice()?.to_vec())
}

/// `numpy.ascontiguousarray(obj, dtype=float32)`, checked to have
/// `ndim` dimensions.
pub fn as_f32_array<'py>(
  obj: &Bound<'py, PyAny>,
  ndim: usize,
  msg: &str,
) -> PyResult<Bound<'py, PyAny>> {
  let py = obj.py();
  let np = numpy(py)?;
  let f32_dtype = np.getattr("float32")?;
  let a = np
    .call_method1("ascontiguousarray", (obj, f32_dtype))
    .map_err(|e| type_error(format!("{msg} ({e})")))?;
  let shape_ok = a
    .cast::<PyUntypedArray>()
    .map(|u| u.ndim() == ndim)
    .unwrap_or(false);
  if !shape_ok {
    return Err(invalid(py, msg.to_string()));
  }
  Ok(a)
}

/// A C-contiguous float32 matrix: `(rows, dim, data)`. A float32
/// C-contiguous numpy array is read in place; anything else goes
/// through `numpy.ascontiguousarray` first.
pub fn with_matrix<R>(
  obj: &Bound<'_, PyAny>,
  what: &str,
  f: impl FnOnce(usize, usize, &[f32]) -> PyResult<R>,
) -> PyResult<R> {
  let msg = format!("{what} must be a 2-D array of shape (n, dim)");
  let converted;
  let arr = match obj.cast::<PyArray2<f32>>() {
    Ok(a) if a.is_c_contiguous() => a,
    _ => {
      converted = as_f32_array(obj, 2, &msg)?;
      converted.cast::<PyArray2<f32>>()?
    }
  };
  let r = arr.try_readonly()?;
  let (rows, dim) = (r.shape()[0], r.shape()[1]);
  f(rows, dim, r.as_slice()?)
}
