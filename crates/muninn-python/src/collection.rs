//! `muninn_db.Collection` and `muninn_db.Hit`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, RwLock, Weak};

use muninn::{
  CollectionStats, Document, Filter, Fusion, IdFilter, Query, ScanCursor,
  SearchHit,
};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping, PyString};
use rayon::prelude::*;
use serde_json::Value;

use crate::convert::{
  count, from_id, from_json, to_id, to_ids, to_json, to_vector, with_matrix,
};
use crate::database::{Database, DbState, schema_obj};
use crate::errors::{Failure, invalid, to_py, type_error};

/// One collection handle, released by `Database.close()`. Holds the
/// database state, so the database stays reachable (and closable, via
/// `Collection.database`) while a collection is in use.
pub struct CollState {
  name: String,
  handle: RwLock<Option<muninn::Collection>>,
  db: Arc<DbState>,
  /// Scans taken from this handle, released with it: each holds an
  /// engine snapshot, which keeps the database open.
  scans: Mutex<Vec<Weak<ScanState>>>,
}

impl CollState {
  /// Wraps an engine handle taken from `db`.
  pub fn new(c: muninn::Collection, db: Arc<DbState>) -> Self {
    Self {
      name: c.name().to_string(),
      handle: RwLock::new(Some(c)),
      db,
      scans: Mutex::new(Vec::new()),
    }
  }

  /// Drops the engine handle and every scan's snapshot, after
  /// operations in progress finish.
  pub fn release(&self) {
    let h = self
      .handle
      .write()
      .unwrap_or_else(|e| e.into_inner())
      .take();
    drop(h);
    let scans: Vec<_> = std::mem::take(
      &mut *self.scans.lock().unwrap_or_else(|e| e.into_inner()),
    );
    for s in scans.iter().filter_map(Weak::upgrade) {
      s.release();
    }
  }

  /// Runs `f` on the handle, without the interpreter attached. Holding
  /// the read lock meanwhile makes `close()` wait for `f`.
  fn with<R: Send>(
    &self,
    py: Python<'_>,
    f: impl FnOnce(&muninn::Collection) -> muninn::Result<R> + Send,
  ) -> PyResult<R> {
    py.detach(|| self.run(f)).map_err(|e| to_py(py, e))
  }

  /// [`CollState::with`] for a write: refused on a read-only database.
  fn with_write<R: Send>(
    &self,
    py: Python<'_>,
    f: impl FnOnce(&muninn::Collection) -> muninn::Result<R> + Send,
  ) -> PyResult<R> {
    py.detach(|| {
      self.db.check()?;
      self.db.check_writable()?;
      self.run(f)
    })
    .map_err(|e| to_py(py, e))
  }

  fn run<R>(
    &self,
    f: impl FnOnce(&muninn::Collection) -> muninn::Result<R>,
  ) -> Result<R, Failure> {
    self.db.check()?;
    let g = self.handle.read().unwrap_or_else(|e| e.into_inner());
    match g.as_ref() {
      Some(c) => f(c).map_err(Failure::Engine),
      None => Err(Failure::Closed),
    }
  }
}

/// The state of one `Scan`: the engine scan over its snapshot and the
/// documents fetched but not yet handed out, each with the cursor just
/// after it.
pub struct ScanState {
  coll: Arc<CollState>,
  inner: Mutex<Option<muninn::Scan>>,
  buf: Mutex<VecDeque<(Document, ScanCursor)>>,
  /// The cursor after the last document handed out.
  cursor: Mutex<ScanCursor>,
}

/// Documents fetched per round without the interpreter attached.
const SCAN_BATCH: usize = 256;

impl ScanState {
  /// Drops the engine scan (and so its snapshot), after a fetch in
  /// progress finishes.
  fn release(&self) {
    let s = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(s);
  }

  /// The next document, fetching a batch (without the interpreter
  /// attached) when none is buffered. Locks are never held while the
  /// interpreter is being reattached, so threads sharing a scan cannot
  /// deadlock with the GIL; a fetch appends to the buffer while it still
  /// holds the engine scan, so documents stay in order.
  fn next(&self, py: Python<'_>) -> PyResult<Option<Document>> {
    loop {
      // Also for buffered documents: none after close() or in a fork.
      self.coll.db.check().map_err(|e| to_py(py, e))?;
      if let Some((d, c)) = self
        .buf
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop_front()
      {
        *self.cursor.lock().unwrap_or_else(|e| e.into_inner()) = c;
        return Ok(Some(d));
      }
      let more = py
        .detach(|| -> Result<bool, Failure> {
          self.coll.db.check()?;
          let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
          if !self
            .buf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
          {
            // Another thread fetched meanwhile.
            return Ok(true);
          }
          let Some(scan) = g.as_mut() else {
            return Ok(false);
          };
          let mut got = Vec::with_capacity(SCAN_BATCH);
          while got.len() < SCAN_BATCH {
            match scan.next() {
              Some(Ok(d)) => {
                let c = scan.cursor();
                got.push((d, c));
              }
              Some(Err(e)) => {
                *g = None;
                return Err(Failure::Engine(e));
              }
              None => {
                // Done: release the snapshot now.
                *g = None;
                break;
              }
            }
          }
          let more = !got.is_empty();
          // Still holding the scan, so batches go in in order; the
          // buffer's lock is only held for the append.
          self
            .buf
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(got);
          Ok(more)
        })
        .map_err(|e| to_py(py, e))?;
      if !more {
        return Ok(None);
      }
    }
  }
}

impl Drop for ScanState {
  fn drop(&mut self) {
    if self.coll.db.forked() {
      // Dropping would release the parent's engine objects.
      let s = self
        .inner
        .get_mut()
        .unwrap_or_else(|e| e.into_inner())
        .take();
      std::mem::forget(s);
    }
  }
}

/// Every live document of a collection, in the order they were written,
/// from one snapshot taken when the scan started; see
/// `Collection.scan`. Iterate it; `cursor` says where to continue later.
#[pyclass(module = "muninn_db", frozen)]
pub struct Scan {
  st: Arc<ScanState>,
}

#[pymethods]
impl Scan {
  fn __iter__(slf: Py<Self>) -> Py<Self> {
    slf
  }

  fn __next__<'py>(
    &self,
    py: Python<'py>,
  ) -> PyResult<Option<Bound<'py, PyDict>>> {
    match self.st.next(py)? {
      Some(d) => Ok(Some(doc_dict(py, d)?)),
      None => Ok(None),
    }
  }

  /// Where to continue after the documents returned so far:
  /// `Collection.scan(cursor=...)`, in this process or a later one. A
  /// string.
  #[getter]
  fn cursor(&self) -> String {
    self
      .st
      .cursor
      .lock()
      .unwrap_or_else(|e| e.into_inner())
      .to_string()
  }

  /// Releases the scan's snapshot now (also done when the scan ends or
  /// is garbage-collected).
  fn close(&self) {
    self.st.release();
    self
      .st
      .buf
      .lock()
      .unwrap_or_else(|e| e.into_inner())
      .clear();
  }

  fn __repr__(&self) -> String {
    format!("<muninn_db.Scan of {:?}>", self.st.coll.name)
  }
}

/// A document as the dict `Collection.get` returns.
fn doc_dict(py: Python<'_>, doc: Document) -> PyResult<Bound<'_, PyDict>> {
  let d = PyDict::new(py);
  d.set_item("id", from_id(py, &doc.id)?)?;
  match doc.vector {
    Some(v) => d.set_item("vector", PyArray1::from_vec(py, v))?,
    None => d.set_item("vector", py.None())?,
  }
  d.set_item("text", doc.text)?;
  d.set_item("payload", from_json(py, &doc.payload)?)?;
  Ok(d)
}

impl Drop for CollState {
  fn drop(&mut self) {
    if self.db.forked() {
      // Dropping would join the parent's (absent) worker thread.
      let h = self
        .handle
        .get_mut()
        .unwrap_or_else(|e| e.into_inner())
        .take();
      std::mem::forget(h);
    }
  }
}

/// A collection: documents with a vector, text fields and a JSON
/// payload, searchable by vector, text or both.
///
/// Get one from `Database.create_collection` or `Database.collection`.
/// Every method may be called from several threads at once; searches and
/// writes run without holding the GIL.
#[pyclass(module = "muninn_db", frozen)]
pub struct Collection {
  st: Arc<CollState>,
}

/// One search result.
#[pyclass(module = "muninn_db", frozen, get_all)]
pub struct Hit {
  /// The document id (`int` or `str`).
  id: Py<PyAny>,
  /// The final score, higher is better.
  score: f32,
  /// The vector similarity, if the vector part found the document.
  vector_score: Option<f32>,
  /// The BM25 score, if the text part found the document.
  text_score: Option<f32>,
  /// The stored payload, with `with_payload=True`.
  payload: Option<Py<PyAny>>,
}

#[pymethods]
impl Hit {
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let opt =
      |x: Option<f32>| x.map_or("None".to_string(), |v| format!("{v:?}"));
    let mut s = format!(
      "Hit(id={}, score={:?}, vector_score={}, text_score={}",
      self.id.bind(py).repr()?,
      self.score,
      opt(self.vector_score),
      opt(self.text_score),
    );
    if let Some(p) = &self.payload {
      s.push_str(&format!(", payload={}", p.bind(py).repr()?));
    }
    s.push(')');
    Ok(s)
  }

  /// The hit as a dict with the keys of the HTTP API's hits.
  fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", self.id.bind(py))?;
    d.set_item("score", self.score)?;
    d.set_item("vector_score", self.vector_score)?;
    d.set_item("text_score", self.text_score)?;
    if let Some(p) = &self.payload {
      d.set_item("payload", p.bind(py))?;
    }
    Ok(d)
  }
}

fn hits_list<'py>(
  py: Python<'py>,
  hits: Vec<SearchHit>,
) -> PyResult<Bound<'py, PyList>> {
  let out = PyList::empty(py);
  for h in hits {
    let payload = match &h.payload {
      Some(p) => Some(from_json(py, p)?.unbind()),
      None => None,
    };
    let hit = Hit {
      id: from_id(py, &h.id)?.unbind(),
      score: h.score,
      vector_score: h.vector_score,
      text_score: h.text_score,
      payload,
    };
    out.append(Bound::new(py, hit)?)?;
  }
  Ok(out)
}

/// One hit for `fuse`: a `Hit`, or a dict with `id`, `score` and
/// optionally `vector_score`, `text_score` and `payload`.
fn hit_in(obj: &Bound<'_, PyAny>) -> PyResult<SearchHit> {
  let py = obj.py();
  if let Ok(h) = obj.cast::<Hit>() {
    let h = h.get();
    let mut out = SearchHit::new(to_id(h.id.bind(py))?, h.score);
    out.vector_score = h.vector_score;
    out.text_score = h.text_score;
    if let Some(p) = &h.payload {
      out.payload = Some(to_json(p.bind(py), "payload")?);
    }
    return Ok(out);
  }
  let d = obj.cast::<PyDict>().map_err(|_| {
    type_error("hits must be muninn_db.Hit objects or dicts with id and score")
  })?;
  let get = |k: &str| d.get_item(k).ok().flatten().filter(|v| !v.is_none());
  let id = get("id").ok_or_else(|| invalid(py, "a hit needs an \"id\""))?;
  let score: f32 = get("score")
    .ok_or_else(|| invalid(py, "a hit needs a \"score\""))?
    .extract()
    .map_err(|_| type_error("a hit's score must be a number"))?;
  let mut out = SearchHit::new(to_id(&id)?, score);
  let opt = |k: &str| -> PyResult<Option<f32>> {
    get(k)
      .map(|v| v.extract())
      .transpose()
      .map_err(|_| type_error(format!("a hit's {k} must be a number")))
  };
  out.vector_score = opt("vector_score")?;
  out.text_score = opt("text_score")?;
  if let Some(p) = get("payload") {
    out.payload = Some(to_json(&p, "payload")?);
  }
  Ok(out)
}

/// `muninn_db.fuse` (and `Rrf.fuse`, `Weighted.fuse`): combines the hits
/// of a vector search and a text search like a hybrid search does.
#[pyfunction]
#[pyo3(signature = (vector_hits, text_hits, *, k=None, fusion=None))]
pub fn fuse<'py>(
  py: Python<'py>,
  vector_hits: &Bound<'py, PyAny>,
  text_hits: &Bound<'py, PyAny>,
  k: Option<&Bound<'py, PyAny>>,
  fusion: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
  let k = match k.filter(|k| !k.is_none()) {
    Some(k) => count(k, "k", 0, MAX_COUNT)?,
    None => 10,
  };
  let fusion = match fusion.filter(|f| !f.is_none()) {
    Some(f) => parse_fusion(f)?,
    None => Fusion::default(),
  };
  let list =
    |hits: &Bound<'py, PyAny>, what: &str| -> PyResult<Vec<SearchHit>> {
      let mut out = Vec::new();
      for h in hits
        .try_iter()
        .map_err(|_| type_error(format!("{what} must be a list of hits")))?
      {
        out.push(hit_in(&h?)?);
      }
      Ok(out)
    };
  let v = list(vector_hits, "vector_hits")?;
  let t = list(text_hits, "text_hits")?;
  let fused = py.detach(move || fusion.fuse(&v, &t, k));
  hits_list(py, fused)
}

/// `muninn_db.hybrid_candidates(k)`: how deep each side of a hybrid
/// search for `k` results searches by default, `max(4 k, 40)`.
#[pyfunction]
pub fn hybrid_candidates(k: usize) -> usize {
  Query::hybrid_candidates(k)
}

/// The statistics dict (the HTTP API's `stats` object).
pub fn stats_dict<'py>(
  py: Python<'py>,
  s: &CollectionStats,
) -> PyResult<Bound<'py, PyDict>> {
  let d = PyDict::new(py);
  d.set_item("live_docs", s.live_docs)?;
  d.set_item("deleted_docs", s.deleted_docs)?;
  d.set_item("memtable_docs", s.memtable_docs)?;
  d.set_item("pending_flushes", s.pending_flushes)?;
  let segs = PyList::empty(py);
  for g in &s.segments {
    let sd = PyDict::new(py);
    sd.set_item("id", g.id)?;
    sd.set_item("docs", g.docs)?;
    sd.set_item("deleted", g.deleted)?;
    sd.set_item("vector_index", g.vector_index)?;
    segs.append(sd)?;
  }
  d.set_item("segments", segs)?;
  d.set_item("last_lsn", s.last_lsn)?;
  d.set_item("durable_lsn", s.durable_lsn)?;
  d.set_item("checkpoint_lsn", s.checkpoint_lsn)?;
  d.set_item("mapped_bytes", s.mapped_bytes)?;
  d.set_item("resident_bytes", s.resident_bytes)?;
  d.set_item("locked_bytes", s.locked_bytes)?;
  Ok(d)
}

/// The `fusion` argument: `"rrf"`, `{"rrf": {"k": 60}}`,
/// `{"weighted": {"vector": w, "text": w}}`, or an object with a
/// `to_dict()` method returning one of those.
fn parse_fusion(obj: &Bound<'_, PyAny>) -> PyResult<Fusion> {
  let py = obj.py();
  let obj = if obj.hasattr("to_dict")? {
    obj.call_method0("to_dict")?
  } else {
    obj.clone()
  };
  let v = to_json(&obj, "fusion")?;
  let bad = || {
    invalid(
      py,
      "fusion must be \"rrf\", {\"rrf\": {\"k\": N}} or {\"weighted\": \
       {\"vector\": W, \"text\": W}}",
    )
  };
  if v.as_str() == Some("rrf") {
    return Ok(Fusion::default());
  }
  let o = v.as_object().ok_or_else(bad)?;
  let (name, p) = match o.iter().next() {
    Some(e) if o.len() == 1 => e,
    _ => return Err(bad()),
  };
  let p = p.as_object().ok_or_else(bad)?;
  let only = |keys: &[&str]| -> PyResult<()> {
    match p.keys().find(|k| !keys.contains(&k.as_str())) {
      Some(k) => Err(invalid(
        py,
        format!(
          "fusion.{name} has unknown key {k:?} (known: {})",
          keys.join(", ")
        ),
      )),
      None => Ok(()),
    }
  };
  match name.as_str() {
    "rrf" => {
      only(&["k"])?;
      let k = match p.get("k") {
        None => 60,
        Some(k) => {
          k.as_u64()
            .and_then(|k| u32::try_from(k).ok())
            .ok_or_else(|| {
              invalid(py, "fusion.rrf.k must be a non-negative integer")
            })?
        }
      };
      Ok(Fusion::Rrf { k })
    }
    "weighted" => {
      only(&["vector", "text"])?;
      let w = |key: &str| -> PyResult<f32> {
        let x = p.get(key).and_then(Value::as_f64).ok_or_else(|| {
          invalid(py, format!("fusion.weighted.{key} must be a number"))
        })? as f32;
        if !x.is_finite() || x < 0.0 {
          return Err(invalid(
            py,
            format!(
              "fusion.weighted.{key} must be a finite non-negative number"
            ),
          ));
        }
        Ok(x)
      };
      Ok(Fusion::Weighted {
        vector: w("vector")?,
        text: w("text")?,
      })
    }
    _ => Err(bad()),
  }
}

/// Largest `k`, `ef`, `rerank` and `candidates` accepted.
const MAX_COUNT: u64 = u32::MAX as u64;

/// The options shared by `search` and `search_batch`, applied to a
/// query.
struct QueryOpts {
  k: usize,
  filter: Option<Filter>,
  ids: Option<IdFilter>,
  fusion: Option<Fusion>,
  fields: Option<Vec<String>>,
  with_payload: bool,
  ef: Option<usize>,
  rerank: Option<usize>,
  candidates: Option<usize>,
  boost: Vec<(String, f32)>,
}

impl QueryOpts {
  #[allow(clippy::too_many_arguments)]
  fn parse(
    py: Python<'_>,
    k: Option<&Bound<'_, PyAny>>,
    filter: Option<&Bound<'_, PyAny>>,
    ids: Option<&Bound<'_, PyAny>>,
    fusion: Option<&Bound<'_, PyAny>>,
    fields: Option<&Bound<'_, PyAny>>,
    with_payload: bool,
    ef: Option<&Bound<'_, PyAny>>,
    rerank: Option<&Bound<'_, PyAny>>,
    candidates: Option<&Bound<'_, PyAny>>,
    boost: Option<&Bound<'_, PyAny>>,
  ) -> PyResult<Self> {
    let opt = |x: Option<&Bound<'_, PyAny>>, name: &str| {
      x.filter(|x| !x.is_none())
        .map(|x| count(x, name, 1, MAX_COUNT))
        .transpose()
    };
    let k = opt(k, "k")?.unwrap_or(10);
    let ef = opt(ef, "ef")?;
    let rerank = opt(rerank, "rerank")?;
    let candidates = opt(candidates, "candidates")?;
    let filter = match filter.filter(|f| !f.is_none()) {
      Some(f) => Some(
        Filter::from_json(&to_json(f, "filter")?)
          .map_err(|e| to_py(py, e.into()))?,
      ),
      None => None,
    };
    let ids = match ids.filter(|i| !i.is_none()) {
      Some(i) => Some(IdFilter::ids(to_ids(i)?)),
      None => None,
    };
    let fusion = match fusion.filter(|f| !f.is_none()) {
      Some(f) => Some(parse_fusion(f)?),
      None => None,
    };
    let fields = match fields.filter(|f| !f.is_none()) {
      Some(f) if f.is_instance_of::<PyString>() => Some(vec![f.extract()?]),
      Some(f) => {
        let v: Vec<String> = f.extract().map_err(|_| {
          type_error("fields must be a text field name or a list of them")
        })?;
        if v.is_empty() {
          return Err(invalid(
            py,
            "fields must name at least one text field (leave it out to \
             search all)",
          ));
        }
        Some(v)
      }
      None => None,
    };
    let mut boosts = Vec::new();
    if let Some(b) = boost.filter(|b| !b.is_none()) {
      let m = b.cast::<PyMapping>().map_err(|_| {
        type_error("boost must be a dict of text field name to weight")
      })?;
      for item in m.items()?.iter() {
        let (field, w): (String, f64) = item.extract().map_err(|_| {
          type_error("boost must map text field names (str) to numbers")
        })?;
        // Out of f32 range becomes infinite, which the engine refuses.
        boosts.push((field, w as f32));
      }
    }
    Ok(Self {
      k,
      filter,
      ids,
      fusion,
      fields,
      with_payload,
      ef,
      rerank,
      candidates,
      boost: boosts,
    })
  }

  fn apply(&self, mut q: Query) -> Query {
    q = q.k(self.k).with_payload(self.with_payload);
    if let Some(f) = &self.filter {
      q = q.filter(f.clone());
    }
    if let Some(i) = &self.ids {
      q = q.id_filter(i.clone());
    }
    if let Some(f) = self.fusion {
      q = q.fusion(f);
    }
    if let Some(f) = &self.fields {
      q = q.fields(f.iter().cloned());
    }
    if let Some(ef) = self.ef {
      q = q.ef(ef);
    }
    if let Some(n) = self.rerank {
      q = q.rerank(n);
    }
    if let Some(n) = self.candidates {
      q = q.candidates(n);
    }
    for (f, w) in &self.boost {
      q = q.boost(f.clone(), *w);
    }
    q
  }
}

/// The text of one document: a mapping of field name to `str`.
fn text_map(
  obj: &Bound<'_, PyAny>,
  out: &mut BTreeMap<String, String>,
) -> PyResult<()> {
  let m = obj
    .cast::<PyMapping>()
    .map_err(|_| type_error("text must be a dict of field name to str"))?;
  for item in m.items()?.iter() {
    let (k, v): (String, Bound<'_, PyAny>) = item.extract()?;
    if v.is_none() {
      continue;
    }
    let s = v
      .cast::<PyString>()
      .map_err(|_| type_error(format!("text field {k:?} must be a str")))?;
    out.insert(k, s.to_cow()?.into_owned());
  }
  Ok(())
}

/// A document from a dict with the keys `id`, `vector`, `text`,
/// `payload`.
fn document(obj: &Bound<'_, PyAny>) -> PyResult<Document> {
  let py = obj.py();
  let d = obj.cast::<PyDict>().map_err(|_| {
    type_error(format!(
      "a document must be a dict with keys id, vector, text, payload; got {}",
      obj
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_default()
    ))
  })?;
  let mut doc: Option<Document> = None;
  let (mut vector, mut text, mut payload) = (None, None, None);
  for (k, v) in d.iter() {
    let k = k
      .cast::<PyString>()
      .map_err(|_| type_error("document keys must be strings"))?;
    match &*k.to_cow()? {
      "id" => doc = Some(Document::new(to_id(&v)?)),
      "vector" => vector = Some(v),
      "text" => text = Some(v),
      "payload" => payload = Some(v),
      other => {
        return Err(invalid(
          py,
          format!(
            "document has unknown key {other:?} (known: id, vector, text, \
             payload)"
          ),
        ));
      }
    }
  }
  let mut doc = doc.ok_or_else(|| invalid(py, "a document needs an \"id\""))?;
  if let Some(v) = vector.filter(|v| !v.is_none()) {
    doc.vector = Some(to_vector(&v)?);
  }
  if let Some(t) = text.filter(|t| !t.is_none()) {
    text_map(&t, &mut doc.text)?;
  }
  if let Some(p) = payload {
    doc.payload = to_json(&p, "payload")?;
  }
  Ok(doc)
}

fn check_rows(
  py: Python<'_>,
  what: &str,
  got: usize,
  n: usize,
) -> PyResult<()> {
  if got != n {
    return Err(invalid(
      py,
      format!("{what} has {got} rows, but there are {n} ids"),
    ));
  }
  Ok(())
}

/// Documents from columns: `ids`, a `(n, dim)` matrix, texts as
/// `{field: [str, ...]}` or `[{field: str}, ...]`, payloads as a list.
fn columns(
  ids: &Bound<'_, PyAny>,
  vectors: Option<&Bound<'_, PyAny>>,
  texts: Option<&Bound<'_, PyAny>>,
  payloads: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<Document>> {
  let py = ids.py();
  let mut docs: Vec<Document> =
    to_ids(ids)?.into_iter().map(Document::new).collect();
  let n = docs.len();
  if let Some(v) = vectors.filter(|v| !v.is_none()) {
    with_matrix(v, "vectors", |rows, dim, data| {
      check_rows(py, "vectors", rows, n)?;
      for (d, row) in docs.iter_mut().zip(data.chunks_exact(dim.max(1))) {
        d.vector = Some(row.to_vec());
      }
      if dim == 0 {
        for d in &mut docs {
          d.vector = Some(Vec::new());
        }
      }
      Ok(())
    })?;
  }
  if let Some(t) = texts.filter(|t| !t.is_none()) {
    if let Ok(m) = t.cast::<PyMapping>() {
      for item in m.items()?.iter() {
        let (field, col): (String, Bound<'_, PyAny>) = item.extract()?;
        if col.is_instance_of::<PyString>() {
          return Err(type_error(format!(
            "texts[{field:?}] must be a list of str, one per id"
          )));
        }
        let col: Vec<Option<String>> = col.extract().map_err(|_| {
          type_error(format!(
            "texts[{field:?}] must be a list of str (or None), one per id"
          ))
        })?;
        check_rows(py, &format!("texts[{field:?}]"), col.len(), n)?;
        for (d, s) in docs.iter_mut().zip(col) {
          if let Some(s) = s {
            d.text.insert(field.clone(), s);
          }
        }
      }
    } else {
      let rows: Vec<Bound<'_, PyAny>> = t.extract().map_err(|_| {
        type_error(
          "texts must be {field: [str, ...]} or a list of {field: str}",
        )
      })?;
      check_rows(py, "texts", rows.len(), n)?;
      for (d, r) in docs.iter_mut().zip(rows) {
        if !r.is_none() {
          text_map(&r, &mut d.text)?;
        }
      }
    }
  }
  if let Some(p) = payloads.filter(|p| !p.is_none()) {
    let rows: Vec<Bound<'_, PyAny>> = p.extract().map_err(|_| {
      type_error("payloads must be a list with one payload (or None) per id")
    })?;
    check_rows(py, "payloads", rows.len(), n)?;
    for (d, r) in docs.iter_mut().zip(rows) {
      d.payload = to_json(&r, "payload")?;
    }
  }
  Ok(docs)
}

impl Collection {
  /// Wraps a registered handle.
  pub fn new(st: Arc<CollState>) -> Self {
    Self { st }
  }
}

#[pymethods]
impl Collection {
  /// The database this collection belongs to.
  #[getter]
  fn database(&self) -> Database {
    Database::from_state(self.st.db.clone())
  }

  /// The collection's name.
  #[getter]
  fn name(&self) -> &str {
    &self.st.name
  }

  /// The collection's schema, as a `muninn_db.Schema`.
  #[getter]
  fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let s = self.st.with(py, |c| Ok(c.schema().clone()))?;
    schema_obj(py, &s)
  }

  /// Adds or replaces documents; returns how many were written.
  ///
  /// Pass `documents` (dicts with `id`, `vector`, `text`, `payload`) or
  /// columns: `ids` plus any of `vectors` (a `(n, dim)` array), `texts`
  /// and `payloads`. The call is all-or-nothing unless `batch_size` is
  /// given, in which case every `batch_size` documents are one
  /// all-or-nothing batch.
  #[pyo3(signature = (
    documents=None, *, ids=None, vectors=None, texts=None, payloads=None,
    batch_size=None
  ))]
  #[allow(clippy::too_many_arguments)]
  fn upsert(
    &self,
    py: Python<'_>,
    documents: Option<&Bound<'_, PyAny>>,
    ids: Option<&Bound<'_, PyAny>>,
    vectors: Option<&Bound<'_, PyAny>>,
    texts: Option<&Bound<'_, PyAny>>,
    payloads: Option<&Bound<'_, PyAny>>,
    batch_size: Option<&Bound<'_, PyAny>>,
  ) -> PyResult<usize> {
    let batch_size = batch_size
      .filter(|b| !b.is_none())
      .map(|b| count(b, "batch_size", 1, u64::MAX))
      .transpose()?;
    let columnar = [ids, vectors, texts, payloads]
      .iter()
      .any(|x| x.is_some_and(|x| !x.is_none()));
    let docs = match (documents.filter(|d| !d.is_none()), columnar) {
      (Some(_), true) => {
        return Err(type_error(
          "pass either documents or columns (ids=, vectors=, texts=, \
           payloads=), not both",
        ));
      }
      (Some(d), false) if d.is_instance_of::<PyDict>() => vec![document(d)?],
      (Some(d), false) => {
        let mut docs = Vec::with_capacity(d.len().unwrap_or(0));
        for x in d.try_iter().map_err(|_| {
          type_error("documents must be a list of document dicts")
        })? {
          docs.push(document(&x?)?);
        }
        docs
      }
      (None, true) => {
        let ids = ids.filter(|i| !i.is_none()).ok_or_else(|| {
          type_error("columns need ids= (one id per document)")
        })?;
        columns(ids, vectors, texts, payloads)?
      }
      (None, false) => Vec::new(),
    };
    let n = docs.len();
    if n == 0 {
      return Ok(0);
    }
    let size = batch_size.unwrap_or(n);
    self.st.with_write(py, move |c| {
      for chunk in docs.chunks(size) {
        c.upsert(chunk)?;
      }
      Ok(n)
    })
  }

  /// Deletes documents by id (one id or an iterable of ids); returns how
  /// many of them existed. Unknown ids are ignored. All-or-nothing.
  fn delete(&self, py: Python<'_>, ids: &Bound<'_, PyAny>) -> PyResult<usize> {
    let ids = to_ids(ids)?;
    self.st.with_write(py, move |c| c.delete_counted(&ids))
  }

  /// The document with this id as a dict (`id`, `vector` as a float32
  /// numpy array or None, `text`, `payload`), or None.
  fn get<'py>(
    &self,
    py: Python<'py>,
    id: &Bound<'py, PyAny>,
  ) -> PyResult<Option<Bound<'py, PyDict>>> {
    let id = to_id(id)?;
    let Some(doc) = self.st.with(py, move |c| c.get(&id))? else {
      return Ok(None);
    };
    Ok(Some(doc_dict(py, doc)?))
  }

  /// Every live document (or every one whose payload matches `filter`)
  /// in the order they were written, as dicts like `get` returns. An
  /// iterator over one snapshot taken now: writes made while it runs are
  /// not seen, and they are not held up either. Documents are fetched a
  /// few hundred at a time without the GIL. With `cursor` (a scan's
  /// `cursor`), continues where that scan left off, on the current
  /// state: documents written after that position come, including ones
  /// replaced since (again, with their new content). None is skipped,
  /// but after a merge or `compact()` of the part the cursor points
  /// into, documents may come again, up to the whole merged part (after
  /// `compact()` possibly everything): deduplicate by id, or keep one
  /// scan (one snapshot) instead of resuming, if repeats matter. A scan
  /// keeps its snapshot (files and recent in-memory writes) until it
  /// ends, is closed or is garbage-collected.
  #[pyo3(signature = (filter=None, *, cursor=None))]
  fn scan(
    &self,
    py: Python<'_>,
    filter: Option<&Bound<'_, PyAny>>,
    cursor: Option<String>,
  ) -> PyResult<Scan> {
    let filter = match filter.filter(|f| !f.is_none()) {
      Some(f) => Some(
        Filter::from_json(&to_json(f, "filter")?)
          .map_err(|e| to_py(py, e.into()))?,
      ),
      None => None,
    };
    let cursor = match cursor.as_deref() {
      None | Some("") => None,
      Some(c) => {
        Some(c.parse::<ScanCursor>().map_err(|e| to_py(py, e.into()))?)
      }
    };
    let scan = self.st.with(py, |c| match &cursor {
      Some(cur) => c.scan_from(filter.as_ref(), cur),
      None => c.scan(filter.as_ref()),
    })?;
    let st = Arc::new(ScanState {
      coll: self.st.clone(),
      cursor: Mutex::new(scan.cursor()),
      inner: Mutex::new(Some(scan)),
      buf: Mutex::new(VecDeque::new()),
    });
    {
      let mut scans = self.st.scans.lock().unwrap_or_else(|e| e.into_inner());
      scans.retain(|w| w.strong_count() > 0);
      scans.push(Arc::downgrade(&st));
    }
    // A close() on another thread between taking the engine scan (without
    // the GIL) and registering it may already have released the
    // registered scans: close() marks the database closed before it does,
    // so this check after registering sees it, and the scan's snapshot
    // (which keeps the directory locked) is released here instead.
    if self.st.db.closed() {
      st.release();
      return Err(to_py(py, Failure::Closed));
    }
    Ok(Scan { st })
  }

  /// Deletes the documents `deletes` (ids) and adds or replaces
  /// `upserts` (document dicts) in one all-or-nothing batch: a search
  /// sees all of it or none of it, and after a crash all of it is there
  /// or none of it. The deletes come first, so an id in both ends up with
  /// its new document. Returns how many of `deletes` existed.
  #[pyo3(signature = (upserts=None, deletes=None))]
  fn write(
    &self,
    py: Python<'_>,
    upserts: Option<&Bound<'_, PyAny>>,
    deletes: Option<&Bound<'_, PyAny>>,
  ) -> PyResult<usize> {
    let docs = match upserts.filter(|d| !d.is_none()) {
      None => Vec::new(),
      Some(d) if d.is_instance_of::<PyDict>() => vec![document(d)?],
      Some(d) => {
        let mut docs = Vec::with_capacity(d.len().unwrap_or(0));
        for x in d
          .try_iter()
          .map_err(|_| type_error("upserts must be a list of document dicts"))?
        {
          docs.push(document(&x?)?);
        }
        docs
      }
    };
    let ids = match deletes.filter(|d| !d.is_none()) {
      None => Vec::new(),
      Some(d) => to_ids(d)?,
    };
    self
      .st
      .with_write(py, move |c| c.write_counted(&docs, &ids))
  }

  /// Searches by `vector`, by `text`, or by both (hybrid); returns up to
  /// `k` hits, best first. `mode` says how `text` alone is searched:
  /// "keyword" (the default), "semantic" or "hybrid".
  #[pyo3(signature = (
    vector=None, text=None, *, mode=None, k=None, filter=None, ids=None,
    fusion=None, fields=None, with_payload=false, ef=None, rerank=None,
    candidates=None, boost=None
  ))]
  #[allow(clippy::too_many_arguments)]
  fn search<'py>(
    &self,
    py: Python<'py>,
    vector: Option<&Bound<'py, PyAny>>,
    text: Option<String>,
    mode: Option<String>,
    k: Option<&Bound<'py, PyAny>>,
    filter: Option<&Bound<'py, PyAny>>,
    ids: Option<&Bound<'py, PyAny>>,
    fusion: Option<&Bound<'py, PyAny>>,
    fields: Option<&Bound<'py, PyAny>>,
    with_payload: bool,
    ef: Option<&Bound<'py, PyAny>>,
    rerank: Option<&Bound<'py, PyAny>>,
    candidates: Option<&Bound<'py, PyAny>>,
    boost: Option<&Bound<'py, PyAny>>,
  ) -> PyResult<Bound<'py, PyList>> {
    let vector = match vector.filter(|v| !v.is_none()) {
      Some(v) => Some(to_vector(v)?),
      None => None,
    };
    let q = match (vector, text, mode.as_deref()) {
      (Some(v), Some(t), None | Some("hybrid")) => Query::hybrid(v, t),
      (Some(v), None, None) => Query::vector(v),
      (None, Some(t), None | Some("keyword")) => Query::text(t),
      (None, Some(t), Some("semantic")) => Query::semantic(t),
      (None, Some(t), Some("hybrid")) => Query::hybrid_text(t),
      (None, None, _) => {
        return Err(invalid(py, "a search needs a vector, a text or both"));
      }
      (_, _, Some(m)) if !matches!(m, "keyword" | "semantic" | "hybrid") => {
        return Err(invalid(
          py,
          format!(
            "mode must be \"keyword\", \"semantic\" or \"hybrid\", got {m:?}"
          ),
        ));
      }
      (_, None, Some(_)) => {
        return Err(invalid(py, "mode needs a text"));
      }
      (Some(_), Some(_), Some(m)) => {
        return Err(invalid(
          py,
          format!(
            "mode {m:?} searches the text alone: leave out the vector (a \
             search with both is hybrid)"
          ),
        ));
      }
      (None, Some(_), Some(_)) => {
        return Err(invalid(py, "unknown mode"));
      }
    };
    let o = QueryOpts::parse(
      py,
      k,
      filter,
      ids,
      fusion,
      fields,
      with_payload,
      ef,
      rerank,
      candidates,
      boost,
    )?;
    let q = o.apply(q);
    let hits = self.st.with(py, move |c| c.search(&q))?;
    hits_list(py, hits)
  }

  /// Runs one vector search per row of `vectors` (a `(n, dim)` array) in
  /// parallel; returns one list of hits per row.
  #[pyo3(signature = (
    vectors, *, k=None, filter=None, ids=None, with_payload=false, ef=None,
    rerank=None
  ))]
  #[allow(clippy::too_many_arguments)]
  fn search_batch<'py>(
    &self,
    py: Python<'py>,
    vectors: &Bound<'py, PyAny>,
    k: Option<&Bound<'py, PyAny>>,
    filter: Option<&Bound<'py, PyAny>>,
    ids: Option<&Bound<'py, PyAny>>,
    with_payload: bool,
    ef: Option<&Bound<'py, PyAny>>,
    rerank: Option<&Bound<'py, PyAny>>,
  ) -> PyResult<Bound<'py, PyList>> {
    let o = QueryOpts::parse(
      py,
      k,
      filter,
      ids,
      None,
      None,
      with_payload,
      ef,
      rerank,
      None,
      None,
    )?;
    // The queries are built (their vectors copied out of the array)
    // while attached, so other threads cannot change the array while the
    // searches read it.
    let queries = with_matrix(vectors, "vectors", |rows, dim, d| {
      if dim == 0 {
        // Each fails with the collection's dimension in the message.
        return Ok(
          (0..rows)
            .map(|_| o.apply(Query::vector(Vec::new())))
            .collect(),
        );
      }
      Ok(
        d.chunks_exact(dim)
          .map(|row| o.apply(Query::vector(row.to_vec())))
          .collect::<Vec<_>>(),
      )
    })?;
    let all = self.st.with(py, move |c| {
      queries
        .par_iter()
        .map(|q| c.search(q))
        .collect::<muninn::Result<Vec<_>>>()
    })?;
    let out = PyList::empty(py);
    for hits in all {
      out.append(hits_list(py, hits)?)?;
    }
    Ok(out)
  }

  /// Benchmark helper, not part of the stable API: runs one vector
  /// search per row of `vectors` one after the other in a Rust loop
  /// (building each query as a Rust caller would) and returns the
  /// elapsed seconds. Comparing it with a Python loop over `search`
  /// measures what the Python layer adds per query.
  #[pyo3(signature = (vectors, *, k=10, ef=None))]
  fn _search_loop(
    &self,
    py: Python<'_>,
    vectors: &Bound<'_, PyAny>,
    k: usize,
    ef: Option<usize>,
  ) -> PyResult<f64> {
    let (dim, data) =
      with_matrix(vectors, "vectors", |_, dim, d| Ok((dim, d.to_vec())))?;
    self.st.with(py, move |c| {
      let t = std::time::Instant::now();
      for row in data.chunks_exact(dim.max(1)) {
        let mut q = Query::vector(row.to_vec()).k(k);
        if let Some(ef) = ef {
          q = q.ef(ef);
        }
        std::hint::black_box(c.search(&q)?);
      }
      Ok(t.elapsed().as_secs_f64())
    })
  }

  /// Writes the documents held in memory to disk and shortens the
  /// write-ahead log. Not needed for durability.
  fn flush(&self, py: Python<'_>) -> PyResult<()> {
    self.st.with_write(py, |c| c.flush())
  }

  /// Flushes, then merges all on-disk parts into one, removing deleted
  /// and replaced documents for good.
  fn compact(&self, py: Python<'_>) -> PyResult<()> {
    self.st.with_write(py, |c| c.compact())
  }

  /// Sizes and counters, as a dict (the HTTP API's `stats` object).
  fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let s = self.st.with(py, |c| c.stats())?;
    stats_dict(py, &s)
  }

  /// The number of documents that can be found. Cheap: unlike
  /// `stats()`, it does not measure how much of the collection is in RAM.
  fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
    let s = self.st.with(py, |c| c.stats_without_residency())?;
    Ok(usize::try_from(s.live_docs).unwrap_or(usize::MAX))
  }

  /// Whether the collection holds any document that can be found (as
  /// `len(c) > 0`, without measuring residency).
  fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
    let s = self.st.with(py, |c| c.stats_without_residency())?;
    Ok(s.live_docs > 0)
  }

  fn __repr__(&self) -> String {
    format!("<muninn_db.Collection {:?}>", self.st.name)
  }
}
