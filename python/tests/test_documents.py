"""Writing, reading and deleting documents."""

import math

import numpy as np
import pytest

from muninn_db import InvalidArgumentError

def unit(v):
  v = np.asarray(v, dtype=np.float32)
  return v / np.linalg.norm(v)

def test_upsert_documents_and_get(docs):
  n = docs.upsert([
    {"id": 1, "vector": [1, 0, 0, 0], "text": {"title": "hello"},
     "payload": {"lang": "en", "nested": {"a": [1, 2.5, None, True]}}},
    {"id": "two", "vector": np.array([0, 2, 0, 0], dtype=np.float32)},
  ])
  assert n == 2
  assert len(docs) == 2
  d = docs.get(1)
  assert d["id"] == 1
  assert d["vector"].dtype == np.float32
  np.testing.assert_allclose(d["vector"], [1, 0, 0, 0])
  assert d["text"] == {"title": "hello"}
  assert d["payload"] == {"lang": "en", "nested": {"a": [1, 2.5, None, True]}}
  d = docs.get("two")
  # Cosine collections store normalised vectors.
  np.testing.assert_allclose(d["vector"], [0, 1, 0, 0])
  assert d["text"] == {} and d["payload"] is None
  assert docs.get(3) is None
  assert docs.get("1") is None  # numeric and string ids are separate

def test_single_document_dict(docs):
  assert docs.upsert({"id": 5, "vector": [1, 1, 1, 1]}) == 1
  assert docs.get(5)["id"] == 5

def test_upsert_replaces(docs):
  docs.upsert([{"id": 1, "vector": [1, 0, 0, 0], "payload": {"v": 1}}])
  docs.upsert([{"id": 1, "vector": [0, 1, 0, 0], "payload": {"v": 2}}])
  assert len(docs) == 1
  assert docs.get(1)["payload"] == {"v": 2}
  assert docs.stats()["deleted_docs"] == 1

def test_empty_upsert(docs):
  assert docs.upsert([]) == 0
  assert docs.upsert() == 0
  assert docs.upsert(ids=[], vectors=np.zeros((0, 4), np.float32)) == 0

def test_columnar_upsert(docs):
  n = 50
  vectors = np.random.default_rng(1).random((n, 4), dtype=np.float32)
  ids = np.arange(n, dtype=np.int64)
  titles = [f"title {i}" for i in range(n)]
  payloads = [{"year": 2000 + i} if i % 2 else None for i in range(n)]
  assert docs.upsert(ids=ids, vectors=vectors, texts={"title": titles},
                     payloads=payloads) == n
  assert len(docs) == n
  for i in (0, 1, 49):
    d = docs.get(i)
    np.testing.assert_allclose(d["vector"], unit(vectors[i]), rtol=1e-6)
    assert d["text"] == {"title": f"title {i}"}
    assert d["payload"] == payloads[i]

def test_columnar_texts_as_rows_and_none(docs):
  docs.upsert(ids=["a", "b", "c"], vectors=np.ones((3, 4)),
              texts=[{"title": "x", "body": "y"}, None, {"body": "z"}])
  assert docs.get("a")["text"] == {"title": "x", "body": "y"}
  assert docs.get("b")["text"] == {}
  assert docs.get("c")["text"] == {"body": "z"}
  docs.upsert(ids=[1, 2], vectors=np.ones((2, 4)),
              texts={"title": ["only one", None]})
  assert docs.get(2)["text"] == {}

@pytest.mark.parametrize("make", [
  lambda v: v.astype(np.float64),           # converted
  lambda v: np.asfortranarray(v),          # not C-contiguous
  lambda v: np.repeat(v, 2, axis=1)[:, ::2],  # strided view
  lambda v: v.tolist(),                     # plain lists
  lambda v: v.astype(np.float16),
])
def test_vector_inputs_are_converted(docs, make):
  v = np.random.default_rng(2).random((6, 4), dtype=np.float32)
  docs.upsert(ids=range(6), vectors=make(v))
  for i in range(6):
    np.testing.assert_allclose(docs.get(i)["vector"], unit(v[i]),
                               rtol=2e-3)

def test_float32_matrix_is_read_in_place(docs):
  # A read-only float32 array works: it is only read.
  v = np.random.default_rng(3).random((4, 4), dtype=np.float32)
  v.setflags(write=False)
  docs.upsert(ids=range(4), vectors=v)
  np.testing.assert_allclose(docs.get(3)["vector"], unit(v[3]), rtol=1e-6)

def test_id_inputs(docs):
  vec = np.ones((3, 4), np.float32)
  docs.upsert(ids=np.array([7, 8, 9], dtype=np.uint64), vectors=vec)
  docs.upsert(ids=[np.int32(10), np.int64(11), 2**64 - 1], vectors=vec)
  docs.upsert(ids=("x", "y", ""), vectors=vec)
  for i in [7, 8, 9, 10, 11, 2**64 - 1, "x", "y", ""]:
    assert docs.get(i) is not None, i
  assert isinstance(docs.get(np.int64(7))["id"], int)

@pytest.mark.parametrize("bad, exc", [
  (-1, InvalidArgumentError),
  (2**64, InvalidArgumentError),
  (1.5, TypeError),
  (True, TypeError),
  (None, TypeError),
  (b"bytes", TypeError),
])
def test_bad_ids(docs, bad, exc):
  with pytest.raises(exc):
    docs.upsert([{"id": bad, "vector": [1, 0, 0, 0]}])
  with pytest.raises(exc):
    docs.get(bad)
  assert len(docs) == 0

def test_negative_numpy_ids(docs):
  with pytest.raises(InvalidArgumentError, match="-3"):
    docs.upsert(ids=np.array([1, -3]), vectors=np.ones((2, 4)))
  assert len(docs) == 0

def test_batch_is_all_or_nothing(docs):
  with pytest.raises(InvalidArgumentError, match="dimensions"):
    docs.upsert([{"id": 1, "vector": [1, 0, 0, 0]},
                 {"id": 2, "vector": [1, 0, 0]}])
  with pytest.raises(InvalidArgumentError, match="does not declare"):
    docs.upsert([{"id": 1, "vector": [1, 0, 0, 0]},
                 {"id": 2, "vector": [1, 0, 0, 0], "text": {"nope": "x"}}])
  assert len(docs) == 0

def test_batch_size_splits_into_batches(docs):
  vec = np.ones((10, 4), np.float32)
  assert docs.upsert(ids=range(10), vectors=vec, batch_size=3) == 10
  assert len(docs) == 10
  # Four batches: four log records.
  assert docs.stats()["last_lsn"] == 4
  with pytest.raises(InvalidArgumentError, match="batch_size"):
    docs.upsert(ids=[1], vectors=vec[:1], batch_size=0)

def test_document_errors(docs):
  with pytest.raises(InvalidArgumentError, match="unknown key \"vec\""):
    docs.upsert([{"id": 1, "vec": [1, 0, 0, 0]}])
  with pytest.raises(InvalidArgumentError, match="needs an \"id\""):
    docs.upsert([{"vector": [1, 0, 0, 0]}])
  with pytest.raises(TypeError, match="must be a dict"):
    docs.upsert([[1, 0, 0, 0]])
  with pytest.raises(TypeError, match="text must be a dict"):
    docs.upsert([{"id": 1, "vector": [1, 0, 0, 0], "text": "hello"}])
  with pytest.raises(TypeError, match="must be a str"):
    docs.upsert([{"id": 1, "vector": [1, 0, 0, 0], "text": {"title": 5}}])
  with pytest.raises(InvalidArgumentError, match="needs a vector|vector"):
    docs.upsert([{"id": 1}])
  with pytest.raises(InvalidArgumentError):
    docs.upsert([{"id": 1, "vector": [[1, 0], [0, 0]]}])
  with pytest.raises(TypeError):
    docs.upsert([{"id": 1, "vector": ["a", "b", "c", "d"]}])

def test_column_errors(docs):
  vec = np.ones((2, 4), np.float32)
  with pytest.raises(TypeError, match="not both"):
    docs.upsert([{"id": 1}], ids=[1])
  with pytest.raises(TypeError, match="ids="):
    docs.upsert(vectors=vec)
  with pytest.raises(InvalidArgumentError, match="vectors has 2 rows"):
    docs.upsert(ids=[1, 2, 3], vectors=vec)
  with pytest.raises(InvalidArgumentError, match="2-D"):
    docs.upsert(ids=[1, 2], vectors=np.ones(8))
  with pytest.raises(InvalidArgumentError, match="payloads has 1 rows"):
    docs.upsert(ids=[1, 2], vectors=vec, payloads=[None])
  with pytest.raises(InvalidArgumentError, match="texts\\[\"title\"\\]"):
    docs.upsert(ids=[1, 2], vectors=vec, texts={"title": ["a"]})
  with pytest.raises(TypeError, match="list of str"):
    docs.upsert(ids=[1, 2], vectors=vec, texts={"title": "ab"})
  with pytest.raises(InvalidArgumentError, match="dimensions"):
    docs.upsert(ids=[1, 2], vectors=np.ones((2, 3)))
  assert len(docs) == 0

def test_payload_values(docs):
  payload = {
    "s": "ünïcödé ✓",
    "i": -(2**63),
    "u": 2**64 - 1,
    "f": 0.1,
    "b": False,
    "n": None,
    "l": [1, [2, [3]]],
    "t": (1, 2),
    "np_int": np.int64(7),
    "np_float": np.float32(0.5),
    "np_bool": np.bool_(True),
    "np_array": np.array([[1, 2], [3, 4]]),
  }
  docs.upsert([{"id": 1, "vector": [1, 0, 0, 0], "payload": payload}])
  got = docs.get(1)["payload"]
  assert got == {
    "s": "ünïcödé ✓", "i": -(2**63), "u": 2**64 - 1, "f": 0.1, "b": False,
    "n": None, "l": [1, [2, [3]]], "t": [1, 2], "np_int": 7,
    "np_float": 0.5, "np_bool": True, "np_array": [[1, 2], [3, 4]],
  }
  assert type(got["b"]) is bool and type(got["np_int"]) is int
  # Any JSON value can be a payload, not only objects.
  docs.upsert([{"id": 2, "vector": [1, 0, 0, 0], "payload": [1, "a"]}])
  assert docs.get(2)["payload"] == [1, "a"]

@pytest.mark.parametrize("bad, exc, message", [
  ({"x": math.nan}, InvalidArgumentError, "not a finite number"),
  ({"x": math.inf}, InvalidArgumentError, "not a finite number"),
  ({"x": 2**64}, InvalidArgumentError, "outside the range"),
  ({1: "x"}, TypeError, "keys must be strings"),
  ({"x": object()}, TypeError, "cannot be stored as JSON"),
  ({"x": {1, 2}}, TypeError, "cannot be stored as JSON"),
  ({"x": b"raw"}, TypeError, "bytes cannot be stored"),
  ({"x": bytearray(b"raw")}, TypeError, "bytes cannot be stored"),
])
def test_bad_payloads(docs, bad, exc, message):
  with pytest.raises(exc, match=message):
    docs.upsert([{"id": 1, "vector": [1, 0, 0, 0], "payload": bad}])
  assert len(docs) == 0

def test_payload_depth_limit(docs):
  deep = 1
  for i in range(100):
    deep = [deep] if i % 2 else {"a": deep}
  docs.upsert([{"id": 1, "vector": [1, 0, 0, 0], "payload": deep}])
  assert docs.get(1)["payload"] == deep
  with pytest.raises(InvalidArgumentError, match="nested more than 100"):
    docs.upsert([{"id": 2, "vector": [1, 0, 0, 0], "payload": [deep]}])
  cyclic = []
  cyclic.append(cyclic)
  with pytest.raises(InvalidArgumentError, match="nested"):
    docs.upsert([{"id": 3, "vector": [1, 0, 0, 0], "payload": cyclic}])

def test_delete(docs):
  docs.upsert(ids=[1, 2, 3, "a"], vectors=np.ones((4, 4)))
  assert docs.delete([1, 1, 99]) == 1
  assert docs.delete("a") == 1
  assert docs.delete(2) == 1
  assert docs.delete(np.array([3, 4])) == 1
  assert docs.delete([]) == 0
  assert len(docs) == 0
  with pytest.raises(TypeError):
    docs.delete(1.5)
  with pytest.raises(TypeError):
    docs.delete(None)

def test_text_only_collection(db):
  t = db.create_collection("t", {"text_fields": ["body"]})
  t.upsert([{"id": 1, "text": {"body": "only words"}}])
  assert t.get(1)["vector"] is None
  with pytest.raises(InvalidArgumentError, match="vector"):
    t.upsert([{"id": 2, "vector": [1.0], "text": {"body": "x"}}])
