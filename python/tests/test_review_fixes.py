"""Regression tests for defects found in review: strided and unaligned
numpy input, bytes as ids, argument validation, fork safety, and
`closed` blocking while close() waits."""

import gc
import multiprocessing
import queue
import sys
import threading
import time

import numpy as np
import pytest

import muninn_db
from muninn_db import (
  Database,
  DatabaseClosedError,
  DatabaseLockedError,
  ForkedProcessError,
  InvalidArgumentError,
)

def flat(db, dim=4, name="c"):
  return db.create_collection(name, {
    "vector": {"dim": dim, "metric": "l2", "index": "flat"},
  })

# ---- strided and unaligned numpy input ------------------------------------

@pytest.mark.parametrize("dtype", ["<i8", "<u8"])
def test_strided_id_arrays_are_read_correctly(db, dtype):
  # A field of a structured array: stride 12, not a multiple of 8, and
  # not 8-byte aligned.
  c = flat(db)
  c.upsert(ids=range(20), vectors=np.ones((20, 4), np.float32))
  rec = np.zeros(4, dtype=[("id", dtype), ("x", "<f4")])
  rec["id"] = [10, 11, 12, 13]
  hits = c.search([1, 1, 1, 1], k=10, ids=rec["id"])
  assert sorted(h.id for h in hits) == [10, 11, 12, 13]
  assert c.delete(rec["id"]) == 4
  assert sorted(i for i in range(20) if c.get(i) is None) == [
    10, 11, 12, 13]
  # Every other element of a plain array.
  c.upsert(ids=np.arange(100, 110, dtype=dtype)[::2],
           vectors=np.ones((5, 4), np.float32))
  assert [i for i in range(100, 110) if c.get(i)] == [100, 102, 104, 106,
                                                        108]

def test_strided_vector_field_is_read_correctly(db):
  c = flat(db, dim=3)
  rec = np.zeros(3, dtype=[("flag", "<u2"), ("x", "<f4")])
  rec["x"] = [1.0, 2.0, 3.0]
  c.upsert([{"id": 1, "vector": rec["x"]}])
  np.testing.assert_array_equal(c.get(1)["vector"], [1.0, 2.0, 3.0])
  assert c.search(rec["x"], k=1)[0].id == 1

def unaligned(shape, start=1):
  n = int(np.prod(shape))
  values = np.arange(start, start + n, dtype=np.float32)
  buf = bytearray(b"\0" + values.tobytes())
  a = np.ndarray(shape, np.float32, buffer=buf, offset=1)
  assert not a.flags.aligned and a.flags.c_contiguous
  return a

def test_unaligned_arrays_are_copied(db):
  c = flat(db)
  v = unaligned((4,))
  c.upsert([{"id": 1, "vector": v}])
  np.testing.assert_array_equal(c.get(1)["vector"], [1, 2, 3, 4])
  m = unaligned((2, 4), start=11)
  c.upsert(ids=[2, 3], vectors=m)
  np.testing.assert_array_equal(c.get(3)["vector"], [15, 16, 17, 18])
  assert c.search(v, k=1)[0].id == 1
  assert [r[0].id for r in c.search_batch(m, k=1)] == [2, 3]

def test_bytes_are_not_ids_or_vectors(db):
  c = flat(db)
  c.upsert(ids=range(3), vectors=np.ones((3, 4), np.float32))
  for bad in [b"\x00\x01", bytearray(b"\x02"), memoryview(b"\x00")]:
    with pytest.raises(TypeError, match="bytes"):
      c.delete(bad)
    with pytest.raises(TypeError, match="bytes"):
      c.search([1, 1, 1, 1], ids=bad)
  assert len(c) == 3
  for bad in [b"\x00\x00\x80?" * 4, bytearray(16)]:
    with pytest.raises(TypeError):
      c.search(bad)
    with pytest.raises(TypeError):
      c.search_batch([bad])

@pytest.mark.parametrize("bad", [
  1.0,
  np.float32(1.0),
  np.array(1.0, np.float32),
  ["1", "2", "3", "4"],
  [True, False, True, False],
  [1, True, 0, 0],
  np.array([True, False, True, False]),
  np.array(["1", "2", "3", "4"]),
  [complex(1, 0), 0, 0, 0],
])
def test_non_numeric_vectors_are_refused(db, bad):
  c = flat(db)
  with pytest.raises((TypeError, InvalidArgumentError)):
    c.search(bad, k=1)
  with pytest.raises((TypeError, InvalidArgumentError)):
    c.upsert([{"id": 1, "vector": bad}])
  assert len(c) == 0

def test_non_numeric_matrices_are_refused(db):
  c = flat(db)
  for bad in [np.ones((2, 4), bool), [["1"] * 4] * 2, np.float32(1)]:
    with pytest.raises((TypeError, InvalidArgumentError)):
      c.upsert(ids=[1, 2], vectors=bad)
    with pytest.raises((TypeError, InvalidArgumentError)):
      c.search_batch(bad)

# ---- argument validation --------------------------------------------------

@pytest.mark.parametrize("kw", [
  dict(k=0), dict(k=-1), dict(k=2**63), dict(k=2**64),
  dict(ef=-1), dict(ef=0), dict(rerank=-1), dict(candidates=-3),
  dict(ef=2**64),
])
def test_out_of_range_numbers_are_invalid_arguments(db, kw):
  c = flat(db)
  c.upsert(ids=[1], vectors=np.ones((1, 4), np.float32))
  with pytest.raises(InvalidArgumentError):
    c.search([1, 1, 1, 1], **kw)

@pytest.mark.parametrize("kw", [dict(k=True), dict(k=1.5), dict(ef="64"),
                                dict(ef=False)])
def test_wrong_number_types_are_type_errors(db, kw):
  c = flat(db)
  with pytest.raises(TypeError):
    c.search([1, 1, 1, 1], **kw)

def test_batch_size_validation(db):
  c = flat(db)
  with pytest.raises(InvalidArgumentError):
    c.upsert(ids=[1], vectors=np.ones((1, 4)), batch_size=-1)
  with pytest.raises(TypeError):
    c.upsert(ids=[1], vectors=np.ones((1, 4)), batch_size=True)

@pytest.mark.parametrize("kw", [
  dict(memtable_max_docs=-1),
  dict(merge_idle_delay_ms=-5),
  dict(sync_interval_ms=-1),
  dict(wal_segment_size=0),
  dict(wal_segment_size=1),
  dict(memtable_max_bytes=2**64),
])
def test_bad_option_values_are_invalid_arguments(tmp_path, kw):
  with pytest.raises(InvalidArgumentError):
    Database.open(tmp_path, **kw)

def test_wrong_option_types_are_type_errors(tmp_path):
  with pytest.raises(TypeError):
    Database.open(tmp_path, memtable_max_docs=True)
  with pytest.raises(TypeError):
    Database.open(tmp_path, auto_compact="yes")

# ---- lifetimes ------------------------------------------------------------

def test_collection_keeps_its_database(tmp_path):
  db = Database.open(tmp_path)
  c = flat(db)
  c.upsert(ids=[1], vectors=np.ones((1, 4), np.float32))
  del db
  gc.collect()
  assert len(c) == 1
  with pytest.raises(DatabaseLockedError):
    Database.open(tmp_path)
  # The database is still reachable, so it can be closed.
  c.database.close()
  with pytest.raises(DatabaseClosedError):
    c.search([1, 1, 1, 1])
  Database.open(tmp_path).close()

def test_closed_and_repr_do_not_wait_for_close(tmp_path):
  # close() waits for a long compact; asking whether the database is
  # closed must not wait with it (holding the GIL, which would also stop
  # every other Python thread).
  db = Database.open(tmp_path, durability="none", hnsw_min_docs=1000,
                     auto_compact=False)
  c = db.create_collection("h", {"vector": {"dim": 32, "metric": "l2"}})
  rng = np.random.default_rng(2)
  c.upsert(ids=range(30_000), vectors=rng.random((30_000, 32), np.float32),
           batch_size=10_000)
  compact = threading.Thread(target=c.compact)
  compact.start()
  time.sleep(0.05)
  closer = threading.Thread(target=db.close)
  closer.start()
  time.sleep(0.05)
  t = time.perf_counter()
  closed, text = db.closed, repr(db)
  took = time.perf_counter() - t
  still_compacting = compact.is_alive()
  # New calls fail at once instead of queueing behind close().
  t = time.perf_counter()
  with pytest.raises(DatabaseClosedError):
    db.list_collections()
  took_call = time.perf_counter() - t
  compact.join()
  closer.join()
  assert still_compacting, "compact finished too early to tell"
  assert closed and "closed" in text
  assert took < 0.1, took
  assert took_call < 0.1, took_call

# ---- fork -----------------------------------------------------------------

def _child_calls(db, c, out):
  v = np.ones((2, 4), np.float32)
  calls = {
    "search": lambda: c.search([1, 1, 1, 1]),
    "search_batch": lambda: c.search_batch(v),
    "upsert": lambda: c.upsert(ids=[1000], vectors=v[:1]),
    "delete": lambda: c.delete([1]),
    "get": lambda: c.get(1),
    "flush": c.flush,
    "stats": c.stats,
    "list_collections": db.list_collections,
    "collection": lambda: db.collection("c"),
  }
  res = {}
  for name, fn in calls.items():
    try:
      fn()
      res[name] = "returned"
    except ForkedProcessError as e:
      res[name] = "forked" if "fork" in str(e) else str(e)
    except Exception as e:  # reported to the parent
      res[name] = repr(e)
  res["closed"] = db.closed
  try:
    db.close()  # must neither raise nor touch the parent's state
    res["close"] = "ok"
  except Exception as e:
    res["close"] = repr(e)
  out.put(res)

def _child_drops(holder, out):
  # The only references: dropping them runs the destructors in the
  # child, which must not join the parent's threads.
  holder.clear()
  gc.collect()
  out.put("dropped")

@pytest.mark.skipif(sys.platform != "linux", reason="fork start method")
def test_forked_child_cannot_use_the_parents_database(tmp_path):
  ctx = multiprocessing.get_context("fork")
  db = Database.open(tmp_path / "a", durability="each")
  c = flat(db)
  c.upsert(ids=range(10), vectors=np.ones((10, 4), np.float32))
  c.search_batch(np.ones((4, 4), np.float32))  # thread pool started
  out = ctx.Queue()
  p = ctx.Process(target=_child_calls, args=(db, c, out))
  p.start()
  try:
    res = out.get(timeout=60)
  except queue.Empty:
    res = "child hung"
  finally:
    p.join(5)
    if p.is_alive():
      p.kill()
  assert isinstance(res, dict), res
  expect = {k: "forked" for k in res if k not in ("closed", "close")}
  assert {k: v for k, v in res.items() if k in expect} == expect
  assert res["close"] == "ok"
  # The parent is unaffected, also after the child closed its copy.
  assert not db.closed
  c.upsert(ids=[2000], vectors=np.ones((1, 4), np.float32))
  c.flush()
  db.close()
  with Database.open(tmp_path / "a") as db2:
    c2 = db2.collection("c")
    assert len(c2) == 11
    assert c2.get(1000) is None and c2.get(2000) is not None

  holder = [Database.open(tmp_path / "b", durability="none")]
  holder.append(flat(holder[0]))
  holder[1].upsert(ids=[1], vectors=np.ones((1, 4), np.float32))
  p = ctx.Process(target=_child_drops, args=(holder, out))
  p.start()
  try:
    res = out.get(timeout=60)
  except queue.Empty:
    res = "child hung"
  finally:
    p.join(10)
    if p.is_alive():
      p.kill()
  assert res == "dropped" and p.exitcode == 0, (res, p.exitcode)
  assert len(holder[1]) == 1
  holder[0].close()
