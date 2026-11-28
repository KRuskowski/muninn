"""Thread safety and running without the GIL."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import muninn_db
from muninn_db import DatabaseClosedError

DIM = 32

def make(db, name="c", index="flat"):
  return db.create_collection(name, {
    "vector": {"dim": DIM, "metric": "l2", "index": index},
    "text_fields": ["t"],
  })

def test_concurrent_writers_and_readers(db):
  c = make(db)
  rng = np.random.default_rng(0)
  per, writers = 200, 8
  data = rng.random((per * writers, DIM), dtype=np.float32)
  errors = []
  stop = threading.Event()

  def write(w):
    for i in range(w * per, (w + 1) * per, 20):
      c.upsert(ids=range(i, i + 20), vectors=data[i:i + 20],
               texts={"t": [f"w{w}"] * 20})

  def read():
    try:
      while not stop.is_set():
        for h in c.search(data[0], k=5):
          assert 0 <= h.id < per * writers
        c.search(text="w1 w2", k=5)
        c.get(0)
        c.stats()
    except Exception as e:  # pragma: no cover - reported below
      errors.append(e)

  readers = [threading.Thread(target=read) for _ in range(4)]
  for r in readers:
    r.start()
  with ThreadPoolExecutor(writers) as ex:
    list(ex.map(write, range(writers)))
  stop.set()
  for r in readers:
    r.join()
  assert not errors, errors
  assert len(c) == per * writers
  for i in (0, 777, per * writers - 1):
    np.testing.assert_allclose(c.get(i)["vector"], data[i])
  # Every write is found.
  hits = c.search_batch(data[::97], k=1)
  assert [h[0].id for h in hits] == list(range(0, per * writers, 97))

def test_concurrent_searches_match_serial(db):
  c = make(db)
  rng = np.random.default_rng(1)
  c.upsert(ids=range(3000), vectors=rng.random((3000, DIM), np.float32))
  q = rng.random((64, DIM), np.float32)
  serial = [[h.id for h in c.search(x, k=10)] for x in q]
  with ThreadPoolExecutor(8) as ex:
    par = list(ex.map(lambda x: [h.id for h in c.search(x, k=10)], q))
  assert par == serial

# A stretch longer than this in which a thread made no progress counts
# as blocked. Far above scheduler and timer granularity (about 16 ms on
# Windows) and the interpreter's 5 ms thread switch interval.
BLOCKED = 0.1

def _blocked_time(op):
  """Runs `op` in another thread while this thread loops; returns (how
  long `op` took, how much of that time this thread was blocked in
  stretches longer than BLOCKED).

  This thread takes its first timestamp before it lets the other thread
  start `op`, so a stretch in which it never got to run covers the
  whole call and is counted, whenever it began."""
  span = {}
  go = threading.Event()

  def run():
    go.wait()
    span["start"] = time.perf_counter()
    op()
    span["end"] = time.perf_counter()

  t = threading.Thread(target=run)
  t.start()
  gaps = []  # (start, end) of every stretch longer than BLOCKED / 10
  last = time.perf_counter()
  go.set()
  while t.is_alive():
    now = time.perf_counter()
    if now - last > BLOCKED / 10:
      gaps.append((last, now))
    last = now
  gaps.append((last, time.perf_counter()))
  t.join()
  start, end = span["start"], span["end"]
  blocked = 0.0
  for a, b in gaps:
    a, b = max(a, start), min(b, end)
    if b - a > BLOCKED:
      blocked += b - a
  return end - start, blocked

def test_engine_calls_release_the_gil(tmp_path):
  # While a long engine call runs in another thread, this thread keeps
  # running Python code. Holding the GIL through the call would block it
  # for the whole call. Every engine call goes through the same detached
  # wrapper; a parallel batch search is the one whose length is easy to
  # scale.
  with muninn_db.Database.open(tmp_path, durability="none") as db:
    dim = 64
    c = db.create_collection("c", {
      "vector": {"dim": dim, "metric": "l2", "index": "flat"},
    })
    rng = np.random.default_rng(2)
    n = 50_000
    c.upsert(ids=range(n), vectors=rng.random((n, dim), np.float32))
    # Scale the batch until the call takes about a second, whatever the
    # machine.
    q = rng.random((200, dim), np.float32)
    t = time.perf_counter()
    c.search_batch(q, k=10)
    took = time.perf_counter() - t
    reps = int(min(200, max(1, np.ceil(1.0 / max(took, 1e-3)))))
    batch = np.tile(q, (reps, 1))
    duration, blocked = _blocked_time(lambda: c.search_batch(batch, k=10))
    assert duration >= 0.4, f"the call is too short to tell ({duration})"
    # Holding the GIL blocks this thread for all of the call.
    assert blocked <= duration / 4, (duration, blocked)

def test_close_waits_for_running_calls_and_fails_later_ones(tmp_path):
  db = muninn_db.Database.open(tmp_path, durability="none")
  c = make(db)
  rng = np.random.default_rng(3)
  c.upsert(ids=range(5000), vectors=rng.random((5000, DIM), np.float32))
  q = rng.random((DIM,), np.float32)
  results = {"ok": 0, "closed": 0, "other": []}
  started = threading.Barrier(5)

  def search():
    started.wait()
    while True:
      try:
        c.search(q, k=10)
        results["ok"] += 1
      except DatabaseClosedError:
        results["closed"] += 1
        return
      except Exception as e:  # pragma: no cover - reported below
        results["other"].append(e)
        return

  threads = [threading.Thread(target=search) for _ in range(4)]
  for t in threads:
    t.start()
  started.wait()
  time.sleep(0.05)
  db.close()
  for t in threads:
    t.join(timeout=30)
  assert not results["other"], results["other"]
  assert results["closed"] == 4 and results["ok"] > 0
  # The directory is free again.
  muninn_db.Database.open(tmp_path).close()

def test_objects_are_shareable_without_locks(db):
  # Collection handles taken in different threads work on one collection.
  make(db)
  def write(i):
    db.collection("c").upsert([{"id": i, "vector": [float(i)] * DIM}])
  with ThreadPoolExecutor(8) as ex:
    list(ex.map(write, range(100)))
  assert len(db.collection("c")) == 100
