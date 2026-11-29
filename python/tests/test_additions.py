"""The 1.1 additions: read-only opening (beside a writer in another
process), lock waiting, combined writes, scans, field boosts and fusing
separate searches."""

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
  ReadOnlyError,
  Rrf,
  Weighted,
)

NOTES = {
  "text_fields": ["title", "body"],
  "filterable": {"t": "keyword"},
}

def note(i, t="x", title=None, body="plain"):
  return {"id": i, "text": {"title": title or f"note {i}", "body": body},
          "payload": {"t": t}}

def ids(docs):
  return [d["id"] for d in docs]

def make(path, n=10):
  with Database.open(path, durability="none") as db:
    c = db.create_collection("n", NOTES)
    c.upsert([note(i, "even" if i % 2 == 0 else "odd") for i in range(n)])

def test_write_is_atomic_and_counts_deletes(db):
  c = db.create_collection("n", NOTES)
  c.upsert([note(1), note(2), note(3)])
  n = c.write(upserts=[note(2, title="two again"), note(4)],
              deletes=[2, 3, 99, 3])
  assert n == 2
  assert c.get(2)["text"]["title"] == "two again"
  assert c.get(3) is None
  # A bad document refuses the whole batch, deletes included.
  with pytest.raises(InvalidArgumentError):
    c.write(upserts=[{"id": 5, "text": {"nope": "x"}}], deletes=[1])
  assert c.get(1) is not None
  assert c.write(deletes=[1]) == 1
  assert c.write(upserts=note(6)) == 0
  assert c.write() == 0
  assert ids(c.scan()) == [2, 4, 6]

def test_scan_lists_documents_in_write_order(db):
  c = db.create_collection("n", NOTES)
  c.upsert([note(i, "even" if i % 2 == 0 else "odd") for i in range(10)])
  c.flush()
  c.upsert(note(3, "odd", title="three again"))
  c.delete([5])
  docs = list(c.scan())
  assert ids(docs) == [0, 1, 2, 4, 6, 7, 8, 9, 3]
  assert docs[-1] == c.get(3)
  assert ids(c.scan({"eq": {"t": "even"}})) == [0, 2, 4, 6, 8]
  with pytest.raises(InvalidArgumentError):
    c.scan({"eq": {"undeclared": "x"}})
  with pytest.raises(InvalidArgumentError):
    c.scan(cursor="nonsense")

def test_scan_is_a_snapshot_and_its_cursor_continues(db):
  c = db.create_collection("n", NOTES)
  c.upsert([note(i) for i in range(600)])
  s = c.scan()
  first = [next(s)["id"] for _ in range(300)]
  assert first == list(range(300))
  # Not seen by the running scan; seen after its cursor.
  c.upsert([note(1000), note(5, title="five again")])
  c.delete([400])
  rest = ids(s)
  assert rest == list(range(300, 600))
  later = c.scan(cursor=s.cursor)
  assert ids(later) == [1000, 5]
  # A cursor taken part way continues there (5 moved to the end).
  s = c.scan()
  assert [next(s)["id"] for _ in range(10)] == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
  assert ids(c.scan(cursor=s.cursor))[:3] == [11, 12, 13]

def test_scans_share_between_threads(db):
  c = db.create_collection("n", NOTES)
  c.upsert([note(i) for i in range(3000)])
  s = c.scan()
  got = [[], []]

  def take(out):
    for d in s:
      out.append(d["id"])
  ts = [threading.Thread(target=take, args=(g,)) for g in got]
  for t in ts:
    t.start()
  for t in ts:
    t.join()
  assert sorted(got[0] + got[1]) == list(range(3000))
  # Each thread saw its documents in write order.
  for g in got:
    assert g == sorted(g)

def test_close_releases_running_scans(tmp_path):
  make(tmp_path / "db")
  db = Database.open(tmp_path / "db")
  s = db.collection("n").scan()
  next(s)
  db.close()
  with pytest.raises(DatabaseClosedError):
    next(s)
  # The scan's snapshot no longer holds the directory.
  Database.open(tmp_path / "db").close()

def test_read_only_databases_share_and_refuse_writes(tmp_path):
  make(tmp_path / "db")
  a = Database.open(tmp_path / "db", read_only=True)
  b = Database.open(tmp_path / "db", read_only=True)
  assert a.read_only and b.read_only
  c = a.collection("n")
  assert len(c) == 10
  assert ids(b.collection("n").scan({"eq": {"t": "odd"}})) == [1, 3, 5, 7, 9]
  assert c.search(text="note", k=3)
  for write in (
    lambda: c.upsert(note(20)),
    lambda: c.delete([1]),
    lambda: c.write(deletes=[1]),
    lambda: c.flush(),
    lambda: c.compact(),
    lambda: a.create_collection("m", NOTES),
    lambda: a.drop_collection("n"),
  ):
    with pytest.raises(ReadOnlyError) as e:
      write()
    assert isinstance(e.value, InvalidArgumentError)
    assert "read-only" in str(e.value)
  with pytest.raises(muninn_db.NotFoundError):
    a.get_or_create_collection("m", NOTES)
  with pytest.raises(DatabaseLockedError) as e:
    Database.open(tmp_path / "db")
  assert "read-only by another process" in str(e.value)
  a.close()
  b.close()
  with Database.open(tmp_path / "db") as w:
    assert not w.read_only
    assert len(w.collection("n")) == 10

def test_options_take_a_lock_timeout(tmp_path):
  make(tmp_path / "db")
  held = Database.open(tmp_path / "db")
  t = time.monotonic()
  with pytest.raises(DatabaseLockedError) as e:
    Database.open(tmp_path / "db", read_only=True, lock_timeout=0.3)
  assert time.monotonic() - t >= 0.25
  assert "gave up after waiting" in str(e.value)
  with pytest.raises(DatabaseLockedError):
    Database.open(tmp_path / "db", muninn_db.Options(lock_timeout=0.1))
  with pytest.raises(InvalidArgumentError):
    Database.open(tmp_path / "db", lock_timeout=-1)
  # Released while a reader waits: it gets in.
  threading.Timer(0.3, held.close).start()
  with Database.open(tmp_path / "db", read_only=True, lock_timeout=10) as r:
    assert len(r.collection("n")) == 10

def _child(path, role, wait, out):
  try:
    db = muninn_db.Database.open(path, read_only=(role == "reader"),
                                 lock_timeout=wait)
    out.put(("opened", role, len(db.collection("n"))))
    time.sleep(0.5)
    db.close()
    out.put(("closed", role, None))
  except Exception as e:  # reported to the parent
    out.put(("error", role, repr(e)))

def test_readers_and_a_writer_in_other_processes(tmp_path):
  make(tmp_path / "db")
  ctx = multiprocessing.get_context("spawn")
  out = ctx.Queue()
  # A writer here; a reader in another process waits for it.
  w = Database.open(tmp_path / "db")
  w.collection("n").upsert(note(50))
  p = ctx.Process(target=_child, args=(tmp_path / "db", "reader", 30, out))
  p.start()
  try:
    time.sleep(1.0)
    assert out.empty(), "the reader got in while the writer had it"
    w.close()
    assert out.get(timeout=60) == ("opened", "reader", 11)
    # While it reads, a writer here waits for it, then gets in.
    t = time.monotonic()
    with Database.open(tmp_path / "db", lock_timeout=30) as w2:
      assert time.monotonic() - t > 0.1
      assert out.get(timeout=60) == ("closed", "reader", None)
      assert len(w2.collection("n")) == 11
  finally:
    p.join(30)
    if p.is_alive():
      p.kill()
  assert p.exitcode == 0

def test_boosts(db):
  c = db.create_collection("n", NOTES)
  c.upsert([note(1, title="kernel notes", body="landlock"),
            note(2, title="landlock rules for the kernel sandbox",
                 body="kernel")])
  assert c.search(text="landlock")[0].id == 1
  assert c.search(text="landlock", boost={"title": 4})[0].id == 2
  for bad in ({"nope": 2}, {"title": 0}, {"title": float("inf")},
              {"title": 1e39}):
    with pytest.raises(InvalidArgumentError):
      c.search(text="landlock", boost=bad)
  with pytest.raises(InvalidArgumentError):
    c.search(text="x", fields=["body"], boost={"title": 2})
  with pytest.raises(TypeError):
    c.search(text="x", boost=["title"])

def test_fuse_matches_a_hybrid_search(db):
  c = db.create_collection("h", {
    "vector": {"dim": 2, "metric": "cosine", "index": "flat"},
    "text_fields": ["body"],
  })
  a = np.arange(20, dtype=np.float32) / 20
  c.upsert(ids=range(20), vectors=np.stack([np.cos(a), np.sin(a)], 1),
           texts={"body": ["red fox" if i % 3 == 0 else "blue fox"
                           for i in range(20)]})
  v = np.array([1.0, 0.2], np.float32)
  k = 5
  side = muninn_db.hybrid_candidates(k)
  assert side == 40
  for fusion in (Rrf(), Weighted(vector=0.7, text=0.3)):
    want = c.search(v, "red fox", k=k, fusion=fusion)
    vh = c.search(v, k=side)
    th = c.search(text="red fox", k=side)
    for got in (fusion.fuse(vh, th, k),
                muninn_db.fuse(vh, th, k=k, fusion=fusion),
                muninn_db.fuse([h.to_dict() for h in vh],
                               [h.to_dict() for h in th], k=k,
                               fusion=fusion.to_dict())):
      assert [(h.id, h.vector_score, h.text_score) for h in got] == \
        [(h.id, h.vector_score, h.text_score) for h in want]
      for g, w in zip(got, want):
        assert abs(g.score - w.score) < 1e-6

def test_fuse_ties_and_inputs():
  hit = lambda i, s: {"id": i, "score": s}
  # Rank 1 on one side each: equal scores, first appearance first.
  assert [h.id for h in muninn_db.fuse([hit(5, 0.9)], [hit(3, 7.0)])] == [5, 3]
  assert [h.id for h in muninn_db.fuse([hit(3, 0.9)], [hit(5, 7.0)])] == [3, 5]
  got = muninn_db.fuse([{"id": "a", "score": 1.0, "payload": {"x": 1}}],
                       [hit("a", 2.0)], k=1)
  assert got[0].payload == {"x": 1}
  assert got[0].vector_score == 1.0 and got[0].text_score == 2.0
  assert muninn_db.fuse([], []) == []
  with pytest.raises(TypeError):
    muninn_db.fuse([1], [])
  with pytest.raises(InvalidArgumentError):
    muninn_db.fuse([{"score": 1.0}], [])

def _child_scans(scan, out):
  try:
    next(scan)
    out.put("returned")
  except ForkedProcessError:
    out.put("forked")
  except Exception as e:  # reported to the parent
    out.put(repr(e))
  del scan
  gc.collect()
  out.put("dropped")

@pytest.mark.skipif(sys.platform != "linux", reason="fork start method")
def test_a_forked_child_cannot_use_a_scan(tmp_path):
  make(tmp_path / "db")
  db = Database.open(tmp_path / "db")
  s = db.collection("n").scan()
  next(s)
  ctx = multiprocessing.get_context("fork")
  out = ctx.Queue()
  p = ctx.Process(target=_child_scans, args=(s, out))
  p.start()
  try:
    res = [out.get(timeout=60), out.get(timeout=60)]
  except queue.Empty:
    res = "child hung"
  finally:
    p.join(10)
    if p.is_alive():
      p.kill()
  assert res == ["forked", "dropped"], res
  assert p.exitcode == 0
  # The parent's scan goes on.
  assert ids(s) == list(range(1, 10))
  db.close()
