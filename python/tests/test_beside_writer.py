"""Reading beside a writer: `read_only=True, beside_writer=True` keeps no
writer out, and `Database.refresh()` shows what the writer wrote."""

import multiprocessing
import time

import pytest

import muninn_db
from muninn_db import Database, InvalidArgumentError, NotFoundError

NOTES = {"text_fields": ["body"], "filterable": {"t": "keyword"}}

def note(i):
  return {"id": i, "text": {"body": f"note {i}"}, "payload": {"t": "x"}}

def test_a_reader_beside_the_writer_sees_its_writes(tmp_path):
  Database.open(tmp_path).close()
  r = Database.open(tmp_path, read_only=True, beside_writer=True)
  # The writer gets in although a reader has the database open.
  w = Database.open(tmp_path)
  c = w.create_collection("n", NOTES)
  c.upsert([note(1), note(2)])
  assert r.list_collections() == []
  assert r.refresh() is True
  rc = r.collection("n")
  assert len(rc) == 2
  assert r.refresh() is False
  c.delete([1])
  c.flush()
  c.upsert(note(3))
  assert r.refresh() is True
  assert sorted(d["id"] for d in rc.scan()) == [2, 3]
  assert [h.id for h in rc.search(text="note", k=5)] != []
  w.drop_collection("n")
  assert r.refresh() is True
  assert "n" not in r
  with pytest.raises(NotFoundError):
    len(rc)
  w.close()
  r.close()

def test_the_option_needs_read_only(tmp_path):
  with pytest.raises(InvalidArgumentError):
    Database.open(tmp_path, beside_writer=True)
  Database.open(tmp_path).close()
  opts = muninn_db.Options(beside_writer=True)
  with Database.open(tmp_path, opts, read_only=True) as r:
    assert r.read_only
    # And a writer opens meanwhile.
    Database.open(tmp_path).close()
  # Without the option a reader still keeps writers out, and has
  # nothing to refresh.
  with Database.open(tmp_path, read_only=True) as r:
    assert r.refresh() is False
    with pytest.raises(muninn_db.DatabaseLockedError):
      Database.open(tmp_path)

def _writer(path, n):
  with Database.open(path) as db:
    c = db.collection("n")
    for i in range(n):
      c.upsert(note(100 + i))
      if i % 10 == 0:
        c.flush()

def test_a_writer_in_another_process(tmp_path):
  with Database.open(tmp_path) as db:
    db.create_collection("n", NOTES).upsert(note(1))
  r = Database.open(tmp_path, read_only=True, beside_writer=True)
  rc = r.collection("n")
  ctx = multiprocessing.get_context("spawn")
  p = ctx.Process(target=_writer, args=(tmp_path, 50))
  p.start()
  seen = []
  try:
    deadline = time.monotonic() + 60
    while len(rc) < 51:
      assert time.monotonic() < deadline, f"saw only {len(rc)}"
      r.refresh()
      n = len(rc)
      # Each write is seen whole and in order: a prefix of the writes.
      got = sorted(d["id"] for d in rc.scan())
      assert got == [1] + list(range(100, 100 + len(got) - 1))
      seen.append(n)
      time.sleep(0.005)
  finally:
    p.join(60)
  assert p.exitcode == 0
  assert seen == sorted(seen)
  r.close()
