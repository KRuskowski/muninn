"""Keeping a database in RAM: `preload=` and `lock_memory=`."""

import os
import subprocess
import sys
import textwrap

import pytest

import muninn_db
from muninn_db import Database, MuninnError, Options, ResourceLimitError

SCHEMA = {"vector": {"dim": 16, "index": {"kind": "flat"}},
          "text_fields": ["body"]}

def make_db(path):
  with Database.open(path) as db:
    c = db.create_collection("c", SCHEMA)
    c.upsert([{"id": i,
               "vector": [float((i * 16 + d) % 7) for d in range(16)],
               "text": {"body": f"word{i % 10}"}} for i in range(3000)])
    c.flush()

def evict(path):
  """Drops every file under `path` from the page cache (Linux; no root
  needed). Returns whether it could."""
  if not hasattr(os, "posix_fadvise") or not sys.platform.startswith("linux"):
    return False
  for root, _, files in os.walk(path):
    for name in files:
      fd = os.open(os.path.join(root, name), os.O_RDONLY)
      try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
      finally:
        os.close(fd)
  return True

def test_preload_reads_every_segment_into_ram(tmp_path):
  make_db(tmp_path)
  if evict(tmp_path):
    # Without preload, a cold open reads little of the files.
    with Database.open(tmp_path) as db:
      st = db.collection("c").stats()
      assert st["resident_bytes"] < st["mapped_bytes"] / 2
    evict(tmp_path)
  with Database.open(tmp_path, preload=True) as db:
    st = db.collection("c").stats()
    assert st["mapped_bytes"] > 3000 * 16 * 4
    assert st["resident_bytes"] == st["mapped_bytes"]
    assert st["locked_bytes"] == 0
    assert db.collection("c").search(vector=[1.0] * 16, k=1)

def test_lock_memory_locks_every_segment(tmp_path):
  make_db(tmp_path)
  with Database.open(tmp_path, Options(lock_memory=True)) as db:
    c = db.collection("c")
    st = c.stats()
    assert st["mapped_bytes"] > 0
    assert st["locked_bytes"] == st["resident_bytes"] == st["mapped_bytes"]
    # A segment written later is locked too.
    c.upsert([{"id": 10_000 + i, "vector": [1.0] * 16} for i in range(100)])
    c.flush()
    st2 = c.stats()
    assert len(st2["segments"]) == 2
    assert st2["locked_bytes"] == st2["mapped_bytes"] > st["mapped_bytes"]

def test_read_only_opens_preload_and_lock(tmp_path):
  make_db(tmp_path)
  with Database.open(tmp_path, read_only=True, preload=True,
                     lock_memory=True) as db:
    st = db.stats()["c"]
    assert st["locked_bytes"] == st["resident_bytes"] == st["mapped_bytes"]

def test_memory_options_must_be_booleans(tmp_path):
  for bad in ({"preload": "yes"}, {"lock_memory": 1.5}):
    with pytest.raises(TypeError):
      Database.open(tmp_path, **bad)

def test_resource_limit_error_is_a_muninn_error():
  assert issubclass(ResourceLimitError, MuninnError)
  assert muninn_db.ResourceLimitError is ResourceLimitError

@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="RLIMIT_MEMLOCK is a Linux limit here")
@pytest.mark.skipif(sys.platform.startswith("linux") and os.geteuid() == 0,
                    reason="root may lock memory without limit")
def test_lock_memory_beyond_the_limit_raises_resource_limit_error(tmp_path):
  make_db(tmp_path)
  # A child process, so lowering the limit does not affect this one.
  child = textwrap.dedent("""
    import resource, sys
    from muninn_db import Database, ResourceLimitError
    hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (65536, hard))
    try:
      Database.open(sys.argv[1], lock_memory=True)
    except ResourceLimitError as e:
      print(e)
    else:
      sys.exit("opened despite the limit")
    with Database.open(sys.argv[1], preload=True) as db:
      assert db.stats()["c"]["live_docs"] == 3000
    print("ok")
  """)
  r = subprocess.run([sys.executable, "-c", child, str(tmp_path)],
                     capture_output=True, text=True, check=False)
  assert r.returncode == 0, r.stderr
  msg = r.stdout
  assert 'collection "c" cannot be kept in RAM (lock_memory)' in msg
  assert "RLIMIT_MEMLOCK) is 64.0 KiB" in msg
  assert "ulimit -l" in msg and "LimitMEMLOCK=infinity" in msg
  assert msg.rstrip().endswith("ok")
