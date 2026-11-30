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

def os_locked():
  """Locked memory of this process according to the kernel (VmLck), or
  None where unknown."""
  try:
    with open("/proc/self/status") as f:
      for line in f:
        if line.startswith("VmLck:"):
          return int(line.split()[1]) * 1024
  except OSError:
    pass
  return None

def need_memlock(nbytes):
  """Skips the test when this process may not lock `nbytes`."""
  try:
    import resource
  except ImportError:  # Windows: no limit to check.
    return
  soft = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
  if soft != resource.RLIM_INFINITY and soft < nbytes and os.geteuid() != 0:
    pytest.skip(f"RLIMIT_MEMLOCK is {soft} bytes, the test locks {nbytes}")

def test_preload_reads_every_segment_into_ram(tmp_path):
  make_db(tmp_path)
  if not evict(tmp_path):
    pytest.skip("no posix_fadvise: cannot empty the page cache")
  # Without preload, a cold open reads little of the files; if it finds
  # them all in RAM, emptying the page cache did not work (tmpfs).
  with Database.open(tmp_path) as db:
    st = db.collection("c").stats()
    if st["resident_bytes"] >= st["mapped_bytes"] / 2:
      pytest.skip(f"{tmp_path} stays in RAM (tmpfs?): nothing to preload")
  evict(tmp_path)
  with Database.open(tmp_path, preload=True) as db:
    st = db.collection("c").stats()
    assert st["mapped_bytes"] > 3000 * 16 * 4
    assert st["resident_bytes"] == st["mapped_bytes"]
    assert st["locked_bytes"] == 0
    assert db.collection("c").search(vector=[1.0] * 16, k=1)

def test_lock_memory_locks_every_segment(tmp_path):
  make_db(tmp_path)
  need_memlock(8 << 20)
  before = os_locked()
  with Database.open(tmp_path, Options(lock_memory=True)) as db:
    c = db.collection("c")
    st = c.stats()
    assert st["mapped_bytes"] > 0
    assert st["locked_bytes"] == st["resident_bytes"] == st["mapped_bytes"]
    if before is not None:
      # The kernel agrees (whole pages, so up to a page more per file).
      assert os_locked() - before >= st["mapped_bytes"]
    # A segment written later is locked too.
    c.upsert([{"id": 10_000 + i, "vector": [1.0] * 16} for i in range(100)])
    c.flush()
    st2 = c.stats()
    assert len(st2["segments"]) == 2
    assert st2["locked_bytes"] == st2["mapped_bytes"] > st["mapped_bytes"]
    if before is not None:
      assert os_locked() - before >= st2["mapped_bytes"]
  if before is not None:
    assert os_locked() == before

def test_read_only_opens_preload_and_lock(tmp_path):
  make_db(tmp_path)
  need_memlock(8 << 20)
  before = os_locked()
  with Database.open(tmp_path, read_only=True, preload=True,
                     lock_memory=True) as db:
    st = db.stats()["c"]
    assert st["locked_bytes"] == st["resident_bytes"] == st["mapped_bytes"]
    if before is not None:
      assert os_locked() - before >= st["mapped_bytes"]
  if before is not None:
    assert os_locked() == before

def test_len_and_bool_are_cheap_and_right(tmp_path):
  with Database.open(tmp_path) as db:
    c = db.create_collection("c", SCHEMA)
    assert len(c) == 0 and not c
    c.upsert([{"id": 1, "vector": [1.0] * 16}])
    assert len(c) == 1 and c
    c.flush()
    assert len(c) == 1 and bool(c)
    assert c.stats()["resident_bytes"] is not None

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
    with open("/proc/self/status") as f:
      vmlck = [l for l in f if l.startswith("VmLck:")][0].split()[1]
    if vmlck != "0":
      sys.exit(f"{vmlck} kB stayed locked after the failed open")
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
