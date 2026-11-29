"""Opening, closing and managing collections."""

import errno
import os

import pytest

import muninn_db
from muninn_db import (
  AlreadyExistsError,
  CorruptionError,
  Database,
  DatabaseClosedError,
  DatabaseLockedError,
  InvalidArgumentError,
  NotFoundError,
  Options,
)

SCHEMA = {"vector": {"dim": 2}}

def test_version():
  assert isinstance(muninn_db.__version__, str)
  assert muninn_db.__version__.count(".") == 2

def test_open_creates_directory(tmp_path):
  path = tmp_path / "a" / "b"
  with Database.open(path) as db:
    assert db.path == path
    assert not db.closed
    assert db.list_collections() == []
  assert db.closed
  assert path.is_dir()

def test_constructor_is_open(tmp_path):
  db = Database(str(tmp_path))
  db.close()
  db.close()  # idempotent

def test_second_open_is_locked(tmp_path):
  with Database.open(tmp_path):
    with pytest.raises(DatabaseLockedError) as e:
      Database.open(tmp_path)
    assert isinstance(e.value, OSError)
    assert "already open" in str(e.value)

def test_close_releases_directory_with_live_collections(tmp_path):
  db = Database.open(tmp_path)
  c = db.create_collection("c", SCHEMA)
  c2 = db.collection("c")
  db.close()
  # The collection objects still exist but no longer hold the lock.
  with Database.open(tmp_path) as db2:
    assert db2.list_collections() == ["c"]
  with pytest.raises(DatabaseClosedError):
    c.search([1.0, 0.0])
  with pytest.raises(DatabaseClosedError):
    c2.upsert([{"id": 1, "vector": [1.0, 0.0]}])
  with pytest.raises(DatabaseClosedError):
    db.list_collections()
  assert isinstance(DatabaseClosedError("x"), ValueError)

def test_data_survives_reopen(tmp_path):
  with Database.open(tmp_path) as db:
    c = db.create_collection("c", SCHEMA)
    c.upsert([{"id": i, "vector": [1.0, float(i)]} for i in range(10)])
    c.delete([3])
  with Database.open(tmp_path) as db:
    c = db.collection("c")
    assert len(c) == 9
    assert c.get(3) is None
    assert c.get(4)["id"] == 4

def test_options_object_dict_and_kwargs(tmp_path):
  opts = Options(durability="batch", sync_interval_ms=5,
                 memtable_max_docs=7, auto_compact=False)
  assert opts.to_dict() == {"durability": "batch", "sync_interval_ms": 5,
                            "memtable_max_docs": 7, "auto_compact": False}
  with Database.open(tmp_path / "1", opts) as db:
    c = db.create_collection("c", SCHEMA)
    c.upsert([{"id": i, "vector": [1.0, 0.0]} for i in range(20)])
    c.flush()
    # memtable_max_docs=7 took effect: the documents went to segments.
    assert c.stats()["segments"]
  with Database.open(tmp_path / "2", {"durability": "none"},
                     merge_factor=3):
    pass
  with Database.open(tmp_path / "3", durability=None):
    pass

def test_unknown_option_is_a_type_error(tmp_path):
  with pytest.raises(TypeError, match='unknown option "durabilty"'):
    Database.open(tmp_path, durabilty="each")
  with pytest.raises(TypeError, match="memtable_max_docs"):
    Database.open(tmp_path, memtable_max_docs="many")
  with pytest.raises(TypeError):
    Database.open(tmp_path, options=42)

def test_invalid_option_values(tmp_path):
  with pytest.raises(InvalidArgumentError, match="durability"):
    Database.open(tmp_path, durability="sometimes")
  with pytest.raises(InvalidArgumentError, match="merge_factor"):
    Database.open(tmp_path, merge_factor=1)
  with pytest.raises(InvalidArgumentError, match="memtable"):
    Database.open(tmp_path, memtable_max_docs=0)

def test_collections_lifecycle(db):
  a = db.create_collection("a", SCHEMA)
  db.create_collection("b-1_x", SCHEMA)
  assert db.list_collections() == ["a", "b-1_x"]
  assert "a" in db and "zzz" not in db
  assert db.collection("a").name == "a"
  assert repr(a) == '<muninn_db.Collection "a">'
  with pytest.raises(AlreadyExistsError, match="already exists"):
    db.create_collection("a", SCHEMA)
  with pytest.raises(NotFoundError, match="not found") as e:
    db.collection("nope")
  assert isinstance(e.value, LookupError)
  db.drop_collection("a")
  assert db.list_collections() == ["b-1_x"]
  # Handles to a dropped collection fail.
  with pytest.raises(NotFoundError):
    a.search([1.0, 0.0])
  with pytest.raises(NotFoundError):
    db.drop_collection("a")
  # The name can be reused at once.
  db.create_collection("a", {"text_fields": ["t"]})

def test_bad_collection_names(db):
  for bad in ["", "a.b", "a/b", "x" * 65, "é"]:
    with pytest.raises(InvalidArgumentError):
      db.create_collection(bad, SCHEMA)

def test_get_or_create(db):
  c = db.get_or_create_collection("c", SCHEMA)
  c.upsert([{"id": 1, "vector": [1.0, 0.0]}])
  # An existing collection keeps its schema and data.
  c2 = db.get_or_create_collection("c", {"vector": {"dim": 9}})
  assert c2.schema.vector.dim == 2
  assert len(c2) == 1

def test_stats(db):
  c = db.create_collection("c", SCHEMA)
  c.upsert([{"id": i, "vector": [1.0, 0.0]} for i in range(5)])
  s = db.stats()
  assert list(s) == ["c"]
  st = s["c"]
  assert st["live_docs"] == 5 and st["memtable_docs"] == 5
  assert set(st) == {"live_docs", "deleted_docs", "memtable_docs",
                     "pending_flushes", "segments", "last_lsn",
                     "durable_lsn", "checkpoint_lsn", "mapped_bytes",
                     "resident_bytes", "locked_bytes"}
  assert st["mapped_bytes"] == st["resident_bytes"] == 0
  c.compact()
  st = c.stats()
  assert st["memtable_docs"] == 0
  assert st["segments"][0]["docs"] == 5
  assert st["segments"][0]["vector_index"] == "flat"

def test_open_failures_and_corrupt_collection(tmp_path):
  with Database.open(tmp_path) as db:
    c = db.create_collection("bad", SCHEMA)
    c.upsert([{"id": 1, "vector": [1.0, 0.0]}])
    c.flush()
    db.create_collection("good", SCHEMA)
  cdir = tmp_path / "collections" / "bad"
  damaged = 0
  for name in os.listdir(cdir):
    if name.upper().startswith("MANIFEST"):
      (cdir / name).write_bytes(b"garbage")
      damaged += 1
  assert damaged, os.listdir(cdir)
  with Database.open(tmp_path) as db:
    failures = db.open_failures()
    assert list(failures) == ["bad"]
    assert db.list_collections() == ["good"]
    with pytest.raises(CorruptionError, match="could not be opened"):
      db.collection("bad")
    db.drop_collection("bad")
    assert db.open_failures() == {}

def test_storage_error_carries_errno(tmp_path):
  f = tmp_path / "file"
  f.write_text("not a directory")
  with pytest.raises(muninn_db.StorageError) as e:
    Database.open(f / "db")
  assert isinstance(e.value, OSError)
  assert e.value.errno in (errno.ENOTDIR, errno.EEXIST, errno.ENOENT)

def test_repr(tmp_path):
  db = Database.open(tmp_path)
  assert "muninn_db.Database" in repr(db)
  db.close()
  assert "closed" in repr(db)

def _crc32c(data):
  """CRC-32C (Castagnoli), as muninn's file format uses."""
  table = []
  for i in range(256):
    c = i
    for _ in range(8):
      c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
    table.append(c)
  crc = 0xFFFFFFFF
  for b in data:
    crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
  return crc ^ 0xFFFFFFFF

def test_data_from_a_newer_muninn_is_unsupported(tmp_path):
  with Database.open(tmp_path) as db:
    c = db.create_collection("c", SCHEMA)
    c.upsert([{"id": 1, "vector": [1.0, 0.0]}])
    c.flush()
  cdir = tmp_path / "collections" / "c"
  manifest = sorted(p for p in cdir.iterdir()
                    if p.name.startswith("MANIFEST-"))[-1]
  # As crates/muninn/tests/compat.rs does: raise the container's format
  # version (bytes 16..20) and fix the checksum in the 64-byte footer.
  b = bytearray(manifest.read_bytes())
  foot = len(b) - 64
  assert int.from_bytes(b[foot + 12:foot + 16], "little") == _crc32c(
    b[:foot])
  version = int.from_bytes(b[16:20], "little")
  b[16:20] = (version + 1).to_bytes(4, "little")
  b[foot + 12:foot + 16] = _crc32c(b[:foot]).to_bytes(4, "little")
  manifest.write_bytes(bytes(b))
  before = {p.name: p.read_bytes() for p in cdir.rglob("*") if p.is_file()}
  with Database.open(tmp_path) as db:
    assert "unsupported" in db.open_failures()["c"]
    with pytest.raises(muninn_db.UnsupportedError, match="newer") as e:
      db.collection("c")
    assert not isinstance(e.value, muninn_db.CorruptionError)
  after = {p.name: p.read_bytes() for p in cdir.rglob("*") if p.is_file()}
  assert after == before
