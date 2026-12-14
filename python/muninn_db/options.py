"""Database options and search fusion settings."""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Union

if TYPE_CHECKING:
  from ._muninn import Hit

__all__ = ["Options", "Rrf", "Weighted"]

@dataclasses.dataclass
class Options:
  """Settings for a database and every collection in it.

  Fields left at None keep muninn's default. The same names can be
  passed to `Database.open` as keyword arguments.

  Attributes:
    durability: When a write is acknowledged. "each" (default): on disk
      before `upsert` or `delete` returns. "batch": on disk at most
      `sync_interval_ms` later; a power cut can lose that interval.
      "none": left to the operating system; survives the program
      crashing, not the machine.
    sync_interval_ms: Longest delay before a write is on disk with
      durability "batch" (default 10).
    memtable_max_docs: Documents kept in memory per collection before
      they are written to an on-disk segment (default 50 000).
    memtable_max_bytes: ... or this many bytes (default 256 MiB).
    max_pending_flushes: Writers wait while this many full memtables are
      still being written (default 2).
    hnsw_min_docs: Segments with fewer documents are searched exactly
      even with an HNSW index (default 10 000).
    merge_idle_delay_ms: Segments waiting for a graph are merged after
      this long without writes (default 1000).
    auto_compact: Merge segments in the background (default True).
    merge_factor: Neighbouring segments merged at a time (default 4).
    compact_deleted_ratio: A segment with at least this fraction of
      deleted documents is rewritten (default 0.3).
    max_merge_docs: Background merges stay below this many documents
      (default 4 000 000).
    wal_segment_size: Size of one write-ahead-log file in bytes, at
      least 65536 (default 64 MiB).
    lock_timeout: Seconds `Database.open` waits for another process to
      close the database before it raises `DatabaseLockedError`
      (default 0: at once). Waiting is fair: a writer that waits goes
      ahead of readers that arrive after it, and while it waits, new
      readers wait (and may time out) behind it.
    beside_writer: With `read_only=True`: open without keeping writers
      out (default False). Another program can then open the database
      for writing, and keep writing, while this one reads it, and
      `Database.refresh()` shows what it wrote since. Every refresh shows
      each collection in a consistent state: every batch the writer had
      written by then, whole. Nothing is locked or written, so
      `lock_timeout` does not apply. Raises InvalidArgumentError without
      `read_only=True`.
    preload: Read every collection into RAM when the database opens, so
      the first searches are as fast as later ones (default False).
      Opening returns once everything is read; segments written later
      are read in too. The OS may still page them out under memory
      pressure; `lock_memory` prevents that. `stats()["resident_bytes"]`
      shows how much is in RAM.
    lock_memory: Lock every collection in RAM so the OS never pages it
      out (default False). Implies `preload`. The process must be allowed
      to lock that much memory (RLIMIT_MEMLOCK on Linux: `ulimit -l`,
      systemd `LimitMEMLOCK=`, Docker `--ulimit memlock=`), and that
      much memory must be free; if not, opening raises
      `ResourceLimitError` naming the size needed. Only
      caching changes: writes go to disk exactly as without it.
    models_dir: Where collections with an embedding model find it, one
      directory per model (default: the MUNINN_MODELS environment
      variable, else muninn/models in the user's data directory; see
      `muninn_db.models_dir()`).
    embed_threads: Threads that compute embeddings (default 0: half the
      processors, at most 8). Results do not depend on it.
  """

  durability: Optional[str] = None
  sync_interval_ms: Optional[int] = None
  memtable_max_docs: Optional[int] = None
  memtable_max_bytes: Optional[int] = None
  max_pending_flushes: Optional[int] = None
  hnsw_min_docs: Optional[int] = None
  merge_idle_delay_ms: Optional[int] = None
  auto_compact: Optional[bool] = None
  merge_factor: Optional[int] = None
  compact_deleted_ratio: Optional[float] = None
  max_merge_docs: Optional[int] = None
  wal_segment_size: Optional[int] = None
  lock_timeout: Optional[float] = None
  beside_writer: Optional[bool] = None
  preload: Optional[bool] = None
  lock_memory: Optional[bool] = None
  models_dir: Optional[Union[str, "os.PathLike[str]"]] = None
  embed_threads: Optional[int] = None

  def to_dict(self) -> Dict[str, Any]:
    """The options that are set."""
    return {k: v for k, v in dataclasses.asdict(self).items()
            if v is not None}

Hits = Iterable[Union["Hit", Dict[str, Any]]]

class _Fuse:
  """`fuse`, shared by the fusion settings."""

  def fuse(self, vector_hits: Hits, text_hits: Hits,
           k: int = 10) -> List["Hit"]:
    """Combines the hits of a vector search and a text search the way a
    hybrid search combines its two sides (see `muninn_db.fuse`)."""
    from ._muninn import fuse
    return fuse(vector_hits, text_hits, k=k, fusion=self)

@dataclasses.dataclass(frozen=True)
class Rrf(_Fuse):
  """Reciprocal-rank fusion for hybrid searches (the default).

  A document scores `sum 1 / (k + rank)` over the result lists it
  appears in. Needs no tuning.
  """

  k: int = 60

  def to_dict(self) -> Dict[str, Any]:
    return {"rrf": {"k": self.k}}

@dataclasses.dataclass(frozen=True)
class Weighted(_Fuse):
  """Weighted sum of min-max normalised scores for hybrid searches."""

  vector: float
  text: float

  def to_dict(self) -> Dict[str, Any]:
    return {"weighted": {"vector": self.vector, "text": self.text}}
