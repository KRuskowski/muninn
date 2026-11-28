"""Database options and search fusion settings."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional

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

  def to_dict(self) -> Dict[str, Any]:
    """The options that are set."""
    return {k: v for k, v in dataclasses.asdict(self).items()
            if v is not None}

@dataclasses.dataclass(frozen=True)
class Rrf:
  """Reciprocal-rank fusion for hybrid searches (the default).

  A document scores `sum 1 / (k + rank)` over the result lists it
  appears in. Needs no tuning.
  """

  k: int = 60

  def to_dict(self) -> Dict[str, Any]:
    return {"rrf": {"k": self.k}}

@dataclasses.dataclass(frozen=True)
class Weighted:
  """Weighted sum of min-max normalised scores for hybrid searches."""

  vector: float
  text: float

  def to_dict(self) -> Dict[str, Any]:
    return {"weighted": {"vector": self.vector, "text": self.text}}
