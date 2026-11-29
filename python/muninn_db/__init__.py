"""muninn: an embedded vector database and full-text search engine.

    import numpy as np
    import muninn_db

    with muninn_db.Database.open("data") as db:
      docs = db.create_collection("docs", {
        "vector": {"dim": 3},
        "text_fields": ["title"],
        "filterable": {"lang": "keyword"},
      })
      docs.upsert([
        {"id": 1, "vector": [0.1, 0.2, 0.3],
         "text": {"title": "an embedded database"},
         "payload": {"lang": "en"}},
      ])
      hits = docs.search(np.array([0.1, 0.2, 0.3], dtype=np.float32),
                         text="database", k=10,
                         filter={"eq": {"lang": "en"}}, with_payload=True)
"""

from ._muninn import (
  Collection,
  Database,
  Hit,
  Scan,
  __version__,
  fuse,
  hybrid_candidates,
)
from .errors import (
  AlreadyExistsError,
  CorruptionError,
  DatabaseClosedError,
  DatabaseLockedError,
  ForkedProcessError,
  InvalidArgumentError,
  MuninnError,
  NotFoundError,
  ReadOnlyError,
  ResourceLimitError,
  StorageError,
  UnavailableError,
  UnsupportedError,
)
from .options import Options, Rrf, Weighted
from .schema import Analyzer, Flat, Hnsw, Schema, VectorField

__all__ = [
  "AlreadyExistsError",
  "Analyzer",
  "Collection",
  "CorruptionError",
  "Database",
  "DatabaseClosedError",
  "DatabaseLockedError",
  "Flat",
  "ForkedProcessError",
  "Hit",
  "Hnsw",
  "InvalidArgumentError",
  "MuninnError",
  "NotFoundError",
  "Options",
  "ReadOnlyError",
  "ResourceLimitError",
  "Rrf",
  "Scan",
  "Schema",
  "StorageError",
  "UnavailableError",
  "UnsupportedError",
  "VectorField",
  "Weighted",
  "__version__",
  "fuse",
  "hybrid_candidates",
]
