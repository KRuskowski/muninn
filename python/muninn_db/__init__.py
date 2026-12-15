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

A collection with an embedding model makes the vectors itself:

    muninn_db.fetch_model("bge-small-en-v1.5")
    with muninn_db.Database.open("data") as db:
      notes = db.create_collection("notes", {
        "text_fields": ["body"],
        "embedding": {"model": "bge-small-en-v1.5"},
      })
      notes.upsert([{"id": 1, "text": {"body": "the meeting moved"}}])
      hits = notes.search(text="when do we meet?", mode="hybrid")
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
from . import _runtime
from ._muninn import _set_onnxruntime_path
from .models import (
  Embedder,
  embed,
  fetch_model,
  known_models,
  models_dir,
  onnxruntime_version,
)
from .options import Options, Rrf, Weighted
from .schema import Analyzer, Embedding, Flat, Hnsw, Schema, VectorField

_runtime.setup(_set_onnxruntime_path)

__all__ = [
  "AlreadyExistsError",
  "Analyzer",
  "Collection",
  "CorruptionError",
  "Database",
  "DatabaseClosedError",
  "DatabaseLockedError",
  "Embedder",
  "Embedding",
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
  "embed",
  "fetch_model",
  "fuse",
  "hybrid_candidates",
  "known_models",
  "models_dir",
  "onnxruntime_version",
]
