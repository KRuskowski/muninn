"""Columnar writes and batch searches with numpy arrays."""

import numpy as np

import muninn_db

db = muninn_db.Database("numpy-data")
if "vectors" in db:
  db.drop_collection("vectors")
c = db.create_collection("vectors", {"vector": {"dim": 64, "metric": "l2"}})

# ANCHOR: columns
rng = np.random.default_rng(7)
vectors = rng.random((10_000, 64), dtype=np.float32)
# Ids plus one row per document; every 1000 rows are one atomic batch.
c.upsert(ids=list(range(10_000)), vectors=vectors, batch_size=1000)
# ANCHOR_END: columns

# ANCHOR: batch
# One search per row, run in parallel.
results = c.search_batch(vectors[:3], k=1)
print([hits[0].id for hits in results])
# ANCHOR_END: batch
print(len(c), "documents")
db.close()
