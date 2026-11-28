"""Load many vectors from numpy arrays and search them in batches.

  python examples/bulk_numpy.py [documents] [dimensions]
"""

import sys
import tempfile
import time

import numpy as np

import muninn_db

def main():
  n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
  dim = int(sys.argv[2]) if len(sys.argv) > 2 else 64
  rng = np.random.default_rng(42)
  vectors = rng.standard_normal((n, dim), dtype=np.float32)
  categories = rng.integers(0, 10, n)

  # "batch" durability: writes reach the disk within 10 ms, which is much
  # faster for bulk loads than waiting for every write.
  with muninn_db.Database.open(tempfile.mkdtemp(),
                               durability="batch") as db:
    items = db.create_collection("items", {
      "vector": {"dim": dim, "metric": "cosine"},
      "filterable": {"category": "integer"},
    })
    t = time.perf_counter()
    items.upsert(ids=np.arange(n), vectors=vectors,
                 payloads=[{"category": int(c)} for c in categories],
                 batch_size=20_000)
    print(f"loaded {n} vectors of {dim} dimensions in "
          f"{time.perf_counter() - t:.1f} s")
    t = time.perf_counter()
    items.compact()  # optional: builds one HNSW graph over everything
    print(f"built the index in {time.perf_counter() - t:.1f} s")

    queries = vectors[:1000] + 0.01 * rng.standard_normal(
      (1000, dim), dtype=np.float32)
    t = time.perf_counter()
    results = items.search_batch(queries, k=10)
    took = time.perf_counter() - t
    found = np.mean([r[0].id == i for i, r in enumerate(results)])
    print(f"{len(queries)} queries in {took * 1000:.0f} ms "
          f"({len(queries) / took:.0f} per second); the perturbed vector "
          f"came first for {found:.1%}")
    hits = items.search(queries[0], k=5, filter={"eq": {"category": 3}},
                        with_payload=True)
    print("filtered:", [(h.id, h.payload["category"]) for h in hits])

if __name__ == "__main__":
  main()
