"""What the Python layer adds to each query.

  python benchmarks/query_overhead.py [SIFT directory] [--docs N]
      [--queries Q] [--ef EF] [--rounds R]

Loads the first N base vectors of SIFT1M (`sift_base.fvecs` and
`sift_query.fvecs` from ftp://ftp.irisa.fr/local/texmex/corpus/
sift.tar.gz) into a collection (HNSW, L2), or random vectors without a
directory, and compacts it into one segment. Then it alternates rounds
of the same Q queries, one at a time on one thread:

  rust      the engine's `Collection::search` in a Rust loop, inside the
            extension (the baseline: what a Rust program pays)
  numpy     `collection.search(row)` from Python, row a float32 array
  list      the same with a Python list of floats
  payload   numpy, with `with_payload=True` (each hit's payload converted)
  filter    numpy, with a payload filter dict parsed per query (also
            pays for filtering in the engine, so not compared)

in a shuffled order per round, and reports the best round of each as
microseconds per query, and the difference to the Rust loop. The same
is repeated on a collection of ten documents, where the search itself
costs almost nothing, to show the fixed cost per call. `search_batch` (all queries at once, in
parallel) is reported as throughput. Recall@10 against exact search is
printed to show the index does the same work in every mode.
"""

import argparse
import os
import random
import tempfile
import time

import numpy as np

import muninn_db

def read_fvecs(path, limit):
  """Reads up to `limit` vectors from an .fvecs file."""
  with open(path, "rb") as f:
    dim = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
  rec = 1 + dim
  count = os.path.getsize(path) // (4 * rec)
  n = min(limit, count)
  a = np.fromfile(path, dtype=np.float32, count=n * rec).reshape(n, rec)
  return np.ascontiguousarray(a[:, 1:])

def exact_top10(base, queries):
  """Exact L2 nearest neighbours, in blocks."""
  norms = (base * base).sum(1)
  out = []
  for i in range(0, len(queries), 256):
    q = queries[i:i + 256]
    d = norms[None, :] - 2.0 * q @ base.T
    top = np.argpartition(d, 10, axis=1)[:, :10]
    order = np.take_along_axis(d, top, 1).argsort(1)
    out.append(np.take_along_axis(top, order, 1))
  return np.concatenate(out)

def report(title, modes, nq, rounds):
  """Runs every mode `rounds` times in a shuffled order per round and
  prints the best time of each, so drift in machine speed (other jobs on
  the machine) affects all modes alike."""
  order = list(modes)
  for fn in modes.values():
    fn()  # warm up
  best = {m: float("inf") for m in modes}
  rng = random.Random(0)
  for _ in range(rounds):
    rng.shuffle(order)
    for m in order:
      t = time.perf_counter()
      modes[m]()
      best[m] = min(best[m], (time.perf_counter() - t) / nq * 1e6)
  rust = best["rust"]
  print(f"{title}:")
  print(f"  {'mode':10} {'us/query':>10} {'vs rust':>10}")
  for name, us in best.items():
    # The filter row also pays for filtering in the engine.
    extra = {"rust": "", "filter": "n/a"}.get(name, f"{us - rust:+9.2f}")
    print(f"  {name:10} {us:10.2f} {extra:>10}")

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("sift", nargs="?", help="directory with SIFT .fvecs")
  ap.add_argument("--docs", type=int, default=200_000)
  ap.add_argument("--queries", type=int, default=2_000)
  ap.add_argument("--ef", type=int, default=64)
  ap.add_argument("--rounds", type=int, default=15)
  args = ap.parse_args()

  if args.sift:
    base = read_fvecs(os.path.join(args.sift, "sift_base.fvecs"), args.docs)
    queries = read_fvecs(os.path.join(args.sift, "sift_query.fvecs"),
                         args.queries)
    source = f"SIFT1M, first {len(base)} vectors"
  else:
    rng = np.random.default_rng(0)
    base = rng.random((args.docs, 128), dtype=np.float32)
    queries = rng.random((args.queries, 128), dtype=np.float32)
    source = f"random, {len(base)} vectors"
  n, dim = base.shape
  print(f"data: {source}, {dim} dimensions, {len(queries)} queries, "
        f"k=10, ef={args.ef}")

  with muninn_db.Database.open(tempfile.mkdtemp(), durability="none",
                               auto_compact=False) as db:
    c = db.create_collection("sift", {
      "vector": {"dim": dim, "metric": "l2"},
      "filterable": {"g": "integer"},
    })
    t = time.perf_counter()
    c.upsert(ids=np.arange(n), vectors=base,
             payloads=[{"g": i % 10} for i in range(n)], batch_size=50_000)
    c.compact()
    print(f"load + compact: {time.perf_counter() - t:.1f} s, segments: "
          f"{[s['vector_index'] for s in c.stats()['segments']]}")

    gt = exact_top10(base, queries)
    hits = c.search_batch(queries, k=10, ef=args.ef)
    recall = np.mean([len(set(h.id for h in hs) & set(g.tolist())) / 10
                      for hs, g in zip(hits, gt)])
    print(f"recall@10: {recall:.4f}")

    rows = list(queries)
    lists = [q.tolist() for q in queries]
    ef, flt = args.ef, {"eq": {"g": 3}}

    def numpy_loop():
      for q in rows:
        c.search(q, k=10, ef=ef)

    def list_loop():
      for q in lists:
        c.search(q, k=10, ef=ef)

    def payload_loop():
      for q in rows:
        c.search(q, k=10, ef=ef, with_payload=True)

    def filter_loop():
      for q in rows:
        c.search(q, k=10, ef=ef, filter=flt)

    def rust_loop():
      c._search_loop(queries, k=10, ef=ef)

    modes = {"rust": rust_loop, "numpy": numpy_loop, "list": list_loop,
             "payload": payload_loop, "filter": filter_loop}
    report("SIFT", modes, len(queries), args.rounds)

    # The fixed cost per call, with almost no search work: a collection
    # of ten documents.
    tiny = db.create_collection("tiny", {"vector": {"dim": dim,
                                                    "metric": "l2"}})
    tiny.upsert(ids=range(10), vectors=base[:10])
    few = queries[:2000]
    few_rows = list(few)
    report("10 documents", {
      "rust": lambda: tiny._search_loop(few, k=10),
      "numpy": lambda: [tiny.search(q, k=10) for q in few_rows],
    }, len(few), args.rounds)

    t = time.perf_counter()
    for _ in range(args.rounds):
      c.search_batch(queries, k=10, ef=ef)
    took = (time.perf_counter() - t) / args.rounds
    print(f"search_batch: {len(queries) / took:,.0f} queries/s on "
          f"{os.cpu_count()} CPUs visible "
          f"(RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', '-')})")

if __name__ == "__main__":
  main()
