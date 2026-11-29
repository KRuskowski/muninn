# Tuning

muninn's defaults are chosen to be good for most collections: change them when you have measured a reason to. Approximate search trades accuracy for speed, so always look at both. Measure **recall** (the fraction of the true top `k` that a search returns) by comparing results with an exact search on a sample of your own queries: build a second collection with `"index": "flat"`, or use a collection small enough to be searched exactly.

## Search effort: `ef`

`ef` is the length of the candidate list an HNSW search keeps while walking the graph (default 64, or `k` if larger). Larger is more accurate and slower; it is set per query, so you can try values without rebuilding anything.

On SIFT1M (1 million 128-dimensional vectors, `m` 16, `ef_construction` 200, one thread, the bare index on a 16-vCPU cloud machine):

| `ef` | recall@10 | queries per second |
|---|---|---|
| 16 | 0.815 | 35,837 |
| 32 | 0.915 | 21,782 |
| 64 (default) | 0.969 | 12,510 |
| 128 | 0.992 | 6,920 |
| 256 | 0.998 | 3,735 |

How much recall a given `ef` buys depends on the data: on GloVe-100, a harder dataset, `ef` 64 reaches 0.78 and `ef` 384 reaches 0.92 (see the [benchmark report](https://github.com/KRuskowski/muninn/blob/main/crates/muninn-bench/results/2026-11-28-dedicated-vm/REPORT.md)). Set it with `"ef": 128` in an HTTP search, `--ef 128` on the command line, `.ef(128)` in Rust, `ef=128` in Python.

`ef` has no effect on parts of a collection that are searched exactly (the memtable, and segments below 10 000 documents).

## Graph: `m` and `ef_construction`

Set in the schema, so they need a new collection to change.

- **`m`** (default 16, 2 to 256): how many neighbours each vector links to (twice as many on the bottom layer). Larger values give higher recall at high accuracy targets and on hard, high-dimensional data, at the cost of memory (about 8 × `m` bytes per vector for the bottom layer) and build time. 16 to 32 covers most uses; consider 32 to 48 for embeddings with many hundreds of dimensions when you need recall above 0.95.
- **`ef_construction`** (default 200): the candidate list used while building. Larger builds a better graph, slower. Raising it beyond a few hundred rarely helps.

```rust,ignore
{{#include ../../crates/muninn/examples/tuning.rs:schema}}
```

## Compressed vectors: `rerank`

With `sq8` or `binary` [quantization](concepts/quantization.md), `rerank` sets how many candidates found with the compressed vectors are re-scored with the original ones (default 4 × `k` for `sq8`, 16 × `k` for `binary`). Raise it if recall is lower than without quantization; it costs one exact comparison per candidate.

```rust,ignore
{{#include ../../crates/muninn/examples/tuning.rs:search}}
```

## Hybrid: `candidates`

For [hybrid search](concepts/hybrid.md), `candidates` sets how many results each side retrieves before fusion (default `max(4 × k, 40)`). Raise it if good matches found by one side alone are missing from the fused results.

## Writing: batches, durability and memory

- **Batch sizes.** Each `upsert` call is one log write and, with the default durability, one disk flush. Batches of 1000 or more load data many times faster than single documents. `muninn import --batch` and the HTTP bulk endpoint's `?batch=` (default 1000 both) set it for files.
- **Durability.** For bulk loads you can repeat, `--durability batch` or `none` avoids waiting for the disk on every batch; see [Durability](concepts/durability.md).
- **Memtable size.** `memtable_max_docs` (default 50 000) and `memtable_max_bytes` (256 MiB) bound how much a collection keeps in memory before writing a segment. Larger memtables mean fewer, larger segments and fewer merges, at the cost of memory (up to three memtables per collection can exist while flushes are pending) and of exact search over more recent documents.
- **After a bulk load**, `compact` merges everything into one segment with one graph, which searches fastest.

```rust,ignore
{{#include ../../crates/muninn/examples/tuning.rs:options}}
```

```rust,ignore
{{#include ../../crates/muninn/examples/tuning.rs:load}}
```

## First searches: preload and memory locking

Segment files are read from disk the first time a search needs them, so right after a start, and after the OS dropped them under memory pressure, searches wait for the disk. `preload` reads every collection into RAM when the database opens, so the first searches are as fast as later ones; `lock_memory` also keeps it there, so it can never be paged out. Both only change caching, never what is written to disk. See [Keeping data in RAM](operations/memory.md) for when to use them, the memory limits involved and the numbers.

## Threads

- Searches and index builds use a shared pool with one thread per CPU core. One search runs on several cores when the collection has several parts or is searched exactly; many concurrent searches share the pool. The environment variable `RAYON_NUM_THREADS` limits the pool, for example to leave cores for other programs.
- The server's `--threads` sets the threads handling network connections (default one per core); requests do their search work outside them.
- Writes to one collection are applied in order; writers to different collections, and several writers to one collection in `each` mode, run in parallel and share disk flushes.

## Background merging

The defaults suit most workloads; they are [configuration](reference/configuration.md) options in Rust: `merge_factor` (segments merged at a time, 4), `compact_deleted_ratio` (rewrite a segment once this fraction of it is deleted, 0.3), `max_merge_docs` (largest segment background merging builds, 4 000 000), `merge_idle_delay` (how long after the last write graphless segments are merged anyway, 1 s), `hnsw_min_docs` (segments smaller than this are searched exactly, 10 000), and `auto_compact` to turn background merging off (`--no-auto-compact` on the command line), for example to merge only at quiet times with `compact`.
