# Vectors and metrics

A vector search returns the `k` documents whose vectors are most similar to the query vector. How "similar" is measured is the collection's **metric**, chosen in the schema.

## Metrics

| metric | similarity | score | use for |
|---|---|---|---|
| `cosine` | the angle between the vectors, ignoring their length | the cosine similarity, from -1 to 1; 1 is the same direction | most text and image embedding models; the safe default |
| `dot` | the dot product | the dot product; higher is more similar | models trained for dot-product similarity, or vectors already normalised to length 1 (then it equals cosine) |
| `l2` | the Euclidean distance | minus the squared distance; 0 is identical, more negative is farther | models and features where distance matters, such as SIFT image descriptors |

Scores are always "higher is better", whatever the metric, so results come back sorted by descending score. For `cosine`, vectors are normalised to length 1 when they are written, and the query when it is searched; a cosine search then costs exactly one dot product per vector compared. A vector of all zeros has no direction; it scores 0 against everything.

Use the metric your embedding model was trained with: its documentation says which. Mixing them up still returns results, just worse ones.

## Searching

```rust,ignore
{{#include ../../../crates/muninn/examples/search.rs:vector}}
```

Vector searches compare vectors with the fastest instructions the processor offers (AVX-512, AVX2 or NEON), chosen automatically when the program starts. Setting the environment variable `MUNINN_ISA` to `scalar`, `avx2`, `avx512` or `neon` limits that choice, for troubleshooting or comparisons.

## Exact and approximate search

muninn uses two kinds of vector index:

- **Exact (flat)**: compares the query with every vector. Always finds the true nearest neighbours, and for up to tens of thousands of vectors it is also the fastest way. It runs on all processor cores and visits only the documents that pass the filter.
- **Approximate (HNSW)**: a graph that links each vector to its close neighbours; a search walks the graph towards the query. It answers in microseconds even for millions of vectors, and finds almost all of the true nearest neighbours: on SIFT1M with the default settings, 97% of the true top 10 at the default search effort, 99% when searching with `ef` 128.

A collection uses both where each is best. Recently written documents are held in memory and always searched exactly; on disk, parts with fewer than 10 000 documents use an exact index, and larger ones get an HNSW graph if the schema asks for one (the default). So a small collection always returns exact results, and a large one returns fast, nearly exact results. [Tuning](../tuning.md) explains how to trade speed for accuracy with `m`, `ef_construction` and `ef`.

## Filtered vector search

A filter is applied while searching, not afterwards: the index skips documents that do not match and keeps looking until it has `k` that do. You therefore get `k` results whenever at least `k` documents match, however selective the filter. When a filter matches only a few thousand documents, muninn compares exactly those documents instead of walking the graph, which is both faster and exact. See [Payloads and filters](filters.md).
