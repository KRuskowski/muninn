# Quantization

Quantization stores a compressed copy of every vector next to the original. A search first compares the query with the compressed copies, which means reading far less memory, then re-scores the best candidates with the original vectors. Searches get faster while accuracy stays almost the same.

| quantization | compressed copy | first pass compares | best for |
|---|---|---|---|
| `none` | none | the original 4-byte numbers | small collections; the most accurate |
| `sq8` | 1 byte per dimension | 1-byte codes, re-scored with the originals | most collections with an HNSW index; a safe speed-up |
| `binary` | 1 bit per dimension | bit patterns (Hamming distance), re-scored with the originals | high-dimensional embeddings (hundreds of dimensions or more) whose models tolerate it; measure recall first |

Set it in the schema: `"quantization": "sq8"` in JSON, `VectorField::hnsw(dim, metric).with_quantization(Quantization::Sq8)` in Rust.

## What it gains

On the benchmarks, SQ8 answers 1.3 to 1.7 times as many queries per second at the same accuracy: on SIFT1M, at 95% of the true top 10, 22,465 instead of 15,806 queries per second on one thread, and on NYTimes-256 at 90%, 5,476 instead of 3,176 (see the [benchmark report](https://github.com/KRuskowski/muninn/blob/main/crates/muninn-bench/results/2026-11-28-dedicated-vm/REPORT.md)).

## What it costs

- **Disk and memory**: the original vectors are kept for re-scoring, so quantization adds to the space vectors take rather than replacing it: `sq8` adds 1 byte per dimension (25% more than the vectors alone), `binary` 1 bit per dimension (3%). What it saves is memory bandwidth during the search. See [Sizing](../operations/sizing.md).
- **Accuracy**: candidates are chosen with compressed vectors, so a true neighbour can be missed when its compressed copy is not good enough. Re-scoring more candidates fixes most of that: `rerank` (default 4 × `k` for `sq8`, 16 × `k` for `binary`) sets how many.

```rust,ignore
{{#include ../../../crates/muninn/examples/tuning.rs:search}}
```

## Details

- Quantization applies to the on-disk parts of a collection. Recently written documents, still in memory, are always compared exactly.
- SQ8 learns the range of every dimension from the data. A few vectors with extreme values do not spoil it: such vectors are recognised and scored with their original values. If extreme values are too common for the compressed copies to help, muninn falls back to exact comparisons by itself, so results stay accurate.
- Quantization is chosen when the collection is created and cannot be changed later.
