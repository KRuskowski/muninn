# Introduction

muninn is a vector database and full-text search engine that runs inside your program, or next to it as a small HTTP server. It stores documents that carry a vector (an embedding), any number of text fields and a JSON payload, and finds them by vector similarity, by keyword relevance, or by both at once.

```text
  your program ──▶ muninn library ──▶ data directory on local disk
  any language ──▶ muninn serve (HTTP/JSON) ──┘
```

## When to use it

muninn fits when you want search close to your data and your code:

- **Semantic search and retrieval for LLM applications (RAG).** Store chunks with their embeddings and text, then retrieve by meaning, by exact words (names, error codes, part numbers), or by both. Hybrid search usually finds more of what users mean than either side alone.
- **Search inside an application.** A desktop app, a service or a command-line tool gets fast search without running and operating a separate cluster.
- **Filtering on what you know.** Restrict any search to documents of one user, language, date range or category, with the filter applied while searching, so you always get as many results as you asked for.

muninn is a single-node database for one machine's disk. It does not replicate, shard or run across several machines, and its HTTP server is meant for the local machine or a trusted network (it can check users' permissions and sign them in through an identity provider, but does not encrypt traffic itself) (see [Running the server](operations/server.md)). If you need a distributed cluster, muninn is not that.

## What it offers

- **Vector search** with cosine, dot-product or Euclidean similarity: an approximate HNSW index for large collections, exact search for small ones, and optional compression to one byte or one bit per dimension.
- **Full-text search** ranked by BM25, the standard of Elasticsearch and Lucene, with optional accent folding, English stop words and stemming.
- **Hybrid search** that combines both in one query, by rank (reciprocal-rank fusion) or by a weighted blend of scores.
- **Search by meaning with plain text**: with an [embedding model](concepts/embeddings.md) such as `bge-small-en-v1.5`, muninn turns documents and questions into vectors itself, inside the database, with no separate service.
- **Filters** on payload fields: exact values, lists of values, number ranges, presence, nested fields, combined with and, or and not.
- **Durability**: every write goes to a write-ahead log first. You choose whether a write is confirmed once it is on disk, or a few milliseconds before, or when the operating system has it. Every batch of writes is all-or-nothing.
- **Three ways in**: a Rust library (`muninn-db` on crates.io), an HTTP/JSON server and command-line tool (`muninn`), and Python bindings (`muninn-vectordb` on PyPI).
- **Platforms**: Linux on x86-64 and ARM64, and Windows on x86-64.

## How fast

Measured on a dedicated 16-vCPU cloud machine (GCP c4-standard-16) against hnswlib, faiss, usearch and tantivy, all with the same settings on the same machine:

| workload | muninn | fastest other engine |
|---|---|---|
| SIFT1M vectors, recall@10 ≥ 0.95, one thread | 15,806 queries/s (22,465 with SQ8 compression) | faiss: 10,172 queries/s |
| NYTimes-256 vectors, recall@10 ≥ 0.9, one thread | 3,176 queries/s (5,476 with SQ8) | hnswlib: 2,146 queries/s |
| MS MARCO keyword search (1M passages), one thread | 1,990 queries/s, 99% within 2.3 ms | tantivy: 1,089 queries/s, 99% within 5.5 ms |

Through the whole database (durable writes, flushes, merges, then search), vector search runs 2-7% and keyword search about 2% slower than the bare indexes in this table. The [full benchmark report](https://github.com/KRuskowski/muninn/blob/main/crates/muninn-bench/results/2026-11-28-dedicated-vm/REPORT.md) has every dataset, thread count, recall level and build time, and [docs/BENCHMARKS.md](https://github.com/KRuskowski/muninn/blob/main/docs/BENCHMARKS.md) explains how to reproduce it on your own machine.

## How to read this guide

- [Installation](installation.md) and [Getting started](getting-started/index.md) get you from nothing to a working search in Rust, over HTTP, on the command line or in Python.
- [Concepts](concepts/index.md) explains what muninn stores and how searching, filtering and durability work. Read it before you design a schema.
- [Tuning](tuning.md) and [Operations](operations/index.md) are for when you go to production.
- [Reference](reference/index.md) lists every endpoint, command, option, error and limit.

Every Rust, HTTP, command-line and Python sample in this guide is run by muninn's test suite against a real database, and every output shown is what that run printed (timings aside).
