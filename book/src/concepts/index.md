# Concepts

This part explains what muninn stores and how it searches, so you can design a schema and choose settings with confidence. It uses the Rust API for examples, but every idea applies the same to the HTTP API, the command line and Python; where the JSON form differs, both are shown.

- [Databases and collections](collections.md): how data is organised.
- [Schemas](schema.md): what a collection's documents contain, fixed when it is created.
- [Documents and ids](documents.md): writing, replacing, fetching and deleting.
- [Vectors and metrics](vectors.md): similarity search, exact and approximate.
- [Text fields and analyzers](text.md): keyword search and how words are matched.
- [Payloads and filters](filters.md): the filter language.
- [Hybrid search and fusion](hybrid.md): combining vector and keyword results.
- [Embeddings](embeddings.md): letting muninn turn text into vectors, and searching by meaning with plain text.
- [Quantization](quantization.md): compressed vectors for faster search.
- [Durability](durability.md): when a write is safe, and what a crash can lose.
- [Segments, flushes and compaction](storage.md): what happens to data after it is written.
