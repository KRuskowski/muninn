# Sizing memory and disk

## Disk

A collection's disk use is the sum of its parts. Per document, with the default HNSW index (`m` 16):

| part | bytes per document |
|---|---|
| vectors | 4 × dimensions |
| HNSW graph | about 8 × `m` + 30, so about 160 for `m` 16 |
| SQ8 codes (with `"quantization": "sq8"`) | 1 × dimensions |
| binary codes (with `"quantization": "binary"`) | dimensions / 8 |
| stored documents | about the size of the document's text and payload as JSON |
| id lookup | about 50 for numeric ids; more for long string ids |
| keyword index | about 2 to 3 per word of text |
| filter index | a few per filterable field |

Measured for 100 000 documents, each with a 128-dimensional vector, a text field of 11 words and a payload with 2 filterable fields, after compaction:

| file | `none` | `sq8` | `binary` |
|---|---|---|---|
| vectors and graph (`.vec`) | 666 B | 798 B | 682 B |
| stored documents (`.docs`) | 102 B | 102 B | 102 B |
| id lookup (`.ids`) | 50 B | 50 B | 50 B |
| keyword index (`.t0`) | 30 B | 30 B | 30 B |
| filter index (`.pidx`) | 13 B | 13 B | 13 B |
| **total per document** | **859 B** | **991 B** | **875 B** |

So 1 million such documents take about 860 MB; with 768-dimensional embeddings, vectors dominate and it is about 3.4 GB.

Beyond the live data, a collection temporarily needs:

- **The write-ahead log** for writes not yet in segments: at most about one memtable's worth (50 000 documents or 256 MiB by default) per frozen or active memtable. It is emptied after each flush.
- **Room for merges.** A merge writes its output before it deletes its inputs, so it needs free space about the size of the segments it merges. Background merges are bounded (4 000 000 documents); an explicit `compact` merges the whole collection, so keep free space about the size of the largest collection.
- **Deleted documents** until merges remove them.

## Memory

Segments are memory-mapped: the operating system keeps the parts in use in memory (the page cache) and can drop them under memory pressure. A process's resident memory therefore looks large but is mostly reclaimable cache.

- **For fast vector search**, the vector files (vectors, graph and codes) of the collections you search should fit in memory. An HNSW search touches graph neighbours and vectors all over the file; when they must be read from disk, searches get many times slower. With SQ8, the codes and graph are read during the search and only the re-scored candidates' full vectors, so it degrades more gracefully.
- **For keyword search**, the keyword index files are small (about 2 to 3 bytes per word) and usually fit easily.
- **Memtables** hold recent documents in memory: up to `memtable_max_docs` (50 000) documents or `memtable_max_bytes` (256 MiB) per collection, and up to three memtables per collection while flushes are pending.
- **Building an index** during flushes and merges needs working memory in addition, for the vectors and graph being built.
- **Locked memory** (`--lock-memory`) is the size of all segment files, plus room for growth and for merges, which keep their inputs locked until the merged segment replaces them. It is taken away from everything else on the machine; see [Keeping data in RAM](memory.md).

`resident_bytes` in the statistics, and `muninn_collection_resident_bytes` in the metrics, show how much of each collection's files is in memory right now.

In the measurement above, the process peaked at 230 MB of resident memory while loading and compacting 100 000 documents, with the defaults.

## CPU

Searches use all cores: several queries in parallel, and one query over several segments in parallel. Index builds during flushes and merges use all cores too. For throughput figures on a 16-core machine, see the [Introduction](../introduction.md#how-fast); per core, expect thousands to tens of thousands of vector searches per second depending on dataset and accuracy target.
