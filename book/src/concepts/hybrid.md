# Hybrid search and fusion

A hybrid query has both a vector and keywords. muninn runs the vector search and the keyword search, then combines (fuses) the two result lists into one. In a collection with an [embedding model](embeddings.md), one string is enough: muninn embeds it for the vector side and searches its words on the keyword side (`Query::hybrid_text(text)`, `"mode": "hybrid"`). This usually finds more of what users mean than either side alone: the vector side understands meaning and paraphrases, the keyword side catches exact names, codes and rare terms that embeddings blur.

```rust,ignore
{{#include ../../../crates/muninn/examples/search.rs:hybrid}}
```

prints (from `crates/muninn/examples/search.rs`, whose four documents are about HNSW, BM25, hybrid search and quantization):

```text
{{#include ../../samples/rust/search.out:8:15}}
```

## How the lists are combined

Each side first retrieves its own candidates: by default `max(4 × k, 40)` documents, settable with `candidates`. Then one of two fusion methods ranks the union.

**Reciprocal-rank fusion (RRF)**, the default, scores a document by its rank in each list: `1 / (60 + rank)` per list it appears in, summed (rank 1 is the best; 60 is RRF's usual constant, settable as `k`). It ignores the raw scores entirely, so it needs no tuning and is not thrown off by BM25 scores and cosine similarities living on different scales. A document found by both sides beats one found by only one side, unless the latter ranks far higher. In the output above, "hybrid" and "bm25" are found by both sides and come first.

**Weighted fusion** normalises each list's scores to 0..1 (the best candidate of the list becomes 1, the worst 0) and adds them with your weights: `vector × normalised vector score + text × normalised text score`. A document missing from a list gets 0 for it. Use it when you know one side should count more, and check the results on your data: the normalisation depends on which candidates came back, so the worst candidate of each list always gets 0 for that side (in the output above, "bm25" is last on both sides, so its blended score is 0).

| | JSON (HTTP, CLI, Python) | Rust |
|---|---|---|
| RRF | `"fusion": "rrf"` or `{"rrf": {"k": 60}}` | `Fusion::Rrf { k: 60 }` (the default) |
| weighted | `"fusion": {"weighted": {"vector": 0.7, "text": 0.3}}` | `Fusion::Weighted { vector: 0.7, text: 0.3 }` |

## Reading the scores

- `score` is the fused score: higher is better, comparable only within one query's results.
- `vector_score` is the document's vector similarity if the vector side found it among its candidates, else empty (`null` in JSON).
- `text_score` is its BM25 score if the keyword side found it, else empty.

A filter applies to both sides, and `fields` limits the keyword side to some text fields. With several text fields a document scores its best field; `boost(field, weight)` multiplies one field's score first, so that a match in a title can count, say, four times as much as one in the body. Over HTTP and in Python it is `"boost": {"title": 4}`. Weights are numbers above 0 and at most one million (`Query::MAX_BOOST`); a boost of a field the query does not search (left out by `fields`, or a query without text) is refused rather than ignored.

**Fusing separate searches.** When the vectors and the text live in different collections (or databases), run a vector search on one and a keyword search on the other and combine them with `fusion.fuse(vector_hits, text_hits, k)` (for example `Fusion::default().fuse(...)`; in Python `muninn_db.Rrf().fuse(...)` or `muninn_db.fuse(...)`): the fusion a hybrid query uses, applied to the hits as the searches returned them. Hits are matched by id, so the same id in both lists is one document. To fuse the same candidates a hybrid query would, search each side for `Query::hybrid_candidates(k)` hits (`max(4 × k, 40)`); documents and scores then come out as from a hybrid query, except that documents with exactly equal fused scores come in the order they first appear in the lists (the vector list first) rather than in write order.

## Tips

- Start with RRF. Switch to weighted fusion only when you can measure that it helps on your queries.
- If good matches are missing from hybrid results although each side alone finds them, raise `candidates`: each side only contributes its top candidates.
- The keyword side matches documents containing **any** query word, so a long natural-language question still finds keyword matches; common words such as "the" are skipped with the `english` analyzer.
