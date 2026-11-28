# Text fields and analyzers

A collection can have any number of text fields, declared in the schema. Each has its own inverted index, and a keyword search finds documents by the words in them, ranked by relevance.

## How matching works

A keyword query matches a document if the document contains **any** of the query's words. Matches are ranked with BM25, the ranking used by Elasticsearch and Lucene: a document scores higher when it contains rarer query words, contains them more often, and is shorter. With several text fields, a document scores its best field; `fields` limits the search to some of them.

```rust,ignore
{{#include ../../../crates/muninn/examples/search.rs:text}}
```

New documents are searchable as soon as `upsert` returns. Relevance statistics (how rare each word is) are computed over the whole collection, so scores do not depend on how the collection happens to be stored on disk. Like Lucene, the statistics still count deleted documents until background merging removes them, so scores can shift slightly after merges. Documents with equal scores come back in the order they were written.

A query may contain up to 1024 different words (repeating a word does not count); longer queries are refused with an error.

## Analyzers

Before text is indexed or searched, the **analyzer** splits it into words and normalises them. One analyzer applies to every text field of a collection, and it is stored with the collection, so documents and queries are always treated the same way.

| analyzer | what it does | example |
|---|---|---|
| `default` | splits text into words (runs of letters and digits, in any script; everything else separates words) and lowercases them | "CAFÉ" finds "Café"; "Добрый" finds "ДОБРЫЙ" |
| `english` | as `default`, plus accent folding, English stop words and Porter stemming | "cafe" finds "Café"; "runs" finds "running"; "the" alone finds nothing |

The parts can also be chosen one by one:

| setting | effect |
|---|---|
| `fold_diacritics` | ignores accents on Latin letters: "café" and "cafe", "Ünïcödé" and "unicode" match |
| `english_stop_words` | skips common English words such as "the", "and", "of", in documents and queries |
| `stemmer: "porter_english"` | reduces English words to their stem: "running", "runs" and "run" match |
| `max_token_bytes` | words longer than this (in UTF-8 bytes, default 255) are skipped |

```rust,ignore
{{#include ../../../crates/muninn/examples/text.rs:analyzers}}
```

```rust,ignore
{{#include ../../../crates/muninn/examples/text.rs:matching}}
```

In JSON, `"analyzer": "english"`, or an object such as `{"fold_diacritics": true}`; settings left out keep their default.

**Choosing.** For English text, `english` usually finds more of what users mean. For other languages, or a mix, use `default`, optionally with `fold_diacritics` if users type without accents. Stemming and stop words are English-only; on other languages they do more harm than good.

## Limitations

A word is a run of letters and digits; spaces, punctuation and symbols separate words. Languages written without spaces between words (Chinese, Japanese, Thai) are not split into words yet, so a whole run of such text is one word and a search only finds it as a whole. Phrase queries ("these words in this order") and required words are not supported; a query matches documents containing any of its words. For meaning rather than exact words, combine keyword search with vector search ([hybrid search](hybrid.md)).
