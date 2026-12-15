# Schemas

A schema says what a collection's documents contain and how they are indexed. It is fixed when the collection is created. A schema needs a vector field, at least one text field, or both.

| part | what it declares | default |
|---|---|---|
| vector field | the number of dimensions, the [similarity metric](vectors.md), the index and optional [compression](quantization.md) | no vector |
| text fields | the names of the fields searched by [keywords](text.md) | none |
| analyzer | how text is split into words, for every text field | lowercase only |
| filterable fields | the payload fields [filters](filters.md) can use, and the kind of value each holds | none |
| embedding model | the model that turns the documents' text into their vectors, so documents need no vector and searches can take text alone ([Embeddings](embeddings.md)) | none |

## In JSON

The HTTP API (`PUT /v1/collections/{name}`), the command line (`--create-schema FILE`) and the Python bindings take the schema as JSON:

```json
{
  "vector": {"dim": 384, "metric": "cosine", "index": "hnsw", "quantization": "none"},
  "text_fields": ["title", "body"],
  "analyzer": "english",
  "filterable": {"lang": "keyword", "year": "integer", "price": "float", "meta.public": "bool"}
}
```

| key | values | default |
|---|---|---|
| `vector` | an object, or leave it out (or `null`) for a text-only collection | none |
| `vector.dim` | 1 to 65536 (required) | |
| `vector.metric` | `cosine`, `dot` or `l2` | `cosine` |
| `vector.index` | `"hnsw"`, `"flat"`, or `{"kind": "hnsw", "m": 16, "ef_construction": 200}` | `hnsw` with `m` 16 and `ef_construction` 200 |
| `vector.quantization` | `none`, `sq8` or `binary` | `none` |
| `text_fields` | names of the full-text fields | `[]` |
| `analyzer` | `"default"`, `"english"`, or `{"fold_diacritics": bool, "english_stop_words": bool, "stemmer": "none" or "porter_english", "max_token_bytes": 255}` | `"default"` |
| `filterable` | `{"field": kind}` or `[{"name": "field", "kind": kind}]`; kinds are `keyword`, `integer`, `float` and `bool`; dotted names reach into nested objects | none |
| `embedding` | `{"model": "bge-small-en-v1.5", "fields": ["body"]}` and the other settings in [Embeddings](embeddings.md#creating-a-collection); with a known model, `vector` may be left out | none |

Unknown keys are refused, so a misspelt setting is an error rather than silently ignored. The server answers with the schema with every setting spelled out (see [Getting started with the HTTP server](../getting-started/http.md#create-a-collection)); that answer can be sent back to create an identical collection.

## In Rust

The same schema is built with methods:

```rust,ignore
{{#include ../../../crates/muninn/examples/tuning.rs:schema}}
```

```rust,ignore
{{#include ../../../crates/muninn/examples/filters.rs:schema}}
```

| JSON | Rust |
|---|---|
| `"vector": {"dim": 384, "metric": "cosine"}` | `Schema::vector(VectorField::hnsw(384, Metric::Cosine))` |
| `"index": "flat"` | `VectorField::flat(dim, metric)` |
| `"index": {"kind": "hnsw", "m": 32, "ef_construction": 400}` | `VectorField::hnsw(dim, metric).index(IndexKind::hnsw(32, 400))` |
| `"quantization": "sq8"` | `.quantization(Quantization::Sq8)` |
| text-only, `"text_fields": ["body"]` | `Schema::text(["body"])` |
| `"text_fields": [...]` next to a vector | `.text_fields([...])` |
| `"analyzer": "english"` | `.analyzer(AnalyzerConfig::english())` |
| `"filterable": {"lang": "keyword"}` | `.filterable(FieldSpec::keyword("lang"))` (also `integer`, `float`, `boolean`) |

`Schema::to_json` and `Schema::from_json` convert to and from the stored form, which spells out every setting (`filterable` as a list, `analyzer` as an object).

## Choosing

- **Dimensions** come from your embedding model, for example 384 for all-MiniLM-L6-v2 or 1536 for OpenAI's text-embedding-3-small.
- **Metric**: use the one your model was trained for; if unsure, `cosine`. See [Vectors and metrics](vectors.md).
- **Index**: keep `hnsw`. muninn searches small collections exactly anyway (see [Vectors and metrics](vectors.md#exact-and-approximate-search)); choose `flat` only if you always want exact results and the collection stays below roughly 50 000 documents.
- **Text fields**: one per kind of text whose matches you may want to tell apart or search separately, such as `title` and `body`.
- **Filterable fields**: declare every field you will filter on. Each costs a little disk space per document (about 6 bytes in our measurements) and nothing at search time unless used. Fields not declared are still stored in the payload and returned; they just cannot be filtered on.
