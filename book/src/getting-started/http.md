# Getting started with the HTTP server

`muninn serve` makes a database available over HTTP with JSON. Any language with an HTTP client can use it; this chapter uses curl.

## Start the server

```sh
{{#include ../../samples/http/00-serve.sh}}
```

It creates the directory `./data` if needed and listens on `127.0.0.1:7700`, so only programs on the same machine can reach it. Leave it running and use a second terminal for the rest. Stop it with Ctrl-C: it finishes the requests in progress, writes everything to disk and exits. Check that it is up:

```sh
{{#include ../../samples/http/01-health.sh}}
```

```json
{{#include ../../samples/http/01-health.out}}
```

## Create a collection

A collection is created with `PUT` and its [schema](../concepts/schema.md) as the body: here 3-dimensional vectors compared by cosine similarity, a text field `title`, and a payload field `lang` that searches can filter on.

```sh
{{#include ../../samples/http/02-create.sh}}
```

The answer describes the collection, with every setting spelled out, including the defaults you left out (an HNSW index with `m` 16, no compression, the default analyzer):

```json
{{#include ../../samples/http/02-create.out}}
```

Every request with a body needs `Content-Type: application/json`; the server refuses others, which protects it from web pages (see [Running the server](../operations/server.md)).

## Add documents

```sh
{{#include ../../samples/http/03-upsert.sh}}
```

```json
{{#include ../../samples/http/03-upsert.out}}
```

The batch is atomic: either every document is stored or, if one is invalid, none. When the response arrives the documents are searchable and on disk. `took_us` is the time the server spent, in microseconds. Writing a document with an existing id replaces it.

## Search

By vector, the two most similar documents:

```sh
{{#include ../../samples/http/04-vector.sh}}
```

```json
{{#include ../../samples/http/04-vector.out}}
```

By keywords; a document matches if it contains any of the words, and the best BM25 match comes first:

```sh
{{#include ../../samples/http/05-text.sh}}
```

```json
{{#include ../../samples/http/05-text.out}}
```

Both at once (hybrid), only English documents, with their payloads:

```sh
{{#include ../../samples/http/06-hybrid.sh}}
```

```json
{{#include ../../samples/http/06-hybrid.out}}
```

`score` is always "higher is better". In a hybrid search it is the fused score, and `vector_score` and `text_score` show what each side found (`null` if that side did not find the document). [Hybrid search and fusion](../concepts/hybrid.md) explains the numbers.

## Search by meaning

A collection can turn text into vectors itself, with an [embedding model](../concepts/embeddings.md) running inside the server. Fetch a model once (into `~/.local/share/muninn/models`, or the directory in `--models` / `MUNINN_MODELS`):

```sh
muninn model fetch bge-small-en-v1.5
```

Then name it in the schema; documents need only their text, and a search takes a string with a `mode`:

```sh
curl -X PUT localhost:7700/v1/collections/notes -H 'Content-Type: application/json' \
  -d '{"text_fields": ["body"], "embedding": {"model": "bge-small-en-v1.5"}}'
curl -X POST localhost:7700/v1/collections/notes/documents -H 'Content-Type: application/json' \
  -d '{"documents": [{"id": 1, "text": {"body": "The meeting moved to Thursday."}}]}'
curl -X POST localhost:7700/v1/collections/notes/search -H 'Content-Type: application/json' \
  -d '{"text": "when do we meet?", "mode": "hybrid", "k": 5}'
```

`mode` is `semantic` (by meaning), `hybrid` (meaning and keywords, fused) or `keyword` (the default). These commands need the model, so the guide's tests do not run them.

## Fetch and delete documents

```sh
{{#include ../../samples/http/07-get.sh}}
```

```json
{{#include ../../samples/http/07-get.out}}
```

The vector comes back normalised to length 1, because cosine collections store it that way. Deleting answers how many ids it received (`count`) and how many of them existed (`deleted`):

```sh
{{#include ../../samples/http/08-delete.sh}}
```

```json
{{#include ../../samples/http/08-delete.out}}
```

## Import many documents

For large imports, send a file with one document per line (newline-delimited JSON) to the bulk endpoint. It is streamed, so the file can be of any size:

```json
{{#include ../../samples/http/more.jsonl}}
```

```sh
{{#include ../../samples/http/09-bulk.sh}}
```

```json
{{#include ../../samples/http/09-bulk.out}}
```

Documents are stored in all-or-nothing batches of 1000 (change it with `?batch=N`). If a line is invalid the import stops there, and the error names the line and says how many documents before it were stored.

## When something is wrong

Errors have the same shape everywhere: a short code, a message saying exactly what is wrong, and a matching HTTP status (here 400):

```sh
{{#include ../../samples/http/10-error.sh}}
```

```json
{{#include ../../samples/http/10-error.out}}
```

[Errors and limits](../reference/errors.md) lists every code.

## Next steps

- [HTTP API reference](../reference/http-api.md): every endpoint and option.
- [Running the server](../operations/server.md): API keys, access from other machines, limits and shutdown.
