# Getting started in Python

Install the package (published on PyPI as `muninn-vectordb` from the 1.0.1 release on, imported as `muninn_db`; until then, [build it from source](../installation.md#python-package)):

```sh
pip install muninn-vectordb
```

Every sample on this page is run by muninn's test suite, and the output shown is what it printed. The package's own README (`python/README.md`) documents every method and argument.

## Open a database and create a collection

A database is a directory; using it in a `with` block closes it at the end. The schema is the same JSON as in the [HTTP API](http.md) and the [command line](cli.md), written as a dict: 3-dimensional vectors compared by cosine similarity, a text field `title`, and a payload field `lang` that searches can filter on. `get_or_create_collection` creates the collection on the first run and reuses it afterwards.

```python
{{#include ../../samples/python/quickstart.py:open}}
```

## Add documents

Documents are dicts with an `id` (an `int` or a `str`), a `vector`, `text` per field and a JSON-compatible `payload`. A batch is atomic, and writing an existing id replaces that document.

```python
{{#include ../../samples/python/quickstart.py:upsert}}
```

## Search

```python
{{#include ../../samples/python/quickstart.py:search}}
```

It prints:

```text
{{#include ../../samples/python/quickstart.out}}
```

`search` takes a `vector`, a `text` or both (hybrid), plus `k`, a `filter` in the [filter language](../concepts/filters.md), `fusion`, `fields`, `with_payload`, and the [tuning](../tuning.md) parameters `ef`, `rerank` and `candidates`. Each hit has `id`, `score`, `vector_score`, `text_score` and, on request, `payload`.

## Search by meaning

A collection with an [embedding model](../concepts/embeddings.md) makes the vectors from the text, and searches take a string:

```python
import muninn_db

muninn_db.fetch_model("bge-small-en-v1.5")   # once, about 130 MB
with muninn_db.Database.open("data") as db:
  notes = db.get_or_create_collection("notes", {
    "text_fields": ["body"],
    "embedding": {"model": "bge-small-en-v1.5"},
  })
  notes.upsert([{"id": 1, "text": {"body": "The meeting moved to Thursday."}}])
  for hit in notes.search(text="when do we meet?", mode="hybrid", k=5):
    print(hit.id, hit.score)

vectors = muninn_db.embed(["any text"], model="bge-small-en-v1.5")
```

`mode` is `"semantic"` (by meaning), `"hybrid"` (meaning and keywords) or `"keyword"` (the default). `muninn_db.embed` and `muninn_db.Embedder` turn text into numpy vectors without a collection. This sample needs the model, so the guide's tests do not run it.

## numpy arrays

Vectors can be numpy arrays. For many documents, pass columns instead of dicts: the ids, a 2-D `float32` array with one row per document, and optionally `texts` and `payloads`. `search_batch` runs one search per row in parallel:

```python
{{#include ../../samples/python/numpy_columns.py:columns}}
```

```python
{{#include ../../samples/python/numpy_columns.py:batch}}
```

A float32 array is read directly from its memory; other arrays and lists are converted first. Every `upsert` call is atomic unless you pass `batch_size`, which makes each batch of that many documents atomic instead.

## Threads and processes

The bindings release Python's global interpreter lock while they search and write, so searches from several Python threads run in parallel. A database directory can be open in one process at a time. A child process created with `fork` cannot use the parent's `Database` (it raises `ForkedProcessError`); open the database in the process that uses it, and start child processes with the `"spawn"` or `"forkserver"` method if they need it.

Processes that only read can keep the database open while another process writes it: open with `Database.open(path, read_only=True, beside_writer=True)`, and call `db.refresh()` whenever you want to see what the writer wrote since (it returns whether anything changed, and is cheap when nothing did). Each refresh shows every collection in a consistent state, every write whole; a collection the writer dropped raises `NotFoundError` afterwards.

## Errors

Failures raise exceptions derived from `muninn_db.MuninnError`, most also from the built-in exception that fits: `InvalidArgumentError` (a `ValueError`) for a vector of the wrong dimension or a filter on an undeclared field, `NotFoundError` (a `LookupError`) for an unknown collection, `AlreadyExistsError`, `CorruptionError`, `UnsupportedError` for data written by a newer muninn, `UnavailableError`, `DatabaseClosedError`, `ForkedProcessError`, and `StorageError` (an `OSError`) with `DatabaseLockedError` for a directory open elsewhere. Wrong Python types raise `TypeError`. The messages are the same as the [HTTP API's](../reference/errors.md).
