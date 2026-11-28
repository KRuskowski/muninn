# Getting started in Python

> **To be checked when the Python package lands.** The Python bindings are being written in [#33](https://github.com/KRuskowski/muninn/issues/33). This chapter follows their planned API, and its samples have not been run yet: the guide's test script runs them automatically as soon as `muninn_db` is installed. Names and details may still change.

Install the package (published on PyPI as `muninn-db`, imported as `muninn_db`):

```sh
pip install muninn-db
```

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

## numpy arrays

Vectors can be numpy arrays. For many documents, pass columns instead of dicts: the ids, a 2-D `float32` array with one row per document, and optionally `texts` and `payloads`. `search_batch` runs one search per row in parallel:

```python
{{#include ../../samples/python/numpy_columns.py:columns}}
```

```python
{{#include ../../samples/python/numpy_columns.py:batch}}
```

The bindings release Python's global interpreter lock while they search and write, so searches from several Python threads run in parallel.

## Errors

Failures raise exceptions derived from `muninn_db.MuninnError`, for example for a vector of the wrong dimension or a filter on an undeclared field. Their messages are the same as the [HTTP API's](../reference/errors.md).
