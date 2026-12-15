# Getting started on the command line

The `muninn` tool can import a file of documents into a database, search it and print statistics, without a server and without writing code. That is handy to try muninn on your own data, to load a database before starting the server, and in scripts.

## Describe the collection

A schema file says what the documents contain: here 3-dimensional vectors compared by cosine similarity, a text field `title`, and two payload fields to filter on, `lang` (a label) and `year` (a whole number). It is the same JSON that the HTTP API takes; see [Schemas](../concepts/schema.md).

```json
{{#include ../../samples/cli/schema.json}}
```

## Import documents

The documents are a file with one JSON document per line (JSONL):

```json
{{#include ../../samples/cli/docs.jsonl}}
```

Import them into the collection `docs` of the database in `./data`, creating the collection from the schema file:

```sh
{{#include ../../samples/cli/01-import.sh}}
```

```text
{{#include ../../samples/cli/01-import.out}}
```

On large files it shows its progress and speed every second. Documents are stored in all-or-nothing batches of 1000 (`--batch`); if a line is invalid, the import stops with an error that names the line and says how many documents were stored before it. At the end, the documents are written to on-disk segments (`--no-flush` skips that; they are safe in the write-ahead log either way). Importing into an existing collection works the same; with `--create-schema` its schema must then be the same as the file's.

The file name `-` reads standard input, so documents can come from another program:

```sh
{{#include ../../samples/cli/06-stdin.sh}}
```

```text
{{#include ../../samples/cli/06-stdin.out}}
```

(Importing documents again replaces them, so the collection still holds five documents.)

## Search

By keywords:

```sh
{{#include ../../samples/cli/02-text.sh}}
```

```json
{{#include ../../samples/cli/02-text.out}}
```

By vector and keywords together, from a vector in a JSON file (`[0.85, 0.2, 0.05]`), only documents from 2025 on, with their payloads:

```sh
{{#include ../../samples/cli/03-hybrid.sh}}
```

```json
{{#include ../../samples/cli/03-hybrid.out}}
```

The output is the same JSON as the HTTP API's search response. `--filter` takes the [filter language](../concepts/filters.md), `--fusion` the hybrid [fusion](../concepts/hybrid.md), `--fields` limits the text fields searched, and `--ef` sets the [search effort](../tuning.md).

## Search by meaning

With a collection that has an [embedding model](../concepts/embeddings.md), `--mode semantic` or `--mode hybrid` searches the text by meaning; documents imported without vectors get them from their text. Fetch the model once:

```sh
muninn model fetch bge-small-en-v1.5
muninn search --data data --collection notes --text "when do we meet?" --mode hybrid
muninn embed --model bge-small-en-v1.5 --query "when do we meet?"
```

`muninn embed` prints the vectors of texts, for use elsewhere. These commands need the model, so the guide's tests do not run them.

## Inspect and compact

`muninn stats` prints every collection's schema and statistics:

```sh
{{#include ../../samples/cli/04-stats.sh}}
```

```json
{{#include ../../samples/cli/04-stats.out}}
```

`muninn compact` merges a collection's on-disk parts into one and removes deleted documents for good. muninn also does this in the background, so you rarely need it; it is useful before you copy a database somewhere else, or to finish a bulk load with one optimised index.

```sh
{{#include ../../samples/cli/05-compact.sh}}
```

```text
{{#include ../../samples/cli/05-compact.out}}
```

## One program at a time

`import`, `search`, `stats` and `compact` open the data directory themselves, and a data directory can be open in only one program at a time. While `muninn serve` runs on `./data`, these commands fail with an "already open" error: stop the server first, or use the [HTTP API](http.md) instead.

Every command lists its options with `--help`; the [command-line reference](../reference/cli.md) has them all.
