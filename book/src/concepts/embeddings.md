# Embeddings: searching by meaning

A vector search finds documents whose vectors are close to the query's. Those vectors usually come from an *embedding model*: a neural network that turns a text into a vector so that texts with similar meaning get nearby vectors, even when they share no words ("when do we meet?" finds "the meeting moved to Thursday").

muninn can run the embedding model itself, inside the database: give a collection an embedding model, and

- documents written without a vector get one computed from their text, before they are stored;
- searches can take a plain string, searched by meaning (`semantic`) or by meaning and keywords together (`hybrid`).

Nothing else has to run beside muninn: no Python, no model server, no API key. The model runs on the processor, in the same process (the `muninn` server, your Rust program or your Python program), on [ONNX Runtime](https://onnxruntime.ai), Microsoft's engine for running such models, which muninn's packages bring along (see [ONNX Runtime](#onnx-runtime) below).

## Known models

muninn knows these models by name. `muninn model fetch <name>` downloads one (from Hugging Face, at a fixed revision) and checks every file against its published SHA-256; `muninn model list` shows them and which you have.

| name | dimensions | size | good for |
|---|---|---|---|
| `bge-small-en-v1.5` | 384 | 128 MiB | English retrieval: notes, documents, chat transcripts. Fast, good quality for its size. The usual choice. |
| `bge-small-en-v1.5-int8` | 384 | 64 MiB | the same model with its numbers rounded to 8-bit integers (the export `Qdrant/bge-small-en-v1.5-onnx-Q`): half the size, almost the same results; the model [fastembed](https://github.com/qdrant/fastembed) uses for `BAAI/bge-small-en-v1.5`, and muninn makes the very same vectors from it, so an index made with fastembed stays valid |
| `bge-base-en-v1.5` | 768 | 418 MiB | English retrieval, better quality, about three times slower |
| `all-MiniLM-L6-v2` | 384 | 87 MiB | general English similarity, the fastest (6 layers); texts up to 256 tokens |

Each comes with the settings its authors prescribe: how token vectors are pooled (`cls` for the BGE models, `mean` for MiniLM), normalisation, the token limit (longer texts are cut at the end), and the prefix put in front of queries (the BGE models expect `Represent this sentence for searching relevant passages: ` before a query and nothing before a document). muninn adds the prefixes itself; you write plain text.

Other models of the same family work too: a BERT-family encoder exported to ONNX (as many models on Hugging Face are, in their `onnx/` folder), with its `tokenizer.json` and `config.json`. Put the three files in a directory in the models directory (the ONNX file named `model.onnx`) and give the collection its pooling and prefixes from the model's card.

## The models directory

Models live in one directory, one subdirectory per model, named like the model:

```text
~/.local/share/muninn/models/bge-small-en-v1.5/model.onnx
                                               tokenizer.json
                                               config.json
```

The default is `muninn/models` in your data directory (`~/.local/share` on Linux, `%LOCALAPPDATA%` on Windows). Set another with the environment variable `MUNINN_MODELS`, the command-line option `--models DIR`, `Options::models_dir` in Rust or `models_dir=` in Python. The Docker image uses `/models` (mount a volume there to keep the models; `docker run --rm -v muninn-models:/models kruskowski/muninn model fetch bge-small-en-v1.5` fetches one).

muninn never downloads anything on its own. A collection whose model is missing still opens, and everything that needs no model works: searches by vector and by keywords, reading documents, writing documents that carry a vector. Writing a document without a vector, or searching by meaning, fails with an error that says which model is missing and how to fetch it (HTTP `503 unavailable`); once the model is there, the same collection embeds again, without a restart.

## One collection, one model

A collection records the SHA-256 (a fingerprint) of each of the model's three files when it is created, and only ever embeds with exactly those files. If any of them changes in the models directory (another version of the model under the same name, a damaged download), the collection refuses to embed and says so, rather than mixing vectors of two models, which would silently ruin its search results. Vectors you provide yourself are stored as they are, without checks: you can still bring your own.

Vectors are computed before a write is logged, so the write-ahead log holds them. Recovering after a crash, opening a backup or copying the data to another machine never needs the model.

Collections with an embedding model are new in muninn 1.3: older versions refuse to open them (and leave them unchanged). Collections without one are not affected.

## Creating a collection

Over HTTP, with the command line (`--create-schema`) or in Python, the schema names the model. With a known model the vector field can be left out: it gets the model's dimension, cosine similarity and an HNSW index.

```json
{
  "text_fields": ["title", "body"],
  "embedding": {"model": "bge-small-en-v1.5", "fields": ["body"]}
}
```

`fields` are the text fields whose text is embedded (joined by line breaks, in that order); the default is every text field. All settings, for a model muninn does not know:

| key | meaning | default |
|---|---|---|
| `model` | a known model, or a directory name under the models directory | required |
| `fields` | the text fields embedded | all text fields |
| `pooling` | `cls` or `mean` | the known model's; required otherwise |
| `normalize` | scale vectors to length 1 | the known model's, else `true` |
| `max_tokens` | tokens per text; longer texts are cut | the known model's, else 512 |
| `query_prefix`, `document_prefix` | put in front of queries and documents | the known model's, else none |
| `sha256` | `{"model": ..., "tokenizer": ..., "config": ...}`: the SHA-256 of `model.onnx`, `tokenizer.json` and `config.json` | the known model's; else read from the files when the collection is created (the model must be there then) |

In Rust:

```rust,ignore
use muninn::{Database, Embedding, Metric, Options, Query, Schema, VectorField, Document};

let db = Database::open("data", Options::default())?;
let notes = db.create_collection(
  "notes",
  Schema::vector(VectorField::hnsw(384, Metric::Cosine))
    .text_fields(["title", "body"])
    .embedding(Embedding::known("bge-small-en-v1.5")?.fields(["body"])),
)?;
notes.upsert(&[Document::new(1u64).text("body", "the meeting moved to Thursday")])?;
let hits = notes.search(&Query::hybrid_text("when do we meet?").k(5))?;
```

Running models needs the `embed` feature of the `muninn-db` crate (`cargo add muninn-db --features embed`); the `muninn` program, the Docker image and the Python package have it. Without the feature, such collections still open and work with vectors you provide.

## Searching

| | by meaning | meaning and keywords |
|---|---|---|
| HTTP | `{"text": "...", "mode": "semantic"}` | `{"text": "...", "mode": "hybrid"}` |
| command line | `muninn search --text "..." --mode semantic` | `--mode hybrid` |
| Python | `c.search(text="...", mode="semantic")` | `mode="hybrid"` |
| Rust | `Query::semantic("...")` | `Query::hybrid_text("...")` |
| MCP (`search_text`) | `"mode": "semantic"` | the default in collections with a model |

Text alone without `mode` is still a keyword search, as before. `hybrid` fuses the two result lists like any [hybrid search](hybrid.md), and is usually the best choice: meaning finds paraphrases, keywords catch exact names and codes.

AI agents using muninn's [MCP server](../operations/mcp.md) search by meaning without doing anything special: `search_text` is hybrid in every collection with a model, and `list_collections` tells them which collections have one.

## Embedding without a collection

To turn text into vectors for your own use:

```sh
muninn embed --model bge-small-en-v1.5 "the meeting moved to Thursday"
muninn embed --model bge-small-en-v1.5 --query "when do we meet?"
```

prints `{"dim": 384, "model": ..., "sha256": {...}, "vectors": [[...]]}`; without texts it reads one text per line of standard input. In Python, `muninn_db.embed(texts, model="bge-small-en-v1.5")` returns a numpy array (`query=True` for queries), and `muninn_db.Embedder` loads any model with its settings; `muninn_db.fetch_model(name)` downloads a known one. In Rust, `muninn::embed::Embedder` (crate `muninn-embed`).

## ONNX Runtime

The models run on [ONNX Runtime](https://onnxruntime.ai), Microsoft's engine for neural networks, which muninn loads as a library when the first model is opened. muninn's own packages bring it along, always Microsoft's release of one version (1.32.0), checked against its published fingerprint when the package is built:

| you use | ONNX Runtime |
|---|---|
| the `muninn` program (release archives for Linux x86-64, Linux ARM64, Windows x86-64) | `libonnxruntime.so` / `onnxruntime.dll` beside the program, with Microsoft's licence; on Windows also the Visual C++ runtime files it needs |
| the Docker image | `/usr/local/lib/libonnxruntime.so` |
| the Python package from PyPI | inside the package (`muninn_db/onnxruntime/`) |
| the Python package built from source | the library of the `onnxruntime` Python package if it is installed, else `ORT_DYLIB_PATH` |
| the `muninn-db` crate with the `embed` feature | your program's: put the library beside it or set `ORT_DYLIB_PATH` |

Everywhere, the environment variable `ORT_DYLIB_PATH` names the library file to use instead (ONNX Runtime 1.17 or newer). Without a usable library, embedding fails with an error saying where muninn looked and how to provide one; everything else works. `muninn_db.onnxruntime_version()` (Python) and `muninn_embed::onnxruntime_version()` (Rust) show which library is in use.

## Speed and resources

The model runs on threads of its own: by default half the processors, at most 8, so that a large import leaves room for searches and other programs (`--embed-threads`, `Options::embed_threads`; one run of the model uses them all, and concurrent writes take turns). The model is shared by every collection using the same files, settings and thread count, and loaded once (its files' size in memory, plus what ONNX Runtime prepares) when it is first needed, not when the database opens.

The vectors agree with the reference implementations: with Hugging Face `transformers` and `sentence-transformers` for the float32 models (cosine similarity 1.0000000 to seven digits on muninn's test texts, the same token ids), and with fastembed 0.9.1 for `bge-small-en-v1.5-int8`, where they are identical, bit for bit, when both use the same ONNX Runtime version on the same processor. On one machine they did not depend on the number of threads in muninn's tests; ONNX Runtime does not promise that, nor the same last bits on other processors.

Embedding is by far the slowest part of a write: writing documents without vectors runs at the speed of the model (see `docs/BENCHMARKS.md` for numbers), while everything else in muninn is unchanged.
