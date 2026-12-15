"""Collection schemas.

A schema fixes, when a collection is created, what its documents hold:
an optional vector field, named text fields, the payload fields that
filters can use, and optionally the embedding model that turns the
documents' text into their vectors. Write it with the classes here or
as a dict in the form the HTTP API uses (see docs/API.md):

    Schema(
      vector=VectorField(384, metric="cosine"),
      text_fields=["title", "body"],
      analyzer="english",
      filterable={"lang": "keyword", "year": "integer"},
      embedding=Embedding("bge-small-en-v1.5", fields=["body"]),
    )

    {
      "vector": {"dim": 384, "metric": "cosine"},
      "text_fields": ["title", "body"],
      "analyzer": "english",
      "filterable": {"lang": "keyword", "year": "integer"},
      "embedding": {"model": "bge-small-en-v1.5", "fields": ["body"]},
    }

With a known embedding model the vector field may be left out: it gets
the model's dimension, cosine similarity and an HNSW index.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

from .errors import InvalidArgumentError

__all__ = ["Analyzer", "Embedding", "Flat", "Hnsw", "Schema", "VectorField"]

@dataclasses.dataclass(frozen=True)
class Hnsw:
  """An HNSW graph index: approximate and fast at any size.

  Attributes:
    m: Neighbours per node (2 to 128); more is more accurate, larger and
      slower to build.
    ef_construction: Candidate-list size while building.
  """

  m: int = 16
  ef_construction: int = 200

  def to_dict(self) -> Dict[str, Any]:
    return {"kind": "hnsw", "m": self.m,
            "ef_construction": self.ef_construction}

@dataclasses.dataclass(frozen=True)
class Flat:
  """An exact (brute-force) index: best below roughly 50 000 vectors."""

  def to_dict(self) -> Dict[str, Any]:
    return {"kind": "flat"}

@dataclasses.dataclass(frozen=True)
class VectorField:
  """The vector field of a schema.

  Attributes:
    dim: Dimensions of every vector, 1 to 65536.
    metric: "cosine", "dot" or "l2".
    index: `Hnsw()` (default), `Flat()`, or "hnsw" / "flat".
    quantization: "none", "sq8" (one byte per dimension) or "binary"
      (one bit); the best candidates are re-scored exactly.
  """

  dim: int
  metric: str = "cosine"
  index: Union[Hnsw, Flat, str] = dataclasses.field(default_factory=Hnsw)
  quantization: str = "none"

  def to_dict(self) -> Dict[str, Any]:
    index: Any = self.index
    if isinstance(index, (Hnsw, Flat)):
      index = index.to_dict()
    return {"dim": self.dim, "metric": self.metric, "index": index,
            "quantization": self.quantization}

@dataclasses.dataclass(frozen=True)
class Analyzer:
  """How text is split into searchable terms (for every text field).

  Text is always lowercased and split on Unicode word boundaries.

  Attributes:
    fold_diacritics: Ignore accents ("café" matches "cafe").
    english_stop_words: Skip common English words such as "the".
    stemmer: "none" or "porter_english" ("running" matches "run").
    max_token_bytes: Longer words are skipped.
  """

  fold_diacritics: bool = False
  english_stop_words: bool = False
  stemmer: str = "none"
  max_token_bytes: int = 255

  @classmethod
  def english(cls) -> Analyzer:
    """Accent folding, English stop words and Porter stemming."""
    return cls(True, True, "porter_english")

  def to_dict(self) -> Dict[str, Any]:
    return dataclasses.asdict(self)

@dataclasses.dataclass(frozen=True)
class Embedding:
  """The embedding model of a collection: documents written without a
  vector get one computed from their text, and searches can take text
  alone (`Collection.search(text=..., mode="semantic")` or
  `mode="hybrid"`).

  The model is a directory named `model` under the models directory
  (the database option `models_dir`, else `muninn_db.models_dir()`)
  holding model.onnx, tokenizer.json and config.json.
  `muninn_db.fetch_model(name)` downloads a known model there. The
  collection records the SHA-256 of the three files and never embeds
  with other files.

  Attributes:
    model: A known model's name (see `muninn_db.known_models()`), or the
      name of a directory holding another BERT-family model in the
      Hugging Face layout (then `pooling` is needed).
    fields: The text fields embedded, joined by line breaks (default: all
      text fields).
    pooling: "cls" or "mean"; for known models it is their own.
    normalize: Scale vectors to length 1 (default: the model's, or True).
    max_tokens: Tokens per text; longer texts are cut (default: the
      model's, or 512).
    query_prefix: Put in front of search queries (default: the model's).
    document_prefix: Put in front of documents (default: the model's).
    sha256: The expected SHA-256 of the model's files, as a dict with the
      keys "model" (model.onnx), "tokenizer" (tokenizer.json) and
      "config" (config.json) (default: the known model's, or read from
      the files at creation).
  """

  model: str
  fields: Optional[Sequence[str]] = None
  pooling: Optional[str] = None
  normalize: Optional[bool] = None
  max_tokens: Optional[int] = None
  query_prefix: Optional[str] = None
  document_prefix: Optional[str] = None
  sha256: Optional[Mapping[str, str]] = None

  def to_dict(self) -> Dict[str, Any]:
    """The settings that are set, as the HTTP API's schema has them."""
    d = {k: v for k, v in dataclasses.asdict(self).items()
         if v is not None}
    if "fields" in d:
      d["fields"] = list(d["fields"])
    if "sha256" in d:
      d["sha256"] = dict(d["sha256"])
    return d

_EMBEDDING_KEYS = tuple(f.name for f in dataclasses.fields(Embedding))

@dataclasses.dataclass(frozen=True)
class Schema:
  """What a collection stores and how it is indexed. Fixed at creation.

  A schema needs a vector field, at least one text field, or both.

  Attributes:
    vector: The vector field, or None for a text-only collection.
    text_fields: Names of the full-text fields.
    analyzer: `Analyzer`, "default" (lowercase only) or "english".
    filterable: Payload fields usable in filters, as
      `{name: kind}` with kind "keyword", "integer", "float" or "bool".
      Dotted names ("meta.lang") reach into nested objects.
    embedding: The model that makes the vectors from the text
      (`Embedding`, or a dict of its settings), or None.
  """

  vector: Optional[VectorField] = None
  text_fields: Sequence[str] = ()
  analyzer: Union[Analyzer, str] = dataclasses.field(default_factory=Analyzer)
  filterable: Mapping[str, str] = dataclasses.field(default_factory=dict)
  embedding: Optional[Union[Embedding, Mapping[str, Any]]] = None

  def to_dict(self) -> Dict[str, Any]:
    """The schema with every setting spelled out, as the HTTP API's
    collection description shows it."""
    return _schema_json(self)

  @classmethod
  def from_dict(cls, d: Mapping[str, Any]) -> Schema:
    """Reads a schema dict (the HTTP API's form, shorthands included)."""
    c = _canonical(d)
    _known(c, "schema", ("format", "vector", "text_fields", "analyzer",
                         "filterable", "embedding"))
    v = c.get("vector")
    vector = None
    if v is not None:
      _known(v, "schema.vector", ("dim", "metric", "index", "quantization"))
      ix = v.get("index", {"kind": "hnsw"})
      _known(ix, "schema.vector.index", ("kind", "m", "ef_construction"))
      index: Union[Hnsw, Flat]
      if ix.get("kind") == "flat":
        index = Flat()
      else:
        index = Hnsw(ix.get("m", 16), ix.get("ef_construction", 200))
      vector = VectorField(v["dim"], v.get("metric", "cosine"), index,
                           v.get("quantization", "none"))
    a = c.get("analyzer") or {}
    _known(a, "schema.analyzer",
           [f.name for f in dataclasses.fields(Analyzer)])
    analyzer = Analyzer(**a)
    filterable = {}
    for i, f in enumerate(c.get("filterable") or []):
      _known(f, f"schema.filterable[{i}]", ("name", "kind"))
      filterable[f["name"]] = f["kind"]
    embedding = None
    e = c.get("embedding")
    if e is not None:
      _known(e, "schema.embedding", _EMBEDDING_KEYS)
      embedding = Embedding(**e)
      if embedding.fields is not None:
        embedding = dataclasses.replace(embedding,
                                        fields=tuple(embedding.fields))
    return cls(vector, tuple(c.get("text_fields") or ()), analyzer,
               filterable, embedding)

def _known(d: Mapping[str, Any], at: str, keys: Iterable[str]) -> None:
  """Refuses keys of `d` (at path `at`) not in `keys`."""
  keys = list(keys)
  for k in d:
    if k not in keys:
      raise InvalidArgumentError(
          f"{at} has unknown key {k!r} (known: {', '.join(keys)})")

_ANALYZERS = {
  "default": Analyzer(),
  "english": Analyzer.english(),
}

def _canonical(d: Mapping[str, Any]) -> Dict[str, Any]:
  """Expands the HTTP API's shorthands into the canonical schema form.

  Leaves anything it does not recognise in place, so the engine reports
  unknown keys and bad values with their exact location.
  """
  if not isinstance(d, Mapping):
    raise TypeError(
        f"schema must be a muninn_db.Schema or a dict, got "
        f"{type(d).__name__}")
  out = dict(d)
  e = out.get("embedding")
  if isinstance(e, Embedding):
    e = e.to_dict()
  if isinstance(e, Mapping):
    e = dict(e)
    if isinstance(e.get("fields"), (tuple, list)):
      e["fields"] = list(e["fields"])
    out["embedding"] = e
  known = _known_model(e.get("model") if isinstance(e, Mapping) else None)
  v = out.get("vector")
  if v is None and known is not None:
    # A known model fixes the vector field.
    v = {"dim": known["dim"], "metric": "cosine"}
  if isinstance(v, VectorField):
    v = v.to_dict()
  if isinstance(v, Mapping) and "dim" not in v and known is not None:
    v = dict(v)
    v["dim"] = known["dim"]
  if isinstance(v, Mapping):
    v = dict(v)
    v.setdefault("metric", "cosine")
    ix = v.get("index")
    if isinstance(ix, (Hnsw, Flat)):
      v["index"] = ix.to_dict()
    elif isinstance(ix, str):
      if ix not in ("hnsw", "flat"):
        raise InvalidArgumentError(
            f"schema.vector.index: unknown index {ix!r}; expected hnsw or "
            f"flat")
      v["index"] = {"kind": ix}
    out["vector"] = v
  a = out.get("analyzer")
  if isinstance(a, Analyzer):
    out["analyzer"] = a.to_dict()
  elif isinstance(a, str):
    if a not in _ANALYZERS:
      raise InvalidArgumentError(
          f"schema.analyzer: unknown analyzer {a!r}; expected default, "
          f"english or an object")
    out["analyzer"] = _ANALYZERS[a].to_dict()
  f = out.get("filterable")
  if isinstance(f, Mapping):
    out["filterable"] = [{"name": k, "kind": kind} for k, kind in f.items()]
  t = out.get("text_fields")
  if isinstance(t, str):
    raise TypeError("schema.text_fields must be a list of names, not a str")
  if isinstance(t, (tuple, list)):
    out["text_fields"] = list(t)
  return out

def _known_model(name: Any) -> Optional[Dict[str, Any]]:
  """The known model called `name`, if any."""
  if not isinstance(name, str):
    return None
  from ._muninn import known_models_list
  for m in known_models_list():
    if m["name"] == name:
      return m
  return None

def _schema_json(schema: Any) -> Dict[str, Any]:
  """A `Schema` or schema dict in the canonical form the engine reads.

  Called by the extension module.
  """
  if isinstance(schema, Schema):
    d: Dict[str, Any] = {
      "vector": schema.vector,
      "text_fields": list(schema.text_fields),
      "analyzer": schema.analyzer,
      "filterable": dict(schema.filterable),
    }
    if schema.embedding is not None:
      d["embedding"] = schema.embedding
    schema = d
  return _canonical(schema)
