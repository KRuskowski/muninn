"""Collection schemas.

A schema fixes, when a collection is created, what its documents hold:
an optional vector field, named text fields, and the payload fields that
filters can use. Write it with the classes here or as a dict in the form
the HTTP API uses (see docs/API.md):

    Schema(
      vector=VectorField(384, metric="cosine"),
      text_fields=["title", "body"],
      analyzer="english",
      filterable={"lang": "keyword", "year": "integer"},
    )

    {
      "vector": {"dim": 384, "metric": "cosine"},
      "text_fields": ["title", "body"],
      "analyzer": "english",
      "filterable": {"lang": "keyword", "year": "integer"},
    }
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

from .errors import InvalidArgumentError

__all__ = ["Analyzer", "Flat", "Hnsw", "Schema", "VectorField"]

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
  """

  vector: Optional[VectorField] = None
  text_fields: Sequence[str] = ()
  analyzer: Union[Analyzer, str] = dataclasses.field(default_factory=Analyzer)
  filterable: Mapping[str, str] = dataclasses.field(default_factory=dict)

  def to_dict(self) -> Dict[str, Any]:
    """The schema with every setting spelled out, as the HTTP API's
    collection description shows it."""
    return _schema_json(self)

  @classmethod
  def from_dict(cls, d: Mapping[str, Any]) -> Schema:
    """Reads a schema dict (the HTTP API's form, shorthands included)."""
    c = _canonical(d)
    _known(c, "schema",
           ("format", "vector", "text_fields", "analyzer", "filterable"))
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
    return cls(vector, tuple(c.get("text_fields") or ()), analyzer,
               filterable)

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
  v = out.get("vector")
  if isinstance(v, VectorField):
    v = v.to_dict()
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

def _schema_json(schema: Any) -> Dict[str, Any]:
  """A `Schema` or schema dict in the canonical form the engine reads.

  Called by the extension module.
  """
  if isinstance(schema, Schema):
    schema = {
      "vector": schema.vector,
      "text_fields": list(schema.text_fields),
      "analyzer": schema.analyzer,
      "filterable": dict(schema.filterable),
    }
  return _canonical(schema)
