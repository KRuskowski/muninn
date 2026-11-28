"""Schemas as dicts and as classes."""

import pytest

from muninn_db import (
  Analyzer,
  Flat,
  Hnsw,
  InvalidArgumentError,
  Schema,
  VectorField,
)

FULL = {
  "format": 1,
  "vector": {
    "dim": 3,
    "metric": "l2",
    "index": {"kind": "hnsw", "m": 8, "ef_construction": 50},
    "quantization": "sq8",
  },
  "text_fields": ["title", "body"],
  "analyzer": {
    "fold_diacritics": True,
    "english_stop_words": True,
    "stemmer": "porter_english",
    "max_token_bytes": 255,
  },
  "filterable": [
    {"name": "lang", "kind": "keyword"},
    {"name": "year", "kind": "integer"},
  ],
}

def test_dict_shorthands_match_classes(db):
  a = db.create_collection("a", {
    "vector": {"dim": 3, "metric": "l2", "index": {"kind": "hnsw", "m": 8,
               "ef_construction": 50}, "quantization": "sq8"},
    "text_fields": ["title", "body"],
    "analyzer": "english",
    "filterable": {"lang": "keyword", "year": "integer"},
  })
  b = db.create_collection("b", Schema(
    vector=VectorField(3, "l2", Hnsw(8, 50), "sq8"),
    text_fields=["title", "body"],
    analyzer=Analyzer.english(),
    filterable={"lang": "keyword", "year": "integer"},
  ))
  assert a.schema == b.schema
  assert a.schema.to_dict() == {k: v for k, v in FULL.items()
                                if k != "format"}

def test_schema_round_trips(db):
  c = db.create_collection("c", FULL)
  s = c.schema
  assert isinstance(s, Schema)
  assert s.vector == VectorField(3, "l2", Hnsw(8, 50), "sq8")
  assert s.text_fields == ("title", "body")
  assert s.analyzer == Analyzer.english()
  assert s.filterable == {"lang": "keyword", "year": "integer"}
  # The schema creates an identical collection, as dict and as object.
  assert db.create_collection("d", s).schema == s
  assert db.create_collection("e", s.to_dict()).schema == s
  assert Schema.from_dict(s.to_dict()) == s

def test_defaults(db):
  c = db.create_collection("c", {"vector": {"dim": 5}})
  s = c.schema
  assert s.vector == VectorField(5, "cosine", Hnsw(16, 200), "none")
  assert s.text_fields == ()
  assert s.analyzer == Analyzer()
  assert s.filterable == {}
  t = db.create_collection("t", Schema(text_fields=["x"]))
  assert t.schema.vector is None

def test_flat_index_forms(db):
  for i, index in enumerate(["flat", Flat(), {"kind": "flat"}]):
    c = db.create_collection(f"f{i}", {"vector": {"dim": 2, "index": index}})
    assert c.schema.vector.index == Flat()
  c = db.create_collection("h", {"vector": {"dim": 2, "index": "hnsw"}})
  assert c.schema.vector.index == Hnsw()
  c = db.create_collection("v", {"vector": VectorField(2, index="flat")})
  assert c.schema.vector.index == Flat()

def test_analyzer_forms(db):
  c = db.create_collection("a", {"text_fields": ["t"],
                                 "analyzer": "default"})
  assert c.schema.analyzer == Analyzer()
  c = db.create_collection("b", {"text_fields": ["t"],
                                 "analyzer": {"fold_diacritics": True}})
  assert c.schema.analyzer == Analyzer(fold_diacritics=True)

@pytest.mark.parametrize("schema, message", [
  ({}, "a vector field or at least one text field"),
  ({"vector": {"dim": 0}}, "dimension"),
  ({"vector": {"dim": 70000}}, "dimension"),
  ({"vector": {"dim": 2, "metric": "manhattan"}}, "metric"),
  ({"vector": {"dim": 2, "index": "ivf"}}, "unknown index 'ivf'"),
  ({"vector": {"dim": 2, "index": {"kind": "hnsw", "m": 1}}}, "m must"),
  ({"vector": {"dim": 2, "quantization": "pq"}}, "quantization"),
  ({"vector": {"dim": 2, "dims": 3}}, "unknown key \"dims\""),
  ({"text_field": ["t"]}, "unknown key \"text_field\""),
  ({"text_fields": ["t", "t"]}, "declared twice"),
  ({"text_fields": ["t"], "analyzer": "french"}, "unknown analyzer"),
  ({"text_fields": ["t"], "analyzer": {"stemmer": "snowball"}}, "stemmer"),
  ({"text_fields": ["t"], "filterable": {"x": "date"}}, "kind"),
])
def test_invalid_schemas(db, schema, message):
  with pytest.raises(InvalidArgumentError, match=message):
    db.create_collection("c", schema)
  assert db.list_collections() == []

def test_schema_type_errors(db):
  with pytest.raises(TypeError, match="schema must be"):
    db.create_collection("c", ["vector"])
  with pytest.raises(TypeError, match="text_fields"):
    db.create_collection("c", {"text_fields": "title"})

def test_from_dict_refuses_unknown_keys():
  with pytest.raises(InvalidArgumentError, match="unknown key 'vectors'"):
    Schema.from_dict({"vectors": {"dim": 2}})
  with pytest.raises(InvalidArgumentError, match="schema.vector"):
    Schema.from_dict({"vector": {"dim": 2, "metrc": "l2"}})
