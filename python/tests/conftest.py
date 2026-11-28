"""Shared fixtures."""

import pytest

import muninn_db

@pytest.fixture
def db(tmp_path):
  """An open database in a fresh directory, closed after the test."""
  d = muninn_db.Database.open(tmp_path / "db", durability="none")
  yield d
  d.close()

@pytest.fixture
def docs(db):
  """A collection with a 4-dimensional vector, two text fields and
  filterable payload fields."""
  return db.create_collection("docs", {
    "vector": {"dim": 4, "metric": "cosine"},
    "text_fields": ["title", "body"],
    "filterable": {
      "lang": "keyword",
      "year": "integer",
      "price": "float",
      "meta.public": "bool",
    },
  })
