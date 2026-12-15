"""Embedding models: collections that embed their documents' text and
search by meaning, `Embedder`, and the table of known models. Uses a tiny
random model (nothing is downloaded)."""

import os
import pathlib
import shutil

import numpy as np
import pytest

import muninn_db
from muninn_db import (
  Embedder,
  Embedding,
  InvalidArgumentError,
  NotFoundError,
  Schema,
  UnavailableError,
  VectorField,
)
TINY = (pathlib.Path(__file__).resolve().parents[2]
        / "crates/muninn-embed/tests/data/tiny")

@pytest.fixture
def models(tmp_path):
  m = tmp_path / "models"
  (m / "tiny").mkdir(parents=True)
  for f in ("model.onnx", "tokenizer.json", "config.json"):
    shutil.copy(TINY / f, m / "tiny" / f)
  return m

@pytest.fixture
def notes(tmp_path, models):
  db = muninn_db.Database.open(tmp_path / "db", durability="none",
                               models_dir=models, embed_threads=2)
  c = db.create_collection("notes", Schema(
    vector=VectorField(32, index="flat"),
    text_fields=["title", "body"],
    embedding=Embedding("tiny", pooling="mean", fields=["body"],
                        max_tokens=64, query_prefix="q: "),
  ))
  c.upsert([
    {"id": 1, "text": {"title": "x", "body": "the cat"}},
    {"id": 2, "text": {"body": "a fast vector database"}},
    {"id": 3, "text": {"body": "rust python"}, "vector": [0.5] * 32},
  ])
  yield c
  db.close()

def test_known_models():
  names = [m["name"] for m in muninn_db.known_models()]
  assert "bge-small-en-v1.5" in names
  bge = next(m for m in muninn_db.known_models()
             if m["name"] == "bge-small-en-v1.5")
  assert bge["dim"] == 384 and bge["pooling"] == "cls"
  assert bge["query_prefix"].startswith("Represent this sentence")
  assert {f["name"] for f in bge["files"]} == {
    "config.json", "tokenizer.json", "model.onnx"}
  assert all(len(f["sha256"]) == 64 for f in bge["files"])
  names = [m["name"] for m in muninn_db.known_models()]
  assert "bge-small-en-v1.5-int8" in names

def test_models_dir_follows_the_environment(monkeypatch, tmp_path):
  monkeypatch.setenv("MUNINN_MODELS", str(tmp_path))
  assert muninn_db.models_dir() == tmp_path

def test_embedder(models):
  with pytest.raises(InvalidArgumentError, match="pooling"):
    Embedder("tiny", models_dir=models)
  assert "ORT" in muninn_db.onnxruntime_version()
  e = Embedder("tiny", models_dir=models, pooling="mean", max_tokens=64,
               query_prefix="q: ")
  assert e.dim == 32
  assert sorted(e.sha256) == ["config", "model", "tokenizer"]
  assert all(len(h) == 64 for h in e.sha256.values())
  v = e.embed(["the cat", "a dog"])
  assert v.shape == (2, 32) and v.dtype == np.float32
  assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
  assert np.array_equal(e.embed("the cat")[0], v[0])
  assert np.array_equal(e.embed_query("cat"), e.embed(["q: cat"])[0])
  assert np.array_equal(e.embed_documents(["cat"]), e.embed(["cat"]))
  assert e.embed([]).shape == (0, 32)
  with pytest.raises(TypeError):
    e.embed([1, 2])

def test_known_model_missing(tmp_path):
  with pytest.raises(NotFoundError, match="muninn model fetch"):
    Embedder("bge-small-en-v1.5", models_dir=tmp_path)

def test_collection_embeds_documents(notes, models):
  s = notes.schema
  assert s.embedding.model == "tiny"
  assert s.embedding.fields == ("body",)
  assert sorted(s.embedding.sha256) == ["config", "model", "tokenizer"]
  e = Embedder("tiny", models_dir=models, pooling="mean", max_tokens=64)
  got = notes.get(2)["vector"]
  want = e.embed(["a fast vector database"])[0]
  assert float(np.dot(got, want)) > 0.99999
  # A given vector is kept (normalised: the metric is cosine).
  assert np.allclose(notes.get(3)["vector"], np.full(32, 32 ** -0.5))

def test_search_modes(notes):
  semantic = notes.search(text="zzz", mode="semantic", k=3)
  assert len(semantic) == 3
  assert semantic[0].text_score is None
  hybrid = notes.search(text="database", mode="hybrid")
  assert hybrid[0].id == 2
  assert hybrid[0].vector_score is not None
  assert hybrid[0].text_score is not None
  # Text alone is searched by keywords unless asked otherwise.
  keyword = notes.search(text="database")
  assert [h.id for h in keyword] == [2]
  assert keyword[0].vector_score is None
  with pytest.raises(InvalidArgumentError):
    notes.search(text="x", mode="fuzzy")
  with pytest.raises(InvalidArgumentError):
    notes.search(mode="semantic")
  with pytest.raises(InvalidArgumentError):
    notes.search([0.1] * 32, text="x", mode="semantic")

def test_document_without_vector_or_text(notes):
  with pytest.raises(InvalidArgumentError):
    notes.upsert([{"id": 9, "text": {"title": "only a title"}}])
  assert notes.get(9) is None

def test_missing_model_is_unavailable(tmp_path):
  db = muninn_db.Database.open(tmp_path / "db", durability="none",
                               models_dir=tmp_path / "empty")
  c = db.create_collection("k", {
    "text_fields": ["body"],
    "embedding": {"model": "bge-small-en-v1.5"},
  })
  # The known model's dimension and settings were filled in.
  assert c.schema.vector.dim == 384
  with pytest.raises(UnavailableError, match="muninn model fetch"):
    c.upsert([{"id": 1, "text": {"body": "x"}}])
  db.close()

def test_schema_dict_round_trip():
  s = Schema.from_dict({
    "vector": {"dim": 384},
    "text_fields": ["body"],
    "embedding": {"model": "bge-small-en-v1.5", "fields": ["body"]},
  })
  assert s.embedding == Embedding("bge-small-en-v1.5", fields=("body",))

def test_fetch_model_refuses_unknown_names(tmp_path):
  with pytest.raises(NotFoundError):
    muninn_db.fetch_model("no-such-model", tmp_path)

@pytest.mark.skipif(not os.environ.get("MUNINN_TEST_MODELS"),
                    reason="set MUNINN_TEST_MODELS to a directory with "
                           "bge-small-en-v1.5")
def test_embed_with_a_known_model():
  d = os.environ["MUNINN_TEST_MODELS"]
  v = muninn_db.embed(["hello world", "second"],
                      model="bge-small-en-v1.5", models_dir=d)
  assert v.shape == (2, 384)
  q = muninn_db.embed("hello world", model="bge-small-en-v1.5",
                      models_dir=d, query=True)
  assert q.shape == (384,)
  assert float(np.dot(q, v[0])) > 0.5

def test_other_files_are_refused(tmp_path, models):
  db = muninn_db.Database.open(tmp_path / "db2", durability="none",
                               models_dir=models)
  c = db.create_collection("n", {
    "vector": {"dim": 32}, "text_fields": ["body"],
    "embedding": {"model": "tiny", "pooling": "cls", "max_tokens": 64}})
  db.close()
  for f in ("model.onnx", "tokenizer.json", "config.json"):
    with open(models / "tiny" / f, "ab") as out:
      out.write(b" ")
    db = muninn_db.Database.open(tmp_path / "db2", durability="none",
                                 models_dir=models)
    with pytest.raises(UnavailableError, match="refusing"):
      db.collection("n").upsert([{"id": 1, "text": {"body": "x"}}])
    db.close()
    shutil.copy(TINY / f, models / "tiny" / f)
  del c
