"""Vector, keyword and hybrid search."""

import numpy as np
import pytest

from muninn_db import Hit, InvalidArgumentError, Rrf, Weighted

@pytest.fixture
def filled(docs):
  docs.upsert([
    {"id": 1, "vector": [1, 0, 0, 0],
     "text": {"title": "rust database", "body": "fast storage engine"},
     "payload": {"lang": "en", "year": 2024, "price": 9.5,
                 "meta": {"public": True}, "tags": ["a"]}},
    {"id": 2, "vector": [0.9, 0.1, 0, 0],
     "text": {"title": "python bindings", "body": "a database for python"},
     "payload": {"lang": "en", "year": 2019, "price": 20.0,
                 "meta": {"public": False}}},
    {"id": "three", "vector": [0, 1, 0, 0],
     "text": {"title": "eine datenbank", "body": "schnell"},
     "payload": {"lang": ["de", "en"], "year": 2021}},
    {"id": 4, "vector": [0, 0, 1, 0], "text": {"title": "unrelated"}},
  ])
  return docs

def ids(hits):
  return [h.id for h in hits]

def test_vector_search(filled):
  hits = filled.search([1, 0, 0, 0], k=3)
  assert ids(hits) == [1, 2, "three"]
  h = hits[0]
  assert isinstance(h, Hit)
  assert h.score == pytest.approx(1.0)
  assert h.vector_score == pytest.approx(1.0)
  assert h.text_score is None and h.payload is None
  assert hits[1].score == pytest.approx(0.9 / np.hypot(0.9, 0.1), rel=1e-5)
  # numpy input of any float dtype.
  assert ids(filled.search(np.array([1, 0, 0, 0], np.float64), k=1)) == [1]
  assert ids(filled.search(np.array([0, 1, 0, 0], np.float32), k=1)) == [
    "three"]

def test_text_search(filled):
  hits = filled.search(text="database", k=10)
  assert set(ids(hits)) == {1, 2}
  assert all(h.vector_score is None and h.text_score > 0 for h in hits)
  assert ids(filled.search(text="database", fields="title")) == [1]
  assert ids(filled.search(text="database", fields=["body"])) == [2]
  assert filled.search(text="nothing matches") == []

def test_hybrid_search(filled):
  hits = filled.search([0, 1, 0, 0], text="database", k=4)
  assert len(hits) == 4
  # RRF: id 2 is found by both sides.
  both = [h for h in hits if h.vector_score is not None
          and h.text_score is not None]
  assert both
  rrf = filled.search([0, 1, 0, 0], "database", k=4, fusion="rrf")
  assert ids(rrf) == ids(hits)
  for f in [Rrf(10), {"rrf": {"k": 10}}, {"rrf": {}}]:
    assert len(filled.search([0, 1, 0, 0], "database", fusion=f)) == 4
  w = filled.search([0, 1, 0, 0], "database", k=4,
                    fusion=Weighted(vector=1.0, text=0.0))
  assert w[0].id == "three"
  w = filled.search([0, 1, 0, 0], "database", k=4,
                    fusion={"weighted": {"vector": 0.0, "text": 1.0}})
  assert w[0].id in (1, 2)
  assert len(filled.search([0, 1, 0, 0], "database", candidates=100)) == 4

@pytest.mark.parametrize("fusion, message", [
  ("max", "fusion must be"),
  ({"rrf": {"k": -1}}, "fusion.rrf.k"),
  ({"rrf": {"x": 1}}, "unknown key"),
  ({"weighted": {"vector": 1}}, "fusion.weighted.text"),
  ({"weighted": {"vector": -1, "text": 1}}, "non-negative"),
  ({"rrf": {}, "weighted": {}}, "fusion must be"),
])
def test_bad_fusion(filled, fusion, message):
  with pytest.raises(InvalidArgumentError, match=message):
    filled.search([0, 1, 0, 0], "x", fusion=fusion)

@pytest.mark.parametrize("flt, expected", [
  ({"eq": {"lang": "en"}}, {1, 2, "three"}),
  ({"eq": {"lang": "de"}}, {"three"}),
  ({"in": {"lang": ["de", "fr"]}}, {"three"}),
  ({"range": {"year": {"gte": 2020}}}, {1, "three"}),
  ({"range": {"price": {"lt": 10}}}, {1}),
  ({"eq": {"meta.public": True}}, {1}),
  ({"exists": "price"}, {1, 2}),
  ({"not": {"exists": "year"}}, {4}),
  ({"and": [{"eq": {"lang": "en"}}, {"range": {"year": {"lt": 2022}}}]},
   {2, "three"}),
  ({"or": [{"eq": {"lang": "de"}}, {"range": {"price": {"gt": 10}}}]},
   {2, "three"}),
  ({"and": []}, {1, 2, "three", 4}),
  ({"or": []}, set()),
])
def test_filters(filled, flt, expected):
  hits = filled.search([1, 1, 1, 1], k=10, filter=flt)
  assert set(ids(hits)) == expected
  hits = filled.search(text="database rust python datenbank unrelated",
                       k=10, filter=flt)
  assert set(ids(hits)) <= expected

def test_filter_errors(filled):
  with pytest.raises(InvalidArgumentError, match="not filterable|tags"):
    filled.search([1, 0, 0, 0], filter={"eq": {"tags": "a"}})
  with pytest.raises(InvalidArgumentError, match=r"filter at \$\.and\[0\]"):
    filled.search([1, 0, 0, 0], filter={"and": [{"bogus": 1}]})
  with pytest.raises(InvalidArgumentError, match="range"):
    filled.search([1, 0, 0, 0],
                  filter={"range": {"year": {"gte": "2020"}}})
  deep = {"eq": {"lang": "en"}}
  for _ in range(40):
    deep = {"not": deep}
  with pytest.raises(InvalidArgumentError, match="nested deeper than"):
    filled.search([1, 0, 0, 0], filter=deep)
  with pytest.raises(TypeError, match="keys must be strings"):
    filled.search([1, 0, 0, 0], filter={1: 2})

def test_ids_filter(filled):
  assert ids(filled.search([1, 0, 0, 0], ids=[2, "three"], k=10)) == [
    2, "three"]
  assert ids(filled.search([1, 0, 0, 0], ids=np.array([4]))) == [4]
  assert ids(filled.search([1, 0, 0, 0], ids="three")) == ["three"]
  assert filled.search([1, 0, 0, 0], ids=[]) == []

def test_with_payload_and_to_dict(filled):
  h = filled.search([1, 0, 0, 0], k=1, with_payload=True)[0]
  assert h.payload["lang"] == "en" and h.payload["meta"] == {"public": True}
  d = h.to_dict()
  assert d["id"] == 1 and d["payload"] == h.payload
  assert set(d) == {"id", "score", "vector_score", "text_score", "payload"}
  assert "payload" not in filled.search([1, 0, 0, 0], k=1)[0].to_dict()
  assert repr(h).startswith("Hit(id=1, score=1.0")
  # Documents without a payload come back with payload None.
  h4 = filled.search([0, 0, 1, 0], k=1, with_payload=True)[0]
  assert h4.id == 4 and h4.payload is None

def test_search_argument_errors(filled):
  with pytest.raises(InvalidArgumentError, match="needs a vector"):
    filled.search()
  with pytest.raises(InvalidArgumentError, match="k must be an integer from 1"):
    filled.search([1, 0, 0, 0], k=0)
  with pytest.raises(InvalidArgumentError, match="k must be an integer from 1"):
    filled.search([1, 0, 0, 0], k=-5)
  with pytest.raises(InvalidArgumentError, match="dimensions"):
    filled.search([1, 0, 0])
  with pytest.raises(InvalidArgumentError, match="unknown text field"):
    filled.search(text="x", fields=["nope"])
  with pytest.raises(InvalidArgumentError, match="at least one"):
    filled.search(text="x", fields=[])
  with pytest.raises(TypeError):
    filled.search([1, 0, 0, 0], k="ten")
  with pytest.raises(TypeError):
    filled.search([1, 0, 0, 0], 5)  # text must be a str

def test_ef_and_rerank_are_accepted(filled):
  assert ids(filled.search([1, 0, 0, 0], k=2, ef=200, rerank=50)) == [1, 2]

def test_k_larger_than_collection(filled):
  assert len(filled.search([1, 0, 0, 0], k=1000)) == 4

def test_equal_scores_in_write_order(db):
  c = db.create_collection("c", {"vector": {"dim": 2}})
  c.upsert(ids=[5, 3, 9, 1], vectors=np.ones((4, 2)))
  assert ids(c.search([1, 1], k=4)) == [5, 3, 9, 1]

def test_metrics(db):
  dot = db.create_collection("dot", {"vector": {"dim": 2, "metric": "dot"}})
  dot.upsert([{"id": 1, "vector": [2, 3]}])
  assert dot.search([1, 1])[0].score == pytest.approx(5.0)
  l2 = db.create_collection("l2", {"vector": {"dim": 2, "metric": "l2"}})
  l2.upsert([{"id": 1, "vector": [2, 3]}])
  assert l2.search([1, 1])[0].score == pytest.approx(-5.0)

def test_search_batch_equals_single_searches(db):
  rng = np.random.default_rng(7)
  c = db.create_collection("c", {"vector": {"dim": 16, "metric": "l2"},
                                 "filterable": {"g": "integer"}})
  n = 2000
  c.upsert(ids=range(n), vectors=rng.random((n, 16), dtype=np.float32),
           payloads=[{"g": i % 3} for i in range(n)])
  q = rng.random((40, 16), dtype=np.float32)
  flt = {"eq": {"g": 1}}
  batch = c.search_batch(q, k=5, filter=flt, with_payload=True)
  assert len(batch) == 40
  for row, hits in zip(q, batch):
    single = c.search(row, k=5, filter=flt, with_payload=True)
    assert [(h.id, h.score, h.payload) for h in hits] == [
      (h.id, h.score, h.payload) for h in single]
    assert all(h.payload["g"] == 1 for h in hits)
  assert c.search_batch(np.zeros((0, 16), np.float32)) == []
  # Lists and float64 arrays are accepted too.
  assert len(c.search_batch(q[:2].astype(np.float64).tolist(), k=1)) == 2
  with pytest.raises(InvalidArgumentError, match="dimensions"):
    c.search_batch(np.ones((2, 3)))
  with pytest.raises(InvalidArgumentError, match="2-D"):
    c.search_batch(np.ones(16))

def test_search_after_flush_and_compact(db):
  c = db.create_collection("c", {"vector": {"dim": 8},
                                 "text_fields": ["t"]})
  rng = np.random.default_rng(3)
  v = rng.random((300, 8), dtype=np.float32)
  c.upsert(ids=range(300), vectors=v,
           texts={"t": [f"word{i % 10}" for i in range(300)]})
  before = [h.id for h in c.search(v[17], k=5)]
  c.flush()
  c.delete(range(0, 300, 2))
  c.compact()
  s = c.stats()
  assert s["live_docs"] == 150 and s["deleted_docs"] == 0
  assert len(s["segments"]) == 1
  after = [h.id for h in c.search(v[17], k=5)]
  assert after[0] == 17
  assert [i for i in before if i % 2] == [i for i in after if i in before]
  assert all(h.id % 2 for h in c.search(text="word3", k=100))
