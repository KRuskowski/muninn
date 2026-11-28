"""Quick start: the same example as the Rust and HTTP chapters."""

import muninn_db

# ANCHOR: open
with muninn_db.Database("quickstart-data") as db:
  docs = db.get_or_create_collection("docs", {
    "vector": {"dim": 3, "metric": "cosine"},
    "text_fields": ["title"],
    "filterable": {"lang": "keyword"},
  })
  # ANCHOR_END: open

  # ANCHOR: upsert
  docs.upsert([
    {"id": 1, "vector": [0.9, 0.1, 0.0],
     "text": {"title": "Embedded vector database written in Rust"},
     "payload": {"lang": "en", "year": 2026}},
    {"id": 2, "vector": [0.8, 0.3, 0.1],
     "text": {"title": "Eingebettete Vektordatenbank"},
     "payload": {"lang": "de", "year": 2025}},
    {"id": 3, "vector": [0.1, 0.2, 0.9],
     "text": {"title": "Keyword search with BM25 ranking"},
     "payload": {"lang": "en", "year": 2024}},
  ])
  # ANCHOR_END: upsert

  # ANCHOR: search
  for hit in docs.search(vector=[0.85, 0.2, 0.05], k=2):
    print("vector:", hit.id, round(hit.score, 3))

  for hit in docs.search(text="vector database"):
    print("text:  ", hit.id, round(hit.score, 3))

  hits = docs.search(vector=[0.85, 0.2, 0.05], text="rust database",
                     filter={"eq": {"lang": "en"}}, with_payload=True)
  for hit in hits:
    print("hybrid:", hit.id, hit.payload)
  # ANCHOR_END: search
