"""Create a collection, add documents, and search them three ways.

  python examples/quickstart.py [data directory]
"""

import sys
import tempfile

import muninn_db

def main():
  path = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
  with muninn_db.Database.open(path) as db:
    articles = db.get_or_create_collection("articles", muninn_db.Schema(
      vector=muninn_db.VectorField(3, metric="cosine"),
      text_fields=["title", "body"],
      analyzer="english",
      filterable={"lang": "keyword", "year": "integer"},
    ))
    articles.upsert([
      {"id": 1, "vector": [0.9, 0.1, 0.0],
       "text": {"title": "Running an embedded database",
                "body": "No server to operate: the database runs inside "
                        "your program."},
       "payload": {"lang": "en", "year": 2024}},
      {"id": 2, "vector": [0.1, 0.9, 0.1],
       "text": {"title": "Vector search explained",
                "body": "Nearest neighbours find similar items."},
       "payload": {"lang": "en", "year": 2022}},
      {"id": "de-1", "vector": [0.8, 0.2, 0.1],
       "text": {"title": "Eingebettete Datenbanken",
                "body": "Ohne Server."},
       "payload": {"lang": "de", "year": 2023}},
    ])
    print("vector search:")
    for h in articles.search([1.0, 0.0, 0.0], k=2):
      print(f"  {h.id!r:8} score {h.score:.3f}")
    print("keyword search ('run databases' also finds 'Running ... "
          "database'):")
    for h in articles.search(text="run databases"):
      print(f"  {h.id!r:8} score {h.score:.3f}")
    print("hybrid search, English articles from 2023 on:")
    hits = articles.search(
      [1.0, 0.0, 0.0], text="database", k=5, with_payload=True,
      filter={"and": [{"eq": {"lang": "en"}},
                      {"range": {"year": {"gte": 2023}}}]})
    for h in hits:
      print(f"  {h.id!r:8} score {h.score:.4f} vector {h.vector_score} "
            f"text {h.text_score} payload {h.payload}")

if __name__ == "__main__":
  main()
