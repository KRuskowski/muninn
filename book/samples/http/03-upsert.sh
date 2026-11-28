curl -sS -X POST localhost:7700/v1/collections/docs/documents \
  -H 'Content-Type: application/json' \
  -d '{"documents": [
        {"id": 1, "vector": [0.9, 0.1, 0.0],
         "text": {"title": "Embedded vector database written in Rust"},
         "payload": {"lang": "en", "year": 2026}},
        {"id": 2, "vector": [0.8, 0.3, 0.1],
         "text": {"title": "Eingebettete Vektordatenbank"},
         "payload": {"lang": "de", "year": 2025}},
        {"id": 3, "vector": [0.1, 0.2, 0.9],
         "text": {"title": "Keyword search with BM25 ranking"},
         "payload": {"lang": "en", "year": 2024}}]}'
