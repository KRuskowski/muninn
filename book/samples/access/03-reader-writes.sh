curl -sS -X POST localhost:7700/v1/collections/notes/documents \
  -H 'Authorization: Bearer reader-key-8e3d5a0c4b' \
  -H 'Content-Type: application/json' \
  -d '{"documents": [{"id": 1, "text": {"body": "hello"}}]}'
