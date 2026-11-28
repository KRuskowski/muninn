curl -sS -X PUT -H 'Content-Type: application/json' localhost:7700/v1/collections/notes \
  -d '{"text_fields": ["body"]}'
curl -sS -X POST -H 'Content-Type: application/json' localhost:7700/v1/collections/notes/documents \
  -d '{"documents": [{"id": 1, "text": {"body": "first note"}}, {"id": 2, "text": {"body": "second note"}}]}'
