curl -sS -X POST localhost:7700/v1/collections/notes/documents \
  -H 'X-authentik-username: ann' -H 'X-authentik-groups: staff|muninn-writers' \
  -H 'Content-Type: application/json' \
  -d '{"documents": [{"id": 1, "text": {"body": "hello"}}]}'
