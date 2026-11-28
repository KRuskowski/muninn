curl -sS -X DELETE localhost:7700/v1/collections/docs/documents \
  -H 'Content-Type: application/json' \
  -d '{"ids": [2, 99]}'
