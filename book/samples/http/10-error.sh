curl -sS -X POST localhost:7700/v1/collections/docs/search \
  -H 'Content-Type: application/json' \
  -d '{"vector": [0.1, 0.2], "k": 2}'
