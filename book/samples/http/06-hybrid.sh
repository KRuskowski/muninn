curl -sS -X POST localhost:7700/v1/collections/docs/search \
  -H 'Content-Type: application/json' \
  -d '{"vector": [0.85, 0.2, 0.05], "text": "rust database",
       "filter": {"eq": {"lang": "en"}}, "with_payload": true}'
