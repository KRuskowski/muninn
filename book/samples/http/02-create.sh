curl -sS -X PUT localhost:7700/v1/collections/docs \
  -H 'Content-Type: application/json' \
  -d '{"vector": {"dim": 3, "metric": "cosine"},
       "text_fields": ["title"],
       "filterable": {"lang": "keyword"}}'
