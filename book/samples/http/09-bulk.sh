curl -sS -X POST localhost:7700/v1/collections/docs/documents:bulk \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary @more.jsonl
