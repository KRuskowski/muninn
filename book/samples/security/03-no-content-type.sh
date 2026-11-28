curl -sS -X PUT localhost:7700/v1/collections/notes \
  -H 'Authorization: Bearer change-me' -d '{"text_fields": ["body"]}'
