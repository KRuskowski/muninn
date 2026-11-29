for c in notes secrets; do
  curl -sS -X PUT localhost:7700/v1/collections/$c \
    -H 'Authorization: Bearer ops-key-1f6b2c9a7d' \
    -H 'Content-Type: application/json' -d '{"text_fields": ["body"]}'
done
