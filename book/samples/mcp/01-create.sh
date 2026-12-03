curl -sS -X PUT localhost:7700/v1/collections/notes \
  -H 'Content-Type: application/json' \
  -d '{"text_fields": ["title", "body"], "filterable": {"team": "keyword"}}'
curl -sS -X POST localhost:7700/v1/collections/notes/documents \
  -H 'Content-Type: application/json' \
  -d '{"documents": [
        {"id": 1, "text": {"title": "Release checklist",
                           "body": "Tag, build, sign and publish the packages"},
         "payload": {"team": "build"}},
        {"id": 2, "text": {"title": "On-call handbook",
                           "body": "How to restart the search service"},
         "payload": {"team": "ops"}}]}'
