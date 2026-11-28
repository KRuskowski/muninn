muninn search --data ./data --collection docs \
  --vector-file query.json --text "vector database" \
  --filter '{"range": {"year": {"gte": 2025}}}' --with-payload -k 3
