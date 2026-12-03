echo '{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
       "params": {"name": "list_collections",
                  "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {}}}}' \
  | tr -d '\n' | muninn mcp --url http://localhost:7700
